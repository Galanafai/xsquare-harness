"""Observation-only WALLX closed loop. No CAD waypoints or trajectory selection."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, VisionAgent, pack, unpack, validate_request

from .run import ARMS, TOTAL_GOAL, Workspace, decode_actions, headers, transform
from .trial200 import DESIGN_V12, load_parts

STEPS = (
    ("main_lifted", "Close the right gripper around the raised tab on the blue body, then lift it clear of the table."),
    ("cover_lifted", "Keep holding the blue body in the right gripper. Pick up the green cover with the left gripper."),
    ("cover_closed", "Engage the green cover pivots on the blue body, rotate the cover closed, then release the cover."),
    ("slider_seated", "Pick up the orange slider, feed it into the blue guide and push it fully in, then release."),
    ("pin_seated", "Pick up the purple pin and insert it through the aligned hole until its collar meets the body, then release."),
    ("assembly_released", "Put the assembled toy on the table and release both grippers."),
)


class VisualPlanner:
    def __init__(self, vision, steps=STEPS):
        self.vision = vision
        self.steps = steps
        self.index = 0
        self.history = []
        self.evidence_count = 0

    def decide(self, request):
        if self.index == len(self.steps):
            return None
        label, instruction = self.steps[self.index]
        prompt = (
            f"Current assembly step: {instruction}\n"
            f"Return {label} only if the current images visibly show the ENTIRE step "
            "has been completed, including release when requested. Return CONTINUE "
            "if incomplete, obscured or ambiguous. Return the label in instruction "
            "and describe visible evidence in reason. Use a nonempty instruction. "
            "Prior commands never prove success."
        )
        observed = self.vision.decide(request, prompt, instruction, self.history)
        self.evidence_count = self.evidence_count + 1 if observed == label else 0
        if self.evidence_count == 2:
            self.history.append(label)
            self.index += 1
            self.evidence_count = 0
        return None if self.index == len(self.steps) else self.steps[self.index][1]


class Simulation(Workspace):
    """Free-running approximate grasp, rigid carry and gravity, without target snapping."""

    def __init__(self, layout, table_height=.255, design="v11", camera="legacy"):
        super().__init__()
        if layout == "reachable":
            for frame, xy in zip(self.frames, ((.36,.10), (.36,-.09), (.46,.09), (.46,-.08))):
                frame[:2, 3] = xy
            self.ee = [np.array([.30,.10,.34]), np.array([.30,-.09,.34])]
        self.layers = None
        if design == "v12":
            self.layers = list(load_parts())
            self.mesh = [np.concatenate([mesh for mesh, _ in layers]) for layers in self.layers]
            checks = json.loads((DESIGN_V12 / "checks/trial_grasp_checks.json").read_text())
            for frame, pickup, xy in zip(
                self.frames, checks["table_pickups"],
                ((.36,.16), (.36,-.16), (.51,.14), (.49,-.17)), strict=True,
            ):
                frame[:] = pickup["part_rest_transform"]
                frame[:2, 3] = xy
                frame[2, 3] = .255 + frame[2, 3]/1000
            self.ee = [np.array([.29,.16,.36]), np.array([.29,-.16,.36])]
        self.assembly_reference = None
        if design == "v12":
            checks = json.loads((DESIGN_V12 / "checks/assembly_check.json").read_text())
            self.assembly_reference = [np.array(frame, dtype=float)
                                       for _, frame in sorted(checks["transforms"].items())]
            for frame in self.assembly_reference:
                frame[:3, 3] /= 1000
        self.design = design
        self.camera = camera
        self.table_height = table_height
        for frame in self.frames:
            frame[2, 3] += table_height - .255
        self.start = [frame.copy() for frame in self.frames]
        self.sample = [np.unique(mesh.reshape(-1, 3), axis=0) for mesh in self.mesh]
        self.vertical_speed = np.zeros(len(self.mesh))

    def camera_views(self):
        cameras = super().camera_views()
        if self.camera == "overhead":
            cameras["front"] = (np.array([.13, 0, .70]), np.array([.40, 0, self.table_height]))
            for arm, name in enumerate(("left_wrist", "right_wrist")):
                frame = self.tool(arm)
                eye = transform(np.array([-.055, 0, .085]), frame)
                look = transform(np.array([.020, 0, -.055]), frame)
                if np.linalg.norm(np.cross(look-eye, [0, 0, 1])) < 1e-6:
                    look[0] += .001
                cameras[name] = eye, look
        return cameras

    def part_scene(self):
        if self.layers is None:
            return super().part_scene()
        return [(transform(mesh, frame), color)
                for layers, frame in zip(self.layers, self.frames)
                for mesh, color in layers]

    def execute(self, actions, count):
        contacts = []
        self.diagnostics = []
        for step in range(count):
            for arm in range(2):
                state = actions[arm][step]
                previous = self.opening[arm]
                self.ee[arm] = state[:3].copy()
                self.ee[arm][2] = max(self.ee[arm][2], self.table_height + .018)
                self.rpy[arm] = state[3:6]
                self.opening[arm] = float(np.clip(state[6], 0, 1.526))
                if arm == 1:
                    main_points = transform(self.sample[1], self.frames[1])
                    self.diagnostics.append({
                        "blue_surface_mm": round(float(np.linalg.norm(main_points-self.ee[arm], axis=1).min())*1000, 2),
                        "opening": self.opening[arm],
                        "closing_crossing": bool(previous > .25 >= self.opening[arm]),
                        "table_limit_mm": round(float(self.ee[arm][2]-state[2])*1000, 2),
                    })
                part = self.held[arm]
                if part is not None:
                    self.frames[part] = self.tool(arm) @ self.part_from_ee[arm]
                    if self.opening[arm] >= .55:
                        self.held[arm] = None
                        contacts.append(["release", ARMS[arm], "ABCD"[part]])
                elif previous > .25 >= self.opening[arm]:
                    available = [(float(np.linalg.norm(transform(points, self.frames[i])
                                                        - self.ee[arm], axis=1).min()), i)
                                 for i, points in enumerate(self.sample) if i not in self.held]
                    distance, part = min(available)
                    if distance <= .012:
                        self.attach(arm, part)
                        self.vertical_speed[part] = 0
                        contacts.append(["grasp", ARMS[arm], "ABCD"[part]])
            for i, points in enumerate(self.sample):
                if i in self.held:
                    continue
                dt = .0337
                bottom = float(transform(points, self.frames[i])[:, 2].min())
                self.vertical_speed[i] -= 9.81 * dt
                displacement = max(self.vertical_speed[i]*dt, self.table_height-bottom)
                self.frames[i][2, 3] += displacement
                if bottom+displacement <= self.table_height+1e-8:
                    self.vertical_speed[i] = 0
        return contacts

    def score(self):
        """Read-only evaluator, never called to select an action or instruction."""
        main = self.frames[1]
        reference = (self.assembly_reference[1] if self.assembly_reference is not None
                     else self.stages[1].target)
        errors = {}
        for part, index in ((0, 4), (2, 7), (3, 9)):
            actual = np.linalg.inv(main) @ self.frames[part]
            target = (self.assembly_reference[part] if self.assembly_reference is not None
                      else self.stages[index].target)
            goal = np.linalg.inv(reference) @ target
            angle = np.degrees(np.arccos(np.clip((np.trace(actual[:3, :3].T @ goal[:3, :3])-1)/2, -1, 1)))
            errors["ABCD"[part]] = [float(np.linalg.norm(actual[:3, 3]-goal[:3, 3])*1000), float(angle)]
        return {
            "held": [None if p is None else "ABCD"[p] for p in self.held],
            "relative_errors_mm_deg": errors,
            "assembled": all(p is None for p in self.held)
                         and all(d <= 1 and a <= 1 for d, a in errors.values()),
        }


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    world = Simulation(args.layout, args.table_height, args.design, args.camera)
    steps = STEPS
    if args.design == "v12" and args.white_grip:
        steps = ((STEPS[0][0], "Grasp the white raised pad on the blue body with the right gripper. Lift the blue body off the table."), *STEPS[1:])
    planner = None
    if args.policy == "vision":
        planner = VisualPlanner(VisionAgent(os.environ["AGENT_CHAT_URL"], os.environ["AGENT_MODEL"],
                                           os.environ.get("AGENT_API_KEY", "")), steps)
    instruction = TOTAL_GOAL if args.policy == "direct" else steps[0][1]
    if args.visual_approach:
        from .visual_pick import approach, move_gripper
        request, images = world.observation(instruction)
        phases = ("approach", "close", "lift") if args.visual_grasp else ("approach",)
        for arm in ((1, 0) if args.dual_pick else (1,)):
            for phase in phases:
                folder = args.out / f"visual_{ARMS[arm]}_{phase}"
                folder.mkdir()
                for name, jpeg in images.items():
                    (folder / f"{name}.jpg").write_bytes(jpeg)
                state = request["observation"]["state"]
                (folder / "state.json").write_text(json.dumps(state, indent=2))
                if phase == "approach":
                    actions, count = approach(request, *world.camera_views()["front"], args.table_height, arm)
                else:
                    target = np.array(state[ARMS[arm]]["position"])
                    if phase == "lift":
                        target[2] += .04
                    actions, count = move_gripper(request, target, .1, arm)
                contacts = world.execute(actions, count)
                (folder / "action.json").write_text(json.dumps(actions[arm].tolist(), indent=2))
                (folder / "contacts.json").write_text(json.dumps(contacts))
                print(json.dumps({"source": "image_guided", "arm": ARMS[arm],
                                  "phase": phase, "contacts": contacts}), flush=True)
                request, images = world.observation(instruction)
        if args.dual_pick:
            instruction = (
                "Keep both grippers closed. Bring the green cover's pivot end next to "
                "the blue body's pivot end. Hold the cover open at a right angle."
                if args.hinge_align else STEPS[2][1]
            )
            if args.arrow_orient:
                instruction = (
                    "Keep both grippers closed and the blue body steady. Rotate the green "
                    "cover in the left gripper so the hinge end faces the matching hinge end "
                    "of the blue body. Use the white arrows as orientation references. "
                    "Keep the cover open. Do not press or release."
                )
        elif args.visual_grasp:
            instruction = (
                "Keep the blue body held in the right gripper. Use the left gripper "
                "to grasp the white raised pad on the green cover and lift the cover."
                if args.cover_probe else
                "Keep the blue main body held steady with the right gripper."
            )
    async with connect(WALLX_URL, additional_headers=headers(args), proxy=None,
                       ping_interval=None, compression=None, max_size=MAX_FRAME_BYTES) as ws:
        metadata = unpack(await asyncio.wait_for(ws.recv(), 90))
        if not isinstance(metadata, dict):
            raise ValueError("Invalid WALLX metadata")
        print("WALLX handshake succeeded", flush=True)
        request, images = world.observation(instruction)
        for step in range(args.chunks+1):
            folder = args.out / f"{step:03}"
            folder.mkdir()
            for name, jpeg in images.items():
                (folder/f"{name}.jpg").write_bytes(jpeg)
            (folder/"state.json").write_text(json.dumps(request["observation"]["state"], indent=2))
            if planner is not None and step:
                instruction = await asyncio.to_thread(planner.decide, request)
            if instruction is None or step == args.chunks:
                break
            request["instruction"] = instruction
            validate_request(request)
            (folder/"request.json").write_text(json.dumps({
                "instruction": instruction, "state": request["observation"]["state"],
            }, indent=2))
            await ws.send(pack(request))
            reply = await asyncio.wait_for(ws.recv(), 90)
            (folder/"wallx.msgpack").write_bytes(reply)
            actions = decode_actions(unpack(reply))
            contacts = world.execute(actions, args.frames)
            report = {"step": step, "contacts": contacts, "right_gripper_frames": world.diagnostics,
                      "end_state": {name: [*world.ee[i], *world.rpy[i], world.opening[i]]
                                    for i, name in enumerate(ARMS)}}
            with (args.out/"results.jsonl").open("a") as output:
                print(json.dumps(report), file=output)
            print(json.dumps(report), flush=True)
            request, images = world.observation(instruction)
        score = world.score()
        score.update(arrow_orient=args.arrow_orient, hinge_align=args.hinge_align, dual_pick=args.dual_pick, cover_probe=args.cover_probe, visual_grasp=args.visual_grasp, visual_approach=args.visual_approach, design=args.design, camera=args.camera, policy=args.policy, white_grip=args.white_grip, layout=args.layout, frames_per_chunk=args.frames,
                     chunks_executed=step, table_height=args.table_height, planner_reported_done=instruction is None)
        (args.out/"summary.json").write_text(json.dumps(score, indent=2))
        print(json.dumps(score), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--policy", choices=("direct", "pick", "vision"), default="direct")
    parser.add_argument("--layout", choices=("original", "reachable"), default="reachable")
    parser.add_argument("--design", choices=("v11", "v12"), default="v11")
    parser.add_argument("--camera", choices=("legacy", "overhead"), default="legacy")
    parser.add_argument("--arrow-orient", action="store_true", help="Probe cover orientation using the white arrows")
    parser.add_argument("--hinge-align", action="store_true", help="Isolate hinge alignment from closing and release")
    parser.add_argument("--dual-pick", action="store_true", help="Use image-guided pickups for both pieces before WALLX hinge probe")
    parser.add_argument("--cover-probe", action="store_true", help="Ask WALLX to pick up the cover after image-guided main pickup")
    parser.add_argument("--visual-grasp", action="store_true", help="Add image-guided close and lift before WALLX hold test")
    parser.add_argument("--visual-approach", action="store_true")
    parser.add_argument("--white-grip", action="store_true")
    parser.add_argument("--table-height", type=float, default=.255)
    parser.add_argument("--frames", type=int, choices=range(1, 32), default=6)
    parser.add_argument("--chunks", type=int, default=8)
    args = parser.parse_args()
    if args.arrow_orient and not args.hinge_align:
        parser.error("--arrow-orient requires --hinge-align")
    if args.hinge_align and not args.dual_pick:
        parser.error("--hinge-align requires --dual-pick")
    if args.dual_pick and (not args.visual_grasp or args.cover_probe):
        parser.error("--dual-pick requires --visual-grasp and excludes --cover-probe")
    if args.cover_probe and not args.visual_grasp:
        parser.error("--cover-probe requires --visual-grasp")
    if args.visual_grasp and not args.visual_approach:
        parser.error("--visual-grasp requires --visual-approach")
    if args.visual_approach and (args.design != "v12" or args.policy != "pick"):
        parser.error("--visual-approach requires v12 pick mode")
    if args.chunks < 1:
        parser.error("Use a positive chunk count")
    if args.policy == "vision" and not all(os.environ.get(k) for k in ("AGENT_CHAT_URL", "AGENT_MODEL")):
        parser.error("Vision policy requires AGENT_CHAT_URL and AGENT_MODEL")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

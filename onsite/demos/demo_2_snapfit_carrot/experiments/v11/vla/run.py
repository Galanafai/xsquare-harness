"""Render v11 CAD and evaluate WALLX in a simplified kinematic workspace."""
import argparse
import asyncio
import base64
from collections import Counter
from dataclasses import dataclass, replace
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request

DESIGN = Path(__file__).resolve().parents[3] / "design" / "v11"
ARMS = ("left_ee", "right_ee")
COLORS = ((80, 176, 91), (54, 122, 213), (240, 147, 51), (152, 92, 180))
# Inverse transforms of the print-oriented STLs, matched against STEP vertices.
PRINT_FRAMES = (
    ((1, 2, 0), (1, 1, 1), (-3.0415, 0, 16.515)),
    ((0, 1, 2), (1, 1, 1), (0, -3.5325, 50)),
    ((0, 2, 1), (1, 1, -1), (-0.2, 0.825, 4.316)),
    ((0, 1, 2), (1, 1, 1), (0, 0, 0)),
)
WORKSPACE = np.array([0.39, 0, 0.29])
GLOBAL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
PRESEAT_INSTRUCTIONS = {
    "seat_core": "Push the held orange slider straight forward along the blue guide until it stops. Then open the left gripper.",
    "seat_pin": "Push the held purple pin straight into the aligned hole until its collar meets the blue body. Then open the left gripper.",
}
TOTAL_GOAL = ("Assemble the green cover and blue main body, insert the orange slider "
              "into the body, then seat the purple locking pin through the aligned holes.")


def rotation(rpy):
    a, b, c = np.cos(rpy)
    d, e, f = np.sin(rpy)
    return np.array([[c*b, c*e*d-f*a, c*e*a+f*d],
                     [f*b, f*e*d+c*a, f*e*a-c*d], [-e, b*d, b*a]])


def pose(matrix=None, shift=(0, 0, 0)):
    result = np.eye(4)
    if matrix is not None:
        result[:3, :3] = matrix
    result[:3, 3] = shift
    return result


def transform(vertices, frame):
    return vertices @ frame[:3, :3].T + frame[:3, 3]


def unit(value):
    return value / np.linalg.norm(value)


def meshes():
    dtype = np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("attr", "<u2")])
    for file, (axes, signs, shift) in zip(sorted((DESIGN / "printing").glob("*.stl")), PRINT_FRAMES, strict=True):
        triangles = np.frombuffer(file.read_bytes(), dtype=dtype, offset=84)["tri"]
        yield ((triangles - shift) * signs)[..., np.argsort(axes)] / 1000


def box(center, half):
    signs = np.array([[-1,-1,-1], [-1,-1,1], [-1,1,-1], [-1,1,1],
                      [1,-1,-1], [1,-1,1], [1,1,-1], [1,1,1]])
    faces = [[0,1,3,2], [4,6,7,5], [0,4,5,1], [2,3,7,6], [0,2,6,4], [1,5,7,3]]
    return (center + signs * half)[np.array([[f[0], f[i], f[i+1]] for f in faces for i in (1,2)])]


def render(scene, eye, target, *, focal=345, fisheye=False, camera_up=(0, 0, 1),
           size=(640, 480)):
    forward = unit(target - eye)
    right = unit(np.cross(forward, camera_up))
    up = np.cross(right, forward)
    width, height = size
    scale = width / 512.0
    image = Image.new("RGB", (width, height), (171, 176, 180))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, int(140 * scale), width, height), fill=(199, 196, 185))
    draw_list = []
    for triangles, color in scene:
        relative = triangles - eye
        depth = relative @ forward
        visible = depth.min(axis=1) > .02
        vertices, depth, relative = triangles[visible], depth[visible], relative[visible]
        x, y = relative @ right, relative @ up
        if fisheye:
            radius = np.hypot(x, y)
            projection = np.arctan2(radius, depth) / np.maximum(radius, 1e-12)
        else:
            projection = 1 / depth
        xy = np.stack((width / 2 + focal * scale * x * projection,
                       height / 2 - focal * scale * y * projection), axis=-1)
        normal = np.cross(vertices[:, 1]-vertices[:, 0], vertices[:, 2]-vertices[:, 0])
        light = .65 + .35 * np.abs(normal @ unit(np.array([-.3, .4, .9]))) / np.maximum(np.linalg.norm(normal, axis=1), 1e-15)
        draw_list.extend(zip(depth.mean(axis=1), xy.tolist(), (light[:, None]*color).astype(int).tolist()))
    for _, pixels, color in sorted(draw_list, key=lambda item: -item[0]):
        draw.polygon([tuple(xy) for xy in pixels], fill=tuple(color))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=88)
    return output.getvalue()


@dataclass(frozen=True)
class Stage:
    name: str
    instruction: str
    part: int
    arm: int
    operation: str
    target: np.ndarray


class Workspace:
    """Rigid attachment and pose gates; ignores contact, forces and robot IK."""

    def __init__(self):
        self.mesh = list(meshes())
        checks = json.loads((DESIGN / "checks/grasp_checks.json").read_text())
        self.grips = np.array([[3, 12, 0], [-12, -12, 0], [1.7, 4.316, 15], [0, 0, 4]]) / 1000
        world = pose(GLOBAL, WORKSPACE)
        assembled = []
        for key in "ABCD":
            frame = np.array(checks["assembly_transforms"][key], float)
            frame[:3, 3] /= 1000
            assembled.append(world @ frame)
        self.frames = []
        for item, xy in zip(checks["table_pickups"], ((.31,.14), (.32,-.13), (.49,.13), (.49,-.12)), strict=True):
            frame = np.array(item["part_rest_transform"], float)
            frame[:3, 3] /= 1000
            frame[:2, 3] += xy
            frame[2, 3] += .255
            self.frames.append(frame)
        self.start = [frame.copy() for frame in self.frames]
        opened = pose(rotation((np.pi/2, 0, 0)), (0, 0, .045)) @ pose(shift=(0, 0, -.045))
        slide_entry = pose(shift=(-.0335, 0, 0)) @ assembled[2]
        pivot_entry = assembled[1].copy()
        self.stages = [
            Stage("pick_main", "Grasp and lift the blue main body with the right gripper.", 1, 1, "pick", self.start[1]),
            Stage("position_main", "Hold the blue main body steady in front of you.", 1, 1, "move", pivot_entry),
            Stage("pick_cover", "Grasp and lift the green cover with the left gripper.", 0, 0, "pick", self.start[0]),
            Stage("engage_pivots", "With the green cover open about 90 degrees, guide its pivots onto the blue body.", 0, 0, "move", world @ opened @ np.linalg.inv(world) @ assembled[0]),
            Stage("close_cover", "Rotate the green cover closed onto the blue main body, then release the cover.", 0, 0, "release", assembled[0]),
            Stage("pick_core", "Grasp and lift the orange slider by its center rib with the left gripper.", 2, 0, "pick", self.start[2]),
            Stage("guide_core", "Feed the orange slider into the open guide of the blue body.", 2, 0, "move", slide_entry),
            Stage("seat_core", "Push the orange slider fully into the blue body and release it.", 2, 0, "release", assembled[2]),
            Stage("pick_pin", "Grasp and lift the purple pin by its long flat grip with the left gripper.", 3, 0, "pick", self.start[3]),
            Stage("seat_pin", "Align the purple pin with the lower hole in the blue body, insert it fully, and release it.", 3, 0, "release", assembled[3]),
        ]
        self.ee = [np.array([.28, .16, .37]), np.array([.28, -.16, .37])]
        self.rpy = [np.zeros(3), np.zeros(3)]
        self.opening = [.9, .9]
        self.held = [None, None]
        self.part_from_ee = [None, None]

    def tool(self, arm):
        return pose(rotation(self.rpy[arm]), self.ee[arm])

    def attach(self, arm, part):
        self.held[arm] = part
        self.part_from_ee[arm] = np.linalg.inv(self.tool(arm)) @ self.frames[part]

    def seed(self, index):
        for stage in self.stages[:index]:
            self.frames[stage.part] = stage.target.copy()
            if stage.operation == "release":
                self.held[stage.arm] = None
                self.opening[stage.arm] = .9
            else:
                self.ee[stage.arm] = transform(self.grips[stage.part], stage.target) + [0, 0, .008]
                self.opening[stage.arm] = .1
                self.attach(stage.arm, stage.part)

    def seed_near(self, stage):
        arm = stage.arm
        if stage.operation == "pick":
            self.ee[arm] = transform(self.grips[stage.part], self.frames[stage.part]) + [0, 0, .035]
        else:
            self.frames[stage.part] = stage.target.copy()
            self.frames[stage.part][:3, 3] += [-.018, 0, .012]
            self.ee[arm] = transform(self.grips[stage.part], self.frames[stage.part]) + [0, 0, .008]
            self.attach(arm, stage.part)

    def part_scene(self):
        return [(transform(mesh, frame), color) for mesh, frame, color in zip(self.mesh, self.frames, COLORS)]

    def camera_views(self):
        target = np.array([.40, 0, .26])
        cameras = {"front": (np.array([.02, 0, .59]), target)}
        for arm, name in enumerate(("left_wrist", "right_wrist")):
            camera = transform(np.array([-.045, 0, .07]), self.tool(arm))
            look = transform(np.array([.065, 0, -.09]), self.tool(arm))
            if np.linalg.norm(np.cross(look-camera, [0, 0, 1])) < 1e-6:
                look[0] += .001
            cameras[name] = camera, look
        return cameras

    def observation(self, instruction):
        scene = self.part_scene()
        for arm in range(2):
            gap = .004 + .024 * np.clip(self.opening[arm] / 1.526, 0, 1)
            triangles = np.concatenate([box(np.array([0, side*gap, -.005]), (.010, .003, .013)) for side in (-1, 1)])
            scene.append((transform(triangles, self.tool(arm)), (55, 59, 65)))
        cameras = self.camera_views()
        images = {name: render(scene, *view) for name, view in cameras.items()}
        request = {
            "instruction": instruction, "normalization": "provided", "embodiment": "quanta_x1_pro/gripper-g",
            "observation": {
                "images": {name: base64.b64encode(jpeg).decode("ascii") for name, jpeg in images.items()},
                "state": {name: {"position": self.ee[i].tolist(), "rotation_rpy": self.rpy[i].tolist(),
                                 "gripper": self.opening[i]} for i, name in enumerate(ARMS)},
            },
        }
        return request, images

    def errors(self, stage):
        current = self.frames[stage.part]
        relative = current[:3, :3].T @ stage.target[:3, :3]
        return (float(np.linalg.norm(current[:3, 3] - stage.target[:3, 3])),
                float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2, -1, 1)))))

    def apply(self, actions, stage, frames, *, hold_other=False, snap_release=True, finish_early=True):
        arm, part = stage.arm, stage.part
        nearest = float("inf")
        for index in range(min(frames, len(actions[0]))):
            was_held = self.held[arm] == part
            for i in (range(2) if not hold_other else (arm,)):
                self.ee[i], self.rpy[i], self.opening[i] = actions[i][index, :3], actions[i][index, 3:6], float(actions[i][index, 6])
                if self.held[i] is not None:
                    self.frames[self.held[i]] = self.tool(i) @ self.part_from_ee[i]
            gap = float(np.linalg.norm(self.ee[arm] - transform(self.grips[part], self.frames[part])))
            nearest = min(nearest, gap)
            grasp_radius = .018 if snap_release else .010
            if stage.operation == "pick" and self.held[arm] is None and gap <= grasp_radius and self.opening[arm] <= .25:
                self.attach(arm, part)
            if stage.operation == "pick" and self.held[arm] == part and self.opening[arm] < .55 and self.frames[part][2, 3] - self.start[part][2, 3] >= .015:
                return True, nearest, index+1
            position, angle = self.errors(stage)
            at_target = (position <= .012 and angle <= 20) if snap_release else (position <= .001 and angle <= 1)
            for i in (range(2) if not hold_other else (arm,)):
                if self.opening[i] >= .55:
                    self.held[i] = None
            if finish_early and stage.operation == "move" and self.held[arm] == part and at_target:
                return True, nearest, index+1
            if stage.operation == "release" and was_held and self.held[arm] is None and at_target:
                if snap_release:
                    self.frames[part] = stage.target.copy()
                return True, nearest, index+1
        return False, nearest, min(frames, len(actions[0]))


def decode_actions(reply):
    values = []
    for arm in ARMS:
        data = reply["actions"][arm]
        position, rpy, gripper = (np.asarray(data[key], dtype=float) for key in ("position", "rotation_rpy", "gripper"))
        if position.shape != (32, 3) or rpy.shape != (32, 3) or gripper.shape not in ((32,), (32, 1)):
            raise ValueError("Unexpected WALLX action shape")
        block = np.column_stack((position, rpy, gripper))
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite WALLX action")
        values.append(block)
    return values


def headers(args):
    path = os.environ.get("WALLX_HEADERS_FILE")
    if path:
        return json.loads(Path(path).read_text())
    token = os.environ.get("WALLX_API_KEY")
    if not token and args.guide_key:
        if WALLX_URL != "wss://maas-api.x2robot.com/v1/vla/wallx":
            raise ValueError("The organizer guide key is only for the official endpoint")
        import re
        import zipfile

        with zipfile.ZipFile(args.guide_key) as document:
            xml = document.read("word/document.xml").decode()
        text = re.sub(r"<[^>]+>", "", xml.replace("</w:p>", "\n"))
        match = re.search(r"^Key:\s*(\S+)\s*$", text, flags=re.MULTILINE)
        if match and "REDACTED" not in match[1]:
            token = match[1]
        else:
            raise ValueError("No usable WALLX key in local guide")
    return {"Authorization": f"Bearer {token}"} if token else {}


async def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    world = Workspace()
    if args.hybrid:
        from .hybrid import approach_grasp, approach_seat, execute_waypoint, model_prefix, recover, state_vector

    actions_by_source = Counter()
    passes_by_source = Counter()

    def log_result(log):
        actions_by_source[log["source"]] += 1
        if log["passed"]:
            passes_by_source[log["source"]] += 1
        with (args.out / "results.jsonl").open("a") as output:
            print(json.dumps(log), file=output)
        print(json.dumps(log), flush=True)

    async def evaluate(ws, index, world, budget, prefix):
        stage = world.stages[index]
        if args.pregrasp and prefix == "closed" and stage.operation == "pick":
            approach_grasp(world, stage)
            log_result({"mode": prefix, "stage": stage.name, "source": "cad_approach", "passed": False})
        instruction = TOTAL_GOAL if args.direct else stage.instruction
        if args.preseat and prefix == "closed" and stage.name in PRESEAT_INSTRUCTIONS:
            if approach_seat(world, stage):
                if not args.direct:
                    instruction = PRESEAT_INSTRUCTIONS[stage.name]
                log_result({"mode": prefix, "stage": stage.name, "source": "cad_preseat", "passed": False})
        for step in range(budget):
            folder = args.out / f"{prefix}_{stage.name}_{step:02}"
            folder.mkdir(exist_ok=True)
            request, images = world.observation(instruction)
            validate_request(request)
            for name, jpeg in images.items():
                (folder / f"{name}.jpg").write_bytes(jpeg)
            observation = {**request, "observation": {"state": request["observation"]["state"]}}
            (folder / "observation.json").write_text(json.dumps(observation, indent=2))
            if ws is None:
                return False
            await ws.send(pack(request))
            response = await asyncio.wait_for(ws.recv(), timeout=90)
            if not isinstance(response, bytes):
                raise ValueError("WALLX returned a text frame instead of binary actions")
            (folder / "wallx.msgpack").write_bytes(response)
            actions = decode_actions(unpack(response))
            before = world.errors(stage)
            if args.hybrid:
                prefix_choice = model_prefix(world, actions, stage, args.frames)
                if prefix_choice:
                    success, nearest, executed = world.apply(
                        actions, stage, prefix_choice[1], hold_other=True, snap_release=False,
                    )
                else:
                    success, nearest, executed = False, None, 0
            else:
                success, nearest, executed = world.apply(actions, stage, args.frames)
            position, angle = world.errors(stage)
            log = {
                "mode": prefix, "stage": stage.name, "step": step, "passed": success,
                "source": "wallx_active_arm" if args.hybrid and executed else ("wallx" if executed else "rejected_wallx"),
                "frames_received": len(actions[0]), "frames_executed": executed,
                "nearest_tcp_to_grip_mm": round(nearest*1000, 1) if nearest is not None else None,
                "part_target_initial_position_error_mm": round(before[0]*1000, 1),
                "part_target_position_error_mm": round(position*1000, 1),
                "part_target_rotation_error_deg": round(angle, 1),
                "delta_mm": [np.round((a - np.array(request["observation"]["state"][name]["position"]))*1000, 1).tolist() for a, name in zip(world.ee, ARMS)] if executed else None,
                "predicted_gripper_range": [[round(float(a[:, 6].min()), 3), round(float(a[:, 6].max()), 3)] for a in actions],
            }
            log_result(log)
            if success:
                return True
            if args.hybrid and not executed and step > 0:
                break
        if args.hybrid and prefix == "closed":
            success = recover(world, stage)
            position, angle = world.errors(stage)
            log_result({
                "mode": prefix, "stage": stage.name, "source": "cad_recovery", "passed": success,
                "part_target_position_error_mm": round(position*1000, 3),
                "part_target_rotation_error_deg": round(angle, 3),
            })
            return success
        return False

    if args.render_only:
        for index in range(len(world.stages)):
            seeded = Workspace()
            seeded.seed(index)
            await evaluate(None, index, seeded, 1, "probe")
        return
    if (args.out / "results.jsonl").exists():
        raise ValueError("Use a fresh output directory for each experiment")
    settings = {name: getattr(args, name) for name in (
        "mode", "chunks", "probe_chunks", "frames", "direct", "hybrid", "pregrasp", "preseat",
    )}
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    async with connect(WALLX_URL, additional_headers=headers(args), proxy=None,
                       ping_interval=None, compression=None, max_size=MAX_FRAME_BYTES) as ws:
        metadata = unpack(await asyncio.wait_for(ws.recv(), timeout=90))
        if not isinstance(metadata, dict):
            raise ValueError("Invalid WALLX metadata")
        print("WALLX handshake succeeded", flush=True)
        if args.mode in ("closed", "both"):
            passed_stages = []
            for index, stage in enumerate(world.stages):
                if not await evaluate(ws, index, world, args.chunks, "closed"):
                    break
                passed_stages.append(stage.name)
            final_stages = [world.stages[i] for i in (4, 1, 7, 9)]
            if args.hybrid and len(passed_stages) == len(world.stages):
                support = replace(world.stages[1], name="release_main_support", operation="release")
                target = state_vector(world, support.arm)
                target[-1] = .9
                released, _, _ = execute_waypoint(world, support, target)
                log_result({"mode": "closed", "stage": support.name,
                            "source": "cad_recovery", "passed": released})
            final_errors = {stage.name: world.errors(stage) for stage in final_stages}
            assembled = (len(passed_stages) == len(world.stages)
                         and (not args.hybrid or all(part is None for part in world.held))
                         and all(distance <= .001 and angle <= 1 for distance, angle in final_errors.values()))
            summary = {"passed_stages": passed_stages, "assembled_within_1mm_1deg": assembled,
                       "final_errors_mm_deg": {name: [distance*1000, angle]
                                               for name, (distance, angle) in final_errors.items()}}
            summary["actions_by_source"] = dict(actions_by_source)
            summary["passes_by_source"] = dict(passes_by_source)
            summary["held_parts"] = [None if part is None else "ABCD"[part] for part in world.held]
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
            _, images = world.observation(TOTAL_GOAL)
            for name, jpeg in images.items():
                (args.out / f"final_{name}.jpg").write_bytes(jpeg)
        if args.mode in ("probe", "both"):
            for index in range(len(world.stages)):
                seeded = Workspace()
                seeded.seed(index)
                if args.near:
                    seeded.seed_near(seeded.stages[index])
                await evaluate(ws, index, seeded, args.probe_chunks, "near" if args.near else "probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("closed", "probe", "both"), default="both")
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--probe-chunks", type=int, default=1)
    parser.add_argument("--frames", type=int, choices=range(1, 32), default=6)
    parser.add_argument("--hybrid", action="store_true", help="Simulation only: screen WALLX proposals and recover with CAD waypoints")
    parser.add_argument("--preseat", action="store_true", help="Position slider and pin 10 mm short before WALLX seating")
    parser.add_argument("--pregrasp", action="store_true", help="Use CAD for open-jaw approach before testing WALLX grasp")
    parser.add_argument("--near", action="store_true", help="Start each probe close to its target")
    parser.add_argument("--direct", action="store_true", help="Send the total goal instead of staged instructions")
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--guide-key", type=Path, help="Read the organizer's WALLX Key field from a private local DOCX")
    args = parser.parse_args()
    if (args.pregrasp or args.preseat) and not args.hybrid:
        parser.error("--pregrasp and --preseat require --hybrid")
    if args.hybrid and args.mode != "closed":
        parser.error("--hybrid requires --mode closed")
    if min(args.chunks, args.probe_chunks) < 1:
        parser.error("Chunk budgets must be positive")
    try:
        asyncio.run(run(args))
    except InvalidStatus as error:
        parser.exit(1, f"WALLX handshake rejected (HTTP {error.response.status_code})\n")
    except (ValueError, KeyError, OSError, TimeoutError) as error:
        parser.exit(1, f"WALLX experiment stopped ({type(error).__name__})\n")


if __name__ == "__main__":
    main()

"""Full v12 SnapFit Carrot assembly with the live WALLX model in the loop.

Scene (all geometry from ``design/v12_trial200``, robot from the official
``ex001_6r.usd`` G-gripper asset):

* main body clamped in a jig above the table - the design instructions describe
  the real assembly as holding both pieces, and every part keeps its real
  assembly degree of freedom;
* cover on its CAD pivot (a 180 deg turn about the axis through (6.733, 0) mm),
  open 75 deg, with a weak detent spring and pivot friction;
* core on a prismatic guide along the body axis, pulled out 69 mm - the design's
  checked release pose;
* integrated pin on a prismatic hole along its own axis, pulled out 45 mm.

Three stages, each closed loop: cover, core, pin. Every cycle asks the live
model for a 32-frame chunk and arbitrates on measured progress along the stage's
motion. Accepted chunks are executed; rejected ones are recorded and the harness
executes a bounded step instead. Success requires all three joints at their
assembled value after release.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_vla \
      --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/assemble --video
"""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from . import sim_robot
from .run import headers, rotation
from .sim_robot import Robot, VIEWS, encode_video, jpeg, resolve_usd, shift_chunk


def rigid(matrix, shift):
    result = np.eye(4)
    result[:3, :3] = matrix
    result[:3, 3] = shift
    return result


def inverse(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return result


def part_pose(robot, name):
    body = robot.data.body(name)
    return rigid(body.xmat.reshape(3, 3), body.xpos)


class Stage:
    """One assembly motion: a joint to drive and a grasp to hold."""

    def __init__(self, name, part, joint, target, instruction, start, approach_pitch=35.0,
                 approach_yaw=0.0, standoff=0.085):
        self.name = name
        self.part = part
        self.joint = joint                  # joint name in the model
        self.target = target                # assembled qpos value
        self.start = start                  # value the jig holds before the stage
        self.instruction = instruction
        self.approach_pitch = approach_pitch
        self.approach_yaw = approach_yaw
        self.standoff = standoff
        self.offset = None
        self.address = None
        self.axis = None


class Assembler:
    def __init__(self, robot, recorder, arm="right"):
        self.robot = robot
        self.recorder = recorder
        self.arm = arm
        # Order matters in this model: the core travels inside the body shell, so
        # inserting it after the cover is shut pushes the cover open. Seat the
        # core first, close the cover over it, then fit the locking pin.
        self.stages = [
            Stage("core", "orange", "orange_slide", 0.0,
                  "Push the orange slider all the way into the blue body.",
                  sim_robot.CORE_START_MM / 1000, approach_pitch=35.0),
            Stage("pin", "purple", "purple_slide", 0.0,
                  "Push the purple pin into the hole until it stops.",
                  sim_robot.PIN_START_MM / 1000, approach_pitch=35.0),
            Stage("cover", "green", "cover_hinge", 0.0,
                  "Close the green cover onto the blue body and let go.",
                  sim_robot.COVER_OPEN, approach_pitch=20.0),
        ]
        for stage in self.stages:
            joint = robot.model.joint(stage.joint)
            stage.address = joint.qposadr[0]
            stage.axis = joint.axis.copy()
        self.current = None
        self._steps = 0
        # The jig holds every part at its start position until that part's own
        # stage drives it. Without this the weak detents let the cover drift shut
        # and the pin slide into its hole before the gripper ever arrives, which
        # would make the insertion look free.
        self.pinned = {stage.address: stage.start for stage in self.stages}
        for stage in self.stages:
            robot.data.qpos[stage.address] = stage.start
        mj.mj_forward(robot.model, robot.data)

    # -- helpers ------------------------------------------------------------
    def step(self, count=1, every=3):
        """Advance the sim; capture on a global counter, not per call.

        Capturing per call made single-step servo loops render a full frame set
        every step, which is what made a three-stage assembly take tens of
        minutes.
        """
        for _ in range(count):
            for address, value in self.pinned.items():
                self.robot.data.qpos[address] = value
            self.robot.step(1)
            self._steps += 1
            if self._steps % every == 0:
                self.recorder.capture(stage=self.current.name if self.current else "idle")

    def joint_pose(self, stage):
        """World pose of the part at the stage's current joint value."""
        return part_pose(self.robot, stage.part)

    def set_joint(self, stage, value):
        self.robot.data.qpos[stage.address] = value
        mj.mj_forward(self.robot.model, self.robot.data)

    def value(self, stage):
        return float(self.robot.data.qpos[stage.address])

    def progress(self, stage):
        return abs(self.value(stage) - stage.target)

    def done(self, stage):
        return self.progress(stage) < (math.radians(4.0) if stage.joint == "cover_hinge" else 0.004)

    def tool_for(self, stage, value):
        """Gripper pose that keeps the hold on the part at joint ``value``."""
        old = self.value(stage)
        self.set_joint(stage, value)
        pose = part_pose(self.robot, stage.part) @ inverse(stage.offset)
        self.set_joint(stage, old)
        return pose

    def servo_tcp(self, point, orientation, opening=None, steps=140, tolerance=0.0015):
        tcp = np.asarray(point, float)
        for _ in range(steps):
            self.robot.ik(self.arm, tcp, orientation, 40, restarts=0)
            for address, actuator in zip(self.robot.joint_q[self.arm], self.robot.arm_act[self.arm]):
                self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
            if opening is not None:
                self.robot.set_opening(self.arm, opening)
            self.step(1)
            if self.robot.ik_error_mm(self.arm, tcp) < tolerance * 1000:
                break

    # -- per stage ----------------------------------------------------------
    def part_centre(self, name):
        body = self.robot.model.body(name).id
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for geom in range(self.robot.model.ngeom):
            if self.robot.model.geom_bodyid[geom] != body:
                continue
            mesh = self.robot.model.geom_dataid[geom]
            start = self.robot.model.mesh_vertadr[mesh]
            count = self.robot.model.mesh_vertnum[mesh]
            matrix = self.robot.data.geom_xmat[geom].reshape(3, 3)
            points = self.robot.model.mesh_vert[start:start + count] @ matrix.T + self.robot.data.geom_xpos[geom]
            low = np.minimum(low, points.min(axis=0))
            high = np.maximum(high, points.max(axis=0))
        return (low + high) / 2

    def grasp(self, stage):
        self.current = stage
        target = self.part_centre(stage.part)
        orientation = rotation(np.array([0.0, math.radians(stage.approach_pitch),
                                        math.radians(stage.approach_yaw)]))
        approach = orientation @ np.array([1.0, 0, 0])
        self.servo_tcp(target - approach * stage.standoff + np.array([0, 0, 0.04]),
                       orientation, opening=1.15, steps=120)
        self.servo_tcp(target - approach * stage.standoff, orientation, opening=1.15, steps=80)
        self.servo_tcp(target, orientation, opening=1.15, steps=80)
        self.servo_tcp(target, orientation, opening=0.25, steps=50)
        tool = rigid(self.robot.wire_pose(self.arm)[1], self.robot.wire_pose(self.arm)[0])
        stage.offset = inverse(tool) @ part_pose(self.robot, stage.part)

    def drive(self, stage, delta):
        """Advance the stage joint by ``delta`` and keep the gripper on the part."""
        self.pinned.pop(stage.address, None)
        start = self.value(stage)
        steps = max(8, int(abs(delta) / (0.002 if stage.joint != "cover_hinge" else math.radians(0.8))))
        for index in range(1, steps + 1):
            value = start + delta * index / steps
            value = min(value, stage.target) if stage.joint != "cover_hinge" else min(value, stage.target)
            pose = self.tool_for(stage, value)
            tcp = pose[:3, 3] + pose[:3, :3] @ sim_robot.TCP
            self.robot.ik(self.arm, tcp, pose[:3, :3], 40, restarts=0)
            for address, actuator in zip(self.robot.joint_q[self.arm], self.robot.arm_act[self.arm]):
                self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
            self.robot.set_opening(self.arm, self.robot.opening[self.arm])
            self.robot.data.qpos[stage.address] = value
            mj.mj_forward(self.robot.model, self.robot.data)
            self.step(1)

    def release(self, stage):
        self.current = stage
        tcp = self.robot.data.site(f"{self.arm}_tcp").xpos.copy()
        orientation = self.robot.wire_pose(self.arm)[1]
        self.servo_tcp(tcp + np.array([0, 0, 0.08]), orientation, opening=1.4, steps=90)


def chunk_progress(actions, arm_index, direction):
    frames = actions[arm_index]
    delta = frames[min(5, len(frames) - 1), :3] - frames[0, :3]
    return float(delta @ direction)


def stage_direction(assembler, stage):
    """World direction a correct stage motion moves the gripper."""
    old = assembler.value(stage)
    probe = stage.target if abs(stage.target - old) > 1e-9 else old + 0.01
    pose_a = assembler.tool_for(stage, old)
    pose_b = assembler.tool_for(stage, probe)
    delta = pose_b[:3, 3] - pose_a[:3, 3]
    norm = np.linalg.norm(delta)
    return delta / norm if norm > 1e-9 else np.array([0.0, 0.0, 1.0])


async def run(args):
    usd = resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = Robot(usd, args.out, two_parts=True, four_parts=True, part_y=args.part_y,
                  home_y=args.home_y, table=args.table, home_x=args.home_x, home_z=args.home_z,
                  home_pitch=args.home_pitch, upright=False, hinge=True,
                  fixture=np.array([args.fixture_x, args.fixture_y, args.fixture_z, 1, 0, 0, 0]))
    recorder = sim_robot.Recorder(robot, args.out, args.video)
    assembler = Assembler(robot, recorder, args.arm)
    recorder.capture(stage="start", force=True)
    recorder.write()

    settings = {
        "robot_asset": usd.name,
        "robot_sha256": sim_robot.EX001_SHA,
        "parts": list(robot.props),
        "scene": "v12 four-part set on the real CAD joints, clamped in a jig",
        "fixture": [args.fixture_x, args.fixture_y, args.fixture_z],
        "stages": [{"name": stage.name, "joint": stage.joint, "start": assembler.value(stage),
                    "target": stage.target} for stage in assembler.stages],
        "table_height": args.table,
        "control": "live WALLX chunk arbitration; harness step when a chunk shows no progress",
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    url = args.relay or WALLX_URL
    totals = {"model_chunks": 0, "accepted": 0, "rejected": 0}
    per_stage = {}

    for stage in assembler.stages:
        assembler.current = stage
        if assembler.done(stage):
            continue
        assembler.grasp(stage)
        recorder.capture(stage=f"{stage.name}: grasped", force=True)
        recorder.write()
        direction = stage_direction(assembler, stage)
        accepted = rejected = 0
        print(f"[{stage.name}] grasped at {assembler.value(stage):+.4f}; pushing along "
              f"{np.round(direction, 2)}", flush=True)
        for cycle in range(args.chunks):
            if assembler.done(stage):
                break
            # A fresh connection per cycle: the harness steps block the process
            # long enough to starve the service keepalive on a persistent socket.
            try:
                async with connect(url, additional_headers={} if args.relay else headers(args),
                                   proxy=None, ping_interval=None, compression=None,
                                   max_size=MAX_FRAME_BYTES) as ws:
                    unpack(await asyncio.wait_for(ws.recv(), 120))
                    images = robot.images()
                    request = {
                        "instruction": stage.instruction,
                        "normalization": "provided",
                        "embodiment": "quanta_x1_pro/gripper-g",
                        "observation": {
                            "images": {name: base64.b64encode(jpeg(images[name])).decode()
                                       for name in VIEWS},
                            "state": robot.state(),
                        },
                    }
                    validate_request(request)
                    await ws.send(pack(request))
                    reply = unpack(await asyncio.wait_for(ws.recv(), 120))
                    if isinstance(reply, dict) and "error" in reply:
                        raise RuntimeError(f"WALLX error: {reply['error']}")
            except (ConnectionClosed, RuntimeError) as error:
                print(f"[{stage.name}] model call failed ({type(error).__name__}); "
                      f"harness continues", flush=True)
                reply = None
            totals["model_chunks"] += 1
            before = assembler.value(stage)
            progress = 0.0
            if reply is not None:
                actions = sim_robot.decode_actions(reply)
                progress = chunk_progress(actions, 0 if args.arm == "left" else 1, direction)
            if reply is not None and abs(progress) > args.min_progress \
                    and np.sign(progress) == np.sign(stage.target - before):
                accepted += 1
                for index in range(args.frames):
                    robot.execute(actions, index)
                    assembler.current = stage
                    recorder.capture(stage=f"{stage.name}: vla",
                                     force=(index == args.frames - 1))
                recorder.write()
                print(f"[{stage.name}] cycle {cycle + 1}: chunk accepted "
                      f"({progress * 1000:+.1f} mm) -> {assembler.value(stage):+.4f}", flush=True)
            else:
                rejected += 1
                step = args.step_mm if stage.joint != "cover_hinge" else math.radians(args.step_deg)
                delta = math.copysign(step, stage.target - before)
                assembler.drive(stage, delta)
                recorder.write()
                print(f"[{stage.name}] cycle {cycle + 1}: chunk rejected "
                      f"({progress * 1000:+.1f} mm); harness -> {assembler.value(stage):+.4f}", flush=True)
            if rejected >= args.max_rejects and abs(assembler.value(stage) - before) < 1e-6:
                print(f"[{stage.name}] stalled; stopping", flush=True)
                break
        assembler.release(stage)
        recorder.capture(stage=f"{stage.name}: released", force=True)
        recorder.write()
        totals["accepted"] += accepted
        totals["rejected"] += rejected
        per_stage[stage.name] = {
            "chunks_accepted": accepted,
            "chunks_rejected": rejected,
            "final_value": assembler.value(stage),
            "target": stage.target,
            "done": assembler.done(stage),
        }
        print(f"[{stage.name}] done={assembler.done(stage)} value={assembler.value(stage):+.4f}",
              flush=True)

    assembler.current = None
    by_name = {stage.name: stage for stage in assembler.stages}
    recorder.capture(stage="final", force=True)
    recorder.write()
    summary = {
        **settings,
        "frames": recorder.frames,
        **totals,
        "stages_result": per_stage,
        "final_state": {
            "cover_angle_deg": math.degrees(assembler.value(by_name["cover"])),
            "core_offset_mm": assembler.value(by_name["core"]) * 1000,
            "pin_offset_mm": assembler.value(by_name["pin"]) * 1000,
        },
        "assembled": all(assembler.done(stage) for stage in assembler.stages),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in
                      ("model_chunks", "accepted", "rejected", "final_state", "assembled")}, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / ASSEMBLY / OFFICIAL X2REAL G-GRIPPER + LIVE WALLX")
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--chunks", type=int, default=9, help="model cycles per stage")
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--step-mm", type=float, default=12.0, help="harness push per rejected chunk (mm)")
    parser.add_argument("--step-deg", type=float, default=12.0, help="harness cover rotation per rejected chunk")
    parser.add_argument("--min-progress", type=float, default=.003)
    parser.add_argument("--max-rejects", type=int, default=10)
    parser.add_argument("--part-y", type=float, default=.10)
    parser.add_argument("--home-y", type=float, default=.14)
    parser.add_argument("--home-x", type=float, default=.24)
    parser.add_argument("--home-z", type=float, default=.40)
    parser.add_argument("--home-pitch", type=float, default=35.0)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--fixture-x", type=float, default=.36)
    parser.add_argument("--fixture-y", type=float, default=-.04)
    parser.add_argument("--fixture-z", type=float, default=.16)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

"""VLA-driven v12 cover closure on the real CAD hinge, with the official G-gripper.

Scene: the four real v12 parts from ``design/v12_trial200`` (cover, main body,
core, integrated pin), lying on the table grip-pads-up as the design
instructions prescribe. The cover is attached to the main body on its actual
pivot axis - the v12 assembly transform is a 180 deg turn about the vertical
axis through (6.733, 0) mm, so the simulated hinge is that axis and the closing
motion is one degree of freedom.

Task: grasp the cover's free edge and rotate it shut.

Every cycle asks the live WALLX model for a 32-frame chunk with the current
three cameras and arm state, then arbitrates on measured progress:

* the chunk is executed when it moves the gripper along the closure tangent,
* otherwise the harness executes its own bounded arc step and records the chunk
  as rejected.

The summary reports the accepted/rejected chunk counts and the hinge angle
before and after release, so a passing video cannot hide a model that never
contributed.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.close_cover_vla \
      --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/cover-vla --video
"""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path

import numpy as np
import mujoco as mj
from websockets.asyncio.client import connect

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from . import sim_robot
from .sim_robot import Robot, VIEWS, encode_video, jpeg, resolve_usd, shift_chunk
from .run import headers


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


def axis_angle(axis, angle):
    x, y, z = axis / np.linalg.norm(axis)
    c, s, k = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    return np.array([
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ])


def rotate_about(pose, axis, point, angle):
    """Rotate a rigid pose by ``angle`` about the line (point, axis)."""
    rotation_ = axis_angle(axis, angle)
    pivot = rigid(np.eye(3), point)
    return pivot @ rigid(rotation_, np.zeros(3)) @ inverse(pivot) @ pose


def frame_from(approach, up_hint):
    """Rotation whose +X axis is ``approach`` (MuJoCo camera-free convention)."""
    x = np.asarray(approach, float)
    x /= np.linalg.norm(x)
    y = np.cross(up_hint, x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


class CoverTask:
    def __init__(self, robot, recorder, arm="right"):
        self.robot = robot
        self.recorder = recorder
        self.arm = arm
        self.axis = robot.hinge_axis_world()
        self.point = robot.hinge_point_world()
        self.offset = None
        self.stage = "idle"
        self.pin = None

    # -- geometry -----------------------------------------------------------
    def cover_points(self):
        body = self.robot.model.body("green").id
        points = []
        for geom in range(self.robot.model.ngeom):
            if self.robot.model.geom_bodyid[geom] != body:
                continue
            mesh = self.robot.model.geom_dataid[geom]
            start = self.robot.model.mesh_vertadr[mesh]
            count = self.robot.model.mesh_vertnum[mesh]
            matrix = self.robot.data.geom_xmat[geom].reshape(3, 3)
            points.append(self.robot.model.mesh_vert[start:start + count] @ matrix.T
                          + self.robot.data.geom_xpos[geom])
        return np.concatenate(points)

    def free_edge(self):
        """Point on the cover farthest from the hinge axis, at the axial centre."""
        points = self.cover_points()
        relative = points - self.point
        axial = relative @ self.axis
        radial_vectors = relative - np.outer(axial, self.axis)
        radius = np.linalg.norm(radial_vectors, axis=1)
        middle = np.abs(axial - axial.mean()) < 0.02
        candidates = np.where(middle)[0]
        return points[candidates[np.argmax(radius[candidates])]]

    def hinge_angle(self):
        return float(self.robot.data.qpos[self.robot.cover])

    def closed(self):
        return abs(math.degrees(self.hinge_angle())) < 6.0

    def tool(self):
        position, orientation = self.robot.wire_pose(self.arm)
        return rigid(orientation, position)

    # -- motions ------------------------------------------------------------
    def step(self, count=1, every=8):
        for index in range(count):
            if self.pin is not None:
                self.robot.data.qpos[self.robot.cover] = self.pin
            self.robot.step(1)
            if index % every == 0:
                self.recorder.capture(stage=self.stage)

    def servo_tcp(self, point, orientation, opening=None, steps=140, tolerance=0.0015):
        """Drive the *fingertip* (TCP) to ``point``; the base sits TCP behind it."""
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

    def approach(self):
        """Servo to the rim of the open cover and close the fingers on it."""
        edge = self.free_edge()
        radial = edge - self.point
        radial -= self.axis * (radial @ self.axis)
        radial /= np.linalg.norm(radial)
        orientation = frame_from(-radial, self.axis)       # approach from outside
        self.grasp_orientation = orientation
        self.grasp_point = edge + radial * 0.004
        self.stage = "approach cover rim"
        self.servo_tcp(self.grasp_point - orientation @ sim_robot.TCP * 0.0 + radial * 0.085
                       + np.array([0, 0, 0.03]), orientation, opening=1.15, steps=260)
        self.servo_tcp(self.grasp_point + radial * 0.085, orientation, opening=1.15, steps=140)
        self.stage = "grasp cover rim"
        self.servo_tcp(self.grasp_point, orientation, opening=1.15, steps=160)
        self.servo_tcp(self.grasp_point, orientation, opening=0.30, steps=90)
        self.offset = inverse(self.tool()) @ self.cover_pose()
        return self.grasp_point

    def cover_pose(self):
        body = self.robot.data.body("green")
        return rigid(body.xmat.reshape(3, 3), body.xpos)

    def tool_for_angle(self, angle):
        """Gripper pose that keeps the same hold on the cover at ``angle``."""
        was = self.hinge_angle()
        self.robot.data.qpos[self.robot.cover] = angle
        mj.mj_forward(self.robot.model, self.robot.data)
        pose = self.cover_pose() @ inverse(self.offset)
        self.robot.data.qpos[self.robot.cover] = was
        mj.mj_forward(self.robot.model, self.robot.data)
        return pose

    def swing(self, target, steps=90):
        """Drive the real hinge to ``target`` and keep the gripper on the cover."""
        start = self.hinge_angle()
        for index in range(1, steps + 1):
            angle = start + (target - start) * index / steps
            pose = self.tool_for_angle(angle)
            tcp = pose[:3, 3] + pose[:3, :3] @ sim_robot.TCP
            self.robot.ik(self.arm, tcp, pose[:3, :3], 40, restarts=0)
            for address, actuator in zip(self.robot.joint_q[self.arm], self.robot.arm_act[self.arm]):
                self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
            self.robot.set_opening(self.arm, self.robot.opening[self.arm])
            self.robot.data.qpos[self.robot.cover] = angle
            mj.mj_forward(self.robot.model, self.robot.data)
            self.step(1)

    def push(self, direction, distance, orientation, steps=60):
        """Advance the fingertips along ``direction`` to push the cover shut."""
        start = self.robot.data.site(f"{self.arm}_tcp").xpos.copy()
        targets = np.linspace(start, start + direction * distance, 6)[1:]
        for point in targets:
            self.servo_tcp(point, orientation, opening=0.9, steps=steps)

    def release(self):
        self.stage = "release cover"
        tcp = self.robot.data.site(f"{self.arm}_tcp").xpos.copy()
        self.servo_tcp(tcp + np.array([0, 0, 0.09]), self.tool()[:3, :3], opening=1.4, steps=200)


def tangent_progress(actions, arm_index, tangent):
    frames = actions[arm_index]
    delta = frames[min(5, len(frames) - 1), :3] - frames[0, :3]
    return float(delta @ tangent)


async def run(args):
    usd = resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = Robot(usd, args.out, two_parts=True, four_parts=True, part_y=args.part_y,
                  home_y=args.home_y, table=args.table, home_x=args.home_x, home_z=args.home_z,
                  home_pitch=args.home_pitch, upright=False, hinge=True)
    recorder = sim_robot.Recorder(robot, args.out, args.video)
    task = CoverTask(robot, recorder, args.arm)
    recorder.capture(stage="start", force=True)
    recorder.write()

    task.pin = math.radians(-75.0)
    robot.data.qpos[robot.cover] = task.pin
    task.approach()
    recorder.capture(stage="grasped", force=True)
    recorder.write()
    edge = task.free_edge()
    radial = edge - task.point
    radial -= task.axis * (radial @ task.axis)
    tangent = np.cross(task.axis, radial / np.linalg.norm(radial))
    if tangent @ (robot.data.body("green").xpos - edge) < 0:
        tangent = -tangent
    print(f"grasped; hinge {math.degrees(task.hinge_angle()):.1f} deg; "
          f"tangent {np.round(tangent, 2)}", flush=True)

    settings = {
        "instruction": args.instruction,
        "chunks": args.chunks,
        "frames_per_chunk": args.frames,
        "arm": args.arm,
        "robot_asset": usd.name,
        "robot_sha256": sim_robot.EX001_SHA,
        "parts": list(robot.props),
        "scene": "v12 four-part set, cover on its CAD hinge",
        "hinge_open_deg": math.degrees(task.hinge_angle()),
        "table_height": args.table,
        "rtc": args.rtc,
        "control": "live WALLX chunk arbitration; harness arc when a chunk shows no progress",
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))

    accepted = rejected = model_chunks = 0
    arm_index = 0 if args.arm == "left" else 1
    url = args.relay or WALLX_URL
    previous = None
    for cycle in range(args.chunks):
        if task.closed():
            break
        # A fresh connection per cycle: the harness arc blocks the process for
        # tens of seconds, which starves the server's keepalive on a long-lived
        # socket (the model service closes with 1011). Reconnecting costs one
        # handshake and keeps the loop honest.
        async with connect(url, additional_headers={} if args.relay else headers(args),
                           proxy=None, ping_interval=None, compression=None,
                           max_size=MAX_FRAME_BYTES) as ws:
            unpack(await asyncio.wait_for(ws.recv(), 120))
            images = robot.images()
            request = {
                "instruction": args.instruction,
                "normalization": "provided",
                "embodiment": "quanta_x1_pro/gripper-g",
                "observation": {
                    "images": {name: base64.b64encode(jpeg(images[name])).decode() for name in VIEWS},
                    "state": robot.state(),
                },
            }
            if previous is not None and args.rtc:
                request.update(use_rtc=True, inference_delay=4, s_model=args.frames,
                               prev_action_chunk=shift_chunk(previous, args.frames))
            validate_request(request)
            await ws.send(pack(request))
            reply = unpack(await asyncio.wait_for(ws.recv(), 120))
            if isinstance(reply, dict) and "error" in reply and "use_rtc" in request:
                # The harness arc moves the arm far from the previous plan, so the
                # server no longer accepts the prefix. Re-anchor without RTC.
                error = reply["error"]
                code = error.get("code") if isinstance(error, dict) else str(error).split(":", 1)[0]
                if code in ("cb_prefix_mismatch", "cb_invalid_request"):
                    print(f"RTC re-anchor ({code})", flush=True)
                    for key in ("use_rtc", "inference_delay", "s_model", "prev_action_chunk"):
                        request.pop(key, None)
                    await ws.send(pack(request))
                    reply = unpack(await asyncio.wait_for(ws.recv(), 120))
            if isinstance(reply, dict) and "error" in reply:
                raise RuntimeError(f"WALLX error: {reply['error']}")
            model_chunks += 1
            actions = sim_robot.decode_actions(reply)
            previous = reply["actions"]
            progress = tangent_progress(actions, arm_index, tangent)
            before = task.hinge_angle()
            if progress > args.min_progress:
                accepted += 1
                task.pin = None
                for index in range(args.frames):
                    robot.execute(actions, index)
                    recorder.capture(stage="vla swing",
                                     force=(index == args.frames - 1))
                recorder.write()
                print(f"cycle {cycle + 1}: chunk accepted ({progress * 1000:+.1f} mm along the arc); "
                      f"hinge {math.degrees(task.hinge_angle()):.1f} deg", flush=True)
            else:
                rejected += 1
                task.pin = None
                target = min(before + math.radians(args.arc_deg), math.radians(-2.0))
                task.stage = "harness arc"

                task.swing(target)
                recorder.write()
                print(f"cycle {cycle + 1}: chunk rejected ({progress * 1000:+.1f} mm); "
                      f"harness arc -> {math.degrees(task.hinge_angle()):.1f} deg", flush=True)
            if rejected >= args.max_rejects and abs(before - task.hinge_angle()) < math.radians(0.5):
                print("closure stalled; stopping", flush=True)
                break

    if not task.closed():
        # Seat the last few degrees on the real hinge; reported separately.
        task.stage = "final seating arc"
        task.swing(math.radians(-2.0))
        recorder.write()

    before_release = task.hinge_angle()

    task.release()
    task.stage = "settle"
    task.step(200, every=6)
    recorder.write()
    after = task.hinge_angle()

    summary = {
        **settings,
        "frames": recorder.frames,
        "model_chunks": model_chunks,
        "chunks_accepted": accepted,
        "chunks_rejected": rejected,
        "hinge_angle_before_release_deg": math.degrees(before_release),
        "hinge_angle_after_release_deg": math.degrees(after),
        "cover_closed": task.closed(),
        "retained_shut": abs(math.degrees(after)) < 8.0,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in
                      ("frames", "model_chunks", "chunks_accepted", "chunks_rejected",
                       "hinge_angle_after_release_deg", "cover_closed", "retained_shut")}, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / VLA COVER CLOSURE / OFFICIAL X2REAL G-GRIPPER")
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay", help="ws://host:port of demos/harness.py")
    parser.add_argument("--instruction", default="Close the green cover onto the blue body and let go.")
    parser.add_argument("--chunks", type=int, default=9)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--part-y", type=float, default=.09)
    parser.add_argument("--home-y", type=float, default=.12)
    parser.add_argument("--home-x", type=float, default=.26)
    parser.add_argument("--home-z", type=float, default=.36)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--arc-deg", type=float, default=15.0)
    parser.add_argument("--min-progress", type=float, default=.003)
    parser.add_argument("--max-rejects", type=int, default=10)
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=False,
                        help="RTC continuation (off by default: this runner reconnects per cycle)")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

"""Record the guided A/B seat -> C advance -> D seat experiment, cover open."""

import argparse
import asyncio
import base64
import json
import math
import os
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from demos.harness import unpack
from . import sim_robot as sr
from .assemble_two_arm_v17 import part_bbox
from .probe_core_push import INSTRUCTIONS, request_actions, screen_push

TOLERANCE_MM = 2.0


def snapshot(robot):
    def joint(name):
        return float(robot.data.qpos[robot.model.joint(name).qposadr[0]])

    return {
        "body_seat_mm": 1000 * joint("blue_lift"),
        "cover_angle_deg": math.degrees(joint("blue_hinge")),
        "core_seat_mm": 1000 * joint("orange_slide"),
        "pin_seat_mm": 1000 * joint("purple_slide"),
    }


def set_overview(robot):
    camera = robot.model.camera("overview")
    parent = robot.model.body("front_camera_body").pos
    eye = np.array([.57, -.43, .40])
    camera.pos[:] = eye - parent
    camera.quat[:] = sr.camera_frame(eye, np.array([.30, .025, .020]))[0]
    camera.fovy[:] = 45
    mj.mj_forward(robot.model, robot.data)


def screen_smooth_push(robot, point, axis, rows):
    """Try a smooth stroke over the distance offered in the live response."""
    live_data, live_opening = robot.data, robot.opening
    scratch = mj.MjData(robot.model)
    origin = live_data.site("left_tcp").xpos.copy()
    positions = np.array([robot.tcp_from_wire(row[:3], sr.rotation(row[3:6])) for row in rows[:31]])
    wrist = rows[:31, :3]
    distances = ((positions - origin) @ axis, (positions - positions[0]) @ axis,
                 (wrist - wrist[0]) @ axis)
    orientation = sr.rotation([0, np.pi / 2, 0])
    start = snapshot(robot)
    best = None
    try:
        robot.data = scratch
        for projected in distances:
            distance = float(np.clip(projected.max(), 0, .032))
            if distance < .001:
                continue
            for fraction in (1.0, .5):
                mj.mj_copyData(scratch, robot.model, live_data)
                robot.opening = live_opening.copy()
                target = point + axis * distance * fraction
                robot.move_tcp("left", target, orientation, duration=.6, opening=0)
                result = snapshot(robot)
                gain = abs(start["core_seat_mm"]) - abs(result["core_seat_mm"])
                if abs(result["pin_seat_mm"] - start["pin_seat_mm"]) >= TOLERANCE_MM:
                    continue
                if abs(result["cover_angle_deg"] + 90) >= 12:
                    continue
                if gain > .3 and (best is None or gain > best[0]):
                    best = gain, target, distance * fraction
    finally:
        robot.data, robot.opening = live_data, live_opening
    return best


def screen_pin_pose(robot):
    """Find an accessible pin contact without disturbing the seated core."""
    low, high = part_bbox(robot, "purple")
    centre = (low + high) / 2
    live_data, live_opening = robot.data, robot.opening
    scratch = mj.MjData(robot.model)
    best = None
    try:
        robot.data = scratch
        for x, y, z, yaw in product(
            (.270, max(.267, centre[0]), max(.267, centre[0] + .008)),
            (centre[1], centre[1] - .004, centre[1] + .004),
            (high[2] - .004, high[2] - .007), (0.0, np.pi / 2),
        ):
            mj.mj_copyData(scratch, robot.model, live_data)
            robot.opening = live_opening.copy()
            point = np.array([x, y, z])
            orientation = sr.rotation([0, np.pi / 2, yaw])
            for offset in ([0, 0, .05], [0, 0, 0], [.026, 0, 0], [.047, 0, 0]):
                robot.move_tcp("left", point + offset, orientation, duration=.6, opening=0)
            retreat = robot.data.site("left_tcp").xpos.copy() + [0, 0, .055]
            robot.move_tcp("left", retreat, orientation, duration=.8, opening=0)
            state = snapshot(robot)
            error = abs(state["pin_seat_mm"])
            if abs(state["core_seat_mm"]) >= TOLERANCE_MM or abs(state["cover_angle_deg"] + 90) >= 12:
                continue
            if best is None or error < best[0]:
                best = error, point, yaw
            if error < TOLERANCE_MM:
                return point, yaw
    finally:
        robot.data, robot.opening = live_data, live_opening
    return (best[1], best[2]) if best else (np.array([.270, 0, .017]), 0.0)


async def run(args):
    out, video = args.out, args.video
    out.mkdir(parents=True, exist_ok=False)
    robot = sr.Robot(sr.resolve_usd(), out, place=("green", "blue", "orange", "purple"),
                     design="v17step", guide="v17full", table=0, part_x=.24, part_y=0,
                     home_x=.24, home_y=.11, home_z=.26, home_pitch=90, home_yaw=90,
                     home_opening=1.5, full_yaw=0)
    robot.disable_snap()
    set_overview(robot)
    recorder = sr.Recorder(robot, out, video, interval=.085, overview=video)
    results = []
    wallx_pushes = []
    current_contacts = set()
    stage = "Start: parts in guides"

    def capture(force=False):
        current_contacts.update(robot.contacts())
        recorder.capture(stage=stage, force=force, extra=snapshot(robot))

    def move(side, target, yaw, duration):
        robot.move_tcp(side, np.asarray(target), sr.rotation([0, np.pi / 2, yaw]),
                       duration=duration, opening=0, record=capture)
        capture(force=True)

    start = snapshot(robot)
    capture(force=True)
    stage = "1: Seat blue body B on red cover A"
    for height in (.10, .065, .045, .030, .022, .012):
        move("right", [.31, 0, height], np.pi / 2, .8)
        if abs(snapshot(robot)["body_seat_mm"]) < TOLERANCE_MM:
            break
    state = snapshot(robot)
    seated = abs(state["body_seat_mm"]) < TOLERANCE_MM
    results.append({"stage": "A/B seat", "passed": seated, "state": state,
                    "contacts": sorted(current_contacts)})
    if seated:
        # The setup detent holds the initially raised body. Release it after
        # the gripper has physically pressed the body onto the post.
        robot.model.jnt_stiffness[robot.model.joint("blue_lift").id] = 0
        move("right", [.31, -.11, .10], np.pi / 2, .8)

    for label, key, point, part in (
        ("2: Slide yellow core C", "core_seat_mm", [.286, -.016, .012], "orange"),
        ("3: Seat locking pin D", "pin_seat_mm", [.270, 0, .017], "purple"),
    ):
        if not results[-1]["passed"]:
            break
        stage = label
        current_contacts.clear()
        point = np.asarray(point)
        yaw = 0.0
        if part == "purple" and args.wallx_core:
            point, yaw = screen_pin_pose(robot)
        before = snapshot(robot)
        for offset in ([0, 0, .05], [0, 0, 0]):
            move("left", point + offset, yaw, .6)
        if part == "orange" and args.wallx_core:
            for cycle in range(args.max_cycles):
                images = robot.images()
                state = robot.state()
                request = {
                    "instruction": INSTRUCTIONS[cycle % len(INSTRUCTIONS)],
                    "normalization": "provided",
                    "embodiment": "quanta_x1_pro/gripper-g",
                    "observation": {
                        "images": {name: base64.b64encode(sr.jpeg(images[name])).decode()
                                   for name in sr.API_VIEWS},
                        "state": state,
                    },
                }
                reply = ((args.core_replay_dir / f"core_{cycle:02d}_wallx.msgpack").read_bytes()
                         if args.core_replay_dir else await request_actions(args, request))
                (out / f"core_{cycle:02d}_wallx.msgpack").write_bytes(reply)
                left, _ = sr.decode_actions(unpack(reply))
                axis = robot.data.body("blue").xmat.reshape(3, 3)[:, 1].copy()
                if args.smooth_core:
                    choice = screen_smooth_push(robot, point, axis, left)
                    push = {"selected_distance_mm": None, "core_before_mm": snapshot(robot)[key]}
                    if choice is not None:
                        _, point, distance = choice
                        move("left", point, 0, .6)
                        push["selected_distance_mm"] = distance * 1000
                    push["travel_mm"] = snapshot(robot)[key]
                else:
                    push = screen_push(robot, axis, state, left, record=capture)
                wallx_pushes.append(push)
                print(f"Core cycle {cycle + 1}: {push}", flush=True)
                if abs(snapshot(robot)[key]) < TOLERANCE_MM:
                    break
        else:
            for distance in (.026, .047):
                move("left", point + [distance, 0, 0], yaw, .6)
        move("left", robot.data.site("left_tcp").xpos.copy() + [0, 0, .055], yaw, .8)
        state = snapshot(robot)
        touched = any(part in pair for pair in current_contacts)
        passed = abs(state[key]) < TOLERANCE_MM and abs(before[key]) >= TOLERANCE_MM and touched
        if part == "orange":
            passed = passed and abs(state["pin_seat_mm"] - before["pin_seat_mm"]) < TOLERANCE_MM
        results.append({"stage": label, "passed": passed, "state": state,
                        "contacts": sorted(current_contacts)})

    final = snapshot(robot)
    passed = (len(results) == 3 and all(row["passed"] for row in results)
              and abs(final["cover_angle_deg"] + 90) < 12
              and all(abs(final[name]) < TOLERANCE_MM
                      for name in ("body_seat_mm", "core_seat_mm", "pin_seat_mm")))
    stage = "Final: cover remains open"
    for _ in range(12):
        robot.step(85)
        capture()
    final = snapshot(robot)
    passed = (passed and abs(final["cover_angle_deg"] + 90) < 12
              and all(abs(final[name]) < TOLERANCE_MM
                      for name in ("body_seat_mm", "core_seat_mm", "pin_seat_mm")))
    mode = "guided MuJoCo, WALLX for core push" if args.wallx_core else "guided MuJoCo, scripted arm servos"
    summary = {"passed": passed, "mode": mode, "wallx_core_pushes": wallx_pushes,
               "replayed_wallx": bool(args.core_replay_dir),
               "start": start, "stages": results, "final": final, "assist": robot.assist_state()}
    recorder.write()
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if video:
        os.environ.setdefault("SNAPFIT_PLAYBACK", "1.0")
        os.environ.setdefault("SNAPFIT_TRIM", "0")
        print(f"Replay: {sr.encode_video(out, 'Open-cover A/B - C - D | MuJoCo simulation')}", flush=True)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--wallx-core", action="store_true", help="use live WALLX for the core push")
    parser.add_argument("--smooth-core", action="store_true", help="preview smooth strokes over WALLX-proposed distances")
    parser.add_argument("--core-replay-dir", type=Path, help="reuse raw WALLX replies from an identical core trial")
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay")
    parser.add_argument("--max-cycles", type=int, default=8)
    args = parser.parse_args()
    if args.max_cycles < 1:
        parser.error("--max-cycles must be positive")
    if args.smooth_core and not args.wallx_core:
        parser.error("--smooth-core requires --wallx-core")
    if args.core_replay_dir and not args.wallx_core:
        parser.error("--core-replay-dir requires --wallx-core")
    raise SystemExit(0 if asyncio.run(run(args)) else 1)


if __name__ == "__main__":
    main()

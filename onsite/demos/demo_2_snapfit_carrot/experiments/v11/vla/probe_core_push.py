"""Isolate a WALLX push with the core in its guide and the left tool aligned."""

import argparse
import asyncio
import base64
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from . import sim_robot as sr
from .assemble_two_arm_v17 import _face_center, brace_body, closed_hand_push

ORIENTATION = sr.rotation([0, np.pi / 2, np.pi / 2])
SEAT_MM = 2.0
INSTRUCTIONS = (
    "Push the exposed end of the yellow core along the blue shell's guide with the closed left gripper.",
    "Use the left gripper to push the yellow piece into the blue shell until it seats.",
    "Move the closed left gripper straight along the yellow core into the blue shell.",
)


def prepare_scene(out, held_body):
    out.mkdir()
    guide = "held_core" if held_body else True
    robot = sr.Robot(sr.resolve_usd(), out, design="v17step", guide=guide,
                     place=("blue", "orange"), table=0, part_x=.28, part_y=.10,
                     home_x=.22, home_y=.17, home_z=.42, home_pitch=45,
                     place_ys={"blue": -.02} if held_body else None)
    robot.disable_snap()
    if held_body:
        brace_body(robot)
    axis = robot.data.body("blue").xmat.reshape(3, 3)[:, 1].copy()
    target = _face_center(robot, axis) - axis * .018
    robot.move_tcp("left", target + [0, 0, .04], ORIENTATION, duration=1.5, opening=0)
    robot.move_tcp("left", target, ORIENTATION, duration=1.5, opening=0)
    alignment_mm = float(np.linalg.norm(robot.data.site("left_tcp").xpos - target) * 1000)
    return robot, axis, alignment_mm


async def request_actions(args, observation):
    validate_request(observation)
    url = args.relay or WALLX_URL
    headers = {} if args.relay else sr.headers(args)
    for attempt in range(3):
        try:
            async with connect(url, additional_headers=headers, proxy=None, ping_interval=None,
                               compression=None, max_size=MAX_FRAME_BYTES) as socket:
                await asyncio.wait_for(socket.recv(), 30)
                await socket.send(pack(observation))
                return await asyncio.wait_for(socket.recv(), 30)
        except (ConnectionClosed, InvalidStatus, OSError, TimeoutError):
            if attempt == 2:
                raise
            await asyncio.sleep(.5)


def screen_push(robot, axis, state, model_rows, record=None):
    left, right = state["left_ee"], state["right_ee"]
    tcp = robot.tcp_from_wire(np.asarray(left["position"]), sr.rotation(left["rotation_rpy"]))
    positions = np.array([robot.tcp_from_wire(row[:3], sr.rotation(row[3:6])) for row in model_rows])
    proposals = {
        "absolute": (positions - tcp) @ axis,
        "tcp_relative": (positions - positions[0]) @ axis,
        "wrist_relative": (model_rows[:, :3] - model_rows[0, :3]) @ axis,
    }
    start = robot.slide_travel_mm()
    live_data, live_opening = robot.data, robot.opening
    scratch = mj.MjData(robot.model)
    best_gain = .3
    selected = None
    selected_rows = 0
    selected_actions = None
    try:
        robot.data = scratch
        for name, delta in proposals.items():
            mj.mj_copyData(scratch, robot.model, live_data)
            robot.opening = live_opening.copy()
            left_pos = np.asarray(left["position"]) + np.clip(delta, 0, .060)[:, None] * axis
            left_actions = np.column_stack((left_pos, np.tile(left["rotation_rpy"], (32, 1)), np.zeros(32)))
            right_actions = np.tile([*right["position"], *right["rotation_rpy"], live_opening["right"]], (32, 1))
            actions = (left_actions, right_actions)
            for index in range(31):
                command = robot.execute(actions, index, servo=True)
                if command["left"]["ik_error_mm"] > 20:
                    break
                gain = robot.slide_travel_mm() - start
                if gain > best_gain:
                    best_gain = gain
                    selected, selected_rows, selected_actions = name, index + 1, actions
                if abs(robot.slide_travel_mm()) < SEAT_MM:
                    break
    finally:
        robot.data, robot.opening = live_data, live_opening
    for index in range(selected_rows):
        robot.execute(selected_actions, index, servo=True)
        if record is not None:
            record()
    return {
        "max_requested_travel_mm": {name: float(delta[:31].max() * 1000) for name, delta in proposals.items()},
        "selected": selected,
        "rows_executed": selected_rows,
        "travel_mm": robot.slide_travel_mm(),
    }


async def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    robot, axis, alignment_mm = prepare_scene(args.out / "control", args.held_body)
    start = robot.slide_travel_mm()
    end = closed_hand_push(robot, axis)
    control = {"start_mm": start, "end_mm": end, "alignment_error_mm": alignment_mm, **robot.assist_state()}
    (args.out / "control.json").write_text(json.dumps(control, indent=2))
    print("control", control, flush=True)

    results = []
    for trial in range(1, args.repeats + 1):
        out = args.out / f"wallx-{trial}"
        robot, axis, alignment_mm = prepare_scene(out, args.held_body)
        start = robot.slide_travel_mm()
        start_body = robot.data.body("blue").xpos.copy()
        progress = []
        for cycle in range(args.chunks):
            state = robot.state()
            frames = {name: sr.jpeg(robot.render(name)) for name in sr.API_VIEWS}
            if cycle == 0:
                for name, image in frames.items():
                    (out / f"start_{name}.jpg").write_bytes(image)
            instruction = INSTRUCTIONS[cycle % len(INSTRUCTIONS)]
            if args.distance_hint and cycle % 2 == 0:
                remaining_cm = max(.3, -robot.slide_travel_mm() / 10)
                instruction = (f"Push the exposed end of the yellow core {remaining_cm:.1f} cm "
                               "into the blue shell with the closed left gripper.")
            observation = {
                "instruction": instruction,
                "normalization": "provided",
                "embodiment": "quanta_x1_pro/gripper-g",
                "observation": {
                    "images": {name: base64.b64encode(image).decode() for name, image in frames.items()},
                    "state": state,
                },
            }
            reply = await request_actions(args, observation)
            (out / f"{cycle:03}_wallx.msgpack").write_bytes(reply)
            left, _ = sr.decode_actions(unpack(reply))
            frame = robot.data.body("blue").xmat.reshape(3, 3)
            progress.append({"instruction": instruction,
                             **screen_push(robot, frame[:, 1].copy() if args.held_body else axis, state, left)})
            if abs(robot.slide_travel_mm()) < SEAT_MM:
                break
        result = {
            "alignment_error_mm": alignment_mm, "start_mm": start,
            "end_mm": robot.slide_travel_mm(),
            "seated": abs(robot.slide_travel_mm()) < SEAT_MM,
            "body_drift_mm": float(np.linalg.norm(robot.data.body("blue").xpos - start_body) * 1000),
            "right_finger_contacts": sorted({name for pair in robot.contacts() if "blue" in pair for name in pair
                                             if name.startswith("right_arm_gripper")
                                             and name.endswith(("_left_link", "_right_link"))}),
            "chunks": progress, **robot.assist_state(),
        }
        results.append(result)
        (out / "summary.json").write_text(json.dumps(result, indent=2))
        print(f"trial {trial}: {result['end_mm']:+.2f} mm, {len(progress)} calls", flush=True)
    (args.out / "summary.json").write_text(json.dumps(
        {"held_body": args.held_body, "distance_hint": args.distance_hint,
         "control": control, "wallx": results}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--chunks", type=int, default=6)
    parser.add_argument("--held-body", action="store_true", help="hold the shell with the right gripper instead of a fixture")
    parser.add_argument("--distance-hint", action="store_true", help="include measured remaining guide travel in push prompts")
    args = parser.parse_args()
    if args.repeats < 1 or args.chunks < 1:
        parser.error("--repeats and --chunks must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

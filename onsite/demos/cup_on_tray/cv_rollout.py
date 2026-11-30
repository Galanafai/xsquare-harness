"""CV-guided cup pick-and-place on the official USD robot.

The loop is a hybrid:

* the front camera frame is decoded and the green cup / blue tray are located
  in world coordinates (``vision.py``);
* the arm is moved above the cup with a scripted Cartesian chunk (no VLA call);
* WALLX is asked to pick up the cup with a short instruction;
* the arm carries the cup above the tray with another scripted chunk and
  releases it.

Only the grasp uses the VLA, which is the part the aligned trials showed works.
Everything else is deterministic CV servoing, so moved parts and a changed
background do not need a pre-aligned start pose.
"""

import argparse
import asyncio
import base64
import json
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from demos.cup_on_tray import usd_rollout as base
from demos.cup_on_tray import vision
from demos.demo_2_snapfit_carrot.experiments.v11.vla import sim_robot as sr
from demos.demo_2_snapfit_carrot.experiments.v11.vla.run import rotation

TCP_OFFSET = np.array([0.217, 0.0, -0.01])
APPROACH_HEIGHT = 0.03
DESCEND_HEIGHT = 0.0
TRAY_CLEARANCE = 0.02
TRAY_RELEASE = 0.0


def tcp_of(state, side="right_ee"):
    pose = state[side]
    return np.asarray(pose["position"], float) + rotation(pose["rotation_rpy"]) @ TCP_OFFSET


def scripted_chunk(robot, tcp_target, opening, rows=32):
    """Absolute 32-row chunk that moves the right TCP to ``tcp_target``."""
    state = robot.state()
    rpy = np.asarray(state["right_ee"]["rotation_rpy"], float)
    offset = rotation(rpy) @ TCP_OFFSET
    start = tcp_of(state)
    target = np.asarray(tcp_target, float)
    positions = np.array([start + (i + 1) / rows * (target - start) for i in range(rows)])
    right_pos = positions - offset
    left = np.column_stack([
        np.tile(state["left_ee"]["position"], (rows, 1)),
        np.tile(state["left_ee"]["rotation_rpy"], (rows, 1)),
        np.full((rows, 1), state["left_ee"]["gripper"]),
    ])
    right = np.column_stack([
        right_pos,
        np.tile(rpy, (rows, 1)),
        np.full((rows, 1), opening),
    ])
    return [left, right]


def scripted_grasp(robot, rows=16):
    """Close the right gripper in place, then lift vertically."""
    state = robot.state()
    rpy = np.asarray(state["right_ee"]["rotation_rpy"], float)
    position = np.asarray(state["right_ee"]["position"], float)
    left = np.column_stack([
        np.tile(state["left_ee"]["position"], (rows, 1)),
        np.tile(state["left_ee"]["rotation_rpy"], (rows, 1)),
        np.full((rows, 1), state["left_ee"]["gripper"]),
    ])
    right = np.column_stack([
        np.tile(position, (rows, 1)),
        np.tile(rpy, (rows, 1)),
        np.full((rows, 1), 0.0),
    ])
    for index in range(rows):
        robot.execute([left, right], index)
    start = tcp_of(robot.state())
    run_scripted(robot, start + np.array([0.0, 0.0, 0.06]), opening=0.0, rows=24)


def run_scripted(robot, tcp_target, opening, rows=32):
    actions = scripted_chunk(robot, tcp_target, opening, rows)
    errors = []
    for index in range(rows):
        diagnostics = robot.execute(actions, index)
        errors.append(diagnostics["right"]["ik_error_mm"])
    print(f"scripted target {np.round(tcp_target, 3).tolist()} max IK {max(errors):.1f} mm",
          flush=True)


async def vla_chunk(robot, args, instruction, frames=31):
    images = {name: sr.jpeg(robot.render(name)) for name in sr.API_VIEWS}
    state = robot.state()
    request = {
        "instruction": instruction, "normalization": "provided",
        "embodiment": base.EMBODIMENT,
        "observation": {
            "images": {name: base64.b64encode(data).decode() for name, data in images.items()},
            "state": state,
        },
    }
    validate_request(request)
    for attempt in range(3):
        try:
            async with connect(WALLX_URL, additional_headers=sr.headers(args),
                               proxy=None, ping_interval=None, compression=None,
                               max_size=MAX_FRAME_BYTES) as socket:
                metadata = unpack(await asyncio.wait_for(socket.recv(), 45))
                if not isinstance(metadata, dict):
                    raise ValueError("Invalid WALLX handshake")
                await socket.send(pack(request))
                reply = await asyncio.wait_for(socket.recv(), 60)
            payload = unpack(reply)
            if "error" in payload:
                print(f"WALLX error: {payload['error']}", flush=True)
                return False
            actions = sr.decode_actions(payload)
            for index in range(frames):
                robot.execute(actions, index)
            return True
        except (ConnectionClosed, asyncio.TimeoutError) as error:
            print(f"transport {type(error).__name__}; retry {attempt + 1}/3", flush=True)
            await asyncio.sleep(2.0)
    return False


async def run(args):
    args.out.mkdir(parents=True)
    usd = sr.resolve_usd()
    base.OBJECT["shape"] = args.object
    base.CUP_X, base.CUP_Y = args.cup_x, args.cup_y
    base.TRAY_X, base.TRAY_Y = args.tray_x, args.tray_y
    robot = base.CupRobot(usd, args.out, home_x=.28, home_y=.11, home_z=.50,
                          home_pitch=90, home_yaw=90, home_opening=1.5)
    initial_z = float(robot.data.body("cup").xpos[2])
    trace = []

    def capture():
        image = robot.render("front")
        (args.out / f"front_{len(trace):03}.jpg").write_bytes(sr.jpeg(image))
        detection = vision.describe(image)
        trace.append({"detection": detection, **base.measure(robot, initial_z),
                      "state": robot.state()})
        return image, detection

    image, detection = capture()
    print(f"detected {detection}", flush=True)
    cup = detection["cup_m"]
    tray = detection["tray_m"]
    if cup is None or tray is None:
        print("cup or tray not visible; stopping", flush=True)
        (args.out / "trace.json").write_text(json.dumps(trace, indent=2))
        return

    cup = np.asarray(cup)
    tray = np.asarray(tray)

    # 1. move above the cup
    run_scripted(robot, [cup[0], cup[1], cup[2] + APPROACH_HEIGHT], opening=1.5)
    capture()
    # 2. lower to the grasp height
    run_scripted(robot, [cup[0], cup[1], cup[2] + DESCEND_HEIGHT], opening=1.5)
    capture()
    # 3. let the VLA close and lift
    if args.scripted_grasp:
        scripted_grasp(robot)
        capture()
    elif args.use_vla:
        ok = await vla_chunk(robot, args, "Pick up the cup.", frames=args.frames)
        print(f"VLA grasp request {'ok' if ok else 'failed'}", flush=True)
        capture()
    # 4. carry above the tray
    run_scripted(robot, [tray[0], tray[1], tray[2] + TRAY_CLEARANCE], opening=0.0)
    capture()
    # 5. lower and release
    run_scripted(robot, [tray[0], tray[1], tray[2] + TRAY_RELEASE], opening=0.0)
    run_scripted(robot, [tray[0], tray[1], tray[2] + TRAY_RELEASE], opening=1.5, rows=12)
    capture()

    summary = base.measure(robot, initial_z)
    (args.out / "summary.json").write_text(json.dumps({
        "detected": {"cup": cup.tolist(), "tray": tray.tolist()},
        "final": summary,
        "placed": summary["placed"],
        "peak_lift_mm": max(frame["prop_lift_mm"] for frame in trace),
    }, indent=2))
    (args.out / "trace.json").write_text(json.dumps(trace, indent=2))
    print(json.dumps({"placed": summary["placed"],
                      "peak_lift_mm": max(frame["prop_lift_mm"] for frame in trace)}, indent=1),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--frames", type=int, default=31)
    parser.add_argument("--cup-x", type=float, default=0.28)
    parser.add_argument("--cup-y", type=float, default=-0.11)
    parser.add_argument("--tray-x", type=float, default=0.38)
    parser.add_argument("--tray-y", type=float, default=0.11)
    parser.add_argument("--no-vla", dest="use_vla", action="store_false")
    parser.add_argument("--scripted-grasp", action="store_true")
    parser.add_argument("--object", choices=("cup", "cube", "solid"), default="cup")
    args = parser.parse_args()
    asyncio.run(run(args))

"""Run the official green-cup instruction with live WALLX and the Mac SDK simulator."""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from demos.demo_2_snapfit_carrot.experiments.v11.vla.mac_robot import Station, TABLE
from demos.demo_2_snapfit_carrot.experiments.v11.vla.run import decode_actions, headers

GOAL = "Pick up the green cup and place it on the tray"
# One physical action per instruction. The full sentence made the model close
# the gripper in chunk 2, long before reaching the cup.
SCHEDULE = (
    ("Move the right gripper to the green cup and stop above it.", 4),
    ("Move the right gripper straight down onto the cup.", 3),
    ("Close the right gripper.", 1),
    ("Lift the cup clear of the table.", 3),
    ("Move the cup over the tray.", 4),
    ("Lower the cup onto the tray and release it.", 3),
)
TRAY_X, TRAY_Y = .44, .11
CUP_RADIUS = .032
EMBODIMENT = "quanta_x1_pro/gripper-g"


def populate_scene(world):
    def block(parent, name, position, size, rgba, **extra):
        ET.SubElement(parent, "geom", name=name, type="box",
                      pos=" ".join(map(str, position)), size=" ".join(map(str, size)),
                      rgba=rgba, **extra)

    tray_color = ".24 .42 .62 1"
    block(world, "tray_floor", (TRAY_X, TRAY_Y, TABLE + .005), (.109, .085, .005), tray_color)
    for side in (-1, 1):
        block(world, f"tray_x{side}", (TRAY_X + side * .105, TRAY_Y, TABLE + .019),
              (.004, .085, .009), tray_color)
        block(world, f"tray_y{side}", (TRAY_X, TRAY_Y + side * .081, TABLE + .019),
              (.101, .004, .009), tray_color)
    cup = ET.SubElement(world, "body", name="cup", pos=f".36 -.14 {TABLE + .001}")
    ET.SubElement(cup, "freejoint", name="cup_free")
    green = ".11 .63 .28 1"
    # Segmented walls keep the cup hollow and give the fingers real collision surfaces.
    for i in range(24):
        theta = math.tau * i / 24
        block(cup, f"cup_wall_{i}", (.030 * math.cos(theta), .030 * math.sin(theta), .038),
              (.002, .0042, .034), green, euler=f"0 0 {theta}", density="520", friction="1.3 .01 .001")
    block(cup, "cup_base", (0, 0, .004), (.022, .022, .004), green,
          density="650", friction="1.2 .01 .001")


def measure(station, initial_z):
    data, model = station.data, station.model
    cup = data.body("cup")
    cup_id, tray_id = model.body("cup").id, model.geom("tray_floor").id
    touching = set()
    for contact in data.contact:
        first, second = int(contact.geom1), int(contact.geom2)
        if model.geom_bodyid[first] == cup_id:
            touching.add(second)
        if model.geom_bodyid[second] == cup_id:
            touching.add(first)
    x, y, z = cup.xpos
    gripper_contacts = sum(int(model.geom_bodyid[i]) != 0 for i in touching)
    tilt = math.degrees(math.acos(np.clip(cup.xmat[8], -1, 1)))
    speed = np.linalg.norm(data.joint("cup_free").qvel[:3])
    within = abs(x - TRAY_X) + CUP_RADIUS < .101 and abs(y - TRAY_Y) + CUP_RADIUS < .077
    return {
        "cup_position_m": cup.xpos.tolist(),
        "prop_lift_mm": float((z - initial_z) * 1000),
        "tilt_deg": tilt,
        "gripper_contacts": gripper_contacts,
        "on_tray": tray_id in touching,
        "placed": bool(within and tray_id in touching and not gripper_contacts and tilt < 10 and speed < .02),
    }


def flat_state(state):
    """Flatten one observation state to the 14 numbers the RTC row uses."""
    return np.concatenate([
        np.asarray(state["left_ee"]["position"], dtype=np.float32).reshape(-1),
        np.asarray(state["left_ee"]["rotation_rpy"], dtype=np.float32).reshape(-1),
        np.asarray(state["left_ee"]["gripper"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["position"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["rotation_rpy"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["gripper"], dtype=np.float32).reshape(-1),
    ])


def flat_prefix(actions, state, executed=6):
    """RTC prefix the deployed service accepts: flat float32 [N,14].

    Row 0 is replaced by the current state, as the X2Real client does. Without
    that, the service cannot match the prefix to the plan it returned.
    """
    left, right = actions["left_ee"], actions["right_ee"]
    rows = []
    for index in range(np.asarray(left["position"]).shape[0]):
        rows.append(np.concatenate([
            np.asarray(left["position"][index]).reshape(-1),
            np.asarray(left["rotation_rpy"][index]).reshape(-1),
            np.asarray(left["gripper"][index]).reshape(-1),
            np.asarray(right["position"][index]).reshape(-1),
            np.asarray(right["rotation_rpy"][index]).reshape(-1),
            np.asarray(right["gripper"][index]).reshape(-1),
        ]))
    prefix = np.asarray(rows[executed:], dtype=np.float32)
    prefix[0] = flat_state(state)
    return prefix


async def run(args):
    args.out.mkdir(parents=True)
    station = Station(args.urdf, args.out, populate_scene=populate_scene)
    initial_z = station.data.body("cup").xpos[2]
    trace = []
    previous = None

    def capture(command=None):
        images, state = station.observation()
        folder = args.out / f"{len(trace):03}"
        folder.mkdir()
        for name, jpeg in images.items():
            (folder / f"{name}.jpg").write_bytes(jpeg)
        trace.append({"state": state, **measure(station, initial_z), "command": command})
        return images, state, folder

    images, state, folder = capture()
    (args.out / "settings.json").write_text(json.dumps({
        "instruction": GOAL, "embodiment": EMBODIMENT, "chunks": args.chunks,
        "frames_per_chunk": 6, "preview": args.preview, "rtc": args.rtc,
        "image_size": [640, 480],
    }, indent=2))
    try:
        if args.preview:
            return
        for chunk in range(args.chunks):
            if args.schedule:
                plan = [text for text, count in SCHEDULE for _ in range(count)]
                instruction = plan[min(chunk, len(plan) - 1)]
            else:
                instruction = GOAL
            request = {
                "instruction": instruction, "normalization": "provided", "embodiment": EMBODIMENT,
                "observation": {
                    "images": {key: base64.b64encode(value).decode() for key, value in images.items()},
                    "state": state,
                },
            }
            if previous is not None and args.rtc:
                prefix = flat_prefix(previous, state, 6)
                request.update(use_rtc=True, inference_delay=4, rtc_mode="training_time",
                               prev_action_chunk=prefix)
            validate_request(request)
            payload = None
            for attempt in range(3):
                try:
                    async with connect(WALLX_URL, additional_headers=headers(args), proxy=None,
                                       ping_interval=None, compression=None,
                                       max_size=MAX_FRAME_BYTES) as socket:
                        metadata = unpack(await asyncio.wait_for(socket.recv(), 45))
                        if not isinstance(metadata, dict):
                            raise ValueError("Invalid WALLX handshake")
                        await socket.send(pack(request))
                        reply = await asyncio.wait_for(socket.recv(), 60)
                    payload = unpack(reply)
                    (folder / "wallx.msgpack").write_bytes(reply)
                    break
                except (ConnectionClosed, asyncio.TimeoutError) as error:
                    print(f"chunk {chunk + 1} transport {type(error).__name__}; "
                          f"retry {attempt + 1}/3", flush=True)
                    await asyncio.sleep(1.0)
            if payload is None:
                print("chunk failed after retries; stopping", flush=True)
                break
            if isinstance(payload, dict) and "error" in payload:
                print(f"WALLX error: {payload['error']}", flush=True)
                break
            actions = decode_actions(payload)
            previous = payload["actions"]
            for index in range(6):
                command = station.execute(actions, index)
                images, state, folder = await asyncio.to_thread(capture, command)
            peak = max(f["prop_lift_mm"] for f in trace)
            placed = all(frame["placed"] for frame in trace[-6:])
            print(f"Chunk {chunk + 1}: [{instruction[:42]}] peak lift {peak:.1f} mm, "
                  f"placed={placed}", flush=True)
            if placed:
                break
    finally:
        (args.out / "trace.json").write_text(json.dumps(trace, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--chunks", type=int, default=12)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--schedule", action="store_true",
                        help="use the micro-step stage table instead of the full sentence")
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=True,
                        help="continue the previous plan (6-row station loop)")
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    asyncio.run(run(args))

"""Cup-on-tray rollout in the official USD robot scene.

This is the faithful counterpart to ``mac_rollout.py``: same cup/tray geometry
and the same VLA loop, but the robot comes from the official ``ex001_6r.usd``
and the images are MuJoCo offscreen renders (three 640x480 views) instead of the
flat PIL painter used by the legacy URDF runner.

The cup and tray are injected into the MJCF that ``sim_robot.build`` writes.
Nothing in ``demos/demo_2_snapfit_carrot`` is modified: the module is imported
read-only and its ``build`` is patched only for the duration of construction.

Usage::

    python -m demos.cup_on_tray.usd_rollout --out /tmp/cup-usd --chunks 12 \
        --guide-key API_Tutorial_and_User_Guide.docx
"""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from demos.demo_2_snapfit_carrot.experiments.v11.vla import sim_robot as sr

GOAL = "Pick up the green cup and place it on the tray"
SCHEDULE = (
    ("Move the right gripper to the green cup and stop above it.", 4),
    ("Move the right gripper straight down onto the cup.", 3),
    ("Close the right gripper.", 1),
    ("Lift the cup clear of the table.", 3),
    ("Move the cup over the tray.", 4),
    ("Lower the cup onto the tray and release it.", 3),
)
TRAY_X, TRAY_Y = .44, .11
CUP_X, CUP_Y = .36, -.14
CUP_RADIUS = .032
EMBODIMENT = "quanta_x1_pro/gripper-g"
TABLE = sr.TABLE
OBJECT = {"shape": "cup"}


def _box(parent, name, position, size, rgba, **extra):
    ET.SubElement(parent, "geom", name=name, type="box",
                  pos=" ".join(f"{value:.9g}" for value in position),
                  size=" ".join(f"{value:.9g}" for value in size),
                  rgba=rgba, **extra)


def add_cup_tray(path, table=TABLE, shape=None):
    """Inject the cup and tray into the scene written by ``sim_robot.build``.

    The dummy ``blue`` prop is kept (the controller constructor expects its free
    joint) but moved out of the workspace and stripped of its geoms.
    """
    tree = ET.parse(path)
    world = tree.getroot().find("worldbody")
    for body in world.findall("body"):
        if body.get("name") == "blue":
            # Keep the body and its geoms (the controller constructor expects a
            # free joint with mass), but park it far outside the workspace.
            body.set("pos", "5 5 0")
    tray = ".24 .42 .62 1"
    _box(world, "tray_floor", (TRAY_X, TRAY_Y, table + .005), (.109, .085, .005),
         tray, friction="1.0 .01 .001")
    for side in (-1, 1):
        _box(world, f"tray_x{side}", (TRAY_X + side * .105, TRAY_Y, table + .019),
             (.004, .085, .009), tray, friction="1.0 .01 .001")
        _box(world, f"tray_y{side}", (TRAY_X, TRAY_Y + side * .081, table + .019),
             (.101, .004, .009), tray, friction="1.0 .01 .001")
    green = ".11 .63 .28 1"
    if (shape or OBJECT["shape"]) == "solid":
        cup = ET.SubElement(world, "body", name="cup",
                            pos=f"{CUP_X} {CUP_Y} {table + .038}")
        ET.SubElement(cup, "freejoint", name="cup_free")
        ET.SubElement(cup, "geom", name="cup_solid", type="cylinder",
                      size=".03 .038", rgba=green, density="600",
                      friction="1.3 .01 .001")
        tree.write(path)
        return
    if (shape or OBJECT["shape"]) == "cube":
        cup = ET.SubElement(world, "body", name="cup",
                            pos=f"{CUP_X} {CUP_Y} {table + .025}")
        ET.SubElement(cup, "freejoint", name="cup_free")
        _box(cup, "cup_cube", (0, 0, 0), (.025, .025, .025), green,
             density="600", friction="1.3 .01 .001")
        tree.write(path)
        return
    cup = ET.SubElement(world, "body", name="cup",
                        pos=f"{CUP_X} {CUP_Y} {table + .001}")
    ET.SubElement(cup, "freejoint", name="cup_free")
    for index in range(24):
        theta = math.tau * index / 24
        _box(cup, f"cup_wall_{index}",
             (.030 * math.cos(theta), .030 * math.sin(theta), .038),
             (.002, .0042, .034), green, euler=f"0 0 {theta}",
             density="520", friction="1.3 .01 .001")
    _box(cup, "cup_base", (0, 0, .004), (.022, .022, .004), green,
         density="650", friction="1.2 .01 .001")
    tree.write(path)


_ORIGINAL_BUILD = sr.build


def build_with_cup(usd, out, *args, **kwargs):
    """Call the original builder, then add the cup/tray and recompile."""
    model = _ORIGINAL_BUILD(usd, out, *args, **kwargs)
    add_cup_tray(Path(out) / "scene.xml", shape=OBJECT["shape"])
    return mj.MjModel.from_xml_path(str(Path(out) / "scene.xml"))


class CupRobot(sr.Robot):
    """Official USD robot with a cup and tray instead of the SnapFit props."""

    def __init__(self, usd, out, **kwargs):
        original = sr.build
        sr.build = build_with_cup
        try:
            super().__init__(usd, out, place=("blue",), design="v17",
                             table=TABLE, **kwargs)
        finally:
            sr.build = original
        self.props = ()


def measure(robot, initial_z):
    data, model = robot.data, robot.model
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
    speed = float(np.linalg.norm(data.joint("cup_free").qvel[:3]))
    within = abs(x - TRAY_X) + CUP_RADIUS < .101 and abs(y - TRAY_Y) + CUP_RADIUS < .077
    return {
        "cup_position_m": cup.xpos.tolist(),
        "prop_lift_mm": float((z - initial_z) * 1000),
        "tilt_deg": tilt,
        "gripper_contacts": gripper_contacts,
        "on_tray": tray_id in touching,
        "placed": bool(within and tray_id in touching and not gripper_contacts
                       and tilt < 10 and speed < .02),
    }


def flat_state(state):
    return np.concatenate([
        np.asarray(state["left_ee"]["position"], dtype=np.float32).reshape(-1),
        np.asarray(state["left_ee"]["rotation_rpy"], dtype=np.float32).reshape(-1),
        np.asarray(state["left_ee"]["gripper"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["position"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["rotation_rpy"], dtype=np.float32).reshape(-1),
        np.asarray(state["right_ee"]["gripper"], dtype=np.float32).reshape(-1),
    ])


def flat_prefix(actions, state, executed=6):
    rows = []
    for index in range(np.asarray(actions["left_ee"]["position"]).shape[0]):
        rows.append(np.concatenate([
            np.asarray(actions["left_ee"]["position"][index]).reshape(-1),
            np.asarray(actions["left_ee"]["rotation_rpy"][index]).reshape(-1),
            np.asarray(actions["left_ee"]["gripper"][index]).reshape(-1),
            np.asarray(actions["right_ee"]["position"][index]).reshape(-1),
            np.asarray(actions["right_ee"]["rotation_rpy"][index]).reshape(-1),
            np.asarray(actions["right_ee"]["gripper"][index]).reshape(-1),
        ]))
    prefix = np.asarray(rows[executed:], dtype=np.float32)
    prefix[0] = flat_state(state)
    return prefix


def observation(robot):
    images = {name: sr.jpeg(robot.render(name)) for name in sr.API_VIEWS}
    return images, robot.state()


async def run(args):
    args.out.mkdir(parents=True)
    usd = sr.resolve_usd()
    OBJECT["shape"] = args.object
    robot = CupRobot(usd, args.out, home_x=args.home_x, home_y=args.home_y,
                     home_z=args.home_z, home_pitch=args.home_pitch)
    if args.gripper is not None:
        for side in sr.SIDES:
            robot.set_opening(side, args.gripper)
    initial_z = float(robot.data.body("cup").xpos[2])
    trace = []
    previous = None

    def capture(command=None):
        images, state = observation(robot)
        folder = args.out / f"{len(trace):03}"
        folder.mkdir(exist_ok=True)
        for name, data in images.items():
            (folder / f"{name}.jpg").write_bytes(data)
        trace.append({"state": state, **measure(robot, initial_z), "command": command})
        return images, state, folder

    images, state, folder = capture()
    (args.out / "settings.json").write_text(json.dumps({
        "instruction": GOAL, "embodiment": EMBODIMENT, "chunks": args.chunks,
        "frames_per_chunk": 6, "rtc": args.rtc, "schedule": args.schedule,
        "robot_asset": usd.name, "image_size": [sr.WIDTH, sr.HEIGHT],
    }, indent=2))
    try:
        for chunk in range(args.chunks):
            if args.schedule:
                plan = [text for text, count in SCHEDULE for _ in range(count)]
                instruction = plan[min(chunk, len(plan) - 1)]
            else:
                instruction = args.instruction
            request = {
                "instruction": instruction, "normalization": "provided",
                "embodiment": EMBODIMENT,
                "observation": {
                    "images": {name: base64.b64encode(data).decode()
                               for name, data in images.items()},
                    "state": state,
                },
            }
            if previous is not None and args.rtc:
                request.update(use_rtc=True, inference_delay=4, rtc_mode="training_time",
                               prev_action_chunk=flat_prefix(previous, state, 6))
            validate_request(request)
            payload = None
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
            actions = sr.decode_actions(payload)
            previous = payload["actions"]
            for index in range(args.frames):
                command = robot.execute(actions, index)
                images, state, folder = capture(command)
            peak = max(frame["prop_lift_mm"] for frame in trace)
            placed = all(frame["placed"] for frame in trace[-6:])
            print(f"Chunk {chunk + 1}: [{instruction[:40]}] peak lift {peak:.1f} mm, "
                  f"placed={placed}", flush=True)
            if placed:
                break
    finally:
        (args.out / "trace.json").write_text(json.dumps(trace, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunks", type=int, default=12)
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--object", choices=("cup", "cube", "solid"), default="cup")
    parser.add_argument("--instruction", default=GOAL)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--home-x", type=float, default=0.27)
    parser.add_argument("--home-y", type=float, default=0.17)
    parser.add_argument("--home-z", type=float, default=0.40)
    parser.add_argument("--home-pitch", type=float, default=25.0)
    parser.add_argument("--gripper", type=float, default=None)
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    if args.chunks < 1:
        parser.error("--chunks must be positive")
    asyncio.run(run(args))

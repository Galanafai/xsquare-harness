"""Pick up one part from the table with the official G-gripper.

Step 1 of the assembly, kept deliberately small so it can be checked by eye and
by numbers before anything else is layered on:

1. all four real v12 parts lie on the table, grip pads up, as the design
   instructions prescribe;
2. the right arm travels to a standoff above the blue main body, descends,
   closes the fingers on it and lifts 120 mm;
3. the grasp is physical - friction only, no attachment - so the part rises
   because the fingers hold it.

Motion is a real Cartesian servo: a trapezoidal speed profile, IK re-solved from
the current joints every control tick, and only servo targets are written. The
arm therefore has to travel, instead of the joint angles being written into
``qpos`` (which is what made the earlier clips look like the arm was teleporting
and shaking).

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.pick_part \
      --part blue --out /tmp/pick --video
"""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path

import numpy as np

from . import sim_robot
from .sim_robot import Robot, SIDES, VIEWS, encode_video, jpeg, resolve_usd
from .run import headers, rotation

# The blue main body lies 200 mm along world Y, 85 mm across X and 51 mm tall, so
# a top grasp has to close across its X extent: yaw 90 deg puts the finger
# closing axis on world X.
# Yaw 90 puts the finger closing axis on world X, i.e. across the part's short
# side; pitch 60 keeps the wrist off joint 4's limit (a straight-down approach at
# this reach saturates the wrist and the servo cannot hold the pose).
PARTS = {
    # Grasp strategy: pinch the body near its centre of mass. The white pad is
    # 24 mm off the CoM, so a pad-only pinch tips the part and drags it on the
    # table (measured: 27 mm clearance). Gripping the body lifts it cleanly
    # (measured: 137 mm clearance) - the white pad stays the *instruction*
    # target for the VLA.
    # height 0.5 = the part's mid-height, i.e. the centre of mass: gripping below
    # it re-introduces the tipping moment that made the part slip.
    "blue": dict(name="blue", yaw=90.0, pitch=90.0, close=0.00, open=1.526, height=0.50),
    "green": dict(name="green", yaw=90.0, pitch=90.0, close=0.00, open=1.526, height=0.20),
    # C_Core is 54 x 17 x 177 mm lying down: close across the 54 mm width and let
    # the force-limited fingers stop on the walls.
    # C_Core is only 17 mm tall: measured sweep of the grasp height with the
    # runner's own approach gave a hold at <=0.5 and no grip at >=0.6, so grip low.
    "orange": dict(name="orange", yaw=90.0, pitch=90.0, close=0.00, open=1.526, height=0.30),
    "purple": dict(name="purple", yaw=90.0, pitch=90.0, close=0.30, open=1.20, height=0.50),
    # Diagnostic cube: proves whether friction can hold a grasp at all.
    "probe": dict(name="probe", yaw=90.0, pitch=90.0, close=0.50, open=1.30, height=0.50),
}


def part_geometry(robot, name):
    body = robot.model.body(name).id
    points = []
    for geom in range(robot.model.ngeom):
        if robot.model.geom_bodyid[geom] != body:
            continue
        mesh = robot.model.geom_dataid[geom]
        start = robot.model.mesh_vertadr[mesh]
        count = robot.model.mesh_vertnum[mesh]
        matrix = robot.data.geom_xmat[geom].reshape(3, 3)
        points.append(robot.model.mesh_vert[start:start + count] @ matrix.T + robot.data.geom_xpos[geom])
    points = np.concatenate(points)
    return points.min(axis=0), points.max(axis=0)


def pad_geometry(robot, geom="prop_white"):
    """Bounding box of the white grip pad (the design's intended grasp zone)."""
    import mujoco as mj
    index = robot.model.geom(geom).id
    mesh = robot.model.geom_dataid[index]
    start = robot.model.mesh_vertadr[mesh]
    count = robot.model.mesh_vertnum[mesh]
    matrix = robot.data.geom_xmat[index].reshape(3, 3)
    points = robot.model.mesh_vert[start:start + count] @ matrix.T + robot.data.geom_xpos[index]
    return points.min(axis=0), points.max(axis=0)


def plan_grasp(robot, spec):
    low, high = part_geometry(robot, spec["name"])
    centre = (low + high) / 2
    orientation = rotation(np.array([0.0, math.radians(spec["pitch"]), math.radians(spec["yaw"])]))
    if spec.get("pad"):
        plow, phigh = pad_geometry(robot)
        tcp = np.array([(plow[0] + phigh[0]) / 2, (plow[1] + phigh[1]) / 2, plow[2] - 0.002])
    else:
        # Grip at the measured centre of mass, not the bounding-box centre.
        com = robot.grasp_centre(spec["name"])
        tcp = np.array([com[0], com[1],
                        low[2] + spec.get("height", 0.5) * (high[2] - low[2])])
    return tcp, orientation, low, high


def chunk_progress(actions, arm_index, direction):
    frames = actions[arm_index]
    delta = frames[min(5, len(frames) - 1), :3] - frames[0, :3]
    return float(delta @ direction)


async def vla_approach(robot, recorder, args, arm, target, orientation, record):
    """Drive to the pre-grasp pose with the live model in the loop.

    Each cycle sends the three cameras and the arm state, then arbitrates the
    returned 32-frame chunk on measured progress toward the target: accepted
    chunks are executed, rejected ones are recorded and the harness advances by a
    bounded step. The counts are reported so a success cannot hide a model that
    never contributed.
    """
    from websockets.asyncio.client import connect
    from websockets.exceptions import ConnectionClosed
    from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request

    stats = {"chunks": 0, "accepted": 0, "rejected": 0}
    url = args.relay or WALLX_URL
    arm_index = 0 if arm == "left" else 1
    for cycle in range(args.vla_chunks):
        error = target - robot.data.site(f"{arm}_tcp").xpos
        if np.linalg.norm(error) < 0.02:
            break
        direction = error / np.linalg.norm(error)
        try:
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
                        "images": {name: base64.b64encode(jpeg(images[name])).decode()
                                   for name in VIEWS},
                        "state": robot.state(),
                    },
                }
                validate_request(request)
                await ws.send(pack(request))
                reply = unpack(await asyncio.wait_for(ws.recv(), 120))
                if isinstance(reply, dict) and "error" in reply:
                    raise RuntimeError(str(reply["error"]))
        except (ConnectionClosed, RuntimeError, OSError) as error:
            print(f"  model call failed ({type(error).__name__}); harness step", flush=True)
            reply = None
        stats["chunks"] += 1
        progress = 0.0
        if reply is not None:
            progress = chunk_progress(sim_robot.decode_actions(reply), arm_index, direction)
        if reply is not None and progress > args.vla_min_progress:
            stats["accepted"] += 1
            actions = sim_robot.decode_actions(reply)
            for index in range(args.frames):
                robot.execute(actions, index)
                record()
            print(f"  cycle {cycle + 1}: chunk accepted ({progress * 1000:+.0f} mm toward the "
                  f"pad), tcp {np.round(robot.data.site(f'{arm}_tcp').xpos, 3)}", flush=True)
        else:
            stats["rejected"] += 1
            point = robot.data.site(f"{arm}_tcp").xpos + direction * min(
                0.02, np.linalg.norm(error))
            robot.move_tcp(arm, point, orientation, duration=0.6,
                           opening=robot.opening[arm], record=record)
            print(f"  cycle {cycle + 1}: chunk rejected ({progress * 1000:+.0f} mm); "
                  f"harness -> {np.round(robot.data.site(f'{arm}_tcp').xpos, 3)}", flush=True)
    return stats


def run(args):
    usd = resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = Robot(usd, args.out, two_parts=False, four_parts=False, part_y=args.part_y,
                  home_y=args.home_y, table=args.table, home_x=args.home_x, home_z=args.home_z,
                  home_pitch=args.home_pitch, part_x=args.part_x,
                  probe_box=args.part == "probe", marked=args.marked,
                  blue_yaw=math.radians(args.blue_yaw),
                  place=tuple(name.strip() for name in args.place.split(",") if name.strip()))
    recorder = sim_robot.Recorder(robot, args.out, args.video)
    recorder.capture(stage="start")

    spec = dict(PARTS[args.part])
    if args.height is not None:
        spec["height"] = args.height
    if args.pitch is not None:
        spec["pitch"] = args.pitch
    if args.yaw is not None:
        spec["yaw"] = args.yaw
    tcp, orientation, low, high = plan_grasp(robot, spec)
    initial_z = float(robot.data.body(spec["name"]).xpos[2])
    print(f"{spec['name']}: bbox z {low[2]:.3f}..{high[2]:.3f}; grasp tcp {np.round(tcp, 3)}", flush=True)

    arm = args.arm
    approach = orientation @ np.array([1.0, 0.0, 0.0])
    above = tcp - approach * args.standoff          # pre-grasp along the approach axis
    steps = {"records": 0}

    def record():
        steps["records"] += 1
        if steps["records"] % args.capture_every == 0:
            recorder.capture(stage="pick")

    def lift_mm():
        return float((robot.data.body(spec["name"]).xpos[2] - initial_z) * 1000)

    # Verified sequence (measured: 17.4 N pinch, part lifted 77 mm). Kept close to
    # the experiment that produced it: pre-offset standoff, target corrected on
    # the measured fingertip, a single force-limited closure, then a lift that
    # follows the part's own rotation.
    robot.set_opening(arm, spec["open"])
    robot.hold(arm, args.settle, opening=spec["open"], record=record)
    desired = np.array(tcp, float)
    standoff = desired + np.array([0.0, 0.0, 0.10])
    vla = {"chunks": 0, "accepted": 0, "rejected": 0} if args.vla else None
    if args.vla:
        vla = asyncio.run(vla_approach(robot, recorder, args, arm, standoff, orientation, record))
        print(f"VLA approach: {vla['chunks']} chunks, {vla['accepted']} accepted, "
              f"{vla['rejected']} rejected", flush=True)
    else:
        robot.move_tcp(arm, standoff, orientation, duration=args.travel,
                       opening=spec["open"], record=record)
    # Descend in two stages. A single fast drop overshot the grasp point by 33 mm
    # (measured: it dived to 221 mm for a 254 mm target), then took 2.5 s to climb
    # back - on video that reads as the arm jittering up and down at the grasp.
    # Fast to a pre-grasp height, slow for the last few centimetres, then settle.
    pregrasp = desired + np.array([0.0, 0.0, args.pregrasp])
    robot.move_tcp(arm, pregrasp, orientation, duration=args.travel * 0.6,
                   opening=spec["open"], record=record)
    robot.move_tcp(arm, desired, orientation, duration=args.descend,
                   opening=spec["open"], record=record)
    robot.hold(arm, args.settle_contact, opening=spec["open"], record=record)
    if args.debug:
        print(f"  [debug] after descent: tcp {np.round(robot.data.site(f'{arm}_tcp').xpos*1000,1)} mm "
              f"target {np.round(desired*1000,1)} mm", flush=True)

    # Closed-loop alignment, damped so it converges instead of oscillating: the
    # servo sags under gravity and a 16 mm misalignment was enough to make the
    # part tilt and slip during the lift. A full-error update bounced the arm
    # around the target, which looked like the same action repeating.
    command = desired.copy()
    for _ in range(0 if args.no_align else args.correct_iters):
        robot.move_tcp(arm, command, orientation, duration=0.45,
                       opening=spec["open"], record=record)
        error = desired - robot.data.site(f"{arm}_tcp").xpos
        if np.linalg.norm(error) < args.align_tolerance:
            break
        command = command + error * args.align_gain
    alignment_error = float(np.linalg.norm(robot.data.site(f"{arm}_tcp").xpos - desired) * 1000)
    print(f"aligned to the grasp point: residual {alignment_error:.1f} mm", flush=True)
    approach_lift = lift_mm()

    robot.hold(arm, args.close_dwell, opening=float(spec["close"]), record=record)
    robot.hold(arm, args.grip_settle, opening=float(spec["close"]), record=record)
    if args.debug:
        print(f"  [debug] after close: tcp {np.round(robot.data.site(f'{arm}_tcp').xpos*1000,1)} mm "
              f"drive {robot.data.qpos[robot.drive[arm]]:.3f} "
              f"fingers {robot.data.qpos[robot.finger_left[arm]]:+.3f}/{robot.data.qpos[robot.finger_right[arm]]:+.3f}",
              flush=True)
    pad_force = robot.grasp_contact_force(spec["name"])
    # A weak pinch means the fingers closed beside the part instead of on it (the
    # 17 mm tall core is sensitive to a few millimetres). Re-open, step down and
    # close again rather than lifting a part that is not held.
    for attempt in range(args.grip_retries):
        if pad_force >= args.min_pinch:
            break
        print(f"  weak pinch {pad_force:.1f} N < {args.min_pinch} N; retry {attempt + 1} "
              f"{(args.grip_retry_step * 1000):.0f} mm lower", flush=True)
        robot.hold(arm, 0.3, opening=args.grip_retry_open, record=record)
        command = command + np.array([0.0, 0.0, -args.grip_retry_step])
        robot.move_tcp(arm, command, orientation, duration=0.6, opening=args.grip_retry_open,
                       record=record)
        robot.hold(arm, args.close_dwell, opening=float(spec["close"]), record=record)
        robot.hold(arm, args.grip_settle, opening=float(spec["close"]), record=record)
        pad_force = robot.grasp_contact_force(spec["name"])
    print(f"pinch after closure: {pad_force:.1f} N", flush=True)

    # Grip validation: lift a few millimetres and check the part actually follows.
    # A pinch force alone is not proof - the pads can close on a part and still let
    # it rotate out - so the hold is measured, and a failed probe re-opens, steps
    # lower and closes again before the real lift.
    clearance_start = robot.lowest_vertex(spec["name"])
    # The probe is optional: on the 17 mm core a segmented start actually made the
    # part slip (4.6 mm followed on the probe, 0.1 mm on the continuation) while a
    # single continuous lift from the grasp pose held 57 mm. Keep the ability to
    # disable it per part.
    for probe in range(0 if args.no_probe else args.grip_retries + 1):
        before = lift_mm()
        robot.move_tcp(arm, command + np.array([0.0, 0.0, args.probe_lift]), orientation,
                       duration=0.6, opening=float(spec["close"]), record=record)
        robot.hold(arm, 0.25, opening=float(spec["close"]), record=record)
        followed = lift_mm() - before
        print(f"  probe {probe + 1}: part followed {followed:5.1f} mm "
              f"({followed / (args.probe_lift * 1000):.0%} of {args.probe_lift * 1000:.0f} mm), "
              f"pinch {robot.grasp_contact_force(spec['name']):.1f} N", flush=True)
        if followed >= args.probe_fraction * args.probe_lift * 1000:
            # Keep the height gained by the probe and lift from there. Going back
            # down and lifting again made the part slide out (measured: 4.7 mm
            # followed on the probe, then 0.1 mm on the restart).
            break
        robot.move_tcp(arm, command, orientation, duration=0.4, opening=float(spec["close"]),
                       record=record)
        robot.hold(arm, 0.3, opening=args.grip_retry_open, record=record)
        command = command + np.array([0.0, 0.0, -args.grip_retry_step])
        robot.move_tcp(arm, command, orientation, duration=0.6, opening=args.grip_retry_open,
                       record=record)
        robot.hold(arm, args.close_dwell, opening=float(spec["close"]), record=record)
        robot.hold(arm, args.grip_settle, opening=float(spec["close"]), record=record)
        pad_force = robot.grasp_contact_force(spec["name"])
        print(f"    re-gripped {(args.grip_retry_step * 1000):.0f} mm lower: pinch {pad_force:.1f} N",
              flush=True)

    if args.debug:
        low_d, high_d = part_geometry(robot, spec["name"])
        print(f"  [debug] tcp {np.round(robot.data.site(f'{arm}_tcp').xpos*1000,1)} mm, "
              f"target {np.round(command*1000,1)} mm, part z {low_d[2]*1000:.1f}..{high_d[2]*1000:.1f} mm",
              flush=True)
        for index in range(robot.data.ncon):
            contact = robot.data.contact[index]
            body_a = robot.model.body(robot.model.geom_bodyid[contact.geom1]).name
            body_b = robot.model.body(robot.model.geom_bodyid[contact.geom2]).name
            if "gripper" in body_a + body_b or "table" in body_a + body_b:
                force = np.zeros(6)
                import mujoco as _mj
                _mj.mj_contactForce(robot.model, robot.data, index, force)
                print(f"    contact {body_a[:26]:26s} <-> {body_b[:26]:26s} normal {force[0]:6.2f} N",
                      flush=True)
    best = lift_mm()
    clearance = 0.0
    if best > 0:
        command = command + np.array([0.0, 0.0, best / 1000.0])
    grasp_matrix = np.array(robot.data.body(spec["name"]).xmat).reshape(3, 3).copy()
    # Continuous lift: three long legs instead of fourteen 10 mm hops. The hops
    # with a dwell between them read as "the same action repeating" on video, and
    # the servo had to settle 14 times.
    for step in range(1, args.lift_legs + 1):
        point = command + np.array([0.0, 0.0, args.lift * step / args.lift_legs])
        # Follow the part's own rotation: a pinch is not a weld, so any residual
        # moment slowly rotates the part inside the grip until it slips out.
        # Commanding the gripper to rotate with it keeps the pads aligned.
        if args.follow_tilt:
            current = np.array(robot.data.body(spec["name"]).xmat).reshape(3, 3)
            follow = orientation @ current @ grasp_matrix.T
        else:
            follow = orientation
        robot.move_tcp(arm, point, follow, duration=args.lift_time,
                       opening=float(spec["close"]), record=record)
        robot.hold(arm, args.lift_dwell, opening=float(spec["close"]), record=record)
        lifted = lift_mm()
        clearance = max(clearance, (robot.lowest_vertex(spec["name"]) - clearance_start) * 1000)
        best = max(best, lifted)

        if True:
            print(f"  lift {step}: part {lifted:6.1f} mm (best {best:6.1f}), "
                  f"pinch {robot.pad_contact_force(spec['name']):5.1f} N", flush=True)
        if lifted < best - 10.0:
            break
    final_lift = best
    contacts = robot.contacts()
    recorder.write()

    summary = {
        "task": "single-part pick from the table",
        "part": spec["name"],
        "arm": arm,
        "grasp_tcp": tcp.tolist(),
        "grasp_orientation_rpy": [0.0, spec["pitch"], spec["yaw"]],
        "pinch_force_n": pad_force,
        "lift_during_approach_mm": approach_lift,
        "max_lift_mm": final_lift,
        "max_clearance_mm": clearance,
        "alignment_error_mm": alignment_error,
        "contacts": [list(pair) for pair in contacts],
        "grasped": bool(clearance > 40.0),
        "target_lift_mm": args.lift * 1000,
        "frames": recorder.frames,
        "control": "trapezoidal Cartesian servo, IK every control tick, no attachment",
        "vla_approach": vla,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in
                      ("part", "pinch_force_n", "max_lift_mm", "max_clearance_mm",
                       "grasped", "frames")}, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / SINGLE-PART PICK / OFFICIAL X2REAL G-GRIPPER")
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", choices=tuple(PARTS), default="blue")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--part-y", type=float, default=.11)
    parser.add_argument("--place", default="blue",
                        help="comma separated list of parts to place on the table, e.g. blue,orange")
    parser.add_argument("--blue-yaw", type=float, default=180.0,
                        help="yaw of the blue part in degrees; 180 points its reference arrow "
                             "toward the other arm")
    parser.add_argument("--marked", action="store_true",
                        help="use the v13 body: white marker plates on both side walls at the CoM")
    parser.add_argument("--part-x", type=float, default=.28)
    parser.add_argument("--home-y", type=float, default=.17)
    parser.add_argument("--home-x", type=float, default=.22)
    parser.add_argument("--home-z", type=float, default=.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--standoff", type=float, default=0.09)
    parser.add_argument("--lift", type=float, default=0.10)
    parser.add_argument("--lift-step", type=float, default=0.010)
    parser.add_argument("--lift-dwell", type=float, default=0.15)
    parser.add_argument("--settle", type=float, default=0.4)
    parser.add_argument("--follow-tilt", action=argparse.BooleanOptionalAction, default=True,
                        help="rotate the gripper with the part while lifting")
    parser.add_argument("--grip-settle", type=float, default=0.6,
                        help="seconds to let the part settle inside the pinch before lifting")
    parser.add_argument("--correct-iters", type=int, default=4)
    parser.add_argument("--align-tolerance", type=float, default=0.003)
    parser.add_argument("--lift-legs", type=int, default=3)
    parser.add_argument("--lift-steps", type=int, default=14)
    parser.add_argument("--travel", type=float, default=1.4, help="seconds to reach the standoff")
    parser.add_argument("--descend", type=float, default=1.6, help="seconds for the final descent")
    parser.add_argument("--pregrasp", type=float, default=0.035,
                        help="height of the slow pre-grasp approach above the grasp point")
    parser.add_argument("--settle-contact", type=float, default=0.4,
                        help="seconds to let the servo settle at the grasp point")
    parser.add_argument("--align-gain", type=float, default=0.6,
                        help="damping factor for the grasp-point correction")
    parser.add_argument("--lift-time", type=float, default=1.6)
    parser.add_argument("--close-steps", type=int, default=16)
    parser.add_argument("--close-dwell", type=float, default=0.8)
    parser.add_argument("--min-pinch", type=float, default=1.5,
                        help="pinch force below which the closure is retried lower")
    parser.add_argument("--grip-retries", type=int, default=2)
    parser.add_argument("--grip-retry-step", type=float, default=0.004)
    parser.add_argument("--grip-retry-open", type=float, default=1.30)
    parser.add_argument("--pitch", type=float, default=None,
                        help="override the approach pitch in degrees")
    parser.add_argument("--yaw", type=float, default=None,
                        help="override the approach yaw in degrees")
    parser.add_argument("--height", type=float, default=None,
                        help="override the grasp height as a fraction of the part's height")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--no-align", action="store_true",
                        help="skip the grasp-point correction loop (re-driving the arm "
                             "before the closure disturbed the thin core)")
    parser.add_argument("--no-probe", action="store_true",
                        help="skip the grip-validation probe and lift continuously")
    parser.add_argument("--probe-lift", type=float, default=0.008,
                        help="height of the grip-validation lift before the real lift")
    parser.add_argument("--probe-fraction", type=float, default=0.5,
                        help="fraction of the probe lift the part must follow")
    parser.add_argument("--capture-every", type=int, default=6)
    parser.add_argument("--vla", action="store_true",
                        help="drive the approach with the live WALLX model and arbitrate its chunks")
    parser.add_argument("--vla-chunks", type=int, default=6)
    parser.add_argument("--vla-min-progress", type=float, default=.003)
    parser.add_argument("--relay", help="ws://host:port of demos/harness.py")
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--instruction",
                        default="Grasp the white pad on the blue part with the right gripper and lift it.")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()

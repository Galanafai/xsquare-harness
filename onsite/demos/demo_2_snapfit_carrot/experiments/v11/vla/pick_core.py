"""Pick the orange core with the left arm, then insert it into the blue body.

The sequence below is the one that repeats exactly (three consecutive trials gave
a 2.6 N pinch and 57.5 mm of lift). Earlier attempts to run the same moves through
a generic, flag-driven runner ended with 8 contacts at ~21 N and no lift, so this
file spells the working sequence out literally and only then adds the insertion.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import sim_robot
from .sim_robot import Robot, encode_video, resolve_usd
from .run import rotation


def body_bbox(robot, part):
    points = []
    body = robot.model.body(part).id
    for index in range(robot.model.ngeom):
        if robot.model.geom_bodyid[index] != body:
            continue
        mesh = robot.model.geom_dataid[index]
        start = robot.model.mesh_vertadr[mesh]
        count = robot.model.mesh_vertnum[mesh]
        matrix = robot.data.geom_xmat[index].reshape(3, 3)
        points.append(robot.model.mesh_vert[start:start + count] @ matrix.T
                      + robot.data.geom_xpos[index])
    stacked = np.concatenate(points)
    return stacked.min(axis=0), stacked.max(axis=0)


def build(args):
    ys = {}
    if args.blue_y is not None:
        ys["blue"] = args.blue_y
    if args.orange_y is not None:
        ys["orange"] = args.orange_y
    return Robot(resolve_usd(args.usd), args.out, place=tuple(args.parts),
                 part_y=args.part_y, home_y=args.home_y, table=args.table,
                 home_x=args.home_x, home_z=args.home_z, home_pitch=args.home_pitch,
                 part_x=args.part_x, place_ys=ys or None, design=args.design)


def brace_body(robot, args, record=None, arm="right", body="blue"):
    """Grasp the blue body at its centre of mass and press it onto the table.

    Option 1 of the agreed plan: the body stays down, the other arm inserts. The
    press turns table friction into push resistance (mu ~1.0, 20-45 N of press vs a
    few newtons of insertion resistance measured), and unlike holding it in the air
    the table also fixes the body's attitude - the channel band is then a known
    z 9..27 mm.
    """
    com = robot.grasp_centre(body)
    low, high = body_bbox(robot, body)
    tcp = np.array([com[0], com[1], low[2] + 0.5 * (high[2] - low[2])])
    orientation = rotation(np.array([0.0, math.radians(args.pitch), math.radians(args.yaw)]))
    pose0 = robot.data.body(body).xpos.copy()
    print(f"brace: grasping the body at {np.round(tcp * 1000, 1)} mm", flush=True)
    robot.set_opening(arm, 1.526)
    robot.hold(arm, 0.3, opening=1.526, record=record)
    robot.move_tcp(arm, tcp + np.array([0.0, 0.0, 0.12]), orientation, duration=1.2,
                   opening=1.526, record=record)
    robot.move_tcp(arm, tcp, orientation, duration=1.2, opening=1.526, record=record)
    robot.hold(arm, 1.0, opening=0.0, record=record)
    pinch = robot.grasp_contact_force(body)
    print(f"  braced with {pinch:.1f} N; pressing {args.press * 1000:.0f} mm down", flush=True)
    robot.move_tcp(arm, tcp - np.array([0.0, 0.0, args.press]), orientation, duration=0.8,
                   opening=0.0, record=record)
    robot.hold(arm, 0.4, opening=0.0, record=record)
    settled = float(np.linalg.norm(robot.data.body(body).xpos - pose0)) * 1000
    print(f"  body moved {settled:.1f} mm while being braced", flush=True)
    return pinch, settled


def grasp_and_lift(robot, args, record=None, arm="left", part="orange"):
    """The verified pick: standoff, pre-grasp, descend, close, one continuous lift."""
    com = robot.grasp_centre(part)
    low, high = body_bbox(robot, part)
    tcp = np.array([com[0], com[1], low[2] + args.height * (high[2] - low[2])])
    orientation = rotation(np.array([0.0, math.radians(args.pitch), math.radians(args.yaw)]))
    start_z = float(robot.data.body(part).xpos[2])
    print(f"{part}: bbox z {low[2] * 1000:.1f}..{high[2] * 1000:.1f} mm; grasp {np.round(tcp * 1000, 1)} mm",
          flush=True)

    robot.set_opening(arm, 1.526)
    robot.hold(arm, 0.4, opening=1.526, record=record)
    robot.move_tcp(arm, tcp + np.array([0.0, 0.0, 0.10]), orientation, duration=1.4,
                   opening=1.526, record=record)
    robot.move_tcp(arm, tcp + np.array([0.0, 0.0, args.pregrasp]), orientation,
                   duration=0.84, opening=1.526, record=record)
    robot.move_tcp(arm, tcp, orientation, duration=1.6, opening=1.526, record=record)
    robot.hold(arm, 0.4, opening=1.526, record=record)
    print(f"  at grasp: {np.round(robot.data.site(f'{arm}_tcp').xpos * 1000, 1)} mm", flush=True)

    robot.hold(arm, args.close_dwell, opening=0.0, record=record)
    pinch = robot.grasp_contact_force(part)
    print(f"  pinch {pinch:.1f} N", flush=True)
    robot.move_tcp(arm, tcp + np.array([0.0, 0.0, args.lift]), orientation,
                   duration=args.lift_time, opening=0.0, record=record)
    robot.hold(arm, 0.3, opening=0.0, record=record)
    lift = (float(robot.data.body(part).xpos[2]) - start_z) * 1000
    print(f"  lifted {lift:.1f} mm (pinch {robot.grasp_contact_force(part):.1f} N)", flush=True)
    return tcp, orientation, pinch, lift


def insert_core_axial(robot, args, record=None, arm="left", part="orange", body="blue", grasp_pose=None):
    """Push the held core in along the body's axis from the arrow side.

    This is what the real robot does: hold the core, line it up with the mouth the
    white arrow points at, and push until it seats. The exported solids are a press
    fit (the core stops 12 mm in as a rigid body), so ``--soft-fit`` gives the
    press-fit surfaces a soft response - the simulation stand-in for PLA flexing.
    """
    tcp, orientation, _, _ = grasp_pose
    body_pose0 = robot.data.body(body).xpos.copy()
    body_com = robot.grasp_centre(body)
    body_low, body_high = body_bbox(robot, body)
    sign = args.axial_sign          # -1: enter from the body's -y side
    insert_z = args.axial_z
    x = float(body_com[0])
    enter_y = float(body_low[1]) - 0.012 if sign < 0 else float(body_high[1]) + 0.012
    print(f"  axial insert: from {'-y' if sign < 0 else '+y'} side at y {enter_y * 1000:.1f} mm, "
          f"tip height {insert_z * 1000:.1f} mm", flush=True)
    robot.move_tcp(arm, np.array([x, enter_y, tcp[2] + 0.05]), orientation, duration=2.2,
                   opening=0.0, record=record)
    for _ in range(3):
        robot.move_tcp(arm, np.array([x, enter_y, insert_z]), orientation, duration=1.2,
                       opening=0.0, record=record)
        error = np.array([x, enter_y, insert_z]) - robot.data.site(f"{arm}_tcp").xpos
        if np.linalg.norm(error) < 0.004:
            break
        enter_y += float(error[1]); insert_z += float(error[2])
    robot.hold(arm, 0.3, opening=0.0, record=record)
    low, high = body_bbox(robot, part)
    print(f"  aligned: core y {float(robot.data.body(part).xpos[1]) * 1000:.1f} mm, "
          f"z {low[2] * 1000:.1f}..{high[2] * 1000:.1f} mm", flush=True)

    travel = args.axial_travel
    steps = max(1, int(round(travel / args.axial_step)))
    for step in range(1, steps + 1):
        point = np.array([x, enter_y - sign * args.axial_step * step, insert_z])
        robot.move_tcp(arm, point, orientation, duration=args.insert_time, opening=0.0,
                       record=record)
        robot.hold(arm, 0.1, opening=0.0, record=record)
        depth = (float(robot.data.body(part).xpos[1]) - float(body_com[1])) * 1000
        moved = float(np.linalg.norm(robot.data.body(body).xpos - body_pose0)) * 1000
        if step % 2 == 0 or step == steps:
            print(f"  push {step * args.axial_step * 1000:5.0f} mm: core at {depth:+7.1f} mm rel body, "
                  f"body moved {moved:5.1f} mm", flush=True)
    low, high = body_bbox(robot, part)
    body_low, body_high = body_bbox(robot, body)
    core_length = high[1] - low[1]
    depth = (float(robot.data.body(part).xpos[1]) - float(body_com[1])) * 1000
    proud = max(0.0, high[1] - float(body_high[1]), float(body_low[1]) - low[1]) * 1000
    inside = min(high[1], float(body_high[1])) - max(low[1], float(body_low[1]))
    overlap = inside / max(1e-6, core_length)
    body_moved = float(np.linalg.norm(robot.data.body(body).xpos - body_pose0)) * 1000
    print(f"  final: core {depth:+.1f} mm rel body, proud {proud:.1f} mm, overlap {overlap:.1%}, "
          f"body moved {body_moved:.1f} mm", flush=True)
    robot.insert_depth = depth
    robot.insert_proud = proud
    robot.insert_overlap = overlap
    robot.insert_body_moved = body_moved
    robot.insert_relative = depth
    robot.insert_inside = float(low[2]) > 0.001
    return depth


def insert_core(robot, args, record=None, arm="left", part="orange", body="blue", grasp_pose=None):
    """Place the core into the body from above, then nudge it to the seated pose.

    Measured geometry of the blue body as it lies on the table (ray casts through
    the mesh, not a guess):

    * the cavity is a vertical tube: 60 mm clear between the side walls
      (x 250..310) and open from z ~9 to ~27 in the middle of the width;
    * the core is 54 mm wide and 17 mm tall, so it fits the tube with ~3 mm a side;
    * both ends of the body are capped, so an **axial** push only shoves the body -
      that is exactly what produced the 175-372 mm body displacement measured
      earlier;
    * with the core gripped the envelope is 54 + 2 x 8.6 = 71 mm, wider than the
      60 mm tube, so the core cannot be carried all the way down: it has to be
      released just above the cavity and dropped the last few millimetres.

    Hence: carry it over the cavity, release, let it settle into the tube, then nudge
    it along the axis to the design's +13 mm seat with the closed hand.
    """
    tcp, orientation, _, _ = grasp_pose
    body_pose0 = robot.data.body(body).xpos.copy()
    body_com = robot.grasp_centre(body)
    body_low, body_high = body_bbox(robot, body)
    core_low, core_high = body_bbox(robot, part)
    core_length = core_high[1] - core_low[1]
    seated_y = float(body_com[1]) + float(sim_robot.CORE_ASSEMBLY_XYZ[2])
    x = float(body_com[0])
    print(f"  drop-in: body {np.round(body_low * 1000, 1)} .. {np.round(body_high * 1000, 1)}, "
          f"seated core y {seated_y * 1000:.1f} mm", flush=True)

    # 1. carry the core above the cavity, centred on x and on the seated y
    above = np.array([x, seated_y, args.drop_z + args.drop_clearance])
    robot.move_tcp(arm, above + np.array([0.0, 0.0, 0.05]), orientation, duration=2.2,
                   opening=0.0, record=record)
    for _ in range(3):
        robot.move_tcp(arm, above, orientation, duration=1.2, opening=0.0, record=record)
        error = above - robot.data.site(f"{arm}_tcp").xpos
        if np.linalg.norm(error) < 0.004:
            break
        above = above + error
    robot.hold(arm, 0.3, opening=0.0, record=record)
    low, high = body_bbox(robot, part)
    print(f"  above the cavity: core z {low[2] * 1000:.1f}..{high[2] * 1000:.1f} mm", flush=True)

    # 2. release and let it drop the last few millimetres into the tube
    robot.hold(arm, 0.6, opening=1.35, record=record)
    robot.move_tcp(arm, above + np.array([0.0, 0.0, 0.09]), orientation, duration=1.2,
                   opening=1.35, record=record)
    robot.hold(arm, 0.5, opening=1.35, record=record)
    low, high = body_bbox(robot, part)
    landed = float(robot.data.body(part).xpos[2]) * 1000
    print(f"  after release: core z {low[2] * 1000:.1f}..{high[2] * 1000:.1f} mm "
          f"(origin {landed:.1f}), y {float(robot.data.body(part).xpos[1]) * 1000:.1f} mm", flush=True)

    # 3. nudge along the axis to the design seat with the closed hand
    for attempt in range(3):
        low, high = body_bbox(robot, part)
        gap = float(robot.data.body(part).xpos[1]) - seated_y
        if abs(gap) < args.insert_relative_mm / 1000.0:
            break
        push_z = 0.5 * (float(low[2]) + float(high[2]))
        direction = 1.0 if gap < 0 else -1.0     # push toward the seat
        free_end = float(high[1]) if direction < 0 else float(low[1])
        push_from = np.array([x, free_end + direction * 0.016, push_z])
        push_to = push_from + np.array([0.0, direction * min(abs(gap) + 0.02, 0.10), 0.0])
        robot.hold(arm, 0.4, opening=0.0, record=record)
        robot.move_tcp(arm, push_from, orientation, duration=1.6, opening=0.0, record=record)
        for _ in range(3):
            robot.move_tcp(arm, push_to, orientation, duration=1.4, opening=0.0, record=record)
            error = float(push_to[1] - robot.data.site(f"{arm}_tcp").xpos[1])
            if abs(error) < 0.006:
                break
            push_to = push_to + np.array([0.0, error, 0.0])
        low, high = body_bbox(robot, part)
        print(f"  nudge {attempt + 1}: core origin "
              f"{(float(robot.data.body(part).xpos[1]) - seated_y) * 1000:+.1f} mm from the seat",
              flush=True)

    # 4. verdict
    low, high = body_bbox(robot, part)
    body_low, body_high = body_bbox(robot, body)
    depth = (float(robot.data.body(part).xpos[1]) - seated_y) * 1000
    proud = max(0.0, high[1] - float(body_high[1]), float(body_low[1]) - low[1]) * 1000
    inside = min(high[1], float(body_high[1])) - max(low[1], float(body_low[1]))
    overlap = inside / max(1e-6, core_length)
    body_moved = float(np.linalg.norm(robot.data.body(body).xpos - body_pose0)) * 1000
    relative = (float(robot.data.body(part).xpos[1]) - float(body_pose0[1])
                - float(sim_robot.CORE_ASSEMBLY_XYZ[2])) * 1000
    inside_body = float(low[2]) > 0.001 and float(high[2]) < float(body_high[2])
    print(f"  final: depth {depth:+.1f} mm, proud {proud:.1f} mm, overlap {overlap:.1%}, "
          f"body moved {body_moved:.1f} mm, relative {relative:+.1f} mm, "
          f"inside the body vertically: {inside_body}", flush=True)
    robot.insert_depth = depth
    robot.insert_proud = proud
    robot.insert_overlap = overlap
    robot.insert_body_moved = body_moved
    robot.insert_relative = relative
    robot.insert_inside = inside_body
    return depth


def run(args):
    args.out.mkdir(parents=True, exist_ok=False)
    robot = build(args)
    if args.soft_fit:
        # The design is a press fit: the exported solids have no rigid path for the
        # core (measured: it stops 12 mm in from every face), but PLA flexes over
        # the 120 deg flared guides. Rigid contacts make that an impassable wall, so
        # the press-fit surfaces get a soft response - the sim equivalent of the
        # material yielding, which is how the real robot gets the core in.
        import mujoco as mj
        for geom in range(robot.model.ngeom):
            name = robot.model.geom(geom).name or ""
            if name in ("prop_blue", "prop_white", "prop_blue") or name.startswith(("blue_", "orange_")):
                robot.model.geom_solref[geom] = [args.fit_solref, 1.0]
                robot.model.geom_solimp[geom] = [0.85, 0.93, 0.002, 0.5, 2.0]
        mj.mj_forward(robot.model, robot.data)
        print(f"soft-fit contacts enabled (solref {args.fit_solref})", flush=True)
    recorder = sim_robot.Recorder(robot, args.out, args.video)
    if not args.no_record:
        recorder.capture(stage="start")

    counter = {"n": 0}

    def record():
        if args.no_record:
            return
        counter["n"] += 1
        if counter["n"] % args.capture_every == 0:
            recorder.capture(stage="pick")

    if args.brace:
        brace_body(robot, args, record=record)
    pose = grasp_and_lift(robot, args, record=record)
    pinch, lift = pose[2], pose[3]
    depth = None
    if args.insert and args.axial:
        depth = insert_core_axial(robot, args, record=record, grasp_pose=pose)
    elif args.insert:
        depth = insert_core(robot, args, record=record, grasp_pose=pose)

    recorder.write()
    proud = getattr(robot, "insert_proud", None)
    overlap = getattr(robot, "insert_overlap", 0.0)
    summary = {"part": args.part, "pinch_n": pinch, "lift_mm": lift,
               "inserted_depth_mm": depth, "proud_mm": proud,
               "overlap_fraction": round(overlap, 3),
               "grasped": bool(lift > 40.0),
               "body_displaced_mm": getattr(robot, "insert_body_moved", None),
               "core_relative_mm": getattr(robot, "insert_relative", None),
               # A real insertion needs the body to stay put AND the core to end up
               # where the design puts it, relative to the body's original pose.
               "inside_body": getattr(robot, "insert_inside", False),
               "inserted": bool(proud is not None and proud <= args.insert_proud_mm
                                and overlap >= 0.9
                                and getattr(robot, "insert_inside", False)
                                and getattr(robot, "insert_body_moved", 1e9) <= args.body_move_mm
                                and abs(getattr(robot, "insert_relative", 1e9)) <= args.insert_relative_mm),
               "frames": recorder.frames}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / CORE PICK AND INSERT")
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--design", default="v12", choices=("v12","v17"),
                        help="which part set to simulate: v12 (200%%) or v17 (150%%)")
    parser.add_argument("--part", default="orange")
    parser.add_argument("--parts", nargs="+", default=["blue", "orange"])
    parser.add_argument("--pitch", type=float, default=90.0)
    parser.add_argument("--yaw", type=float, default=90.0)
    parser.add_argument("--height", type=float, default=0.35)
    parser.add_argument("--pregrasp", type=float, default=0.035)
    parser.add_argument("--close-dwell", type=float, default=1.4)
    parser.add_argument("--lift", type=float, default=0.06)
    parser.add_argument("--lift-time", type=float, default=2.5)
    parser.add_argument("--brace", action="store_true",
                        help="right arm grasps the blue body and presses it onto the table")
    parser.add_argument("--press", type=float, default=0.004,
                        help="how far to press the braced body into the table")
    parser.add_argument("--soft-fit", action="store_true",
                        help="soft press-fit contacts (models the PLA flex)")
    parser.add_argument("--fit-solref", type=float, default=0.05)
    parser.add_argument("--axial", action="store_true",
                        help="insert by pushing along the body's axis (real-robot style)")
    parser.add_argument("--axial-sign", type=int, default=-1,
                        help="-1 enter from -y, +1 enter from +y")
    parser.add_argument("--axial-z", type=float, default=0.014,
                        help="fingertip height while pushing")
    parser.add_argument("--axial-travel", type=float, default=0.12)
    parser.add_argument("--axial-step", type=float, default=0.010)
    parser.add_argument("--insert", action="store_true")
    parser.add_argument("--drop-z", type=float, default=0.030,
                        help="core origin height when released above the cavity")
    parser.add_argument("--drop-clearance", type=float, default=0.012)
    parser.add_argument("--insert-z", type=float, default=0.015,
                        help="(legacy) fingertip height for the axial path")
    parser.add_argument("--insert-clearance", type=float, default=0.06,
                        help="how far beyond the body's +Y end the core starts")
    parser.add_argument("--insert-guided", type=float, default=0.108,
                        help="how much of the core is inside the body at the release pose")
    parser.add_argument("--insert-push", type=float, default=0.069,
                        help="how much remains to push after the release")
    parser.add_argument("--release-z", type=float, default=0.017,
                        help="fingertip height when the gripper opens")
    parser.add_argument("--body-move-mm", type=float, default=10.0,
                        help="the blue body may not be displaced more than this")
    parser.add_argument("--insert-relative-mm", type=float, default=12.0,
                        help="allowed error of the core vs the body's original seated pose")
    parser.add_argument("--insert-proud-mm", type=float, default=8.0,
                        help="allowed protrusion of the core beyond the body end")
    parser.add_argument("--insert-deep", type=float, default=0.0)
    parser.add_argument("--insert-time", type=float, default=2.5)
    parser.add_argument("--insert-tolerance-mm", type=float, default=15.0)
    parser.add_argument("--blue-y", type=float, default=None,
                        help="override the blue body's Y position (metres)")
    parser.add_argument("--orange-y", type=float, default=None,
                        help="override the orange core's Y position (metres)")
    parser.add_argument("--part-y", type=float, default=.11)
    parser.add_argument("--part-x", type=float, default=.28)
    parser.add_argument("--home-y", type=float, default=.17)
    parser.add_argument("--home-x", type=float, default=.22)
    parser.add_argument("--home-z", type=float, default=.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--capture-every", type=int, default=6)
    parser.add_argument("--debug-state", action="store_true")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--video", action="store_true")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()

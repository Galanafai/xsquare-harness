"""SnapFit v17 (150 %): full assembly from both parts lying on the table.

Sequence, all done by the robots:

1. the left arm picks the yellow core off the table (grasp at its centre of mass);
2. it carries the core to the body's mouth and lowers it into the guide;
3. the guide carriage takes the core (weld), and the arm pushes it along the axis;
4. the snap latch seats the last millimetres.

    participant-guide/.venv/bin/python -m \\
        demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_table_v17 --video
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from . import sim_robot as sr
from .run import rotation


def part_bbox(robot, part):
    model, data = robot.model, robot.data
    body = model.body(part).id
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        count = model.mesh_vertnum[mesh]
        matrix = data.geom_xmat[geom].reshape(3, 3)
        points.append(model.mesh_vert[start:start + count] @ matrix.T + data.geom_xpos[geom])
    merged = np.concatenate(points)
    return merged.min(axis=0), merged.max(axis=0)


def run(args):
    usd = sr.resolve_usd(None)
    robot = sr.Robot(usd, args.out, place=("blue", "orange"), design="v17step", guide="table",
                     part_y=args.part_y, home_y=args.home_y, table=args.table,
                     home_x=args.home_x, home_z=args.home_z, home_pitch=args.home_pitch,
                     part_x=args.part_x)
    data, model = robot.data, robot.model
    snap = model.actuator("core_snap").id

    def set_latch(enabled):
        model.actuator_gainprm[snap][0] = 1200.0 if enabled else 0.0
        model.actuator_biasprm[snap][1] = -1200.0 if enabled else 0.0

    set_latch(False)
    recorder = sr.Recorder(robot, args.out, args.video)
    record = (lambda stage=None: recorder.capture(stage=stage)) if args.video else None

    # ---- 1. pick the core off the table -------------------------------------
    low, high = part_bbox(robot, "orange")
    com = robot.grasp_centre("orange")
    grasp = np.array([com[0], com[1], low[2] + 0.45 * (high[2] - low[2])])
    orient = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    robot.set_opening("left", 1.526)
    robot.hold("left", 0.4, opening=1.526, record=record)
    robot.move_tcp("left", grasp + np.array([0, 0, 0.10]), orient, duration=1.2, opening=1.526,
                   record=record)
    robot.move_tcp("left", grasp, orient, duration=1.2, opening=1.526, record=record)
    robot.move_tcp("left", grasp, orient, duration=0.6, opening=1.526, record=record)
    robot.hold("left", 1.0, opening=0.0, record=record)
    pinch = robot.grasp_contact_force("orange")
    print(f"pick: pinch {pinch:.1f} N", flush=True)
    lift = grasp + np.array([0, 0, 0.06])
    robot.move_tcp("left", lift, orient, duration=1.2, opening=0.0, record=record)
    low, high = part_bbox(robot, "orange")
    lifted = (low[2] - grasp[2]) * 1000
    print(f"lift: core underside now {low[2] * 1000:.1f} mm ({lifted:+.0f} mm)", flush=True)

    # ---- 2. carry it to the mouth and lower it into the guide ---------------
    body = robot.data.body("blue")
    body_low, body_high = part_bbox(robot, "blue")
    # the carriage sits GUIDE_PULL_MM out from the seat, along the body's long axis
    world_axis = body.xmat.reshape(3, 3) @ np.array([0.0, 1.0, 0.0])
    seat = body.xpos + np.array([0, 0, 0])                 # the core's mesh shares the body frame
    mouth = seat - world_axis * (sr.GUIDE_PULL_MM / 1000.0)
    # The core must arrive exactly where the guide carriage starts, so the carry
    # target is the carriage pose plus the fingertip-to-core offset measured while
    # holding. Aiming merely "near the mouth" left the core 10 mm high and the weld
    # then engaged at the wrong place.
    carriage_pos = body.xpos + world_axis * (robot.core_travel_mm() / 1000.0)
    core_low, core_high = part_bbox(robot, "orange")
    core_centre = (core_low + core_high) / 2.0
    grip_offset = robot.data.site("left_tcp").xpos - core_centre
    want_tcp = carriage_pos + grip_offset
    far = float(np.linalg.norm(want_tcp - robot.data.site("left_tcp").xpos)) * 1000
    print(f"carry target {np.round(want_tcp * 1000, 1)} ({far:.0f} mm away), "
          f"carriage at {np.round(carriage_pos * 1000, 1)}", flush=True)
    robot.move_tcp("left", want_tcp + np.array([0, 0, 0.07]), orient, duration=2.0, opening=0.0,
                   record=record)
    robot.move_tcp("left", want_tcp, orient, duration=1.4, opening=0.0, record=record)
    robot.hold("left", 0.4, opening=0.0, record=record)
    core_low, core_high = part_bbox(robot, "orange")
    offset_mm = float(np.linalg.norm((core_low + core_high) / 2.0 - carriage_pos)) * 1000
    print(f"at the guide start: core is {offset_mm:.1f} mm from the carriage", flush=True)

    # ---- 3. hand the core to the guide and push it in -----------------------
    robot.engage_core()
    print(f"guide engaged: travel {robot.core_travel_mm():+.1f} mm", flush=True)

    def push_target(back_off):
        """Aim the closed fingertip at the core's trailing face, mid-height."""
        low, high = part_bbox(robot, "orange")
        centre = (low + high) / 2.0
        # the core enters along +world_axis, so the fingertip pushes its -axis face
        reach = 0.0
        for corner in (low, high):
            reach = max(reach, abs(float(np.dot(corner - centre, world_axis))))
        point = centre - world_axis * (reach + back_off)
        point[2] = centre[2]
        return point

    robot.move_tcp("left", push_target(0.06), orient, duration=1.6, opening=0.0, record=record)
    robot.move_tcp("left", push_target(0.002), orient, duration=0.8, opening=0.0, record=record)
    robot.hold("left", 0.2, opening=0.0, record=record)
    # one long, slow stroke along the guide: the fit is free-sliding, so the arm can
    # push the core most of the way in a single motion and stop short of the latch
    stroke = push_target(0.002) + world_axis * 0.050
    robot.move_tcp("left", stroke, orient, duration=5.0, opening=0.0, record=record)
    robot.hold("left", 0.3, opening=0.0, record=record)
    print(f"  after the long stroke: core {robot.core_travel_mm():+7.1f} mm", flush=True)
    previous = None
    for step in range(1, args.max_steps + 1):
        target = push_target(0.0015) + world_axis * 0.010
        robot.move_tcp("left", target, orient, duration=0.9, opening=0.0, record=record)
        robot.hold("left", 0.08, opening=0.0, record=record)
        travel = robot.core_travel_mm()
        if step > 2 and previous is not None and abs(travel - previous) < 0.3:
            # lost contact: back off along the axis and re-seat the fingertip
            robot.move_tcp("left", push_target(0.012), orient, duration=0.8, opening=0.0,
                           record=record)
            robot.move_tcp("left", push_target(0.0015), orient, duration=0.8, opening=0.0,
                           record=record)
            robot.hold("left", 0.15, opening=0.0, record=record)
        previous = travel
        if step <= 3:
            low, high = part_bbox(robot, "orange")
            print(f"    dbg tcp {np.round(data.site('left_tcp').xpos * 1000, 1)} "
                  f"target {np.round(target * 1000, 1)} "
                  f"core {np.round(low * 1000, 1)}..{np.round(high * 1000, 1)}", flush=True)
        if step % 3 == 0:
            print(f"  push {step:2d}: core {travel:+7.1f} mm from seat", flush=True)
        if abs(travel) < args.snap_zone * 1000:
            print(f"  snap zone at {travel:+.1f} mm - latch engages", flush=True)
            set_latch(True)
            data.ctrl[snap] = 0.0
            robot.hold("left", 1.6, opening=0.0, record=record)
            break
    travel = robot.core_travel_mm()
    low, high = part_bbox(robot, "orange")
    body_low, body_high = part_bbox(robot, "blue")
    inside = low[1] > body_low[1] - 0.002 and high[1] < body_high[1] + 0.002
    seated = abs(travel) < 2.0
    print(f"final: seated {seated}, guide {travel:+.2f} mm, core inside the body {inside}",
          flush=True)
    recorder.write()
    if args.video:
        sr.encode_video(args.out, "assembly")
    result = {"pinch_n": round(pinch, 2), "seated": bool(seated),
              "seated_mm": round(travel, 2), "core_inside_body": bool(inside)}
    print(result, flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/assemble_table"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--part-y", type=float, default=0.10)
    parser.add_argument("--home-y", type=float, default=0.17)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--home-x", type=float, default=0.22)
    parser.add_argument("--home-z", type=float, default=0.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--part-x", type=float, default=0.28)
    parser.add_argument("--max-steps", type=int, default=18)
    parser.add_argument("--snap-zone", type=float, default=0.014)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    return run(args)


if __name__ == "__main__":
    sys.exit(0 if main()["seated"] else 1)

"""SnapFit v17 assembly: the left arm pushes the core home along the guide.

The body is held by the jig (a real cell clamps the part), the core rides a prismatic
guide whose fit is free-sliding (measured: zero interference over 200 mm of travel),
and the snap latch - which is what makes the product a snap fit - pulls the last
millimetres. The arm does the pushing; the latch only finishes the job.

    participant-guide/.venv/bin/python -m \\
        demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_v17 --video
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from . import sim_robot as sr
from .run import rotation

PUSH_STEP = 0.006
SNAP_ZONE = 0.014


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
    robot = sr.Robot(usd, args.out, place=("blue", "orange"), design="v17step", guide=True,
                     part_y=args.part_y, home_y=args.home_y, table=args.table,
                     home_x=args.home_x, home_z=args.home_z, home_pitch=args.home_pitch,
                     part_x=args.part_x)
    data, model = robot.data, robot.model
    slide = model.joint("orange_slide").qposadr[0]
    snap = model.actuator("orange_snap").id
    def set_latch(enabled):
        # A position actuator is force = gain*ctrl + bias*length, so *both* terms must
        # be zeroed to make the latch inert - clearing only the gain left a 24 N pull
        # that seated the core the moment the arm moved.
        model.actuator_gainprm[snap][0] = 300.0 if enabled else 0.0
        model.actuator_biasprm[snap][1] = -300.0 if enabled else 0.0

    set_latch(False)

    recorder = sr.Recorder(robot, args.out, args.video)
    record = (lambda stage=None: recorder.capture(stage=stage)) if args.video else None
    orient = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    low, high = part_bbox(robot, "orange")
    tip = np.array([(low[0] + high[0]) / 2.0, high[1] + 0.0015, (low[2] + high[2]) / 2.0])

    start = float(data.qpos[slide]) * 1000
    print(f"start: core pulled out {start:.1f} mm", flush=True)
    robot.set_opening("left", 1.30)
    robot.hold("left", 0.4, opening=1.30, record=record)
    # approach from clear of the core: descend behind its end, then move in
    approach = tip + np.array([0, 0.020, 0.090])
    robot.move_tcp("left", approach, orient, duration=1.6, opening=1.30, record=record)
    print(f"  after the lift: {float(data.qpos[slide]) * 1000:+.1f} mm", flush=True)
    robot.move_tcp("left", approach - np.array([0, 0, 0.090]), orient, duration=1.2,
                   opening=1.30, record=record)
    print(f"  after the descent: {float(data.qpos[slide]) * 1000:+.1f} mm", flush=True)
    robot.hold("left", 0.3, opening=0.0, record=record)
    robot.move_tcp("left", tip, orient, duration=1.0, opening=0.0, record=record)
    print(f"  after the in-feed: {float(data.qpos[slide]) * 1000:+.1f} mm", flush=True)
    robot.hold("left", 0.3, opening=0.0, record=record)
    print(f"contact: core at {float(data.qpos[slide]) * 1000:+.1f} mm", flush=True)

    seated = False
    for step in range(1, args.max_steps + 1):
        low, high = part_bbox(robot, "orange")
        tip = np.array([(low[0] + high[0]) / 2.0, high[1] - 0.006, (low[2] + high[2]) / 2.0])
        robot.move_tcp("left", tip, orient, duration=0.7, opening=0.0, record=record)
        robot.hold("left", 0.1, opening=0.0, record=record)
        travel = float(data.qpos[slide]) * 1000
        if step % 3 == 0:
            print(f"  push {step:2d}: core {travel:+7.1f} mm from seat", flush=True)
        if abs(travel) < SNAP_ZONE * 1000:
            print(f"  within the snap zone at {travel:+.1f} mm - the latch engages", flush=True)
            set_latch(True)
            data.ctrl[snap] = 0.0
            robot.hold("left", 1.0, opening=0.0, record=record)
            travel = float(data.qpos[slide]) * 1000
            print(f"  after the latch: {travel:+.2f} mm", flush=True)
            seated = abs(travel) < 2.0
            break
    low, high = part_bbox(robot, "orange")
    body_low, body_high = part_bbox(robot, "blue")
    inside = low[1] > body_low[1] - 0.002 and high[1] < body_high[1] + 0.002
    result = {
        "seated_mm": round(float(data.qpos[slide]) * 1000, 2),
        "seated": bool(seated),
        "core_inside_body": bool(inside),
        "core_bbox_mm": [round(float(v) * 1000, 1) for v in np.r_[low, high]],
    }
    print(f"final: seated {result['seated']}, guide {result['seated_mm']} mm, "
          f"core inside the body {result['core_inside_body']}", flush=True)
    recorder.write()
    if args.video:
        sr.encode_video(args.out, args.video.replace(".mp4", ""))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/assemble_v17"))
    parser.add_argument("--video", default="assembly.mp4")
    parser.add_argument("--part-y", type=float, default=0.10)
    parser.add_argument("--home-y", type=float, default=0.17)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--home-x", type=float, default=0.22)
    parser.add_argument("--home-z", type=float, default=0.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--part-x", type=float, default=0.28)
    parser.add_argument("--max-steps", type=int, default=24)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    result = run(args)
    return 0 if result["seated"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Condition the part orientation before picking: measure, correct, verify.

The assembly is only robust if it does not assume the parts were laid out with
their reference arrows aligned. This runner:

1. builds a scene where a part is deliberately mis-oriented (`--offset` degrees);
2. measures the world direction of every part's printed arrow;
3. for any part whose arrow is off the required direction, picks it up at its
   centre of mass, rotates the wrist by the measured error, sets it back down and
   releases it;
4. re-measures and reports before/after.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.condition_orientation \
      --part orange --arm left --offset 90 --out /tmp/orient --video
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import sim_robot
from .sim_robot import Robot, encode_video, resolve_usd


def run(args):
    usd = resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    offsets = {name: math.radians(args.offset) for name in args.parts if name == args.part}
    robot = Robot(usd, args.out, place=tuple(args.parts), part_y=args.part_y, home_y=args.home_y,
                  table=args.table, home_x=args.home_x, home_z=args.home_z,
                  home_pitch=args.home_pitch, part_x=args.part_x, yaw_offsets=offsets)
    recorder = sim_robot.Recorder(robot, args.out, args.video)
    recorder.capture(stage="start")

    target = (0.0, 1.0, 0.0)
    before = {name: math.degrees(robot.arrow_yaw_error(name, target)) for name in robot.props}
    for name, error in before.items():
        print(f"before: {name:7s} arrow yaw error {error:+7.1f} deg", flush=True)

    corrections = {}
    for name in robot.props:
        error = robot.arrow_yaw_error(name, target)
        if abs(error) <= math.radians(args.tolerance):
            print(f"{name}: already aligned, no action", flush=True)
            continue
        arm = args.arm_of.get(name, "right")
        print(f"{name}: off by {math.degrees(error):+.1f} deg -> re-orienting with the {arm} arm",
              flush=True)
        residual, applied = robot.reorient_part(name, arm, target=target, lift=args.lift,
                                                record=recorder.capture)
        corrections[name] = {"arm": arm, "applied_deg": math.degrees(applied),
                             "residual_deg": math.degrees(residual)}

    recorder.write()
    after = {name: math.degrees(robot.arrow_yaw_error(name, target)) for name in robot.props}
    for name, error in after.items():
        print(f"after:  {name:7s} arrow yaw error {error:+7.1f} deg", flush=True)

    summary = {
        "task": "orientation conditioning before the pick",
        "required_direction": "world +y (toward the other arm)",
        "deliberate_offset_deg": args.offset if args.part else 0.0,
        "before_deg": before,
        "after_deg": after,
        "corrections": corrections,
        "aligned": all(abs(value) <= args.tolerance for value in after.values()),
        "frames": recorder.frames,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in ("aligned", "before_deg", "after_deg",
                                                    "corrections")}, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / ORIENTATION CONDITIONING / ARROW ALIGNMENT")
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part", default="orange", help="part to mis-orient on purpose")
    parser.add_argument("--parts", nargs="+", default=["blue", "orange"])
    parser.add_argument("--offset", type=float, default=90.0, help="deliberate yaw error in degrees")
    parser.add_argument("--arm", default="left")
    parser.add_argument("--lift", type=float, default=0.055)
    parser.add_argument("--tolerance", type=float, default=8.0)
    parser.add_argument("--part-y", type=float, default=.11)
    parser.add_argument("--part-x", type=float, default=.28)
    parser.add_argument("--home-y", type=float, default=.17)
    parser.add_argument("--home-x", type=float, default=.22)
    parser.add_argument("--home-z", type=float, default=.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--capture-every", type=int, default=6)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    args.arm_of = {}
    for entry in (args.arm_assignment or "").split(",") if hasattr(args, "arm_assignment") else []:
        if ":" in entry:
            name, arm = entry.split(":")
            args.arm_of[name] = arm
    if args.part and args.part in args.parts:
        args.arm_of.setdefault(args.part, args.arm)
    args.arm_of.setdefault("blue", "right")
    args.arm_of.setdefault("green", "left")
    args.arm_of.setdefault("orange", "left")
    args.arm_of.setdefault("purple", "right")
    run(args)


if __name__ == "__main__":
    main()

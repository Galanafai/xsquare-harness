"""How much wrist rotation did Wall-X command? Read one recorded run (actions.jsonl) and print, per arm, the
rotation range inside each 32-row chunk (degrees, roll/pitch/yaw), its maximum, and how many chunks rotate more
than a threshold. A real unscrew needs a sustained rotation of the wrist about the cap axis.

    python -m demos.pipeline.twist_report <run_dir> [--threshold 45]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def chunk_ranges(run_dir):
    out = {"left_ee": [], "right_ee": []}
    for line in (Path(run_dir) / "actions.jsonl").read_text().splitlines():
        actions = json.loads(line)["actions"]
        for arm in out:
            rpy = np.asarray(actions[arm]["rotation_rpy"], float).reshape(-1, 3)
            out[arm].append(np.degrees(rpy.max(axis=0) - rpy.min(axis=0)))
    return {arm: np.array(rows) for arm, rows in out.items()}


def strokes(run_dir, arm="right_ee", grip_min=0.15, axis=2, min_len=3):
    """Grip strokes: runs of requests where the gripper is closed (>= grip_min). For each, the wrist angle
    (degrees, `axis` 0 roll / 1 pitch / 2 yaw) at the start and end and the change. A ratcheting unscrew (grip,
    turn, release, regrip, turn) shows up as many strokes with a similar-sign angle change; a pull shows none."""
    states = [json.loads(line)["state"][arm] for line in (Path(run_dir) / "state.jsonl").read_text().splitlines()]
    out, start = [], None
    for i, st in enumerate(states + [{"gripper": -1.0, "rotation_rpy": states[-1]["rotation_rpy"]}]):
        closed = float(st["gripper"]) >= grip_min
        if closed and start is None:
            start = i
        if not closed and start is not None:
            if i - start >= min_len:
                a0 = math.degrees(float(states[start]["rotation_rpy"][axis]))
                a1 = math.degrees(float(states[i - 1]["rotation_rpy"][axis]))
                out.append({"from": start, "to": i - 1, "start_deg": round(a0), "end_deg": round(a1),
                            "change_deg": round(a1 - a0)})
            start = None
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--threshold", type=float, default=45.0, help="degrees inside one chunk that count as a twist")
    args = parser.parse_args(argv)
    for arm in ("right_ee", "left_ee"):
        rows = strokes(args.run_dir, arm)
        big = [r for r in rows if abs(r["change_deg"]) >= 20]
        print(f"{arm} grip strokes: {len(rows)}, with a wrist-yaw change of 20 deg or more: {len(big)} | "
              f"changes: {[r['change_deg'] for r in rows][:20]}")
    ranges = chunk_ranges(args.run_dir)
    for arm, rows in ranges.items():
        if not len(rows):
            continue
        per_axis = rows.max(axis=1)
        print(f"{arm}: chunks {len(rows)} | max in-chunk range roll/pitch/yaw = "
              f"{rows[:, 0].max():.0f}/{rows[:, 1].max():.0f}/{rows[:, 2].max():.0f} deg | "
              f"chunks above {args.threshold:.0f} deg: {int((per_axis >= args.threshold).sum())} | "
              f"mean range {per_axis.mean():.1f} deg")


if __name__ == "__main__":
    main()

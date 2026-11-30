"""Did Wall-X hold one vessel with one hand and pour with the other? Reads one recorded run (state.jsonl).

    python -m demos.pipeline.two_hand_report <run_dir> [--grip 0.15] [--tilt 30]

Per run: how long both hands were holding something at the same time (a two-hand hold), which arm tilted (wrist
|roll| above the tilt threshold) and how far, whether the OTHER arm stayed steady while it did, and the longest
stretch in which one arm tilted while the other held.

A hand counts as HOLDING when its gripper command is above --grip OR the hand is lifted above --lift metres: Wall-X
can hold a cup by its rim with the fingers open (command 0.00), so the gripper value alone misses it.
"""

import argparse
import json
import math
from pathlib import Path


def load(run_dir):
    return [json.loads(line)["state"] for line in (Path(run_dir) / "state.jsonl").read_text().splitlines()]


def tilt_deg(arm_state):
    """Wrist roll in degrees (the pitch of a reaching arm is posture, not a pour)."""
    return abs(math.degrees(float(arm_state["rotation_rpy"][0])))


def holding(arm_state, grip, lift):
    return float(arm_state["gripper"]) >= grip or float(arm_state["position"][2]) >= lift


def analyse(states, grip=0.15, tilt=30.0, steady=30.0, lift=0.06):
    n = len(states)
    both = [holding(s["left_ee"], grip, lift) and holding(s["right_ee"], grip, lift) for s in states]
    result = {"requests": n, "both_holding": sum(both), "both_holding_frac": round(sum(both) / max(n, 1), 3)}
    for arm, other in (("left_ee", "right_ee"), ("right_ee", "left_ee")):
        tilts = [tilt_deg(s[arm]) for s in states]
        other_tilts = [tilt_deg(s[other]) for s in states]
        tilting = [t >= tilt for t in tilts]
        # pour-while-held: this arm tilts while the other arm's gripper is closed and its own wrist stays level
        best = run = 0
        for i in range(n):
            ok = tilting[i] and holding(states[i][other], grip, lift) and other_tilts[i] <= steady
            run = run + 1 if ok else 0
            best = max(best, run)
        result[arm] = {"max_tilt_deg": round(max(tilts), 1), "tilting_requests": sum(tilting),
                       "longest_tilt_while_other_holds_steady": best}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--grip", type=float, default=0.15, help="gripper command that counts as closed")
    parser.add_argument("--tilt", type=float, default=30.0, help="wrist roll (deg) that counts as a tilt")
    parser.add_argument("--lift", type=float, default=0.06, help="hand height (m) that counts as holding")
    args = parser.parse_args(argv)
    r = analyse(load(args.run_dir), args.grip, args.tilt, lift=args.lift)
    print(f"requests {r['requests']} | both hands holding together: {r['both_holding']} ({r['both_holding_frac']:.0%})")
    for arm in ("left_ee", "right_ee"):
        a = r[arm]
        print(f"{arm}: max tilt {a['max_tilt_deg']} deg, tilting in {a['tilting_requests']} requests, longest tilt while "
              f"the other hand holds steady: {a['longest_tilt_while_other_holds_steady']} requests")


if __name__ == "__main__":
    main()

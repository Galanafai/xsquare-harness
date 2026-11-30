"""Phase 1 analysis: turn recorded trials into a behavior card.

    python -m demos.pipeline.analyze trials/ [--row 5 --row 30] [--request 0]
                                     [--csv card.csv] [--min-snr 2] [--min-cos 0.8]

Trials that share a command (and tag) are repeats of one probe. For each probe
and arm the tool reports how far and in which direction the end effector moves,
how much that varies between repeats, and whether the command counts as
reliable. Three displacement measures are reported:

- predicted row R: Wall-X action position at row R minus the state sent with the
  request (what the model asked for)
- executed: the next request's state minus this request's state (what the robot
  actually did, from its own measurements; needs at least two requests)

The VLA stays a black box. This describes what it does, not why.
Positions are in the robot base frame, in metres in the logs and millimetres here.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ARMS = ("left_ee", "right_ee")
MIN_REPEATS = 3


def normalize_goal(text):
    """Same normalization the relay uses to decide a session is the same goal."""
    return " ".join(str(text).split()).casefold()


# ---------------------------------------------------------------------- loading
def read_jsonl(path):
    """Read a jsonl file, skipping a last line cut off by a killed relay."""
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def load_trial(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    return {
        "folder": folder,
        "meta": meta,
        "state": {row["index"]: row["state"] for row in read_jsonl(folder / "state.jsonl")},
        "actions": {row["index"]: row["actions"] for row in read_jsonl(folder / "actions.jsonl")},
    }


def load_trials(root):
    return [load_trial(path.parent) for path in sorted(Path(root).rglob("meta.json"))]


# ----------------------------------------------------------------- displacement
def _position(block):
    value = (block or {}).get("position")
    if value is None:
        return None
    array = np.asarray(value, dtype=float)
    return array if array.ndim == 1 and array.shape == (3,) else None


def predicted_displacement_mm(trial, arm, index, row):
    """Action position at ``row`` minus the state sent with request ``index``."""
    state = _position(trial["state"].get(index, {}).get(arm))
    rows = (trial["actions"].get(index, {}).get(arm) or {}).get("position")
    if state is None or rows is None or len(rows) <= row:
        return None
    target = np.asarray(rows[row], dtype=float)
    return (target - state) * 1000.0 if target.shape == (3,) else None


def executed_displacement_mm(trial, arm, index):
    """Next request's state minus this one: what the robot really moved."""
    now = _position(trial["state"].get(index, {}).get(arm))
    later = _position(trial["state"].get(index + 1, {}).get(arm))
    return None if now is None or later is None else (later - now) * 1000.0


def gripper_change(trial, arm, index, row):
    state = trial["state"].get(index, {}).get(arm, {}).get("gripper")
    rows = (trial["actions"].get(index, {}).get(arm) or {}).get("gripper")
    if state is None or rows is None or len(rows) <= row:
        return None
    return float(np.asarray(rows[row], dtype=float)) - float(np.asarray(state, dtype=float))


# ------------------------------------------------------------------- statistics
def vector_stats(vectors):
    """Mean, spread, signal to noise and direction consistency of repeat vectors.

    spread: root mean square distance of each repeat from the mean vector (mm).
    signal to noise: length of the mean vector divided by the spread.
    direction consistency: mean cosine between every pair of repeats (1 = all
    the same direction, 0 = unrelated, negative = opposite).
    """
    data = np.asarray(vectors, dtype=float)
    n = len(data)
    mean = data.mean(axis=0)
    spread = float(np.sqrt(((data - mean) ** 2).sum(axis=1).mean()))
    magnitude = float(np.linalg.norm(mean))
    snr = float("inf") if spread == 0 and magnitude > 0 else (magnitude / spread if spread else 0.0)
    norms = np.linalg.norm(data, axis=1)
    cosines = [float(data[i] @ data[j] / (norms[i] * norms[j]))
               for i in range(n) for j in range(i + 1, n) if norms[i] > 0 and norms[j] > 0]
    consistency = float(np.mean(cosines)) if cosines else 0.0
    return {"n": n, "mean": mean, "magnitude": magnitude, "spread": spread,
            "snr": snr, "consistency": consistency}


def verdict(stats, min_snr, min_cos):
    """Reliable only with enough repeats, a clear signal and a steady direction.

    The plan also requires the physical motion (ruler or video) to match; that
    check is manual, so this verdict is "reliable on the log" at best.
    """
    if stats["n"] < MIN_REPEATS:
        return f"need {MIN_REPEATS}+ repeats"
    if stats["snr"] >= min_snr and stats["consistency"] >= min_cos:
        return "reliable (check physically)"
    return "not reliable"


# -------------------------------------------------------------------- the card
def group_trials(trials):
    groups = {}
    for trial in trials:
        key = (normalize_goal(trial["meta"].get("goal", "")), trial["meta"].get("tag", ""))
        groups.setdefault(key, []).append(trial)
    return groups


def build_card(trials, rows=(5, 30), request=0, min_snr=2.0, min_cos=0.8):
    """One dict per (probe, arm, measure) with the statistics and a verdict."""
    card = []
    for (goal, tag), group in group_trials(trials).items():
        measures = [(f"row {row}", lambda t, a, row=row: predicted_displacement_mm(t, a, request, row))
                    for row in rows]
        measures.append(("executed", lambda t, a: executed_displacement_mm(t, a, request)))
        for arm in ARMS:
            for label, fn in measures:
                vectors = [v for v in (fn(t, arm) for t in group) if v is not None]
                if not vectors:
                    continue
                stats = vector_stats(vectors)
                grips = [g for g in (gripper_change(t, arm, request, rows[-1]) for t in group)
                         if g is not None]
                card.append({
                    "command": goal, "tag": tag, "arm": arm, "measure": label,
                    "n": stats["n"],
                    "dx": stats["mean"][0], "dy": stats["mean"][1], "dz": stats["mean"][2],
                    "magnitude_mm": stats["magnitude"], "spread_mm": stats["spread"],
                    "snr": stats["snr"], "consistency": stats["consistency"],
                    "gripper_change": float(np.mean(grips)) if grips else None,
                    "verdict": verdict(stats, min_snr, min_cos),
                })
    return card


COLUMNS = ("command", "tag", "arm", "measure", "n", "dx", "dy", "dz", "magnitude_mm",
           "spread_mm", "snr", "consistency", "gripper_change", "verdict")


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "inf" if value == float("inf") else f"{value:.2f}"
    return str(value)


def render_markdown(card):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    for row in card:
        lines.append("| " + " | ".join(_fmt(row[c]) for c in COLUMNS) + " |")
    return "\n".join(lines)


def write_csv(card, path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        for row in card:
            writer.writerow([_fmt(row[c]) for c in COLUMNS])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, help="directory that holds trial folders")
    parser.add_argument("--row", type=int, action="append",
                        help="action row to measure (repeatable; default 5 and 30)")
    parser.add_argument("--request", type=int, default=0,
                        help="request index within each session to analyse (default 0)")
    parser.add_argument("--min-snr", type=float, default=2.0)
    parser.add_argument("--min-cos", type=float, default=0.8)
    parser.add_argument("--csv", type=Path, help="also write the card as CSV")
    args = parser.parse_args(argv)

    trials = load_trials(args.root)
    if not trials:
        print(f"No trials found under {args.root}", file=sys.stderr)
        return 1
    card = build_card(trials, rows=tuple(args.row or (5, 30)), request=args.request,
                      min_snr=args.min_snr, min_cos=args.min_cos)
    print(f"{len(trials)} trials, {len(group_trials(trials))} probes\n")
    print(render_markdown(card))
    if args.csv:
        write_csv(card, args.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

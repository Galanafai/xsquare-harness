"""Count successes per step and compare flag settings (gray-out, best-of-N).

    python -m demos.pipeline.steps_report trials/ [--merge-gap 180] [--csv report.csv]

Input: trial folders written by the relay with ``--record-dir`` while running
``python -m demos.cups.run``. Each request's events line carries the step name and the
supervisor's events (step_done, step_skipped, verify, ...), and meta.json carries
the flags. The report answers, per flag setting and per step: in how many runs was
the step finished by the vision check, how many were given up on, how many never
started, and how many requests it took.

A run that reconnected is split over several trial folders by the relay. Folders with
the same goal and flags that follow each other within ``--merge-gap`` seconds are
merged back into one run.

Caveat: "done" means the vision check said yes twice. It is only as good as the check.
Count a sample by eye before trusting the numbers.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from demos.pipeline.analyze import normalize_goal, read_jsonl


def _time(text):
    try:
        return datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None


def load_trials(root):
    trials = []
    for meta_path in sorted(Path(root).rglob("meta.json")):
        import json
        meta = json.loads(meta_path.read_text())
        args = meta.get("relay_args") or {}
        trials.append({
            "meta": meta,
            "flags": (bool(args.get("gray_out", False)), int(args.get("best_of_n", 1))),
            "events": read_jsonl(meta_path.parent / "events.jsonl"),
            "start": _time(meta.get("started_at")),
            "end": _time(meta.get("finished_at")) or _time(meta.get("started_at")),
        })
    return trials


def merge_runs(trials, gap_s):
    """Chain trials of the same goal and flags that follow each other closely."""
    runs = []
    for trial in sorted((t for t in trials if t["start"]), key=lambda t: t["start"]):
        key = (normalize_goal(trial["meta"].get("goal", "")), trial["flags"])
        for run in reversed(runs):
            if run["key"] == key and (trial["start"] - run["end"]).total_seconds() <= gap_s:
                run["trials"].append(trial)
                run["end"] = max(run["end"], trial["end"])
                break
        else:
            runs.append({"key": key, "trials": [trial], "end": trial["end"]})
    return runs


def summarize_run(run):
    """Per step: outcome (done, skipped or None), requests used, vision answers."""
    steps = defaultdict(lambda: {"outcome": None, "requests": 0, "yes": 0, "no": 0, "unsure": 0})
    order = []
    chosen, forwarded = Counter(), 0
    for trial in run["trials"]:
        for event in trial["events"]:
            stage = event.get("stage")
            if stage and stage not in ("done", "start"):
                if stage not in order:
                    order.append(stage)
                steps[stage]["requests"] += 1
            for agent_event in event.get("agent_events", []):
                step = agent_event.get("step")
                if agent_event.get("event") == "step_done":
                    steps[step]["outcome"] = "done"
                elif agent_event.get("event") == "step_skipped":
                    steps[step]["outcome"] = "skipped"
                elif agent_event.get("event") == "verify":
                    steps[step][agent_event.get("answer", "unsure")] += 1
            best = (event.get("notes") or {}).get("best_of_n")
            if best:
                forwarded += 1
                chosen[best.get("chosen")] += 1
    return {"steps": dict(steps), "order": order, "best_of_n_chosen": dict(chosen),
            "best_of_n_requests": forwarded}


def build_report(runs):
    """Rows per (flags, step): runs, done, skipped, not finished, requests when done."""
    by_flags = defaultdict(list)
    for run in runs:
        by_flags[run["key"][1]].append(summarize_run(run))
    rows = []
    for flags in sorted(by_flags):
        summaries = by_flags[flags]
        order = []
        for summary in summaries:
            order += [s for s in summary["order"] if s not in order]
        for step in order:
            seen = [s["steps"][step] for s in summaries if step in s["steps"]]
            done = [s for s in seen if s["outcome"] == "done"]
            rows.append({
                "gray_out": flags[0], "best_of_n": flags[1], "step": step,
                "runs": len(summaries), "reached": len(seen), "done": len(done),
                "skipped": sum(s["outcome"] == "skipped" for s in seen),
                "unfinished": sum(s["outcome"] is None for s in seen),
                "done_rate": len(done) / len(summaries),
                "requests_when_done": (sum(s["requests"] for s in done) / len(done)) if done else None,
                "yes": sum(s["yes"] for s in seen), "no": sum(s["no"] for s in seen),
                "unsure": sum(s["unsure"] for s in seen),
            })
    return rows


COLUMNS = ("gray_out", "best_of_n", "step", "runs", "reached", "done", "skipped", "unfinished",
           "done_rate", "requests_when_done", "yes", "no", "unsure")


def _fmt(value):
    if value is None:
        return ""
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def render_markdown(rows):
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(_fmt(row[c]) for c in COLUMNS) + " |" for row in rows]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--merge-gap", type=float, default=180.0,
                        help="seconds between folders that still count as one run (default 180)")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args(argv)
    runs = merge_runs(load_trials(args.root), args.merge_gap)
    if not runs:
        print(f"No trials found under {args.root}", file=sys.stderr)
        return 1
    rows = build_report(runs)
    print(f"{len(runs)} runs\n")
    print(render_markdown(rows))
    if args.csv:
        with open(args.csv, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(COLUMNS)
            writer.writerows([[_fmt(row[c]) for c in COLUMNS] for row in rows])
    return 0


if __name__ == "__main__":
    sys.exit(main())

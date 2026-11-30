"""Repeatable v17 VLA benchmark: run N trials of one task and aggregate.

Two tasks cover the first assembly step (C core -> B body):

* ``pick``   - both parts on the table (``--guide table``); the VLA must find the
               yellow core, grasp it, lift it and carry it to the blue body's entry
               guide. Success = orange lifted > 15 mm and core-to-carriage < 30 mm.
* ``insert`` - blue body jig-clamped, core on the prismatic guide pulled out 50 mm
               (``--guide fixture``); the VLA must push it along the body axis.
               Success = |final travel| < 2 mm with the snap actuator disabled.

Every trial is a normal ``sim_robot`` live run, so it writes the same artefacts
(``summary.json``, ``trace.json``, ``*_wallx.msgpack``, replay video). This script
only orchestrates repeats and aggregates the numbers; it never patches the scene.

    participant-guide/.venv/bin/python -m \\
      demos.demo_2_snapfit_carrot.experiments.v11.vla.bench_v17 \\
      --task pick --repeats 3 --chunks 20 --video --out /tmp/bench-v17

Use ``--preview`` to exercise the pipeline without network (metrics are then
meaningless, but scene/summary/video plumbing is checked).
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
MODULE = "demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot"

POSE_DEFAULTS = {
    "part_y": .10, "home_y": .17, "home_x": .22, "home_z": .42,
    "home_pitch": 45.0, "part_x": .28, "table": 0.0,
}

# ``native`` is the v17 scripted layout (parts close, table at base plane).
# ``station`` copies the v12 live layout that the model was already observed to
# approach: parts 390 mm in front, table 240 mm, home pitch 25 deg, symmetric
# left/right placement. Comparing the two separates "model cannot see our parts"
# from "model is out of distribution on the layout".
LAYOUTS = {
    "native": dict(POSE_DEFAULTS, place_ys=None),
    "station": dict(part_y=.09, home_y=.06, home_x=.27, home_z=.42, home_pitch=25.0,
                    part_x=.39, table=.24,
                    place_ys=["orange=0.10", "blue=-0.10"]),
}

TASKS = {
    "pick": {
        "guide": "table",
        "snap": "off",
        "instruction": ("Grasp the yellow core from the table by its middle, lift it clear "
                        "of the table, and carry it to the blue body's entry guide."),
    },
    "insert": {
        "guide": "fixture",
        "snap": "off",
        "instruction": ("Push the yellow core along the blue body's guide until it seats. "
                        "Keep the push along the body's long axis."),
    },
}

SEATED_MM = 2.0
CARRY_MM = 30.0
LIFT_MM = 15.0


def run_trial(args, task, repeat, out_root, attempt=0):
    suffix = "" if attempt == 0 else f"-a{attempt}"
    run_dir = out_root / f"{task}-r{repeat:02d}{suffix}"
    log_path = out_root / f"{task}-r{repeat:02d}{suffix}.log"
    spec = TASKS[task]
    command = [
        sys.executable, "-m", MODULE,
        "--design", args.design,
        "--place", "blue", "orange",
        "--guide", spec["guide"],
        "--snap", spec["snap"],
        "--table", str(args.table),
        "--part-y", str(args.part_y),
        "--home-y", str(args.home_y),
        "--home-x", str(args.home_x),
        "--home-z", str(args.home_z),
        "--home-pitch", str(args.home_pitch),
        "--part-x", str(args.part_x),
        "--chunks", str(args.chunks),
        "--frames", str(args.frames),
        "--task", task,
        "--max-ik-error-mm", str(args.max_ik_error_mm),
        "--instruction", args.instruction or spec["instruction"],
        "--out", str(run_dir),
    ]
    if args.place_ys:
        command += ["--place-ys", *args.place_ys]
    if args.preview:
        command.append("--preview")
    else:
        command.append("--guide-key" if args.guide_key else "--relay")
        command.append(str(args.guide_key) if args.guide_key else args.relay)
    if args.video:
        command.append("--video")
    environment = os.environ.copy()
    if args.video:
        # 1x evidence video instead of the 2x replay default.
        environment.setdefault("SNAPFIT_PLAYBACK", "1.0")
    print(f"[{task} r{repeat}] {' '.join(command[:8])} ...", flush=True)
    completed = subprocess.run(
        command, cwd=ROOT, env=environment, capture_output=True, text=True,
        timeout=args.timeout_s,
    )
    log_path.write_text(completed.stdout + "\n=== stderr ===\n" + completed.stderr)
    summary_path = run_dir / "summary.json"
    summary = None
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except ValueError:
            summary = None
    return {
        "task": task,
        "repeat": repeat,
        "run_dir": str(run_dir),
        "log": str(log_path),
        "returncode": completed.returncode,
        "summary": summary,
    }


def classify(trial, task, preview=False):
    """Automatic failure label for one trial; manual review still refines it."""
    if preview:
        return "PREVIEW"
    summary = trial.get("summary")
    if trial["returncode"] != 0 or summary is None:
        return "CRASH"
    lift = float(summary.get("max_lift_mm", {}).get("orange", 0.0))
    contacts = summary.get("contacts_seen") or []
    grasped = lift > LIFT_MM
    if task == "pick":
        carried = summary.get("min_core_to_carriage_mm")
        if not grasped and not contacts:
            return "F2_no_grasp"
        if not grasped:
            return "F2_no_close_or_slip"
        if carried is None or carried > CARRY_MM:
            return "F3_carried_short"
        return "PASS_pick"
    final = summary.get("final_core_travel_mm")
    minimum = summary.get("min_core_travel_mm")
    if final is None:
        return "F0_no_guide"
    if abs(float(final)) < SEATED_MM:
        return "PASS_insert"
    progress = None if minimum is None else (float(minimum) - (-50.0))
    if progress is not None and progress > 5.0:
        return "F6_partial_push"
    return "F5_no_push"


def aggregate(args, trials):
    rows = []
    for trial in trials:
        summary = trial.get("summary") or {}
        rows.append({
            "task": trial["task"],
            "repeat": trial["repeat"],
            "returncode": trial["returncode"],
            "failure": classify(trial, trial["task"], preview=args.preview),
            "grasped_orange": bool((summary.get("max_lift_mm") or {}).get("orange", 0) > LIFT_MM),
            "max_lift_orange_mm": (summary.get("max_lift_mm") or {}).get("orange"),
            "final_core_travel_mm": summary.get("final_core_travel_mm"),
            "min_core_travel_mm": summary.get("min_core_travel_mm"),
            "min_core_to_carriage_mm": summary.get("min_core_to_carriage_mm"),
            "accepted_chunks": summary.get("accepted_chunks"),
            "aborted_chunks": summary.get("aborted_chunks"),
            "max_ik_error_mm": summary.get("max_ik_error_mm"),
            "weld_ever_active": summary.get("weld_ever_active"),
            "snap_ever_active": summary.get("snap_ever_active"),
            "frames": summary.get("frames"),
            "contacts_seen": summary.get("contacts_seen"),
        })
    out = args.out
    (out / "bench.json").write_text(json.dumps({"task": args.task, "rows": rows}, indent=2))
    fields = list(rows[0].keys()) if rows else ["task"]
    with (out / "bench.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(rows, task):
    if not rows:
        print("no trials", flush=True)
        return
    passes = sum(row["failure"].startswith("PASS") for row in rows)
    print(f"\n{task}: {passes}/{len(rows)} pass", flush=True)
    for row in rows:
        print(f"  r{row['repeat']:02d} {row['failure']:<16} lift={row['max_lift_orange_mm']} "
              f"travel={row['final_core_travel_mm']} carry={row['min_core_to_carriage_mm']} "
              f"accepted={row['accepted_chunks']} aborted={row['aborted_chunks']}", flush=True)
    numeric = [row["final_core_travel_mm"] for row in rows
               if row["final_core_travel_mm"] is not None]
    if numeric:
        print(f"  final travel: mean {statistics.mean(numeric):.2f} mm "
              f"min {min(numeric):.2f} max {max(numeric):.2f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--design", choices=("v17", "v17step"), default="v17step")
    parser.add_argument("--layout", choices=tuple(LAYOUTS), default="native")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--chunks", type=int, default=20)
    parser.add_argument("--frames", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", action="store_true", help="no network; pipeline smoke only")
    parser.add_argument("--video", action="store_true", help="write 1x replay videos")
    parser.add_argument("--guide-key", type=Path,
                        help="participant DOCX with the WALLX key (default endpoint)")
    parser.add_argument("--relay", default="ws://127.0.0.1:8001",
                        help="local relay URL when --guide-key is not given")
    parser.add_argument("--instruction")
    parser.add_argument("--max-ik-error-mm", type=float, default=10.0)
    parser.add_argument("--timeout-s", type=int, default=1800)
    parser.add_argument("--attempts", type=int, default=2,
                        help="retry a trial after a transport/crash failure")
    parser.add_argument("--retry-delay-s", type=float, default=8.0)
    for name, value in POSE_DEFAULTS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=None,
                            help=f"override the layout preset (default {value})")
    args = parser.parse_args(argv)
    layout = LAYOUTS[args.layout]
    for name in POSE_DEFAULTS:
        if getattr(args, name) is None:
            setattr(args, name, layout[name])
    args.place_ys = layout["place_ys"]
    if args.repeats < 1:
        parser.error("--repeats >= 1")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.preview and args.guide_key and not args.guide_key.is_file():
        parser.error(f"guide DOCX not found: {args.guide_key}")
    trials = []
    for repeat in range(args.repeats):
        trial = None
        for attempt in range(args.attempts):
            trial = run_trial(args, args.task, repeat, args.out, attempt)
            if trial["returncode"] == 0 and trial["summary"] is not None:
                break
            if attempt + 1 < args.attempts:
                reason = "no summary" if trial["summary"] is None else f"rc={trial['returncode']}"
                print(f"[{args.task} r{repeat}] {reason}; retrying in "
                      f"{args.retry_delay_s:.0f}s ({attempt + 1}/{args.attempts})", flush=True)
                time.sleep(args.retry_delay_s)
        trials.append(trial)
        if trial["summary"] is not None:
            summary = trial["summary"]
            print(f"[{args.task} r{repeat}] rc={trial['returncode']} "
                  f"failure={classify(trial, args.task, args.preview)} "
                  f"frames={summary.get('frames')} "
                  f"final_travel={summary.get('final_core_travel_mm')}",
                  flush=True)
        else:
            print(f"[{args.task} r{repeat}] rc={trial['returncode']} no summary; see {trial['log']}",
                  flush=True)
        time.sleep(args.retry_delay_s)
    rows = aggregate(args, trials)
    report(rows, args.task)
    return 0 if all(row["returncode"] == 0 for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

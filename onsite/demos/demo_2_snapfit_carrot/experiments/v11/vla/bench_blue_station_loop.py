"""Benchmark the blue-shell grasp in the station execution loop.

Two modes share the same scene and placements:

* ``station`` - 6 executed rows per request with RTC, no action screening and
  no constraint. This is the loop the WebUI client uses, so it is the only
  mode whose result can be carried to the real station through the relay.
* ``sim`` - the previous 31-row, no-RTC, screened/constrained configuration.
  It is kept as a control that should reproduce the 4/5 result in
  VLA_BLUE_GRASP_HANDOFF.md.

Both modes use only the live WALLX endpoint through the relay. The script does
not patch the scene or the model; it only runs trials and aggregates
``blue_grasp_result`` from each ``summary.json``.

    # Station loop, 5 placements
    participant-guide/.venv/bin/python -m \\
      demos.demo_2_snapfit_carrot.experiments.v11.vla.bench_blue_station_loop \\
      --mode station --out /tmp/blue-station-loop

    # Control: previous simulation configuration
    participant-guide/.venv/bin/python -m \\
      demos.demo_2_snapfit_carrot.experiments.v11.vla.bench_blue_station_loop \\
      --mode sim --out /tmp/blue-sim-control

The relay must already be listening, normally:

    participant-guide/.venv/bin/python -m demos.harness --passthrough \\
      --port 8011 --upstream-retries 4 \\
      --guide-key API_Tutorial_and_User_Guide.docx
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
MODULE = "demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot"

# Same five placements as the handoff document: two identical, three slightly
# different, to keep the result comparable with the 4/5 run.
PLACEMENTS = (
    (.280, -.110),
    (.280, -.110),
    (.275, -.110),
    (.285, -.107),
    (.280, -.114),
)


def trial_command(args, placement, out_dir):
    x, y = placement
    command = [
        sys.executable, "-m", MODULE,
        "--design", "v17",
        "--place", "blue",
        "--snap", "off",
        "--table", "0",
        "--home-x", ".28", "--home-y", ".11", "--home-z", str(args.home_z),
        "--home-pitch", "90", "--home-yaw", "90", "--home-opening", "1.5",
        "--part-x", str(x),
        "--place-ys", f"blue={y}",
        "--chunks", str(args.chunks),
        "--frames", str(args.frames),
        "--max-ik-error-mm", str(args.max_ik_error_mm),
        "--relay", args.relay,
        "--out", str(out_dir),
    ]
    if args.mode == "station":
        # The transferable loop: model feedback only, 6 rows, RTC on.
        command += ["--blue-grasp-feedback"]
    else:
        # The previous simulation result: 31 rows, no RTC, screened/constrained.
        command += [
            "--no-rtc",
            "--blue-grasp-feedback",
            "--blue-grasp-screen",
            "--blue-grasp-constrain",
        ]
    if args.video:
        command.append("--video")
    return command


def run_trial(args, index, placement, attempt):
    suffix = "" if attempt == 0 else f"-a{attempt}"
    out_dir = args.out / f"trial-{index:02d}{suffix}"
    log_path = args.out / f"trial-{index:02d}{suffix}.log"
    command = trial_command(args, placement, out_dir)
    print(f"[trial {index:02d}] {' '.join(command[:10])} ...", flush=True)
    started = time.monotonic()
    completed = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, timeout=args.timeout_s,
    )
    elapsed = time.monotonic() - started
    log_path.write_text(completed.stdout + "\n=== stderr ===\n" + completed.stderr)
    summary_path = out_dir / "summary.json"
    summary = None
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
        except ValueError:
            summary = None
    return {
        "trial": index,
        "placement": f"{placement[0]:.3f},{placement[1]:.3f}",
        "attempt": attempt,
        "returncode": completed.returncode,
        "elapsed_s": round(elapsed, 1),
        "out_dir": str(out_dir),
        "log": str(log_path),
        "summary": summary,
    }


def row_for(trial):
    summary = trial.get("summary") or {}
    grasp = summary.get("blue_grasp_result") or {}
    return {
        "trial": trial["trial"],
        "placement": trial["placement"],
        "attempt": trial["attempt"],
        "returncode": trial["returncode"],
        "elapsed_s": trial["elapsed_s"],
        "passed": grasp.get("passed"),
        "stage": grasp.get("next_stage"),
        "peak_lift_mm": grasp.get("peak_blue_lift_mm"),
        "peak_clearance_mm": grasp.get("peak_clearance_mm"),
        "hold_s": grasp.get("longest_hold_s"),
        "retries": grasp.get("retries"),
        "failed_stages": ";".join(grasp.get("failed_stages") or []),
        "closest_tcp_mm": grasp.get("closest_tcp_to_grasp_centre_mm"),
        "finger_contacts": grasp.get("finger_contacts"),
        "accepted_chunks": summary.get("accepted_chunks"),
        "aborted_chunks": summary.get("aborted_chunks"),
        "frames": summary.get("frames"),
    }


def aggregate(args, trials):
    rows = [row_for(trial) for trial in trials]
    (args.out / "bench.json").write_text(json.dumps({
        "mode": args.mode,
        "frames": args.frames,
        "chunks": args.chunks,
        "placements": [list(p) for p in PLACEMENTS],
        "rows": rows,
    }, indent=2))
    fields = list(rows[0]) if rows else ["trial"]
    with (args.out / "bench.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def report(rows, mode):
    if not rows:
        print("no trials", flush=True)
        return
    passes = sum(1 for row in rows if row["passed"] is True)
    print(f"\n{mode}: {passes}/{len(rows)} passed", flush=True)
    for row in rows:
        print(
            f"  t{row['trial']:02d} {str(row['passed']):5s} "
            f"stage={str(row['stage']):8s} lift={row['peak_lift_mm']} "
            f"hold={row['hold_s']} retries={row['retries']} "
            f"failed={row['failed_stages'] or '-'} "
            f"chunks={row['accepted_chunks']}/{row['aborted_chunks']} "
            f"wall={row['elapsed_s']}s",
            flush=True,
        )
    lifts = [row["peak_lift_mm"] for row in rows if row["passed"] is True
             and row["peak_lift_mm"] is not None]
    if lifts:
        print(f"  passed lift: mean {statistics.mean(lifts):.2f} mm "
              f"min {min(lifts):.2f} max {max(lifts):.2f}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("station", "sim"), default="station")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relay", default="ws://127.0.0.1:8011")
    parser.add_argument("--home-z", type=float, default=.26,
                        help="wire EE height at the start; the TCP sits 217 mm below it")
    parser.add_argument("--repeats", type=int, default=len(PLACEMENTS),
                        help="number of placements to run (default: all 5)")
    parser.add_argument("--chunks", type=int, default=48)
    parser.add_argument("--timeout-s", type=int, default=900)
    parser.add_argument("--max-ik-error-mm", type=float, default=20.0)
    parser.add_argument("--attempts", type=int, default=2,
                        help="retry a trial after a crash or missing summary")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)
    if args.mode == "station":
        args.frames = 6
    else:
        args.frames = 31
    if args.repeats < 1 or args.repeats > len(PLACEMENTS):
        parser.error(f"--repeats must be in 1..{len(PLACEMENTS)}")
    args.out.mkdir(parents=True, exist_ok=True)

    trials = []
    for index, placement in enumerate(PLACEMENTS[:args.repeats], start=1):
        trial = None
        for attempt in range(args.attempts):
            trial = run_trial(args, index, placement, attempt)
            if trial["returncode"] == 0 and trial["summary"] is not None:
                break
            if attempt + 1 < args.attempts:
                print(f"[trial {index:02d}] retrying after "
                      f"rc={trial['returncode']} summary={trial['summary'] is not None}",
                      flush=True)
        trials.append(trial)
        row = row_for(trial)
        print(f"[trial {index:02d}] passed={row['passed']} stage={row['stage']} "
              f"lift={row['peak_lift_mm']} hold={row['hold_s']}", flush=True)

    rows = aggregate(args, trials)
    report(rows, args.mode)
    return 0 if all(row["returncode"] == 0 for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())

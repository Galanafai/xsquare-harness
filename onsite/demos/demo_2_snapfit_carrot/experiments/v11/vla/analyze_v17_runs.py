"""Summarise v17 benchmark run directories without re-running the simulator.

Reads every ``*/summary.json`` under the given benchmark root, pairs it with the
same run's ``trace.json`` and ``scene.xml`` (part start poses), and writes
``analysis.json`` / ``analysis.csv`` with the end-effector-to-part distances that
the summary alone does not contain. This is what distinguishes "the model never
moved toward the part" from "it reached the part but could not close".

    participant-guide/.venv/bin/python -m \\
      demos.demo_2_snapfit_carrot.experiments.v11.vla.analyze_v17_runs /tmp/bench-v17-lean
"""

import argparse
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def part_positions(scene_xml):
    result = {}
    if not scene_xml.is_file():
        return result
    root = ET.parse(scene_xml).getroot()
    for body in root.iter("body"):
        name = body.get("name")
        if name in ("blue", "orange"):
            result[name] = np.array([float(value) for value in body.get("pos").split()])
    return result


def analyse(run_dir):
    summary_path = run_dir / "summary.json"
    trace_path = run_dir / "trace.json"
    if not summary_path.is_file() or not trace_path.is_file():
        return None
    summary = json.loads(summary_path.read_text())
    trace = json.loads(trace_path.read_text())
    positions = part_positions(run_dir / "scene.xml")
    left = np.array([frame["state"]["left_ee"]["position"] for frame in trace])
    right = np.array([frame["state"]["right_ee"]["position"] for frame in trace])
    metrics = {
        "run": run_dir.name,
        "settings": json.loads((run_dir / "settings.json").read_text())
        if (run_dir / "settings.json").is_file() else {},
        "frames": len(trace),
        "max_lift_orange_mm": round(float(summary.get("max_lift_mm", {}).get("orange", 0.0)), 3),
        "final_core_travel_mm": summary.get("final_core_travel_mm"),
        "min_core_travel_mm": summary.get("min_core_travel_mm"),
        "min_core_to_carriage_mm": summary.get("min_core_to_carriage_mm"),
        "accepted_chunks": summary.get("accepted_chunks"),
        "aborted_chunks": summary.get("aborted_chunks"),
        "contacts_seen": summary.get("contacts_seen"),
        "weld_ever_active": summary.get("weld_ever_active"),
        "snap_ever_active": summary.get("snap_ever_active"),
    }
    if "orange" in positions:
        delta = left - positions["orange"]
        metrics["min_left_ee_to_core_mm"] = round(float(np.linalg.norm(delta, axis=1).min() * 1000), 1)
        metrics["min_left_ee_to_core_xy_mm"] = round(
            float(np.linalg.norm(delta[:, :2], axis=1).min() * 1000), 1)
        metrics["min_left_ee_core_z_gap_mm"] = round(
            float(np.abs(delta[:, 2]).min() * 1000), 1)
    if "blue" in positions:
        delta = right - positions["blue"]
        metrics["min_right_ee_to_blue_mm"] = round(float(np.linalg.norm(delta, axis=1).min() * 1000), 1)
        metrics["min_right_ee_to_blue_xy_mm"] = round(
            float(np.linalg.norm(delta[:, :2], axis=1).min() * 1000), 1)
    metrics["left_ee_moved_mm"] = round(float(np.linalg.norm(left[-1] - left[0]) * 1000), 1)
    metrics["right_ee_moved_mm"] = round(float(np.linalg.norm(right[-1] - right[0]) * 1000), 1)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    rows = []
    for summary in sorted(args.root.rglob("summary.json")):
        metrics = analyse(summary.parent)
        if metrics:
            rows.append(metrics)
    (args.root / "analysis.json").write_text(json.dumps(rows, indent=2))
    if rows:
        fields = ["run", "frames", "max_lift_orange_mm", "min_left_ee_to_core_mm", "min_left_ee_to_core_xy_mm", "min_left_ee_core_z_gap_mm",
                  "min_right_ee_to_blue_mm", "left_ee_moved_mm", "right_ee_moved_mm",
                  "final_core_travel_mm", "min_core_travel_mm", "min_core_to_carriage_mm",
                  "accepted_chunks", "aborted_chunks", "contacts_seen",
                  "weld_ever_active", "snap_ever_active"]
        with (args.root / "analysis.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        for row in rows:
            print(f"{row['run']:24s} frames={row['frames']:3d} lift={row['max_lift_orange_mm']:6.2f} "
                  f"L_core={row.get('min_left_ee_to_core_mm')} R_blue={row.get('min_right_ee_to_blue_mm')} "
                  f"travel={row['final_core_travel_mm']} contacts={row['contacts_seen']}", flush=True)
    print(f"wrote {args.root / 'analysis.json'} ({len(rows)} runs)", flush=True)


if __name__ == "__main__":
    main()

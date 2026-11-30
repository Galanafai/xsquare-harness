"""Tests for the per-step report. Trials are written by hand: no robot, no network."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from demos.pipeline import steps_report


def write_run(root, name, start, end, outcomes, gray_out=False, best_of_n=1, goal="Stack cups."):
    """outcomes: {step: "done" | "skipped" | None}; each step used 3 requests."""
    folder = Path(root) / name
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({
        "goal": goal, "started_at": start, "finished_at": end,
        "relay_args": {"gray_out": gray_out, "best_of_n": best_of_n}}))
    lines, index = [], 0
    for step, outcome in outcomes.items():
        for n in range(3):
            event = {"index": index, "stage": step}
            agent_events = [{"event": "verify", "step": step, "answer": "yes" if outcome == "done" else "no"}]
            if n == 2 and outcome:
                agent_events.append({"event": "step_done" if outcome == "done" else "step_skipped",
                                     "step": step})
            event["agent_events"] = agent_events
            if best_of_n > 1:
                event["notes"] = {"best_of_n": {"chosen": "extra0" if index % 2 else "primary"}}
            lines.append(json.dumps(event))
            index += 1
    (folder / "events.jsonl").write_text("\n".join(lines) + "\n")


class ReportTests(unittest.TestCase):
    def rows(self, root, **kwargs):
        runs = steps_report.merge_runs(steps_report.load_trials(root), kwargs.get("gap", 180))
        return runs, steps_report.build_report(runs)

    def test_counts_done_skipped_and_unreached_per_flag_setting(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "a1", "2026-11-21T10:00:00", "2026-11-21T10:05:00",
                      {"pick": "done", "place": "done"})
            write_run(tmp, "a2", "2026-11-21T11:00:00", "2026-11-21T11:05:00",
                      {"pick": "done", "place": "skipped"})
            write_run(tmp, "b1", "2026-11-21T12:00:00", "2026-11-21T12:05:00",
                      {"pick": "done"}, gray_out=True)
            runs, rows = self.rows(tmp)
        self.assertEqual(len(runs), 3)
        by = {(r["gray_out"], r["step"]): r for r in rows}
        self.assertEqual((by[(False, "pick")]["runs"], by[(False, "pick")]["done"]), (2, 2))
        place = by[(False, "place")]
        self.assertEqual((place["done"], place["skipped"], place["done_rate"]), (1, 1, 0.5))
        self.assertEqual(place["requests_when_done"], 3)
        self.assertEqual(by[(True, "pick")]["done"], 1)
        self.assertNotIn((True, "place"), by)  # never reached in the gray-out run
        self.assertEqual(by[(False, "pick")]["yes"], 6)

    def test_folders_of_one_run_split_by_a_reconnect_are_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "p1", "2026-11-21T10:00:00", "2026-11-21T10:02:00", {"pick": "done"})
            write_run(tmp, "p2", "2026-11-21T10:02:30", "2026-11-21T10:05:00", {"place": "done"})
            write_run(tmp, "later", "2026-11-21T12:00:00", "2026-11-21T12:03:00", {"pick": "skipped"})
            runs, rows = self.rows(tmp)
        self.assertEqual(len(runs), 2)  # p1+p2 merged, "later" is a separate attempt
        self.assertEqual({r["step"]: r["done"] for r in rows}, {"pick": 1, "place": 1})

    def test_different_flags_or_goals_are_never_merged(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "x1", "2026-11-21T10:00:00", "2026-11-21T10:01:00", {"pick": "done"})
            write_run(tmp, "x2", "2026-11-21T10:01:10", "2026-11-21T10:02:00", {"pick": "done"},
                      best_of_n=3)
            write_run(tmp, "x3", "2026-11-21T10:01:20", "2026-11-21T10:02:00", {"pick": "done"},
                      goal="Other goal")
            runs, _ = self.rows(tmp)
        self.assertEqual(len(runs), 3)

    def test_best_of_n_choices_are_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "n", "2026-11-21T10:00:00", "2026-11-21T10:01:00", {"pick": "done"},
                      best_of_n=3)
            runs, _ = self.rows(tmp)
        summary = steps_report.summarize_run(runs[0])
        self.assertEqual(summary["best_of_n_requests"], 3)
        self.assertEqual(sum(summary["best_of_n_chosen"].values()), 3)

    def test_cli_prints_a_table_writes_csv_and_reports_empty_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "a", "2026-11-21T10:00:00", "2026-11-21T10:01:00", {"pick": "done"})
            out, captured = Path(tmp) / "r.csv", io.StringIO()
            with contextlib.redirect_stdout(captured):
                self.assertEqual(steps_report.main([tmp, "--csv", str(out)]), 0)
            self.assertIn("| gray_out |", captured.getvalue())
            self.assertIn("pick", out.read_text())
        with tempfile.TemporaryDirectory() as empty, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(steps_report.main([empty]), 1)


if __name__ == "__main__":
    unittest.main()

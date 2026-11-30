"""Tests for the trial recorder and the Phase 1 analysis. No robot, no network."""

import base64
import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from demos.harness import Harness, pack
from demos.pipeline import analyze
from demos.pipeline.recorder import TrialRecorder, jpeg_bytes, slug

ARMS = ("left_ee", "right_ee")
FAKE_JPEG = b"\xff\xd8\xff\xe0fake-jpeg-body"
SECRET = "SECRET-TOKEN-123"


def request(goal="Move the right gripper to the left.", position=(0.29, 0.02, 0.37), image=None):
    image = image if image is not None else base64.b64encode(FAKE_JPEG).decode()
    return {
        "embodiment": "quanta_x1_pro/gripper-g",
        "normalization": "provided",
        "instruction": goal,
        "observation": {
            "state": {arm: {"position": list(position), "rotation_rpy": [0, 0, 0], "gripper": 0.1}
                      for arm in ARMS},
            "images": {name: image for name in ("front", "left_wrist", "right_wrist")},
        },
    }


def reply(offset=(0.0, 0.05, 0.0), base=(0.29, 0.02, 0.37), rows=32):
    target = [round(base[i] + offset[i], 6) for i in range(3)]
    return {"actions": {arm: {"position": [target] * rows, "rotation_rpy": [[0, 0, 0]] * rows,
                              "gripper": [0.2] * rows} for arm in ARMS},
            "valid_rows": 31}


class HelperTests(unittest.TestCase):
    def test_jpeg_bytes_accepts_every_transport(self):
        encoded = base64.b64encode(FAKE_JPEG).decode()
        self.assertEqual(jpeg_bytes(encoded), FAKE_JPEG)
        self.assertEqual(jpeg_bytes("data:image/jpeg;base64," + encoded), FAKE_JPEG)
        self.assertEqual(jpeg_bytes(b"MARK" + FAKE_JPEG), FAKE_JPEG)
        self.assertIsNone(jpeg_bytes("aW1hZ2U="))  # decodes, but is not a JPEG
        self.assertIsNone(jpeg_bytes(123))

    def test_slug_is_short_and_filesystem_safe(self):
        self.assertEqual(slug("Move the right gripper / to the LEFT!"), "move-the-right-gripper-to-the")
        self.assertEqual(slug("???"), "session")


class RecorderTests(unittest.TestCase):
    def make(self, tmp, **kwargs):
        return TrialRecorder(tmp, now=lambda: datetime(2026, 11, 21, 12, 0, 0),
                             warn=lambda message: None, **kwargs)

    def test_one_request_writes_every_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.make(tmp, tag="probe-a")
            rec.start_session("Move the right gripper to the left.")
            rec.record(request(), reply(), index=0, instruction="Move.", elapsed_ms=900.0,
                       rtc_status={"enabled": True})
            rec.end_session()
            folder = next(Path(tmp).glob("2026-11-21/*"))
            meta = json.loads((folder / "meta.json").read_text())
            self.assertEqual((meta["tag"], meta["requests"], meta["frames_written"]),
                             ("probe-a", 1, 3))
            self.assertIn("finished_at", meta)
            event = json.loads((folder / "events.jsonl").read_text())
            self.assertEqual((event["index"], event["elapsed_ms"], event["rtc"]),
                             (0, 900.0, {"enabled": True}))
            state = json.loads((folder / "state.jsonl").read_text())
            self.assertEqual(state["state"]["right_ee"]["position"], [0.29, 0.02, 0.37])
            actions = json.loads((folder / "actions.jsonl").read_text())
            self.assertEqual(len(actions["actions"]["left_ee"]["position"]), 32)
            self.assertEqual(sorted(p.name for p in (folder / "frames").iterdir()),
                             ["0000_front.jpg", "0000_left_wrist.jpg", "0000_right_wrist.jpg"])

    def test_non_jpeg_frames_are_counted_not_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.make(tmp)
            rec.start_session("goal")
            rec.record(request(image="aW1hZ2U="), reply(), index=0, instruction="goal",
                       elapsed_ms=1.0)
            folder = next(Path(tmp).glob("*/*"))
            self.assertEqual(list((folder / "frames").iterdir()), [])
            self.assertEqual(json.loads((folder / "meta.json").read_text())["frames_skipped"], 3)

    def test_no_frames_option_and_error_replies(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.make(tmp, frames=False)
            rec.start_session("goal")
            rec.record(request(), {"error": "bad request"}, index=0, instruction="goal",
                       elapsed_ms=1.0)
            folder = next(Path(tmp).glob("*/*"))
            self.assertEqual(list((folder / "frames").iterdir()), [])
            self.assertFalse((folder / "actions.jsonl").exists())
            self.assertEqual(json.loads((folder / "events.jsonl").read_text())["error"], "bad request")

    def test_two_sessions_in_the_same_second_get_separate_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.make(tmp)
            for _ in range(2):
                rec.start_session("same goal")
                rec.end_session()
            self.assertEqual(len(list(Path(tmp).glob("*/*"))), 2)

    def test_a_broken_disk_never_raises_and_warns_once(self):
        warnings = []
        with tempfile.NamedTemporaryFile() as blocker:
            rec = TrialRecorder(blocker.name, warn=warnings.append)  # root is a file
            rec.start_session("goal")
            for i in range(3):
                rec.record(request(), reply(), index=i, instruction="goal", elapsed_ms=1.0)
            rec.end_session()
        self.assertEqual(len(warnings), 1)


class RelayRecordingTests(unittest.IsolatedAsyncioTestCase):
    async def test_relay_records_sessions_and_leaks_no_credentials(self):
        response = pack(reply())
        metadata = pack({"model": "mock-wallx"})

        async def backend(ws):
            await ws.send(metadata)
            async for _ in ws:
                await ws.send(response)

        with tempfile.TemporaryDirectory() as tmp:
            recorder = TrialRecorder(tmp, warn=lambda message: None)
            async with serve(backend, "127.0.0.1", 0) as upstream:
                uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
                relay = Harness(uri, {"Authorization": f"Bearer {SECRET}"}, None,
                                verbose=False, recorder=recorder)
                async with serve(relay.handle, "127.0.0.1", 0) as server:
                    local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    async with connect(local) as client:
                        await client.recv()
                        for goal in ("Move left.", "Move left.", "Move right."):
                            await client.send(pack(request(goal)))
                            await client.recv()
            folders = sorted(Path(tmp).glob("*/*"))
            self.assertEqual(len(folders), 2)  # a new goal starts a new trial
            counts = sorted(json.loads((f / "meta.json").read_text())["requests"] for f in folders)
            self.assertEqual(counts, [1, 2])
            for path in Path(tmp).rglob("*"):
                if path.is_file() and path.suffix != ".jpg":
                    self.assertNotIn(SECRET, path.read_text())

    async def test_relay_without_a_recorder_is_unchanged(self):
        response, metadata = pack(reply()), pack({"model": "mock-wallx"})

        async def backend(ws):
            await ws.send(metadata)
            async for _ in ws:
                await ws.send(response)

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, None, verbose=False)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    await client.send(pack(request()))
                    self.assertEqual(await client.recv(), response)


def write_trial(root, name, goal, tag, offset, start=(0.29, 0.02, 0.37), moved=None, requests=2):
    """Write a trial folder by hand: requests at ``start``, action offset ``offset``."""
    folder = Path(root) / name
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"goal": goal, "tag": tag}))
    states, actions = [], []
    for i in range(requests):
        position = start if i == 0 or moved is None else tuple(
            start[k] + moved[k] for k in range(3))
        states.append({"index": i, "state": {arm: {"position": list(position),
                                                   "rotation_rpy": [0, 0, 0], "gripper": 0.1}
                                              for arm in ARMS}})
        actions.append({"index": i, "actions": reply(offset, base=position)["actions"]})
    (folder / "state.jsonl").write_text("\n".join(json.dumps(s) for s in states) + "\n")
    (folder / "actions.jsonl").write_text("\n".join(json.dumps(a) for a in actions) + "\n")
    return folder


class StatsTests(unittest.TestCase):
    def test_identical_repeats_are_perfectly_consistent(self):
        stats = analyze.vector_stats([(10, 0, 0)] * 3)
        self.assertEqual((stats["magnitude"], stats["spread"], stats["consistency"]),
                         (10.0, 0.0, 1.0))
        self.assertEqual(stats["snr"], float("inf"))

    def test_opposite_repeats_have_no_signal(self):
        stats = analyze.vector_stats([(10, 0, 0), (-10, 0, 0)])
        self.assertEqual((stats["magnitude"], stats["spread"], stats["snr"]), (0.0, 10.0, 0.0))
        self.assertEqual(stats["consistency"], -1.0)

    def test_spread_is_rms_distance_from_the_mean(self):
        stats = analyze.vector_stats([(8, 0, 0), (12, 0, 0)])
        self.assertAlmostEqual(stats["spread"], 2.0)
        self.assertAlmostEqual(stats["snr"], 5.0)

    def test_verdict_needs_repeats_signal_and_direction(self):
        good = analyze.vector_stats([(10, 0, 0), (11, 1, 0), (9, -1, 0)])
        self.assertEqual(analyze.verdict(good, 2.0, 0.8), "reliable (check physically)")
        self.assertEqual(analyze.verdict(analyze.vector_stats([(10, 0, 0)] * 2), 2.0, 0.8),
                         "need 3+ repeats")
        noisy = analyze.vector_stats([(10, 0, 0), (0, 10, 0), (-10, 0, 0)])
        self.assertEqual(analyze.verdict(noisy, 2.0, 0.8), "not reliable")


class CardTests(unittest.TestCase):
    def test_displacement_units_and_executed_motion(self):
        with tempfile.TemporaryDirectory() as tmp:
            # the action asks for +50 mm in y; the arm then really moved +20 mm
            write_trial(tmp, "a", "Move left.", "", (0.0, 0.05, 0.0), moved=(0.0, 0.02, 0.0))
            trial = analyze.load_trials(tmp)[0]
            predicted = analyze.predicted_displacement_mm(trial, "right_ee", 0, 30)
            executed = analyze.executed_displacement_mm(trial, "right_ee", 0)
            np.testing.assert_allclose(predicted, [0, 50, 0], atol=1e-6)
            np.testing.assert_allclose(executed, [0, 20, 0], atol=1e-6)
            self.assertAlmostEqual(analyze.gripper_change(trial, "right_ee", 0, 30), 0.1)

    def test_card_groups_repeats_and_separates_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, noise in enumerate((0.0, 0.002, -0.002)):
                write_trial(tmp, f"left{i}", "Move left.", "t1", (0.0, 0.05 + noise, 0.0))
                write_trial(tmp, f"lefttag2{i}", "move  LEFT.", "t2", (0.0, 0.05, 0.0))
            card = analyze.build_card(analyze.load_trials(tmp), rows=(30,))
            groups = {(r["command"], r["tag"]) for r in card}
            self.assertEqual(groups, {("move left.", "t1"), ("move left.", "t2")})
            row = next(r for r in card if r["tag"] == "t1" and r["arm"] == "right_ee"
                       and r["measure"] == "row 30")
            self.assertEqual(row["n"], 3)
            self.assertAlmostEqual(row["dy"], 50.0, places=3)
            self.assertEqual(row["verdict"], "reliable (check physically)")

    def test_random_directions_are_not_reliable(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, offset in enumerate(((0.05, 0, 0), (0, 0.05, 0), (-0.05, 0, 0))):
                write_trial(tmp, f"r{i}", "Move left.", "", offset)
            card = analyze.build_card(analyze.load_trials(tmp), rows=(30,))
            row = next(r for r in card if r["arm"] == "right_ee" and r["measure"] == "row 30")
            self.assertEqual(row["verdict"], "not reliable")

    def test_a_truncated_log_line_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = write_trial(tmp, "a", "Move left.", "", (0.0, 0.05, 0.0))
            with open(folder / "state.jsonl", "a") as handle:
                handle.write('{"index": 2, "state": {"left_')  # killed mid-write
            trial = analyze.load_trial(folder)
            self.assertEqual(sorted(trial["state"]), [0, 1])

    def test_cli_prints_a_table_and_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(3):
                write_trial(tmp, f"a{i}", "Move left.", "", (0.0, 0.05, 0.0))
            out = Path(tmp) / "card.csv"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                self.assertEqual(analyze.main([tmp, "--csv", str(out)]), 0)
            self.assertIn("| command |", captured.getvalue())
            self.assertIn("reliable", out.read_text())

    def test_empty_folder_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(analyze.main([tmp]), 1)


if __name__ == "__main__":
    unittest.main()

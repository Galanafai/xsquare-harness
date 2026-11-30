"""Offline tests for the Demo 1 vision-driven planner (fake scene reader, fake clock)."""

import math
import unittest

from demos.demo_1_mood_on_the_rocks.planner import MoodPlanner, SceneReader, load_config, salvage_scene, DEFAULT_INSTRUCTIONS

I = DEFAULT_INSTRUCTIONS


def scene(can="on_table", cup="upright", spoon="on_table", pouring=False):
    return {"can": can, "cup": cup, "spoon": spoon, "pouring": pouring, "reason": "test"}


class FakeReader:
    available = True
    model = "fake"
    cameras = ("front",)

    def __init__(self):
        self.script = []
        self.calls = 0

    def read(self, snapshot, context=""):
        self.calls += 1
        return (self.script.pop(0) if len(self.script) > 1 else self.script[0]), 5.0, ""


def obs(grip=0.0, z=0.01, roll_deg=0.0):
    return {"observation": {"images": {"front": "x"}, "state": {"right_ee": {
        "position": [0.2, 0.0, z], "rotation_rpy": [math.radians(roll_deg), 0, 0], "gripper": grip}}}}


class Harness:
    """Drives decide() with a clock that advances 1.6 s per request (one fresh scene read each time)."""

    def __init__(self, cfg=None):
        self.t = 100.0
        self.reader = FakeReader()
        base = cfg or load_config()
        base["min_dwell_s"] = 1.0                    # a request is 1.6 s here
        self.p = MoodPlanner(self.reader, base, clock=lambda: self.t, interval_s=1.0)
        self.history = []

    def step(self, scene_dict, **o):
        self.reader.script = [scene_dict]
        self.t += 1.6
        out = self.p.decide(obs(**o), "goal", None, self.history)
        self.history.append(out)
        return out


class PlannerTests(unittest.TestCase):
    def test_starts_by_picking_the_can(self):
        h = Harness()
        self.assertEqual(h.step(scene()), I["pick_can"])

    def test_pour_needs_the_can_held_and_one_reading_when_the_gripper_agrees(self):
        h = Harness()
        h.step(scene())
        self.assertEqual(h.step(scene(can="held_right"), grip=0.45, z=0.09), I["pour"])

    def test_pour_without_robot_agreement_needs_two_readings(self):
        h = Harness()
        h.step(scene()); h.step(scene())
        self.assertEqual(h.step(scene(can="held_right")), I["pick_can"])
        self.assertEqual(h.step(scene(can="held_right")), I["pour"])

    def test_spoon_in_a_gripper_while_the_can_is_open_triggers_the_recovery(self):
        h = Harness()
        h.step(scene(spoon="held_right")); h.step(scene(spoon="held_right"))
        out = h.step(scene(spoon="held_right"))
        self.assertEqual(out, I["drop_spoon"])

    def test_recovery_is_time_boxed_and_counted(self):
        h = Harness(load_config())
        for _ in range(4):
            h.step(scene(spoon="held_right"))
        self.assertEqual(h.p.phase, "drop_spoon")
        for _ in range(60):                           # two time-boxed tries, then it never comes back
            h.step(scene(spoon="held_right"))
        self.assertEqual(h.p.recovery_count["drop_spoon"], 2)
        self.assertNotEqual(h.p.phase, "drop_spoon")

    def test_tipped_cup_triggers_fix_cup(self):
        h = Harness()
        for _ in range(4):
            out = h.step(scene(cup="tipped"))
        self.assertEqual(out, I["fix_cup"])

    def test_pour_counts_only_when_the_can_was_in_the_gripper(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        self.assertEqual(h.p.phase, "pour")
        h.step(scene(can="held_right"), grip=0.45, z=0.09, roll_deg=-43)
        h.step(scene(can="held_right"), grip=0.45, z=0.09, roll_deg=-5)
        h.step(scene(can="held_right"), grip=0.45, z=0.09, roll_deg=-4)
        self.assertTrue(h.p.poured)

    def test_a_tilt_while_the_spoon_is_held_is_ignored(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        for r in (-43, -5, -4):
            h.step(scene(can="on_table", spoon="held_right"), grip=0.45, z=0.09, roll_deg=r)
        self.assertFalse(h.p.poured)
        self.assertFalse(any(e["event"] == "poured" for e in h.p.drain_events()))

    def test_full_flow_pour_place_spoon_stir_then_it_stays_on_stir(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09); h.step(scene(can="held_right"), grip=0.45, z=0.09)
        for r in (-43, -5, -4):
            h.step(scene(can="held_right"), grip=0.45, z=0.09, roll_deg=r)
        self.assertEqual(h.step(scene(can="held_right"), grip=0.45, z=0.09), I["place_can"])
        h.step(scene(can="on_table")); h.step(scene(can="on_table"))
        h.step(scene(can="on_table")); out = h.step(scene(can="on_table"))
        self.assertEqual(out, I["pick_spoon"])
        for _ in range(4):
            out = h.step(scene(spoon="held_right"))
        self.assertEqual(out, I["stir"])
        for _ in range(6):                            # sticky: nothing moves it off stir
            out = h.step(scene(can="fallen", spoon="on_table", cup="tipped"))
        self.assertEqual(out, I["stir"])

    def test_new_connection_resets_progress(self):
        h = Harness()
        h.p.poured = h.p.placed = True
        h.history = []
        self.assertEqual(h.step(scene()), I["pick_can"])
        self.assertFalse(h.p.poured)
        self.assertEqual(h.p.run_serial, 1)

    def test_stale_scene_keeps_the_current_phase(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        h.step(scene(can="held_right"), grip=0.45, z=0.09)
        self.assertEqual(h.p.phase, "pour")
        h.reader.script = [None]
        h.reader.read = lambda s, c="": (None, 0.0, "HTTPError")
        h.t += 30
        h.p.decide(obs(), "g", None, h.history)
        self.assertEqual(h.p.phase, "pour")

    def test_unknown_config_key_is_an_error(self):
        import json, tempfile, pathlib
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "c.json"
            path.write_text(json.dumps({"typo_key": 1}))
            with self.assertRaises(ValueError):
                load_config(path)

    def test_scene_reader_normalizes_values(self):
        reader = SceneReader(url="http://x", model="m", key="k")
        reader._body = lambda q, o, c: {"messages": [{"content": "x"}]}
        reader._post = lambda body: '{"can":"HELD_RIGHT","cup":"weird","spoon":"in_cup","pouring":true,"reason":"r"}'
        got, _, err = reader.read({"observation": {"images": {}}})
        self.assertEqual((got["can"], got["cup"], got["spoon"], got["pouring"], err), ("held_right", "unknown", "in_cup", True, ""))


if __name__ == "__main__":
    unittest.main()


class ImprovementTests(unittest.TestCase):
    def test_unknown_can_never_changes_the_phase(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09); h.step(scene(can="held_right"), grip=0.45, z=0.09)
        self.assertEqual(h.p.phase, "pour")
        for _ in range(6):
            h.step(scene(can="unknown"))
        self.assertEqual(h.p.phase, "pour")

    def test_pour_is_not_left_while_the_gripper_still_holds_something_lifted(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09); h.step(scene(can="held_right"), grip=0.45, z=0.09)
        for _ in range(6):                            # vision says the can is on the table, the robot disagrees
            h.step(scene(can="on_table"), grip=0.45, z=0.09)
        self.assertEqual(h.p.phase, "pour")
        for _ in range(4):                            # now the gripper is open: a real drop
            h.step(scene(can="on_table"), grip=0.0, z=0.02)
        self.assertEqual(h.p.phase, "pick_can")

    def test_fix_cup_continues_while_the_cup_is_held(self):
        h = Harness()
        for _ in range(4):
            h.step(scene(cup="tipped"))
        self.assertEqual(h.p.phase, "fix_cup")
        for _ in range(3):
            h.step(scene(cup="held"))
        self.assertEqual(h.p.phase, "fix_cup")
        for _ in range(4):
            h.step(scene(cup="upright"))
        self.assertEqual(h.p.phase, "pick_can")

    def test_truncated_state_reply_is_salvaged(self):
        got = salvage_scene('{"can": "held_right", "cup": "upright", "spoon": "on_table", "pouring": false, "reas')
        self.assertEqual((got["can"], got["cup"], got["spoon"], got["pouring"]), ("held_right", "upright", "on_table", False))
        self.assertIsNone(salvage_scene('{"can": "held_right", "cu'))


class PourAlternativeTests(unittest.TestCase):
    def test_other_phrasings_are_tried_when_the_can_is_held_without_a_tilt(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09); first = h.step(scene(can="held_right"), grip=0.45, z=0.09)
        self.assertEqual(first, I["pour"])
        out = [h.step(scene(can="held_right"), grip=0.45, z=0.09) for _ in range(30)]   # 48 s, no tilt
        self.assertIn("Pour the drink into the red cup.", out)
        self.assertIn("Tilt the can over the red cup to pour.", out)
        self.assertEqual(out[-1] in (I["pour"], "Pour the drink into the red cup.", "Tilt the can over the red cup to pour."), True)

    def test_no_alternatives_once_the_tilt_started(self):
        h = Harness()
        h.step(scene(can="held_right"), grip=0.45, z=0.09); h.step(scene(can="held_right"), grip=0.45, z=0.09)
        out = [h.step(scene(can="held_right"), grip=0.45, z=0.09, roll_deg=-60) for _ in range(12)]
        self.assertEqual(set(out), {I["pour"]})


class PlannerRelayTests(unittest.IsolatedAsyncioTestCase):
    """End to end: the planner's instruction reaches Wall-X, replies come back untouched."""

    async def test_instruction_changes_reach_upstream_and_the_reply_is_forwarded_unchanged(self):
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve
        from demos.harness import Harness, pack, unpack

        seen, reply = [], pack({"actions": {"left_ee": {"gripper": [0.0]}}, "valid_rows": 1})

        async def backend(ws):
            await ws.send(pack({"model": "mock"}))
            async for frame in ws:
                seen.append(unpack(frame)["instruction"])
                await ws.send(reply)

        reader = FakeReader()
        reader.script = [scene(can="on_table"), scene(can="held_right")]   # the first read: nothing held yet
        cfg = load_config()
        cfg["min_dwell_s"] = 0.0
        planner = MoodPlanner(reader, cfg, interval_s=0.0)
        upstream = await serve(backend, "127.0.0.1", 0).__aenter__()
        uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
        relay = Harness(uri, {}, planner, agent_every=1, verbose=False, upstream_retries=0, retry_delay=0,
                        first_request_timeout=2, request_timeout=2)
        server = await serve(relay.handle, "127.0.0.1", 0).__aenter__()
        try:
            async with connect(f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}") as client:
                await client.recv()
                for _ in range(3):
                    frame = {"embodiment": "quanta_x1_pro/gripper-g", "normalization": "provided",
                             "instruction": "Pick up the drink can, then pour it.",
                             "observation": {"images": {"front": "eA==", "left_wrist": "eA==", "right_wrist": "eA=="},
                                             "state": {a: {"position": [0.2, 0, 0.09], "rotation_rpy": [0, 0, 0],
                                                           "gripper": 0.45} for a in ("left_ee", "right_ee")}}}
                    await client.send(pack(frame))
                    self.assertEqual(await client.recv(), reply)
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)
        self.assertEqual(seen[0], DEFAULT_INSTRUCTIONS["pick_can"])
        self.assertEqual(seen[-1], DEFAULT_INSTRUCTIONS["pour"])

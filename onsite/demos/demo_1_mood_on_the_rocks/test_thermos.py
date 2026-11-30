"""Offline tests for the thermos planner (fake scene reader, fake clock)."""

import math
import unittest

from demos.demo_1_mood_on_the_rocks.thermos import (
    ThermosPlanner, ThermosReader, INSTRUCTIONS as I, ALTERNATIVES as ALT, PROPS, load_config, make_prompt, salvage_scene)


def scene(thermos="on_table", cap="on_thermos", cup="upright", spoon="on_table", pouring=False):
    return {"thermos": thermos, "cap": cap, "cup": cup, "spoon": spoon, "pouring": pouring, "reason": "t"}


class FakeReader:
    available, model, cameras = True, "fake", ("front",)

    def __init__(self):
        self.script = [scene()]

    def read(self, snapshot, context=""):
        return (self.script.pop(0) if len(self.script) > 1 else self.script[0]), 5.0, ""


def obs(roll_deg=0.0):
    state = {a: {"position": [0.2, 0, 0.05], "rotation_rpy": [math.radians(roll_deg), 0, 0], "gripper": 0.3}
             for a in ("left_ee", "right_ee")}
    return {"observation": {"images": {"front": "x"}, "state": state}}


class Rig:
    def __init__(self, **cfg):
        self.t = 100.0
        base = load_config()
        base.update({"min_dwell_s": 1.0, **cfg})
        self.reader = FakeReader()
        self.p = ThermosPlanner(self.reader, base, clock=lambda: self.t, interval_s=1.0)
        self.history = []

    def step(self, s, roll=0.0, dt=1.6):
        self.reader.script = [s]
        self.t += dt
        out = self.p.decide(obs(roll), "g", None, self.history)
        self.history.append(out)
        return out

    def run(self, s, n, **kw):
        out = None
        for _ in range(n):
            out = self.step(s, **kw)
        return out


class ThermosPlannerTests(unittest.TestCase):
    def test_starts_by_unscrewing(self):
        self.assertEqual(Rig().step(scene()), I["unscrew"])

    def test_cap_leaving_the_thermos_moves_on_to_placing_it(self):
        r = Rig()
        out = r.run(scene(cap="held_left", thermos="held_right"), 4)
        self.assertEqual(out, I["place_cap"])
        self.assertTrue(r.p.cap_off)

    def test_a_single_cap_reading_is_not_enough(self):
        r = Rig()
        r.step(scene()); out = r.step(scene(cap="held_left")); 
        self.assertEqual(out, I["unscrew"])

    def test_cap_on_the_table_then_pour(self):
        r = Rig()
        r.run(scene(cap="held_left", thermos="held_right"), 4)
        out = r.run(scene(cap="on_table"), 4)
        self.assertTrue(r.p.cap_placed)
        self.assertEqual(out, I["pour"])

    def test_cap_screwed_back_on_restarts_the_unscrew(self):
        r = Rig()
        r.run(scene(cap="held_left", thermos="held_right"), 4)
        self.assertEqual(r.p.phase, "place_cap")
        r.run(scene(cap="on_thermos"), 4)
        self.assertEqual(r.p.phase, "unscrew")

    def _to_pour(self, r):
        r.run(scene(cap="held_left", thermos="held_right"), 4)
        r.run(scene(cap="on_table"), 4)
        self.assertEqual(r.p.phase, "pour")

    def test_pour_is_complete_after_a_tilt_and_a_return_with_the_thermos_held(self):
        r = Rig(); self._to_pour(r)
        held = scene(cap="on_table", thermos="held_right")
        r.step(held); r.step(held, roll=-70); r.step(held, roll=-5); r.step(held, roll=-4)
        self.assertTrue(r.p.poured)
        out = r.step(held)
        self.assertEqual(out, I["put_down"])

    def test_a_tilt_with_the_spoon_in_hand_does_not_count(self):
        r = Rig(); self._to_pour(r)
        bad = scene(cap="on_table", thermos="on_table", spoon="held_right")
        r.step(bad); r.step(bad, roll=-70); r.step(bad, roll=-5); r.step(bad, roll=-4)
        self.assertFalse(r.p.poured)

    def test_put_down_spoon_stir_and_place_the_spoon_then_stay(self):
        r = Rig(); self._to_pour(r)
        held = scene(cap="on_table", thermos="held_right")
        r.step(held); r.step(held, roll=-70); r.step(held, roll=-5); r.step(held, roll=-4)
        r.run(scene(cap="on_table", thermos="on_table"), 4)
        self.assertTrue(r.p.thermos_down)
        self.assertEqual(r.p.phase, "pick_spoon")
        out = r.run(scene(cap="on_table", spoon="held_right"), 4)
        self.assertEqual(out, I["stir"])
        out = r.run(scene(cap="on_table", spoon="in_cup"), 14)      # about 22 s of stirring
        self.assertEqual(out, I["place_spoon"])
        out = r.run(scene(cap="on_table", spoon="on_table", cup="tipped"), 6)
        self.assertEqual(out, I["place_spoon"])                    # the last phase is sticky

    def test_unscrew_alternatives_are_tried_when_nothing_changes(self):
        r = Rig()
        out = [r.step(scene()) for _ in range(20)]                 # 32 s
        for alt in ALT["unscrew"]:
            self.assertIn(alt, out)

    def test_unscrew_timeout_skips_to_the_spoon_steps(self):
        r = Rig(skip_after_s={"unscrew": 20.0, "place_cap": 30.0, "pour": 75.0, "put_down": 30.0, "pick_spoon": 40.0})
        out = r.run(scene(), 20)                                   # 32 s with nothing happening
        self.assertEqual(r.p.phase, "pick_spoon")
        self.assertEqual(out, I["pick_spoon"])
        self.assertTrue(any(e["event"] == "timeout_skip" for e in r.p.drain_events()))

    def test_spoon_in_hand_before_the_spoon_step_triggers_the_recovery(self):
        r = Rig()
        out = r.run(scene(spoon="held_right"), 4)
        self.assertEqual(out, I["drop_spoon"])

    def test_recovery_is_limited(self):
        r = Rig()
        r.run(scene(spoon="held_right"), 80)
        self.assertEqual(r.p.recovery_count["drop_spoon"], 2)
        self.assertNotEqual(r.p.phase, "drop_spoon")

    def test_tipped_cup_and_fallen_thermos_recoveries(self):
        r = Rig(); self.assertEqual(r.run(scene(cup="tipped"), 4), I["fix_cup"])
        r = Rig(); self.assertEqual(r.run(scene(thermos="fallen"), 4), I["fix_thermos"])

    def test_unknown_values_never_change_the_phase(self):
        r = Rig()
        r.run(scene(cap="held_left", thermos="held_right"), 4)
        self.assertEqual(r.p.phase, "place_cap")
        r.run(scene(thermos="unknown", cap="unknown", cup="unknown", spoon="unknown"), 8)
        self.assertEqual(r.p.phase, "place_cap")

    def test_new_connection_resets_progress(self):
        r = Rig(); r.run(scene(cap="held_left", thermos="held_right"), 4)
        r.history = []
        self.assertEqual(r.step(scene()), I["unscrew"])
        self.assertFalse(r.p.cap_off)
        self.assertEqual(r.p.run_serial, 2)

    def test_reader_normalizes_and_salvages(self):
        reader = ThermosReader(url="http://x", model="m", key="k")
        reader._body = lambda q, o, c: {"messages": [{"content": "x"}]}
        reader._post = lambda body: '{"thermos":"HELD_BOTH","cap":"weird","cup":"upright","spoon":"in_cup","pouring":true,"reason":"r"}'
        got, _, err = reader.read({"observation": {"images": {}}})
        self.assertEqual((got["thermos"], got["cap"], got["spoon"], got["pouring"], err), ("held_both", "unknown", "in_cup", True, ""))
        cut = salvage_scene('{"thermos": "on_table", "cap": "on_thermos", "cup": "upright", "spoon": "on_table", "pouring": false, "rea')
        self.assertEqual((cut["thermos"], cut["cap"]), ("on_table", "on_thermos"))
        self.assertIsNone(salvage_scene('{"thermos": "on_table", "cap": "on_th'))

    def test_unknown_config_key_is_an_error(self):
        import json, pathlib, tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "c.json"
            path.write_text(json.dumps({"typo": 1}))
            with self.assertRaises(ValueError):
                load_config(path)


class PropPresetTests(unittest.TestCase):
    def test_bottle_preset_changes_wording_and_prompt_only(self):
        cfg = load_config(None, "bottle")
        self.assertEqual(cfg["instructions"]["unscrew"], "Hold the bottle with one hand and twist the black cap with the other hand to unscrew it.")
        self.assertEqual(cfg["instructions"]["pour"], "Pick up the bottle and pour it into the red cup.")
        self.assertIn("Grip the bottle with both hands, then unscrew the cap.", cfg["alternatives"]["unscrew"])
        self.assertEqual(set(cfg["instructions"]), set(load_config()["instructions"]))   # same phases
        prompt = make_prompt(PROPS["bottle"])
        self.assertIn("green plastic water bottle", prompt)
        self.assertIn("BLACK screw-on cap", prompt)
        self.assertNotIn("SILVER", prompt)

    def test_thermos_stays_the_default(self):
        self.assertEqual(load_config()["instructions"]["unscrew"], "Hold the thermos with one hand and twist the silver cap with the other hand to unscrew it.")
        self.assertIn("SILVER", make_prompt(PROPS["thermos"]))


if __name__ == "__main__":
    unittest.main()

"""Vision-driven planner for Demo 1 with the thermos props (see DEMO1_THERMOS.md).

The vision agent reports the scene state; a table picks the next instruction for Wall-X. Nothing here edits
what Wall-X sees or what it returns: only the instruction text and when it changes.

Sequence: unscrew the silver cap -> place the cap -> pour into the red cup -> put the thermos down ->
pick up the spoon -> stir -> put the spoon down.
"""

from __future__ import annotations

import math
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import json

from demos.cups.verifier import Verifier, extract_json, _ms

PROPS = {
    "thermos": {
        "noun": "thermos", "cap": "silver cap", "lid": "silver lid",
        "describe": "a black stainless-steel thermos jar with a brushed SILVER screw-on cap (lid)",
        "pour_verb": "drink", "context": "Tabletop with a black thermos jar with a silver screw cap, a red cup and a white spoon."},
    "bottle": {
        "noun": "bottle", "cap": "black cap", "lid": "black cap",
        "describe": "a green plastic water bottle (San Pellegrino, blue and white label) with a BLACK screw-on cap",
        "pour_verb": "water", "context": "Tabletop with a green water bottle with a black screw cap, a red cup and a white spoon."},
}


def make_prompt(p):
    return f"""You read the state of a robot tabletop scene from camera images.
The "front" camera is fixed and faces the robot; the robot's RIGHT arm is on the right side of the front image.
The "left_wrist" and "right_wrist" cameras are mounted on the grippers and show what each gripper holds.
Objects (the ONLY ones in the scene): {p['describe']}, a red plastic cup, a white plastic spoon. Never report any other object.
In the JSON below the key "thermos" always means the main container (the {p['noun']}) and "on_thermos" means its cap is
screwed on.
Report only what is visible right now. If you cannot tell, use "unknown". Never guess.
Reply with JSON only, exactly these keys:
{{"thermos": "on_table|held_right|held_left|held_both|fallen|unknown",
 "cap": "on_thermos|held_right|held_left|on_table|unknown",
 "cup": "upright|tipped|held|unknown",
 "spoon": "on_table|held_right|held_left|in_cup|unknown",
 "pouring": true or false,
 "reason": "<one short sentence>"}}
"cap" is the {p['lid']}: "on_thermos" while it is screwed onto the {p['noun']}, "on_table" when it lies loose on the table.
"pouring" is true only if the {p['noun']} is held tilted sideways or downward with its open mouth pointing toward the
red cup and close to it (within about one cup width) or over it."""


def make_instructions(p):
    n, c = p["noun"], p["cap"]
    return {
        # "Hold ... with one hand and twist ... with the other" worked best in the bottle survey (the plain
        # "Unscrew the cap" made Wall-X pull the cap straight off). Unverified on the thermos.
        "unscrew": f"Hold the {n} with one hand and twist the {c} with the other hand to unscrew it.",
        "place_cap": f"Place the {c} on the table.",
        "pour": f"Pick up the {n} and pour it into the red cup.",
        "put_down": f"Put the {n} back on the table.",
        "pick_spoon": "Pick up the spoon from the table.",
        "stir": "Put the spoon into the red cup and stir.",
        "place_spoon": "Put the spoon down on the table.",
        "fix_cup": "Pick up the red cup and set it upright on the table.",
        "fix_thermos": f"Pick up the {n} and stand it upright on the table.",
        "drop_spoon": "Put the spoon back on the table.",
    }


def make_alternatives(p):
    n, c = p["noun"], p["cap"]
    if n == "bottle":
        return {"unscrew": ["Grip the bottle with both hands, then unscrew the cap.", "Unscrew the black cap of the bottle."],
                "place_cap": [f"Put the {c} down on the table."],
                "pour": [f"Pour the {p['pour_verb']} from the {n} into the red cup."]}
    return {"unscrew": [f"Grip the {n} with both hands, then unscrew the {c}.", f"Unscrew the {c} of the {n}."],
            "place_cap": [f"Put the {c} down on the table."],
            "pour": [f"Pour the {p['pour_verb']} from the {n} into the red cup."]}


STATE_SYSTEM = make_prompt(PROPS["thermos"])

STATE_QUESTION = "Report the scene state as JSON."

VALUES = {
    "thermos": ("on_table", "held_right", "held_left", "held_both", "fallen", "unknown"),
    "cap": ("on_thermos", "held_right", "held_left", "on_table", "unknown"),
    "cup": ("upright", "tipped", "held", "unknown"),
    "spoon": ("on_table", "held_right", "held_left", "in_cup", "unknown"),
}

INSTRUCTIONS = make_instructions(PROPS["thermos"])
ALTERNATIVES = make_alternatives(PROPS["thermos"])
RECOVERIES = ("fix_cup", "fix_thermos", "drop_spoon")
HELD = ("held_right", "held_left", "held_both")
ORDER = ("unscrew", "place_cap", "pour", "put_down", "pick_spoon", "stir", "place_spoon")


def _pick(value, key):
    value = str(value or "").strip().lower()
    return value if value in VALUES[key] else "unknown"


def salvage_scene(text):
    """Fields from a reply cut off by max_tokens."""
    found = {}
    for key in VALUES:
        match = re.search(rf'"{key}"\s*:\s*"([a-z_]+)"', text or "", re.IGNORECASE)
        if match:
            found[key] = match.group(1)
    if len(found) < 4:
        return None
    pouring = re.search(r'"pouring"\s*:\s*(true|false)', text, re.IGNORECASE)
    found["pouring"] = bool(pouring and pouring.group(1).lower() == "true")
    found["reason"] = "[truncated reply]"
    return found


class ThermosReader(Verifier):
    """Verifier transport (URL, key, tokens, downscale) with the scene-state prompt for the chosen props."""

    system = STATE_SYSTEM

    def read(self, observation, context=""):
        started = time.monotonic()
        if not self.available:
            return None, 0.0, "not_configured"
        try:
            body = self._body(STATE_QUESTION, observation, context)
            body["messages"][0]["content"] = self.system
            text = self._post(body)
            parsed = extract_json(text)
            if not isinstance(parsed, dict) or "thermos" not in parsed:
                parsed = salvage_scene(text)
            if not isinstance(parsed, dict) or "thermos" not in parsed:
                return None, _ms(started), f"unparseable: {text[:80]!r}"
            scene = {key: _pick(parsed.get(key), key) for key in VALUES}
            scene["pouring"] = parsed.get("pouring") is True
            scene["reason"] = str(parsed.get("reason", ""))[:200]
            return scene, _ms(started), ""
        except Exception as error:  # noqa: BLE001 - a read must never take the run down
            return None, _ms(started), type(error).__name__


def load_config(path=None, props="thermos"):
    config = {"instructions": make_instructions(PROPS[props]), "alternatives": make_alternatives(PROPS[props]),
              "alternative_after_s": 15.0, "confirm_readings": 2, "min_dwell_s": 3.0,
              "recovery_max_s": 20.0, "recovery_max_count": 2, "tilt_deg": 30.0, "upright_deg": 15.0,
              "scene_max_age_s": 6.0, "stir_seconds": 20.0,
              "skip_after_s": {"unscrew": 90.0, "place_cap": 30.0, "pour": 75.0, "put_down": 30.0, "pick_spoon": 40.0}}
    if path:
        raw = json.loads(Path(path).read_text())
        unknown = set(raw) - set(config)
        if unknown:
            raise ValueError(f"unknown thermos config keys: {sorted(unknown)}")
        for key in ("instructions", "alternatives", "skip_after_s"):
            merged = dict(config[key])
            merged.update(raw.pop(key, {}))
            config[key] = merged
        config.update(raw)
    return config


class ThermosPlanner:
    """The interface the relay expects from an agent: decide(), stage, reason, drain_events()."""

    def __init__(self, reader, config=None, executor=None, clock=time.time, interval_s=1.5, context=""):
        self.reader, self.cfg = reader, config or load_config()
        self.executor, self.clock, self.interval_s, self.context = executor, clock, interval_s, context
        self.stage, self.reason = "idle", ""
        self.no_action, self.request_reset_history = False, False
        self.run_serial, self.view_policy = 0, None
        self._events = []
        self._pending = None
        self._reset_run()

    # ------------------------------------------------------------ relay interface
    def decide(self, observation, goal, previous, history):
        if not history:                           # first request of a connection = a new run
            self._reset_run()
            self.run_serial += 1
            self._events.append({"event": "new_run"})
        now = self.clock()
        self._robot_update(observation, now)
        self._collect(now)
        self._maybe_read(observation, now)
        self._collect(now)
        self._timers(now)
        self._apply(self._choose(now), now)
        self.stage = self.phase
        s = self.scene or {}
        self.reason = (f"phase {self.phase} | cap_off {int(self.cap_off)} cap_placed {int(self.cap_placed)} "
                       f"poured {int(self.poured)} down {int(self.thermos_down)} | thermos {s.get('thermos', '?')} "
                       f"cap {s.get('cap', '?')} spoon {s.get('spoon', '?')} cup {s.get('cup', '?')}")
        return self._instruction(now)

    def drain_events(self):
        events, self._events = self._events, []
        return events

    def note_reply(self, notes):
        return None

    def reset(self):
        self._reset_run()

    # ---------------------------------------------------------------------- state
    def _reset_run(self):
        now = self.clock()
        self.phase, self.phase_t = "unscrew", now
        self.cap_off = self.cap_placed = self.poured = self.thermos_down = False
        self.scene, self.scene_t, self.scene_seq = None, 0.0, 0
        self.candidate, self.candidate_count, self.candidate_seq = None, 0, 0
        self.tilt_seen, self.upright_streak = False, 0
        self.recovery_count, self.recovery_since = {}, None
        self.streaks = {"cap_off": 0, "cap_placed": 0, "thermos_down": 0}
        self.last_submit, self._alt_logged = -1e9, 0
        if getattr(self, "_pending", None) is not None:
            self._pending["future"].cancel()
        self._pending = None

    def _robot_update(self, observation, now):
        state = ((observation.get("observation") or {}).get("state")) or {}
        if self.phase != "pour" or self.poured:
            self.tilt_seen, self.upright_streak = False, 0
            return
        rolls = []
        for arm in ("left_ee", "right_ee"):
            rpy = (state.get(arm) or {}).get("rotation_rpy")
            if rpy is not None and len(rpy) >= 3:
                rolls.append(abs(math.degrees(float(rpy[0]))))
        if not rolls:
            return
        roll = max(rolls)
        if not self.tilt_seen:
            if roll >= self.cfg["tilt_deg"]:
                self.tilt_seen = True
                self._events.append({"event": "tilt_seen", "roll_deg": round(roll, 1),
                                     "thermos": (self.scene or {}).get("thermos")})
            return
        self.upright_streak = self.upright_streak + 1 if roll <= self.cfg["upright_deg"] else 0
        if self.upright_streak >= 2:
            scene = self.scene or {}
            if scene.get("thermos") in HELD and scene.get("spoon") not in ("held_right", "held_left"):
                self.poured = True
                self._events.append({"event": "poured", "via": "tilt_cycle"})
            else:
                self._events.append({"event": "tilt_ignored", "thermos": scene.get("thermos"),
                                     "spoon": scene.get("spoon")})
                self.tilt_seen, self.upright_streak = False, 0

    # --------------------------------------------------------------------- vision
    def _maybe_read(self, observation, now):
        if self._pending is not None or now - self.last_submit < self.interval_s:
            return
        images = (observation.get("observation") or {}).get("images") or {}
        cameras = getattr(self.reader, "cameras", None) or tuple(images)
        snapshot = {"observation": {"images": {c: images[c] for c in cameras if c in images}}}
        self.last_submit = now
        if self.executor is None:
            future = Future()
            future.set_result(self.reader.read(snapshot, self.context))
        else:
            future = self.executor.submit(self.reader.read, snapshot, self.context)
        self._pending = {"future": future, "run": self.run_serial}

    def _collect(self, now):
        pending = self._pending
        if pending is None or not pending["future"].done():
            return
        self._pending = None
        if pending["run"] != self.run_serial:
            return
        scene, latency, error = pending["future"].result()
        if scene is None:
            self._events.append({"event": "scene_error", "error": error, "latency_ms": latency})
            return
        self.scene, self.scene_t = scene, now
        self.scene_seq += 1
        self._events.append({"event": "scene", **scene, "latency_ms": latency})
        self._progress_from_scene(scene)

    def _streak(self, name, condition):
        """Consecutive readings for which the condition holds; returns True once it reaches 2."""
        self.streaks[name] = self.streaks[name] + 1 if condition else 0
        return self.streaks[name] >= int(self.cfg["confirm_readings"])

    def _progress_from_scene(self, s):
        cap_held = s["cap"] in ("held_right", "held_left")
        thermos_held = s["thermos"] in HELD
        if not self.cap_off and self._streak("cap_off", s["cap"] in ("held_right", "held_left", "on_table")):
            self.cap_off = True
            self._events.append({"event": "cap_off", "cap": s["cap"]})
        elif self.cap_off and not self.cap_placed and s["cap"] == "on_thermos" and not self.poured:
            self.cap_off = False                      # the cap went back on: unscrew again
            self.streaks["cap_off"] = 0
            self._events.append({"event": "cap_back_on"})
        if self.cap_off and not self.cap_placed and self._streak("cap_placed", s["cap"] == "on_table" and not cap_held):
            self.cap_placed = True
            self._events.append({"event": "cap_placed"})
        if self.poured and not self.thermos_down and self._streak(
                "thermos_down", s["thermos"] == "on_table" and not thermos_held):
            self.thermos_down = True
            self._events.append({"event": "thermos_down"})

    # ------------------------------------------------------------------ decisions
    def _fresh_scene(self, now):
        if self.scene is None or now - self.scene_t > self.cfg["scene_max_age_s"]:
            return None
        return self.scene

    def _timers(self, now):
        """A phase that takes too long is marked done so the later steps can still be tried."""
        limits = self.cfg["skip_after_s"]
        limit = limits.get(self.phase)
        if not limit or now - self.phase_t < float(limit):
            return
        phase = self.phase
        if phase == "unscrew":
            self.cap_off = self.cap_placed = self.poured = self.thermos_down = True   # go on to the spoon
        elif phase == "place_cap":
            self.cap_placed = True
        elif phase == "pour":
            self.poured = True
        elif phase == "put_down":
            self.thermos_down = True
        self._events.append({"event": "timeout_skip", "phase": phase, "after_s": round(now - self.phase_t, 1)})
        self._enter(self._nominal(self._fresh_scene(now) or {}), now)

    def _nominal(self, s):
        """The nominal phase for the progress so far (scene used only for the spoon steps)."""
        if not self.cap_off:
            return "unscrew"
        if not self.cap_placed:
            return "place_cap"
        if not self.poured:
            return "pour"
        if not self.thermos_down:
            return "put_down"
        if self.phase in ("stir", "place_spoon"):
            return self.phase
        return "stir" if s.get("spoon") in ("held_right", "held_left", "in_cup") else "pick_spoon"

    def _choose(self, now):
        s = self._fresh_scene(now)
        if s is None:
            return None
        cup, thermos, spoon = s["cup"], s["thermos"], s["spoon"]
        spoon_held = spoon in ("held_right", "held_left")
        if self.phase == "fix_cup" and cup in ("tipped", "held") and self._recovery_ok("fix_cup", now):
            return "fix_cup"
        if cup == "tipped" and self._recovery_ok("fix_cup", now):
            return "fix_cup"
        if thermos == "fallen" and self._recovery_ok("fix_thermos", now):
            return "fix_thermos"
        if not self.thermos_down and spoon_held and self._recovery_ok("drop_spoon", now):
            return "drop_spoon"
        if self.phase == "stir" and now - self.phase_t >= float(self.cfg["stir_seconds"]):
            return "place_spoon"
        if self.phase in ("place_spoon",):
            return None                              # the last phase is sticky
        if not self.cap_off and thermos == "unknown" and s["cap"] == "unknown":
            return None
        return self._nominal(s)

    def _recovery_ok(self, name, now):
        if self.phase == name:
            return now - (self.recovery_since or now) < self.cfg["recovery_max_s"]
        return self.recovery_count.get(name, 0) < self.cfg["recovery_max_count"]

    def _enter(self, wanted, now):
        if wanted in RECOVERIES:
            self.recovery_count[wanted] = self.recovery_count.get(wanted, 0) + 1
            self.recovery_since = now
            self._events.append({"event": "recovery", "name": wanted})
        self._events.append({"event": "phase", "from": self.phase, "to": wanted,
                             "scene": {k: (self.scene or {}).get(k) for k in VALUES}})
        self.phase, self.phase_t = wanted, now
        self.candidate, self.candidate_count = None, 0
        self._alt_logged = 0

    def _apply(self, wanted, now):
        if wanted is None or wanted == self.phase or self.phase == "place_spoon":
            self.candidate, self.candidate_count = None, 0
            return
        if wanted == "place_spoon" and self.phase == "stir":
            self._enter(wanted, now)                 # a timer decision: no confirmation needed
            return
        if wanted == self.candidate:
            if self.scene_seq != self.candidate_seq:
                self.candidate_count += 1
                self.candidate_seq = self.scene_seq
        else:
            self.candidate, self.candidate_count, self.candidate_seq = wanted, 1, self.scene_seq
        need = 1 if (wanted == "put_down" and self.poured) else int(self.cfg["confirm_readings"])
        if self.candidate_count >= need and now - self.phase_t >= self.cfg["min_dwell_s"]:
            self._enter(wanted, now)

    def _instruction(self, now):
        """The phase's instruction; alternatives are tried in turn while the phase makes no progress."""
        base = self.cfg["instructions"][self.phase]
        alts = self.cfg["alternatives"].get(self.phase) or []
        if not alts or (self.phase == "pour" and self.tilt_seen):
            return base
        step = int((now - self.phase_t) // float(self.cfg["alternative_after_s"]))
        choice = step % (len(alts) + 1)
        if choice and choice != self._alt_logged:
            self._events.append({"event": "alternative", "phase": self.phase, "instruction": alts[choice - 1]})
        self._alt_logged = choice
        return base if choice == 0 else alts[choice - 1]


def build_planner(config_path=None, interval_s=1.5, sync=False, context="", props="thermos"):
    if props not in PROPS:
        raise ValueError(f"props must be one of {sorted(PROPS)}")
    reader = ThermosReader.from_env(cameras=("front", "left_wrist", "right_wrist"), image_max_side=512)
    reader.system = make_prompt(PROPS[props])
    executor = None if sync else ThreadPoolExecutor(max_workers=1)
    return ThermosPlanner(reader, load_config(config_path, props), executor=executor, interval_s=interval_s,
                          context=context or PROPS[props]["context"])

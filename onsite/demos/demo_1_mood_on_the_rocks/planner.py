"""Vision-driven planner for Demo 1 (Mood on the Rocks).

The vision agent is not a yes/no gate here. Every ~2 s it reads the SCENE STATE (where the can, cup and
spoon are, who holds what, whether the can is tilted over the cup). A deterministic table turns that
state plus the task progress into the next instruction for Wall-X, including recoveries (the spoon is in
a gripper while the can is still to do, the cup is tipped over, the can was dropped).

Wall-X is still the only thing that moves the arms: this class only chooses the instruction text.

Robot readings (gripper, wrist roll) add fast, vision-independent facts: a pour counts only when the wrist
tilted AND came back upright AND the latest scene says the CAN (not the spoon) was in the gripper.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from demos.cups.verifier import Verifier, extract_json, _ms

STATE_SYSTEM = """You read the state of a robot tabletop scene from camera images.
The "front" camera is fixed and faces the robot; the robot's RIGHT arm is on the right side of the front image.
The "right_wrist" camera is mounted on the right gripper and shows what that gripper holds.
Objects: a metal drink can (green and blue, it may be empty), a red plastic cup, a spoon. These are the ONLY three
objects in the scene: never report any other object (there is no white cup; a white or silver part is the can or the spoon).
Report only what is visible right now. If you cannot tell, use "unknown". Never guess.
Reply with JSON only, exactly these keys:
{"can": "on_table|held_right|held_left|in_cup|fallen|unknown",
 "cup": "upright|tipped|held|unknown",
 "spoon": "on_table|held_right|held_left|in_cup|unknown",
 "pouring": true or false,
 "reason": "<one short sentence>"}
"pouring" is true only if the can is held tilted sideways or downward with its opening pointing toward the
red cup and close to it (within about one cup width of the rim) or over it."""

STATE_QUESTION = "Report the scene state as JSON."

CAN_VALUES = ("on_table", "held_right", "held_left", "in_cup", "fallen", "unknown")
CUP_VALUES = ("upright", "tipped", "held", "unknown")
SPOON_VALUES = ("on_table", "held_right", "held_left", "in_cup", "unknown")

DEFAULT_INSTRUCTIONS = {
    "pick_can": "Pick up the drink can from the table.",
    "pour": "Pour the drink from the can into the red cup.",
    "place_can": "Place the drink can upright back on the table and release it.",
    "pick_spoon": "Pick up the spoon from the table.",
    "stir": "Put the spoon into the red cup and stir.",
    # Recoveries. UNVERIFIED wording: watch the log to see whether Wall-X follows them.
    "drop_spoon": "Put the spoon back on the table.",
    "fix_cup": "Pick up the red cup and set it upright on the table.",
}
# Tried in turn when the can has been held for a while without a tilt (UNVERIFIED wording).
DEFAULT_POUR_ALTERNATIVES = ["Pour the drink into the red cup.", "Tilt the can over the red cup to pour."]
RECOVERIES = ("drop_spoon", "fix_cup")


def _pick(value, allowed):
    value = str(value or "").strip().lower()
    return value if value in allowed else "unknown"


def salvage_scene(text):
    """Fields from a reply cut off by max_tokens: {"can": "on_table", "cup": "upright", "spoon": ...."""
    import re
    found = {}
    for key in ("can", "cup", "spoon"):
        match = re.search(rf'"{key}"\s*:\s*"([a-z_]+)"', text or "", re.IGNORECASE)
        if match:
            found[key] = match.group(1)
    if len(found) < 3:
        return None
    pouring = re.search(r'"pouring"\s*:\s*(true|false)', text, re.IGNORECASE)
    found["pouring"] = bool(pouring and pouring.group(1).lower() == "true")
    found["reason"] = "[truncated reply]"
    return found


class SceneReader(Verifier):
    """Verifier transport (URL, key, token limit, image downscale) with the scene-state prompt."""

    def read(self, observation, context=""):
        """-> (scene dict or None, latency_ms, error). Never raises."""
        started = time.monotonic()
        if not self.available:
            return None, 0.0, "not_configured"
        try:
            body = self._body(STATE_QUESTION, observation, context)
            body["messages"][0]["content"] = STATE_SYSTEM
            text = self._post(body)
            parsed = extract_json(text)
            if not isinstance(parsed, dict) or "can" not in parsed:
                parsed = salvage_scene(text)
            if not isinstance(parsed, dict) or "can" not in parsed:
                return None, _ms(started), f"unparseable: {text[:80]!r}"
            return ({"can": _pick(parsed.get("can"), CAN_VALUES), "cup": _pick(parsed.get("cup"), CUP_VALUES),
                     "spoon": _pick(parsed.get("spoon"), SPOON_VALUES),
                     "pouring": parsed.get("pouring") is True,
                     "reason": str(parsed.get("reason", ""))[:200]}, _ms(started), "")
        except Exception as error:  # noqa: BLE001 - a read must never take the run down
            return None, _ms(started), type(error).__name__


def load_config(path=None):
    config = {"instructions": dict(DEFAULT_INSTRUCTIONS), "confirm_readings": 2, "min_dwell_s": 3.0,
              "recovery_max_s": 20.0, "recovery_max_count": 2, "tilt_deg": 30.0, "upright_deg": 15.0,
              "hold_gripper_min": 0.15, "hold_gripper_max": 1.2, "hold_min_z": 0.06,
              "scene_max_age_s": 6.0, "pour_alternatives": list(DEFAULT_POUR_ALTERNATIVES), "pour_alt_after_s": 12.0}
    if path:
        raw = json.loads(Path(path).read_text())
        unknown = set(raw) - set(config)
        if unknown:
            raise ValueError(f"unknown planner config keys: {sorted(unknown)}")
        instructions = dict(DEFAULT_INSTRUCTIONS)
        instructions.update(raw.pop("instructions", {}))
        config.update(raw)
        config["instructions"] = instructions
    return config


def _holding_from(observation, cfg):
    right = (((observation.get("observation") or {}).get("state") or {}).get("right_ee")) or {}
    pos, grip = right.get("position"), right.get("gripper")
    if not pos or grip is None:
        return False
    return cfg["hold_gripper_min"] <= float(grip) <= cfg["hold_gripper_max"] and float(pos[2]) >= cfg["hold_min_z"]


class MoodPlanner:
    """Same interface the relay expects from a supervisor: decide(), stage, reason, drain_events()."""

    def __init__(self, reader, config=None, executor=None, clock=time.time, interval_s=1.5, context=""):
        self.reader, self.cfg = reader, config or load_config()
        self.executor, self.clock, self.interval_s, self.context = executor, clock, interval_s, context
        self.stage, self.reason = "idle", ""
        self.no_action, self.request_reset_history = False, False
        self.run_serial, self.view_policy = 0, None
        self._events = []
        self._pending = None
        self._reset_run()

    # --------------------------------------------------------------- relay interface
    def decide(self, observation, goal, previous, history):
        if not history:                       # the first request of a connection = a new run
            self._reset_run()
            self.run_serial += 1
            self._events.append({"event": "new_run"})
        now = self.clock()
        self._robot_update(observation)
        self._collect(now)
        self._maybe_read(observation, now)
        self._collect(now)                    # a read that finished at once (inline mode) is used now
        wanted = self._choose()
        self._apply(wanted, now)
        self.stage = self.phase
        scene = self.scene or {}
        self.reason = (f"phase {self.phase} | poured {int(self.poured)} placed {int(self.placed)} | "
                       f"can {scene.get('can', '?')} spoon {scene.get('spoon', '?')} cup {scene.get('cup', '?')}")
        return self._instruction(now)

    def _instruction(self, now):
        """The phase's instruction. In `pour`, with no tilt yet, other phrasings are tried every
        `pour_alt_after_s` seconds and the original comes back after the last one."""
        base = self.cfg["instructions"][self.phase]
        alts = self.cfg["pour_alternatives"]
        if self.phase != "pour" or self.tilt_seen or not alts:
            return base
        step = int((now - self.phase_t) // float(self.cfg["pour_alt_after_s"]))
        choice = step % (len(alts) + 1)
        if choice and choice != getattr(self, "_alt_logged", 0):
            self._events.append({"event": "pour_alternative", "instruction": alts[choice - 1]})
        self._alt_logged = choice
        return base if choice == 0 else alts[choice - 1]

    def drain_events(self):
        events, self._events = self._events, []
        return events

    def note_reply(self, notes):
        return None

    def reset(self):
        self._reset_run()

    # ------------------------------------------------------------------- state
    def _reset_run(self):
        self.phase, self.phase_t = "pick_can", self.clock()
        self._holding = False
        self.poured = self.placed = False
        self.scene, self.scene_t, self.scene_seq = None, 0.0, 0
        self.candidate, self.candidate_count, self.candidate_seq = None, 0, 0
        self.tilt_seen, self.upright_streak, self.tilt_scene = False, 0, None
        self.recovery_count, self.recovery_since = {}, None
        self.placed_streak = 0
        self.last_submit = -1e9
        if self._pending is not None:
            self._pending["future"].cancel()
        self._pending = None

    def _robot_update(self, observation):
        self._holding = _holding_from(observation, self.cfg)
        right = (((observation.get("observation") or {}).get("state") or {}).get("right_ee")) or {}
        rpy, grip = right.get("rotation_rpy"), right.get("gripper")
        if rpy is None or grip is None or len(rpy) < 3 or self.poured:
            return
        roll = abs(math.degrees(float(rpy[0])))
        if self.phase != "pour":
            self.tilt_seen, self.upright_streak = False, 0
            return
        if not self.tilt_seen:
            if roll >= self.cfg["tilt_deg"]:
                self.tilt_seen = True
                self.tilt_scene = dict(self.scene) if self.scene else None
                self._events.append({"event": "tilt_seen", "roll_deg": round(roll, 1),
                                     "scene_can": (self.scene or {}).get("can")})
            return
        self.upright_streak = self.upright_streak + 1 if roll <= self.cfg["upright_deg"] else 0
        if self.upright_streak >= 2:
            scene = self.scene or self.tilt_scene or {}
            can_held = scene.get("can") in ("held_right", "held_left")
            spoon_held = scene.get("spoon") in ("held_right", "held_left")
            if can_held and not spoon_held:
                self.poured = True
                self._events.append({"event": "poured", "via": "tilt_cycle"})
            else:
                self._events.append({"event": "tilt_ignored", "can": scene.get("can"), "spoon": scene.get("spoon")})
                self.tilt_seen, self.upright_streak = False, 0

    # ------------------------------------------------------------------ vision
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

    # ---------------------------------------------------------------- decisions
    def _fresh_scene(self):
        if self.scene is None or self.clock() - self.scene_t > self.cfg["scene_max_age_s"]:
            return None
        return self.scene

    def _choose(self):
        """The nominal or recovery phase this scene calls for (None = keep the current phase)."""
        scene = self._fresh_scene()
        if scene is None:
            return None
        can, cup, spoon = scene["can"], scene["cup"], scene["spoon"]
        can_held = can in ("held_right", "held_left")
        spoon_held = spoon in ("held_right", "held_left")
        if self.phase == "fix_cup" and cup in ("tipped", "held") and self._recovery_ok("fix_cup"):
            return "fix_cup"                       # finish the recovery: the cup is being picked up
        if cup == "tipped" and self._recovery_ok("fix_cup"):
            return "fix_cup"
        if not self.placed:
            if spoon_held and self._recovery_ok("drop_spoon"):
                return "drop_spoon"
            if not self.poured:
                if can_held:
                    return "pour"
                return None if can == "unknown" else "pick_can"   # "unknown" is no information
            # poured: put the can back
            if can_held:
                return "place_can"
            if can == "on_table":
                self.placed_streak += 1
                if self.placed_streak >= 2:
                    self.placed = True
                    self._events.append({"event": "placed"})
                    return "pick_spoon"
                return "place_can"
            return "pick_can" if can in ("fallen", "in_cup") else None
        self.placed_streak = 0
        if spoon in ("in_cup", "held_right", "held_left"):
            return "stir"
        return "pick_spoon" if spoon in ("on_table", "unknown") else None

    def _recovery_ok(self, name):
        """Recoveries are limited (a count per run) and time-boxed so a failed one cannot loop forever."""
        if self.phase == name:
            return self.clock() - (self.recovery_since or self.clock()) < self.cfg["recovery_max_s"]
        return self.recovery_count.get(name, 0) < self.cfg["recovery_max_count"]

    def _apply(self, wanted, now):
        if self.poured and self.phase == "pour" and not self.placed:
            wanted = wanted or "place_can"
        if wanted is None or wanted == self.phase:
            self.candidate, self.candidate_count = None, 0
            return
        if self.phase == "stir":                   # the last phase is sticky: never leave it
            return
        if self.phase == "pour" and wanted == "pick_can" and self._holding:
            self.candidate, self.candidate_count = None, 0
            return                                 # the gripper still holds something: a misread, not a drop
        # Hysteresis: the same wish on consecutive readings (one reading when the robot confirms it).
        if wanted == self.candidate:
            if self.scene_seq != self.candidate_seq:
                self.candidate_count += 1
                self.candidate_seq = self.scene_seq
        else:
            self.candidate, self.candidate_count, self.candidate_seq = wanted, 1, self.scene_seq
        need = 1 if self._robot_confirms(wanted) else int(self.cfg["confirm_readings"])
        if self.candidate_count < need or now - self.phase_t < self.cfg["min_dwell_s"]:
            return
        self._events.append({"event": "phase", "from": self.phase, "to": wanted,
                             "scene": {k: (self.scene or {}).get(k) for k in ("can", "cup", "spoon")}})
        if wanted in RECOVERIES:
            self.recovery_count[wanted] = self.recovery_count.get(wanted, 0) + 1
            self.recovery_since = now
        self.phase, self.phase_t = wanted, now
        self.candidate, self.candidate_count = None, 0

    def _robot_confirms(self, wanted):
        """The gripper says the same thing as the vision agent (so one reading is enough)."""
        return bool(wanted == "pour" and self._holding)


def build_planner(config_path=None, interval_s=1.5, sync=False, context=""):
    reader = SceneReader.from_env(cameras=("front", "right_wrist"), image_max_side=512)
    executor = None if sync else ThreadPoolExecutor(max_workers=1)
    return MoodPlanner(reader, load_config(config_path), executor=executor, interval_s=interval_s, context=context)

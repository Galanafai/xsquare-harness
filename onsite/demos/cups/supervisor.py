"""The stage supervisor: a fixed list of steps with a strict done check.

It plugs into the relay as its "agent" (``decide`` returns the instruction for the
current request). Wall-X still decides how to move; this decides which short
instruction it hears and when a step counts as done.

Rules:

* Advance only after ``confirmations`` consecutive "yes" answers from the vision
  check. "unsure" never counts, and by default it also breaks the streak: a blocked
  or failed look is not evidence (``unsure_resets=False`` keeps the streak instead).
* A "yes" only counts once the attempt has run for ``min_seconds`` (a question that
  is already true at the start must not finish the step), and a step marked
  ``requires_previous_done`` cannot finish by vision when the step before it was
  skipped.
* Budgets are WALL CLOCK seconds per attempt (``budget_seconds``). Wall-X answers in
  tens of milliseconds on the local endpoint, so counting requests ran a step out
  in a few seconds. When the time is up the next phrasing is tried (retry); when
  retries run out the step is given up and the NEXT step starts.
* The vision check never blocks a request. With an ``executor`` it runs in the
  background and its result is used on a later request (a check takes about a second,
  Wall-X about 65 ms). Without one it runs inline (tests).
* Progress is saved after every change, keyed by the goal text, and resumed after a
  reconnect. It is NOT resumed when the client says the session is a fresh run
  (``reset_history: true`` on its first request), and a saved run older than
  ``resume_window_s`` is a fresh attempt too (the cups have been reset by then).
* A step may carry a fallback (``precondition_question``): every few checks the vision
  check asks it instead of the step's own question, and enough "no" answers in a row send
  the run back to an earlier step (bounded by ``max_loops``). This stops a later step from
  running on after the cup was dropped.
* If the vision check is missing or failing, nothing advances by vision and the
  schedule degrades to the time budgets alone (open loop).
* After the last step ``no_action`` is set when ``final_mode="error"``: the relay
  then answers with an error reply instead of asking Wall-X for more motion (the
  harness never sends its own arm values, and "Stay still" does not keep Wall-X
  still). ``final_mode="instruction"`` sends ``final_instruction`` instead.
* ``decide`` never raises, so it can never close the robot connection.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
from concurrent.futures import Future
from pathlib import Path

from demos.cups.cv_tracker import CyberMagicCV
from demos.cups.steps import StepPlan
from demos.cups.verifier import Verdict


def goal_key(goal):
    return " ".join(str(goal).split()).casefold()


class StageSupervisor:
    def __init__(self, plan, verifier, progress_path=None, verify_every=1,
                 resume_window_s=180.0, unsure_resets=True,
                 final_instruction="Stay still. Do not move.", clock=time.time,
                 executor=None, verify_interval_s=0.0, final_mode="error",
                 director=None, director_executor=None, director_interval_s=6.0,
                 gate=None, gate_every=5, gate_cooldown_s=2.5, hard_limit_s=None):
        if not isinstance(plan, StepPlan) or not plan.steps:
            raise ValueError("a StepPlan with at least one step is required")
        if verify_every < 1 or verify_interval_s < 0:
            raise ValueError("verify_every must be at least 1 and verify_interval_s not negative")
        if final_mode not in ("error", "instruction"):
            raise ValueError("final_mode must be 'error' or 'instruction'")
        self.plan, self.verifier = plan, verifier
        self.verify_every, self.resume_window_s = verify_every, resume_window_s
        self.unsure_resets, self.final_instruction = unsure_resets, final_instruction
        self.clock = clock
        self.executor, self.verify_interval_s, self.final_mode = executor, verify_interval_s, final_mode
        self.director = director
        self.director_executor = director_executor
        self.director_interval_s = director_interval_s
        self.gate = gate
        self.gate_every = max(1, int(gate_every))
        self.gate_cooldown_s = max(0.0, float(gate_cooldown_s))
        self.hard_limit_s = float(hard_limit_s) if hard_limit_s else None
        self.no_action = False   # read by the relay: answer with an error reply, ask nobody
        self.request_reset_history = False  # read by the relay: set reset_history=True on next outbound frame
        self._pending = None     # the background vision check in flight, if any
        self._pending_dir = None  # background director call in flight, if any
        self._last_submit = float("-inf")
        self._last_director = float("-inf")
        self._last_gate = float("-inf")
        self._prev_dx = None
        self._prev_left = None
        self._start_images = None  # frame-0 front image for start-vs-current completion checks
        self._cv = CyberMagicCV()
        self._last_cv = None
        self.progress_path = Path(progress_path) if progress_path else None
        self.runs = self._load()
        self._from_disk = set(self.runs)  # runs not yet used by this process
        self.stage, self.reason = "start", ""
        self.view_policy = None  # read by the relay hook: the current step's keep/target/arm
        self._events = []

    # ----------------------------------------------------------- relay agent API
    def decide(self, observation, goal, previous, history):
        try:
            if self._starts_new_run(observation, history):
                self.reset(goal)
                self._events.append({"event": "new_run", "reason": "client sent reset_history"})
            return self._decide(observation, goal)
        except Exception as error:  # noqa: BLE001 - never close the robot because of us
            self._events.append({"event": "supervisor_error", "error": type(error).__name__})
            return previous or self.plan.steps[0].instructions[0]

    @staticmethod
    def _starts_new_run(observation, history):
        """True for the first request of a session that the client marks as a fresh run.

        The robot client sends ``reset_history: true`` on the first request of every
        evaluation run. A rerun (stop, home, start again) therefore starts at step one
        even inside the resume window; only a session that does NOT say it is fresh is
        treated as a reconnect and resumed. (Found on the station: reruns inside the
        window inherited the previous run's progress and could start mid-way.)
        """
        return (isinstance(observation, dict) and observation.get("reset_history") is True
                and len(history) == 0)

    def drain_events(self):
        events, self._events = self._events, []
        return events

    def reset(self, goal=None):
        """Forget progress for one goal (or all). Use between practice runs."""
        self.no_action = False
        self.request_reset_history = False
        self._start_images = None
        self._cv.reset()
        self._last_cv = None
        self._last_gate = float("-inf")
        self._prev_dx = None
        self._prev_left = None
        self._cancel_check()
        self._cancel_director()
        if goal is None:
            self.runs.clear()
        else:
            self.runs.pop(goal_key(goal), None)
        self._save()

    # ----------------------------------------------------------------- the logic
    def _decide(self, observation, goal):
        run = self._run_for(goal)
        steps = self.plan.steps
        if run["status"] in ("done", "failed"):
            return self._finished(run)
        step = steps[run["step"]]
        if self.hard_limit_s and self.clock() - run["started_at"] >= self.hard_limit_s:
            # Total time limit for the whole run: stop asking Wall-X for motion (error reply from the relay).
            self._fail(run, step, "time_limit")
            return self._finished(run)
        run["requests"] += 1
        now = self.clock()
        if self._start_images is None:
            imgs = (observation.get("observation") or {}).get("images") or {}
            if "front" in imgs:
                self._start_images = {"front": imgs["front"]}
        self._update_cv(run, step, observation)

        use_sync_gate = self.gate is not None and self.gate.available
        if not use_sync_gate:
            if run["requests"] % self.verify_every == 0:
                self._start_check(run, step, observation, now)
            self._collect(run, step, observation, now)
            if run["status"] == "failed":
                return self._finished(run)
            if run["step"] != steps.index(step):          # a fallback sent us to an earlier step
                step, now = steps[run["step"]], self.clock()
                run["requests"] = 1
        if self._check_state_lost(run, step, observation, now):
            step, now = steps[run["step"]], self.clock()
            run["requests"] = 1
        cv_done = self._check_cv_done(run, step, now)
        state_done = self._check_state_done(run, step, observation, now)
        state_done = self._vision_confirmed(run, step, state_done, now)
        gate_done = False
        if use_sync_gate:
            gate_outcome = self._maybe_sync_gate(run, step, observation, now, cv_done, state_done)
            if gate_outcome == "loop_back":
                step, now = steps[run["step"]], self.clock()
                run["requests"] = 1
                cv_done = state_done = False
            elif gate_outcome == "done":
                gate_done = True
        vision_alone_ok = not (step.state_done and step.state_done.get("vision_confirm"))
        if (gate_done or (cv_done and not use_sync_gate) or state_done
                or (vision_alone_ok and run["streak"] >= step.confirmations)):
            via = ("sync_gate" if gate_done else ("cv" if cv_done else ("state" if state_done else "vision")))
            self._event("step_done", step.id, run, via=via)
            if step.reset_history_on_advance:
                self.request_reset_history = True
                self._event("reset_history_requested", step.id, run)
            if self._advance(run, "done"):
                return self._finished(run)
            step, now = steps[run["step"]], self.clock()
            run["requests"] = 1

        if self._out_of_budget(run, step, now):
            run["attempt"] += 1
            run["requests"], run["streak"], run["t0"] = 1, 0, now
            run["state_streak"], run["state_min_z"] = 0, None
            run["lost_streak"], run["idle_since"] = 0, None
            run["cv_done_streak"], run["cv_aligned_latched"] = 0, False
            run["override_instruction"] = None
            run["gate_override"] = None
            run["gate_hold_left"] = 0
            run["last_gate_req"] = 0
            if step.idle_reset_seconds > 0:
                self.request_reset_history = True
            self._cancel_check()
            self._cancel_director()
            self._event("retry", step.id, run, attempt=run["attempt"])
            if run["attempt"] > step.max_retries:
                if step.on_timeout == "stop":
                    self._fail(run, step, "step_timeout")
                    return self._finished(run)
                self._event("step_skipped", step.id, run)
                if self._advance(run, "skipped"):
                    return self._finished(run)
                step = steps[run["step"]]
                run["requests"] = 1

        self._check_idle_reset(run, step, observation, now)
        base_instruction = step.instructions[run["attempt"] % len(step.instructions)]
        if step.cv_align_instruction and self._last_cv and self._last_cv.get("aligned_over_ball"):
            if not run.get("cv_aligned_latched"):
                run["cv_aligned_latched"] = True
                self._events.append({
                    "event": "cv_aligned_trigger", "step": step.id,
                    "dx": self._last_cv.get("dx"), "dy": self._last_cv.get("dy"),
                    "instruction": step.cv_align_instruction,
                })
        if use_sync_gate and run.get("gate_hold_left", 0) > 0 and run.get("gate_override"):
            instruction = run["gate_override"]
            run["gate_hold_left"] -= 1
        elif step.cv_align_instruction and run.get("cv_aligned_latched"):
            instruction = step.cv_align_instruction
        elif use_sync_gate:
            instruction = base_instruction
        else:
            instruction = self._maybe_direct(run, step, observation, now, base_instruction)
        self.stage = step.id
        elapsed = self.clock() - run["t0"]
        self.reason = (f"step {run['step'] + 1}/{len(steps)} attempt {run['attempt'] + 1} "
                       f"{elapsed:.0f}/{step.budget_seconds:.0f}s yes {run['streak']}")
        self.view_policy = {"step": step.id, "keep": step.keep, "target": step.target,
                            "arm": step.arm}
        self._save()
        return instruction

    @staticmethod
    def _out_of_budget(run, step, now):
        if step.budget_requests and run["requests"] > step.budget_requests:
            return True
        return now - run["t0"] > step.budget_seconds

    # ------------------------------------------------------------- vision check
    def _start_check(self, run, step, observation, now):
        """Begin one vision check unless one is already running or it is too soon."""
        if self._pending is not None or now - self._last_submit < self.verify_interval_s:
            return
        images = observation["observation"]["images"]
        cameras = getattr(self.verifier, "cameras", None) or tuple(images)
        # Copy what the check needs: the relay may edit the observation after this call.
        snapshot = {"observation": {"images": {c: images[c] for c in cameras if c in images}}}
        run["checks"] = run.get("checks", 0) + 1
        kind = "pre" if (step.precondition_question
                         and run["checks"] % step.precondition_every == 0) else "main"
        question = step.precondition_question if kind == "pre" else step.question
        context = self.plan.context
        ref_imgs = (dict(self._start_images)
                    if (kind == "main" and step.use_start_reference and self._start_images)
                    else None)
        self._last_submit = now
        if self.executor is None:  # inline (tests): a finished future
            future = Future()
            future.set_result(self._safe_check(question, snapshot, context, ref_imgs))
        else:
            future = self.executor.submit(self._safe_check, question, snapshot, context, ref_imgs)
        self._pending = {"future": future, "step": step.id, "attempt": run["attempt"],
                         "key": goal_key(run["goal"]), "kind": kind}

    def _safe_check(self, question, snapshot, context, reference_images=None):
        try:
            if reference_images:
                return self.verifier.check(question, snapshot, context, reference_images=reference_images)
            return self.verifier.check(question, snapshot, context)
        except Exception as error:  # noqa: BLE001 - a check must never take the run down
            return Verdict("unsure", "check failed", 0.0, error=type(error).__name__)

    def _cancel_check(self):
        """Forget a check that belongs to an attempt that just ended."""
        if self._pending is not None:
            self._pending["future"].cancel()
            self._pending = None

    def _cancel_director(self):
        if self._pending_dir is not None:
            self._pending_dir["future"].cancel()
            self._pending_dir = None

    def _collect(self, run, step, observation, now):
        """Use the finished vision check, if there is one, for the current attempt."""
        pending = self._pending
        if pending is None or not pending["future"].done():
            return
        self._pending = None
        verdict = pending["future"].result()
        if (pending["step"], pending["attempt"]) != (step.id, run["attempt"]):
            self._events.append({"event": "stale_check_discarded", "step": pending["step"]})
            return
        if pending["kind"] == "pre":
            self._collect_precondition(run, step, verdict)
            return
        counted, note = verdict.answer == "yes", ""
        if counted and now - run["t0"] < step.min_seconds:
            counted, note = False, "too_early"
        if counted and step.requires_previous_done and self._previous_skipped(run):
            counted, note = False, "previous_step_skipped"
        if counted and step.state_done and not step.state_done.get("mode"):
            rule = step.state_done
            arm = rule.get("arm", "right_ee")
            ee = ((observation.get("observation") or {}).get("state") or {}).get(arm) or {}
            grip = ee.get("gripper")
            if grip is not None:
                g_min = float(rule.get("gripper_min", 0.30))
                g_max = float(rule.get("gripper_max", 0.62))
                if not (g_min <= float(grip) <= g_max):
                    counted, note = False, f"gripper_out_of_range:{float(grip):.2f}"
            min_cv_lift = float(rule.get("min_cv_lift", 0.0))
            if counted and min_cv_lift > 0.0 and self._last_cv is not None:
                cv_lift = self._last_cv.get("cup_lift")
                if cv_lift is not None and cv_lift < min_cv_lift:
                    counted, note = False, f"cv_lift_low:{cv_lift:.3f}"
        if counted:
            run["streak"] += 1
            seen = run.setdefault("yes_seen", {})
            seen[f"{step.id}@{run['t0']}"] = seen.get(f"{step.id}@{run['t0']}", 0) + 1
        elif note.startswith(("gripper_out_of_range", "cv_lift_low")):
            run["streak"] = 0
        elif verdict.answer == "no" or (verdict.answer == "unsure" and self.unsure_resets):
            run["streak"] = 0
        run["last_answer"] = (verdict.answer, now)
        self._events.append({"event": "verify", "step": step.id, "answer": verdict.answer,
                             "reason": verdict.reason, "error": verdict.error,
                             "latency_ms": verdict.latency_ms, "streak": run["streak"],
                             **({"ignored": note} if note else {})})

    def _collect_precondition(self, run, step, verdict):
        """Count "no" answers to the fallback question; loop back after enough in a row."""
        if verdict.answer == "yes":
            run["pre_fails"] = 0
        elif verdict.answer == "no":
            run["pre_fails"] = run.get("pre_fails", 0) + 1
        elif step.precondition_action == "stop":
            run["pre_fails"] = 0  # require consecutive explicit evidence of loss
        loops = run.setdefault("loops", {})
        self._events.append({"event": "precondition", "step": step.id, "answer": verdict.answer,
                             "reason": verdict.reason, "fails": run.get("pre_fails", 0),
                             "latency_ms": verdict.latency_ms, "error": verdict.error})
        if step.precondition_action == "stop":
            if run.get("pre_fails", 0) >= step.precondition_fails:
                self._fail(run, step, "precondition_failed")
            return
        if run.get("pre_fails", 0) < step.precondition_fails or loops.get(step.id, 0) >= step.max_loops:
            return
        ids = [s.id for s in self.plan.steps]
        loops[step.id] = loops.get(step.id, 0) + 1
        run["log"].append({"step": step.id, "result": "loop_back", "t": self.clock()})
        self._events.append({"event": "loop_back", "step": step.id, "goto": step.precondition_goto,
                             "loops": loops[step.id]})
        run["step"] = ids.index(step.precondition_goto)
        run["attempt"] = run["requests"] = run["streak"] = run["pre_fails"] = run["checks"] = 0
        run["t0"] = self.clock()
        self._cancel_check()

    def _check_state_done(self, run, step, observation, now):
        """Optional 0ms proprioceptive completion check (e.g. cup grasped & lifted)."""
        rule = step.state_done
        if not rule:
            return False
        if step.requires_previous_done and self._previous_skipped(run):
            return False
        if rule.get("arm") == "either":
            # Whichever arm Wall-X picks: each arm gets its own state (streak, lowest height).
            subs = run.setdefault("either_runs", {})
            hits = []
            for side in ("left_ee", "right_ee"):
                sub = subs.setdefault(f"{step.id}@{run['t0']}@{side}", {"t0": run["t0"]})
                sub_step = dataclasses.replace(step, state_done={**rule, "arm": side})
                hits.append(self._check_state_done(sub, sub_step, observation, now))
            return any(hits)
        arm = rule.get("arm", "right_ee")
        ee = ((observation.get("observation") or {}).get("state") or {}).get(arm) or {}
        pos = ee.get("position")
        grip = ee.get("gripper")
        if not pos or len(pos) < 3 or grip is None:
            return False
        z, g = float(pos[2]), float(grip)
        if rule.get("mode") in ("tilt_then_upright", "release"):
            return self._check_phase_done(run, step, rule, ee, g, now)
        g_min = float(rule.get("gripper_min", 0.30))
        g_max = float(rule.get("gripper_max", 0.62))
        if not (g_min <= g <= g_max):
            run["state_streak"] = 0
            run["state_min_z"] = None
            return False
        prev_min = run.get("state_min_z")
        min_z = z if prev_min is None else min(float(prev_min), z)
        run["state_min_z"] = min_z
        lift_z = z - min_z
        needed_lift = float(rule.get("min_lift_z", 0.025))
        needed_abs_z = float(rule.get("min_z", 0.055))
        min_cv_lift = float(rule.get("min_cv_lift", 0.0))
        cv_ok = True
        if min_cv_lift > 0.0 and self._last_cv is not None:
            cv_lift = self._last_cv.get("cup_lift")
            cv_ok = cv_lift is not None and cv_lift >= min_cv_lift
        if now - run["t0"] >= step.min_seconds and lift_z >= needed_lift and z >= needed_abs_z and cv_ok:
            run["state_streak"] = run.get("state_streak", 0) + 1
            self._events.append({
                "event": "state_verify", "step": step.id, "arm": arm,
                "z": round(z, 4), "min_z": round(min_z, 4), "lift_z": round(lift_z, 4),
                "gripper": round(g, 4), "streak": run["state_streak"],
            })
            return run["state_streak"] >= int(rule.get("confirmations", 2))
        run["state_streak"] = 0
        return False

    def _vision_confirmed(self, run, step, state_done, now):
        """Rule key ``vision_confirm`` {grace_seconds, max_repours}: the robot-state rule fires first,
        then the vision check must say yes. A "no" after the state rule fired re-opens the step (at most
        ``max_repours`` times, e.g. pour again); no answer within ``grace_seconds`` advances anyway."""
        rule = step.state_done
        vc = rule.get("vision_confirm") if rule else None
        if not vc:
            return state_done
        key = f"{step.id}@{run['t0']}"
        latch = run.setdefault("vc_latch", {})
        if state_done and key not in latch:
            latch[key] = now
            self._events.append({"event": "state_fired_awaiting_vision", "step": step.id})
        if key not in latch:
            return False
        need = int(vc.get("evidence_yes", 0))
        if need:
            # Evidence mode: any ``need`` "yes" answers during this attempt count, even if later answers
            # say no (a pour is over before the slow vision check can look at the tilted can).
            if run.get("yes_seen", {}).get(key, 0) >= need:
                return True
            if now - latch[key] < float(vc.get("grace_seconds", 8.0)):
                return False
            repours = run.setdefault("repours", {})
            if repours.get(step.id, 0) < int(vc.get("max_repours", 1)):
                del latch[key]
                run.get("sd_flags", {}).pop(key, None)
                repours[step.id] = repours.get(step.id, 0) + 1
                self._events.append({"event": "repour", "step": step.id, "count": repours[step.id]})
                return False
            return True
        if run["streak"] >= step.confirmations:
            return True
        answer = run.get("last_answer")
        repours = run.setdefault("repours", {})
        if (answer and answer[0] == "no" and answer[1] > latch[key]
                and repours.get(step.id, 0) < int(vc.get("max_repours", 1))):
            del latch[key]
            run.get("sd_flags", {}).pop(key, None)
            repours[step.id] = repours.get(step.id, 0) + 1
            run["streak"] = 0
            self._events.append({"event": "repour", "step": step.id, "count": repours[step.id]})
            return False
        return now - latch[key] >= float(vc.get("grace_seconds", 8.0))

    def _check_phase_done(self, run, step, rule, ee, g, now):
        """State rules that need a phase: a pour is over when the wrist tilted AND came back upright;
        a place is over when the gripper held something AND then opened. Robot state only."""
        flags = run.setdefault("sd_flags", {}).setdefault(f"{step.id}@{run['t0']}",
                                                           {"seen": False, "streak": 0})
        if now - run["t0"] < step.min_seconds:
            return False
        mode = rule["mode"]
        if mode == "tilt_then_upright":
            rpy = ee.get("rotation_rpy")
            if rpy is None or len(rpy) < 3:
                return False
            axis = {"roll": 0, "pitch": 1}[rule.get("axis", "roll")]
            angle = abs(math.degrees(float(rpy[axis])))
            if not flags["seen"]:
                if angle >= float(rule.get("tilt_deg", 30.0)):
                    flags["seen"] = True
                    self._events.append({"event": "tilt_seen", "step": step.id, "angle_deg": round(angle, 1)})
                return False
            holding_ok = g >= float(rule.get("holding_min", 0.0))
            flags["streak"] = flags["streak"] + 1 if (angle <= float(rule.get("upright_deg", 15.0)) and holding_ok) else 0
        else:  # release
            if not flags["seen"]:
                if g >= float(rule.get("holding_min", 0.18)):
                    flags["seen"] = True
                return False
            flags["streak"] = flags["streak"] + 1 if g <= float(rule.get("open_below", 0.08)) else 0
        done = flags["streak"] >= int(rule.get("confirmations", 2))
        if flags["streak"]:
            self._events.append({"event": "state_verify", "step": step.id, "mode": mode,
                                 "streak": flags["streak"], "gripper": round(g, 3)})
        return done

    def _update_cv(self, run, step, observation):
        """Run <4ms HSV cup+ball tracking on front camera when any CV feature is active."""
        uses_cv = (step.cv_done or bool(step.cv_align_instruction)
                   or float((step.state_done or {}).get("min_cv_lift", 0.0)) > 0.0)
        if not uses_cv:
            self._last_cv = None
            return
        front = ((observation.get("observation") or {}).get("images") or {}).get("front")
        if front is None:
            self._last_cv = None
            return
        right_ee = ((observation.get("observation") or {}).get("state") or {}).get("right_ee")
        try:
            self._last_cv = self._cv.update(front, right_ee)
            self._events.append({
                "event": "cv_track", "step": step.id,
                "dx": self._last_cv["dx"], "dy": self._last_cv["dy"],
                "lift": self._last_cv["cup_lift"], "ball_ratio": self._last_cv["ball_ratio"],
                "aligned": self._last_cv["aligned_over_ball"],
                "covered": self._last_cv["covered_done"],
            })
        except Exception as error:  # noqa: BLE001 - CV must never break the relay
            self._last_cv = None
            self._events.append({"event": "cv_error", "step": step.id, "error": type(error).__name__})

    def _check_cv_done(self, run, step, now):
        if not step.cv_done or self._last_cv is None:
            return False
        if now - run["t0"] < step.min_seconds:
            return False
        if self._last_cv.get("covered_done"):
            run["cv_done_streak"] = run.get("cv_done_streak", 0) + 1
            return run["cv_done_streak"] >= 2
        run["cv_done_streak"] = 0
        return False

    def _check_state_lost(self, run, step, observation, now):
        """0ms mid-air drop/handover detector: loop back to an earlier step immediately."""
        rule = step.state_lost
        if not rule or now - run["t0"] < float(rule.get("min_seconds", 4.0)) or run.get("streak", 0) > 0:
            run["lost_streak"] = 0
            return False
        arm = rule.get("arm", "right_ee")
        ee = ((observation.get("observation") or {}).get("state") or {}).get(arm) or {}
        pos, grip = ee.get("position"), ee.get("gripper")
        if not pos or len(pos) < 3 or grip is None:
            return False
        z, g = float(pos[2]), float(grip)
        ball_visible = (
            self._last_cv is not None
            and self._last_cv.get("ball_ratio") is not None
            and float(self._last_cv["ball_ratio"]) >= 0.50
        )
        lost = g < float(rule.get("gripper_below", 0.12)) and (
            z > float(rule.get("min_z", 0.10)) or ball_visible
        )
        if not lost:
            run["lost_streak"] = 0
            return False
        run["lost_streak"] = run.get("lost_streak", 0) + 1
        if run["lost_streak"] < int(rule.get("confirmations", 3)):
            return False
        loops = run.setdefault("loops", {})
        if loops.get(step.id, 0) >= step.max_loops:
            return False
        goto = rule.get("goto", "grasp")
        ids = [s.id for s in self.plan.steps]
        if goto not in ids[:run["step"]]:
            return False
        loops[step.id] = loops.get(step.id, 0) + 1
        run["log"].append({"step": step.id, "result": "state_lost_loop_back", "t": now})
        self._events.append({"event": "state_lost_loop_back", "step": step.id, "goto": goto,
                             "z": round(z, 4), "gripper": round(g, 4), "loops": loops[step.id]})
        run["step"] = ids.index(goto)
        run["attempt"] = run["requests"] = run["streak"] = run["pre_fails"] = run["checks"] = 0
        run["state_streak"] = run["lost_streak"] = 0
        run["state_min_z"] = run["idle_since"] = run["override_instruction"] = None
        run["gate_override"] = None
        run["gate_hold_left"] = run["last_gate_req"] = 0
        self._prev_dx = None
        run["t0"] = now
        self.request_reset_history = True
        self._cancel_check()
        self._cancel_director()
        return True

    def _check_idle_reset(self, run, step, observation, now):
        """Wake up Wall-X with reset_history=True if right arm sits idle near home."""
        if step.idle_reset_seconds <= 0:
            return
        ee = ((observation.get("observation") or {}).get("state") or {}).get("right_ee") or {}
        pos, grip = ee.get("position"), ee.get("gripper")
        if not pos or len(pos) < 3 or grip is None:
            return
        if float(pos[0]) < 0.03 and float(grip) < 0.05:
            idle_since = run.get("idle_since")
            if idle_since is None:
                run["idle_since"] = now
                return
            last_reset = run.get("last_idle_reset", float("-inf"))
            if now - idle_since >= step.idle_reset_seconds and now - last_reset >= step.idle_reset_seconds:
                self.request_reset_history = True
                run["last_idle_reset"] = now
                run["idle_since"] = now
                self._events.append({"event": "idle_reset_history", "step": step.id,
                                     "idle_s": round(now - idle_since, 1)})
        else:
            run["idle_since"] = None

    def _maybe_direct(self, run, step, observation, now, base_instruction):
        """Async VLM director: refine instruction when a step stalls or left arm intrudes."""
        if not step.adaptive_director or self.director is None or not self.director.available:
            return base_instruction
        if self._pending_dir is not None and self._pending_dir["future"].done():
            pending, self._pending_dir = self._pending_dir, None
            directive = pending["future"].result()
            if (pending["step"], pending["attempt"]) == (step.id, run["attempt"]) and directive.instruction:
                run["override_instruction"] = directive.instruction
                self._events.append({
                    "event": "director_update", "step": step.id,
                    "instruction": directive.instruction, "reason": directive.reason,
                    "latency_ms": directive.latency_ms,
                })
            elif directive.error:
                self._events.append({
                    "event": "director_error", "step": step.id,
                    "error": directive.error, "latency_ms": directive.latency_ms,
                })
        st = (observation.get("observation") or {}).get("state") or {}
        re = st.get("right_ee") or {}
        rg = re.get("gripper")
        if rg is not None and float(rg) < 0.25:
            return base_instruction
        le = st.get("left_ee") or {}
        lp, lg = le.get("position") or [0, 0, 0], float(le.get("gripper") or 0.0)
        left_intruding = lg > 0.15 or float(lp[0]) > 0.16
        min_wait = 4.5 if left_intruding else 6.0
        if (self._pending_dir is None
                and now - run["t0"] >= min_wait
                and now - self._last_director >= self.director_interval_s):
            imgs = (observation.get("observation") or {}).get("images") or {}
            snapshot = {"observation": {"images": {c: imgs[c] for c in self.director.cameras if c in imgs}}}
            hint = ("Left arm is moving toward the cup; refocus the right gripper on a clear immediate move over or down onto the tennis ball."
                    if left_intruding else f"Stage running for {now - run['t0']:.0f}s; give the clearest immediate next move for the right gripper.")
            cur_instr = run.get("override_instruction") or base_instruction
            self._last_director = now
            if self.director_executor is None:
                future = Future()
                future.set_result(self.director.suggest(snapshot, step.id, cur_instr, self.plan.goal, hint))
            else:
                future = self.director_executor.submit(
                    self.director.suggest, snapshot, step.id, cur_instr, self.plan.goal, hint)
            self._pending_dir = {"future": future, "step": step.id, "attempt": run["attempt"]}
        return run.get("override_instruction") or base_instruction

    def _gate_trigger(self, run, step, observation, now, cv_done, state_done):
        """0ms sentinel deciding whether this chunk needs a synchronous VLM checkpoint."""
        if state_done:
            return None  # 0ms state+CV interlock already confirmed grasp
        if cv_done:
            return "cv_done_candidate"
        st = (observation.get("observation") or {}).get("state") or {}
        le = st.get("left_ee") or {}
        lp = le.get("position") or [0, 0, 0]
        lx = float(lp[0]) if len(lp) >= 1 else 0.0
        lg = float(le.get("gripper") or 0.0)
        prev_left = self._prev_left
        self._prev_left = (lx, lg)
        re = st.get("right_ee") or {}
        rg = float(re.get("gripper") or 0.0)

        # Respect active hold window so Wall-X executes override chunks smoothly without spamming reset_history.
        if run.get("gate_hold_left", 0) > 0:
            if self._last_cv is not None:
                self._prev_dx = self._last_cv.get("dx")
            return None

        cooldown_ok = (now - self._last_gate) >= self.gate_cooldown_s

        # 1. Anomaly sentinels (subject to cooldown)
        left_advancing = (
            (prev_left is not None and ((lx > 0.14 and lx - prev_left[0] > 0.012)
                                        or (lg > 0.12 and lg - prev_left[1] > 0.04)))
            or (prev_left is None and (lx > 0.16 or lg > 0.15))
        )
        if cooldown_ok and left_advancing:
            return "left_arm_intruding"
        if self._last_cv is not None:
            dx = self._last_cv.get("dx")
            prev_dx = self._prev_dx
            self._prev_dx = dx
            if cooldown_ok and step.id != "grasp" and dx is not None and rg >= 0.25:
                if dx < -0.08 or (prev_dx is not None and dx - prev_dx > 0.04):
                    return "cv_drifting_away"
        idle_since = run.get("idle_since")
        if cooldown_ok and idle_since is not None and (now - idle_since) >= 5.0:
            return "idle_stall"

        # 2. Hold window just expired -> re-check whether correction worked
        if run.get("gate_override") and run.get("gate_hold_left", 0) <= 0 and cooldown_ok:
            return "hold_expired"

        # 3. Periodic heartbeat checkpoint
        reqs_since = run["requests"] - run.get("last_gate_req", 0)
        if run["requests"] >= 3 and reqs_since >= self.gate_every and cooldown_ok:
            return "periodic"
        return None

    def _gate_telemetry(self, run, step, observation, now):
        st = (observation.get("observation") or {}).get("state") or {}
        le, re = st.get("left_ee") or {}, st.get("right_ee") or {}
        lp = [round(float(v), 3) for v in (le.get("position") or [])[:3]]
        rp = [round(float(v), 3) for v in (re.get("position") or [])[:3]]
        lg = round(float(le.get("gripper") or 0.0), 3)
        rg = round(float(re.get("gripper") or 0.0), 3)
        parts = [f"elapsed={now - run['t0']:.1f}s", f"R(pos={rp},g={rg})", f"L(pos={lp},g={lg})"]
        if self._last_cv:
            parts.append(
                f"CV(dx={self._last_cv.get('dx')},dy={self._last_cv.get('dy')},"
                f"lift={self._last_cv.get('cup_lift')},ball_ratio={self._last_cv.get('ball_ratio')},"
                f"aligned={self._last_cv.get('aligned_over_ball')},covered={self._last_cv.get('covered_done')})"
            )
        return " | ".join(parts)

    def _maybe_sync_gate(self, run, step, observation, now, cv_done, state_done):
        """Run a synchronous VLM checkpoint only when triggered; pass through otherwise."""
        trigger = self._gate_trigger(run, step, observation, now, cv_done, state_done)
        if not trigger:
            return "pass"
        base_instr = step.instructions[run["attempt"] % len(step.instructions)]
        cur_instr = run.get("gate_override") or base_instr
        telemetry = self._gate_telemetry(run, step, observation, now)
        ref_imgs = (dict(self._start_images)
                    if (step.use_start_reference and self._start_images) else None)
        self._last_gate = now
        run["last_gate_req"] = run["requests"]
        dec = self.gate.inspect(
            observation, step, cur_instr, goal=self.plan.goal, context=self.plan.context,
            trigger=trigger, telemetry=telemetry, reference_images=ref_imgs,
        )
        self._events.append({
            "event": "sync_gate", "step": step.id, "trigger": trigger,
            "status": dec.status, "severity": dec.severity, "issue": dec.issue,
            "reset_history": dec.reset_history, "override": dec.override_instruction,
            "hold_chunks": dec.hold_chunks, "latency_ms": dec.latency_ms, "error": dec.error,
        })
        if dec.status == "error":
            return "done" if cv_done else "pass"
        if dec.status == "ok":
            run["gate_override"] = None
            run["gate_hold_left"] = 0
            return "pass"
        if dec.status == "deviate":
            if dec.override_instruction:
                run["gate_override"] = dec.override_instruction
                run["gate_hold_left"] = dec.hold_chunks
            if dec.reset_history or dec.severity == "hard":
                self.request_reset_history = True
            return "pass"
        if dec.status == "done":
            # Physical interlock: never allow VLM hallucination to bypass min_seconds or state/CV lift.
            if now - run["t0"] < step.min_seconds:
                self._events.append({"event": "gate_done_blocked", "step": step.id, "reason": "too_early"})
                return "pass"
            if step.requires_previous_done and self._previous_skipped(run):
                self._events.append({"event": "gate_done_blocked", "step": step.id, "reason": "previous_step_skipped"})
                return "pass"
            if step.state_done:
                rule = step.state_done
                arm = rule.get("arm", "right_ee")
                ee = ((observation.get("observation") or {}).get("state") or {}).get(arm) or {}
                grip = ee.get("gripper")
                if grip is not None:
                    g_min = float(rule.get("gripper_min", 0.30))
                    g_max = float(rule.get("gripper_max", 0.62))
                    if not (g_min <= float(grip) <= g_max):
                        self._events.append({"event": "gate_done_blocked", "step": step.id,
                                             "reason": f"gripper_out_of_range:{float(grip):.2f}"})
                        return "pass"
                min_cv_lift = float(rule.get("min_cv_lift", 0.0))
                if min_cv_lift > 0.0 and self._last_cv is not None:
                    cv_lift = self._last_cv.get("cup_lift")
                    if cv_lift is not None and cv_lift < min_cv_lift:
                        self._events.append({"event": "gate_done_blocked", "step": step.id,
                                             "reason": f"cv_lift_low:{cv_lift:.3f}"})
                        return "pass"
            return "done"
        if dec.status == "lost" and step.state_lost:
            loops = run.setdefault("loops", {})
            goto = step.state_lost.get("goto", "grasp")
            ids = [s.id for s in self.plan.steps]
            if loops.get(step.id, 0) < step.max_loops and goto in ids[:run["step"]]:
                loops[step.id] = loops.get(step.id, 0) + 1
                run["log"].append({"step": step.id, "result": "gate_lost_loop_back", "t": now})
                self._events.append({"event": "gate_lost_loop_back", "step": step.id,
                                     "goto": goto, "loops": loops[step.id]})
                run["step"] = ids.index(goto)
                run["attempt"] = run["requests"] = run["streak"] = run["pre_fails"] = run["checks"] = 0
                run["state_streak"] = run["lost_streak"] = run["cv_done_streak"] = 0
                run["state_min_z"] = run["idle_since"] = run["override_instruction"] = None
                run["gate_override"] = None
                run["gate_hold_left"] = run["last_gate_req"] = 0
                self._prev_dx = None
                run["cv_aligned_latched"] = False
                run["t0"] = now
                self.request_reset_history = True
                return "loop_back"
        return "pass"

    @staticmethod
    def _previous_skipped(run):
        return bool(run["log"]) and run["step"] > 0 and run["log"][-1]["result"] == "skipped"

    def _advance(self, run, result):
        """Move to the next step. Returns True when every step has been handled."""
        step = self.plan.steps[run["step"]]
        run["log"].append({"step": step.id, "result": result, "t": self.clock()})
        run["step"] += 1
        run["attempt"] = run["requests"] = run["streak"] = run["checks"] = run["pre_fails"] = 0
        run["state_streak"] = run["lost_streak"] = run["cv_done_streak"] = 0
        run["state_min_z"] = run["idle_since"] = run["override_instruction"] = None
        run["gate_override"] = None
        run["gate_hold_left"] = run["last_gate_req"] = 0
        self._prev_dx = None
        run["cv_aligned_latched"] = False
        run["t0"] = self.clock()
        self._cancel_check()
        self._cancel_director()
        if run["step"] >= len(self.plan.steps):
            run["status"] = "done"
            self._events.append({"event": "all_steps_finished",
                                 "results": [f"{e['step']}:{e['result']}" for e in run["log"]]})
            self._save()
            return True
        return False

    def _fail(self, run, step, reason):
        run["status"], run["failure_reason"] = "failed", reason
        run["log"].append({"step": step.id, "result": "failed", "reason": reason,
                           "t": self.clock()})
        self._event("run_failed", step.id, run, reason=reason)
        self._cancel_check()
        self._save()

    def _finished(self, run):
        if run["status"] == "failed":
            self.stage, self.reason, self.view_policy = "failed", run["failure_reason"], None
            self.no_action = True  # failure must stop even in final-mode instruction
            self._save()
            return self.final_instruction
        self.stage, self.reason, self.view_policy = "done", "all steps handled", None
        self.no_action = self.final_mode == "error"
        self._save()
        return self.final_instruction

    def _event(self, name, step_id, run, **extra):
        self._events.append({"event": name, "step": step_id, "step_index": run["step"], **extra})

    # --------------------------------------------------------------- persistence
    def _run_for(self, goal):
        key, now = goal_key(goal), self.clock()
        run = self.runs.get(key)
        if run is not None and now - run["updated_at"] > self.resume_window_s:
            self._events.append({"event": "stale_progress_discarded", "age_s": round(now - run["updated_at"])})
            run = None
        if run is None:
            run = {"goal": str(goal), "step": 0, "attempt": 0, "requests": 0, "streak": 0,
                   "status": "running", "started_at": now, "updated_at": now, "t0": now,
                   "log": []}
            self.runs[key] = run
            self.no_action = False
        elif key in self._from_disk:
            self._events.append({"event": "resumed", "step_index": run["step"]})
        self._from_disk.discard(key)
        run.setdefault("t0", now)  # progress saved by an older version
        run["updated_at"] = now
        return run

    def _load(self):
        if self.progress_path is None or not self.progress_path.exists():
            return {}
        try:
            data = json.loads(self.progress_path.read_text())
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}  # a damaged file must not stop the run

    def _save(self):
        if self.progress_path is None:
            return
        try:
            self.progress_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.progress_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.runs, indent=2))
            tmp.replace(self.progress_path)
        except OSError:
            pass  # progress is a convenience; never fail a request over it

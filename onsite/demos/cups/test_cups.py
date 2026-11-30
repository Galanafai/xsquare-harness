"""Tests for the cups pipeline: vision check, supervisor, gray-out, best-of-N.

Everything runs offline: a local HTTP server stands in for the vision model and a
loopback WebSocket for Wall-X.
"""

import asyncio
import base64
import contextlib
import io
import json
import math
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from demos.cups import bestofn, calibrate, grayout, imaging, run as cups_run
from demos.cups.relay_hooks import CupsHooks
from demos.harness import Harness, pack, unpack
from demos.pipeline import steps_report
from demos.pipeline.recorder import TrialRecorder
from demos.cups.selectors import Blob, select_blobs, validate_selector
from demos.cups.steps import DEFAULT_PLAN, Step, StepPlan, load_plan
from demos.cups.supervisor import StageSupervisor
from demos.cups.verifier import Verdict, Verifier, extract_json, normalize_answer

SECRET_KEY = "SECRET-VISION-KEY-9"
ARMS = ("left_ee", "right_ee")


def jpeg_bytes_of(rgb, quality=90):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def b64_jpeg(rgb):
    return base64.b64encode(jpeg_bytes_of(rgb)).decode()


def observation(front=None, goal="Build the pyramid.", positions=None):
    """A public_v2 request; ``front`` is an HxWx3 array (default: gray)."""
    front = front if front is not None else np.full((480, 640, 3), 128, np.uint8)
    wrist = np.full((60, 80, 3), 90, np.uint8)
    state = {arm: {"position": list((positions or {}).get(arm, (0.3, 0.0, 0.3))),
                   "rotation_rpy": [0, 0, 0], "gripper": 0.1} for arm in ARMS}
    return {"embodiment": "quanta_x1_pro/gripper-g", "normalization": "provided",
            "instruction": goal,
            "observation": {"state": state,
                            "images": {"front": b64_jpeg(front), "left_wrist": b64_jpeg(wrist),
                                       "right_wrist": b64_jpeg(wrist)}}}


class FakeChat:
    """A tiny OpenAI-compatible endpoint that records what it was sent."""

    def __init__(self, responder):
        self.responder = responder
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"headers": dict(self.headers), "body": body})
                status, payload = outer.responder(len(outer.requests))
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # the client gave up (timeout test)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def chat_reply(text):
    return 200, {"choices": [{"message": {"content": text}}]}


class VerifierTests(unittest.TestCase):
    def verifier(self, chat, **kwargs):
        return Verifier(url=chat.url, model="m", key=SECRET_KEY, timeout=kwargs.pop("timeout", 3),
                        **kwargs)

    def ask(self, reply, **kwargs):
        chat = FakeChat(lambda n: reply)
        try:
            return self.verifier(chat, **kwargs).check("Is it done?", observation()), chat
        finally:
            chat.close()

    def test_plain_fenced_and_prose_wrapped_json_are_accepted(self):
        for text in ('{"answer": "yes", "reason": "ok"}',
                     '```json\n{"answer": "yes", "reason": "ok"}\n```',
                     'Sure! Here you go: {"answer": "yes", "reason": "ok"} Hope that helps.'):
            verdict, _ = self.ask(chat_reply(text))
            self.assertEqual((verdict.answer, verdict.error), ("yes", ""), text)

    def test_answers_are_normalized_and_unknown_means_unsure(self):
        self.assertEqual([normalize_answer(v) for v in (True, "False", "YES", "maybe", None)],
                         ["yes", "no", "yes", "unsure", "unsure"])

    def test_every_failure_is_unsure_and_never_raises(self):
        cases = {
            "http 500": (500, b"server exploded"),
            "http 403 body": (403, b"error code 1010 browser signature banned"),
            "garbage": chat_reply("I cannot tell."),
            "no choices": (200, {"unexpected": True}),
            "not json": (200, b"<html>gateway</html>"),
        }
        for name, reply in cases.items():
            verdict, _ = self.ask(reply)
            self.assertEqual(verdict.answer, "unsure", name)
            self.assertTrue(verdict.error, name)
        self.assertIn("1010", self.ask(cases["http 403 body"])[0].error)

    def test_timeout_connection_refused_and_missing_config_are_unsure(self):
        chat = FakeChat(lambda n: (time.sleep(1.0) or chat_reply('{"answer": "yes"}')))
        try:
            verdict = self.verifier(chat, timeout=0.2).check("q", observation())
        finally:
            chat.close()
        self.assertEqual((verdict.answer, verdict.error), ("unsure", "TimeoutError"))
        refused = Verifier(url="http://127.0.0.1:1/x", model="m", timeout=1).check("q", observation())
        self.assertEqual(refused.answer, "unsure")
        self.assertEqual(Verifier().check("q", observation()).error, "not_configured")

    def test_a_missing_camera_is_unsure(self):
        obs = observation()
        del obs["observation"]["images"]["front"]
        verdict = Verifier(url="http://127.0.0.1:1/x", model="m").check("q", obs)
        self.assertEqual(verdict.answer, "unsure")

    def test_request_has_user_agent_max_tokens_downscaled_images_and_no_key_leak(self):
        chat = FakeChat(lambda n: chat_reply('{"answer": "no", "reason": "empty"}'))
        try:
            big = np.full((960, 1280, 3), 200, np.uint8)
            verdict = self.verifier(chat, image_max_side=256).check(
                "Is a cup held?", observation(front=big))
        finally:
            chat.close()
        sent = chat.requests[0]
        self.assertTrue(sent["headers"]["User-Agent"].startswith("bright-2026"))
        self.assertNotIn("Python-urllib", sent["headers"]["User-Agent"])
        self.assertEqual(sent["body"]["max_tokens"], 800)
        self.assertEqual(sent["headers"]["Authorization"], "Bearer " + SECRET_KEY)
        images = [p for p in sent["body"]["messages"][1]["content"] if p["type"] == "image_url"]
        self.assertEqual(len(images), 1)  # front only by default
        raw = base64.b64decode(images[0]["image_url"]["url"].split(",", 1)[1])
        self.assertLessEqual(max(Image.open(io.BytesIO(raw)).size), 256)
        self.assertNotIn(SECRET_KEY, repr(verdict))

    def test_cameras_option_sends_the_requested_views(self):
        chat = FakeChat(lambda n: chat_reply('{"answer": "yes"}'))
        try:
            self.verifier(chat, cameras=("front", "left_wrist")).check("q", observation())
        finally:
            chat.close()
        parts = chat.requests[0]["body"]["messages"][1]["content"]
        labels = [p["text"] for p in parts if p["type"] == "text"][1:]  # first is the question
        self.assertEqual(labels, ["camera: front", "camera: left_wrist"])

    def test_the_prompt_does_not_claim_a_mirrored_camera(self):
        # measured on the station: the right arm appears on the image right
        from demos.cups import verifier
        self.assertNotIn("MIRRORED", verifier.SYSTEM_PROMPT)
        self.assertNotIn("LEFT side", verifier.SYSTEM_PROMPT)

    def test_extract_json_handles_noise(self):
        self.assertIsNone(extract_json(""))
        self.assertIsNone(extract_json("no braces here"))
        self.assertEqual(extract_json('xx {"a": 1} yy'), {"a": 1})


class ImagingTests(unittest.TestCase):
    def test_encode_like_keeps_the_payload_kind(self):
        rgb = np.full((20, 30, 3), 100, np.uint8)
        plain = b64_jpeg(rgb)
        self.assertNotIn("data:", imaging.encode_like(plain, rgb))
        self.assertTrue(imaging.encode_like("data:image/jpeg;base64," + plain, rgb)
                        .startswith("data:image/jpeg;base64,"))
        raw = b"MARK" + jpeg_bytes_of(rgb)
        edited = imaging.encode_like(raw, rgb)
        self.assertIsInstance(edited, bytes)
        self.assertTrue(edited.startswith(b"MARK\xff\xd8"))
        self.assertEqual(imaging.decode_rgb(edited).shape, (20, 30, 3))



class Scripted:
    """A stand-in vision check that answers from a script and records its questions."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def check(self, question, observation, context=""):
        self.asked.append(question)
        answer = self.answers.pop(0) if self.answers else "unsure"
        return Verdict(answer, "scripted")


def plan(*specs):
    """specs: (id, budget, retries) -> steps with two phrasings each."""
    return StepPlan("goal", "ctx", tuple(
        Step(sid, (f"{sid} one", f"{sid} two"), f"is {sid} done?", budget_requests=budget,
             max_retries=retries, budget_seconds=1e9, min_seconds=0)
        for sid, budget, retries in specs))


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def run_requests(sup, count, goal="G"):
    return [sup.decide(observation(), goal, None, []) for _ in range(count)]


class SupervisorTests(unittest.TestCase):
    def test_advances_only_after_two_consecutive_yes(self):
        check = Scripted("yes", "no", "yes", "yes")
        sup = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), check, verify_every=1)
        out = run_requests(sup, 4)
        # request 1: yes (streak 1); 2: no resets; 3: yes (1); 4: yes (2) -> advance
        self.assertEqual(out[:3], ["a one"] * 3)
        self.assertEqual(out[3], "b one")
        self.assertEqual([e["event"] for e in sup.drain_events()].count("step_done"), 1)

    def test_unsure_never_counts_and_resets_by_default(self):
        sup = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)),
                              Scripted("yes", "unsure", "yes"), verify_every=1)
        self.assertEqual(run_requests(sup, 3), ["a one"] * 3)  # still on step a
        sup = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)),
                              Scripted("yes", "unsure", "yes"), verify_every=1,
                              unsure_resets=False)
        self.assertEqual(run_requests(sup, 3)[2], "b one")  # unsure leaves the streak alone

    def test_a_single_yes_never_advances(self):
        sup = StageSupervisor(plan(("a", 50, 0)), Scripted("yes"), verify_every=1)
        self.assertEqual(run_requests(sup, 5), ["a one"] * 5)

    def test_vision_check_runs_only_every_nth_request(self):
        check = Scripted()
        sup = StageSupervisor(plan(("a", 50, 0)), check, verify_every=3)
        run_requests(sup, 9)
        self.assertEqual(len(check.asked), 3)

    def test_budget_rotates_the_phrasing_then_gives_up_and_moves_on(self):
        sup = StageSupervisor(plan(("a", 3, 1), ("b", 3, 0)), Scripted(), verify_every=99)
        out = run_requests(sup, 8)
        self.assertEqual(out, ["a one"] * 3 + ["a two"] * 3 + ["b one"] * 2)
        events = [(e["event"], e.get("step")) for e in sup.drain_events()]
        self.assertIn(("retry", "a"), events)
        self.assertIn(("step_skipped", "a"), events)

    def test_every_step_given_up_ends_in_the_final_instruction_and_stays_there(self):
        sup = StageSupervisor(plan(("a", 2, 0), ("b", 2, 0)), Scripted(), verify_every=99,
                              final_instruction="Stay still.")
        out = run_requests(sup, 8)
        self.assertEqual(out[:4], ["a one", "a one", "b one", "b one"])
        self.assertEqual(out[4:], ["Stay still."] * 4)
        self.assertIsNone(sup.view_policy)
        events = sup.drain_events()
        self.assertTrue(any(e["event"] == "all_steps_finished" for e in events))

    def test_missing_vision_check_degrades_to_the_open_loop_budgets(self):
        sup = StageSupervisor(plan(("a", 2, 0), ("b", 2, 0)), Verifier(), verify_every=1)
        self.assertEqual(run_requests(sup, 5), ["a one", "a one", "b one", "b one", "Stay still. Do not move."])

    def test_progress_survives_a_restart_and_is_keyed_by_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            clock = Clock()
            first = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted("yes", "yes"),
                                    progress_path=path, verify_every=1, clock=clock)
            run_requests(first, 2, goal="Build the pyramid.")
            clock.now += 30  # a quick reconnect
            second = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted(),
                                     progress_path=path, verify_every=99, clock=clock)
            self.assertEqual(run_requests(second, 1, goal="  build THE pyramid. ")[0], "b one")
            self.assertIn("resumed", [e["event"] for e in second.drain_events()])
            self.assertEqual(run_requests(second, 1, goal="A different goal")[0], "a one")

    def test_a_client_marked_fresh_run_restarts_at_step_one_even_inside_the_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            clock = Clock()
            first = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted("yes", "yes"),
                                    progress_path=path, verify_every=1, clock=clock)
            run_requests(first, 2)                                   # a done, now on b
            clock.now += 5                                           # a fast rerun
            second = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted(),
                                     progress_path=path, verify_every=99, clock=clock)
            fresh = observation()
            fresh["reset_history"] = True
            self.assertEqual(second.decide(fresh, "G", None, []), "a one")      # not "b one"
            self.assertIn("new_run", [e["event"] for e in second.drain_events()])
            # a request in the middle of a session is never a restart, even with the flag
            self.assertEqual(second.decide(fresh, "G", "a one", ["a one"]), "a one")
            self.assertEqual(second.runs["g"]["step"], 0)

    def test_a_reconnect_without_the_flag_still_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            clock = Clock()
            first = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted("yes", "yes"),
                                    progress_path=path, verify_every=1, clock=clock)
            run_requests(first, 2)
            clock.now += 5
            second = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted(),
                                     progress_path=path, verify_every=99, clock=clock)
            continuing = observation()
            continuing["reset_history"] = False
            self.assertEqual(second.decide(continuing, "G", None, []), "b one")

    def test_stale_progress_is_a_fresh_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            clock = Clock()
            first = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted("yes", "yes"),
                                    progress_path=path, verify_every=1, clock=clock)
            run_requests(first, 2)
            clock.now += 3600  # the cups were reset long ago
            second = StageSupervisor(plan(("a", 50, 0), ("b", 50, 0)), Scripted(),
                                     progress_path=path, verify_every=99, clock=clock,
                                     resume_window_s=180)
            self.assertEqual(run_requests(second, 1)[0], "a one")
            self.assertIn("stale_progress_discarded", [e["event"] for e in second.drain_events()])

    def test_a_damaged_progress_file_does_not_stop_the_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "progress.json"
            path.write_text("{not json")
            sup = StageSupervisor(plan(("a", 5, 0)), Scripted(), progress_path=path, verify_every=99)
            self.assertEqual(run_requests(sup, 1)[0], "a one")

    def test_decide_never_raises_even_if_the_vision_check_does(self):
        class Boom:
            def check(self, *args, **kwargs):
                raise RuntimeError("boom")

        sup = StageSupervisor(plan(("a", 5, 0)), Boom(), verify_every=1)
        self.assertEqual(sup.decide(observation(), "G", "previous text", []), "a one")
        verify = [e for e in sup.drain_events() if e["event"] == "verify"][0]
        self.assertEqual((verify["answer"], verify["error"]), ("unsure", "RuntimeError"))

    def test_decide_never_raises_even_on_a_malformed_observation(self):
        sup = StageSupervisor(plan(("a", 5, 0)), Scripted(), verify_every=1)
        self.assertEqual(sup.decide({}, "G", "previous text", []), "previous text")
        self.assertEqual(sup.drain_events()[0]["event"], "supervisor_error")

    def test_view_policy_follows_the_current_step_and_events_drain_once(self):
        steps = StepPlan("g", "c", (
            Step("a", ("a one",), "qa?", keep="leftmost:1", arm="right", budget_requests=9,
                 min_seconds=0),
            Step("b", ("b one",), "qb?", keep="all", budget_requests=9, min_seconds=0)))
        sup = StageSupervisor(steps, Scripted("yes", "yes"), verify_every=1)
        sup.decide(observation(), "G", None, [])
        self.assertEqual(sup.view_policy, {"step": "a", "keep": "leftmost:1", "target": "keep",
                                           "arm": "right"})
        sup.decide(observation(), "G", None, [])
        self.assertEqual(sup.view_policy["step"], "b")
        self.assertTrue(sup.drain_events())
        self.assertEqual(sup.drain_events(), [])

    def test_the_vision_check_is_asked_the_current_steps_question(self):
        check = Scripted()
        sup = StageSupervisor(plan(("a", 50, 0)), check, verify_every=1)
        run_requests(sup, 1)
        self.assertEqual(check.asked, ["is a done?"])


def timed_plan(**overrides):
    """Two steps judged by wall clock only (no request cap)."""
    fields = dict(budget_seconds=10, min_seconds=0, max_retries=1)
    fields.update(overrides)
    return StepPlan("g", "c", (
        Step("a", ("a one", "a two"), "is a done?", **fields),
        Step("b", ("b one",), "is b done?", **{**fields, "max_retries": 0})))


class TimedSupervisorTests(unittest.TestCase):
    def sup(self, answers, plan_=None, clock=None, **kwargs):
        clock = clock or Clock()
        return StageSupervisor(plan_ or timed_plan(), Scripted(*answers), clock=clock,
                               verify_every=1, **kwargs), clock

    def step(self, sup, clock, seconds=0.0):
        clock.now += seconds
        return sup.decide(observation(), "G", None, [])

    def test_budget_is_wall_clock_not_requests(self):
        sup, clock = self.sup([])
        # a thousand fast requests inside the budget never use the attempt up
        outs = {self.step(sup, clock, 0.01) for _ in range(1000)}
        self.assertEqual(outs, {"a one"})
        self.assertEqual(self.step(sup, clock, 11), "a two")   # time is up: next phrasing
        self.assertEqual(self.step(sup, clock, 11), "b one")   # retries used up: next step

    def test_hard_limit_stops_the_whole_run_on_any_step(self):
        sup, clock = self.sup([], timed_plan(), final_mode="instruction", hard_limit_s=100)
        self.assertEqual(self.step(sup, clock), "a one")
        self.step(sup, clock, 99)                     # a step's own budget may rotate wording; still running
        self.assertFalse(sup.no_action)
        self.step(sup, clock, 2)
        self.assertTrue(sup.no_action)
        self.assertEqual((sup.stage, sup.reason), ("failed", "time_limit"))
        self.step(sup, clock, 1)
        self.assertTrue(sup.no_action)

    def test_without_a_hard_limit_nothing_changes(self):
        sup, clock = self.sup([], timed_plan(), final_mode="instruction")
        self.step(sup, clock, 5000)
        self.assertFalse(sup.no_action and sup.reason == "time_limit")

    def test_stop_on_timeout_never_sends_the_dependent_instruction(self):
        sup, clock = self.sup([], timed_plan(on_timeout="stop", max_retries=0),
                              final_mode="instruction")
        self.assertEqual(self.step(sup, clock), "a one")
        self.step(sup, clock, 11)
        self.assertEqual(sup.stage, "failed")
        self.assertTrue(sup.no_action)
        self.assertEqual(sup.reason, "step_timeout")
        self.step(sup, clock, 1)
        self.assertTrue(sup.no_action)
        self.assertNotIn("step_skipped", [e["event"] for e in sup.drain_events()])
        sup.reset()
        self.assertEqual(self.step(sup, clock), "a one")
        self.assertFalse(sup.no_action)

    def test_a_yes_before_min_seconds_does_not_count(self):
        plan_ = timed_plan(min_seconds=5)
        sup, clock = self.sup(["yes", "yes", "yes", "yes"], plan_)
        self.assertEqual(self.step(sup, clock, 1), "a one")    # yes, too early
        self.assertEqual(self.step(sup, clock, 1), "a one")    # yes, too early
        self.assertEqual(self.step(sup, clock, 5), "a one")    # yes counts (1)
        self.assertEqual(self.step(sup, clock, 1), "b one")    # yes counts (2): done
        ignored = [e.get("ignored") for e in sup.drain_events() if e["event"] == "verify"]
        self.assertEqual(ignored[:2], ["too_early", "too_early"])

    def test_a_step_cannot_finish_by_vision_when_the_previous_one_was_skipped(self):
        plan_ = StepPlan("g", "c", (
            Step("a", ("a one",), "qa?", budget_seconds=10, min_seconds=0, max_retries=0),
            Step("b", ("b one",), "qb?", budget_seconds=10, min_seconds=0, max_retries=0,
                 requires_previous_done=True)))
        sup, clock = self.sup(["unsure", "yes", "yes", "yes"], plan_)
        self.assertEqual(self.step(sup, clock, 0), "a one")    # the attempt starts now
        self.assertEqual(self.step(sup, clock, 11), "b one")   # a skipped on time
        self.assertEqual(self.step(sup, clock, 1), "b one")    # yes, but previous was skipped
        self.assertEqual(self.step(sup, clock, 1), "b one")
        events = sup.drain_events()
        self.assertIn("previous_step_skipped", [e.get("ignored") for e in events])
        self.assertNotIn("step_done", [e["event"] for e in events])
        # the same yes answers DO finish b when a was really done
        sup, clock = self.sup(["yes", "yes", "yes", "yes"], plan_)
        outs = [self.step(sup, clock, 1) for _ in range(4)]
        self.assertTrue(any(e["event"] == "step_done" and e["step"] == "b"
                            for e in sup.drain_events()), outs)  # a done, then b done

    def test_final_mode_error_asks_the_relay_for_no_motion(self):
        sup, clock = self.sup(["yes", "yes", "yes", "yes"], timed_plan(), final_mode="error")
        for _ in range(4):
            self.step(sup, clock, 1)
        self.assertTrue(sup.no_action)
        sup.reset()
        self.assertFalse(sup.no_action)
        sup, clock = self.sup(["yes"] * 4, timed_plan(), final_mode="instruction")
        for _ in range(4):
            self.step(sup, clock, 1)
        self.assertFalse(sup.no_action)
        with self.assertRaises(ValueError):
            StageSupervisor(timed_plan(), Scripted(), final_mode="stay")

    def test_verify_interval_limits_how_often_the_check_runs(self):
        check = Scripted()
        sup = StageSupervisor(timed_plan(), check, clock=(clock := Clock()), verify_every=1,
                              verify_interval_s=2.0)
        for _ in range(10):
            self.step(sup, clock, 0.5)  # five seconds
        self.assertEqual(len(check.asked), 3)  # at 0.5 s, 2.5 s and 4.5 s


class AsyncCheckTests(unittest.TestCase):
    class Gated:
        """A vision check that waits for a gate, like a slow network call."""

        def __init__(self, answer="yes"):
            self.gate, self.started, self.answer, self.seen = (
                threading.Event(), threading.Event(), answer, [])

        def check(self, question, observation, context=""):
            self.seen.append(sorted(observation["observation"]["images"]))
            self.started.set()
            self.gate.wait(5)
            return Verdict(self.answer, "gated")

    def test_the_check_never_blocks_a_request_and_is_used_later(self):
        from concurrent.futures import ThreadPoolExecutor
        check, clock = self.Gated(), Clock()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sup = StageSupervisor(timed_plan(), check, clock=clock, verify_every=1,
                                  executor=pool)
            started = time.monotonic()
            for _ in range(5):
                self.assertEqual(sup.decide(observation(), "G", None, []), "a one")
            self.assertLess(time.monotonic() - started, 1.0)   # five requests, check still stuck
            self.assertTrue(check.started.wait(2))
            self.assertEqual(len(check.seen), 1)                # only one check in flight
            check.gate.set()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline and not sup._pending["future"].done():
                time.sleep(0.01)
            sup.decide(observation(), "G", None, [])            # collects the answer
            self.assertEqual(sup.runs["g"]["streak"], 1)
            self.assertIn("verify", [e["event"] for e in sup.drain_events()])

    def test_a_late_answer_for_an_ended_attempt_is_discarded(self):
        from concurrent.futures import ThreadPoolExecutor
        check, clock = self.Gated(), Clock()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sup = StageSupervisor(timed_plan(), check, clock=clock, verify_every=1,
                                  executor=pool)
            sup.decide(observation(), "G", None, [])
            self.assertTrue(check.started.wait(2))
            clock.now += 11                                      # the attempt runs out
            self.assertEqual(sup.decide(observation(), "G", None, []), "a two")
            check.gate.set()
            time.sleep(0.2)
            sup.decide(observation(), "G", None, [])
            self.assertEqual(sup.runs["g"]["streak"], 0)         # the stale yes was not used

    def test_the_check_gets_a_snapshot_of_the_images(self):
        from concurrent.futures import ThreadPoolExecutor
        check, clock = self.Gated(), Clock()
        with ThreadPoolExecutor(max_workers=1) as pool:
            sup = StageSupervisor(timed_plan(), check, clock=clock, verify_every=1, executor=pool)
            obs = observation()
            sup.decide(obs, "G", None, [])
            obs["observation"]["images"].clear()                 # the relay edits or drops views
            self.assertTrue(check.started.wait(2))
            check.gate.set()
        self.assertTrue(check.seen[0])                           # it still had images to look at


class ByQuestion:
    """A vision check that answers from a script keyed by the question text."""

    def __init__(self, **answers):
        self.answers = {q: list(a) for q, a in answers.items()}
        self.asked = []

    def check(self, question, observation, context=""):
        self.asked.append(question)
        seq = self.answers.get(question, [])
        return Verdict(seq.pop(0) if seq else "unsure", "scripted")


def fallback_plan(max_loops=1):
    common = dict(budget_seconds=1e9, min_seconds=0, confirmations=1)
    return StepPlan("g", "c", (
        Step("a", ("a one",), "qa?", **common),
        Step("b", ("b one",), "qb?", precondition_question="held?", precondition_goto="a",
             precondition_fails=3, precondition_every=2, max_loops=max_loops, **common)))


class FallbackTests(unittest.TestCase):
    def stop_plan(self):
        return StepPlan("g", "c", (
            Step("a", ("a one",), "qa?", min_seconds=0, confirmations=1),
            Step("cover", ("cover it",), "covered?", min_seconds=0,
                 precondition_question="held or covered?", precondition_action="stop",
                 precondition_fails=2, precondition_every=2)))

    def test_confirmed_loss_stops_instead_of_returning_to_grasp(self):
        check = ByQuestion(**{"qa?": ["yes"], "held or covered?": ["no", "no"]})
        sup, out = self.run_steps(check, 8, self.stop_plan())
        self.assertEqual(sup.stage, "failed")
        self.assertTrue(sup.no_action)
        self.assertNotIn("a one", out)
        self.assertEqual(sup.reason, "precondition_failed")

    def test_correct_release_is_allowed_and_completion_still_needs_confirmation(self):
        check = ByQuestion(**{"qa?": ["yes"], "held or covered?": ["yes"] * 4,
                              "covered?": ["yes", "yes"]})
        sup, _ = self.run_steps(check, 5, self.stop_plan())
        self.assertEqual(sup.stage, "done")
        self.assertNotIn("run_failed", [e["event"] for e in sup.drain_events()])

    def test_two_stage_plan_keeps_the_original_grasp_wording(self):
        folder = Path(__file__).parent / "plans"
        original = load_plan(folder / "cybermagic.json")
        updated = load_plan(folder / "cybermagic_two_stage.json")
        self.assertEqual([s.id for s in updated.steps], ["grasp", "cover"])
        self.assertEqual(updated.steps[0].instructions, original.steps[0].instructions)
        self.assertTrue(all(s.on_timeout == "stop" for s in updated.steps))

    def run_steps(self, check, count, plan_=None):
        sup = StageSupervisor(plan_ or fallback_plan(), check, verify_every=1, clock=Clock())
        return sup, [sup.decide(observation(), "G", None, []) for _ in range(count)]

    def test_losing_the_cup_in_a_later_step_sends_the_run_back(self):
        check = ByQuestion(**{"qa?": ["yes", "yes"], "held?": ["no"] * 8})
        sup, out = self.run_steps(check, 8)
        # a done -> b; in b the 2nd, 4th and 6th checks ask "held?": three no's -> back to a
        self.assertEqual(out[:6], ["b one"] * 6)
        events = sup.drain_events()
        loops = [e for e in events if e["event"] == "loop_back"]
        self.assertEqual((loops[0]["step"], loops[0]["goto"], loops[0]["loops"]), ("b", "a", 1))
        self.assertIn("a one", out)                       # the earlier step's wording is sent again

    def test_the_fallback_is_bounded_by_max_loops(self):
        check = ByQuestion(**{"qa?": ["yes"] * 5, "held?": ["no"] * 30})
        sup, out = self.run_steps(check, 30)
        loops = [e for e in sup.drain_events() if e["event"] == "loop_back"]
        self.assertEqual(len(loops), 1)                   # max_loops=1: it then stays on b
        self.assertEqual(out[-1], "b one")

    def test_a_yes_resets_the_failure_count(self):
        check = ByQuestion(**{"qa?": ["yes"], "held?": ["no", "no", "yes", "no", "no", "yes", "no"]})
        sup, out = self.run_steps(check, 16)
        self.assertEqual([e for e in sup.drain_events() if e["event"] == "loop_back"], [])

    def test_fallback_answers_never_count_towards_finishing_the_step(self):
        check = ByQuestion(**{"qa?": ["yes"], "qb?": ["unsure"] * 10, "held?": ["yes"] * 10})
        sup, out = self.run_steps(check, 12)
        self.assertNotIn("step_done", [e["event"] for e in sup.drain_events() if e.get("step") == "b"])
        self.assertEqual(out[-1], "b one")

    def test_the_main_question_is_still_asked_between_fallback_checks(self):
        check = ByQuestion(**{"qa?": ["yes"]})
        run = self.run_steps(check, 7)
        asked_in_b = check.asked[1:]
        self.assertEqual(asked_in_b[:4], ["qb?", "held?", "qb?", "held?"])

    def test_fallback_settings_are_validated(self):
        with self.assertRaises(ValueError):
            Step("b", ("x",), "q", precondition_question="held?")            # no goto
        with self.assertRaises(ValueError):
            StepPlan("g", "c", (Step("a", ("x",), "q"),
                                Step("b", ("y",), "q", precondition_question="h?",
                                     precondition_goto="zzz")))                # unknown step
        with self.assertRaises(ValueError):
            StepPlan("g", "c", (Step("a", ("x",), "q", precondition_question="h?",
                                     precondition_goto="a"),))                 # not an EARLIER step


class PlanTests(unittest.TestCase):
    def test_default_plan_is_valid_and_orders_the_first_pick_first(self):
        self.assertEqual(DEFAULT_PLAN.steps[0].id, "pick_left")
        self.assertEqual(len({s.id for s in DEFAULT_PLAN.steps}), len(DEFAULT_PLAN.steps))

    def test_json_plan_round_trip_and_typos_are_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps({"goal": "g", "steps": [
                {"id": "a", "instructions": ["do a"], "question": "a done?", "budget_requests": 5}]}))
            self.assertEqual(load_plan(good).steps[0].budget_requests, 5)
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"steps": [
                {"id": "a", "instructions": ["do a"], "question": "q", "budget_request": 5}]}))
            with self.assertRaises(TypeError):
                load_plan(bad)

    def test_every_shipped_plan_loads_and_uses_a_single_fixed_phrasing_per_step(self):
        plans = sorted((Path(__file__).parent / "plans").glob("*.json"))
        self.assertTrue(plans)
        for path in plans:
            loaded = load_plan(path)
            self.assertTrue(loaded.steps, path.name)
            for step in loaded.steps:
                # Wall-X keeps a server-side history, so rotating wording mid-run is avoided
                self.assertEqual(len(step.instructions), 1, f"{path.name}:{step.id}")

    def test_invalid_steps_are_rejected(self):
        with self.assertRaises(ValueError):
            Step("a", (), "q")
        with self.assertRaises(ValueError):
            Step("a", ("x",), "q", arm="middle")


RED, BLUE, BACKGROUND = (210, 30, 30), (30, 60, 210), (128, 128, 128)


def scene(extra=()):
    """Gray table with three red cups (x=100, 300, 500), a blue cup and a red speck."""
    image = np.full((480, 640, 3), BACKGROUND, np.uint8)
    yy, xx = np.mgrid[0:480, 0:640]
    for cx, cy, r, color in [(100, 300, 28, RED), (300, 260, 28, RED), (500, 320, 28, RED),
                             (400, 120, 28, BLUE), (580, 40, 6, RED), *extra]:
        image[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = color
    return image


def saturation(pixel):
    high, low = max(pixel), min(pixel)
    return 0 if high == 0 else (high - low) / high


class SelectorTests(unittest.TestCase):
    blobs = [Blob(1, 900, 100, 300, (0, 0, 1, 1)), Blob(2, 1500, 300, 200, (0, 0, 1, 1)),
             Blob(3, 1200, 500, 250, (0, 0, 1, 1))]

    def labels(self, selector):
        return [b.label for b in select_blobs(self.blobs, selector)]

    def test_selectors_pick_by_image_position_and_size(self):
        self.assertEqual(self.labels("leftmost"), [1])
        self.assertEqual(self.labels("rightmost:2"), [3, 2])
        self.assertEqual(self.labels("topmost"), [2])
        self.assertEqual(self.labels("bottommost:2"), [1, 3])
        self.assertEqual(self.labels("largest"), [2])
        self.assertEqual(self.labels("all"), [1, 2, 3])
        self.assertEqual(self.labels("none"), [])

    def test_the_right_arm_is_on_the_image_right_on_this_station(self):
        # measured from recorded frames: the docs say mirrored, the camera shows otherwise
        self.assertEqual(self.labels("nearest_right_arm"), [3])
        self.assertEqual(self.labels("nearest_left_arm"), [1])

    def test_bad_selectors_are_rejected(self):
        for bad in ("middle", "leftmost:0", "leftmost:x", ""):
            with self.assertRaises(ValueError):
                validate_selector(bad)


class RedDetectionTests(unittest.TestCase):
    def test_finds_three_cups_and_ignores_blue_and_small_specks(self):
        _, blobs = grayout.find_blobs(scene())
        self.assertEqual(sorted(round(b.cx) for b in blobs), [100, 300, 500])
        self.assertTrue(all(b.area > 2000 for b in blobs))

    def test_hue_wraps_around_zero_and_dull_colors_are_rejected(self):
        def one(color):
            image = np.full((60, 60, 3), BACKGROUND, np.uint8)
            image[10:50, 10:50] = color
            return bool(grayout.red_mask(image)[30, 30])

        self.assertTrue(one((255, 0, 0)))      # hue 0
        self.assertTrue(one((255, 0, 25)))     # hue just below 360 (wraps)
        self.assertFalse(one((255, 128, 0)))   # orange
        self.assertFalse(one((60, 0, 0)))      # too dark
        self.assertFalse(one((255, 200, 200))) # pink: too little saturation

    def test_run_labelling_matches_a_flood_fill_reference(self):
        rng = np.random.default_rng(3)
        mask = rng.random((40, 50)) > 0.62
        labels, count = grayout._label_runs(mask)

        seen, expected = np.zeros_like(mask), 0
        for y, x in zip(*np.nonzero(mask)):
            if seen[y, x]:
                continue
            expected += 1
            stack = [(y, x)]
            while stack:
                cy, cx = stack.pop()
                if not (0 <= cy < 40 and 0 <= cx < 50) or seen[cy, cx] or not mask[cy, cx]:
                    continue
                seen[cy, cx] = True
                stack += [(cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)]
        self.assertEqual(count, expected)
        self.assertEqual(set(np.unique(labels[mask])), set(range(1, count + 1)))
        self.assertTrue((labels[~mask] == 0).all())


class GrayOutTests(unittest.TestCase):
    def run_gray(self, keep, payload=None):
        payload = payload or b64_jpeg(scene())
        edited, found = grayout.apply_gray_out(payload, keep)
        return edited, found

    def test_keeps_the_selected_cup_red_and_grays_the_rest_without_erasing_them(self):
        edited, found = self.run_gray("leftmost:1")
        self.assertEqual(len(found.kept), 1)
        self.assertEqual(len(found.grayed), 2)
        out = imaging.decode_rgb(edited)
        self.assertGreater(saturation(out[300, 100]), 0.5)           # kept cup still red
        for cx, cy in ((300, 260), (500, 320)):
            pixel = out[cy, cx]
            self.assertLess(saturation(pixel), 0.1)                  # now gray ...
            self.assertGreater(abs(int(pixel[0]) - 128), 25)         # ... and NOT the table color
        self.assertGreater(saturation(out[120, 400]), 0.5)           # blue cup untouched
        self.assertLess(np.abs(out[10, 10].astype(int) - 128).max(), 4)

    def test_dilation_grays_the_cup_rim_too(self):
        image = scene()
        yy, xx = np.mgrid[0:480, 0:640]
        dist2 = (xx - 300) ** 2 + (yy - 260) ** 2
        # a 3 px rim in a washed-out red: visible, but below the red threshold
        image[(dist2 <= 31 ** 2) & (dist2 > 28 ** 2)] = (150, 120, 120)
        rim = (260, 300 + 30)

        edited, _ = grayout.apply_gray_out(b64_jpeg(image), "leftmost:1")
        self.assertLess(saturation(imaging.decode_rgb(edited)[rim]), 0.08)

        no_dilation = grayout.GrayOutConfig(dilate_px=0)
        edited, _ = grayout.apply_gray_out(b64_jpeg(image), "leftmost:1", no_dilation)
        self.assertGreater(saturation(imaging.decode_rgb(edited)[rim]), 0.12)  # the test can fail

    def test_all_means_no_edit_and_no_decode_cost(self):
        edited, found = self.run_gray("all")
        self.assertIsNone(edited)
        self.assertEqual(len(found.blobs), 3)

    def test_none_grays_every_cup(self):
        edited, found = self.run_gray("none")
        out = imaging.decode_rgb(edited)
        self.assertTrue(all(saturation(out[y, x]) < 0.1 for x, y in ((100, 300), (300, 260), (500, 320))))
        self.assertIsNone(found.target_px)

    def test_target_pixel_is_the_centroid_of_the_kept_cups(self):
        _, found = self.run_gray("rightmost:2")
        u, v = found.target_px
        self.assertAlmostEqual(u, 400, delta=2)
        self.assertAlmostEqual(v, 290, delta=2)

    def test_payload_form_is_preserved(self):
        raw = jpeg_bytes_of(scene())
        plain = base64.b64encode(raw).decode()
        for payload in (plain, "data:image/jpeg;base64," + plain, b"MARK" + raw):
            edited, _ = grayout.apply_gray_out(payload, "leftmost:1")
            self.assertEqual(type(edited), type(payload))
            if isinstance(payload, bytes):
                self.assertTrue(edited.startswith(b"MARK"))
            elif payload.startswith("data:"):
                self.assertTrue(edited.startswith("data:image/jpeg;base64,"))

    def test_no_red_cups_means_no_edit(self):
        empty = np.full((480, 640, 3), BACKGROUND, np.uint8)
        edited, found = grayout.apply_gray_out(b64_jpeg(empty), "leftmost:1")
        self.assertIsNone(edited)
        self.assertEqual(found.blobs, [])


class CalibrationTests(unittest.TestCase):
    TRUE_H = np.array([[0.0011, 0.0002, 0.05], [-0.0001, 0.0012, -0.30], [1e-6, 2e-6, 1.0]])

    def points(self, pixels, noise=0.0, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for u, v in pixels:
            x, y = calibrate.project(self.TRUE_H, (u, v))
            out.append({"pixel": [u, v], "xy": [x + rng.normal(0, noise), y + rng.normal(0, noise)]})
        return out

    PIXELS = [(80, 90), (560, 70), (590, 420), (60, 400), (320, 240), (200, 330)]

    def test_exact_points_recover_the_homography(self):
        fit, errors = calibrate.calibrate(self.points(self.PIXELS))
        self.assertLess(max(errors), 1e-9)
        for pixel in [(100, 100), (400, 300), (550, 200)]:
            np.testing.assert_allclose(fit.project(pixel),
                                       calibrate.project(self.TRUE_H, pixel), atol=1e-8)

    def test_noisy_points_give_a_small_reported_error(self):
        fit, errors = calibrate.calibrate(self.points(self.PIXELS, noise=0.002))
        self.assertTrue(0.0005 < fit.rms_m < 0.006)
        self.assertEqual(len(errors), len(self.PIXELS))

    def test_bad_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            calibrate.fit_homography(self.PIXELS[:3], [(0, 0), (1, 0), (1, 1)])
        line = [(i * 10, i * 5) for i in range(5)]
        with self.assertRaises(ValueError):
            calibrate.fit_homography(line, [(i * 0.01, i * 0.02) for i in range(5)])
        with self.assertRaises(ValueError):
            calibrate.project(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]]), (1, 1))

    def test_save_load_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            points, out = Path(tmp) / "points.json", Path(tmp) / "cal.json"
            points.write_text(json.dumps(self.points(self.PIXELS)))
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(calibrate.main(["fit", str(points), str(out)]), 0)
            loaded = calibrate.Calibration.load(out)
            np.testing.assert_allclose(loaded.project((320, 240)),
                                       calibrate.project(self.TRUE_H, (320, 240)), atol=1e-8)
            points.write_text(json.dumps(self.points(self.PIXELS[:3])))
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(calibrate.main(["fit", str(points), str(out)]), 1)

    def test_state_command_reads_the_last_recorded_position(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "state.jsonl").write_text("\n".join(json.dumps(
                {"index": i, "state": {"right_ee": {"position": [0.3 + i, 0.1, 0.2]}}})
                for i in range(2)) + "\n{\"index\": 2, \"sta")
            self.assertEqual(calibrate.last_state(tmp), {"right_ee": [1.3, 0.1]})


def chunk(right_xy, left_xy=(0.0, 0.0)):
    return {"actions": {
        "left_ee": {"position": [[0.1, 0.1, 0.3], [*left_xy, 0.3]], "rotation_rpy": [[0] * 3] * 2,
                    "gripper": [0.1, 0.1]},
        "right_ee": {"position": [[0.1, 0.1, 0.3], [*right_xy, 0.3]], "rotation_rpy": [[0] * 3] * 2,
                     "gripper": [0.1, 0.1]}}}


class BestOfNPickTests(unittest.TestCase):
    def test_the_reply_ending_closest_to_the_target_wins(self):
        replies = [chunk((0.9, 0.9)), chunk((0.31, 0.27)), chunk((0.6, 0.1))]
        index, info = bestofn.pick_closest(replies, (0.3, 0.26), "right")
        self.assertEqual(index, 1)
        self.assertEqual(len(info["distances_m"]), 3)

    def test_arm_choice_and_either(self):
        replies = [chunk((0.9, 0.9), left_xy=(0.3, 0.26)), chunk((0.3, 0.26), left_xy=(0.9, 0.9))]
        self.assertEqual(bestofn.pick_closest(replies, (0.3, 0.26), "left")[0], 0)
        self.assertEqual(bestofn.pick_closest(replies, (0.3, 0.26), "right")[0], 1)
        self.assertEqual(bestofn.pick_closest(replies, (0.3, 0.26), "either")[0], 0)  # tie: first

    def test_error_and_empty_replies_are_never_chosen_unless_all_are(self):
        replies = [{"error": {"code": "x"}}, chunk((0.8, 0.8)), {"nothing": 1}]
        self.assertEqual(bestofn.pick_closest(replies, (0.3, 0.26), "right")[0], 1)
        index, info = bestofn.pick_closest([{"error": "a"}, {"error": "b"}], (0, 0))
        self.assertEqual((index, info["reason"]), (0, "no_usable_reply"))


class FakeAgent:
    """A relay agent with a view policy, standing in for the supervisor."""

    stage, reason = "s", "r"

    def __init__(self, keep="all", arm="right"):
        self.view_policy = {"step": "s", "keep": keep, "target": "keep", "arm": arm}

    def decide(self, observation, goal, previous, history):
        return "Pick up the red cup."


METADATA = pack({"model": "mock-wallx"})
IDENTITY_MM = calibrate.Calibration(np.diag([0.001, 0.001, 1.0]), 0.0, [])  # pixel -> metres/1000


class RelayPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, backend, agent, **options):
        upstream = await serve(backend, "127.0.0.1", 0).__aenter__()
        uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
        defaults = dict(agent_every=1, verbose=False, upstream_retries=0, retry_delay=0,
                        first_request_timeout=2, request_timeout=2)
        defaults.update(options)
        relay = Harness(uri, {}, agent, **defaults)
        server = await serve(relay.handle, "127.0.0.1", 0).__aenter__()
        return upstream, server, f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"

    async def ask(self, local, frame=None):
        async with connect(local) as client:
            await client.recv()
            await client.send(pack(frame or observation(front=scene())))
            return await client.recv()

    async def test_best_of_n_forwards_the_closest_reply_byte_for_byte(self):
        winner = pack(chunk((0.31, 0.27)))
        replies = [pack(chunk((0.9, 0.9))), winner, pack(chunk((0.6, 0.1)))]
        counter = {"n": 0}

        async def backend(ws):
            number = counter["n"] = counter["n"] + 1
            await ws.send(METADATA)
            async for _ in ws:
                await ws.send(replies[number - 1])

        hooks = CupsHooks(calibration=IDENTITY_MM)
        agent = FakeAgent(keep="leftmost:1")
        agent.view_policy["target"] = "keep"
        upstream, server, local = await self.start(
            backend, agent, request_hook=hooks.request_hook,
            reply_selector=hooks.reply_selector, best_of_n=3)
        try:
            # the kept cup is the leftmost at pixel (100, 300) -> target (0.1, 0.3) metres
            got = await self.ask(local)
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)
        self.assertIn(got, replies)
        target = (0.1, 0.3)
        best = min(replies, key=lambda r: bestofn.distance_to_target(unpack(r), target, "right"))
        self.assertEqual(got, best)  # identical bytes, not a rebuilt chunk

    async def test_best_of_n_survives_failing_extra_connections_and_total_failure(self):
        counter = {"n": 0}
        good = pack(chunk((0.31, 0.27)))

        async def backend(ws):
            number = counter["n"] = counter["n"] + 1
            await ws.send(METADATA)
            async for _ in ws:
                if number == 1:
                    await ws.send(good)
                else:
                    await ws.close()  # the extra connections die without replying

        hooks = CupsHooks(calibration=IDENTITY_MM)
        upstream, server, local = await self.start(
            backend, FakeAgent(), request_hook=hooks.request_hook,
            reply_selector=hooks.reply_selector, best_of_n=3)
        try:
            self.assertEqual(await self.ask(local), good)
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)

        async def dead(ws):
            await ws.send(METADATA)
            async for _ in ws:
                await ws.close()

        upstream, server, local = await self.start(
            dead, FakeAgent(), request_hook=hooks.request_hook,
            reply_selector=hooks.reply_selector, best_of_n=3)
        try:
            self.assertEqual(unpack(await self.ask(local))["error"]["code"], "upstream_unavailable")
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)

    async def test_a_broken_selector_falls_back_to_the_primary_reply(self):
        first = pack(chunk((0.5, 0.5)))

        async def backend(ws):
            await ws.send(METADATA)
            async for _ in ws:
                await ws.send(first)

        def explode(replies, notes):
            raise RuntimeError("selector bug")

        upstream, server, local = await self.start(backend, FakeAgent(), reply_selector=explode,
                                                   best_of_n=2)
        try:
            self.assertEqual(await self.ask(local), first)
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)

    async def test_gray_out_edits_what_wallx_sees_and_the_recorder_keeps_both_frames(self):
        seen = []

        async def backend(ws):
            await ws.send(METADATA)
            async for frame in ws:
                seen.append(unpack(frame))
                await ws.send(pack(chunk((0.2, 0.2))))

        supervisor = StageSupervisor(DEFAULT_PLAN, Scripted("yes"), verify_every=1)
        hooks = CupsHooks(gray_out=True)
        with tempfile.TemporaryDirectory() as tmp:
            recorder = TrialRecorder(tmp, warn=lambda m: None,
                                     relay_args={"gray_out": True, "best_of_n": 1})
            upstream, server, local = await self.start(
                backend, supervisor, request_hook=hooks.request_hook, recorder=recorder)
            try:
                await self.ask(local)
            finally:
                await server.__aexit__(None, None, None)
                await upstream.__aexit__(None, None, None)

            sent = imaging.decode_rgb(seen[0]["observation"]["images"]["front"])
            self.assertGreater(saturation(sent[300, 100]), 0.5)   # step 1 keeps the leftmost cup
            self.assertLess(saturation(sent[260, 300]), 0.1)      # the middle cup was grayed
            self.assertEqual(seen[0]["instruction"], DEFAULT_PLAN.steps[0].instructions[0])
            folder = next(Path(tmp).glob("*/*"))
            edited = imaging.decode_rgb((folder / "frames" / "0000_front.jpg").read_bytes())
            original = imaging.decode_rgb((folder / "frames" / "0000_front_original.jpg").read_bytes())
            self.assertLess(saturation(edited[260, 300]), 0.1)
            self.assertGreater(saturation(original[260, 300]), 0.5)
            event = json.loads((folder / "events.jsonl").read_text())
            self.assertEqual(event["notes"]["grayed"], 2)
            self.assertEqual(event["stage"], "pick_left")
            self.assertEqual(json.loads((folder / "meta.json").read_text())["relay_args"]["gray_out"], True)
            # what the recorder wrote is exactly what the per-step report reads
            runs = steps_report.merge_runs(steps_report.load_trials(tmp), 180)
            row = steps_report.build_report(runs)[0]
            self.assertEqual((row["gray_out"], row["step"], row["reached"], row["yes"]),
                             (True, "pick_left", 1, 1))

    async def test_without_the_flag_wallx_sees_the_unedited_frame(self):
        seen = []

        async def backend(ws):
            await ws.send(METADATA)
            async for frame in ws:
                seen.append(unpack(frame))
                await ws.send(pack(chunk((0.2, 0.2))))

        hooks = CupsHooks(gray_out=False)
        upstream, server, local = await self.start(backend, FakeAgent(keep="leftmost:1"),
                                                   request_hook=hooks.request_hook)
        original = observation(front=scene())
        try:
            await self.ask(local, original)
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)
        self.assertEqual(seen[0]["observation"]["images"]["front"],
                         original["observation"]["images"]["front"])

    async def test_a_finished_supervisor_gets_an_error_reply_and_wallx_is_not_asked(self):
        asked = []

        async def backend(ws):
            await ws.send(METADATA)
            async for frame in ws:
                asked.append(frame)
                await ws.send(pack(chunk((0.2, 0.2))))

        class Finished(FakeAgent):
            no_action = True

        upstream, server, local = await self.start(backend, Finished())
        try:
            reply = unpack(await self.ask(local))
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)
        self.assertEqual(reply["error"]["code"], "task_complete")
        self.assertNotIn("actions", reply)   # never any arm values from us
        self.assertEqual(asked, [])

    async def test_failed_supervisor_does_not_request_motion_or_report_success(self):
        asked = []

        async def backend(ws):
            await ws.send(METADATA)
            async for frame in ws:
                asked.append(frame)
                await ws.send(pack(chunk((0.2, 0.2))))

        class Failed(FakeAgent):
            no_action = True
            stage = "failed"
            reason = "precondition_failed"

            def decide(self, *args):
                return "Stay still."

        upstream, server, local = await self.start(backend, Failed())
        try:
            reply = unpack(await self.ask(local))
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)
        self.assertEqual(reply["error"]["code"], "operator_required")
        self.assertNotIn("actions", reply)
        self.assertEqual(asked, [])

    async def test_recorder_keeps_the_request_and_reply_diagnostics(self):
        async def backend(ws):
            await ws.send(METADATA)
            async for _ in ws:
                reply = chunk((0.2, 0.2))
                reply.update(input_warnings=["image resized"], grip_check={"status": "ok"},
                             history={"L": 3})
                await ws.send(pack(reply))

        with tempfile.TemporaryDirectory() as tmp:
            recorder = TrialRecorder(tmp, frames=False, warn=lambda m: None)
            upstream, server, local = await self.start(backend, FakeAgent(), recorder=recorder)
            try:
                frame = observation(front=scene())
                frame.update(use_history=True, reset_history=False, policy_mode="act")
                await self.ask(local, frame)
            finally:
                await server.__aexit__(None, None, None)
                await upstream.__aexit__(None, None, None)
            event = json.loads((next(Path(tmp).glob("*/*")) / "events.jsonl").read_text())
        self.assertEqual(event["request_extras"],
                         {"use_history": True, "reset_history": False, "policy_mode": "act"})
        self.assertEqual(event["reply_extras"]["input_warnings"], ["image resized"])
        self.assertEqual(event["reply_extras"]["grip_check"], {"status": "ok"})

    async def test_a_hook_that_raises_never_stops_the_request(self):
        async def backend(ws):
            await ws.send(METADATA)
            async for _ in ws:
                await ws.send(pack(chunk((0.2, 0.2))))

        def boom(observation, agent):
            raise RuntimeError("hook bug")

        upstream, server, local = await self.start(backend, FakeAgent(), request_hook=boom)
        try:
            self.assertIn("actions", unpack(await self.ask(local)))
        finally:
            await server.__aexit__(None, None, None)
            await upstream.__aexit__(None, None, None)


class RunnerTests(unittest.TestCase):
    def test_best_of_n_requires_a_calibration_and_a_sane_n(self):
        for argv in (["--best-of-n", "3"], ["--best-of-n", "9", "--calibration", "x"],
                     ["--best-of-n", "0"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cups_run.parse(argv)

    def test_defaults_build_a_supervisor_with_everything_experimental_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            args, relay_argv = cups_run.parse(
                ["--progress-file", str(Path(tmp) / "p.json"), "--port", "8002"])
            supervisor, kwargs, meta, verifier = cups_run.build(args)
        self.assertEqual(relay_argv, ["--port", "8002"])  # relay flags pass through untouched
        self.assertEqual(kwargs, {"agent_error_closes": False})  # no hooks, no best-of-N
        self.assertEqual((meta["gray_out"], meta["best_of_n"]), (False, 1))
        self.assertIs(supervisor.verifier, verifier)

    def test_flags_turn_on_the_hooks_and_the_meta_records_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal = Path(tmp) / "cal.json"
            IDENTITY_MM.save(cal)
            args, _ = cups_run.parse(["--progress-file", str(Path(tmp) / "p.json"), "--gray-out",
                                      "--best-of-n", "2", "--calibration", str(cal)])
            _, kwargs, meta, _ = cups_run.build(args)
        self.assertEqual(kwargs["best_of_n"], 2)
        self.assertTrue(callable(kwargs["request_hook"]) and callable(kwargs["reply_selector"]))
        self.assertEqual((meta["gray_out"], meta["best_of_n"]), (True, 2))


class SyncGateTests(unittest.TestCase):
    def _plan(self):
        return StepPlan(goal="cover ball", context="red cup and tennis ball", steps=(
            Step(id="grasp", instructions=("Grasp cup.",), question="Held?",
                 min_seconds=2.0, budget_seconds=40.0,
                 state_done={"arm": "right_ee", "gripper_min": 0.30, "gripper_max": 0.62}),
            Step(id="cover", instructions=("Cover ball.",), question="Covered?",
                 min_seconds=2.0, budget_seconds=60.0,
                 state_lost={"arm": "right_ee", "goto": "grasp", "min_seconds": 4.0}),
        ))

    def _obs(self, rx=0.20, rz=0.10, rg=0.45, lx=0.01, lg=0.0):
        return {"observation": {
            "images": {"front": "ZmFrZQ==", "right_wrist": "ZmFrZQ=="},
            "state": {
                "right_ee": {"position": [rx, 0.0, rz], "gripper": rg},
                "left_ee": {"position": [lx, 0.0, 0.05], "gripper": lg},
            },
        }}

    def test_fast_path_anomaly_hard_override_and_hold(self):
        from demos.cups.verifier import GateDecision

        calls = []

        class FakeGate:
            available = True

            def inspect(self, obs, step, cur_instr, goal="", context="", trigger="", telemetry="", reference_images=None):
                calls.append(trigger)
                if trigger == "left_arm_intruding":
                    return GateDecision(
                        status="deviate", severity="hard", issue="left arm moving",
                        reset_history=True, override_instruction="STOP left arm! Use ONLY right gripper.",
                        hold_chunks=2,
                    )
                return GateDecision(status="ok")

        now = [0.0]
        sup = StageSupervisor(self._plan(), Verifier(), clock=lambda: now[0],
                              gate=FakeGate(), gate_every=5, gate_cooldown_s=2.0)
        # Chunk 1 & 2: fast-path pass-through, no gate calls
        self.assertEqual(sup.decide(self._obs(), "cover ball", "", []), "Grasp cup.")
        now[0] += 1.0
        self.assertEqual(sup.decide(self._obs(), "cover ball", "", ["a"]), "Grasp cup.")
        self.assertEqual(calls, [])

        # Chunk 3: left arm intrudes -> immediate sync gate + hard override + reset_history
        now[0] += 2.0
        instr = sup.decide(self._obs(lx=0.20, lg=0.30), "cover ball", "", ["a", "b"])
        self.assertEqual(calls, ["left_arm_intruding"])
        self.assertEqual(instr, "STOP left arm! Use ONLY right gripper.")
        self.assertTrue(sup.request_reset_history)
        sup.request_reset_history = False

        # Chunk 4: held for 2nd chunk without calling gate again
        now[0] += 1.0
        self.assertEqual(sup.decide(self._obs(), "cover ball", "", ["a", "b", "c"]),
                         "STOP left arm! Use ONLY right gripper.")
        self.assertEqual(calls, ["left_arm_intruding"])

        # Chunk 5 (after cooldown): hold expired -> re-checks, gets ok -> returns to base instruction
        now[0] += 3.0
        self.assertEqual(sup.decide(self._obs(), "cover ball", "", ["a", "b", "c", "d"]), "Grasp cup.")
        self.assertEqual(calls, ["left_arm_intruding", "hold_expired"])

    def test_gate_done_respects_physical_gripper_interlock(self):
        from demos.cups.verifier import GateDecision

        class AlwaysDoneGate:
            available = True

            def inspect(self, *args, **kwargs):
                return GateDecision(status="done")

        now = [0.0]
        sup = StageSupervisor(self._plan(), Verifier(), clock=lambda: now[0],
                              gate=AlwaysDoneGate(), gate_every=3, gate_cooldown_s=0.0)
        for i in range(3):
            now[0] += 2.0
            # Gripper empty (0.02) -> done must be blocked!
            sup.decide(self._obs(rg=0.02), "cover ball", "", ["x"] * i)
        self.assertEqual(sup.stage, "grasp")
        # Now gripper firmly holding cup (0.45) -> periodic gate done advances to cover
        for i in range(3):
            now[0] += 2.0
            sup.decide(self._obs(rg=0.45), "cover ball", "", ["x"] * (i + 3))
        self.assertEqual(sup.stage, "cover")

    def test_stage_arm_filter_holds_inactive_arm_and_releases_when_either(self):
        flt = cups_run._make_stage_arm_filter()
        obs0 = {
            "reset_history": True,
            "observation": {"state": {
                "left_ee": {"position": [-0.02, 0.25, 0.04], "rotation_rpy": [0.1, 0.2, 0.3], "gripper": 0.0},
                "right_ee": {"position": [0.02, -0.25, 0.04], "rotation_rpy": [0.0, 0.0, 0.0], "gripper": 0.0},
            }},
        }
        reply = {
            "actions": {
                "left_ee": {
                    "position": np.array([[0.20, 0.05, 0.15], [0.22, 0.04, 0.16]], dtype=np.float32),
                    "rotation_rpy": np.array([[1.0, 1.0, 1.0], [1.1, 1.1, 1.1]], dtype=np.float32),
                    "gripper": np.array([0.8, 0.9], dtype=np.float32),
                },
                "right_ee": {
                    "position": np.array([[0.30, -0.10, 0.12], [0.31, -0.05, 0.12]], dtype=np.float32),
                    "rotation_rpy": np.zeros((2, 3), dtype=np.float32),
                    "gripper": np.array([0.45, 0.45], dtype=np.float32),
                },
            }
        }
        agent = type("A", (), {"view_policy": {"step": "cover", "arm": "right"}})()
        out, info = flt(reply, obs0, agent)
        self.assertEqual(info["held_arm"], "left_ee")
        np.testing.assert_allclose(out["actions"]["left_ee"]["position"],
                                   [[-0.02, 0.25, 0.04], [-0.02, 0.25, 0.04]], atol=1e-6)
        np.testing.assert_allclose(out["actions"]["left_ee"]["gripper"], [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(out["actions"]["right_ee"]["position"][1], [0.31, -0.05, 0.12], atol=1e-6)

        agent.view_policy = {"step": "bimanual", "arm": "either"}
        out2, info2 = flt(reply, obs0, agent)
        self.assertIsNone(out2)
        self.assertEqual(info2, {})


class MoodPlanTests(unittest.TestCase):
    def test_mood_v2_plan_loads_with_valid_fallbacks(self):
        plan = load_plan(Path(__file__).resolve().parents[1] / "demo_1_mood_on_the_rocks" / "plans"
                         / "mood_on_the_rocks_v2.json")
        ids = [step.id for step in plan.steps]
        self.assertEqual(ids[:3], ["grasp_can", "align", "pour"])
        self.assertEqual(plan.steps[2].precondition_goto, "align")
        self.assertTrue(all(step.arm in ("right", "either") for step in plan.steps))


class PhaseDoneTests(unittest.TestCase):
    """Pour done = wrist tilted then upright again; place done = held then released (robot state only)."""

    def _drive(self, rule, readings, min_seconds=0.0):
        from types import SimpleNamespace
        step = Step(id="s", instructions=("x",), question="q", min_seconds=min_seconds, state_done=rule)
        fake = SimpleNamespace(_events=[], _previous_skipped=lambda run: False, _last_cv=None)
        fake._check_phase_done = lambda *a: StageSupervisor._check_phase_done(fake, *a)
        run = {"t0": 0.0}
        out = []
        for i, (roll_deg, grip) in enumerate(readings):
            obs = {"observation": {"state": {"right_ee": {
                "position": [0.2, 0.0, 0.1], "rotation_rpy": [math.radians(roll_deg), 0.0, 0.0],
                "gripper": grip}}}}
            out.append(StageSupervisor._check_state_done(fake, run, step, obs, float(i)))
        return out

    POUR = {"mode": "tilt_then_upright", "arm": "right_ee", "axis": "roll", "tilt_deg": 30,
            "upright_deg": 15, "confirmations": 2}

    def test_pour_is_done_only_after_a_tilt_and_a_return(self):
        out = self._drive(self.POUR, [(2, .4), (5, .4), (-43, .4), (-36, .4), (-5, .4), (-4, .4)])
        self.assertEqual(out, [False, False, False, False, False, True])

    def test_never_tilted_never_done(self):
        self.assertFalse(any(self._drive(self.POUR, [(2, .4)] * 8)))

    def test_a_single_upright_reading_is_not_enough(self):
        out = self._drive(self.POUR, [(-40, .4), (-5, .4), (-35, .4), (-5, .4)])
        self.assertEqual(out, [False, False, False, False])

    REL = {"mode": "release", "arm": "right_ee", "holding_min": 0.18, "open_below": 0.08, "confirmations": 2}

    def test_release_needs_holding_first_then_open(self):
        out = self._drive(self.REL, [(0, 0.0), (0, 0.0), (0, .4), (0, .4), (0, 0.05), (0, 0.02)])
        self.assertEqual(out, [False, False, False, False, False, True])

    def test_min_seconds_is_respected(self):
        out = self._drive(self.POUR, [(-40, .4), (-5, .4), (-4, .4)], min_seconds=10.0)
        self.assertFalse(any(out))


class EitherArmStateTests(unittest.TestCase):
    RULE = {"arm": "either", "gripper_min": 0.15, "gripper_max": 1.2, "min_lift_z": 0.025,
            "min_z": 0.06, "confirmations": 2}

    def _drive(self, readings):
        from types import SimpleNamespace
        step = Step(id="spoon", instructions=("x",), question="q", min_seconds=0.0, state_done=self.RULE)
        fake = SimpleNamespace(_events=[], _previous_skipped=lambda run: False, _last_cv=None)
        fake._check_phase_done = lambda *a: StageSupervisor._check_phase_done(fake, *a)
        fake._check_state_done = lambda *a: StageSupervisor._check_state_done(fake, *a)
        run, out = {"t0": 0.0}, []
        for i, (lz, lg, rz, rg) in enumerate(readings):
            obs = {"observation": {"state": {
                "left_ee": {"position": [0, 0, lz], "rotation_rpy": [0, 0, 0], "gripper": lg},
                "right_ee": {"position": [0, 0, rz], "rotation_rpy": [0, 0, 0], "gripper": rg}}}}
            out.append(StageSupervisor._check_state_done(fake, run, step, obs, float(i)))
        return out

    def test_either_arm_holding_and_lifted_counts(self):
        up = [(0.005, 0, 0.005, 0), (0.005, 0, 0.01, 0.6), (0.005, 0, 0.09, 0.6), (0.005, 0, 0.09, 0.6)]
        self.assertEqual(self._drive(up), [False, False, False, True])
        left = [(0.005, 0, 0.005, 0), (0.01, 0.6, 0.005, 0), (0.09, 0.6, 0.005, 0), (0.09, 0.6, 0.005, 0)]
        self.assertEqual(self._drive(left), [False, False, False, True])

    def test_squeezing_nothing_does_not_count(self):
        sq = [(0.005, 0, 0.005, 0), (0.005, 0, 0.01, 1.45), (0.005, 0, 0.09, 1.45), (0.005, 0, 0.09, 1.45)]
        self.assertFalse(any(self._drive(sq)))


class VisionConfirmTests(unittest.TestCase):
    """The robot-state rule fires first; then the vision check must confirm (or say no and re-open)."""

    def _setup(self, max_repours=1, grace=8.0):
        from types import SimpleNamespace
        rule = {"mode": "tilt_then_upright", "vision_confirm": {"grace_seconds": grace, "max_repours": max_repours}}
        step = Step(id="pour", instructions=("x",), question="q", state_done=rule)
        fake = SimpleNamespace(_events=[])
        run = {"t0": 0.0, "streak": 0}
        call = lambda state_done, now: StageSupervisor._vision_confirmed(fake, run, step, state_done, now)
        return fake, run, call

    def test_waits_for_vision_after_the_state_rule(self):
        fake, run, call = self._setup()
        self.assertFalse(call(False, 1.0))
        self.assertFalse(call(True, 2.0))          # state fired, no vision yet
        self.assertFalse(call(False, 3.0))
        run["streak"] = 2
        self.assertTrue(call(False, 4.0))          # vision said yes twice

    def test_advances_after_the_grace_period_without_an_answer(self):
        fake, run, call = self._setup(grace=8.0)
        call(True, 2.0)
        self.assertFalse(call(False, 9.0))
        self.assertTrue(call(False, 10.5))

    def test_a_no_reopens_the_step_once(self):
        fake, run, call = self._setup(max_repours=1)
        call(True, 2.0)
        run["last_answer"] = ("no", 3.0)
        self.assertFalse(call(False, 3.5))
        self.assertEqual(run["repours"]["pour"], 1)
        self.assertTrue(any(e["event"] == "repour" for e in fake._events))
        call(True, 6.0)                              # tilted and upright again
        run["last_answer"] = ("no", 7.0)
        self.assertFalse(call(False, 7.5))           # no second repour: waits for the grace period
        self.assertEqual(run["repours"]["pour"], 1)
        self.assertTrue(call(False, 15.0))

    def test_plan_without_vision_confirm_is_untouched(self):
        from types import SimpleNamespace
        step = Step(id="p", instructions=("x",), question="q", state_done={"mode": "release"})
        self.assertTrue(StageSupervisor._vision_confirmed(SimpleNamespace(_events=[]), {"t0": 0.0, "streak": 0}, step, True, 1.0))


class VisionEvidenceTests(unittest.TestCase):
    """Evidence mode: one earlier "yes" is enough even if later answers say no (a pour is short)."""

    def _setup(self, max_repours=1):
        from types import SimpleNamespace
        rule = {"mode": "tilt_then_upright", "vision_confirm": {"grace_seconds": 6.0, "max_repours": max_repours, "evidence_yes": 1}}
        step = Step(id="pour", instructions=("x",), question="q", state_done=rule)
        fake = SimpleNamespace(_events=[])
        run = {"t0": 0.0, "streak": 0}
        return fake, run, (lambda sd, now: StageSupervisor._vision_confirmed(fake, run, step, sd, now))

    def test_an_earlier_yes_counts_after_the_state_rule(self):
        fake, run, call = self._setup()
        run["yes_seen"] = {"pour@0.0": 1}
        run["streak"] = 0                            # later "no" answers reset the streak
        self.assertTrue(call(True, 5.0))

    def test_no_evidence_repours_once_after_the_grace_then_moves_on(self):
        fake, run, call = self._setup(max_repours=1)
        self.assertFalse(call(True, 5.0))
        self.assertFalse(call(False, 10.0))
        self.assertFalse(call(False, 11.5))          # grace over: first miss re-opens the step
        self.assertEqual(run["repours"]["pour"], 1)
        self.assertFalse(call(True, 20.0))           # state rule fires again
        self.assertTrue(call(False, 26.5))           # second miss: give up and advance

    def test_collect_counts_yes_answers_cumulatively(self):
        from concurrent.futures import Future
        from types import SimpleNamespace
        step = Step(id="pour", instructions=("x",), question="q", min_seconds=0.0,
                    state_done={"mode": "tilt_then_upright", "vision_confirm": {"evidence_yes": 1}})
        fake = SimpleNamespace(_events=[], _pending=None, unsure_resets=True)
        run = {"t0": 0.0, "streak": 0, "attempt": 0}
        for answer in ("yes", "no"):
            future = Future(); future.set_result(Verdict(answer, "r", 1.0))
            fake._pending = {"future": future, "step": "pour", "attempt": 0, "kind": "check"}
            StageSupervisor._collect(fake, run, step, {"observation": {"state": {}}}, 3.0)
        self.assertEqual(run["streak"], 0)
        self.assertEqual(run["yes_seen"]["pour@0.0"], 1)


class VerifierTokenTests(unittest.TestCase):
    def test_default_and_env_max_tokens(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"AGENT_CHAT_URL": "http://x", "AGENT_MODEL": "m"}, clear=False):
            os.environ.pop("AGENT_MAX_TOKENS", None)
            self.assertEqual(Verifier.from_env().max_tokens, 800)
            os.environ["AGENT_MAX_TOKENS"] = "700"
            self.assertEqual(Verifier.from_env().max_tokens, 700)


class TruncatedReplyTests(unittest.TestCase):
    def test_answer_is_salvaged_from_a_reply_cut_off_by_max_tokens(self):
        got = extract_json('{"answer":"yes","reason":"The right gripper holds the can tilted rough')
        self.assertEqual(got["answer"], "yes")
        self.assertIn("truncated", got["reason"])
        self.assertIsNone(extract_json('{"reason":"no answer key here'))
        self.assertIsNone(extract_json(""))


class UnscrewThenPourPlanTests(unittest.TestCase):
    def test_plan_is_vision_gated_with_a_fallback_to_the_pour(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "unscrew_then_pour_white.json")
        unscrew, pour = plan.steps
        self.assertEqual(unscrew.instructions[0], "Hold the bottle in the air and unscrew the cap.")
        self.assertEqual(pour.instructions[0], "Pour the bottle into the white cup.")
        self.assertIn("cap", unscrew.question)
        self.assertEqual((unscrew.on_timeout, unscrew.confirmations), ("skip", 2))     # a failed unscrew still goes on to the pour
        self.assertEqual(unscrew.budget_seconds, 240)                                   # a fallback only: the vision agent checks all the time
        self.assertGreaterEqual(pour.budget_seconds, 240)                                # and the pour still gets its time in 480 s


class UnscrewOnlyPlanTests(unittest.TestCase):
    def test_isolated_unscrew_has_one_step_and_no_cup(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "unscrew_only.json")
        self.assertEqual(len(plan.steps), 1)
        step = plan.steps[0]
        self.assertEqual(step.instructions, ("Hold the bottle with one arm and then twist the cap with the other.",))
        self.assertIn("cap", step.question)
        self.assertNotIn("cup", json.dumps([step.instructions, step.question, plan.context]).lower())
        self.assertEqual((step.budget_seconds, step.confirmations), (240, 2))
    def test_hands_variant_uses_thermos_mood_wording(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "unscrew_only_hands.json")
        self.assertEqual(plan.steps[0].instructions, ("Hold the bottle with one hand and twist the cap with the other hand to unscrew it.",))
        self.assertNotIn("cup", json.dumps([plan.steps[0].instructions, plan.steps[0].question, plan.context]).lower())
    def test_hands_chain_is_the_two_known_good_wordings(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "unscrew_then_pour_hands.json")
        self.assertEqual([s.id for s in plan.steps], ["unscrew", "pour"])
        self.assertEqual(plan.steps[0].instructions, ("Hold the bottle with one hand and twist the cap with the other hand to unscrew it.",))
        self.assertEqual(plan.steps[1].instructions, ("Pour the bottle into the white cup.",))
    def test_ccw_variants_say_counterclockwise_and_keep_the_pour(self):
        base = Path(__file__).resolve().parent / "plans"
        want = "Hold the bottle with one hand and twist the cap counterclockwise with the other hand to unscrew it."
        self.assertEqual(load_plan(base / "unscrew_only_ccw.json").steps[0].instructions, (want,))
        chain = load_plan(base / "unscrew_then_pour_ccw.json")
        self.assertEqual(chain.steps[0].instructions, (want,))
        self.assertEqual(chain.steps[1].instructions, ("Pour the bottle into the white cup.",))


class UnscrewPourStirPlanTests(unittest.TestCase):
    def test_four_steps_and_the_pour_cannot_be_cut_short_by_a_tilt_read(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "unscrew_pour_stir.json")
        self.assertEqual([s.id for s in plan.steps], ["unscrew", "pour", "spoon_in", "stir"])
        self.assertEqual(plan.steps[1].instructions, ("Pour the bottle into the white cup.",))
        self.assertEqual(plan.steps[1].state_done["mode"], "tilt_then_upright")
        self.assertEqual(plan.steps[2].instructions, ("Put the black spoon into the white cup.",))
        self.assertIn("one hand holds the cup", plan.steps[3].instructions[0])
        self.assertIn("black spoon", plan.steps[3].instructions[0])
    def test_stir_wording_variants(self):
        base = Path(__file__).resolve().parent / "plans"
        want = ("Hold the white cup with one hand and stir the black spoon in the cup with the other hand.",)
        self.assertEqual(load_plan(base / "stir_only.json").steps[0].instructions, want)
        chain = load_plan(base / "unscrew_pour_stir_b.json")
        self.assertEqual([s.id for s in chain.steps], ["unscrew", "pour", "spoon_in", "stir"])
        self.assertEqual(chain.steps[3].instructions, want)
    def test_spoon_then_stir_has_only_the_two_spoon_steps(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "spoon_then_stir.json")
        self.assertEqual([s.id for s in plan.steps], ["spoon_in", "stir"])
        self.assertEqual(plan.steps[0].instructions, ("Put the black spoon into the white cup.",))
        self.assertEqual(plan.steps[1].instructions, ("Hold the white cup with one hand and stir the black spoon in the cup with the other hand.",))
        self.assertNotIn("bottle", json.dumps([plan.context, [s.instructions for s in plan.steps]]).lower())
    def test_plain_stir_variant_does_not_mention_holding(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "spoon_then_stir_plain.json")
        self.assertEqual([s.id for s in plan.steps], ["spoon_in", "stir"])
        self.assertEqual(plan.steps[1].instructions, ("Stir the white cup with the black spoon.",))
        self.assertNotIn("hold", json.dumps([s.instructions for s in plan.steps]).lower())
    def test_hold_spoon_stir_is_one_step(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "hold_spoon_stir.json")
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].instructions, ("Hold the black spoon and stir it in the white cup.",))
    def test_plain_spoon_variant_names_no_colour(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "hold_plain_spoon_stir.json")
        self.assertEqual(plan.steps[0].instructions, ("Hold the spoon and stir it in the white cup.",))
        self.assertNotIn("black", json.dumps([plan.context, plan.steps[0].instructions, plan.steps[0].question]).lower())


class FullChainPlanTests(unittest.TestCase):
    def test_unscrew_pour_stir_with_stir_last_and_budgets_that_leave_time_for_it(self):
        plan = load_plan(Path(__file__).resolve().parent / "plans" / "full_chain.json")
        self.assertEqual([s.id for s in plan.steps], ["unscrew", "pour", "stir"])
        self.assertEqual(plan.steps[0].instructions, ("Hold the bottle with one hand and twist the cap counterclockwise with the other hand to unscrew it.",))
        self.assertEqual(plan.steps[1].instructions, ("Pour the bottle into the white cup.",))
        self.assertEqual(plan.steps[2].instructions, ("Hold the spoon and stir it in the white cup.",))
        self.assertEqual(plan.steps[1].state_done["mode"], "tilt_then_upright")
        self.assertLess(plan.steps[0].budget_seconds + plan.steps[1].budget_seconds, 470 - 150)
        self.assertNotIn("black spoon", json.dumps(plan.context))
    def test_v2_changes_only_the_stir_wording(self):
        base = Path(__file__).resolve().parent / "plans"
        v1, v2 = load_plan(base / "full_chain.json"), load_plan(base / "full_chain_v2.json")
        self.assertEqual([s.instructions for s in v1.steps[:2]], [s.instructions for s in v2.steps[:2]])
        self.assertEqual(v2.steps[2].instructions, ("Hold the white cup and hold the spoon and stir the spoon in the cup.",))
        self.assertEqual(v2.steps[2].id, "stir")


if __name__ == "__main__":
    unittest.main()

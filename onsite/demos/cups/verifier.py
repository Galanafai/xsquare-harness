"""Narrow yes/no questions to any OpenAI-compatible vision model.

The vision model never plans and never touches the arms. It answers one question
about what is visible right now: yes, no or unsure. Rules, each fixing a real
failure of the example harness or of Groq's free tier:

* Any failure (timeout, HTTP error, bad JSON, empty reply, missing image) returns
  "unsure". ``check`` never raises, so it can never close the robot session.
* JSON wrapped in code fences or in prose is accepted.
* Images are downscaled before upload to keep latency and token use down.
* A User-Agent is sent: Cloudflare in front of Groq rejects Python's default one.
* ``max_tokens`` is always set (800; 150 and 400 cut Sonnet 5.5 off on hard frames): the free tier rejects requests without it.

Settings come from the harness's own env vars: AGENT_CHAT_URL, AGENT_MODEL,
AGENT_API_KEY (never logged), plus optional AGENT_TIMEOUT and
AGENT_REASONING_EFFORT.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from demos.cups.imaging import downscale_b64

ANSWERS = ("yes", "no", "unsure")
USER_AGENT = "bright-2026-harness/0.1"

SYSTEM_PROMPT = """You check the state of a robot tabletop task from camera images.
The "front" camera is fixed and faces the robot. The "right_wrist" camera is mounted on the
right gripper and shows what that gripper holds.
Answer only the question asked, about what is visible right now.
If the view is blocked or you cannot tell, answer "unsure". Never guess "yes".
Reply with JSON only: {"answer": "yes" | "no" | "unsure", "reason": "<one short sentence>"}"""


@dataclass
class Verdict:
    answer: str  # yes | no | unsure
    reason: str = ""
    latency_ms: float = 0.0
    error: str = ""  # set when we fell back to "unsure" because of a failure

    @property
    def yes(self):
        return self.answer == "yes"


def extract_json(text):
    """First JSON object in a model reply, tolerating code fences and prose."""
    if not text:
        return None
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = [fenced.group(1)] if fenced else []
    candidates.append(text)
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    for match in re.finditer(r"\{[^{}]*\}", text, re.DOTALL):
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            continue
    # A reply cut off by max_tokens can still carry the answer: {"answer":"yes","reason":"The grip...
    salvage = re.search(r'"answer"\s*:\s*"(yes|no|unsure)"', text, re.IGNORECASE)
    if salvage:
        reason = re.search(r'"reason"\s*:\s*"([^"]*)', text)
        return {"answer": salvage.group(1).lower(), "reason": (reason.group(1) if reason else "") + " [truncated reply]"}
    return None


def normalize_answer(value):
    answer = str(value or "").strip().lower()
    if answer in ("true", "y"):
        return "yes"
    if answer in ("false", "n"):
        return "no"
    return answer if answer in ANSWERS else "unsure"


class Verifier:
    def __init__(self, url="", model="", key="", timeout=10.0, max_tokens=800,
                 cameras=("front",), image_max_side=512, reasoning_effort="", extra_body=None):
        self.url, self.model, self.key = url, model, key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.cameras, self.image_max_side = tuple(cameras), image_max_side
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body or {})

    @classmethod
    def from_env(cls, **overrides):
        env = os.environ
        settings = dict(url=env.get("AGENT_CHAT_URL", ""), model=env.get("AGENT_MODEL", ""),
                        key=env.get("AGENT_API_KEY", ""),
                        timeout=float(env.get("AGENT_TIMEOUT", 10)),
                        max_tokens=int(env.get("AGENT_MAX_TOKENS", 800)),
                        reasoning_effort=env.get("AGENT_REASONING_EFFORT", ""))
        settings.update(overrides)
        return cls(**settings)

    @property
    def available(self):
        return bool(self.url and self.model)

    def check(self, question, observation, context="", reference_images=None):
        """Ask one question about the scene in ``observation``. Never raises."""
        started = time.monotonic()
        if not self.available:
            return Verdict("unsure", "vision check not configured", 0.0, error="not_configured")
        try:
            text = self._post(self._body(question, observation, context, reference_images=reference_images))
            parsed = extract_json(text)
            if parsed is None:
                return Verdict("unsure", "unparseable reply", _ms(started),
                               error=f"unparseable: {text[:100]!r}")
            return Verdict(normalize_answer(parsed.get("answer")),
                           str(parsed.get("reason", ""))[:300], _ms(started))
        except urllib.error.HTTPError as error:
            # The body says WHY (bad model id, rate limit, blocked client). It never
            # contains our key.
            return Verdict("unsure", f"HTTP {error.code}", _ms(started),
                           error=f"http_{error.code}: {_error_body(error)}")
        except Exception as error:  # noqa: BLE001 - the check must never raise
            return Verdict("unsure", type(error).__name__, _ms(started),
                           error=type(error).__name__)

    # ----------------------------------------------------------------- internals
    def _body(self, question, observation, context, reference_images=None):
        text = f"Question: {question}"
        if context:
            text = f"Scene context: {context}\n{text}"
        content = [{"type": "text", "text": text}]
        if reference_images:
            for name, img in reference_images.items():
                small = downscale_b64(img, self.image_max_side)
                content.append({"type": "text", "text": f"camera: {name}_start (INITIAL scene before robot moved, for reference only)"})
                content.append({"type": "image_url",
                                "image_url": {"url": "data:image/jpeg;base64," + small}})
        images = observation["observation"]["images"]
        for name in self.cameras:
            small = downscale_b64(images[name], self.image_max_side)
            suffix = " (CURRENT)" if reference_images else ""
            content.append({"type": "text", "text": f"camera: {name}{suffix}"})
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + small}})
        body = {"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": content}]}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        body.update(self.extra_body)
        return body

    def _post(self, body):
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        return result["choices"][0]["message"].get("content") or ""


def _error_body(error, limit=200):
    try:
        return error.read().decode("utf-8", "replace")[:limit]
    except Exception:  # noqa: BLE001
        return ""


def _ms(started):
    return round((time.monotonic() - started) * 1000, 1)


DIRECTOR_SYSTEM_PROMPT = """You are a real-time robot manipulation coach guiding a VLA policy.
The goal is for the RIGHT gripper alone to carry the inverted red cup over the yellow-green tennis ball, lower it straight down to cover the ball, and release it once the rim rests on the table.
Look at the CURRENT front and right_wrist camera images and diagnose why the robot has not finished yet.
Then output ONE short, concrete, POSITIVE English instruction (max 20 words) for the right gripper's immediate next sub-action:
- If the cup is too low to clear the ball: tell the right gripper to lift the red cup higher before moving over the tennis ball.
- If the cup is held to the right/side of the ball: tell the right gripper to move the red cup directly above the yellow-green tennis ball.
- If the cup is already centered above the ball: tell the right gripper to lower the red cup straight down over the tennis ball and release it on the table.
- NEVER tell the robot to hand over or use the left arm, and avoid mentioning the left arm at all.
- Never include negatives like "do not" or "without".
Reply with JSON only: {"instruction": "<short positive command>", "reason": "<brief visual diagnosis>"}"""


@dataclass
class Directive:
    instruction: str = ""
    reason: str = ""
    latency_ms: float = 0.0
    error: str = ""


class InstructionDirector:
    """Async VLM coach that refines the VLA instruction when a step stalls. Never raises."""

    def __init__(self, url="", model="", key="", timeout=12.0, max_tokens=180,
                 cameras=("front", "right_wrist"), image_max_side=512):
        self.url, self.model, self.key = url, model, key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.cameras, self.image_max_side = tuple(cameras), image_max_side

    @property
    def available(self):
        return bool(self.url and self.model)

    def suggest(self, observation, step_id, current_instruction, goal="", hint=""):
        started = time.monotonic()
        if not self.available:
            return Directive(error="not_configured")
        try:
            text = (f"Goal: {goal}\nStage: {step_id}\nCurrent instruction: {current_instruction}\n"
                    f"Diagnostic hint: {hint or 'taking too long; refine the next action'}")
            content = [{"type": "text", "text": text}]
            images = observation["observation"]["images"]
            for name in self.cameras:
                if name not in images:
                    continue
                small = downscale_b64(images[name], self.image_max_side)
                content.append({"type": "text", "text": f"camera: {name} (CURRENT)"})
                content.append({"type": "image_url",
                                "image_url": {"url": "data:image/jpeg;base64," + small}})
            body = {
                "model": self.model, "temperature": 0.1, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": DIRECTOR_SYSTEM_PROMPT},
                             {"role": "user", "content": content}],
            }
            headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            req = urllib.request.Request(self.url, json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.load(resp)
            raw = result["choices"][0]["message"].get("content") or ""
            parsed = extract_json(raw)
            if not parsed or not isinstance(parsed.get("instruction"), str):
                return Directive(latency_ms=_ms(started), error=f"unparseable: {raw[:80]!r}")
            instr = " ".join(parsed["instruction"].split()).strip()
            if not instr or len(instr) > 220:
                return Directive(latency_ms=_ms(started), error="invalid_instruction_length")
            return Directive(instruction=instr, reason=str(parsed.get("reason", ""))[:240],
                             latency_ms=_ms(started))
        except Exception as error:  # noqa: BLE001 - never break the robot loop
            return Directive(latency_ms=_ms(started), error=type(error).__name__)


SYNC_GATE_SYSTEM_PROMPT = """You are a strict, real-time visual supervisor gating a robot VLA policy.
Follow the Overall goal, Scene context, Current stage, and Stage completion question provided in the user prompt.

You are called at synchronous checkpoints. Most of the time, if the active arm is making reasonable progress toward the current stage goal, reply status="ok" so the policy runs smoothly.
HOWEVER, the VLA has strong bad pretraining habits (reaching in with the unused arm to hand over, stalling at home, drifting away from the target, tilting/pouring before aligning over the cup, or dropping the object).

When you see a problem, intervene FIRMLY:
- status="ok": progress looks fine. Leave override_instruction="" and reset_history=false. NOTE: If the inactive arm is parked motionless off to the side, do NOT flag a deviation—focus on the active gripper's progress toward the stage goal.
- status="deviate":
  - severity="hard" + reset_history=true: use whenever the active gripper is idle/stuck at home with elapsed > 8s (regardless of trigger—NEVER return "ok" if it is just sitting at home!), when the unused arm actively reaches in to interfere, when pouring/tilting starts before the bottle spout is aligned over the cup opening, or when the robot is clearly doing the wrong thing. Write a stern, unmistakable, imperative English command (max 25 words) for the immediate corrective action.
  - severity="soft" + reset_history=false: use for spatial alignment corrections (judge BOTH left/right AND depth closer/further using object shadows on the table).
- status="done": ONLY when the Stage completion question is unmistakably satisfied in the images.
- status="lost": use ONLY in a post-grasp stage if the gripper dropped the held object back onto the table before completing the stage.

Reply with JSON only:
{"status": "ok|deviate|done|lost", "severity": "none|soft|hard", "issue": "<short diagnosis>", "reset_history": false, "override_instruction": "", "hold_chunks": 3}"""


@dataclass
class GateDecision:
    status: str = "ok"
    severity: str = "none"
    issue: str = ""
    reset_history: bool = False
    override_instruction: str = ""
    hold_chunks: int = 3
    latency_ms: float = 0.0
    error: str = ""


class SyncGateJudge:
    """Synchronous VLM checkpoint judge: pass-through when ok, stern hard-override on deviation."""

    def __init__(self, url="", model="", key="", timeout=12.0, max_tokens=220,
                 cameras=("front", "right_wrist"), image_max_side=512):
        self.url, self.model, self.key = url, model, key
        self.timeout, self.max_tokens = timeout, max_tokens
        self.cameras, self.image_max_side = tuple(cameras), image_max_side

    @property
    def available(self):
        return bool(self.url and self.model)

    def inspect(self, observation, step, current_instruction, goal="", context="",
                trigger="periodic", telemetry="", reference_images=None):
        started = time.monotonic()
        if not self.available:
            return GateDecision(status="error", error="not_configured")
        try:
            text = (
                f"Overall goal: {goal}\n"
                f"Scene context: {context}\n"
                f"Current stage: {step.id}\n"
                f"Stage completion question: {step.question}\n"
                f"Current instruction: {current_instruction}\n"
                f"Checkpoint trigger: {trigger}\n"
                f"Telemetry: {telemetry}"
            )
            content = [{"type": "text", "text": text}]
            if reference_images:
                for name in self.cameras:
                    if name not in reference_images:
                        continue
                    small = downscale_b64(reference_images[name], self.image_max_side)
                    content.append({"type": "text", "text": f"camera: {name} (INITIAL start frame)"})
                    content.append({"type": "image_url",
                                    "image_url": {"url": "data:image/jpeg;base64," + small}})
            images = observation["observation"]["images"]
            for name in self.cameras:
                if name not in images:
                    continue
                small = downscale_b64(images[name], self.image_max_side)
                content.append({"type": "text", "text": f"camera: {name} (CURRENT)"})
                content.append({"type": "image_url",
                                "image_url": {"url": "data:image/jpeg;base64," + small}})
            body = {
                "model": self.model, "temperature": 0.0, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": SYNC_GATE_SYSTEM_PROMPT},
                             {"role": "user", "content": content}],
            }
            headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
            if self.key:
                headers["Authorization"] = "Bearer " + self.key
            req = urllib.request.Request(self.url, json.dumps(body).encode(), headers=headers)
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                result = json.load(resp)
            raw = result["choices"][0]["message"].get("content") or ""
            parsed = extract_json(raw)
            if not parsed or not isinstance(parsed.get("status"), str):
                return GateDecision(status="error", latency_ms=_ms(started),
                                    error=f"unparseable: {raw[:80]!r}")
            status = parsed["status"].strip().lower()
            if status not in ("ok", "deviate", "done", "lost"):
                status = "ok"
            severity = str(parsed.get("severity", "none")).strip().lower()
            if severity not in ("none", "soft", "hard"):
                severity = "soft" if status == "deviate" else "none"
            instr = " ".join(str(parsed.get("override_instruction") or "").split()).strip()
            if len(instr) > 260:
                instr = instr[:260]
            try:
                hold = int(parsed.get("hold_chunks", 3))
            except (TypeError, ValueError):
                hold = 3
            hold = max(1, min(6, hold))
            return GateDecision(
                status=status,
                severity=severity,
                issue=str(parsed.get("issue", ""))[:240],
                reset_history=bool(parsed.get("reset_history", False)),
                override_instruction=instr,
                hold_chunks=hold,
                latency_ms=_ms(started),
            )
        except Exception as error:  # noqa: BLE001 - never break the robot loop
            return GateDecision(status="error", latency_ms=_ms(started), error=type(error).__name__)

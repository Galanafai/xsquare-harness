#!/usr/bin/env python3
"""Sync Desktop client -> vision agent -> WALLX WebSocket example.

WebUI owns the robot session and stopping. This example only changes the
instruction in an observation; it forwards metadata and action replies intact.
"""

import argparse
import asyncio
import base64
from collections import deque
import json
import os
from pathlib import Path
from types import SimpleNamespace
import time
import urllib.request

import msgpack
import msgpack_numpy
import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, WebSocketException


WALLX_URL = os.environ.get("WALLX_ENDPOINT", "wss://maas-api.x2robot.com/v1/vla/wallx")
MAX_FRAME_BYTES = 32 * 1024 * 1024


def unpack(frame):
    if not isinstance(frame, bytes):
        raise ValueError("WALLX protocol requires a binary MessagePack frame")
    return msgpack.unpackb(frame, raw=False, object_hook=msgpack_numpy.decode)


def pack(value):
    return msgpack.packb(value, default=msgpack_numpy.encode, use_bin_type=True)


def instruction_text(value):
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("Expected a non-empty string instruction")


def session_key(text):
    """Normalize a goal so whitespace or case changes do not reset a session.

    A staged planner counts requests per session. If the WebUI re-sends the
    same task text with different spacing or casing, an exact comparison would
    clear the history every cycle and the schedule would restart forever.
    """
    return " ".join(text.split()).casefold()


VIEW_NAMES = ("front", "left_wrist", "right_wrist")


def drop_extra_views(request):
    """Keep only the three documented camera views; return True if anything was removed.

    The participant guide requires exactly front/left_wrist/right_wrist, and the
    deployed service rejects a request with an unexpected view. A WebUI build
    that also sends ``closeup`` would therefore fail every cycle; this is the
    opt-in repair for that case. The request is otherwise untouched.
    """
    observation = request.get("observation")
    images = observation.get("images") if isinstance(observation, dict) else None
    if not isinstance(images, dict):
        return False
    extra = [name for name in images if name not in VIEW_NAMES]
    for name in extra:
        images.pop(name)
    return bool(extra)


def _view_schema(value):
    """Describe one camera payload without copying it into the log."""
    if isinstance(value, bytes):
        return {"type": "bytes", "bytes": len(value)}
    if isinstance(value, str):
        return {
            "type": "str",
            "chars": len(value),
            "data_url": value.startswith("data:image/"),
            "jpeg_prefix": value.startswith("/9j/4AAQ"),
        }
    return {"type": type(value).__name__}


def frame_schema(request):
    """Summarise one client frame for the on-site unknowns, never its images.

    The station runbook needs four facts from a single passthrough cycle: the
    instruction the WebUI sends, the image encoding (base64 string vs raw JPEG
    bytes), whether extra views are present, and which RTC fields the client
    fills. This returns only lengths, key names and scalar flags so the log can
    be kept and shared.
    """
    observation = request.get("observation")
    observation = observation if isinstance(observation, dict) else {}
    images = observation.get("images")
    images = images if isinstance(images, dict) else {}
    state = observation.get("state")
    state = state if isinstance(state, dict) else {}
    rtc = {}
    for field in RTC_FIELDS + (RTC_S_MODEL,):
        if field not in request:
            continue
        value = request[field]
        if field == "prev_action_chunk" and isinstance(value, np.ndarray):
            rtc[field] = {"array_shape": list(value.shape)}
        elif field == "prev_action_chunk" and isinstance(value, dict):
            rtc[field] = {"arms": sorted(value)}
        else:
            rtc[field] = value
    known = {"embodiment", "normalization", "instruction", "observation",
             "use_rtc", "inference_delay", "prev_action_chunk", RTC_S_MODEL}
    return {
        "image_keys": sorted(images),
        "images": {name: _view_schema(images[name]) for name in sorted(images)},
        "state_arms": sorted(state),
        "extra_request_keys": sorted(set(request) - known),
        "instruction": instruction_text(request.get("instruction"))[:200],
        "rtc": rtc,
    }


def reply_status(reply):
    """Keep the reply fields the operator checks (RTC state, errors)."""
    if not isinstance(reply, dict):
        return {"type": type(reply).__name__}
    status = {"keys": sorted(reply)}
    rtc = reply.get("rtc")
    if isinstance(rtc, dict):
        status["rtc"] = {
            name: rtc[name]
            for name in ("enabled", "reason", "plan_number", "effective_delay")
            if name in rtc
        }
    error = reply.get("error")
    if error is not None:
        status["error"] = str(error)[:200]
    return status


RTC_FIELDS = ("use_rtc", "inference_delay", "prev_action_chunk")
# ``s_model`` (executed frames) is optional: the deployed service accepts RTC
# without it, and the participant guide does not mention it. Validate it only
# when a client sends it, so a WebUI that follows the guide is not rejected.
RTC_S_MODEL = "s_model"
RTC_MAX_ROW = 31


def validate_rtc(request):
    """Check the documented RTC continuation fields when a client sends them.

    The official deployment loop executes six frames, then sends the next
    request with ``use_rtc``, ``inference_delay`` and a shifted copy of the
    previous chunk so consecutive predictions join without a discontinuity.
    The relay forwards those fields untouched; it only has to stop rejecting
    them. Malformed RTC is still a hard error: silently dropping it would
    replay untracked frames.

    ``prev_action_chunk`` is accepted in either shape the two clients use:
    the guide's ``{left_ee, right_ee}`` object, or the flat ``[N, 14]`` array
    the X2Real policy client sends.
    """
    present = [field for field in RTC_FIELDS if field in request]
    if not present:
        return
    # A client in RTC mode sends use_rtc=false on its first request (no previous chunk yet).
    if request.get("use_rtc") is False and "prev_action_chunk" not in request:
        return
    if len(present) != len(RTC_FIELDS):
        raise ValueError("RTC requires use_rtc, inference_delay and prev_action_chunk together")
    if request["use_rtc"] is not True:
        raise ValueError("use_rtc must be true")
    delay = request["inference_delay"]
    if isinstance(delay, bool) or not isinstance(delay, int) or not 1 <= delay <= 4:
        raise ValueError("inference_delay must be an integer in 1..4")
    source = request.get(RTC_S_MODEL)
    if source is not None:
        if isinstance(source, bool) or not isinstance(source, int) or not 0 <= source <= RTC_MAX_ROW:
            raise ValueError(f"{RTC_S_MODEL} must be an integer in 0..{RTC_MAX_ROW}")
    chunk = request["prev_action_chunk"]
    if isinstance(chunk, np.ndarray):
        _validate_flat_chunk(chunk)
        return
    if not isinstance(chunk, dict):
        raise ValueError("prev_action_chunk must be an object or an [N,14] array")
    for arm in ("left_ee", "right_ee"):
        block = chunk.get(arm)
        if not isinstance(block, dict):
            raise ValueError(f"prev_action_chunk.{arm} must be an object")
        frames = {}
        for field in ("position", "rotation_rpy", "gripper"):
            value = np.asarray(block.get(field), dtype=float)
            if value.ndim < 1 or value.shape[0] < 2 or not np.isfinite(value).all():
                raise ValueError(f"prev_action_chunk.{arm}.{field} needs at least 2 finite frames")
            frames[field] = value.shape[0]
        if len(set(frames.values())) != 1:
            raise ValueError(f"prev_action_chunk.{arm} fields need the same frame count")


def _validate_flat_chunk(chunk):
    """Validate the X2Real ``[N,14]`` prefix (left 7 + right 7 per row)."""
    value = np.asarray(chunk, dtype=float)
    if value.ndim != 2 or value.shape[1] != 14:
        raise ValueError("prev_action_chunk array must be [N,14]")
    if value.shape[0] < 2 or not np.isfinite(value).all():
        raise ValueError("prev_action_chunk array needs at least 2 finite rows")


def validate_request(request):
    if not isinstance(request, dict) or request.get("normalization") != "provided":
        raise ValueError("Expected WALLX observation with normalization=provided")
    if request.get("embodiment") not in ("quanta_x1_pro", "quanta_x1_pro/gripper-g", "quanta_x1_pro/gripper-h"):
        raise ValueError("Unsupported embodiment")
    validate_rtc(request)
    instruction_text(request.get("instruction"))
    obs = request["observation"]
    for name in ("front", "left_wrist", "right_wrist"):
        view = obs["images"][name]
        # The service advertises both transports (`image_transport` in its
        # handshake): base64 strings, or raw JPEG bytes with a marker. The relay
        # does not decode images, so it must not reject either one.
        if not isinstance(view, (str, bytes)) or not view:
            raise ValueError("Three JPEG images required (base64 string or bytes)")
    for arm in ("left_ee", "right_ee"):
        state = obs["state"][arm]
        for field in ("position", "rotation_rpy"):
            a = np.asarray(state[field], dtype=float)
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError("Finite 3D position/RPY required")
        g = np.asarray(state["gripper"], dtype=float)
        if g.shape != () or not np.isfinite(g):
            raise ValueError("Finite scalar gripper required")


def without_rtc(frame):
    """Drop RTC continuation fields so a reconnected upstream starts a fresh plan.

    A new socket has no previous action chunk, so continuing a prefix is
    impossible. Sending the request as an independent one is the same re-anchor
    the experiment clients perform; nothing else in the frame changes.
    """
    request = unpack(frame)
    if not any(field in request for field in RTC_FIELDS + (RTC_S_MODEL,)):
        return frame
    for field in RTC_FIELDS + (RTC_S_MODEL,):
        request.pop(field, None)
    return pack(request)


def json_state(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported state value: {type(value).__name__}")


# Everything that can go wrong while talking to Wall-X. A timeout is included on
# purpose: a late reply on a reused connection would be paired with the NEXT
# request, so the connection is always discarded after one.
UPSTREAM_ERRORS = (WebSocketException, asyncio.TimeoutError, OSError, ValueError)


class AgentError(Exception):
    """The planner's ``decide`` raised. Existing planners raise on purpose to end a
    session ("schedule complete", "operator intervention"), so by default this still
    closes the robot connection. ``agent_error_closes=False`` turns it into an error
    reply instead (the cups supervisor never raises, so it opts out).
    """


def error_reply(code, message):
    """A documented-style ``{"error": ...}`` reply.

    The real service answers validation problems this way and keeps the socket
    open, so the robot client already has to cope with it. We never answer with
    our own arm positions or gripper values: only Wall-X may produce those.
    """
    return pack({"error": {"code": code, "message": str(message)[:200]}})


def build_prewarm_request(embodiment="quanta_x1_pro/gripper-g", size=(640, 480)):
    """A valid, boring request used only to wake Wall-X before a run.

    Gray frames, the API Tutorial example poses and a neutral instruction. The
    reply is discarded by ``Harness.prewarm`` and never reaches the robot.
    """
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, (128, 128, 128)).save(buffer, format="JPEG", quality=80)
    frame = base64.b64encode(buffer.getvalue()).decode("ascii")
    state = {
        "left_ee": {"position": [0.2905, 0.0224, 0.3754],
                    "rotation_rpy": [0.2968, -0.3565, -0.1049], "gripper": 1.0},
        "right_ee": {"position": [0.2825, -0.0510, 0.3906],
                     "rotation_rpy": [0.0270, -0.5094, -0.3716], "gripper": 1.0},
    }
    return {
        "embodiment": embodiment, "normalization": "provided",
        "instruction": "Stay still.",
        "observation": {"images": {name: frame for name in VIEW_NAMES}, "state": state},
    }


class VisionAgent:
    """Replace decide() with your planner; the relay remains the same.

    AGENT_CHAT_URL is a full vision-capable Chat Completions endpoint.
    AGENT_API_KEY belongs to that service, separately from WALLX_API_KEY.
    """

    def __init__(self, url, model, key="", timeout=10):
        # A vision planner on three 640x480 views can take longer than the old
        # 10 s default (measured on deepseek-flash: 2-10 s per decision), and a
        # slow call blocks the relay cycle, so keep this configurable.
        timeout = float(os.environ.get("AGENT_TIMEOUT", timeout))
        self.url, self.model, self.key, self.timeout = url, model, key, timeout
        self.reason = ""

    def decide(self, observation, goal, previous, history):
        context = {
            "goal": goal,
            "previous_instruction": previous,
            "recent_instructions": list(history),
            "state": observation["observation"]["state"],
        }
        content = [{"type": "text", "text": json.dumps(context, default=json_state)}]
        views = observation["observation"]["images"]
        named_views = [(name, views.get(name)) for name in
                       ("front", "left_wrist", "right_wrist")]
        # Optional historical evidence supplied by a stateful planner, never
        # forwarded to WALLX or substituted for the current camera frames.
        reference = getattr(self, "reference_images", None)
        if reference:
            named_views.extend(("HISTORICAL verified alignment before lowering: " + name,
                                reference.get(name)) for name in
                               ("front", "left_wrist", "right_wrist"))
        for name, image in named_views:
            if isinstance(image, bytes):
                image = base64.b64encode(image).decode("ascii")
            if not isinstance(image, str) or not image:
                raise ValueError(f"Missing JPEG observation: {name}")
            content.extend([
                {"type": "text", "text": name},
                {"type": "image_url", "image_url": {"url": image if image.startswith("data:image/") else "data:image/jpeg;base64," + image}},
            ])
        body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You choose the next short manipulation instruction for a robot VLA. "
                        "Use the goal, current images, state, and instruction history. "
                        "Ground the instruction in visible objects and avoid repeating completed steps. "
                        "An operator controls stopping in WebUI. Do not claim that an instruction stops "
                        "the hardware. Return only JSON with non-empty string fields instruction and reason. "
                        "If you cannot choose a confident next step or the goal is already complete, "
                        "return an empty instruction; the relay will stop requesting new actions and "
                        "ask the operator to end the session."
                    ),
                },
                {"role": "user", "content": content},
            ],
        }
        # Optional: keep a reasoning-capable planner fast enough for a relay cycle.
        effort = os.environ.get("AGENT_REASONING_EFFORT")
        if effort:
            body["reasoning_effort"] = effort
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = urllib.request.Request(self.url, json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        decision = json.loads(result["choices"][0]["message"]["content"])
        if not isinstance(decision, dict):
            raise ValueError("Agent must return a JSON object")
        instruction = decision.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Agent requested operator intervention; stop the session in WebUI")
        if len(instruction) > 2000:
            raise ValueError("Agent instruction exceeds 2000 characters")
        self.reason = str(decision.get("reason", ""))
        return instruction.strip()


async def close_quietly(connection, code, reason):
    """Close a WebSocket without raising if the peer is already gone."""
    try:
        await connection.close(code=code, reason=reason)
    except ConnectionClosed:
        pass


class Harness:
    """Relay between the robot client (downstream) and Wall-X (upstream).

    Robustness rules (on by default, ``keep_open=False`` restores the old
    behaviour of closing the robot connection on any failure):

    * Never close the robot connection because Wall-X, a bad request or a hook
      failed. (A planner that raises from ``decide`` still ends the session: the
      existing planners use that to say "finished". See ``agent_error_closes``.)
      Before: any failure closed the connection. The organizers' example did; the client then reconnects and the
      task restarts mid-motion. The robot gets an ``{"error": ...}`` reply and
      keeps asking.
    * After any Wall-X timeout or drop, discard that upstream connection and
      retry on a fresh one (RTC fields are dropped because a new socket has no
      previous plan).
    * Timeouts: ``first_request_timeout`` for the first call on a connection
      (cold start), ``request_timeout`` after that.

    Optional hooks, used by demos/cups:

    * ``request_hook(observation, agent) -> (notes, original_images)`` may edit
      the observation before it goes upstream (for example gray out cups).
    * ``best_of_n`` > 1 with a ``reply_selector(replies, notes) -> (index, info)``
      sends the same request on several connections and forwards ONE reply,
      byte for byte.
    """

    def __init__(self, upstream_url, headers=None, agent=None, agent_every=4, timeout=60,
                 history_limit=4096, verbose=True, upstream_retries=2, retry_delay=0.5,
                 dump_frame=False, drop_extra_views=False, recorder=None,
                 first_request_timeout=20.0, request_timeout=8.0, keep_open=True,
                 request_hook=None, reply_selector=None, primary_ok=None,
                 reply_filter=None, best_of_n=1, agent_error_closes=True):
        if agent_every < 1 or timeout <= 0 or history_limit < 1:
            raise ValueError("agent_every, timeout and history_limit must be positive")
        if upstream_retries < 0 or retry_delay < 0:
            raise ValueError("upstream_retries and retry_delay must not be negative")
        if first_request_timeout <= 0 or request_timeout <= 0 or best_of_n < 1:
            raise ValueError("timeouts must be positive and best_of_n at least 1")
        self.upstream_url = upstream_url
        self.headers = headers or {}
        self.agent = agent
        self.agent_every = agent_every
        self.timeout = timeout
        self.history_limit = history_limit
        self.verbose = verbose
        self.upstream_retries = upstream_retries
        self.retry_delay = retry_delay
        self.dump_frame = dump_frame
        self.drop_extra_views = drop_extra_views
        # Optional TrialRecorder (demos/pipeline/recorder.py). It never raises.
        self.recorder = recorder
        self.first_request_timeout = first_request_timeout
        self.request_timeout = request_timeout
        self.keep_open = keep_open
        self.request_hook = request_hook
        self.reply_selector = reply_selector
        self.primary_ok = primary_ok
        self.reply_filter = reply_filter
        self.best_of_n = best_of_n
        self.agent_error_closes = agent_error_closes
        self._metadata_cache = None  # last good Wall-X handshake, for a down upstream

    def log(self, payload):
        if self.verbose:
            print(json.dumps(payload, default=str), flush=True)

    async def open_upstream(self):
        upstream = await connect(
            self.upstream_url,
            additional_headers=self.headers,
            proxy=None,
            ping_interval=None,
            compression=None,
            open_timeout=10,
            close_timeout=2,
            max_size=MAX_FRAME_BYTES,
        )
        try:
            metadata = await asyncio.wait_for(upstream.recv(), self.timeout)
            if not isinstance(unpack(metadata), dict):
                raise ValueError("Expected WALLX metadata object")
        except BaseException:
            await close_quietly(upstream, 1011, "bad metadata")
            raise
        self._metadata_cache = metadata
        return upstream, metadata

    async def exchange(self, upstream, payload, index, first=False):
        """Send one request upstream, reconnecting and re-anchoring on a failure.

        The deployed service closes long-lived sockets without warning, and a
        slow reply must never be reused. Any drop or timeout therefore discards
        the connection and retries on a new one; the retry drops RTC fields
        because the new socket has no previous plan. ``upstream`` may be None
        (a previous failure), in which case a connection is opened first.
        """
        attempts = self.upstream_retries + 1
        last_error = None
        for attempt in range(attempts):
            if upstream is None:
                try:
                    upstream, _ = await self.open_upstream()
                    first = True
                except UPSTREAM_ERRORS as error:
                    last_error = error
                    if attempt + 1 < attempts and self.retry_delay:
                        await asyncio.sleep(self.retry_delay)
                    continue
            timeout = self.first_request_timeout if first else self.request_timeout
            try:
                await asyncio.wait_for(upstream.send(payload), timeout)
                response = await asyncio.wait_for(upstream.recv(), timeout)
                return response, upstream
            except UPSTREAM_ERRORS as error:
                last_error = error
                await close_quietly(upstream, 1001, "upstream dropped")
                upstream = None
                if attempt + 1 >= attempts:
                    break
                self.log({
                    "event": "upstream_reconnect", "index": index,
                    "attempt": attempt + 1, "reason": type(error).__name__,
                    "code": getattr(getattr(error, "rcvd", None), "code", None),
                })
                if self.retry_delay:
                    await asyncio.sleep(self.retry_delay)
                payload = without_rtc(payload)
        raise last_error or RuntimeError("upstream exchange failed")

    async def prewarm(self):
        """Send one synthetic request to Wall-X and throw the reply away.

        A cold start must never land on the first real request of a run. It uses
        its own connection and nothing from it is ever sent to the robot.
        """
        started = time.monotonic()
        result = {"event": "prewarm", "ok": False}
        try:
            upstream, _ = await self.open_upstream()
            try:
                await asyncio.wait_for(upstream.send(pack(build_prewarm_request())),
                                       self.first_request_timeout)
                reply = unpack(await asyncio.wait_for(upstream.recv(), self.first_request_timeout))
                result["ok"] = not (isinstance(reply, dict) and "error" in reply)
            finally:
                await close_quietly(upstream, 1000, "prewarm done")
        except Exception as error:  # a failed warm-up must never take the relay down
            result["error"] = type(error).__name__
        result["latency_ms"] = round((time.monotonic() - started) * 1000, 1)
        self.log(result)
        return result

    # ------------------------------------------------------------ best of N
    async def _ask_extra(self, session, slot, frame):
        """One extra connection for best-of-N. Failures drop it; no retries."""
        connection = session.extras[slot]
        first = connection is None
        try:
            if connection is None:
                connection, _ = await self.open_upstream()
                session.extras[slot] = connection
            timeout = self.first_request_timeout if first else self.request_timeout
            await asyncio.wait_for(connection.send(frame), timeout)
            return await asyncio.wait_for(connection.recv(), timeout)
        except UPSTREAM_ERRORS:
            if connection is not None:
                await close_quietly(connection, 1001, "extra dropped")
            session.extras[slot] = None
            raise

    async def forward(self, session, frame, notes):
        """Get ONE reply from Wall-X, from one connection or the best of several."""
        first = not session.used
        if self.best_of_n < 2 or self.reply_selector is None:
            response, session.upstream = await self.exchange(
                session.upstream, frame, session.request_index, first=first)
            session.used = True
            return response
        while len(session.extras) < self.best_of_n - 1:
            session.extras.append(None)
        if self.primary_ok is not None:
            response, session.upstream = await self.exchange(
                session.upstream, frame, session.request_index, first=first)
            session.used = True
            primary_unpacked = None
            try:
                primary_unpacked = unpack(response)
                ok, ok_info = self.primary_ok(primary_unpacked, notes)
            except Exception as error:
                ok, ok_info = True, {"primary_check_error": type(error).__name__}
            if ok:
                notes["best_of_n"] = {"mode": "lazy", "asked": 1, "answered": 1,
                                      "chosen": "primary", **ok_info}
                return response
            extra_results = await asyncio.gather(
                *[self._ask_extra(session, i, frame) for i in range(self.best_of_n - 1)],
                return_exceptions=True,
            )
            replies, labels, unpacked = [response], ["primary"], [primary_unpacked]
            for slot, result in enumerate(extra_results):
                if not isinstance(result, BaseException):
                    replies.append(result)
                    labels.append(f"extra{slot}")
                    unpacked.append(unpack(result))
            choice, info = 0, {}
            if len(replies) > 1:
                try:
                    choice, info = self.reply_selector(unpacked, notes)
                except Exception as error:
                    choice, info = 0, {"selector_error": type(error).__name__}
            notes["best_of_n"] = {"mode": "lazy_fallback", "asked": self.best_of_n,
                                  "answered": len(replies), "chosen": labels[choice],
                                  "trigger": ok_info, **info}
            return replies[choice]
        results = await asyncio.gather(
            self.exchange(session.upstream, frame, session.request_index, first=first),
            *[self._ask_extra(session, i, frame) for i in range(self.best_of_n - 1)],
            return_exceptions=True,
        )
        replies, labels, primary_error = [], [], None
        primary = results[0]
        if isinstance(primary, BaseException):
            primary_error = primary
            session.upstream = None
        else:
            replies.append(primary[0])
            labels.append("primary")
            session.upstream = primary[1]
            session.used = True
        for slot, result in enumerate(results[1:]):
            if not isinstance(result, BaseException):
                replies.append(result)
                labels.append(f"extra{slot}")
        if not replies:
            raise primary_error or RuntimeError("every best-of-N request failed")
        choice, info = 0, {}
        if len(replies) > 1:
            try:
                unpacked = [unpack(reply) for reply in replies]
                choice, info = self.reply_selector(unpacked, notes)
            except Exception as error:  # selection must never break the relay
                choice, info = 0, {"selector_error": type(error).__name__}
        notes["best_of_n"] = {"asked": self.best_of_n, "answered": len(replies),
                              "chosen": labels[choice], **info}
        return replies[choice]

    async def open_session_upstream(self):
        """Connect for a new robot session; fall back to the cached handshake.

        The robot needs Wall-X's handshake before it sends anything. If Wall-X is
        briefly unreachable and we have seen a handshake before, serve that one
        and connect lazily on the first request instead of closing the robot.
        """
        last_error = None
        for attempt in range(3 if self.keep_open else 1):
            try:
                return await self.open_upstream()
            except UPSTREAM_ERRORS as error:
                last_error = error
                if self.keep_open and self._metadata_cache is not None:
                    self.log({"event": "upstream_unreachable_at_start",
                              "reason": type(error).__name__, "used_cached_handshake": True})
                    return None, self._metadata_cache
                if attempt < 2 and self.keep_open:
                    await asyncio.sleep(max(self.retry_delay, 0.5))
        raise last_error

    # --------------------------------------------------------------- request
    async def serve_request(self, s, frame):
        """Handle one robot request; returns (reply bytes, log event)."""
        started = time.monotonic()
        observation = unpack(frame)
        schema = frame_schema(observation) if self.dump_frame else None
        dropped = False
        if self.drop_extra_views:
            dropped = drop_extra_views(observation)
            if dropped:
                frame = pack(observation)
        validate_request(observation)
        incoming_goal = instruction_text(observation.get("instruction"))
        key = session_key(incoming_goal)
        if key != s.goal_key:
            s.goal, s.previous, s.goal_key = incoming_goal, incoming_goal, key
            s.history.clear()
            s.request_index = 0
            self.log({"event": "session_start", "goal": incoming_goal[:120]})
            if self.recorder is not None:
                self.recorder.start_session(incoming_goal)
        if self.dump_frame and s.request_index == 0:
            # One line per session answers the station unknowns without
            # logging images, credentials or state values.
            payload = {"event": "frame_dump", **(schema or frame_schema(observation))}
            if dropped:
                payload["dropped_extra_views"] = True
            self.log(payload)
        if self.agent is not None:
            if s.request_index % self.agent_every == 0:
                # The blocking HTTP call runs outside the WebSocket event loop.
                try:
                    s.previous = await asyncio.to_thread(
                        self.agent.decide, observation, s.goal, s.previous, s.history)
                except Exception as error:
                    raise AgentError() from error
                s.history.append(s.previous)
            observation["instruction"] = s.previous
            if getattr(self.agent, "request_reset_history", False):
                observation["reset_history"] = True
                self.agent.request_reset_history = False
            frame = pack(observation)
        notes, original_images = {}, {}
        # A supervisor that has finished all its steps asks for no more motion: answer
        # with an error reply (never our own arm values) and do not call Wall-X.
        finished = self.agent is not None and bool(getattr(self.agent, "no_action", False))
        if self.request_hook is not None and not finished:
            try:
                notes, original_images = await asyncio.to_thread(
                    self.request_hook, observation, self.agent)
            except Exception as error:  # a broken hook means "forward unedited"
                notes, original_images = {"hook_error": type(error).__name__}, {}
            if original_images:
                frame = pack(observation)
        outcome = "forwarded"
        try:
            if finished:
                failed = getattr(self.agent, "stage", "") == "failed"
                outcome = "operator_required" if failed else "task_complete"
                response = error_reply(outcome, getattr(self.agent, "reason", "") if failed
                                       else "all steps handled; no motion requested")
            else:
                # Keep the complete reply, including error/timing fields, unchanged.
                response = await self.forward(s, frame, notes)
                if self.reply_filter is not None:
                    try:
                        filtered, filter_notes = self.reply_filter(
                            unpack(response), observation, self.agent)
                        if filtered is not None:
                            response = pack(filtered)
                        if filter_notes:
                            notes["reply_filter"] = filter_notes
                    except Exception as error:
                        notes["reply_filter_error"] = type(error).__name__
        except UPSTREAM_ERRORS + (RuntimeError,) as error:
            if not self.keep_open:
                raise
            s.upstream = None  # never reuse a connection after a failure
            outcome = "upstream_unavailable"
            response = error_reply("upstream_unavailable", f"{type(error).__name__}: {error}")
            self.log({"event": "upstream_failure", "index": s.request_index,
                      "reason": type(error).__name__})
        event = {
            "event": "chunk", "index": s.request_index,
            "stage": getattr(self.agent, "stage", ""),
            "instruction": s.previous,
            "reason": getattr(self.agent, "reason", ""),
            "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
        }
        if outcome != "forwarded":
            event["outcome"] = outcome
        if notes:
            event["notes"] = notes
        drain = getattr(self.agent, "drain_events", None)
        agent_events = drain() if callable(drain) else []
        if agent_events:
            event["agent_events"] = agent_events
        try:
            event["reply"] = reply_status(unpack(response))
        except Exception:
            pass  # logging must never break the relay
        self.log(event)
        if self.recorder is not None:
            try:
                extra = {k: event[k] for k in ("stage", "reason", "notes", "agent_events",
                                               "outcome") if k in event}
                self.recorder.record(
                    observation, unpack(response), index=s.request_index,
                    instruction=s.previous, elapsed_ms=event["elapsed_ms"],
                    rtc_status=event.get("reply", {}).get("rtc"),
                    extra_event=extra, extra_images=original_images)
            except Exception:
                pass  # recording must never break the relay
        s.request_index += 1
        return response, event

    async def handle(self, downstream):
        # Separate goal and history for each WebUI inference session. The
        # history doubles as the session clock for staged planners, so it must
        # outlast a whole benchmark run (Case 1 needs ~110 requests).
        s = SimpleNamespace(goal=None, previous=None, goal_key=None,
                            history=deque(maxlen=self.history_limit), request_index=0,
                            upstream=None, used=False, extras=[])
        try:
            s.upstream, metadata = await self.open_session_upstream()
            s.used = False
            await downstream.send(metadata)
            async for frame in downstream:
                try:
                    response, _ = await self.serve_request(s, frame)
                except Exception as error:
                    if isinstance(error, AgentError) and (self.agent_error_closes
                                                          or not self.keep_open):
                        raise error.__cause__ from None  # a planner's deliberate stop
                    if not self.keep_open:
                        raise
                    # Our own failure (bad request or hook error): the robot gets an
                    # error reply and the connection stays open.
                    print(f"Request failed: {type(error).__name__}; connection kept open.",
                          flush=True)
                    response = error_reply("harness_error", type(error).__name__)
                await asyncio.wait_for(downstream.send(response), self.timeout)
        except ConnectionClosed as error:
            # The robot client closed (or, with keep_open off, Wall-X did). A clean
            # 1000 close would look like a normal end in WebUI, so surface it as an
            # error and let the operator decide. The peer's close code separates
            # an overload (1013) from a normal end (1000).
            code = getattr(getattr(error, "rcvd", None), "code", None)
            print(f"Connection closed (code {code}); end/confirm the session in WebUI.",
                  flush=True)
            await close_quietly(downstream, 1011, "Connection closed; stop in WebUI")
        except Exception as error:
            await self.handle_exception(downstream, error)
        finally:
            if self.recorder is not None:
                self.recorder.end_session()
            for connection in [s.upstream, *s.extras]:
                if connection is not None:
                    await close_quietly(connection, 1000, "session ended")

    async def handle_exception(self, downstream, error):
        """Allow task relays to distinguish expected completion from failures."""
        # Don't print HTTP bodies, credentials, images, or full observations.
        print(f"Harness failed: {type(error).__name__}. Stop the session in WebUI.", flush=True)
        await close_quietly(downstream, 1011, "Harness failure; stop in WebUI")


def resolve_headers(headers_file=None, guide_key=None):
    """Build the upstream Authorization headers.

    Three accepted sources, in priority order: a JSON headers file
    (``WALLX_HEADERS_FILE`` / ``--headers``), a bearer token in
    ``WALLX_API_KEY``, or the participant DOCX guide (``--guide-key``). The
    official participant copy of this relay only understood the JSON file,
    which left the DOCX invocation used by the experiment runners unavailable
    here; the credential sources and precedence are now the same in both.
    """
    path = headers_file or os.environ.get("WALLX_HEADERS_FILE")
    if path:
        headers = json.loads(Path(path).read_text())
        if not isinstance(headers, dict):
            raise ValueError("WALLX_HEADERS_FILE must contain a JSON object")
        return headers
    token = os.environ.get("WALLX_API_KEY")
    if not token and guide_key:
        import re
        import zipfile

        with zipfile.ZipFile(guide_key) as document:
            xml = document.read("word/document.xml").decode()
        text = re.sub(r"<[^>]+>", "", xml.replace("</w:p>", "\n"))
        match = re.search(r"^Key:\s*(\S+)\s*$", text, flags=re.MULTILINE)
        if match and "REDACTED" not in match[1]:
            token = match[1]
        else:
            raise ValueError("No usable WALLX key in the local guide")
    return {"Authorization": f"Bearer {token}"} if token else {}


def build_agent(args, agent_factory, needs_agent_service):
    """Create the planner for one relay process.

    ``needs_agent_service`` is false for deterministic planners that never
    call a vision endpoint, so they must not require AGENT_CHAT_URL/AGENT_MODEL.
    """
    if args.passthrough:
        return None
    if needs_agent_service:
        url, model = os.environ.get("AGENT_CHAT_URL"), os.environ.get("AGENT_MODEL")
        if not url or not model:
            raise ValueError("Set AGENT_CHAT_URL and AGENT_MODEL, or use --passthrough")
    else:
        url = model = ""
    return agent_factory(url, model, os.environ.get("AGENT_API_KEY", ""))


async def main(agent_factory=VisionAgent, *, replan_each_request=False,
               needs_agent_service=True, argv=None, harness_kwargs=None, recorder_meta=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--passthrough", action="store_true", help="Relay without calling the vision agent")
    parser.add_argument("--agent-every", type=int, default=1 if replan_each_request else 4, help="Replan every N model requests")
    parser.add_argument("--headers", type=Path, help="JSON file with upstream headers (default: $WALLX_HEADERS_FILE)")
    parser.add_argument("--guide-key", type=Path, help="participant DOCX containing the WALLX key")
    parser.add_argument("--upstream-retries", type=int, default=2,
                        help="reconnect and retry a request when the upstream socket drops")
    parser.add_argument("--retry-delay", type=float, default=0.5,
                        help="seconds to wait before reconnecting")
    parser.add_argument("--dump-frame", action="store_true",
                        help="log one schema line per session (instruction, image encoding, "
                             "extra views, RTC fields) without image contents")
    parser.add_argument("--drop-extra-views", action="store_true",
                        help="forward only front/left_wrist/right_wrist (the service rejects "
                             "an unexpected view such as closeup)")
    parser.add_argument("--first-timeout", type=float, default=20.0,
                        help="seconds to wait for the first Wall-X reply on a connection "
                             "(cold start); default 20")
    parser.add_argument("--request-timeout", type=float, default=8.0,
                        help="seconds to wait for later Wall-X replies; default 8. "
                             "Measure on site: earlier relay runs saw 8 s medians")
    parser.add_argument("--legacy-close", action="store_true",
                        help="old behaviour: close the robot connection when Wall-X or the "
                             "agent fails (the client then reconnects and may restart the task)")
    parser.add_argument("--prewarm", action="store_true",
                        help="send one throwaway request to Wall-X at startup (reply discarded)")
    parser.add_argument("--record-dir", type=Path,
                        help="write one trial folder per session (state, actions, events, "
                             "frames) under this directory; see PHASE_1_2_PLAN.md")
    parser.add_argument("--record-tag", default="",
                        help="free-text condition label stored in each trial's meta.json "
                             "(for example 'target-left')")
    parser.add_argument("--record-no-frames", action="store_true",
                        help="with --record-dir, skip the camera JPEGs (small logs only)")
    args = parser.parse_args(argv)
    if replan_each_request and args.agent_every != 1:
        parser.error("This agent requires --agent-every 1")
    if args.upstream_retries < 0 or args.retry_delay < 0:
        parser.error("--upstream-retries and --retry-delay must not be negative")
    try:
        headers = resolve_headers(args.headers, args.guide_key)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        agent = build_agent(args, agent_factory, needs_agent_service)
    except ValueError as error:
        parser.error(str(error))
    recorder = None
    if args.record_dir:
        from demos.pipeline.recorder import TrialRecorder  # only needed when recording

        recorder = TrialRecorder(
            args.record_dir, tag=args.record_tag, frames=not args.record_no_frames,
            relay_args={"passthrough": args.passthrough, "agent_every": args.agent_every,
                        "drop_extra_views": args.drop_extra_views,
                        **(recorder_meta or {})})
    relay = Harness(WALLX_URL, headers, agent=agent, agent_every=args.agent_every,
                    upstream_retries=args.upstream_retries,
                    retry_delay=args.retry_delay,
                    dump_frame=args.dump_frame,
                    drop_extra_views=args.drop_extra_views,
                    recorder=recorder,
                    first_request_timeout=args.first_timeout,
                    request_timeout=args.request_timeout,
                    keep_open=not args.legacy_close,
                    **(harness_kwargs or {}))
    async with serve(
        relay.handle, args.host, args.port,
        ping_interval=None, compression=None, max_size=MAX_FRAME_BYTES,
    ):
        print(f"Harness listening at ws://{args.host}:{args.port}", flush=True)
        warm = asyncio.create_task(relay.prewarm()) if args.prewarm else None
        try:
            await asyncio.Future()
        finally:
            if warm is not None:
                warm.cancel()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")

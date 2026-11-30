"""Trial recorder for the relay (the "wiretap").

The relay logs only metadata. Phase 1 needs the robot state and the action
chunk of every request, and later phases need the camera frames, so this
writes one folder per WebUI session:

    <root>/<date>/<time>-<goal-slug>[-N]/
        meta.json        goal, tag, start and end time, counters
        events.jsonl     one line per request: instruction, timing, RTC, errors
        state.jsonl      robot state sent by the client, per request
        actions.jsonl    the action chunk Wall-X returned, per request
        frames/          camera JPEGs, per request (optional)

Design rules:

- Recording must never break or slow the relay. Every write is wrapped, and the
  first failure prints one warning and disables the failing part only.
- Nothing from the upstream connection is ever passed in, so request headers,
  URLs and keys cannot reach disk.
- Files are appended one line at a time, so a killed relay leaves files that
  still parse up to the last full line.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ARMS = ("left_ee", "right_ee")
STATE_FIELDS = ("position", "rotation_rpy", "gripper")
JPEG_SOI = b"\xff\xd8"
REQUEST_EXTRAS = ("use_history", "reset_history", "policy_mode", "control_context")
REPLY_EXTRAS = ("input_warnings", "grip_check", "history", "usage", "server_timing", "output_source",
                "_sampling", "cb_rtc", "rtc")
DECIMALS = 6


def jpeg_bytes(value):
    """Return the JPEG bytes inside one camera payload, or None.

    The service accepts two transports: a base64 string (optionally a data URL)
    and raw bytes with a marker in front. Both are searched for the JPEG start
    marker so an unknown prefix does not lose the frame.
    """
    if isinstance(value, str):
        text = value.split(",", 1)[1] if value.startswith("data:") and "," in value else value
        try:
            value = base64.b64decode(text, validate=False)
        except (binascii.Error, ValueError):
            return None
    if not isinstance(value, (bytes, bytearray)):
        return None
    start = bytes(value[:64]).find(JPEG_SOI)
    return bytes(value[start:]) if start >= 0 else None


def to_list(value):
    """Convert numbers or arrays to plain rounded lists, or None if not numeric."""
    try:
        return np.round(np.asarray(value, dtype=float), DECIMALS).tolist()
    except (TypeError, ValueError):
        return None


def slug(text, limit=40):
    words = re.findall(r"[a-z0-9]+", text.lower())[:6]
    return "-".join(words)[:limit] or "session"


def git_commit(cwd):
    """Short commit id for meta.json, or '' when git is unavailable."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cwd,
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


class TrialRecorder:
    """Writes one trial folder per relay session. Never raises into the relay."""

    def __init__(self, root, tag="", frames=True, relay_args=None, warn=print,
                 now=datetime.now, repo_dir=None):
        self.root = Path(root)
        self.tag = tag
        self.frames = frames
        self.relay_args = dict(relay_args or {})
        self.warn = warn
        self.now = now
        self.commit = git_commit(repo_dir or Path(__file__).resolve().parent)
        self.folder = None
        self.meta = {}
        self._warned = set()

    # ------------------------------------------------------------------ session
    def start_session(self, goal):
        """Open a new trial folder (and close the previous one)."""
        self.end_session()
        try:
            stamp = self.now()
            day = self.root / stamp.strftime("%Y-%m-%d")
            base = f"{stamp.strftime('%H%M%S')}-{slug(goal)}"
            folder, n = day / base, 1
            while folder.exists():
                n += 1
                folder = day / f"{base}-{n}"
            (folder / "frames").mkdir(parents=True)
            self.folder = folder
            self.meta = {
                "goal": goal, "tag": self.tag, "started_at": stamp.isoformat(timespec="seconds"),
                "git_commit": self.commit, "relay_args": self.relay_args,
                "requests": 0, "frames_written": 0, "frames_skipped": 0,
            }
            self._write_meta()
        except Exception as error:  # recording must not stop the relay
            self.folder = None
            self._warn_once("start", error)

    def end_session(self):
        if self.folder is None:
            return
        self.meta["finished_at"] = self.now().isoformat(timespec="seconds")
        self._write_meta()
        self.folder = None

    # ------------------------------------------------------------------ requests
    def record(self, request, reply, *, index, instruction, elapsed_ms, rtc_status=None,
               extra_event=None, extra_images=None):
        """Record one request and its reply. ``reply`` is the unpacked reply.

        ``extra_event`` is merged into the events line (stage, supervisor events,
        gray-out and best-of-N notes). ``extra_images`` maps a name such as
        ``front_original`` to a camera payload saved next to the sent frames, so an
        edited frame can be compared with the original.
        """
        if self.folder is None:
            return
        stamp = time.time()
        try:
            event = self._event(request, reply, index, instruction, elapsed_ms, rtc_status, stamp)
            event.update(extra_event or {})
            self._append("events.jsonl", event)
            self._append("state.jsonl", {"index": index, "t": stamp,
                                         "state": self._state(request)})
            actions = self._actions(reply)
            if actions:
                self._append("actions.jsonl", {"index": index, "t": stamp,
                                               "actions": actions})
            if self.frames:
                self._write_frames(request, index)
                self._write_frames({"observation": {"images": extra_images or {}}}, index)
            self.meta["requests"] = index + 1
            self._write_meta()
        except Exception as error:
            self._warn_once("record", error)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _event(request, reply, index, instruction, elapsed_ms, rtc_status, stamp):
        event = {"index": index, "t": stamp, "instruction": instruction,
                 "elapsed_ms": elapsed_ms,
                 "sent_rtc": {"use_rtc": request.get("use_rtc"),
                              "inference_delay": request.get("inference_delay")},
                 "reply_keys": sorted(reply) if isinstance(reply, dict) else []}
        # The client's extra request fields and Wall-X's diagnostics, which the plain
        # logs never showed (history use, policy mode, input warnings, grip check).
        extras = {k: request[k] for k in REQUEST_EXTRAS if k in request}
        if extras:
            event["request_extras"] = extras
        if isinstance(reply, dict):
            diagnostics = {k: reply[k] for k in REPLY_EXTRAS if k in reply}
            if diagnostics:
                event["reply_extras"] = diagnostics
            if "error" in reply:
                event["error"] = str(reply["error"])[:300]
            if rtc_status is not None:
                event["rtc"] = rtc_status
            if "valid_rows" in reply:
                event["valid_rows"] = reply["valid_rows"]
        return event

    @staticmethod
    def _state(request):
        state = (request.get("observation") or {}).get("state") or {}
        return {arm: {field: to_list(state.get(arm, {}).get(field)) for field in STATE_FIELDS}
                for arm in ARMS if isinstance(state.get(arm), dict)}

    @staticmethod
    def _actions(reply):
        actions = reply.get("actions") if isinstance(reply, dict) else None
        if not isinstance(actions, dict):
            return None
        out = {}
        for arm in ARMS:
            block = actions.get(arm)
            if isinstance(block, dict):
                out[arm] = {field: to_list(block.get(field)) for field in STATE_FIELDS}
        return out or None

    def _write_frames(self, request, index):
        images = (request.get("observation") or {}).get("images") or {}
        for name, value in images.items():
            data = jpeg_bytes(value)
            if data is None:
                self.meta["frames_skipped"] += 1
                continue
            safe = re.sub(r"[^a-z0-9_]", "_", str(name).lower())
            (self.folder / "frames" / f"{index:04d}_{safe}.jpg").write_bytes(data)
            self.meta["frames_written"] += 1

    def _append(self, name, payload):
        with open(self.folder / name, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, default=str) + "\n")

    def _write_meta(self):
        tmp = self.folder / "meta.json.tmp"
        tmp.write_text(json.dumps(self.meta, indent=2))
        tmp.replace(self.folder / "meta.json")

    def _warn_once(self, key, error):
        if key not in self._warned:
            self._warned.add(key)
            self.warn(f"Recorder {key} failed ({type(error).__name__}); "
                      "the relay keeps running without it.")

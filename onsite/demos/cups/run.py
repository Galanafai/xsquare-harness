"""Run the relay with the cup-pyramid stage supervisor.

    python -m demos.cups.run [--steps plan.json] [--verify-every 3] [relay flags]
    python -m demos.cups.run --gray-out                          # needs organizer OK
    python -m demos.cups.run --best-of-n 3 --calibration cal.json  # needs organizer OK

Everything not listed here is passed to the relay (``demos/harness.py``): --host,
--port, --record-dir, --prewarm, --first-timeout, --request-timeout, ...

Environment (never printed): WALLX_ENDPOINT / WALLX_API_KEY for Wall-X, and
AGENT_CHAT_URL, AGENT_MODEL, AGENT_API_KEY for the vision check. Without the AGENT_*
variables nothing advances by vision and each step simply uses up its request budget.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from demos.cups import imaging
from demos.cups.bestofn import is_primary_clean, pick_right_arm_only
from demos.cups.calibrate import Calibration
from demos.cups.relay_hooks import CupsHooks
from demos.cups.steps import DEFAULT_PLAN, load_plan
from demos.cups.supervisor import StageSupervisor
from demos.cups.verifier import InstructionDirector, SyncGateJudge, Verifier


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=Path, help="JSON step plan (default: built-in placeholder)")
    parser.add_argument("--progress-file", type=Path, default=Path("runs/cups_progress.json"))
    parser.add_argument("--reset-progress", action="store_true",
                        help="forget saved progress before starting (new attempt, cups reset)")
    parser.add_argument("--resume-window", type=float, default=180.0,
                        help="seconds after the last request during which saved progress is "
                             "resumed; older progress means a fresh attempt (default 180)")
    parser.add_argument("--verify-every", type=int, default=1,
                        help="start a vision check every N requests when none is running (default 1)")
    parser.add_argument("--verify-interval", type=float, default=2.0,
                        help="at least this many seconds between vision checks (default 2)")
    parser.add_argument("--sync-verify", action="store_true",
                        help="run the vision check inline (blocks the request; for debugging)")
    parser.add_argument("--final-mode", choices=("error", "instruction"), default="error",
                        help="after the last step: 'error' answers with an error reply and asks "
                             "Wall-X for nothing (UNTESTED on the robot client); 'instruction' "
                             "sends --final-instruction instead, which does not stop Wall-X")
    parser.add_argument("--verify-cameras", default="front",
                        help="comma list of cameras sent to the vision check (default front)")
    parser.add_argument("--verify-image-side", type=int, default=512)
    parser.add_argument("--director-model", default="",
                        help="optional stronger VLM model for async adaptive instruction coaching")
    parser.add_argument("--director-interval", type=float, default=6.0,
                        help="minimum seconds between async director refinements (default 6)")
    parser.add_argument("--sync-gate", action="store_true",
                        help="enable fast-path + synchronous VLM checkpoint gate with hard override")
    parser.add_argument("--gate-model", default="google/gemini-2.5-flash",
                        help="VLM model used for synchronous checkpoint gating (default google/gemini-2.5-flash)")
    parser.add_argument("--gate-every", type=int, default=5,
                        help="periodic synchronous VLM check every N chunks when no anomaly triggers (default 5)")
    parser.add_argument("--gate-cooldown", type=float, default=2.5,
                        help="minimum seconds between synchronous gate checkpoints (default 2.5)")
    parser.add_argument("--stage-arm-filter", action="store_true",
                        help="hold the inactive arm at its initial rest pose when a step specifies arm='right' or 'left'")
    parser.add_argument("--unsure-keeps-streak", action="store_true",
                        help="an 'unsure' answer no longer resets the yes streak")
    parser.add_argument("--hard-limit-seconds", type=float, default=None,
                        help="stop the whole run (error reply, no more motion requested) this many seconds after "
                             "the first request, whatever step it is on")
    parser.add_argument("--final-instruction", default="Stay still. Do not move.",
                        help="sent after the last step; UNVERIFIED that Wall-X stays still")
    parser.add_argument("--gray-out", action="store_true",
                        help="gray out the red cups the step does not need (front camera). "
                             "Edits the model input: get organizer approval first")
    parser.add_argument("--best-of-n", type=int, default=1,
                        help="ask Wall-X N times in parallel and forward the reply that ends "
                             "closest to the step's target. Needs --calibration or --no-handover")
    parser.add_argument("--no-handover", action="store_true",
                        help="with --best-of-n > 1, choose the reply with minimal left-arm motion/opening")
    parser.add_argument("--calibration", type=Path, help="calibration.json from demos.cups.calibrate")
    args, relay_argv = parser.parse_known_args(argv)
    if args.best_of_n < 1 or args.best_of_n > 4:
        parser.error("--best-of-n must be 1 to 4 (the service allows about 4 connections)")
    if args.best_of_n > 1 and not args.calibration and not args.no_handover:
        parser.error("--best-of-n needs --calibration or --no-handover")
    if (args.gray_out or (args.best_of_n > 1 and not args.no_handover)) and not imaging.pil_available():
        parser.error("gray-out and calibrated best-of-N need Pillow (pip install pillow) in this Python")
    return args, relay_argv


def _make_stage_arm_filter():
    """Hold the inactive arm at its frame-0 rest pose when a step's policy specifies one arm."""
    import numpy as np

    anchors = {}

    def _fill_like(template, value):
        if isinstance(template, np.ndarray):
            arr = np.asarray(value, dtype=template.dtype)
            return np.broadcast_to(arr, template.shape).copy()
        if isinstance(template, list):
            if template and isinstance(template[0], list):
                row = [float(x) for x in value]
                return [list(row) for _ in range(len(template))]
            return [float(value) for _ in range(len(template))]
        return template

    def _filter(reply, observation, agent):
        if not isinstance(reply, dict) or "error" in reply or "actions" not in reply:
            return None, {}
        state = ((observation.get("observation") or {}).get("state") or {})
        if observation.get("reset_history") is True or not anchors:
            anchors.clear()
            for arm_key in ("left_ee", "right_ee"):
                arm_state = state.get(arm_key) or {}
                if "position" in arm_state and "rotation_rpy" in arm_state and "gripper" in arm_state:
                    anchors[arm_key] = {
                        "position": [float(x) for x in arm_state["position"]],
                        "rotation_rpy": [float(x) for x in arm_state["rotation_rpy"]],
                        "gripper": float(arm_state["gripper"]),
                    }
        policy = getattr(agent, "view_policy", None) or {}
        active_arm = policy.get("arm", "either")
        if active_arm == "right":
            hold_arm = "left_ee"
        elif active_arm == "left":
            hold_arm = "right_ee"
        else:
            return None, {}
        actions = reply.get("actions")
        if not isinstance(actions, dict) or hold_arm not in actions or hold_arm not in anchors:
            return None, {}
        block = actions[hold_arm]
        if not isinstance(block, dict):
            return None, {}
        anchor = anchors[hold_arm]
        for field in ("position", "rotation_rpy", "gripper"):
            if field in block:
                block[field] = _fill_like(block[field], anchor[field])
        return reply, {"held_arm": hold_arm, "stage": policy.get("step", "")}

    return _filter


def build(args):
    """Create the supervisor and the relay options. Separate from main() for testing."""
    plan = load_plan(args.steps) if args.steps else DEFAULT_PLAN
    verifier = Verifier.from_env(cameras=tuple(c for c in args.verify_cameras.split(",") if c),
                                 image_max_side=args.verify_image_side)
    executor = None if args.sync_verify else ThreadPoolExecutor(max_workers=1)
    director = None
    director_executor = None
    if args.director_model and verifier.url:
        director = InstructionDirector(
            url=verifier.url, model=args.director_model, key=verifier.key,
            cameras=tuple(c for c in args.verify_cameras.split(",") if c) or ("front", "right_wrist"),
            image_max_side=args.verify_image_side,
        )
        director_executor = None if args.sync_verify else ThreadPoolExecutor(max_workers=1)
    gate = None
    if args.sync_gate and verifier.url:
        gate = SyncGateJudge(
            url=verifier.url, model=args.gate_model or verifier.model, key=verifier.key,
            cameras=tuple(c for c in args.verify_cameras.split(",") if c) or ("front", "right_wrist"),
            image_max_side=args.verify_image_side,
        )
    supervisor = StageSupervisor(plan, verifier, progress_path=args.progress_file,
                                 verify_every=args.verify_every, executor=executor,
                                 verify_interval_s=args.verify_interval,
                                 final_mode=args.final_mode,
                                 resume_window_s=args.resume_window,
                                 unsure_resets=not args.unsure_keeps_streak,
                                 final_instruction=args.final_instruction,
                                 director=director, director_executor=director_executor,
                                 director_interval_s=args.director_interval,
                                 gate=gate, gate_every=args.gate_every,
                                 gate_cooldown_s=args.gate_cooldown,
                                 hard_limit_s=args.hard_limit_seconds)
    if args.reset_progress:
        supervisor.reset()
    harness_kwargs = {"agent_error_closes": False}  # the supervisor never raises; belt and braces
    calibration = Calibration.load(args.calibration) if args.calibration else None
    if args.no_handover and args.best_of_n > 1:
        tracker = {"prev_r_delta": None}

        def _state_hook(observation, agent):
            if observation.get("reset_history") is True:
                tracker["prev_r_delta"] = None
            st = (observation.get("observation") or {}).get("state") or {}
            l_pos = (st.get("left_ee") or {}).get("position")
            left_pos = [round(float(x), 4) for x in l_pos] if l_pos is not None else None
            return {"stage": getattr(agent, "stage", ""), "left_pos": left_pos}, {}

        def _primary_ok(reply, notes):
            st = {"left_ee": {"position": notes["left_pos"]}} if notes.get("left_pos") else None
            ok, info = is_primary_clean(reply, st, notes.get("stage", ""))
            if ok:
                try:
                    rp = reply["actions"]["right_ee"]["position"]
                    tracker["prev_r_delta"] = (
                        float(rp[-1][0]) - float(rp[0][0]),
                        float(rp[-1][1]) - float(rp[0][1]),
                        float(rp[-1][2]) - float(rp[0][2]),
                    )
                except (KeyError, IndexError, TypeError, ValueError):
                    pass
            return ok, info

        def _selector(replies, notes):
            st = {"left_ee": {"position": notes["left_pos"]}} if notes.get("left_pos") else None
            choice, info = pick_right_arm_only(
                replies, st, notes.get("stage", ""), prev_right_delta=tracker["prev_r_delta"])
            if "chosen_r_delta" in info:
                tracker["prev_r_delta"] = tuple(info["chosen_r_delta"])
            return choice, info

        harness_kwargs.update(request_hook=_state_hook, primary_ok=_primary_ok,
                              reply_selector=_selector, best_of_n=args.best_of_n)
    elif args.gray_out or calibration is not None:
        hooks = CupsHooks(gray_out=args.gray_out, calibration=calibration)
        harness_kwargs["request_hook"] = hooks.request_hook
        if args.best_of_n > 1:
            harness_kwargs.update(reply_selector=hooks.reply_selector, best_of_n=args.best_of_n)
    if args.stage_arm_filter:
        harness_kwargs["reply_filter"] = _make_stage_arm_filter()
    meta = {"supervisor": "cups", "gray_out": args.gray_out, "best_of_n": args.best_of_n,
            "no_handover": args.no_handover, "stage_arm_filter": args.stage_arm_filter,
            "verify_every": args.verify_every, "vision_check": verifier.available,
            "async_verify": not args.sync_verify, "final_mode": args.final_mode}
    return supervisor, harness_kwargs, meta, verifier


def run(argv=None):
    from demos.harness import main

    args, relay_argv = parse(argv)
    supervisor, harness_kwargs, meta, verifier = build(args)
    if not verifier.available:
        print("NOTE: AGENT_CHAT_URL / AGENT_MODEL not set. Steps will not advance by vision; "
              "each one uses its request budget and then the next starts.", flush=True)
    if args.gray_out:
        print("NOTE: gray-out edits the front image Wall-X sees. Use only with organizer approval.",
              flush=True)
    if args.best_of_n > 1:
        print(f"NOTE: best-of-{args.best_of_n} sends {args.best_of_n} requests per step to Wall-X. "
              "Use only with organizer approval; the service may limit concurrent requests.",
              flush=True)
    asyncio.run(main(agent_factory=lambda url="", model="", key="": supervisor,
                     replan_each_request=True, needs_agent_service=False,
                     argv=relay_argv, harness_kwargs=harness_kwargs, recorder_meta=meta))


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")
        sys.exit(0)

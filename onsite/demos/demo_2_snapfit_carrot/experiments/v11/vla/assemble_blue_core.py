"""Pick the blue shell with the live WALLX policy, then push the core to seat.

The scene is the v17 two-part assembly with the core already on its mating
guide at the mouth (``guide="held_core"``): the blue shell is free on the
table, the core is a prismatic child of the shell.  Phase 1 reproduces the
CV-aligned blue-shell grasp from ``VLA_BLUE_GRASP_HANDOFF.md`` (front-camera
alignment + live WALLX chunks + simulator-side action screening).  Phase 2
keeps the right gripper holding the shell and pushes the exposed core back
into the guide with the closed left hand.

Every reported pass/fail value is measured on the simulated parts.  The
``--grasp scripted`` and ``--push scripted`` modes are controls, not VLA
results.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_blue_core \
      --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/blue-core --video
"""

import argparse
import asyncio
import base64
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from . import blue_cv
from . import sim_robot as sr
from .assemble_two_arm_v17 import (
    _face_center,
    _metrics,
    brace_body,
    closed_hand_push,
    grasp_pose,
    pose,
)
from .blue_grasp_feedback import BlueGraspFeedback
from .run import headers, rotation

SEAT_MM = 2.0


def park_left(robot, args):
    """Move the left arm to the scripted two-arm home while the right arm grasps.

    The blue-grasp trials were tuned with a top-down right hand at
    (0.28, -0.11, 0.26); the two-arm push needs the left hand at the scripted
    (0.22, +0.17, 0.42) pose.  Both arms are mirrored from one ``home_*`` set in
    the constructor, so the left arm is parked explicitly here.
    """
    if not args.park_left:
        return
    wire = np.array([args.left_x, args.left_y, args.left_z], float)
    orientation = rotation(np.radians([0.0, args.left_pitch, 0.0]))
    target = robot.tcp_from_wire(wire, orientation)
    print(f"left park: tcp {np.round(target * 1000, 1)} mm", flush=True)
    robot.move_tcp("left", target, orientation, duration=1.8, opening=1.5)
    robot.hold("left", 0.3, opening=1.5)


def build(args):
    robot = sr.Robot(
        sr.resolve_usd(args.usd),
        args.out,
        place=("blue", "orange"),
        design="v17",
        guide="held_core",
        table=0,
        part_x=args.part_x,
        home_x=args.home_x,
        home_y=args.home_y,
        home_z=args.home_z,
        home_pitch=args.home_pitch,
        home_yaw=args.home_yaw,
        home_opening=1.5,
        place_ys={"blue": args.blue_y},
        blue_v18_visual=args.blue_v18_visual,
    )
    robot.disable_snap()
    return robot


def request(instruction, robot, images):
    return {
        "instruction": instruction,
        "normalization": "provided",
        "embodiment": "quanta_x1_pro/gripper-g",
        "observation": {
            "images": {
                name: base64.b64encode(sr.jpeg(images[name])).decode()
                for name in sr.API_VIEWS if name in images
            },
            "state": robot.state(),
        },
    }


async def wallx_grasp(args, robot, recorder):
    """CV alignment then live WALLX chunks, with the same screening as sim_robot."""
    started = perf_counter()
    images = recorder.capture(stage="start", extra=robot.task_progress())
    detection = blue_cv.estimate_shell(images["front"], robot.table)
    if detection is None:
        return {"passed": False, "error": "blue shell not detected"}, images
    centre, yaw = detection

    def capture_cv(stage="cv_align"):
        return recorder.capture(stage=stage, force=True, extra=robot.task_progress())

    orientation = blue_cv.align_shell(robot, centre, yaw, capture_cv)
    images = recorder.last_images
    grasp = BlueGraspFeedback(
        robot,
        screen=True,
        constrain=True,
        observed_centre=centre,
        max_retries=0,
        vertical_reanchor=args.reanchor,
        screen_wrist_translation=args.screen_wrist_translation,
        pick_prompt=args.pick_prompt,
    )
    grasp.start_z = float(recorder.initial["blue"][2])
    tcp = robot.data.site("right_tcp").xpos
    expected = centre + [0, 0, blue_cv.STANDOFF]
    actual_rotation = robot.wire_pose("right")[1]
    error_cos = (np.trace(orientation.T @ actual_rotation) - 1) / 2
    orientation_error = float(np.degrees(np.arccos(np.clip(error_cos, -1, 1))))
    cv_ready = (grasp.stage == "descend" and np.linalg.norm(tcp - expected) <= .010
                and orientation_error <= 10)
    settings = {
        "cv_centre_m": np.asarray(centre).tolist(),
        "cv_yaw_deg": float(np.degrees(yaw)),
        "cv_tcp_xy_error_mm": float(np.linalg.norm(tcp[:2] - robot.grasp_centre("blue")[:2]) * 1000),
        "cv_orientation_error_deg": orientation_error,
        "cv_alignment_reached": bool(cv_ready),
        "cv_alignment_state_sha256": hashlib.sha256(
            np.r_[robot.data.qpos, robot.data.qvel, robot.data.ctrl].tobytes()
        ).hexdigest(),
    }
    if not cv_ready:
        return {"passed": False, "error": "CV alignment missed the grasp pose", **settings}, images

    if args.grasp == "scripted":
        capture_cv("script_start")
        blue_cv.scripted_grasp(robot, grasp, centre, orientation,
                               max(1, round(sr.FRAME_DT_S / robot.model.opt.timestep)),
                               capture_cv)
        result = grasp.snapshot()
        result.update(settings, mode="scripted", wallx_calls=0)
        return result, recorder.last_images

    url = args.relay or WALLX_URL
    hold_steps = max(1, round(sr.FRAME_DT_S / robot.model.opt.timestep))
    calls = 0
    wait_s = 0.0
    chunk_progress = []
    async with connect(url, additional_headers={} if args.relay else headers(args),
                       proxy=None, ping_interval=None, compression=None,
                       max_size=MAX_FRAME_BYTES) as ws:
        unpack(await asyncio.wait_for(ws.recv(), 120))
        for cycle in range(args.chunks):
            instruction = grasp.instruction()
            req = request(instruction, robot, images)
            validate_request(req)
            call_start = perf_counter()
            await ws.send(pack(req))
            calls += 1
            reply = unpack(await asyncio.wait_for(ws.recv(), 120))
            wait_s += perf_counter() - call_start
            if isinstance(reply, dict) and "error" in reply:
                return {"passed": False, "error": f"WALLX: {reply['error']}", **settings}, images
            (args.out / f"{cycle:03}_wallx.msgpack").write_bytes(pack(reply))
            actions = sr.decode_actions(reply)
            stage_before = grasp.stage
            actions, frame_limit, selected_axis, selected_relative = grasp.choose_actions(
                actions, args.frames, args.max_ik_error_mm, hold_steps)
            rows = 0
            tracked = True
            for index in range(frame_limit):
                command = robot.execute(actions, index, servo=True)
                rows += 1
                grasp.observe()
                ik_error = max(command[side]["ik_error_mm"] for side in sr.SIDES)
                stop = (ik_error > args.max_ik_error_mm or grasp.stage != stage_before)
                images = recorder.capture(
                    command, force=(stop or index == frame_limit - 1),
                    extra=robot.task_progress())
                recorder.write()
                if ik_error > args.max_ik_error_mm:
                    tracked = False
                    break
                if stop:
                    break
            chunk_progress.append({
                "chunk": cycle + 1,
                "accepted": tracked,
                "stage": stage_before,
                "rows": rows,
                "instruction": instruction,
                "selected_axis": selected_axis,
                "selected_wrist_translation": selected_relative == "wrist",
                **grasp.snapshot(),
            })
            print(f"cycle {cycle + 1}/{args.chunks}: {stage_before} -> {grasp.stage}, "
                  f"{grasp.peak_lift_mm:.2f} mm lift", flush=True)
            if grasp.stage == "hold":
                while grasp.stage == "hold":
                    robot.step(hold_steps)
                    grasp.observe()
                    images = recorder.capture(stage="hold_check",
                                              force=grasp.stage != "hold",
                                              extra=robot.task_progress())
                recorder.write()
            if not grasp.terminal:
                grasp.finish_chunk(stage_before)
            if grasp.terminal:
                break
    result = grasp.snapshot()
    result.update(settings, mode="wallx", wallx_calls=calls, wallx_wait_s=wait_s,
                  chunks=chunk_progress, trial_wall_s=perf_counter() - started)
    return result, images


def rebrace_at(robot, target, orientation, press_mm, record=None):
    """Re-establish the centred CoM pinch at the recorded table brace pose.

    ``brace_body()`` re-grasps at the *current* measured centre, which drifts a
    few millimetres after a VLA pick and lowers the pinch to 1.7-2.0 N.  Returning
    to the pose recorded before the pick gives the 2.6 N grip the scripted insert
    was tuned with.
    """
    robot.set_opening("right", 1.526)
    robot.hold("right", 0.4, opening=1.526, record=record)
    robot.move_tcp("right", target + np.array([0.0, 0.0, 0.12]), orientation,
                   duration=1.8, opening=1.526, record=record)
    robot.move_tcp("right", target, orientation, duration=1.8, opening=1.526, record=record)
    robot.move_tcp("right", target, orientation, duration=0.8, opening=1.526, record=record)
    robot.hold("right", 1.4, opening=0.0, record=record)
    pinch = robot.grasp_contact_force("blue")
    robot.move_tcp("right", target - np.array([0.0, 0.0, press_mm / 1000.0]), orientation,
                   duration=0.8, opening=0.0, record=record)
    robot.hold("right", 0.5, opening=0.0, record=record)
    print(f"re-brace(at target): pinch {pinch:.2f} N", flush=True)
    return pinch


async def request_chunk(args, observation):
    """One inference call per chunk, reconnecting on a dropped upstream socket."""
    url = args.relay or WALLX_URL
    auth = {} if args.relay else headers(args)
    for attempt in range(3):
        try:
            async with connect(url, additional_headers=auth, proxy=None, ping_interval=None,
                               compression=None, max_size=MAX_FRAME_BYTES) as ws:
                unpack(await asyncio.wait_for(ws.recv(), 30))
                await ws.send(pack(observation))
                return unpack(await asyncio.wait_for(ws.recv(), 60))
        except (ConnectionClosed, InvalidStatus, OSError, TimeoutError):
            if attempt == 2:
                raise
            await asyncio.sleep(0.5)


def settle_on_table(robot, recorder, target=None, orientation=None):
    """Put the held shell back on the table, still pinched, before the push.

    Lowering alone is not enough: with the core pulled 90 mm out, the held
    assembly pitches until the core's far end is ~21 mm below the shell.  Moving
    the right TCP to the recorded brace pose (the shell's CoM band at table
    height) lays the shell flat and lets the table take the insertion reaction.
    """
    record = lambda stage=None: recorder.capture(stage=stage, extra=robot.task_progress())
    before = robot.core_travel_mm()
    print(f"settle: blue z {pose(robot, 'blue')[0][2] * 1000:.2f} mm, "
          f"core z {pose(robot, 'orange')[0][2] * 1000:.2f} mm, "
          f"blue low {robot.lowest_vertex('blue') * 1000:.2f} mm, "
          f"core low {robot.lowest_vertex('orange') * 1000:.2f} mm", flush=True)
    if target is not None and orientation is not None:
        robot.move_tcp("right", target, orientation, duration=2.0, opening=0.0, record=record)
        robot.hold("right", 0.6, opening=0.0, record=record)
    # A small downward press preloads the table contact, as in brace_body().
    tcp_pos, tcp_matrix = (np.asarray(robot.data.site("right_tcp").xpos, float),
                           np.asarray(robot.data.site("right_tcp").xmat, float).reshape(3, 3))
    robot.move_tcp("right", tcp_pos - np.array([0.0, 0.0, 0.003]), tcp_matrix,
                   duration=0.8, opening=0.0, record=record)
    robot.hold("right", 0.4, opening=0.0, record=record)
    print(f"settle: blue z {pose(robot, 'blue')[0][2] * 1000:.2f} mm, "
          f"core low {robot.lowest_vertex('orange') * 1000:.2f} mm, "
          f"core travel {before:+.2f} -> {robot.core_travel_mm():+.2f} mm", flush=True)


def push_scripted(robot, recorder):
    record = lambda stage=None: recorder.capture(stage=stage, extra=robot.task_progress())
    body_pos, body_matrix = pose(robot, "blue")
    axis = body_matrix @ np.array([0.0, 1.0, 0.0])
    face = _face_center(robot, axis)
    standoff = face - axis * 0.10 + np.array([0.0, 0.0, 0.035])
    push_orientation = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    robot.set_opening("left", 0.0)
    robot.hold("left", 0.5, opening=0.0, record=record)
    robot.move_tcp("left", standoff, push_orientation, duration=2.2, opening=0.0, record=record)
    robot.hold("left", 0.3, opening=0.0, record=record)
    start = robot.core_travel_mm()
    print(f"push: axis {np.round(axis, 3)}, face {np.round(face * 1000, 1)} mm, "
          f"standoff {np.round(standoff * 1000, 1)} mm", flush=True)
    before_tcp = np.asarray(robot.data.site("left_tcp").xpos, float).copy()
    before_body = pose(robot, "blue")[0].copy()
    final = closed_hand_push(robot, axis, record, max_steps=60, nudge_mm=1.2)
    print(f"push: left tcp {np.round(before_tcp * 1000, 1)} -> "
          f"{np.round(np.asarray(robot.data.site('left_tcp').xpos) * 1000, 1)}, "
          f"body drift during push "
          f"{np.linalg.norm(pose(robot, 'blue')[0] - before_body) * 1000:.2f} mm", flush=True)
    return {"mode": "scripted", "start_mm": start, "final_mm": final}


async def push_wallx(args, robot, recorder):
    """Ask WALLX for a push and execute only the part that advances the guide."""
    record = lambda stage=None: recorder.capture(stage=stage, extra=robot.task_progress())
    body_pos, body_matrix = pose(robot, "blue")
    axis = body_matrix @ np.array([0.0, 1.0, 0.0])
    face = _face_center(robot, axis)
    standoff = face - axis * 0.10 + np.array([0.0, 0.0, 0.035])
    push_orientation = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    robot.set_opening("left", 0.0)
    robot.hold("left", 0.5, opening=0.0, record=record)
    robot.move_tcp("left", standoff, push_orientation, duration=2.2, opening=0.0, record=record)
    robot.hold("left", 0.3, opening=0.0, record=record)
    start = robot.core_travel_mm()

    progress = []
    calls = 0
    for cycle in range(args.push_chunks):
        images = recorder.last_images or robot.images()
        instruction = (
            "Push the exposed end of the yellow core along the blue shell's guide "
            "with the closed left gripper."
            if cycle % 2 == 0 else
            "Move the closed left gripper straight along the yellow core into the blue shell."
        )
        req = request(instruction, robot, images)
        validate_request(req)
        try:
            reply = await request_chunk(args, req)
        except (ConnectionClosed, InvalidStatus, OSError, TimeoutError) as error:
            progress.append({"chunk": cycle + 1, "error": str(error)})
            break
        calls += 1
        if isinstance(reply, dict) and "error" in reply:
            progress.append({"chunk": cycle + 1, "error": reply["error"]})
            break
        (args.out / f"push_{cycle:03}_wallx.msgpack").write_bytes(pack(reply))
        left, right = sr.decode_actions(reply)
        selected = screen_push(robot, axis, left, right, args.max_body_drift_mm,
                               args.push_step_mm)
        progress.append({"chunk": cycle + 1, **selected})
        recorder.capture(stage="push", force=True, extra=robot.task_progress())
        if abs(robot.core_travel_mm()) <= SEAT_MM:
            break
    return {"mode": "wallx", "start_mm": start, "final_mm": robot.core_travel_mm(),
            "wallx_calls": calls, "chunks": progress}


def screen_push(robot, axis, model_rows, right_rows, max_body_drift_mm=2.0,
                max_step_mm=5.0):
    """Preview absolute / relative / wrist translations and execute the best prefix.

    A prefix is rejected when the preview moves the blue shell more than
    ``max_body_drift_mm``: the insertion reaction must go into the table brace,
    not drag the shell across the table.  The per-chunk travel is capped at
    ``max_step_mm`` because the raw model proposal can jump far enough to wedge
    the core and shove the shell.
    """
    left = robot.state()["left_ee"]
    tcp = robot.tcp_from_wire(np.asarray(left["position"]), sr.rotation(left["rotation_rpy"]))
    positions = np.array([robot.tcp_from_wire(row[:3], sr.rotation(row[3:6])) for row in model_rows])
    proposals = {
        "absolute": (positions - tcp) @ axis,
        "tcp_relative": (positions - positions[0]) @ axis,
        "wrist_relative": (model_rows[:, :3] - model_rows[0, :3]) @ axis,
    }
    start = robot.slide_travel_mm()
    body_start = np.asarray(robot.data.body("blue").xpos, float).copy()
    live_data, live_opening = robot.data, robot.opening
    scratch = mj.MjData(robot.model)
    best_gain = .3
    selected = None
    rows = 0
    chosen = None
    worst_drift = 0.0
    try:
        robot.data = scratch
        for name, delta in proposals.items():
            mj.mj_copyData(scratch, robot.model, live_data)
            robot.opening = live_opening.copy()
            left_pos = np.asarray(left["position"]) + np.clip(
                delta, 0, max_step_mm / 1000.0)[:, None] * axis
            left_actions = np.column_stack(
                (left_pos, np.tile(left["rotation_rpy"], (32, 1)), np.zeros(32)))
            right_actions = np.column_stack(
                (np.tile(right_rows[0, :3], (32, 1)),
                 np.tile(right_rows[0, 3:6], (32, 1)),
                 np.full(32, live_opening["right"])))
            actions = (left_actions, right_actions)
            for index in range(31):
                command = robot.execute(actions, index, servo=True)
                if command["left"]["ik_error_mm"] > 20:
                    break
                drift = float(np.linalg.norm(
                    np.asarray(scratch.body("blue").xpos) - body_start) * 1000)
                worst_drift = max(worst_drift, drift)
                if drift > max_body_drift_mm:
                    break
                gain = robot.slide_travel_mm() - start
                if gain > best_gain:
                    best_gain = gain
                    selected, rows, chosen = name, index + 1, actions
                if abs(robot.slide_travel_mm()) <= SEAT_MM:
                    break
    finally:
        robot.data, robot.opening = live_data, live_opening
    if chosen is not None:
        for index in range(rows):
            robot.execute(chosen, index, servo=True)
    actual_drift = float(np.linalg.norm(
        np.asarray(robot.data.body("blue").xpos) - body_start) * 1000)
    return {"max_requested_mm": {name: float(delta.max() * 1000)
                                 for name, delta in proposals.items()},
            "selected": selected, "rows": rows, "travel_mm": robot.slide_travel_mm(),
            "preview_body_drift_mm": worst_drift, "body_drift_mm": actual_drift}


async def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    robot = build(args)
    park_left(robot, args)
    recorder = sr.Recorder(robot, args.out, args.video)
    settings = {
        "design": "v17",
        "guide": "held_core",
        "blue_y_m": args.blue_y,
        "grasp_mode": args.grasp,
        "push_mode": args.push,
        "home": [args.home_x, args.home_y, args.home_z, args.home_pitch, args.home_yaw],
        "robot_sha256": sr.usd_sha256(sr.resolve_usd(args.usd)),
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    print(f"layout: blue {np.round(pose(robot, 'blue')[0] * 1000, 1)} mm, "
          f"core {robot.core_travel_mm():+.1f} mm from seat", flush=True)
    brace_target = grasp_pose(robot, "blue", height=0.5)
    brace_orientation = rotation(np.array([0.0, math.pi / 2, math.pi / 2]))

    grasp_result, _ = await wallx_grasp(args, robot, recorder)
    print("grasp:", json.dumps(grasp_result, indent=2), flush=True)
    if not grasp_result.get("passed"):
        summary = {"passed": False, "stage": "grasp", "grasp": grasp_result, **settings}
        recorder.write()
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
        if args.video:
            sr.encode_video(args.out, "SnapFit v17 - blue shell grasp failed")
        return summary

    body_before = pose(robot, "blue")
    # Keep the right hand's accepted hold pose; the push only moves the left arm.
    if args.settle:
        settle_on_table(robot, recorder, brace_target, brace_orientation)
    if args.re_brace:
        # The VLA grasp is a lift test grip, not necessarily a brace: re-establish
        # the centred CoM pinch before pushing.
        if args.brace_mode == "target":
            pinch = rebrace_at(robot, brace_target, brace_orientation, args.brace_press_mm,
                               record=lambda stage=None: recorder.capture(
                                   stage=stage, extra=robot.task_progress()))
        else:
            pinch, moved, _ = brace_body(robot, record=lambda stage=None: recorder.capture(
                stage=stage, extra=robot.task_progress()))
            tcp_pos, tcp_matrix = (np.asarray(robot.data.site("right_tcp").xpos, float),
                                   np.asarray(robot.data.site("right_tcp").xmat,
                                              float).reshape(3, 3))
            robot.move_tcp("right", tcp_pos - np.array([0.0, 0.0,
                                                        args.brace_press_mm / 1000.0]),
                           tcp_matrix, duration=0.6, opening=0.0,
                           record=lambda stage=None: recorder.capture(
                               stage=stage, extra=robot.task_progress()))
            robot.hold("right", 0.3, opening=0.0)
            print(f"re-brace: body moved {moved:.2f} mm", flush=True)
        print(f"re-brace: pinch {pinch:.2f} N", flush=True)
        body_before = pose(robot, "blue")
    if args.push == "scripted":
        push_result = push_scripted(robot, recorder)
    else:
        push_result = await push_wallx(args, robot, recorder)
    print("push:", json.dumps(push_result, indent=2), flush=True)

    metrics = _metrics(robot, body_before)
    passed = bool(grasp_result.get("passed") and metrics["seated"]
                  and metrics["body_moved_mm"] <= 10.0)
    summary = {
        "passed": passed,
        "grasp": grasp_result,
        "push": push_result,
        "assembly": metrics,
        **settings,
        **robot.assist_state(),
    }
    recorder.write()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in
                      ("passed", "grasp", "push", "assembly")}, indent=2), flush=True)
    if args.video:
        video = sr.encode_video(args.out, "SnapFit v17 - WALLX blue-shell pick + core push")
        print(f"Replay video: {video}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--grasp", choices=("wallx", "scripted"), default="wallx")
    parser.add_argument("--push", choices=("wallx", "scripted"), default="scripted")
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay")
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--chunks", type=int, default=36)
    parser.add_argument("--push-chunks", type=int, default=6)
    parser.add_argument("--frames", type=int, default=31)
    parser.add_argument("--max-ik-error-mm", type=float, default=20.0)
    parser.add_argument("--part-x", type=float, default=0.28)
    parser.add_argument("--blue-y", type=float, default=-0.02)
    parser.add_argument("--home-x", type=float, default=0.28)
    parser.add_argument("--home-y", type=float, default=0.11)
    parser.add_argument("--home-z", type=float, default=0.26)
    parser.add_argument("--home-pitch", type=float, default=90.0)
    parser.add_argument("--home-yaw", type=float, default=90.0)
    parser.add_argument("--park-left", action="store_true", default=True)
    parser.add_argument("--no-park-left", dest="park_left", action="store_false")
    parser.add_argument("--left-x", type=float, default=0.22)
    parser.add_argument("--left-y", type=float, default=0.17)
    parser.add_argument("--left-z", type=float, default=0.42)
    parser.add_argument("--left-pitch", type=float, default=45.0)
    parser.add_argument("--brace-press-mm", type=float, default=4.0)
    parser.add_argument("--brace-mode", choices=("current", "target"), default="current")
    parser.add_argument("--max-body-drift-mm", type=float, default=4.0)
    parser.add_argument("--push-step-mm", type=float, default=5.0)
    parser.add_argument("--v18-visual", dest="blue_v18_visual", action="store_true",
                        help="render the blue shell with the v18 final white marks")
    parser.set_defaults(blue_v18_visual=False)
    parser.add_argument("--no-settle", dest="settle", action="store_false",
                        help="keep the shell in the air for the push instead of bracing it on the table")
    parser.set_defaults(settle=True)
    parser.add_argument("--no-re-brace", dest="re_brace", action="store_false",
                        help="keep the VLA pinch for the push instead of re-grasping at the CoM brace")
    parser.set_defaults(re_brace=True)
    parser.add_argument("--reanchor", action="store_true", default=True)
    parser.add_argument("--screen-wrist-translation", action="store_true", default=True)
    parser.add_argument("--pick-prompt", action="store_true", default=True)
    args = parser.parse_args(argv)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

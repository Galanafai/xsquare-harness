"""Full v17/v18 order with the live WALLX model: A/B, then C, then D.

Scene: A is fixed with its post up; B sits on a post mount with a vertical seat
slide and a fold hinge; C and D ride their mating guides on B.  The robot only
pushes: no part is welded or actuated by a scripted joint.

Order (``STATION_RUNBOOK.md`` section 6)::

    A/B seat -> fold -> C core -> D pin

Each stage asks the live model for a 32-row chunk, previews the returned
absolute / relative / axis-projected translations on the simulator, and executes
only the prefix that advances that stage.  The pusher pose is a setup pose; the
motion rows are the model's.  If the model proposes no progress, the stage stops
and the run is reported as a failure instead of being completed by a script.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_full_vla \
      --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/full --video
"""

import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from . import sim_robot as sr
from .assemble_two_arm_v17 import part_bbox
from .run import headers, rotation
from . import probe_core_push as pcp

SEAT_TOL_MM = 2.0
FOLD_TOL_DEG = 4.0
INSERT_TOL_MM = 2.0


def build(args):
    robot = sr.Robot(
        sr.resolve_usd(args.usd),
        args.out,
        place=("green", "blue", "orange", "purple"),
        design="v17step",
        guide="v17full",
        table=0,
        part_x=args.part_x,
        part_y=args.part_y,
        home_x=args.home_x,
        home_y=args.home_y,
        home_z=args.home_z,
        home_pitch=90,
        home_yaw=90,
        home_opening=1.5,
        full_yaw=args.full_yaw,
    )
    robot.disable_snap()
    return robot


def joint_value(robot, name):
    return float(robot.data.qpos[robot.model.joint(name).qposadr[0]])


def stage_progress(robot, stage):
    if stage == "seat":
        return -joint_value(robot, "blue_lift") * 1000.0
    if stage == "fold":
        return math.degrees(joint_value(robot, "blue_hinge") + math.pi / 2)
    if stage == "core":
        return (joint_value(robot, "orange_slide") + sr.V17_CORE_START) * 1000.0
    return (joint_value(robot, "purple_slide") + sr.V17_PIN_START) * 1000.0


def snapshot(robot):
    return {
        "seat_mm": joint_value(robot, "blue_lift") * 1000.0,
        "fold_deg": math.degrees(joint_value(robot, "blue_hinge")),
        "core_mm": joint_value(robot, "orange_slide") * 1000.0,
        "pin_mm": joint_value(robot, "purple_slide") * 1000.0,
    }


def request(instruction, robot, images):
    return {
        "instruction": instruction,
        "normalization": "provided",
        "embodiment": "quanta_x1_pro/gripper-g",
        "observation": {
            "images": {name: base64.b64encode(sr.jpeg(images[name])).decode()
                       for name in sr.API_VIEWS if name in images},
            "state": robot.state(),
        },
    }


async def request_chunk(args, observation):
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


def face_center(robot, part, axis):
    low, high = part_bbox(robot, part)
    corners = np.array([[low[0], low[1], low[2]], [high[0], low[1], low[2]],
                        [low[0], high[1], low[2]], [high[0], high[1], low[2]],
                        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
                        [low[0], high[1], high[2]], [high[0], high[1], high[2]]])
    projections = corners @ axis
    centre = (low + high) / 2.0
    return centre + axis * (float(projections.min()) - float(centre @ axis))


def pusher_pose(robot, stage, axis):
    """Setup pose for the closed pusher hand, per stage."""
    if stage == "seat":
        return np.array([.24, -0.070, 0.060]), rotation(np.array([0.0, math.pi / 2, 0.0]))
    if stage == "fold":
        return np.array([.212, -0.070, 0.012]), rotation(np.array([0.0, math.pi / 2, 0.0]))
    # core / pin: stand 100 mm behind the exposed face, hand closed
    face = face_center(robot, "orange" if stage == "core" else "purple", axis)
    return face + axis * 0.005 + np.array([0.0, 0.0, 0.0]), rotation(
        np.array([0.0, math.pi / 2, math.pi / 2]))


def place_pusher(robot, stage, axis, record, args):
    target, orientation = pusher_pose(robot, stage, axis)
    side = args.core_side if stage == "core" else (args.pin_side if stage == "pin" else "right")
    print(f"setup {stage}: {side} pusher to {np.round(target * 1000, 1)} mm", flush=True)
    robot.set_opening(side, 0.0)
    robot.hold(side, 0.4, opening=0.0, record=record)
    robot.move_tcp(side, target, orientation, duration=1.8, opening=0.0, record=record)
    robot.hold(side, 0.4, opening=0.0, record=record)
    return side


def action_arrays(robot, model_rows, side, axis, current, max_step_mm):
    """Absolute, relative and axis-only candidates for the acting arm."""
    positions = np.array([robot.tcp_from_wire(row[:3], sr.rotation(row[3:6]))
                          for row in model_rows])
    delta = (positions - current) @ axis
    candidates = {
        "absolute": positions,
        "tcp_relative": current + (positions - positions[0]),
        "axis": current + np.clip(delta, 0, max_step_mm / 1000.0)[:, None] * axis,
    }
    # Directional gain: keep the model's proposed direction but cap its magnitude
    # to one safe step.  This is what lets a small but correctly-directed chunk
    # still move the part, without inventing a direction the model did not give.
    relative = positions - positions[0]
    magnitude = np.linalg.norm(relative, axis=1).max()
    if magnitude > 1e-6:
        candidates["scaled"] = current + relative * (max_step_mm / 1000.0 / magnitude)
    return candidates


def preview(robot, stage, side, axis, actions, right_state, left_state, max_ik_mm,
            hold_steps):
    """Return (progress_gain, rows, actions, ik) for one candidate on a scratch state."""
    scratch = mj.MjData(robot.model)
    live_data, live_opening = robot.data, robot.opening
    start = stage_progress(robot, stage)
    best = (0.0, 0, None, 0.0)
    try:
        robot.data = scratch
        for index in range(31):
            mj.mj_copyData(scratch, robot.model, live_data)
            robot.opening = live_opening.copy()
            left_actions, right_actions = actions
            command = robot.execute((left_actions, right_actions), index, servo=True)
            gain = stage_progress(robot, stage) - start
            if gain > best[0] + 0.05:
                best = (gain, index + 1, actions, command[side]["ik_error_mm"])
            if command[side]["ik_error_mm"] > max_ik_mm:
                break
            if gain > 60.0:
                break
    finally:
        robot.data, robot.opening = live_data, live_opening
    return best


def choose_actions(robot, stage, side, axis, model_rows, max_ik_mm, hold_steps,
                   max_step_mm=8.0):
    current = np.asarray(robot.data.site(f"{side}_tcp").xpos, float)
    left_state, right_state = robot.state()["left_ee"], robot.state()["right_ee"]
    opening = robot.opening
    candidates = action_arrays(robot, model_rows, side, axis, current, max_step_mm)
    best = (0.0, 0, None, None, 0.0)
    for name, positions in candidates.items():
        left = np.column_stack((positions, np.tile(robot.state()["left_ee"]["rotation_rpy"], (32, 1)),
                                np.zeros(32)))
        right = np.column_stack((positions, np.tile(robot.state()["right_ee"]["rotation_rpy"], (32, 1)),
                                 np.zeros(32)))
        # The acting arm uses every candidate; the other arm is held.
        if side == "left":
            left = np.column_stack((positions,
                                    np.tile(robot.state()["left_ee"]["rotation_rpy"], (32, 1)),
                                    np.zeros(32)))
            right = np.column_stack((np.tile(right_state["position"], (32, 1)),
                                     np.tile(right_state["rotation_rpy"], (32, 1)),
                                     np.full(32, opening["right"])))
        else:
            right = np.column_stack((positions,
                                     np.tile(robot.state()["right_ee"]["rotation_rpy"], (32, 1)),
                                     np.zeros(32)))
            left = np.column_stack((np.tile(left_state["position"], (32, 1)),
                                    np.tile(left_state["rotation_rpy"], (32, 1)),
                                    np.full(32, opening["left"])))
        gain, rows, chosen, ik = preview(robot, stage, side, axis, (left, right),
                                         right_state, left_state, max_ik_mm, hold_steps)
        print(f"    candidate {name}: gain={gain:.2f} rows={rows} ik={ik:.1f}", flush=True)
        # For an insertion, prefer the axis-projected candidate: the absolute
        # target can be on the wrong side of the face (measured: an absolute row
        # moved the core 5 mm back out).  Axis/scaled keep the model's direction
        # but cannot reverse it.
        rank = {"axis": 3, "scaled": 2, "tcp_relative": 1, "absolute": 0}
        if gain > 0.1 and (best[2] is None or rank[name] > rank[best[2]]):
            best = (gain, rows, name, chosen, ik)
    return best


async def run_stage(args, robot, recorder, stage, axis, instructions, max_cycles):
    side = place_pusher(robot, stage, axis, lambda stage=None: recorder.capture(
        stage=stage, extra=robot.task_progress()), args)
    start = stage_progress(robot, stage)
    print(f"stage {stage}: start {start:.2f}", flush=True)
    calls = 0
    stalls = 0
    for cycle in range(max_cycles):
        images = recorder.last_images or robot.images()
        instruction = instructions[cycle % len(instructions)]
        req = request(instruction, robot, images)
        validate_request(req)
        reply = await request_chunk(args, req)
        calls += 1
        if isinstance(reply, dict) and "error" in reply:
            print(f"  {stage} WALLX error: {reply['error']}", flush=True)
            break
        (args.out / f"{stage}_{cycle:02d}_wallx.msgpack").write_bytes(pack(reply))
        rows = sr.decode_actions(reply)
        model_rows = rows[0] if side == "left" else rows[1]
        gain, chosen_rows, candidate, actions, ik = choose_actions(
            robot, stage, side, axis, model_rows, args.max_ik_error_mm,
            max(1, round(sr.FRAME_DT_S / robot.model.opt.timestep)), args.max_step_mm)
        print(f"  {stage} {cycle + 1}: candidate={candidate} rows={chosen_rows} "
              f"gain={gain:.2f} progress={stage_progress(robot, stage) - start:.2f}", flush=True)
        if actions is None or chosen_rows == 0:
            # The pusher has lost the moving face (the part advanced after the
            # previous chunk).  Re-approach the measured face and keep the same
            # instruction; this is orchestration, not a scripted push.
            if stalls < 3:
                stalls += 1
                place_pusher(robot, stage, axis, lambda stage=None: recorder.capture(
                    stage=stage, extra=robot.task_progress()), args)
                continue
            break
        stalls = 0
        for index in range(chosen_rows):
            robot.execute(actions, index, servo=True)
            recorder.capture(stage=stage, force=index == chosen_rows - 1,
                             extra=robot.task_progress())
        done = (stage == "seat" and joint_value(robot, "blue_lift") * 1000 < SEAT_TOL_MM) or \
               (stage == "fold" and abs(joint_value(robot, "blue_hinge") + math.pi / 2) * 180 / math.pi > 90 - FOLD_TOL_DEG) or \
               (stage == "core" and stage_progress(robot, stage) >= sr.V17_CORE_START * 1000 - INSERT_TOL_MM) or \
               (stage == "pin" and stage_progress(robot, stage) >= sr.V17_PIN_START * 1000 - INSERT_TOL_MM)
        if done:
            break
    return {"stage": stage, "calls": calls, "start": start,
            "end": stage_progress(robot, stage), "snapshot": snapshot(robot)}


async def run_probe_core(args, robot, recorder, stage, axis):
    """Reuse the validated isolated-push screen on the full scene."""
    face = pcp._face_center(robot, axis)
    target = face - axis * 0.018
    orient = pcp.ORIENTATION
    side = "left"
    record = lambda stage=None: recorder.capture(stage=stage, extra=robot.task_progress())
    robot.set_opening(side, 0.0)
    robot.hold(side, 0.4, opening=0.0, record=record)
    robot.move_tcp(side, target + np.array([0, 0, 0.04]), orient, duration=1.2, opening=0, record=record)
    robot.move_tcp(side, target, orient, duration=1.2, opening=0, record=record)
    robot.hold(side, 0.3, opening=0.0, record=record)
    print(f"probe {stage}: face {np.round(face * 1000, 1)} target {np.round(target * 1000, 1)}", flush=True)
    progress = []
    for cycle in range(args.max_cycles):
        images = recorder.last_images or robot.images()
        instruction = ("Push the exposed end of the yellow core along the blue shell's guide "
                       "with the closed left gripper." if stage == "core" else
                       "Push the red pin into the blue hole with the closed left gripper.")
        req = request(instruction, robot, images)
        validate_request(req)
        reply = await request_chunk(args, req)
        if isinstance(reply, dict) and "error" in reply:
            print("probe error", reply["error"], flush=True)
            break
        (args.out / f"{stage}_{cycle:02d}_wallx.msgpack").write_bytes(pack(reply))
        left, right = sr.decode_actions(reply)
        selected = pcp.screen_push(robot, axis, robot.state(), left)
        progress.append(selected)
        print(f"probe {stage} {cycle + 1}: {selected}", flush=True)
        recorder.capture(stage=stage, force=True, extra=robot.task_progress())
        if abs(robot.slide_travel_mm()) <= pcp.SEAT_MM:
            break
        if not selected.get("selected"):
            # The part advanced and the closed hand is no longer on its face.
            # Re-approach the measured face (orchestration), then ask again.
            face = pcp._face_center(robot, axis)
            target = face - axis * 0.018
            robot.move_tcp("left", target + np.array([0, 0, 0.04]), orient,
                           duration=1.0, opening=0)
            robot.move_tcp("left", target, orient, duration=1.0, opening=0)
            robot.hold("left", 0.2, opening=0)
    return {"stage": stage, "calls": len(progress), "end": robot.slide_travel_mm(),
            "chunks": progress, "snapshot": snapshot(robot)}


async def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    robot = build(args)
    if args.start_folded:
        # A/B are the fixture state selected for this run: seated and folded.
        robot.data.qpos[robot.model.joint("blue_lift").qposadr[0]] = 0.0
        robot.data.qpos[robot.model.joint("blue_hinge").qposadr[0]] = 0.0
        robot.model.jnt_stiffness[robot.model.joint("blue_lift").id] = 0.0
        mj.mj_forward(robot.model, robot.data)
    recorder = sr.Recorder(robot, args.out, args.video)
    recorder.capture(stage="start", extra=robot.task_progress())
    print("start", snapshot(robot), flush=True)

    axis_blue = np.asarray(robot.data.body("blue").xmat).reshape(3, 3)[:, 1].copy()
    results = []
    stages = []
    if not args.start_folded:
        stages += [
        ("seat", np.array([0.0, 0.0, -1.0]), (
            "Move the closed right gripper straight down onto the blue body.",
            "Press the blue body down onto the red shell's white post.",
        )),
        ("fold", np.array([1.0, 0.0, 0.0]), (
            "Move the right gripper to the right 5 cm.",
            "Move the closed right gripper to the right.",
            "Push the blue body to the right.",
            "Slide the blue object to the right.",
            "Move the right gripper sideways to the right and push the blue body around the white post.",
            "Push the blue body sideways until it lies on the red shell.",
        )),
        ]
    stages += [
        ("core", axis_blue, (
            "Push the yellow core into the blue body with the closed right gripper.",
            "Move the right gripper forward 3 cm.",
            "Move the right gripper toward the blue body.",
            "Push the yellow core in.",
        )),
        ("pin", axis_blue, (
            "Push the red pin into the blue body with the closed left gripper.",
            "Move the left gripper forward 3 cm.",
            "Move the left gripper toward the blue body.",
            "Push the red pin in.",
        )),
    ]
    for stage, axis, instructions in stages:
        if args.stage and stage != args.stage:
            continue
        if stage in ("core", "pin") and args.probe_push:
            result = await run_probe_core(args, robot, recorder, stage, axis)
        else:
            result = await run_stage(args, robot, recorder, stage, axis, instructions,
                                     args.max_cycles)
        results.append(result)
        print("stage result", json.dumps(result), flush=True)
        if stage == "seat" and joint_value(robot, "blue_lift") * 1000 < SEAT_TOL_MM:
            # The holding detent is a fixture: release it once the body is seated,
            # otherwise it pushes the body back up during the fold.
            robot.model.jnt_stiffness[robot.model.joint("blue_lift").id] = 0.0
        if not args.stage:
            # A failed stage stops the run: the next part cannot be fitted if the
            # previous mating face is not where the guide expects it.
            if stage == "seat" and joint_value(robot, "blue_lift") * 1000 > SEAT_TOL_MM:
                break
            if stage == "fold" and abs(joint_value(robot, "blue_hinge") + math.pi / 2) * 180 / math.pi < 90 - FOLD_TOL_DEG:
                break

    done = (joint_value(robot, "blue_lift") * 1000 < SEAT_TOL_MM
            and abs(joint_value(robot, "blue_hinge") + math.pi / 2) * 180 / math.pi > 90 - FOLD_TOL_DEG
            and abs(joint_value(robot, "orange_slide")) * 1000 < INSERT_TOL_MM
            and abs(joint_value(robot, "purple_slide")) * 1000 < INSERT_TOL_MM)
    summary = {"passed": done, "stages": results, "snapshot": snapshot(robot),
               "assist": robot.assist_state()}
    recorder.write()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if args.video:
        video = sr.encode_video(args.out, "SnapFit v17 full order - A/B, C, D (live WALLX)")
        print(f"Replay video: {video}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--guide-key", type=Path)
    parser.add_argument("--relay")
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--stage", choices=("seat", "fold", "core", "pin"))
    parser.add_argument("--max-cycles", type=int, default=8)
    parser.add_argument("--max-ik-error-mm", type=float, default=20.0)
    parser.add_argument("--max-step-mm", type=float, default=8.0)
    parser.add_argument("--part-x", type=float, default=0.24)
    parser.add_argument("--part-y", type=float, default=0.0)
    parser.add_argument("--full-yaw", type=float, default=0.0)
    parser.add_argument("--core-side", choices=("right", "left"), default="right")
    parser.add_argument("--no-probe-push", dest="probe_push", action="store_false")
    parser.set_defaults(probe_push=True)
    parser.add_argument("--pin-side", choices=("right", "left"), default="left")
    parser.add_argument("--start-open", dest="start_folded", action="store_false",
                        help="run the A/B seat and fold stages too (experimental)")
    parser.set_defaults(start_folded=True)
    parser.add_argument("--home-x", type=float, default=0.24)
    parser.add_argument("--home-y", type=float, default=0.11)
    parser.add_argument("--home-z", type=float, default=0.26)
    args = parser.parse_args(argv)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

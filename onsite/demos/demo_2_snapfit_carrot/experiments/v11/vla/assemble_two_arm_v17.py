"""SnapFit v17 (150 %), two arms, clean table: hold the body, insert, release, re-push.

Sequence (every motion is a physical grasp/servo move, no teleporting):

1. the right gripper grasps the blue body at its centre-of-mass white band and
   presses it onto the table (the only thing that resists the insertion reaction);
2. the left gripper picks the yellow core off the table (hardware force profile,
   ~2.6 N pinch) and lifts it clear;
3. it carries the core to the body's mouth in two legs and closes the loop on the
   *measured core pose* (not the fingertip): the hand-off pose is the CAD seat
   translated 90 mm out along the body axis, so the grip point stays outside the
   mouth;
4. the core is handed to the prismatic mating guide only after a measured alignment
   check; the weld's relative pose is taken from the current pose, so the hand-off
   cannot move the part;
5. holding it, the arm pushes the core in part-way, then **releases and retracts**
   before the open hand would have to enter the body, closes the hand, re-approaches
   the core's exposed trailing face and pushes it to the seat;
6. the verdict is measured on the parts, not on the guide: body displacement and
   rotation, core pose relative to the body's original seat, axial overlap, arrow
   direction and the guide travel.

The mating degree of freedom is a prismatic joint because MuJoCo's mesh-mesh pair is
convex-hull based: the nested core/body pair reports a constant -19.22 mm penetration
and the solid hull blocks the mouth. The body itself is *not* part of that model: it
is a free body held by the right gripper, and it is free to be pushed off the table if
the insertion reaction exceeds the grip.

    participant-guide/.venv/bin/python -m \\
        demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_two_arm_v17 --video
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import sim_robot as sr
from .run import rotation

PULL_MM = sr.HELD_PULL_MM
STAGE1_MM = 8.0          # inserted while still holding, before the open hand must release
STAGE2_TOL_MM = 1.0
SNAP_MIN_N = 1.0


# ---------------------------------------------------------------- geometry helpers
def part_bbox(robot, part):
    model, data = robot.model, robot.data
    body = model.body(part).id
    points = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body:
            continue
        mesh = model.geom_dataid[geom]
        start = model.mesh_vertadr[mesh]
        count = model.mesh_vertnum[mesh]
        matrix = data.geom_xmat[geom].reshape(3, 3)
        points.append(model.mesh_vert[start:start + count] @ matrix.T + data.geom_xpos[geom])
    merged = np.concatenate(points)
    return merged.min(axis=0), merged.max(axis=0)


def pose(robot, name):
    body = robot.data.body(name)
    return np.array(body.xpos, float), np.array(body.xmat, float).reshape(3, 3)


def tcp_pose(robot, side="left"):
    site = robot.data.site(f"{side}_tcp")
    return np.array(site.xpos, float), np.array(site.xmat, float).reshape(3, 3)


def angle_between(first, second):
    """Rotation angle (deg) taking orientation ``first`` to ``second``."""
    matrix = first.T @ second
    trace = max(-1.0, min(1.0, (float(np.trace(matrix)) - 1.0) / 2.0))
    return math.degrees(math.acos(trace))


def yaw_of(matrix):
    return math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))


def grasp_pose(robot, part, height=0.45):
    com = robot.grasp_centre(part)
    low, high = part_bbox(robot, part)
    return np.array([com[0], com[1], low[2] + height * (high[2] - low[2])])


# ---------------------------------------------------------------- arm primitives
def brace_body(robot, record=None):
    """Right arm: grasp the blue body at its CoM band and press it onto the table."""
    pose0 = pose(robot, "blue")[0].copy()
    tcp = grasp_pose(robot, "blue", height=0.5)
    orient = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    print(f"brace: right gripper to {np.round(tcp * 1000, 1)} mm", flush=True)
    robot.set_opening("right", 1.526)
    robot.hold("right", 0.4, opening=1.526, record=record)
    robot.move_tcp("right", tcp + np.array([0.0, 0.0, 0.12]), orient, duration=1.8,
                   opening=1.526, record=record)
    robot.move_tcp("right", tcp, orient, duration=1.8, opening=1.526, record=record)
    robot.move_tcp("right", tcp, orient, duration=0.8, opening=1.526, record=record)
    robot.hold("right", 1.4, opening=0.0, record=record)
    pinch = robot.grasp_contact_force("blue")
    robot.move_tcp("right", tcp - np.array([0.0, 0.0, 0.004]), orient, duration=0.8,
                   opening=0.0, record=record)
    robot.hold("right", 0.5, opening=0.0, record=record)
    moved = float(np.linalg.norm(pose(robot, "blue")[0] - pose0) * 1000)
    print(f"brace: pinch {pinch:.2f} N, body moved {moved:.2f} mm", flush=True)
    return pinch, moved, pose0


def pick_core(robot, record=None):
    """Left arm: table pick of the yellow core (vertical pinch).

    The grasp is deliberately *low* (25 % of the height): the pads' flat region then
    contacts the core's lower side band. Measured sweep: 25 % holds a 60 mm lift plus
    a 100 mm lateral move (54.9 mm of lift still held), 40 % holds the lift but is
    lost on the first lateral move, 55 %+ cannot lift at all - the tapered jaw wedges
    the 12.9 mm-thin v17 core out of the grip.
    """
    grasp = grasp_pose(robot, "orange", height=0.25)
    orient = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    before = pose(robot, "orange")[0].copy()
    print(f"pick: left gripper to {np.round(grasp * 1000, 1)} mm", flush=True)
    robot.set_opening("left", 1.526)
    robot.hold("left", 0.4, opening=1.526, record=record)
    robot.move_tcp("left", grasp + np.array([0.0, 0.0, 0.10]), orient, duration=1.8,
                   opening=1.526, record=record)
    robot.move_tcp("left", grasp, orient, duration=1.8, opening=1.526, record=record)
    robot.move_tcp("left", grasp, orient, duration=0.8, opening=1.526, record=record)
    robot.hold("left", 1.4, opening=0.0, record=record)
    pinch = robot.grasp_contact_force("orange")
    robot.move_tcp("left", grasp + np.array([0.0, 0.0, 0.06]), orient, duration=2.0,
                   opening=0.0, record=record)
    robot.hold("left", 0.4, opening=0.0, record=record)
    lifted = float((pose(robot, "orange")[0][2] - before[2]) * 1000)
    print(f"pick: pinch {pinch:.2f} N, lifted {lifted:.1f} mm", flush=True)
    return pinch, lifted, orient


def align_core(robot, target_pos, target_matrix, record=None, tol_mm=1.8, tol_deg=1.8,
               iterations=8):
    """Servo the *measured core pose* onto the target, correcting IK and slip."""
    error_mm = angle_deg = float("inf")
    for index in range(iterations + 1):
        core_pos, core_matrix = pose(robot, "orange")
        tcp_pos, tcp_matrix = tcp_pose(robot)
        # rigid TCP-in-core transform measured right now, so any slip is re-learned
        tcp_local = core_matrix.T @ (tcp_pos - core_pos)
        rot_local = core_matrix.T @ tcp_matrix
        error_mm = float(np.linalg.norm(target_pos - core_pos) * 1000)
        angle_deg = angle_between(core_matrix, target_matrix)
        print(f"  align {index}: core {error_mm:5.2f} mm / {angle_deg:5.2f} deg from the "
              f"hand-off pose", flush=True)
        if error_mm <= tol_mm and angle_deg <= tol_deg:
            break
        if index == iterations:
            break
        goal_pos = target_pos + target_matrix @ tcp_local
        goal_matrix = target_matrix @ rot_local
        duration = 2.8 if index == 0 else 1.6
        robot.move_tcp("left", goal_pos, goal_matrix, duration=duration, opening=0.0,
                       record=record)
        robot.hold("left", 0.2, opening=0.0, record=record)
        achieved = tcp_pose(robot)[0]
        print(f"  align {index}: tcp goal {np.round(goal_pos * 1000, 1)} achieved "
              f"{np.round(achieved * 1000, 1)} ik_err {np.linalg.norm(achieved - goal_pos) * 1000:.1f} mm",
              flush=True)
    return error_mm, angle_deg


def _face_center(robot, axis):
    """Centre of the core's trailing face (the one the closed hand pushes)."""
    low, high = part_bbox(robot, "orange")
    corners = np.array([[low[0], low[1], low[2]], [high[0], low[1], low[2]],
                        [low[0], high[1], low[2]], [high[0], high[1], low[2]],
                        [low[0], low[1], high[2]], [high[0], low[1], high[2]],
                        [low[0], high[1], high[2]], [high[0], high[1], high[2]]])
    projections = corners @ axis
    centre = (low + high) / 2.0
    return centre + axis * (float(projections.min()) - float(centre @ axis))


def closed_hand_push(robot, axis, record=None, max_steps=40, stop_travel_mm=None,
                     nudge_mm=3.0):
    """Closed left hand presses the core's exposed trailing face along the body axis.

    The finger front is a few millimetres ahead of the TCP, so the approach is done
    as a small search: step the TCP from 8 mm behind the face onto it and stop as soon
    as the core starts moving; then push it another 3 mm and measure again.
    """
    stall = 0
    previous = robot.core_travel_mm()
    for step in range(1, max_steps + 1):
        travel = robot.core_travel_mm()
        if abs(travel) <= STAGE2_TOL_MM:
            break
        if stop_travel_mm is not None and travel >= stop_travel_mm:
            break
        face = _face_center(robot, axis)
        tcp_pos, tcp_matrix = tcp_pose(robot)
        behind = face - axis * 0.020
        if np.linalg.norm(tcp_pos - behind) > 0.010:
            robot.move_tcp("left", behind, tcp_matrix, duration=0.9, opening=0.0,
                           record=record)
            robot.hold("left", 0.12, opening=0.0, record=record)
        for gap_mm in (8.0, 6.0, 4.0, 2.0, 0.0):
            goal = face - axis * (gap_mm / 1000.0)
            robot.move_tcp("left", goal, tcp_matrix, duration=0.5, opening=0.0,
                           record=record)
            robot.hold("left", 0.10, opening=0.0, record=record)
            if abs(robot.core_travel_mm() - previous) > 0.15:
                break
        # one more nudge: commanded penetration, the contact stops the hand
        robot.move_tcp("left", face + axis * (nudge_mm / 1000.0), tcp_matrix, duration=0.9,
                       opening=0.0, record=record)
        robot.hold("left", 0.12, opening=0.0, record=record)
        travel = robot.core_travel_mm()
        if step % 4 == 0 or abs(travel) <= STAGE2_TOL_MM:
            print(f"  push {step:2d}: core {travel:+7.2f} mm from the seat", flush=True)
        if abs(travel - previous) < 0.15:
            stall += 1
            if stall >= 8:
                print("  push: stalled - the hand is no longer reaching the core", flush=True)
                break
        else:
            stall = 0
        previous = travel
    return robot.core_travel_mm()


def correct_core_yaw(robot, target_matrix, record=None, iterations=3, tol_deg=1.5):
    """Rotate the wrist about the vertical until the held core's yaw matches the body.

    The pick leaves the thin v17 core rotated by ~12 deg in the pinch (the tapered
    jaw drags it while closing). Doing that correction at the lift pose, before any
    long translation, keeps the wrist rotation out of the carry - which is what made
    the core slip by another 20 deg in the earlier attempts.
    """
    for index in range(iterations + 1):
        core_pos, core_matrix = pose(robot, "orange")
        error = math.atan2(core_matrix[1, 0], core_matrix[0, 0]) - math.atan2(
            target_matrix[1, 0], target_matrix[0, 0])
        error = (error + math.pi) % (2.0 * math.pi) - math.pi
        print(f"  yaw {index}: core is {math.degrees(error):+.2f} deg from the body yaw",
              flush=True)
        if abs(math.degrees(error)) <= tol_deg or index == iterations:
            break
        tcp_pos, tcp_matrix = tcp_pose(robot)
        turn = np.array([[math.cos(-error), -math.sin(-error), 0.0],
                         [math.sin(-error), math.cos(-error), 0.0],
                         [0.0, 0.0, 1.0]])
        robot.move_tcp("left", tcp_pos, turn @ tcp_matrix, duration=2.6, opening=0.0,
                       record=record)
        robot.hold("left", 0.2, opening=0.0, record=record)
    return math.degrees(error)


def carry_to(robot, target_pos, target_matrix, record=None):
    """One long translation, keeping the current wrist orientation (no yaw change)."""
    core_pos, core_matrix = pose(robot, "orange")
    tcp_pos, tcp_matrix = tcp_pose(robot)
    tcp_local = core_matrix.T @ (tcp_pos - core_pos)
    goal = target_pos + target_matrix @ tcp_local
    print(f"carry: tcp goal {np.round(goal * 1000, 1)} mm", flush=True)
    robot.move_tcp("left", goal, tcp_matrix, duration=2.8, opening=0.0, record=record)
    robot.hold("left", 0.2, opening=0.0, record=record)


def rotate_body_to_core(robot, record=None):
    """Rotate the held blue body's yaw to match the core's yaw.

    The thin v17 core slips a few degrees in the pinch during a long translation. The
    cheap, physical fix is to rotate the *body* (it is held, and the table friction
    merely resists) instead of forcing the core to rotate inside the fingers: the
    relative arrow orientation is what has to be right at the seat.
    """
    body_matrix = pose(robot, "blue")[1]
    core_matrix = pose(robot, "orange")[1]
    error = math.atan2(core_matrix[1, 0], core_matrix[0, 0]) - math.atan2(
        body_matrix[1, 0], body_matrix[0, 0])
    error = (error + math.pi) % (2.0 * math.pi) - math.pi
    for index in range(3):
        body_matrix = pose(robot, "blue")[1]
        core_matrix = pose(robot, "orange")[1]
        error = math.atan2(core_matrix[1, 0], core_matrix[0, 0]) - math.atan2(
            body_matrix[1, 0], body_matrix[0, 0])
        error = (error + math.pi) % (2.0 * math.pi) - math.pi
        print(f"body yaw {index}: body is {math.degrees(error):+.2f} deg from the core",
              flush=True)
        if abs(math.degrees(error)) < 1.2:
            break
        tcp_pos, tcp_matrix = tcp_pose(robot, "right")
        turn = np.array([[math.cos(error), -math.sin(error), 0.0],
                         [math.sin(error), math.cos(error), 0.0],
                         [0.0, 0.0, 1.0]])
        robot.move_tcp("right", tcp_pos, turn @ tcp_matrix, duration=2.0, opening=0.0,
                       record=record)
        robot.hold("right", 0.3, opening=0.0, record=record)
    return math.degrees(error)


def align_core_position(robot, target_pos, target_matrix, record=None, tol_mm=1.5,
                        iterations=6):
    """Position-only closed loop: no wrist rotation, so the held core cannot slip."""
    error_mm = float("inf")
    for index in range(iterations + 1):
        core_pos, core_matrix = pose(robot, "orange")
        tcp_pos, tcp_matrix = tcp_pose(robot)
        error_mm = float(np.linalg.norm(target_pos - core_pos) * 1000)
        print(f"  position align {index}: {error_mm:5.2f} mm", flush=True)
        if error_mm <= tol_mm or index == iterations:
            break
        tcp_local = core_matrix.T @ (tcp_pos - core_pos)
        goal = target_pos + target_matrix @ tcp_local
        robot.move_tcp("left", goal, tcp_matrix, duration=1.2, opening=0.0, record=record)
        robot.hold("left", 0.15, opening=0.0, record=record)
    return error_mm


def release_and_retract(robot, axis, record=None, distance=0.06):
    """Open the hand, back it away from the core, close it again for the second push."""
    robot.set_opening("left", 1.526)
    robot.hold("left", 0.4, opening=1.526, record=record)
    tcp_pos, tcp_matrix = tcp_pose(robot)
    robot.move_tcp("left", tcp_pos - axis * distance, tcp_matrix, duration=1.2,
                   opening=1.526, record=record)
    robot.hold("left", 0.3, opening=1.526, record=record)
    robot.set_opening("left", 0.0)
    robot.hold("left", 0.6, opening=0.0, record=record)
    print(f"released and retracted; core stays at {robot.core_travel_mm():+.2f} mm",
          flush=True)


def _metrics(robot, body_before, handoff_ok=True, handoff_mm=0.0, handoff_deg=0.0,
             weld_mm=0.0, weld_deg=0.0, stage1=None):
    """Verdict measured on the parts (not on the guide joint)."""
    body_end, body_matrix = pose(robot, "blue")
    core_end, core_matrix = pose(robot, "orange")
    body_move = float(np.linalg.norm(body_end - body_before[0]) * 1000)
    body_turn = angle_between(body_before[1], body_matrix)
    relative_pos = body_matrix.T @ (core_end - body_end)
    relative_matrix = body_matrix.T @ core_matrix
    seat_error_mm = float(np.linalg.norm(relative_pos) * 1000)
    seat_error_deg = angle_between(relative_matrix, np.eye(3))
    low, high = part_bbox(robot, "orange")
    body_low, body_high = part_bbox(robot, "blue")
    axis = body_matrix @ np.array([0.0, 1.0, 0.0])

    def _span(lo, hi):
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                            for z in (lo[2], hi[2])])
        projections = corners @ axis
        return float(projections.min()), float(projections.max())

    core_lo, core_hi = _span(low, high)
    body_lo, body_hi = _span(body_low, body_high)
    core_len = core_hi - core_lo
    overlap = max(0.0, min(core_hi, body_hi) - max(core_lo, body_lo)) / max(core_len, 1e-9)
    proud = max(0.0, core_hi - body_hi, body_lo - core_lo) * 1000
    core_arrow = core_matrix @ np.array([0.0, 1.0, 0.0])
    arrow_error = math.degrees(math.acos(max(-1.0, min(1.0, float(core_arrow @ axis)))))
    inside_z = bool(low[2] > body_low[2] - 0.002 and high[2] < body_high[2] + 0.002)
    travel = robot.core_travel_mm()
    seated = abs(travel) <= 1.5 and seat_error_mm <= 4.0
    passed = bool(handoff_ok and seated and seat_error_deg <= 4.0 and body_move <= 10.0
                  and body_turn <= 5.0 and overlap >= 0.90 and arrow_error <= 5.0
                  and inside_z)
    result = {
        "handoff_ok": bool(handoff_ok),
        "handoff_residual_mm": round(handoff_mm, 2),
        "handoff_residual_deg": round(handoff_deg, 2),
        "weld_jump_mm": round(weld_mm, 3),
        "weld_jump_deg": round(weld_deg, 3),
        "stage1_travel_mm": round(stage1, 2) if stage1 is not None else None,
        "final_guide_mm": round(travel, 2),
        "body_moved_mm": round(body_move, 2),
        "body_rotated_deg": round(body_turn, 2),
        "core_seat_error_mm": round(seat_error_mm, 2),
        "core_seat_error_deg": round(seat_error_deg, 2),
        "core_overlap": round(overlap, 3),
        "core_proud_mm": round(proud, 2),
        "arrow_error_deg": round(arrow_error, 2),
        "core_inside_vertically": inside_z,
        "seated": bool(seated),
        "passed": passed,
    }
    return result


def run_guided(args):
    """Right arm holds the body; left arm inserts -> releases -> re-approaches -> pushes.

    The core starts on the mating guide at the mouth (90 mm out) because the table
    pick/carry of the 12.9 mm-thin v17 core is still unstable in this gripper model
    (see the sweep: the tapered jaw loses the core's yaw on a long translation).
    """
    usd = sr.resolve_usd(None)
    robot = sr.Robot(usd, args.out, place=("blue", "orange"), design="v17step",
                     guide="held_core", part_y=args.part_y, home_y=args.home_y,
                     table=args.table, home_x=args.home_x, home_z=args.home_z,
                     home_pitch=args.home_pitch, part_x=args.part_x,
                     place_ys={"blue": args.blue_y}, yaw_offsets={"orange": math.pi})
    recorder = sr.Recorder(robot, args.out, args.video)
    record = (lambda stage=None: recorder.capture(stage=stage)) if args.video else None
    if record:
        record(stage="start")
    print(f"layout: blue {np.round(pose(robot, 'blue')[0] * 1000, 1)} mm; core on the "
          f"guide at {robot.core_travel_mm():+.1f} mm", flush=True)

    brace_pinch, brace_move, _ = brace_body(robot, record)
    body_before = pose(robot, "blue")
    axis = body_before[1] @ np.array([0.0, 1.0, 0.0])

    # stand off behind the exposed trailing face with the hand vertical and closed
    push_orientation = rotation(np.array([0.0, math.radians(90), math.radians(90)]))
    face = _face_center(robot, axis)
    standoff = face - axis * 0.10 + np.array([0.0, 0.0, 0.035])
    robot.set_opening("left", 0.0)
    robot.hold("left", 0.5, opening=0.0, record=record)
    print(f"left hand stand-off: {np.round(standoff * 1000, 1)} mm, face "
          f"{np.round(face * 1000, 1)} mm", flush=True)
    robot.move_tcp("left", standoff, push_orientation, duration=2.2, opening=0.0,
                   record=record)
    robot.hold("left", 0.3, opening=0.0, record=record)

    # stage 1: insert part-way
    stage1 = closed_hand_push(robot, axis, record, max_steps=20,
                              stop_travel_mm=-PULL_MM + 35.0)
    print(f"stage 1: core {stage1:+.2f} mm from the seat", flush=True)
    # release, retract, close, re-approach the exposed trailing face
    release_and_retract(robot, axis, record)
    # stage 2: push to the seat
    final = closed_hand_push(robot, axis, record, max_steps=40)
    print(f"stage 2: core {final:+.2f} mm from the seat", flush=True)

    result = _metrics(robot, body_before, stage1=stage1)
    result["brace_pinch_n"] = round(brace_pinch, 2)
    result["brace_body_move_mm"] = round(brace_move, 2)
    print(json.dumps(result, indent=2), flush=True)
    recorder.write()
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    if args.video:
        sr.encode_video(args.out, "SnapFit v17 - two arms, hold body, insert / re-push")
    return result


def run(args):
    usd = sr.resolve_usd(None)
    robot = sr.Robot(usd, args.out, place=("blue", "orange"), design="v17step",
                     guide="held", part_y=args.part_y, home_y=args.home_y,
                     table=args.table, home_x=args.home_x, home_z=args.home_z,
                     home_pitch=args.home_pitch, part_x=args.part_x,
                     place_ys={"blue": args.blue_y, "orange": args.orange_y},
                     yaw_offsets={"orange": math.pi})
    data, model = robot.data, robot.model
    print(f"layout: blue {np.round(pose(robot, 'blue')[0] * 1000, 1)} mm, "
          f"core {np.round(pose(robot, 'orange')[0] * 1000, 1)} mm", flush=True)
    print(f"guide: pull-out {PULL_MM:.1f} mm, start travel {robot.core_travel_mm():+.1f} mm",
          flush=True)

    recorder = sr.Recorder(robot, args.out, args.video)
    record = (lambda stage=None: recorder.capture(stage=stage)) if args.video else None
    if record:
        record(stage="start")

    # ---- 1. right arm holds the body ---------------------------------------
    brace_pinch, brace_move, _ = brace_body(robot, record)
    body_pos, body_matrix = pose(robot, "blue")

    # ---- 2. left arm picks the core off the table ----------------------------
    pick_pinch, lift, orient = pick_core(robot, record)
    body_after_pick = pose(robot, "blue")[0]
    yaw_residual = correct_core_yaw(robot, pose(robot, "blue")[1], record)
    print(f"body moved while picking: "
          f"{np.linalg.norm(body_after_pick - body_pos) * 1000:.2f} mm", flush=True)

    # ---- 3. carry + closed-loop hand-off alignment --------------------------
    body_pos, body_matrix = pose(robot, "blue")
    axis = body_matrix @ np.array([0.0, 1.0, 0.0])
    target_pos = body_pos - axis * (PULL_MM / 1000.0)
    target_matrix = body_matrix.copy()
    print(f"hand-off target: core body at {np.round(target_pos * 1000, 1)} mm", flush=True)

    # 3a. long translation with the wrist orientation unchanged (the core keeps its
    # own yaw; rotating the wrist during the carry is what made it slip)
    carry_to(robot, target_pos, target_matrix, record)
    # 3b. the core has slipped a few degrees in the pinch: rotate the *held body* to
    # match it, then recompute the hand-off target from the body's new pose
    body_yaw_fix = rotate_body_to_core(robot, record)
    body_pos, body_matrix = pose(robot, "blue")
    axis = body_matrix @ np.array([0.0, 1.0, 0.0])
    target_pos = body_pos - axis * (PULL_MM / 1000.0)
    target_matrix = body_matrix.copy()
    align_mm = align_core_position(robot, target_pos, target_matrix, record)
    core_matrix = pose(robot, "orange")[1]
    align_deg = angle_between(core_matrix, target_matrix)
    print(f"hand-off residual: {align_mm:.2f} mm, {align_deg:.2f} deg", flush=True)
    body_before_insert = pose(robot, "blue")

    handoff_ok = align_mm <= 2.5 and align_deg <= 3.0
    print(f"hand-off {'ok' if handoff_ok else 'TOO LARGE'}: "
          f"{align_mm:.2f} mm, {align_deg:.2f} deg", flush=True)

    # ---- 4. hand the core to the mating guide (weld at the current pose) ----
    core_before = pose(robot, "orange")
    if handoff_ok:
        robot.engage_core(check=True)
    else:
        print("hand-off refused: not welding a mis-aligned part", flush=True)
    core_after = pose(robot, "orange")
    weld_jump_mm = float(np.linalg.norm(core_after[0] - core_before[0]) * 1000)
    weld_jump_deg = angle_between(core_before[1], core_after[1])
    print(f"weld: core moved {weld_jump_mm:.3f} mm / {weld_jump_deg:.3f} deg", flush=True)

    # ---- 5. insert, release, re-approach, push home -------------------------
    stage1_travel = robot.core_travel_mm()
    final_travel = stage1_travel
    if handoff_ok:
        # ---- 5a. insert part-way while still holding ---------------------------
        axis_matrix = pose(robot, "blue")[1]
        axis = axis_matrix @ np.array([0.0, 1.0, 0.0])
        stage1_target = -PULL_MM + STAGE1_MM
        tcp_pos, tcp_matrix = tcp_pose(robot)
        for step in range(1, 31):
            travel = robot.core_travel_mm()
            if travel >= stage1_target:
                break
            robot.move_tcp("left", tcp_pos + axis * 0.0015, tcp_matrix, duration=0.45,
                           opening=0.0, record=record)
            robot.hold("left", 0.08, opening=0.0, record=record)
            new_pos, tcp_matrix = tcp_pose(robot)
            tcp_pos = new_pos
        stage1_travel = robot.core_travel_mm()
        print(f"stage 1 (holding): core {stage1_travel:+.2f} mm from the seat", flush=True)

        # ---- 5b. release, retract, close the hand, re-approach the trailing face
        robot.set_opening("left", 1.526)
        robot.hold("left", 0.4, opening=1.526, record=record)
        tcp_pos, tcp_matrix = tcp_pose(robot)
        robot.move_tcp("left", tcp_pos - axis * 0.05, tcp_matrix, duration=1.2, opening=1.526,
                       record=record)
        robot.hold("left", 0.3, opening=1.526, record=record)
        robot.set_opening("left", 0.0)
        robot.hold("left", 0.6, opening=0.0, record=record)
        print(f"released; core stays at {robot.core_travel_mm():+.2f} mm", flush=True)

        # ---- 5c. closed-hand push to the seat -----------------------------------
        final_travel = closed_hand_push(robot, axis, record, max_steps=args.max_push_steps)
    else:
        print("skipping the insertion: the core is not handed off", flush=True)

    # ---- 6. verdict on the parts -------------------------------------------
    body_end, body_end_matrix = pose(robot, "blue")
    core_end, core_end_matrix = pose(robot, "orange")
    body_move = float(np.linalg.norm(body_end - body_before_insert[0]) * 1000)
    body_turn = angle_between(body_before_insert[1], body_end_matrix)
    # core pose relative to the body's *original* seat (identity relative transform)
    relative_pos = body_end_matrix.T @ (core_end - body_end)
    relative_matrix = body_end_matrix.T @ core_end_matrix
    seat_error_mm = float(np.linalg.norm(relative_pos) * 1000)
    seat_error_deg = angle_between(relative_matrix, np.eye(3))
    low, high = part_bbox(robot, "orange")
    body_low, body_high = part_bbox(robot, "blue")
    axis_body = body_end_matrix @ np.array([0.0, 1.0, 0.0])
    core_len = float(high.dot(axis_body) - low.dot(axis_body))
    core_lo = float(low.dot(axis_body))
    core_hi = float(high.dot(axis_body))
    body_lo = float(body_low.dot(axis_body))
    body_hi = float(body_high.dot(axis_body))
    overlap = max(0.0, min(core_hi, body_hi) - max(core_lo, body_lo)) / max(core_len, 1e-9)
    proud = max(0.0, core_hi - body_hi, body_lo - core_lo) * 1000
    core_arrow = core_end_matrix @ np.array([0.0, 1.0, 0.0])   # design arrow, body frame
    arrow_error = math.degrees(math.acos(max(-1.0, min(1.0, float(core_arrow @ axis)))))
    inside_z = bool(low[2] > body_low[2] - 0.002 and high[2] < body_high[2] + 0.002)
    seated = abs(final_travel) <= 1.5 and seat_error_mm <= 4.0
    passed = bool(handoff_ok and seated and seat_error_mm <= 6.0 and seat_error_deg <= 4.0
                  and body_move <= 10.0 and body_turn <= 3.0 and overlap >= 0.90
                  and arrow_error <= 5.0 and inside_z)
    result = {
        "brace_pinch_n": round(brace_pinch, 2),
        "brace_body_move_mm": round(brace_move, 2),
        "pick_pinch_n": round(pick_pinch, 2),
        "pick_lift_mm": round(lift, 1),
        "pick_yaw_residual_deg": round(yaw_residual, 2),
        "handoff_residual_mm": round(align_mm, 2),
        "handoff_residual_deg": round(align_deg, 2),
        "weld_jump_mm": round(weld_jump_mm, 3),
        "weld_jump_deg": round(weld_jump_deg, 3),
        "stage1_travel_mm": round(stage1_travel, 2),
        "final_guide_mm": round(final_travel, 2),
        "body_moved_mm": round(body_move, 2),
        "body_rotated_deg": round(body_turn, 2),
        "core_seat_error_mm": round(seat_error_mm, 2),
        "core_seat_error_deg": round(seat_error_deg, 2),
        "core_overlap": round(overlap, 3),
        "core_proud_mm": round(proud, 2),
        "arrow_error_deg": round(arrow_error, 2),
        "core_inside_vertically": inside_z,
        "seated": bool(seated),
        "handoff_ok": bool(handoff_ok),
        "passed": passed,
    }
    print(json.dumps(result, indent=2), flush=True)
    recorder.write()
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    if args.video:
        sr.encode_video(args.out, "SnapFit v17 - two arms, held body")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("/tmp/two_arm_v17"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--max-push-steps", type=int, default=40)
    parser.add_argument("--part-y", type=float, default=0.10)
    parser.add_argument("--home-y", type=float, default=0.17)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--home-x", type=float, default=0.22)
    parser.add_argument("--home-z", type=float, default=0.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--part-x", type=float, default=0.28)
    parser.add_argument("--blue-y", type=float, default=-0.02)
    parser.add_argument("--orange-y", type=float, default=0.16)
    parser.add_argument("--core-at-mouth", action="store_true",
                        help="two-arm hold + insert/release/re-push with the core "
                             "starting on the guide at the mouth")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.core_at_mouth:
        return run_guided(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(0 if main()["passed"] else 1)

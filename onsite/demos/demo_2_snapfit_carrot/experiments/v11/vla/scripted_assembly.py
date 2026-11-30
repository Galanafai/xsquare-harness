"""Scripted two-arm assembly of the v12 cover -- STATUS: does not complete.

This runner is kept as a documented negative result, not as a demo path. It
drives the official robot and scene through a scripted grasp / carry / seat
sequence to find out why a completed assembly is hard in this scene. It ends
with the cover several hundred millimetres from the CAD pose; use
``hinge_demo.py`` for the assembly result that does pass.

What it established (all reproduced, see ``SIMULATION.md`` §5/§6):

* the G wrist reaches at most about 45 deg of downward pitch when the wrist is
  high, and a full 90 deg only when the gripper base is around z=0.22-0.26 m;
  the scene therefore has to put the table plane at the robot base plane;
* a command needs ~0.3 s of simulated time to converge - commanding 14
  steps (28 ms) leaves the arm ~100 mm short and looks exactly like an IK fault;
* the cover is a C-shell: closing it onto the body is a 180 deg roll about its
  own long axis, which the wrist cannot produce while holding the part from
  above, and the part topples when stood upright on its base;
* there is no hinge or latch constraint, so even a correct placement is not
  retained after release.

The sequence below is what the investigation converged on:

1. right arm picks the blue main body and holds it clear of the table,
2. left arm picks the green cover and swings it around the hinge onto the body,
3. both grippers release; the cover is retained only by simulated contact,
4. the final part poses are scored against the CAD assembly transform.

The grasp is a kinematic attachment (the part rides with the gripper once the
fingers close), matching the repo's established hybrid model; everything after
release is MuJoCo contact and gravity. No pose snapping is applied.

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.scripted_assembly \
      --out /tmp/snapfit-assembly --video
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import sim_robot
from .sim_robot import Robot, Recorder, SIDES, TABLE, encode_video, fmt
from .run import rotation
from .trial200 import DESIGN_V12

CHECKS = DESIGN_V12 / "checks" / "assembly_check.json"
# v12 hinge axis for the cover: the CAD transform is a 180 deg turn about Z.
COVER_ASSEMBLY = np.array(json.loads(CHECKS.read_text())["transforms"]["A_Cover_Trial200_v12"], float)
COVER_ASSEMBLY[:3, 3] /= 1000


def transform(matrix, shift):
    result = np.eye(4)
    result[:3, :3] = matrix
    result[:3, 3] = shift
    return result


def inverse(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -matrix[:3, :3].T @ matrix[:3, 3]
    return result


def rotation_of(matrix):
    return matrix[:3, :3]


class Assembly:
    """Scripted pick / carry / place sequence on the shared scene."""

    def __init__(self, robot, recorder, part_y=.09, grasp_pitch=85.0):
        self.robot = robot
        self.recorder = recorder
        self.part_y = part_y
        self.grasp_pitch = grasp_pitch
        self.held = {}      # side -> (part, offset in gripper frame)
        self.stage = "start"

    # -- primitives ---------------------------------------------------------
    def tool(self, side):
        position, orientation = self.robot.wire_pose(side)
        return transform(orientation, position)

    def part_pose(self, part):
        body = self.robot.data.body(part)
        return transform(body.xmat.reshape(3, 3), body.xpos)

    # The arm is driven by position servos, so a command needs real simulated
    # time to converge: 150 steps x 2 ms = 0.3 s. Commanding 14 steps (28 ms)
    # leaves the arm ~100 mm short and looks like an IK failure.
    SETTLE_STEPS = 150

    def move(self, side, tcp, orientation, opening=None, steps=None):
        self.robot.ik(side, np.asarray(tcp, float), orientation, 220)
        for address, actuator in zip(self.robot.joint_q[side], self.robot.arm_act[side]):
            self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
        if opening is not None:
            self.robot.set_opening(side, opening)
        self.step(self.SETTLE_STEPS if steps is None else steps)

    def move_wire(self, side, position, orientation, opening=None, steps=None):
        """Drive the gripper *base* (the WALLX EE frame) to a pose."""
        tcp = np.asarray(position, float) + orientation @ sim_robot.TCP
        self.robot.ik(side, tcp, orientation, 220)
        for address, actuator in zip(self.robot.joint_q[side], self.robot.arm_act[side]):
            self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
        if opening is not None:
            self.robot.set_opening(side, opening)
        self.step(self.SETTLE_STEPS if steps is None else steps)

    CAPTURE_EVERY = 8

    def step(self, count):
        for index in range(count):
            self.robot.step(1)
            self.carry()
            if index % self.CAPTURE_EVERY == 0:
                self.recorder.capture({"stage": self.stage,
                                       "held": {k: v[0] for k, v in self.held.items()}})

    def carry(self):
        for side, (part, offset) in self.held.items():
            pose = self.tool(side) @ offset
            address = self.robot.model.joint(f"{part}_free").qposadr[0]
            self.robot.data.qpos[address:address + 3] = pose[:3, 3]
            quat = sim_robot.quat_from_matrix(pose[:3, :3])
            self.robot.data.qpos[address + 3:address + 7] = quat
            dof = self.robot.model.joint(f"{part}_free").dofadr[0]
            self.robot.data.qvel[dof:dof + 6] = 0

    def attach(self, side, part):
        self.held[side] = (part, inverse(self.tool(side)) @ self.part_pose(part))

    def release(self, side):
        self.held.pop(side, None)

    # -- a grasp: approach along -approach, close, lift ---------------------
    def grasp(self, side, target, approach_pitch_deg, close_to):
        """Approach along the approach axis, descend onto the grasp point and close.

        Returns the grasp orientation so the caller can lift while the part is
        attached (attaching only after a lift would record a bogus offset).
        """
        pitch = math.radians(approach_pitch_deg)
        orientation = rotation(np.array([0.0, pitch, 0.0]))
        approach = orientation @ np.array([1.0, 0, 0])
        target = np.asarray(target, float)
        self.stage = f"approach {side}"
        for distance in (0.13, 0.085, 0.045, 0.015):
            self.move(side, target - approach * distance, orientation, opening=self.robot.opening[side])
        self.stage = f"grasp {side}"
        self.move(side, target, orientation, opening=close_to, steps=12)
        return orientation

    def lift(self, side, orientation, distance, steps=12):
        self.stage = f"lift {side}"
        current = self.robot.wire_pose(side)[0].copy()
        self.move_wire(side, current + np.array([0, 0, distance]), orientation,
                       opening=self.robot.opening[side], steps=steps)

    # -- the sequence -------------------------------------------------------
    def run(self):
        robot = self.robot
        self.stage = "start"
        self.step(20)

        # 1. right arm lifts the main body clear of the table, then sets it back
        blue_target = self.part_centre("blue")
        blue_start = self.part_pose("blue")
        blue_orientation = self.grasp("right", blue_target, self.grasp_pitch, 0.55)
        self.attach("right", "blue")
        self.lift("right", blue_orientation, 0.06, steps=40)
        self.stage = "set main body down"
        self.carry_to("right", blue_start, steps=40)
        self.release("right")
        self.stage = "retreat right"
        self.move_wire("right", robot.wire_pose("right")[0] + np.array([-0.04, 0, 0.08]),
                       blue_orientation, opening=1.4)
        self.step(40)

        # 2. left arm picks the cover and snaps it onto the body
        body = self.part_pose("blue")
        hinge = (COVER_ASSEMBLY[0, 3] / 2, COVER_ASSEMBLY[1, 3] / 2)
        closed = body @ COVER_ASSEMBLY

        def arc(degrees):
            """Cover pose after rotating the assembled pose about the hinge."""
            return body @ hinge_pose(hinge, math.radians(degrees)) @ COVER_ASSEMBLY

        green_target = self.part_centre("green")
        green_orientation = self.grasp("left", green_target, self.grasp_pitch, 0.55)
        self.attach("left", "green")
        self.lift("left", green_orientation, 0.09, steps=40)
        self.stage = "seat cover"
        self.carry_to("left", closed, steps=90)
        placement = self.score(closed)
        self.stage = "release cover"
        self.release("left")
        self.move_wire("left", robot.wire_pose("left")[0] + np.array([0, 0, 0.07]),
                       rotation(np.array([0.0, math.radians(self.grasp_pitch), 0.0])), opening=1.4)
        self.stage = "settle"
        self.step(80)
        settled = self.score(closed)
        return {"placement_before_release": placement, "after_settle": settled}

    def set_part(self, part, pose):
        """Write a prop's free joint straight from a pose (used during carry)."""
        address = self.robot.model.joint(f"{part}_free").qposadr[0]
        self.robot.data.qpos[address:address + 3] = pose[:3, 3]
        self.robot.data.qpos[address + 3:address + 7] = sim_robot.quat_from_matrix(pose[:3, :3])
        dof = self.robot.model.joint(f"{part}_free").dofadr[0]
        self.robot.data.qvel[dof:dof + 6] = 0

    def carry_to(self, side, target_pose, steps):
        """Carry a held part along a rigid path to ``target_pose``.

        The part follows the exact path (translation lerp + quaternion slerp);
        the gripper is commanded to the matching pose and follows as closely as
        its joint limits allow. Deriving the part from the gripper instead would
        let an unreachable wrist pose drag the part out of the workspace, which
        is what an earlier version did.
        """
        part, offset = self.held[side]
        start = self.part_pose(part)
        for index in range(1, steps + 1):
            fraction = index / steps
            pose = np.eye(4)
            pose[:3, :3] = _slerp(start[:3, :3], target_pose[:3, :3], fraction)
            pose[:3, 3] = start[:3, 3] + fraction * (target_pose[:3, 3] - start[:3, 3])
            self.set_part(part, pose)
            ideal = pose @ inverse(offset)
            tcp = ideal[:3, 3] + ideal[:3, :3] @ sim_robot.TCP
            self.robot.ik(side, tcp, ideal[:3, :3], 120, restarts=0)
            for address, actuator in zip(self.robot.joint_q[side], self.robot.arm_act[side]):
                self.robot.data.ctrl[actuator] = self.robot.data.qpos[address]
            self.robot.step(1)
            self.recorder.capture({"stage": self.stage,
                                   "held": {k: v[0] for k, v in self.held.items()}})

    def part_centre(self, part):
        """Centre of a prop's bounding box in world coordinates (grasp point)."""
        body = self.robot.model.body(part).id
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for geom in range(self.robot.model.ngeom):
            if self.robot.model.geom_bodyid[geom] != body:
                continue
            mesh = self.robot.model.geom_dataid[geom]
            start = self.robot.model.mesh_vertadr[mesh]
            count = self.robot.model.mesh_vertnum[mesh]
            matrix = self.robot.data.geom_xmat[geom].reshape(3, 3)
            points = self.robot.model.mesh_vert[start:start + count] @ matrix.T + self.robot.data.geom_xpos[geom]
            low = np.minimum(low, points.min(axis=0))
            high = np.maximum(high, points.max(axis=0))
        return (low + high) / 2

    def score(self, target):
        body = self.part_pose("blue")
        cover = self.part_pose("green")
        relative = inverse(body) @ cover
        error = inverse(target) @ relative
        position_error = float(np.linalg.norm(error[:3, 3]) * 1000)
        angle = math.degrees(math.acos(float(np.clip((np.trace(error[:3, :3]) - 1) / 2, -1, 1))))
        return {"cover_position_error_mm": position_error, "cover_rotation_error_deg": angle}


def _quat(matrix):
    return sim_robot.quat_from_matrix(matrix)


def _matrix(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _slerp(start, goal, fraction):
    """Quaternion slerp; stable for the 180 deg cover transform."""
    a, b = _quat(start), _quat(goal)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        value = a + fraction * (b - a)
    else:
        theta = math.acos(min(1.0, dot))
        value = (math.sin((1 - fraction) * theta) * a + math.sin(fraction * theta) * b) / math.sin(theta)
    return _matrix(value / np.linalg.norm(value))


def hinge_pose(point, angle):
    """Rigid pose of an object rotated by ``angle`` about a vertical axis at ``point``."""
    c, s = math.cos(angle), math.sin(angle)
    rotation_ = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    offset = np.array([point[0], point[1], 0.0]) - rotation_ @ np.array([point[0], point[1], 0.0])
    return transform(rotation_, offset)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--part-y", type=float, default=.09)
    parser.add_argument("--home-y", type=float, default=.06)
    parser.add_argument("--home-x", type=float, default=.27)
    parser.add_argument("--home-z", type=float, default=.34)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--table", type=float, default=0.0,
                        help="table top height: the robot base is clamped to the table plane")
    parser.add_argument("--grasp-pitch", type=float, default=85.0, help="downward grasp pitch (deg)")
    parser.add_argument("--upright", action="store_true", help="stand the parts on their long axis")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args(argv)

    usd = sim_robot.resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    robot = Robot(usd, args.out, two_parts=True, part_y=args.part_y, home_y=args.home_y,
                  table=args.table, home_x=args.home_x, home_z=args.home_z,
                  home_pitch=args.home_pitch, upright=args.upright)
    recorder = Recorder(robot, args.out, args.video)
    recorder.capture({"stage": "start"})
    assembly = Assembly(robot, recorder, args.part_y, args.grasp_pitch)
    result = assembly.run()
    recorder.write()
    final = {
        "mode": "scripted reference assembly (kinematic carry, physical release)",
        "part_y": args.part_y,
        "frames": recorder.frames,
        **result,
        "stages": sorted({frame["command"]["stage"] for frame in recorder.trace if frame.get("command")}),
    }
    (args.out / "summary.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))
    if args.video:
        video = encode_video(args.out, "SNAPFIT V12 / REFERENCE ASSEMBLY / OFFICIAL X2REAL G-GRIPPER")
        if video:
            print(f"Replay video: {video}")


if __name__ == "__main__":
    main()

"""Simulation-only WALLX orchestration for picking up the blue shell."""

from copy import copy

import mujoco as mj
import numpy as np

from .run import rotation
from .hybrid import rpy as matrix_rpy


class BlueGraspFeedback:
    """Choose WALLX instructions using simulated grasp feedback."""

    INSTRUCTIONS = {
        "approach": "Move the open right gripper just above the white pad on the blue shell. Keep it open.",
        "orient": "Point the right fingers straight down and turn the open jaws across the blue shell's white stripe. Keep the fingertips at the same point.",
        "center": "With the right gripper still pointing down, center its open fingers just above the white stripe.",
        "descend": "Lower the open right gripper onto the white pad so the fingers straddle the blue shell.",
        "close": "Close the right gripper around the blue shell at the white pad. Keep the wrist still.",
        "lift": "Lift the blue shell straight up with the right gripper. Keep the gripper closed.",
        "hold": "Hold the blue shell still in the air with the right gripper closed.",
        "retry": "Open the right gripper and move it straight up away from the blue shell.",
    }
    CHUNK_LIMIT = {"approach": 8, "orient": 20, "center": 8, "descend": 5, "close": 4,
                   "lift": 5, "hold": 7, "retry": 4}
    SCREENED_INSTRUCTIONS = {
        "approach": (
            "Position the open right gripper directly over the middle of the blue object.",
            "Pick up the blue object by the white stripe with your right gripper.",
        ),
        "orient": (
            "Rotate the right wrist to point the open gripper straight down at the table.",
            "Turn the right wrist so one jaw is on each side of the long blue shell, perpendicular to its length.",
            "Rotate the right gripper a quarter turn around the vertical axis. Keep the jaws open.",
            "Set up a top-down pinch grasp with the right gripper over the blue shell's white band.",
        ),
        "center": (
            "Move the open right gripper directly above the white stripe on the blue shell. Keep pointing down.",
            "Bring the open right fingertips a little closer to the blue shell without touching it.",
        ),
        "descend": (
            "Move the right gripper straight down 4 cm. Keep the same horizontal position and keep it open.",
            "Move the open right fingers down on either side of the white stripe on the blue object.",
            "Lower the right wrist vertically toward the table without rotating the gripper.",
            "Bring the open jaws down to the side walls of the blue piece.",
        ),
        "close": (
            "Keep the right wrist in the same position and squeeze the blue object between both fingers.",
            "Close the right gripper without moving the wrist.",
        ),
        "lift": (
            "Move the right gripper straight up 6 cm while maintaining the current grip.",
            "Pick up the blue object and keep it raised above the table.",
            "Raise the right wrist vertically and squeeze the blue object firmly.",
        ),
        "hold": (
            "Stop moving both wrists. Keep holding the blue object in the right fingers.",
            "Keep the right gripper closed and hold its position.",
        ),
        "retry": (
            "Open the right gripper without moving horizontally.",
            "Release the blue object and lift the open right gripper straight up.",
        ),
    }

    def __init__(self, robot, screen=False, constrain=False, align=False, split_align=False,
                 reanchor_align=False, axis_screen=False, directional_align=False,
                 compare_targets=False, screen_hold=False, fine_center=False,
                 descent_feedback=False, observed_centre=None, max_retries=1,
                 vertical_reanchor=False, screen_wrist_translation=False, pick_prompt=False):
        self.robot = robot
        self.screen = screen
        self.constrain = constrain
        self.align = align
        self.split_align = split_align
        self.reanchor_align = reanchor_align
        self.axis_screen = axis_screen
        self.directional_align = directional_align
        self.compare_targets = compare_targets
        self.screen_hold = screen_hold
        self.fine_center = fine_center
        self.descent_feedback = descent_feedback
        self.observed_centre = observed_centre
        self.max_retries = max_retries
        self.vertical_reanchor = vertical_reanchor
        self.screen_wrist_translation = screen_wrist_translation
        self.pick_prompt = pick_prompt
        self.reached_above = False
        self.reached_aligned = False
        self.start_z = float(robot.data.body("blue").xpos[2])
        self.stage = "approach"
        self.stage_chunks = 0
        self.retries = 0
        self.failures = []
        self.pinch_since = None
        self.pinch_s = 0.0
        self.held_since = None
        self.current_hold_s = 0.0
        self.best_hold_s = 0.0
        self.peak_lift_mm = 0.0
        self.peak_clearance_mm = 0.0
        self.closest_tcp_mm = float("inf")
        self.observe()

    @property
    def terminal(self):
        return self.stage in ("passed", "failed")

    def instruction(self):
        prompts = (self.INSTRUCTIONS[self.stage], *self.SCREENED_INSTRUCTIONS[self.stage])
        if self.pick_prompt and self.stage == "descend":
            prompts = ("Pick up the blue shell by the white band with the right gripper.",
                       prompts[0], "Grasp the blue object in front of the right gripper and lift it.",
                       *prompts[1:])
        if self.align and self.stage in ("approach", "center"):
            target = ("Keep the right gripper open." if self.split_align else
                      "Keep the right gripper open and point both fingers straight down.")
            delta = -self.error + [0, 0, .030]
            axis = int(np.argmax(np.abs(delta)))
            direction = (("backward", "forward"), ("right", "left"), ("down", "up"))[axis]
            movement = direction[int(delta[axis] > 0)]
            prompts += (
                f"Move the right gripper {movement} {abs(delta[axis]) * 100:.0f} cm towards the blue shell. {target}",
                f"{target} Center the fingertips above the white stripe on the blue shell.",
            )
        if self.directional_align and self.stage == "orient":
            if self.tilt_deg > 15:
                correction = f"Tilt the right wrist down by {self.tilt_deg:.0f} degrees to point the fingers at the table."
            else:
                direction = "counterclockwise" if self.yaw_correction_deg >= 0 else "clockwise"
                correction = (f"Turn the right gripper {direction} by {abs(self.yaw_correction_deg):.0f} degrees "
                              "around the vertical axis, viewed from above.")
            hint = f"{correction} Keep the fingertips in place and keep the jaws open."
            # Interleave feedback prompts with the existing instructions.
            if self.stage_chunks % 2 == 0:
                return hint
            return prompts[(self.stage_chunks // 2) % len(prompts)]
        if self.descent_feedback and self.stage == "descend":
            if self.stage_chunks % 2 == 0:
                cm = max(.3, (self.z - .001) * 100)
                return (f"Lower the right gripper straight down {cm:.1f} cm. "
                        "Keep its horizontal position and keep the jaws open.")
            return prompts[(self.stage_chunks // 2) % len(prompts)]
        return prompts[self.stage_chunks % len(prompts)] if self.screen else prompts[0]

    def transition(self, stage):
        self.stage = stage
        self.stage_chunks = 0
        self.pinch_since = None
        self.pinch_s = 0.0

    def recover(self):
        self.failures.append(self.stage)
        self.held_since = None
        self.current_hold_s = 0.0
        if self.retries >= self.max_retries or self.stage == "retry":
            self.transition("failed")
        else:
            self.retries += 1
            self.transition("retry")

    def finish_chunk(self, stage):
        if self.stage == stage:
            self.stage_chunks += 1
            limit = self.CHUNK_LIMIT[stage]
            if self.screen and stage in ("descend", "close", "lift"):
                limit = 10
            if self.align and stage == "approach":
                limit = 20
            if self.axis_screen and stage in ("approach", "orient"):
                limit = 30
            if self.compare_targets:
                limit = {"orient": 45, "descend": 14, "lift": 16}.get(stage, limit)
            if self.stage_chunks >= limit:
                if self.stage == "center" and self.is_aligned:
                    self.transition("descend")
                else:
                    self.recover()

    def measure(self):
        tcp = self.robot.data.site("right_tcp").xpos
        centre = self.observed_centre
        if centre is None:
            centre = self.robot.grasp_centre("blue")
        error = tcp - centre
        self.error = error
        self.xy = float(np.linalg.norm(error[:2]))
        self.z = float(error[2])
        distance_mm = float(np.linalg.norm(error) * 1000)
        self.closest_tcp_mm = min(self.closest_tcp_mm, distance_mm)
        self.lift_mm = float((self.robot.data.body("blue").xpos[2] - self.start_z) * 1000)
        self.peak_lift_mm = max(self.peak_lift_mm, self.lift_mm)
        fingers = {name for pair in self.robot.contacts() if "blue" in pair for name in pair
                   if name.startswith("right_arm_gripper") and name.endswith(("_left_link", "_right_link"))}
        self.finger_contacts = len(fingers)
        self.opening = self.robot.drive_measured("right")
        if self.align:
            axes = self.robot.wire_pose("right")[1]
            # Jaw symmetry makes either direction along the shell's long axis valid.
            self.tilt_deg = float(np.degrees(np.arccos(np.clip(-axes[2, 0], -1, 1))))
            self.jaw_error_deg = float(np.degrees(np.arccos(np.clip(abs(axes[0, 1]), 0, 1))))
            if self.directional_align:
                angle = np.degrees(np.arctan2(axes[1, 1], axes[0, 1]))
                self.yaw_correction_deg = float(90 - (angle + 90) % 180)

    def observe(self):
        self.measure()
        ready = not self.screen or self.opening >= .80
        approach_xy = .015 if self.constrain else .030
        aligned = not self.align or (
            .020 <= self.z <= .055 and self.tilt_deg <= 15 and self.jaw_error_deg <= 20
        )
        if self.split_align:
            above = ready and self.xy <= approach_xy and .020 <= self.z <= .055
            self.is_aligned = above and aligned
            near = (self.reanchor_align and ready and self.xy <= .035
                    and .020 <= self.z <= .055)
            if above and self.stage in ("approach", "orient"):
                self.reached_above = True
            if self.stage == "approach" and (above or (near and not aligned)):
                self.transition("orient")
            if self.stage == "orient" and aligned:
                if above:
                    self.reached_aligned = True
                    self.transition("center" if self.fine_center else "descend")
                elif near:
                    self.transition("approach")
            if self.stage == "center" and self.is_aligned and self.xy <= .008 and self.z <= .035:
                self.transition("descend")
        elif self.stage == "approach" and ready and aligned and self.xy <= approach_xy and -.012 <= self.z <= .065:
            self.transition("descend")
        # The friction-only control gripped near the shell's mid-height,
        # roughly 1 mm above its COM. Closing higher caught the tapered edge.
        close_height = -.004 <= self.z <= .0025 if self.constrain else -.012 <= self.z <= .020
        if self.stage == "descend" and ready and self.xy <= .020 and close_height:
            self.transition("close")
        elif self.stage == "close":
            if self.finger_contacts == 2:
                now = float(self.robot.data.time)
                if self.pinch_since is None:
                    self.pinch_since = now
                self.pinch_s = now - self.pinch_since
                if not self.constrain or self.pinch_s >= .15:
                    self.transition("lift")
            else:
                self.pinch_since = None
                self.pinch_s = 0.0
        elif self.stage == "retry" and self.opening >= .85 and self.z >= .035:
            self.transition("approach")

        if self.stage in ("lift", "hold"):
            clearance_mm = (self.robot.lowest_vertex("blue") - self.robot.table) * 1000
            self.peak_clearance_mm = max(self.peak_clearance_mm, clearance_mm)
            initial_height_reached = self.stage == "hold" or self.lift_mm >= 15
            if initial_height_reached and clearance_mm >= 5 and self.finger_contacts == 2:
                now = float(self.robot.data.time)
                if self.held_since is None:
                    self.held_since = now
                    self.transition("hold")
                self.current_hold_s = now - self.held_since
                self.best_hold_s = max(self.best_hold_s, self.current_hold_s)
                if self.current_hold_s >= 1.0:
                    self.transition("passed")
            elif self.stage == "hold":
                self.recover()

    def snapshot(self):
        return {
            "next_stage": self.stage,
            "passed": self.stage == "passed",
            "retries": self.retries,
            "failed_stages": self.failures.copy(),
            "tcp_xy_error_mm": round(self.xy * 1000, 2),
            "tcp_height_error_mm": round(self.z * 1000, 2),
            "closest_tcp_to_grasp_centre_mm": round(self.closest_tcp_mm, 2),
            "finger_contacts": self.finger_contacts,
            "right_opening": round(self.opening, 3),
            "peak_blue_lift_mm": round(self.peak_lift_mm, 2),
            "peak_clearance_mm": round(self.peak_clearance_mm, 2),
            "longest_hold_s": round(self.best_hold_s, 3),
            **({"tilt_deg": round(self.tilt_deg, 2), "jaw_error_deg": round(self.jaw_error_deg, 2)}
               if self.align else {}),
            **({"reached_above": self.reached_above, "reached_aligned": self.reached_aligned}
               if self.split_align else {}),
        }

    def progress_cost(self):
        """Cost along a single phase; rolling back a phase remains a failure."""
        if self.stage == "center":
            return 2 * self.xy + abs(self.z - .029) + .002 * max(0, self.jaw_error_deg - 20)
        if self.stage == "approach":
            if self.split_align:
                return 2 * self.xy + abs(self.z - .030) + .07 * max(0, .85 - self.opening)
            if self.align:
                return (2 * self.xy + abs(self.z - .030)
                        + .001 * (self.tilt_deg + self.jaw_error_deg)
                        + .07 * max(0, .85 - self.opening))
            xy_weight = 2 if self.constrain else 1
            return xy_weight * self.xy + abs(self.z - .038) + .07 * max(0, .85 - self.opening)
        if self.stage == "orient":
            if self.compare_targets:
                drift = 2 * max(0, self.xy - .030)
                height = max(0, .020 - self.z, self.z - .055)
                return .002 * (self.tilt_deg + self.jaw_error_deg) + drift + height
            return .002 * (self.tilt_deg + self.jaw_error_deg) + 2 * self.xy + abs(self.z - .030)
        if self.stage == "descend":
            height = .001 if self.constrain else .008
            return 2 * self.xy + abs(self.z - height) + .10 * max(0, .85 - self.opening)
        if self.stage == "close":
            return (3 * self.xy + abs(self.z) + .03 * (2 - self.finger_contacts)
                    + .01 * self.opening - .06 * self.pinch_s)
        if self.stage == "lift":
            return .05 * (2 - self.finger_contacts) - .001 * self.lift_mm
        if self.stage == "hold":
            return -self.current_hold_s
        return .1 * max(0, .85 - self.opening) + max(0, .035 - self.z)

    def constrain_actions(self, actions, axis=None, relative=None):
        """Keep the current alignment during downward motion, pinch and lift.

        The free axes receive the model's targets. This experiment limits
        motion on the other axes to the current pose.
        """
        state = self.robot.state()
        left = state["left_ee"]
        right = state["right_ee"]
        right_rows = actions[1].copy()
        if self.split_align and self.stage in ("approach", "orient", "center"):
            relative = self.reanchor_align if relative is None else relative
            position = np.asarray(right["position"])
            rpy = np.asarray(right["rotation_rpy"])
            fixed_orientation = rotation(rpy)
            tcp = self.robot.tcp_from_wire(position, fixed_orientation)
            origin = right_rows[0]
            origin_orientation = rotation(origin[3:6])
            origin_tcp = self.robot.tcp_from_wire(origin[:3], origin_orientation)
            for row in right_rows:
                proposed_orientation = rotation(row[3:6])
                if self.stage in ("approach", "center"):
                    target = self.robot.tcp_from_wire(row[:3], proposed_orientation)
                    if relative:
                        target = tcp + (target - origin_tcp)
                    if axis is not None:
                        target = np.where(axis == np.arange(3), target, tcp)
                    row[:3] = target - self.robot.tcp_from_wire(np.zeros(3), fixed_orientation)
                    row[3:6] = rpy
                else:
                    if relative:
                        angular_delta = proposed_orientation @ origin_orientation.T
                        if axis is not None:
                            quat = np.empty(4)
                            velocity = np.empty(3)
                            mj.mju_mat2Quat(quat, angular_delta.ravel())
                            mj.mju_quat2Vel(velocity, quat, 1.0)
                            mj.mju_axisAngle2Quat(quat, np.eye(3)[axis], velocity[axis])
                            mj.mju_quat2Mat(angular_delta.ravel(), quat)
                        proposed_orientation = angular_delta @ fixed_orientation
                        row[3:6] = matrix_rpy(proposed_orientation)
                    row[:3] = tcp - self.robot.tcp_from_wire(np.zeros(3), proposed_orientation)
        elif self.stage != "approach":
            position = np.asarray(right["position"])
            rpy = np.asarray(right["rotation_rpy"])
            tcp_z = self.robot.tcp_from_wire(position, rotation(rpy))[2]
            proposed_z = np.array([self.robot.tcp_from_wire(row[:3], rotation(row[3:6]))[2]
                                   for row in right_rows])
            if relative == "wrist":
                proposed_z = tcp_z + right_rows[:, 2] - right_rows[0, 2]
            elif relative:
                proposed_z = tcp_z + proposed_z - proposed_z[0]
            right_rows[:, :6] = np.r_[position, rpy]
            if self.stage == "descend":
                down = np.minimum(proposed_z - tcp_z, 0)
                if self.descent_feedback or relative == "wrist":
                    centre = self.observed_centre
                    if centre is None:
                        centre = self.robot.grasp_centre("blue")
                    floor = centre[2] + .001
                    down = np.maximum(down, min(0, floor - tcp_z))
                right_rows[:, 2] += down
            elif self.stage in ("lift", "retry"):
                right_rows[:, 2] += np.maximum(proposed_z - tcp_z, 0)
        opening = right["gripper"]
        if self.stage in ("approach", "orient", "center", "descend", "retry"):
            right_rows[:, 6] = np.maximum(right_rows[:, 6], opening)
        else:
            right_rows[:, 6] = np.minimum(right_rows[:, 6], min(opening, self.robot.opening["right"]))
        left_row = [*left["position"], *left["rotation_rpy"], left["gripper"]]
        return np.broadcast_to(left_row, actions[0].shape), right_rows

    def choose_actions(self, actions, frames, max_ik_error_mm, hold_steps):
        """Screen the proposal as a whole and, for alignment, one axis at a time."""
        aligning = self.stage in ("approach", "orient", "center")
        axes = (None, 0, 1, 2) if self.axis_screen and aligning else (None,)
        variants = [(axis, None) for axis in axes]
        if self.compare_targets and aligning:
            variants.append((None, False))
        compare_vertical = (self.compare_targets or self.vertical_reanchor) and self.stage in ("descend", "lift")
        if compare_vertical:
            variants.append((None, True))
        if self.screen_wrist_translation and self.stage == "descend":
            variants.append((None, "wrist"))
        best_key = (float("inf"), float("inf"))
        selected = actions, 0, None, None
        for axis, relative in variants:
            candidate = self.constrain_actions(actions, axis, relative) if self.constrain else actions
            rows, cost = self.screen_prefix(candidate, frames, max_ik_error_mm, hold_steps)
            key = (cost, rows)
            if key < best_key:
                selected = candidate, rows, axis, relative
                best_key = key
            if cost == -float("inf") and not (self.compare_targets or compare_vertical):
                break
        return selected

    def screen_prefix(self, actions, frames, max_ik_error_mm, hold_steps):
        """Choose a prefix of the WALLX rows by previewing them in a copy."""
        robot = self.robot
        live_data, live_opening = robot.data, robot.opening
        shadow = copy(self)
        shadow.failures = self.failures.copy()
        scratch = mj.MjData(robot.model)
        mj.mj_copyData(scratch, robot.model, live_data)
        min_progress = .0005 if self.axis_screen and self.stage == "orient" else .002
        if self.descent_feedback and self.stage in ("descend", "lift"):
            min_progress = .0006
        best_cost, best_rows = self.progress_cost() - min_progress, 0
        try:
            robot.data = scratch
            robot.opening = live_opening.copy()
            for index in range(frames):
                command = robot.execute(actions, index, servo=self.constrain)
                if max(arm["ik_error_mm"] for arm in command.values()) > max_ik_error_mm:
                    break
                shadow.observe()
                if shadow.stage != self.stage:
                    if self.screen_hold and shadow.stage == "hold":
                        while shadow.stage == "hold":
                            robot.step(hold_steps)
                            shadow.observe()
                    if shadow.stage not in ("retry", "failed"):
                        return index + 1, -float("inf")
                    break
                cost = shadow.progress_cost()
                if cost < best_cost:
                    best_cost, best_rows = cost, index + 1
        finally:
            robot.data, robot.opening = live_data, live_opening
        return best_rows, best_cost if best_rows else float("inf")

"""State-feedback planner for one part: no vision service required.

It reads the right end-effector pose and gripper opening from every
observation and picks one micro-instruction. That makes the loop independent of
a vision endpoint while still reacting to what the robot actually did.

The target is a calibrated grasp point in the robot base frame. On the station,
place the part at a marked position and set ``--target`` from that mark.

Usage::

    python -m demos.demo_2_snapfit_carrot.servo_agent --target 0.28 -0.10 0.08 \
        --port 8001 --guide-key API_Tutorial_and_User_Guide.docx
"""

import argparse
import asyncio

import numpy as np

from demos.harness import main

APPROACH = "Move the right gripper to the blue body and stop above it."
DESCEND = "Move the right gripper straight down 2 cm."
CLOSE = "Close the right gripper."
LIFT = "Lift the right gripper up 10 cm."
XY_TOLERANCE_M = 0.100
Z_TOLERANCE_M = 0.050
CLOSED_BELOW = 0.60
MAX_REQUESTS = 40


class ServoAgent:
    """Blind servo: approach in xy, descend in z, close, lift."""

    def __init__(self, target=(0.28, -0.10, 0.08), max_requests=MAX_REQUESTS):
        self.target = np.asarray(target, dtype=float)
        self.max_requests = max_requests
        self.stage = "start"
        self.reason = ""

    def decide(self, observation, goal, previous, history):
        if len(history) >= self.max_requests:
            raise ValueError("Servo budget exhausted; operator check")
        state = observation["observation"]["state"]["right_ee"]
        position = np.asarray(state["position"], dtype=float)
        gripper = float(state["gripper"])
        error = self.target - position
        xy_error = float(np.linalg.norm(error[:2]))
        z_error = float(error[2])
        if CLOSE in history and gripper < CLOSED_BELOW:
            self.stage = "lift"
            self.reason = f"closed {gripper:.2f}; lift"
            return LIFT
        if xy_error > XY_TOLERANCE_M:
            self.stage = "approach"
            self.reason = f"xy {xy_error * 1000:.0f} mm"
            return APPROACH
        if z_error < -Z_TOLERANCE_M:
            self.stage = "descend"
            self.reason = f"z {z_error * 1000:.0f} mm"
            return DESCEND
        self.stage = "close"
        self.reason = f"xy {xy_error * 1000:.0f} mm z {z_error * 1000:.0f} mm"
        return CLOSE


def factory(target, max_requests):
    return lambda url="", model="", key="": ServoAgent(target, max_requests)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", nargs=3, type=float, metavar=("X", "Y", "Z"),
                        default=(0.28, -0.10, 0.08))
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS)
    args, relay_argv = parser.parse_known_args()
    try:
        asyncio.run(main(agent_factory=factory(tuple(args.target), args.max_requests),
                         replan_each_request=True,
                         needs_agent_service=False,
                         argv=relay_argv))
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")

"""Vision-assisted planner for the cup-on-tray benchmark."""

import asyncio

from demos.harness import VisionAgent, main


class CupAgent(VisionAgent):
    def decide(self, observation, goal, previous, history):
        status = super().decide(
            observation,
            goal + """
Classify the current observation and put exactly one status label in
the instruction field of your JSON response. The label is for the
planner and will not be sent to the robot.
ON_TABLE: the cup is visibly upright beside the tray and not held.
HELD: the cup is visibly held by a gripper and lifted off its support.
DONE: the cup is visibly upright on the tray and released.
UNCERTAIN: the views are ambiguous or the cup is in any other state.
Base the label on current observations. Previous instructions do not
establish that an action succeeded. Use DONE rather than an empty
instruction when reporting completion.
""",
            previous,
            history,
        )
        if status == "ON_TABLE":
            return "Grasp the cup and lift it clear of the table."
        if status == "HELD":
            return "Place the cup upright on the tray and release it."
        if status == "DONE":
            print("Cup placement complete. End the session in WebUI.", flush=True)
        else:
            print("Cup state uncertain. Check the scene and end the session in WebUI.", flush=True)
        raise ValueError("Operator intervention required")


if __name__ == "__main__":
    try:
        asyncio.run(main(agent_factory=CupAgent))
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")

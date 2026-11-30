"""Vision-assisted planner for the single-button SnapFit Carrot case.

This is the **original benchmark's Case 2** (preassembled handle/slider/shell
plus one loose button), not the team's white four-part v17 set. For that set use
``schedule_agent.py`` instead; there is no button in the white parts.
"""

import asyncio
import json
from pathlib import Path

from demos.harness import VisionAgent, main

TASK_PATH = Path(__file__).with_name("local_snapfit_carrot.json")
BUTTON_GOAL = next(
    case["instruction"]
    for case in json.loads(TASK_PATH.read_text())["data"]
    if case["case_id"] == 2
)
GRASP = "Grasp the loose button beside the shell and lift it clear of the table."
ALIGN = "Align the held button with the empty opening without pressing it in."
PRESS = "Press the aligned button into the empty opening to seat the snap fit."


class SnapFitAgent(VisionAgent):
    def decide(self, observation, goal, previous, history):
        if goal != BUTTON_GOAL:
            self.request_operator("This planner supports Case 2 only.")
        status = super().decide(
            observation,
            goal + """
Return exactly one label in the JSON instruction field, plus a reason
describing the visible evidence. Use the three views to identify the loose
target button and the empty opening. The already installed button can be
used as a reference only if the two seats have the same geometry and the
relevant edges are clearly visible.

ON_TABLE: the target button is visibly resting beside the shell.
HELD: the target button is held clear of the table, with no contact at the opening.
ALIGNED: the button is held at the correct opening and its orientation and
alignment are clearly visible, before pressing.
PARTIAL: the target button is visibly engaged but still protrudes beyond
its seated position.
SEATED: the target button is visibly seated to the same depth as a valid
installed reference and the gripper has released it.
UNCERTAIN: visibility, reference geometry, depth or the current state is unclear.

Use current evidence. A previous action does not establish success.
If you observe completion, report SEATED in the instruction field.
""",
            previous,
            history,
        )
        if status == "SEATED":
            self.request_operator("Button visually seated. Verify against the test print.")
        if PRESS in history:
            self.request_operator("Press already requested. Check the button before continuing.")
        if status == "ON_TABLE":
            return GRASP
        if status == "HELD":
            return ALIGN
        if status == "ALIGNED" and ALIGN in history:
            return PRESS
        self.request_operator("Button state needs inspection.")

    @staticmethod
    def request_operator(message):
        print(f"{message} End the session in WebUI.", flush=True)
        raise ValueError("Operator intervention required")


if __name__ == "__main__":
    try:
        asyncio.run(main(agent_factory=SnapFitAgent, replan_each_request=True))
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")

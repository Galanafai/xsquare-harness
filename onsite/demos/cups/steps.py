"""The fixed step list for the cup pyramid.

Each step is one short instruction for Wall-X, a yes/no question that says when it
is done, and a request budget so one stuck step cannot eat the 8 minute case.
Steps are plain JSON so they can be edited on site without touching code:

    {"goal": "...", "context": "...", "steps": [{"id": "...", "instructions": [...],
      "question": "...", "budget_requests": 18, ...}]}

Order the steps so the easiest scored ones come first: a later step that never
works then costs nothing already earned.

The defaults below are a PLACEHOLDER written from the demo description (red Solo
cups into a pyramid). Replace the wording with the real case text and tune the
questions on the station. The ``keep`` selectors are used only when gray-out is
switched on (see grayout.py): which red cups stay red for this step.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from demos.cups.selectors import validate_selector

ARM_CHOICES = ("left", "right", "either")


@dataclass(frozen=True)
class Step:
    id: str
    instructions: tuple
    question: str
    budget_seconds: float = 30.0   # PLACEHOLDER: wall clock per attempt. Requests are far too
    #                                fast on the local endpoint (about 65 ms) to count them.
    budget_requests: int = 0       # optional extra cap on requests per attempt (0 = no cap)
    min_seconds: float = 4.0       # a "yes" only counts after this long on the attempt
    requires_previous_done: bool = False  # cannot finish by vision if the step before was skipped
    max_retries: int = 1           # extra attempts (new phrasing) before giving up
    on_timeout: str = "skip"       # opt in to "stop" for dependent manipulation steps
    confirmations: int = 2         # consecutive "yes" answers needed
    # Fallback: while this step runs, every `precondition_every`-th vision check asks this
    # question instead (for example "is the cup still held?"). `precondition_fails` "no"
    # answers in a row send the run back to the earlier step `precondition_goto`, at most
    # `max_loops` times per step. Without it a later step can grind on after the cup was lost.
    precondition_question: str = ""
    precondition_goto: str = ""
    precondition_action: str = "goto"  # "stop" ends this run instead of recovering
    precondition_fails: int = 3
    precondition_every: int = 3
    max_loops: int = 2
    state_done: dict = field(default_factory=dict)  # optional 0ms proprioceptive completion rule
    state_lost: dict = field(default_factory=dict)  # optional 0ms drop/handover fallback rule
    idle_reset_seconds: float = 0.0                 # >0: reset_history when arm idles near home
    use_start_reference: bool = False               # pass frame-0 front image to verifier for comparison
    adaptive_director: bool = False                 # allow async VLM to refine instruction when stuck
    cv_align_instruction: str = ""                  # 4ms CV trigger: switch instruction once cup is centered over ball
    cv_done: bool = False                           # 4ms CV completion: ball hidden + cup at start ball + gripper released
    reset_history_on_advance: bool = False          # ask Wall-X to reset_history on next step's 1st request
    keep: str = "all"              # gray-out: which red cups stay red (grayout.select_blobs)
    target: str = "keep"           # best-of-N: where the arm should head ("keep" = those cups)
    arm: str = "either"            # best-of-N: which arm's position is compared (left|right|either)

    def __post_init__(self):
        if not self.id or not self.instructions or not self.question:
            raise ValueError(f"step {self.id!r} needs an id, instructions and a question")
        if (self.budget_seconds <= 0 or self.budget_requests < 0 or self.min_seconds < 0
                or self.confirmations < 1 or self.max_retries < 0):
            raise ValueError(f"step {self.id!r}: budgets and confirmations must be positive")
        if self.arm not in ARM_CHOICES:
            raise ValueError(f"step {self.id!r}: arm must be one of {ARM_CHOICES}")
        if self.on_timeout not in ("skip", "stop") or self.precondition_action not in ("goto", "stop"):
            raise ValueError(f"step {self.id!r}: invalid failure action")
        if self.precondition_action == "stop" and (not self.precondition_question or self.precondition_goto):
            raise ValueError(f"step {self.id!r}: stop needs a question and no goto")
        if self.precondition_action == "goto" and bool(self.precondition_question) != bool(self.precondition_goto):
            raise ValueError(f"step {self.id!r}: precondition_question and precondition_goto go together")
        if (self.precondition_fails < 1 or self.precondition_every < 2 or self.max_loops < 0):
            raise ValueError(f"step {self.id!r}: bad precondition settings")
        validate_selector(self.keep)
        if self.target != "keep":
            validate_selector(self.target)


@dataclass(frozen=True)
class StepPlan:
    goal: str
    context: str
    steps: tuple = field(default_factory=tuple)

    def __post_init__(self):
        """A fallback may only point at an EARLIER step of the same plan."""
        ids = [step.id for step in self.steps]
        for position, step in enumerate(self.steps):
            if step.precondition_goto and step.precondition_goto not in ids[:position]:
                raise ValueError(
                    f"step {step.id!r}: precondition_goto {step.precondition_goto!r} "
                    "must be an earlier step")


DEFAULT_PLAN = StepPlan(
    goal="Stack the red cups into a pyramid.",
    context="Red plastic Solo cups on a table, seen from a fixed front camera.",
    steps=(
        Step("pick_left", ("Pick up the red cup on the left.",
                           "Grasp the left red cup and lift it."),
             "Is a red cup held by a robot gripper and lifted clearly off the table?",
             keep="leftmost:1"),
        Step("place_beside", ("Place the red cup next to the other red cup.",
                              "Put the red cup down beside the other red cup."),
             "Are two red cups standing upright side by side on the table, close together, "
             "with no cup held by a gripper?",
             requires_previous_done=True),
        Step("pick_third", ("Pick up the remaining red cup.",
                            "Grasp the last red cup and lift it."),
             "Is a red cup held by a robot gripper and lifted clearly off the table?"),
        Step("place_top", ("Place the red cup on top of the two red cups.",
                           "Put the red cup on top of the two cups below it."),
             "Is one red cup resting on top of two red cups, with no cup held by a gripper?",
             keep="bottommost:2", requires_previous_done=True),
    ),
)


def load_plan(path):
    """Read a plan from JSON. Unknown keys are an error (a typo should not pass silently)."""
    raw = json.loads(Path(path).read_text())
    steps = []
    for item in raw["steps"]:
        item = dict(item)
        item["instructions"] = tuple(item["instructions"])
        steps.append(Step(**item))
    if not steps or len({step.id for step in steps}) != len(steps):
        raise ValueError("steps must be non-empty with unique ids")
    return StepPlan(goal=raw.get("goal", ""), context=raw.get("context", ""), steps=tuple(steps))

"""Benchmark case data for the SnapFit Carrot demo.

Only data lives here. The planner engines are in ``schedule_agent.py`` (open
loop) and ``snapfit_agent.py`` (vision feedback). Adding a case means adding a
``CaseSpec`` entry, not a new agent module.

Current station set: the **v21/v24 white print**. v24 keeps the v21 integral
hinge and straight slot and adds two gripper windows in B plus guide chamfers at
the C/D entries; A and D are unchanged (see
``design/v24_gripper_windows/PRINT_AND_ASSEMBLY_GUIDE.txt``). One white
filament, no printed colour zones, black Sharpie marks drawn by hand.

The white/table-push design changed the assembly order: the core is pushed
into the body **on the table** first, then the pin, and only then is the body
seated on the cover's thick shaft and folded:

    C core pushed into B's straight slot  ->  D pin  ->  A/B seat  ->  fold
    ->  place

Two instruction tables over the same stages and budgets:

``v21`` (default)
    Uses the design's own mark language: dot face up, arrow forward. Draw the
    marks first, otherwise use ``v21plain``.

``v21plain``
    Shape-only wording for when the parts carry no marks yet.

Black Sharpie scheme (from the v21 assembly guide; keep marks away from the
gripper occlusion area and from the friction/mating surfaces):

    every part   one fixed orientation arrow
    wide faces   a dot on one wide face, a triangle on the other
    narrow sides one short line on one side, two lines on the other

The design guide's shorthand is "dot face up, arrow forward".

Hard constraints from the guide: B is held still by the other arm (v24: two
fingers through B's gripper windows pinch the middle bridge) or by a table stop
while C is pushed with the gripper fingertips; C rides up the lead-in ramps by
about 5.7 mm, so do not clamp C while locking its height. A/B must stay a
matched pair (Ø12 shaft / Ø12.6 hole); do not mix in the old Ø8/Ø10 hardware.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    """One instruction repeated for a fixed number of model requests."""

    name: str
    instruction: str
    budget: int                 # model requests; 1 request = 6 rows ~= 0.2 s
    gate: str | None = None     # reserved for optional vision gating


@dataclass(frozen=True)
class CaseSpec:
    case_id: int
    parts: str
    stages: tuple[Stage, ...]
    feedback: bool = False      # True = needs a vision-capable agent service


# Default table: the v21 design's own mark language.
CASE_1_V21 = CaseSpec(
    case_id=1,
    parts="v21",
    stages=(
        Stage("core_push",
              "Keep the right gripper closed and push the thin white bar "
              "forward into the long white body until its pin hole lines up. "
              "Dot face up, arrow forward.", 15),
        Stage("pin",
              "Open the gripper, pick up the small white pin by its dot end, "
              "and push it down into the aligned hole on top of the body until "
              "it stops.", 10),
        Stage("ab_seat",
              "Grasp the long white body and put the large round hole in its end "
              "over the thick white shaft on the wide cover plate. Lower it "
              "straight down until it stops.", 15),
        Stage("fold",
              "Rotate the body about the thick shaft until it lies flat on the "
              "wide cover plate.", 8),
        Stage("place",
              "Lift the assembled toy and put it on the mat, then open the "
              "gripper and move the arm away.", 7),
    ),
)


# Same parts, same order, no mark references: safe before the parts are marked.
CASE_1_V21_PLAIN = CaseSpec(
    case_id=1,
    parts="v21plain",
    stages=(
        Stage("core_push",
              "Keep the right gripper closed and push the thin white bar "
              "forward into the long white body until its pin hole lines up.",
              15),
        Stage("pin",
              "Open the gripper, pick up the small white pin by its flat end, "
              "and push it down into the aligned hole on top of the body until "
              "it stops.", 10),
        Stage("ab_seat",
              "Grasp the long white body and put the large round hole in its end "
              "over the thick white shaft on the wide cover plate. Lower it "
              "straight down until it stops.", 15),
        Stage("fold",
              "Rotate the body about the thick shaft until it lies flat on the "
              "wide cover plate.", 8),
        Stage("place",
              "Lift the assembled toy and put it on the mat, then open the "
              "gripper and move the arm away.", 7),
    ),
)


CASE_1_AB_ONLY = CaseSpec(
    case_id=1,
    parts="ab_only",
    stages=(
        Stage("ab_assemble",
              "Assemble only the two white parts A and B. "
              "A is the wide cover plate with the thick integral shaft. "
              "B is the long body with the large round hole at its end. "
              "Use the left gripper to hold B firmly on the table, keeping "
              "its large round hole accessible. Keep holding B throughout. "
              "Use the right gripper to pick up A by its plate, leaving its "
              "shaft exposed. Orient A so its shaft is coaxial with B's "
              "large round hole. Slowly insert A's shaft straight into B's "
              "hole while keeping B stationary. Stop moving when seated; "
              "do not force insertion if blocked. Do not fold, move the "
              "assembly, or manipulate parts C and D.", 30),
    ),
)


CASES = {
    (1, "ab_only"): CASE_1_AB_ONLY,
    (1, "v21"): CASE_1_V21,
    (1, "v21plain"): CASE_1_V21_PLAIN,
}

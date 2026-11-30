# Initial scene setup

## Props

- One opaque paper cup. The proposal suggests about 7 cm base diameter and
  9 cm height; these are reference dimensions, not confirmed gripper fit.
  Ask station staff to confirm graspability with the installed gripper.
- A plain mat contrasting with the cup.
- For Case 2 only: one small, lightweight apple prop or ball that fits fully
  under the cup without touching its walls. Use no prop for Case 1.

## Layout

1. Reset using the station's approved procedure while no evaluation is active.
2. Place the cup upside down: open rim on the table, closed base facing up.
3. Put it in the robot right arm's reachable region, away from workspace edges.
   Robot right may appear on the opposite side of a front camera image.
4. Keep other loose objects out of the workspace and leave clearance above
   and around the cup. Check visibility in the front and right wrist cameras.
5. Keep the cup position, initial robot pose, and lighting unchanged between
   comparison runs. Take a setup photo for each new layout.

## First trial

Select Case 1 and confirm the instruction asks the right gripper to lift the
upside-down cup. Clear the motion area, confirm the stop procedure, then
start manually in WebUI.

Observe separately: correct arm, approach location, finger orientation,
gripper closure, rim clearing the table, and stable holding. Stop for wrong
motion, collisions, or cup crushing. Do not reach in during motion.

Record the earliest failed step. Change only one variable between trials.
The phrase "gently" is a model instruction, not a calibrated force limit.
If the unused arm moves, record it; language does not physically lock an arm.

Once the empty-cup test is reliable, stop the evaluation and place the prop
under the same cup. Select Case 2. Success requires the prop to remain on
the table while lifting the cup reveals it.

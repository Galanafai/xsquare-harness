# Two-hand pour (next atomic step after the unscrew work)

Branch `galanafai/two-hand-pour` (off `galanafai/thermos-mood`). Decision 2026-11-23: the unscrew wording work is
paused (see DEMO1_THERMOS.md section 10). The next test follows the spec's dual-arm steps (C1 Dual_Hold_Move, with
L1 Fluid_Pour_Coarse and M3 Align_Coarse): hold things with BOTH hands for stability. One hand picks up and holds
the red cup; the other hand picks up the OPEN bottle (cap removed, set aside) and pours into it.

Same operating principles as DEMO1_THERMOS.md section 3: Wall-X is the only mover, replies forwarded unchanged,
sync, RTC off, no filtering. Only the instruction text, when it changes, and when the run stops are ours.

## Survey (single instruction, plain passthrough relay on port 8057, no planner, no vision agent)

| WebUI task | Instruction |
|---|---|
| `pour2h_pickcup` | Pick up the red cup with one hand and pour the water from the bottle into it with the other hand. |
| `pour2h_holdcup` | Hold the red cup with one hand and pour the bottle into the cup with the other hand. |
| `pour2h_lr` | Pick up the red cup with the left hand, pick up the bottle with the right hand, and pour the water into the cup. |
| `pour2h_base` | Pick up the bottle and pour it into the red cup. (one-arm baseline) |

Scene: open green bottle (cap off, set well away), upright red cup, both reachable by both arms. Spoon out of the
scene for now (an object in view can pull an arm away from the task).

## Measure

`python -m demos.pipeline.two_hand_report <run_dir>` prints: how many requests BOTH grippers were closed together,
which arm tilted (|roll| or |pitch| >= 30 deg) and how far, and the longest stretch in which one arm tilted while the
OTHER arm held (gripper closed) with its wrist level. A successful two-hand pour shows a long "tilt while the other
holds steady" stretch on one arm, with the cup held by the other.

Holding means gripper command >= 0.15 OR the hand lifted above 60 mm: Wall-X held the cup by its rim with the
fingers open (command 0.00), so the gripper value alone missed it.

Reference (unscrew run 021054, no pour intended): both hands holding in 96% of requests, but no tilt at all (max wrist
roll 30 deg).

## What to read next

Record per run: who picked up the cup, who held the bottle, whether the cup stayed upright and still while the bottle
tilted, and where the bottle opening was relative to the cup rim. If a wording works, it becomes a planner phase
(`pour_two_hand`) with a robot-state completion rule (tilt then upright while the other gripper stays closed).

## Result (2026-11-23, one run each, operator observation plus logs)

**`pour2h_holdcup` worked very well**: "Hold the red cup with one hand and pour the bottle into the cup with the other
hand." (run 022230, 64 requests, 88 s)

- The LEFT hand picks up the red cup (frames #16 to #24) and holds it lifted (z 80 to 213 mm, wrist roll steady, gripper
  command 0.00: it holds the cup by the rim with open fingers) until about #52, then sets it back down.
- The RIGHT hand picks up the bottle (gripper 0.41 while holding), carries it to the cup and tilts it over the cup:
  wrist roll about -90 deg at #32 to #40 and again at #48, i.e. two pours, then returns upright and puts the bottle down.
- `two_hand_report`: both hands holding in 43 of 64 requests (67%); the right wrist tilts in 18 requests (max 95 deg)
  with an 8-request stretch of tilting while the left hand holds steady.
- This is the first time a two-hand hold-and-pour appears. Only one run so far: repeat it before relying on it.

The other three wordings were not recorded here; if they were run, add their reports below.

## Decision

`pour2h_holdcup`'s wording becomes the planner's two-hand pour instruction (next branch `galanafai/unscrew-then-pour`):
unscrew, then this pour.

## White cup variant (2026-11-23)

The red cup was swapped for a white opaque cup (its inside and rim are not all red). Task `pour2h_holdcup_white` on the plain relay (8057,
sync, RTC off): "Hold the white cup with one hand and pour the bottle into the cup with the other hand." This changes both the
object and the wording, so compare against the red-cup baseline (`pour2h_holdcup`) with several runs each; one run proves nothing.

White cup, other wordings (2026-11-23): the `holdcup` wording was "getting very confused" with the white cup, so the two other wordings of this branch were set up
with the white cup on the same plain relay: `pour2h_pickcup_white` ("Pick up the white cup with one hand and pour the water from the bottle into it with the other
hand.") and `pour2h_lr_white` ("Pick up the white cup with the left hand, pick up the bottle with the right hand, and pour the water into the cup."). The second names
which hand does what. Offline hint (red cup states, n=8 per cell): the pickcup wording asked for the least motion at stalled states (median 7 mm against 24 mm for the
original), so it may be quieter rather than clearer; the lr wording was not tested offline.

White cup, simplest wording (2026-11-23): with `pour2h_pickcup_white` the bottle was poured without the cup being picked up. Task `pour_simple_white` ("Pour the bottle into the white cup.") on
the plain relay (8057, sync, RTC off). Offline hint (red cup, n=8 per cell, same wording with "red"): at the success run's state this wording asked for the most motion
(median 99 mm against 42 for the original); at stalled states it asked for a median of 12 mm, so it is not a stall breaker by itself.

## Result: `pour_simple_white` poured 2 of 3 times (operator report, 2026-11-23)

"Pour the bottle into the white cup." (white opaque cup, open bottle, plain relay on 8057, sync, RTC off): the bottle was poured into the cup in 2 of 3 runs.
This is the simplest wording and the best result so far, so it is the FALLBACK for the pour. Three runs are far too few to quote a rate, and the model's
output is very noisy (the same request asks for 5 to 190 mm of motion), so repeat it before relying on it. The white cup replaced the red one and the wording
asks only for a pour (no cup pick-up).

Plan: chain straight from the unscrew into this pour (see below), so the pour can follow an unscrew in one case.

## Unscrew then pour, vision-gated (2026-11-23)

Rule from the operator: the vision agent is the long-term planner, so the chain is NOT on a timer. Plan `demos/cups/plans/unscrew_then_pour_white.json`
on the vision-gated stage supervisor (the simplest one: no triggers, no notes, no resets), WebUI task `unscrew_then_pour_white`, relay port 8070 (sync, RTC off):

1. `unscrew`: "Hold the bottle with one hand and twist the cap with the other hand to unscrew it." until the vision agent answers yes (2 reads in a row) to
   "Has the black cap been taken off the green bottle?". The vision agent checks the whole time, so the unscrew ends as soon as the cap is seen off; 240 s (4 minutes) is only the fallback (unscrewing can take minutes; earlier attempts ran 140 to 280 s): if the unscrew never works it moves on to the pour anyway, with about 240 s of the 480 s case left for it.
2. `pour`: "Pour the bottle into the white cup." (the wording that poured 2 of 3 times), kept until the case ends (`--final-mode instruction`).

Checked: the cap question gave 0 false "yes" on 8 real frames where the cap was on (front plus both wrist cameras). A true "yes" (cap off) has not been
checked on real frames yet: we have no recorded frame with the cap removed. Scene: the bottle with its cap on and the white cup, no spoon (the cap is not described as loose or tight: the agent and Wall-X infer it).

Unscrew wording decision (2026-11-23): back to the ONE wording that worked consistently for the unscrew, "Hold the bottle with one hand and twist the cap with the other hand
to unscrew it." (survey `bottle_survey_holdtwist`; it also carries the two-hand idea). A version that rotated through three explicit two-hand wordings was tried and
reverted: it left the wording that worked and changed wording mid-step (Wall-X keeps a server-side history). The unscrew step is therefore one fixed wording, checked by the
vision agent all the time, with 240 s as the fallback before the pour starts.

Unscrew wording, "in the air" (2026-11-23): the operator asked to tell it to hold the bottle in the air and unscrew it, WITHOUT assigning hands: let Wall-X work out how
to solve it. The unscrew instruction is now "Hold the bottle in the air and unscrew the cap." (earlier wordings named the hands: "Hold the bottle with one hand and twist the cap with the other hand to unscrew it."
worked consistently). Untested on the robot: if it stops working, go back to that wording.

Unscrew with both end effectors (2026-11-23): a second variant next to the "in the air" one, using the operator's exact wording without "in the air": "Hold the bottle with one end effector
and unscrew it with the other simultaneously." Plan `demos/cups/plans/unscrew_then_pour_both.json` (same vision-gated structure, same cap check, same 240 s fallback, same pour),
WebUI task `end_effector_unscrew_pour`, relay port 8071. The "in the air" variant stays on port 8070 (task `air_unscrew_pour`), so the two can be compared run for run.

## Unscrew: what we know and what we do not (2026-11-23, from 11 recorded unscrew runs)

Sure (data): (1) no unscrew has succeeded in any recorded run: in the 5 chain runs the vision agent answered "no" to "has the cap been taken off the bottle?" about 250 times and never
"yes"; frames of two of them (043830, 050717) show the cap on at every point. (2) Plain "unscrew" makes Wall-X grip and pull straight (mean in-chunk wrist rotation about 5 deg, biggest
wrist-yaw change in one grip stroke 15 deg); a loosely seated cap can come off that way (operator), a tight one does not. (3) The "hold the bottle ... twist the cap ..." family is the only one
that moves the wrist: biggest yaw change in one stroke 47 deg, mixed directions, cap not removed. (4) With a cup in the scene the bottle is carried and tilted toward it even during the unscrew
phase (043830 at #150, cap still on). (5) The cap check never gave a false yes (0 of 8 cap-on frames, three times); a true yes has never been seen.
Not shown: that any wording unscrews a threaded cap (five wordings, zero successes); that "in the air" or "end effector" helps; how tight the cap was (never controlled; a person adjusts
the bottle by hand in run 050717).

Isolated test (no cup, no pour, cap just hand-tight, same scene every run): plan `demos/cups/plans/unscrew_only.json`, wording "Hold the bottle with one arm and then twist the cap with the
other." (operator's wording), the vision agent ends the step when it sees the cap off (2 reads), 240 s fallback, the same wording kept if it never does. If nothing unscrews in about 5 runs the
unscrew probably cannot be reached by wording and the arm time goes to the pour.

## v1 final (2026-11-23): `ccw_unscrew_then_pour`

Operator report: `ccw_unscrew_then_pour` worked really well (not yet checked against the logs by the harness notes). Plan `demos/cups/plans/unscrew_then_pour_ccw.json`, relay 8076:
1. "Hold the bottle with one hand and twist the cap counterclockwise with the other hand to unscrew it." (vision-gated, 2 reads of cap off, 240 s fallback)
2. "Pour the bottle into the white cup." (kept until the case ends)
Sync, RTC off, Wall-X replies unchanged. Setup that worked: spoon and other clutter off the table, bottle upright about a hand-span or two right of the cup, cap hand-tight.

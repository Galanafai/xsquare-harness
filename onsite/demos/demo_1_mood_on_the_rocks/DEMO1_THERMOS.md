# Demo 1: Mood on the Rocks (thermos version)

Branch `galanafai/thermos-mood`. This is the document the harness follows. Sections 1 to 3 describe the setup,
section 4 is the team's atomic-action specification, kept verbatim and not to be edited. Sections 5 to 8 say how the
harness maps to it.

## 1. Props (as photographed on the station)

- **Thermos food jar**: matte black stainless-steel jar, "THERMOS" label on the body, with a **brushed silver screw-on
  cap** (the lid is a steel cylinder that threads onto the jar). Referred to below as "the thermos" and "the silver cap".
  The jar is the unscrewing and pouring vessel (the "bottle"); its cap is the "cap".
- **Red plastic cup**: standard red party cup, standing upright, opening up (pink-white inside). The receiving and
  stirring vessel, opening larger than 8 cm.
- **White plastic spoon**: white soup-style plastic spoon, lying on the table. The stirring tool.
- Table: green, seen by a fixed front camera plus left and right wrist cameras, two arms.

## 2. Sequence the robot must perform

1. Unscrew the silver cap from the thermos (one arm holds the thermos, the other twists the cap off).
2. Place the silver cap on the side of the table.
3. Pour the contents of the thermos into the red cup.
4. Put the thermos back down on the table.
5. Pick up the spoon.
6. Stir the red cup with the spoon.
7. Place the spoon down.

## 3. Operating principles for the harness (decided 2026-11-22)

- **Use Wall-X as intended.** No reply filtering, no arm locking, no chunk editing, no best-of-N, no anchor, no state
  or image editing. Wall-X replies are forwarded byte for byte. (Reply filtering and arm filters corrupted behaviour
  in earlier runs and are out.)
- **RTC off** (`infer_type: sync`). The D1 pour worked in sync mode; RTC runs were never compared on the same plan.
- The only things the harness controls: **the instruction text**, **when the instruction changes**, and **when the
  run stops**. The vision agent and the robot's own readings decide those.
- The vision agent is a **planner**, not a yes/no gate: it reports the scene state, a table picks the next
  instruction (section 6).
- Lessons carried over from the cup work: Wall-X is scene-driven (an object in view can pull an arm to it whatever
  the instruction says), follows trained phrasings, and changes in vision readings need confirmation before the
  instruction changes ("unknown" means no information).

## 4. Atomic-Action Breakdown (specification, verbatim from the team)

4. Atomic-Action Breakdown (Aligned with Appendix I Sub-Atomic Actions)
The sequence contains more than five atomic-action instances. Codes below map physical operations to the official library; overlapping codes describe the same coordinated step and do not imply additional scoring. Final difficulty coefficient K is determined by the organizer.
M1 — Move_Free: Transport bottles, tools, and vessels over unobstructed distances greater than 10 cm where the workspace permits.
G1 — Grasp_Rigid_Easy: Securely grasp the rigid, high-friction bottle bands, cap gripping surfaces, vessel handles, and tool grip.
C3 — Dual_Asymmetric: One arm stabilizes a bottle while the other follows a different trajectory to unscrew its cap.
F5 — Screw_Rotate: Loosen each threaded cap using rotation with torque/current feedback. A simple magnetic or push-off cap will not be substituted while claiming F5.
P2 — Place_Coarse: Stably place removed caps, bottles, the stirring tool, and finished cup on designated broad surfaces.
M3 — Align_Coarse: Align a pouring mouth above a wide receiving opening using the library's 2–5 cm center-offset criterion and sufficient geometric clearance.
L1 — Fluid_Pour_Coarse: Pour room-temperature liquid into the mixing vessel and serving cup, each with an opening greater than 8 cm. Narrow-mouth precision pouring (L2) is not claimed.
C1 — Dual_Hold_Move: Stabilize the mixing vessel with one arm while the other stirs, matching the library's holding-and-stirring example.

## 5. Mapping: sequence step to atomic codes to harness phase

| # | Step | Atomic codes | Harness phase | Done when |
|---|---|---|---|---|
| 1 | Grasp the thermos and unscrew the silver cap | G1, C3, F5 | `unscrew` | vision: cap no longer on the thermos (2 reads) |
| 2 | Put the silver cap down on the table | M1, P2 | `place_cap` | vision: cap on the table, no gripper holds it (2 reads) |
| 3 | Lift the thermos and pour into the red cup | G1, M1, M3, L1 | `pour` | robot: wrist tilted then upright while vision says the thermos was held |
| 4 | Put the thermos down | P2 | `put_down` | vision: thermos on the table, gripper open (2 reads) |
| 5 | Pick up the spoon | G1 | `pick_spoon` | vision: spoon held |
| 6 | Stir the red cup | C1, M1 | `stir` | time in phase (20 s) with the spoon in or over the cup |
| 7 | Put the spoon down | P2 | `place_spoon` | last phase, kept until the case ends |

Recoveries (limited to 2 uses each per run, 20 s each, then the nominal phase returns):
`fix_cup` (cup tipped over), `fix_thermos` (thermos fallen), `drop_spoon` (spoon in a gripper before step 5).

Fallback timers: a phase that does not finish in time is marked done so the later steps can still be attempted
(each step is scored separately): `unscrew` 90 s, `place_cap` 30 s, `pour` 75 s, `put_down` 30 s, `pick_spoon` 40 s.

## 6. Instruction table (all wording UNVERIFIED on this robot; the log shows what Wall-X did with each)

| Phase | Instruction (first) | Alternatives tried in turn if nothing changes |
|---|---|---|
| `unscrew` | Hold the thermos with one hand and twist the silver cap with the other hand to unscrew it. | Grip the thermos with both hands, then unscrew the silver cap. / Unscrew the silver cap of the thermos. |
| `place_cap` | Place the silver cap on the table. | Put the silver cap down on the table. |
| `pour` | Pick up the thermos and pour it into the red cup. | Pour the drink from the thermos into the red cup. |
| `put_down` | Put the thermos back on the table. | |
| `pick_spoon` | Pick up the spoon from the table. | |
| `stir` | Put the spoon into the red cup and stir. | |
| `place_spoon` | Put the spoon down on the table. | |
| `fix_cup` | Pick up the red cup and set it upright on the table. | |
| `fix_thermos` | Pick up the thermos and stand it upright on the table. | |
| `drop_spoon` | Put the spoon back on the table. | |

## 7. Scene state the vision agent reports (every ~1.5 s)

`thermos`: on_table | held_right | held_left | held_both | fallen | unknown.
`cap`: on_thermos | held_right | held_left | on_table | unknown.
`cup`: upright | tipped | held | unknown.
`spoon`: on_table | held_right | held_left | in_cup | unknown.
`pouring`: true when the thermos is tilted with its mouth toward or over the cup.

## 8. How to run and what to read in the logs

- Relay: `python -m demos.demo_1_mood_on_the_rocks.thermos_run --port <port>` (sync task, RTC off).
- Events in `events.jsonl` (`agent_events`): `scene` (what vision saw), `phase` (instruction changes with the reason),
  `cap_off`, `cap_placed`, `tilt_seen`, `poured`, `timeout_skip`, `recovery`, `alternative`.
- Known unknowns to resolve with runs, in this order: (1) does any wording make Wall-X unscrew the cap (F5 needs
  torque and two arms), (2) does it then place the cap, (3) does the thermos pour, (4) spoon pickup and stir.

## 9. Prop presets (added 2026-11-22)

The planner has two presets, chosen with `--props`: `thermos` (default, section 1) and `bottle` (a green plastic
San Pellegrino 500 mL water bottle with a BLACK screw-on cap, easier to grip than the thermos for development).
Only the wording and the vision prompt change; the phases, the scene keys (`thermos` means the main container,
`on_thermos` means the cap is on) and the rules are identical.

| Phase | Bottle instruction | Bottle alternatives |
|---|---|---|
| `unscrew` | Hold the bottle with one hand and twist the black cap with the other hand to unscrew it. | Grip the bottle with both hands, then unscrew the cap. / Unscrew the black cap of the bottle. |
| `place_cap` | Place the black cap on the table. | Put the black cap down on the table. |
| `pour` | Pick up the bottle and pour it into the red cup. | Pour the water from the bottle into the red cup. |
| `put_down` | Put the bottle back on the table. | |
| `fix_thermos` | Pick up the bottle and stand it upright on the table. | |

Wording survey tasks (single instruction, plain passthrough relay, no planner): `bottle_survey_unscrew`
("Unscrew the black cap of the bottle."), `bottle_survey_open` ("Open the bottle."), `bottle_survey_twist` ("Twist off
the cap of the water bottle."), `bottle_survey_cap` ("Take the cap off the bottle."). Full run: `bottle_planner_sync`.

## 10. Unscrew wording survey result (bottle, cap lightly seated, 2026-11-22 night)

- "Unscrew the black cap of the bottle.": Wall-X grips with both hands and PULLS the cap (no sustained wrist rotation;
  all three early runs: mean in-chunk wrist rotation about 5 degrees, at most one chunk above 45 degrees).
- "Hold the bottle with one hand and twist the cap with the other hand to unscrew it." (`bottle_survey_holdtwist`):
  worked "really decent" by the operator's observation. The logs do NOT show a larger in-chunk rotation than the
  other wordings (mean 4 to 5 degrees, maximum 34 degrees of yaw), so the twist metric (`demos/pipeline/twist_report.py`)
  does not yet separate it. This phrase is now the planner's first `unscrew` instruction for both presets (thermos
  wording unverified).
- Open risk for the final: if the real cap is tight and Wall-X only pulls, F5 cannot be met by instruction alone.
  Question for the organizers: is the Task B model trained on unscrewing, and with which instruction text?

### 10.1 Tight-cap run with the hold-and-twist wording (run 021054, 112 requests, 156 s)

- The black cap stayed ON in every right-wrist frame (#14 to #72) and in the last front frames. Not unscrewed.
- The two-hand hold is stable: the left gripper holds the bottle body low (z about 0 to 50 mm, gripper 0.4 to 0.6, yaw
  steady near -70 deg) for about 100 requests; the right gripper grips the neck and cap.
- The right wrist ratchets: 7 grip strokes with yaw changes [5, 11, 47, 18, -12, 13, -20] deg. The plain "Unscrew the
  black cap" run had 11 strokes, none above 15 deg. So the wording does produce wrist rotation, but with mixed
  direction and no cap removal on a tight cap.
- Around #20 to #62 both hands also lifted the whole bottle and carried it toward the red cup (tilted near the cup at
  #40 to #48): "hold the bottle" can be read as "pick up the bottle". Next wording tried: `bottle_survey_holdtable`
  ("Hold the bottle still on the table with one hand and twist the cap counterclockwise with the other hand ...").
- Metric: `python -m demos.pipeline.twist_report <run>` now also reports wrist-yaw change per grip stroke. The earlier
  in-chunk range could not see a slow ratchet (each stroke spans several chunks).

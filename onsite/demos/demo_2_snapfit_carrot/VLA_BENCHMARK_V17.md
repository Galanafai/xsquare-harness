# v17 VLA benchmark — protocol and results (2026-11-14)

Goal: decide whether the zero-shot WALLX VLA can **recognise and assemble the
team-printed v17 parts**, and give a repeatable loop for changing the CAD when it
cannot. This is the first assembly step only: yellow core C into blue body B.
The later stages (pin D, cover A + hinge) are not covered by this report.

## What was added

| piece | file | purpose |
|---|---|---|
| v17-capable live runner | `sim_robot.py` | `--design {v12,v17,v17step}`, `--place`, `--guide {none,table,fixture}`, `--snap off`, `--place-ys`, v17 trace/summary metrics |
| fixed observation | `sim_robot.py` | sends exactly `front`, `left_wrist`, `right_wrist`; `closeup` made the service reject requests (`unexpected_view`) |
| benchmark matrix | `bench_v17.py` | repeats a task over a layout, retries transport failures, aggregates `bench.json/csv` and failure labels |
| recognition screen | `check_recognition.py` | renders known C/B and A/B states, measures white-marker visibility, optional VLM confusion matrix |

## Tasks

| task | scene | instruction | success criterion |
|---|---|---|---|
| `pick` | both parts free on the table (`--guide table`) | grasp the yellow core by its middle, lift and carry it to the blue body's guide | orange lift > 15 mm and core-to-carriage < 30 mm |
| `insert` | blue body jig-clamped, core on a 50 mm prismatic guide (`--guide fixture`), snap actuator **off** | push the core along the body axis until it seats | `|final travel| < 2 mm` |

Two layouts are compared:

* `native` — the v17 scripted layout: parts 280 mm in front, table at the base
  plane, home pitch 45 deg;
* `station` — the v12 live layout that the model is already observed to approach:
  parts 390 mm in front, table 240 mm, home pitch 25 deg, symmetric left/right.

The `station` layout is a diagnostic: if the model engages there but not in
`native`, the failure is layout/out-of-distribution rather than object recognition.

## Commands

```sh
# one task, 3 repeats, 20 chunks, 1x evidence video
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.bench_v17 \
  --task pick --layout native --repeats 3 --chunks 20 --video \
  --out /tmp/bench-v17/pick-native --guide-key API_Tutorial_and_User_Guide.docx

# recognition screen (no network)
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.check_recognition \
  --scene cb --out /tmp/recog-cb
```

## Results

### Zero-shot VLA rollouts (real WALLX endpoint, 2026-11-14)

| task | layout | repeats × chunks | pass | failure labels | key measurements |
|---|---|---|---|---|---|
| pick | native | 3 × 20 | **0/3** | F2_no_grasp ×3 | orange lift ≤ 0.002 mm; left EE never closer than 363–432 mm (3D) / 92–131 mm horizontal, 329–413 mm vertical; 19–20 chunks accepted |
| pick | station | 2 × 12 | **0/2** | F2_no_close_or_slip, F2_no_grasp | lift ≤ 0.002 mm; left EE 177–218 mm (3D), 105–125 mm horizontal; one run touched the blue body with the right fingertip; 3 aborted chunks |
| insert | native | 3 × 15 | **0/3** | F5_no_push ×3 | guide travel **-50.0 mm** (no push at all); left EE 297–475 mm from the core; 0–1 aborted chunks |
| insert | station | 2 × 12 | **0/2** | F5_no_push ×2 | guide travel **-50.0 mm**; the model moved both arms 260–301 mm but commanded unreachable targets: **6 and 7 of 12 chunks aborted** (IK error > 10 mm) |

No weld or snap actuator was active in any run (`weld_ever_active=false`,
`snap_ever_active=false`), so these numbers are not helped by the model-only aids.

### Positive control: v12 reference parts, same harness

20 chunks, instruction "Grasp the white pad on the blue body with the right
gripper and lift it off the table":

| metric | value |
|---|---|
| nearest TCP to the white pad | **34.3 mm** |
| contacts | none |
| blue/green lift | 0 mm |
| chunks accepted / aborted | 20 / 0 |

The loop, camera streams and action execution work, and the model does drive
toward the reference part - but even in distribution it still does not close on
it. That matches the repository's earlier v12 result (0 assemblies in 90
inferences). On the v17 scenes the model fails earlier: either it holds near
home, or it commands motions the arm cannot reach.

### Recognition screen (offline, no WALLX)

White-marker pixels within 3 px of a part, per camera (`check_recognition.py`):

| C/B state | front | left_wrist | right_wrist |
|---|---:|---:|---:|
| parts on table | 139 | 204 | 198 |
| core lifted | 143 | 66 | 198 |
| core at mouth | 130 | 49 | 250 |
| core half in | 129 | **4** | 225 |
| core seated | 120 | **0** | 251 |
| core misaligned | 121 | **0** | 203 |
| occluded by gripper | 139 | 166 | 198 |

| A/B state | front | left_wrist | right_wrist |
|---|---:|---:|---:|
| apart | 256 | 279 | 216 |
| B over post | 169 | 253 | **0** |
| B rotated | 127 | 307 | **18** |
| B seated | 143 | 310 | **16** |
| occluded by gripper | 205 | 204 | 69 |

Reading: the **front camera is the stable view for the blue body's white band**;
the left wrist loses it once the core reaches the mouth, and the right wrist
loses the A/B landmarks in stacked/rotated states. A VLA that depends on a
specific wrist view for seat verification has a problem. The vision-model
classification part of this benchmark is implemented but was not run: no
Chat Completions endpoint/key is configured (`AGENT_CHAT_URL`/`AGENT_MODEL`);
`--mock` validates the confusion-matrix code path only.

### Instruction / layout ablation (2 chunks each, no lift in any v17 run)

| scene | instruction | EE movement | result |
|---|---|---|---|
| v17 native | "Grasp the yellow core…", "yellow part", "button", short "grasp" | 5–47 mm | stays near home, no approach |
| v17 native, official wording | "Pick up the loose button…" | 72/77 mm | moves away, one chunk unreachable |
| v17 station layout | "Pick up the yellow part…" | 113–154 mm | large motion, still not toward the core |
| v12 reference | "Pick up the yellow part…" (generic) | 25/63 mm | drives toward the reference part |
| v12 reference | "Grasp the white pad…" | - | 29.8–34.3 mm from the pad, no closure |

This says the failure is not a single bad instruction string: on v17 the model's
behaviour is out of distribution in both layouts, and even the in-distribution
v12 scene only reaches the part.

### Mechanical control (scripted, same CAD)

The first assembly step is mechanically feasible: the two-arm scripted run
(`assemble_two_arm_v17.py`, `v17-two-arm-hold-insert.*`) passes with the body
held by the right gripper - core **0.82 mm** from the CAD seat, body moved
**5.3 mm**, brace pinch **2.58 N**. The gap is therefore the VLA policy and its
visual/instruction distribution, not the assembly concept itself.

## What to change next (CAD, in priority order)

1. **Give the core a white grasp band at its centre of mass** (same visual
   convention as A/B). The v17 core is only 12.9 mm thick and slips in the
   tapered jaw during the carry (measured in the two-arm run: 25 % height holds a
   60 mm lift; 40 % is lost on the first lateral move; 55 %+ cannot lift; 10–30°
   yaw slip). A raised/white grip feature is both a mechanical and a visual fix.
2. **Make the blue body's mouth visually explicit** (white ring/chamfer band at
   the entry) so the model does not have to infer the insertion axis.
3. **Enlarge/contrast the A/B language marks** only after the core grip is fixed;
   the recognition screen shows they are visible from the front but disappear
   from the right wrist in stacked states.
4. **Keep the mechanical design otherwise unchanged**: the two-arm scripted run
   already seats the core, so do not change fit dimensions at the same time as
   the grip feature.

## Next harness experiments

1. Re-run this exact benchmark on the first CAD revision (one variable: core
   grip band) and compare `pick` pass rate and slip metrics.
2. Add `control_context` to the request if its schema can be confirmed (the
   service reports `control_context: source=none`); try the relay +
   instruction-rewriting agent path (`snapfit_agent.py`) as a second policy.
3. Calibrate the front camera and wrist fisheye before trusting recognition
   numbers; the current images are synthetic.
4. Once `pick` works, move to the pin D and cover A stages; the two-arm
   `held_core` scene is the realistic base for those.

## Failure taxonomy

| code | meaning |
|---|---|
| `F2_no_grasp` | no contact with the orange core, or no lift (model never engages / wrong target) |
| `F2_no_close_or_slip` | contact exists but the core slips out during lift |
| `F3_carried_short` | lifted but never brought within 30 mm of the guide |
| `F5_no_push` | insert task: the guide did not advance measurably |
| `F6_partial_push` | insert task: guide advanced > 5 mm but did not seat |
| `PASS_pick` / `PASS_insert` | criterion met without weld/snap help |

## Known limitations

* 3 repeats per cell is a first pass; the model is stochastic and 3 is enough to
  see "never engages", not to estimate a success rate.
* The synthetic front camera and wrist fisheye are uncalibrated; recognition
  results are a screen, not a real-camera guarantee.
* `insert` uses a jig-clamped body for isolation. The realistic two-arm version
  (right gripper holds the free body) is scripted in `assemble_two_arm_v17.py`
  and passes, but is not yet part of the VLA loop.
* The v17step scene is monochrome: the printed white bands/letters are only
  visible in the `v17` two-colour scene. Object recognition therefore differs
  between the two designs.

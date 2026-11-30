# SnapFit Carrot simulation (macOS + MuJoCo)

Two runners live side by side:

| Runner | Robot asset | Renderer | Use it for |
|---|---|---|---|
| `experiments/v11/vla/mac_robot.py` | official legacy SDK **URDF** (commit `6361019`) | flat software rasteriser | the original API/execution-chain check |
| `experiments/v11/vla/sim_robot.py` | official **X2Real G-gripper USD** (`ex001_6r.usd`, SHA-256 pinned) | MuJoCo offscreen renderer | the closest-to-real scene, RTC loop, relay path, scoring |

Both talk to the same live WALLX service and use the participant API
conventions. `sim_robot.py` is the one this document treats as the default.

For the current chained assembly result (live WALLX blue-shell pick, then the
core pushed to its seat), see
[`simulation_evidence/v17_vla/blue-core-chain/`](simulation_evidence/v17_vla/blue-core-chain/README.md)
and `assemble_blue_core.py`.

Run every command from the repository root.

## 1. Setup

Python 3.13, `ffmpeg` on `PATH`, and the project virtualenv:

```sh
python3.13 -m venv participant-guide/.venv          # once
participant-guide/.venv/bin/python -m pip install \
  -r participant-guide/requirements.txt \
  -r demos/demo_2_snapfit_carrot/experiments/v11/vla/requirements-mac.txt
```

`requirements-mac.txt` adds `mujoco[usd]==4.0.1` (MuJoCo plus the OpenUSD
importer) and Pillow.

Fetch the official robot (one 478 MB shard, one 95 MB member, both hashes
verified, cached under `.cache/snapfit-assets/`, ignored by git):

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.fetch_official_assets
```

Result: `SHA-256 8e263854…acb4` — the file named in the public X2Real asset
manifest (`assets/simready/robots/ex001/v00.05.05/ex001_6r.usd`).

Credentials, in priority order:

* `WALLX_HEADERS_FILE` — JSON file with the `Authorization` header (e.g. `{"Authorization": "Bearer …"}`)
* `WALLX_API_KEY` — bearer token
* `--guide-key API_Tutorial_and_User_Guide.docx` — read the key out of the participant DOCX

Credentials are never written into run outputs.

## 2. Preview (no network, ~6 s)

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --two-parts --part-y .09 --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --preview --out /tmp/sim-preview --video
```

Writes `scene.xml`, three 640×480 camera JPEGs, `trace.json`, `summary.json`
and, with `--video`, `wallx-sim.mp4` (three camera views plus an overview inset).

## 3. Live rollout

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --two-parts --part-y .09 --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --chunks 4 --instruction "Pick up the blue part with the right gripper." \
  --guide-key API_Tutorial_and_User_Guide.docx \
  --out /tmp/sim-live --video
```

Each cycle renders fresh images, sends the observation, receives a 32-frame
chunk, and executes the first six frames (`--frames`). With `--rtc` (default)
the second and later cycles also send `use_rtc`, `inference_delay=4`,
`s_model=<executed frames>` and `prev_action_chunk` — the documented
continuation loop. `--no-rtc` sends independent requests.

Same thing through the local relay:

```sh
participant-guide/.venv/bin/python -m demos.harness --passthrough --port 8011 \
  --guide-key API_Tutorial_and_User_Guide.docx &
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --relay ws://127.0.0.1:8011 --chunks 3 --two-parts --part-y .09 \
  --home-y .06 --home-x .27 --home-z .42 --home-pitch 25 \
  --instruction "Pick up the blue part with the right gripper." --out /tmp/sim-relay --video
```

The relay forwards RTC fields untouched and only rewrites `instruction` when a
vision agent is configured (`AGENT_CHAT_URL`, `AGENT_MODEL`, optional
`AGENT_API_KEY`).

## 4. What is official and what is approximated

Official, read from the published assets:

* arm/gripper **meshes, inertial, joint limits, finger mimic law** and the wrist
  camera mounting frames, straight from `ex001_6r.usd`
* G-jaw constants: drive range `[0, 1.89]` rad, API gripper range `[0, 1.526]`,
  TCP offset `[0.217, 0, -0.01]` m, finger law
  `finger_deg = 4.1827 − 0.5 · drive_deg`
* wire conventions: embodiment `quanta_x1_pro/gripper-g`, `normalization:
  provided`, `Rz(yaw)·Ry(pitch)·Rx(roll)`, three JPEG streams, executed frames
  0–5 of each 32-frame chunk

Approximated, and worth isolating before trusting a success:

* **EE frame** — the wire pose is published on `*_arm_gripper_base_link`, which
  is the frame `x2real` hands to IK and offsets by the TCP. Sending the
  fingertip instead shifts every observation by 217 mm and made the arm chase
  poses the wrist cannot reach.
* **Camera calibration** — the front camera is placed by hand at
  `(1.25, 0, 1.05)` looking at `(0.25, 0, 0.42)` with a 52° vertical FOV. The
  real front camera intrinsics are not published. Wrist views use the official
  mounting frame but a 101° perspective projection instead of the 5756 module's
  137° equidistant fisheye.
* **Arm control** — position servos (`kp=600`, `kv=35`, ±80 N·m) approximate the
  real compliant arm; `mac_robot.py` pins joints kinematically. Neither models
  the real controller.
* **Gripper** — fingers are positioned by the mimic law rather than by a physics
  mimic constraint (the equality constraint was numerically unstable at 2 ms).
  Object contact therefore does not stall the drive joint.
* **Props** — v12 two-colour 3MF geometry, convex-hull collisions (optional
  CoACD decomposition via `--collision-meshes`), no hinge, latch or snap
  constraint.
* **Scene** — table 0.24 m, parts at `x≈0.39`, `y=±0.09`, a plain room box, and
  three directional lights.

The neutral posture reproduces the API guide's own sample state closely, which
is the strongest available check that the frames agree:

| | API guide sample | this scene |
|---|---|---|
| right EE position (m) | `0.2825, -0.0510, 0.3906` | `0.269, -0.055, 0.413` |
| right EE pitch (rad) | `-0.5094` | `+0.45` (sign convention unresolved) |

The pitch sign is the one open question: our scene measures `+0.45` for the same
posture. Position matching to ~23 mm is what we can defend; the rotation follows
the convention documented by the participant guide (`Rz·Ry·Rx`) and the model
echoes it consistently, but it has not been checked against the physical robot.

## 5. Findings that changed the relay code

The simulation surfaced four problems in `demos/harness.py`, all fixed and
covered by `demos/test_harness.py`:

1. **RTC was rejected outright.** `validate_request` refused `use_rtc`,
   `inference_delay` and `prev_action_chunk`, so the documented six-frames-per-
   cycle continuation loop could not be relayed at all. Now validated (all three
   fields together, delay in 1–4, ≥2 finite frames per arm, matching frame
   counts) and forwarded byte-identically.
2. **`s_model` was missing.** The deployed service rejects a prefixed request
   with `cb_invalid_request: s_model must be an integer` even though the guide
   never lists the field. It is the number of rows already executed from the
   previous plan; with `s_model=6` the request is accepted and the reply reports
   `rtc: {enabled: true, reason: matched_plan, effective_delay: 4}`. The runner
   now sends it and `validate_rtc` requires it.
3. **Plans expire.** After a rejected or stale prefix the service answers
   `cb_prefix_mismatch`; the runner now drops RTC for one cycle and re-anchors
   instead of aborting the session.
4. **Credentials.** The relay only read `WALLX_HEADERS_FILE` while the runners
   also accepted `WALLX_API_KEY` and the DOCX guide. `resolve_headers()` and the
   new `--headers` / `--guide-key` flags give both the same precedence.

Two runner-level behaviours were also added because the simulation produced
unsafe commands: a workspace clamp that keeps the TCP above the table, and a
supervisor that rejects a chunk whose IK error exceeds `--max-ik-error-mm`
(10 mm) so a stale or out-of-workspace chunk cannot drag the arm into its joint
limits.

Three scene-level findings came out of trying to complete an assembly with
`scripted_assembly.py` (kept as a documented negative result):

* **Servo settling time.** The arm needs ~0.3 s of simulated time to converge
  on a new target; commanding 14 steps (28 ms) leaves it ~100 mm short, which
  looks identical to an IK failure. All scripted moves now hold for 150 steps.
* **Wrist pitch limit.** The G wrist reaches ~45 deg of downward pitch at
  working height and a full 90 deg only with the gripper base at z≈0.22–0.26 m.
  Combined with the API's absolute-height poses, this says the table plane
  belongs at the robot base plane, not 0.24 m above it — the scene default was
  corrected to `--table 0.0` for grasping runs.
* **No latch, and a C-shell cover.** Closing the cover onto the body is a
  180 deg roll about the part's own long axis. The wrist cannot produce that
  while holding the part from above, and the part topples when stood on its
  base, so a completed assembly needs a hinge/latch model or a re-grasp.

## 6. Measured results (this machine, 2026-11-13)

`runs/` is git-ignored; the numbers below are from `/tmp` runs reproduced with
the commands above.

| Run | Chunks × frames | Nearest TCP to white pad | Blue/green lift | Contacts seen | Verdict |
|---|---|---:|---|---|---|
| preview, two parts | 1 × 1 | 94.5 mm | — | none | scene renders, no rest contact |
| live, `--relay`, 3 chunks | 3 × 6 | 55.0 mm | +0.3 / 0 mm | right gripper ↔ blue | relay path works, no grasp |
| live direct, 4 chunks | 4 × 6 | 42.8 mm | +3.9 / +3.7 mm | both right fingers ↔ blue | approaches and touches, gripper never closes |
| live direct, older run (fingertip frame) | 3 × 6 | 98.1 mm | ~0 mm | none | wire-frame bug, arm never reaches |

Relay inference latency in the 3-chunk run: 2.43 s / 1.96 s / 2.53 s. Maximum
IK tracking error after the fixes: 0.05 mm; workspace clamp engaged by ≤46 mm.

So: **the scene, the official robot, the RTC loop, the relay and the recording
all run end to end**, and the model reliably reaches the part and makes finger
contact. It still does not close the gripper on it or lift it. That matches the
repo's earlier live attempts (`experiments/v11/vla/README.md`: nine two-part
rollouts, zero assemblies) and points at camera calibration plus the missing
`control_context` as the next variables, not at the physics.

## 7. Live-VLA full assembly of the four real parts

`experiments/v11/vla/assemble_vla.py` assembles all four v12 parts in one run,
with the live WALLX model queried every cycle and the official G-gripper doing
the work:

* geometry: the real `design/v12_trial200` parts (envelopes verified against
  `checks/validation.json`), robot from the pinned `ex001_6r.usd`;
* every part keeps its real assembly degree of freedom: the cover on its CAD
  pivot (180 deg about the axis through (6.733, 0) mm), the core on a prismatic
  guide along the body axis (pulled out 69 mm - the design's checked release
  pose), the pin on a prismatic hole along its own axis (pulled out 25 mm);
* the body is clamped in a jig above the table, which is the fixture version of
  "hold both pieces while you close the cover"; the jig also holds each part at
  its start offset until that part's own stage drives it, so no insertion is
  free;
* stage order is core -> pin -> cover. The core travels inside the shell, so
  inserting it after the closure pushes the cover open; this order is the one
  that physically works, and it is recorded in the code.

Every cycle sends the three cameras and arm state, then arbitrates the returned
32-frame chunk on measured progress along the stage's motion: accepted chunks
are executed, rejected ones are recorded and the harness advances the joint by
a bounded step.

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.assemble_vla \
  --chunks 10 --step-mm 6 --step-deg 15 --part-y .10 --home-y .14 --home-x .24 \
  --home-z .40 --home-pitch 35 --guide-key API_Tutorial_and_User_Guide.docx \
  --out /tmp/assemble --video
```

Result of the run saved as `simulation_evidence/vla-full-assembly.mp4`
(`summary-full-assembly.json`):

| field | value |
|---|---|
| model chunks | 7 |
| chunks accepted / rejected | 0 / 7 |
| cover angle after release | −0.63 deg |
| core offset | −0.11 mm |
| pin offset | +0.06 mm |
| `assembled` | **true** |

So the assembly completes and stays assembled, with the official gripper, the
real CAD parts and the live model in the loop — but in this run the model's
chunks were all measured as non-progressing and the harness drove the joints.
That is the honest state: the closure/insertion mechanics and the arbitration
work; the zero-shot policy does not yet produce motions this scene accepts.

## 7b. Live-VLA cover closure only (earlier, single-stage task)

`experiments/v11/vla/close_cover_vla.py` runs the closure task against the live
WALLX model with the official G-gripper:

* the scene loads **all four real v12 parts** from `design/v12_trial200`
  (verified envelopes: 66.06 × 53.83 × 200, 80 × 51.87 × 200, 54 × 17.26 × 176.7,
  20 × 20.4 × 54 mm — identical to `checks/validation.json`);
* the cover is attached to the main body on its **real pivot**: the v12 assembly
  transform is a 180 deg turn about the vertical axis through (6.733, 0) mm, so
  the simulated hinge is that axis, with a weak retaining spring (open detent)
  and pivot friction (closed detent). Closing is one degree of freedom;
* the hinged pair is held in a jig above the table, because the design
  instructions describe the real procedure as holding both pieces while the
  cover is closed, and on the table the open cover's rim is below fingertip
  access;
* every cycle sends the three cameras plus arm state to the live service and
  arbitrates the returned 32-frame chunk: executed when it moves the gripper
  along the measured closure tangent, otherwise the harness executes its own
  bounded arc step and records the chunk as rejected.

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.close_cover_vla \
  --chunks 9 --arc-deg 12 --part-y .10 --home-y .14 --home-x .24 --home-z .40 \
  --home-pitch 35 --guide-key API_Tutorial_and_User_Guide.docx \
  --out /tmp/cover-vla --video
```

Results on this machine (two runs, same command; the model is stochastic):

| run | model chunks | accepted | rejected | hinge after release | closed | retained |
|---|---:|---:|---:|---:|---|---|
| `simulation_evidence/vla-cover-closure-3chunks-accepted.mp4` | 9 | 3 | 6 | −3.8 deg | yes | yes |
| `simulation_evidence/vla-cover-closure-wide-view.mp4` | 6 | 0 | 6 | −4.0 deg | yes | yes |

Start angle in both runs is −75 deg, so the cover turns through ~71 deg and
stays shut after the gripper releases. The first run is the honest mixture: the
live model's chunk moved the gripper along the closure tangent three times and
the harness seated the rest; the second run shows the same closure with the
model contributing nothing, which is why the reported counts matter.

What this does and does not show: the official gripper, the real v12 geometry,
the real pivot and the live model all participate, and the closure completes
and is retained. It does **not** show the model assembling the toy unaided — the
harness is doing most of the arc, and the remaining parts (core insertion, pin)
are not yet driven.

Saved evidence from the runs above lives in
`demos/demo_2_snapfit_carrot/simulation_evidence/`:

* `wallx-g-gripper-relay-live.mp4` — the live loop (sim → relay → WALLX) with
  the external and both wrist cameras
* `vla-full-assembly.mp4` — the four-part assembly (§7) with
  `summary-full-assembly.json` and `assembled-final-frame.png`
* `vla-cover-closure-3chunks-accepted.mp4` and `vla-cover-closure-wide-view.mp4`
  — the single-stage cover closure (§7b), with their `summary.json`
* `snapfit-cover-assembly-pass.mp4` — the completed v12 cover assembly (below)
* `preview-front.jpg`, `right-wrist-grasp.jpg`

## 7c. Table pick, step one (current work)

`experiments/v11/vla/pick_part.py` is the deliberately small first step: all four
real v12 parts on the table, one arm travels to the blue main body, closes on it
and lifts.

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.pick_part \
  --part blue --out /tmp/pick --video
```

Motion is now a real servo: a trapezoidal profile, IK re-solved from the current
joints every control tick, and only *servo targets* written. Four defects made
the earlier clips look like the arm was teleporting and shaking:

1. **IK wrote the solution straight into `qpos`** - the arm jumped to each pose
   instead of travelling. Now `solve_ik` restores the state and hands the angles
   to the position servos (`move_tcp`).
2. **The arm was welded to itself.** The official USD collision meshes overlap at
   every joint, so `right_arm_base_link <-> right_arm_link1` was in permanent
   contact: joint 1 saw -80 N.m of constraint force and could not move at all.
   Only the finger pads keep collision geometry now.
3. **Servo stiffness was unstable** (kp=600 at 2 ms): light wrist joints
   oscillated. kp=320/kv=28 tracks within a few millimetres and holds still.
4. **Straight Cartesian paths cross wrist singularities**: joint 4 pinned at its
   limit and the servo trailed 150 mm. Paths are interpolated in joint space.

The grasp itself still does not hold, and the measurement says why: with the
fingers closed on the 80 mm wide body the contact normals come back as
`(0, 0, 1)` - the pads are pressing the part's **top bevel**, not its side walls,
because the printed shell is a rounded C-section and the pad is much shorter than
the part. The design's intended grasp is the raised white pad (10.5 mm thick), so
the next step is a pad-specific pinch with a deeper, force-controlled closure
(the finger servos are in place but the drive channel still needs its own force
loop).

### Single-part pick: done, with the live model in the loop

`experiments/v11/vla/pick_part.py` now picks the blue part up by 120 mm, and the
approach is driven by the live WALLX model.

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.pick_part \
  --part blue --vla --vla-chunks 5 \
  --guide-key API_Tutorial_and_User_Guide.docx --out /tmp/pick --video
```

Measured (`simulation_evidence/summary-vla-table-pick.json`):

| field | value |
|---|---|
| live model chunks | 5 |
| chunks accepted / rejected | **1 / 4** |
| pinch force at the body | **35.8 N** |
| max part lift | **120.9 mm** |
| max clearance above the table | **115.5 mm** |
| `grasped` | **true** |

How the grasp was made to work, in order:

1. **MuJoCo autoreset was silently resetting the world.** The gripper joints have
   almost no rotational inertia, so a position servo on them produced a
   non-finite acceleration (`mjWARN_BADQACC`); MuJoCo then called `mj_resetData`
   and zeroed `qpos` and `ctrl`. That is why the gripper looked dead and the arm
   occasionally jumped to zero. Fixed by giving the gripper joints `armature`.
2. **Force-limited closure.** The drive and both fingers are position servos with
   a finite force range, so closing on an object stops at a bounded pinch force
   instead of writing finger angles into `qpos`.
3. **Grasp point.** Pinching only the white pad does produce a 17.4 N pinch, but
   the pad is 24 mm off the part's centre of mass: lifting tips the part and it
   drags on the table, giving only 27 mm of clearance before it slips. Grasping
   the body near the CoM gives 35.8 N and 115 mm of clearance. The white pad
   remains the instruction target sent to the model; this is a deliberate,
   documented trade-off for the lift step.
4. **Motion.** Real servo path (trapezoidal profile, joint-space interpolation,
   IK re-solved each tick), pinch established by the force-limited closure.

The model's role is limited and reported: one of five chunks moved the gripper
toward the pad and was executed; the harness advanced the other four steps and
performed the closure and lift.

Saved as `simulation_evidence/vla-table-pick-success.mp4` and
`table-pick-success.mp4` (scripted variant).

## 7b. CAD change recommended by the measurements

The grasp feature is the binding constraint, and the parts are ours to change.
The proposal, drawn from the numbers above:

![grasp feature proposal](simulation_evidence/grasp-feature-proposal.png)

* **put the grasp feature at the centre of mass** (±5 mm in X and Y). The current
  white pad is 24 mm off; that offset is what turned a 17 N pinch into a part that
  only cleared the table by 27.6 mm. The same pinch at the CoM cleared 115.5 mm.
* **turn the flat inlay into a boss**: 22 × 14 × 30 mm (W × thickness × height),
  parallel side faces so the pads get face contact instead of the top bevel,
  12 deg chamfer on the top for self-centring, white top face kept as the VLA
  target.
* **keep 30 mm clear around it and 35 mm above it**: the fingers are 140 mm long,
  18.5 mm wide and 8.6 mm thick, and today they land on the part's shoulder
  (measured contact normal is vertical).
* **reduce mass, or print the 100% (v11) geometry**: 0.3 kg with a 24 mm lever at
  200%; half size gives ~1/8 the mass and a 12 mm lever.

A hole for the fingers was considered and rejected as the primary grasp: a
parallel-jaw gripper inside a hole only gets wall friction and has to be inserted
precisely first, so it is strictly harder than a boss. It could still work as a
secondary anti-slip feature or for the pin.

Regenerate the figure with:

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.draw_grasp_proposal
```

## 7c. Grip strength, from the official URDF

No published grip-force number exists in the participant docs, but the SDK URDF
(`urdf/quanta_x1/ex001_robot.urdf`) carries the joint effort limits:

| joint | effort limit | velocity |
|---|---|---|
| `lift_joint` (vertical column) | **2000 N** | 0.20 m/s |
| arm joints 1-3 | **30 N.m** | 4.19 rad/s |
| arm joints 4-6 (wrist) | **9 N.m** | 6.77 rad/s |
| `arm_gripper` (drive) | **10 N.m** | 23 rad/s |
| gripper fingers (prismatic) | **20 N** each | 0.196 m/s |

So the clamp force ceiling is on the order of **20 N per finger**; push force has
no single number and is bounded by the joint torques (e.g. 9 N.m at the wrist over
a 0.1 m lever is ~90 N). The x2real Isaac config uses `effort_limit: 500` on the
gripper drive, but that is a simulation convenience, not hardware.

The runner now uses these limits instead of "as strong as the solver allows"
(`ARM_EFFORT`, `GRIPPER_DRIVE_EFFORT`, `FINGER_EFFORT` in `sim_robot.py`). Re-running
the pickup with them:

| grip limits | contact normal | max lift | clearance | outcome |
|---|---|---|---|---|
| solver max (before) | 35.8 N | 120.9 mm | 115.5 mm | holds |
| **official URDF limits** | **3.7 N** | 88.1 mm | **62.9 mm** | slips after ~10 steps |

The collapse from 35.8 N to 3.7 N is not a force budget problem - 3 N of part
weight needs only ~1 N of friction - it is **contact geometry**: the pads land on
the shell's rounded shoulders, so a limited clamp force produces a small normal
force at the contact. This is the strongest argument for the CAD change: flat,
parallel side faces at the grasp band would turn the same 20 N into 20 N of normal
force and ~50 N of friction.

Saved as `simulation_evidence/pick-urdf-force-limits.mp4` with its summary.

## 7d. Why the earlier videos looked like a repeating slideshow

The replay was a time-lapse, not a replay. Every capture is written once per
servo tick, so the runs contain thousands of near-identical frames: measured on
a 4501-frame pickup, **4445 of 4500 captures moved the fingertip less than 1 mm**
(median 0.1 mm). Sampling that by index compressed ~270 s of simulated time into
a 15 s video - a 27x time-lapse in which the arm appears to jump between a few
poses and hold them, which reads as the same action repeating.

## 7f. Video jitter: a lexicographic folder sort (root cause)

The flicker had one root cause, and it only appeared once a run exceeded 999
captures. Capture folders are named `f"{frame:03}"`, i.e. `000`..`999` then
`1000`..`2706`. They were collected with `sorted(...)`, which is lexicographic:
`"1000" < "999"`, so the folder list came out as
`000..0999, 1000..1999, 2000..2706, 100, 101, ...` - **the frame order itself was
scrambled**, so the replay jumped back and forth in time. Every earlier run with
fewer than 1000 captures looked fine, which is why this hid for so long.

Detected with an A-B-A-B test on consecutive frames: `diff(i, i+1)` was 7.5 while
`diff(i, i+2)` was 0.04 - the signature of alternating between two images rather
than smooth motion. After sorting numerically:

| metric | before fix | after fix |
|---|---|---|
| mean diff(i, i+1) | 3.50 | **0.32** |
| mean diff(i, i+2) | 0.81 | **0.52** (smooth: skip-two > adjacent) |
| frame-to-frame diff max | 8.92 | **1.22** |
| spike frames (>5x median) | 37 | **0** |

Fix: `sorted(..., key=lambda folder: int(folder.name))`.

Superseded explanation (kept for the record): the simulation was fine, the encoder was not

Answering "is the simulation broken, or is it only the rendering": **the
simulation is smooth, and the pick succeeds.**

Raw measurements on the pick run (2707 captures, 6 ms apart):

| quantity | value |
|---|---|
| fingertip move per capture | median **0.108 mm**, max 0.744 mm |
| fingertip acceleration | median 0 mm/s^2, max **61 mm/s^2** |
| tool rotation per capture | median 0.028 deg, p99 4.1 deg |
| part lift | 0 -> 83.7 mm, monotonic |

Three consecutive sampling bugs in `encode_video` produced the jitter on screen,
each found by measuring frames instead of trusting the code:

1. **sampling by capture index** - each output frame jumped ~2 s of motion, so the
   arm teleports between a few poses;
2. **windowing to "the last 18 s"** - the run was 22 s, so the video dropped the
   descent and the closure (the grasp itself) and kept only the lift;
3. **sampling by displacement without rotation** - an `rpy` wrap at +-180 deg
   injected a phantom 354 deg rotation (visible as one 21 px jump), and skipping
   by time during slow motion made each frame jump 30+ mm (strobing).

Final encoder: **uniform 30 fps at a fixed 2x playback**, whole run, all three
panels taken from the fixed external camera (a wrist-mounted panel sweeps the
whole scene past the lens: median 10.8 px of apparent motion per frame versus
0.1 px for the fixed camera, which reads as flicker). Result: 8.2 s video for
16.3 s of simulation.

Earlier passes (superseded): adaptive speed - 1x while the arm or the part
actually moves (activity over 0.15 s above `SNAPFIT_ACTIVE_MMPS`, default 25 mm/s)
and 6x through servo-settling stretches - plus a **cropped external view** (the
grasp area, not the whole cell) so the motion is visible in the big panel. The
dead left-wrist panel (the left arm never moves in these runs) is replaced by a
wide external view. Result: 16.3 s of simulation -> **9.4 s of video**, with the
speed factor printed per frame (`adaptive speed: 1x (action)` / `6x (settling)`).

Measured per-panel frame-to-frame difference, before -> after the crop:

| panel | before | after |
|---|---|---|
| external (close-up) | 1.0-2.0 | 2.1-4.3 |
| right wrist | 12-18 | 12-19 |

The residual repetition the user saw is the **descent**: it spans several seconds
because the profile is long (`--travel 1.4`, `--descend 1.6`), and the wrist
re-orients on the way down, so the gripper swings while the fingertip creeps.
Shortening those two durations is the remaining lever (a 0.6 s descent is
reachable: measured convergence is 1.3 mm either way).

Two earlier bugs, found by replaying the timeline instead of trusting the code:

1. **the window was hard-coded to the last 18 s** while the run was only 22.1 s,
   so the video dropped the first 4.1 s - which is exactly the descent and the
   closure, i.e. the part where the grasp happens. What remained was 18 s of
   "arm rising", which reads as the wrong (and repetitive) action;
2. the lift was **14 separate 10 mm hops with a dwell between them**, so even the
   remaining footage was a stutter of near-identical poses.

Both fixed: the encoder now covers the **whole run** (time-based, `SNAPFIT_VIDEO_MAX_S`
only bounds the length for very long runs), and the lift is **three continuous
1.6 s legs** instead of fourteen hops. Result: 11.94 s of video for 11.8 s of
simulated time (0.99x), timeline

| t | phase |
|---|---|
| 0.0-2.2 s | approach, fingertip drops 330 -> 241 mm |
| 2.2-4.2 s | descend onto the part, force-limited closure (grip 1.53 -> 0.00) |
| 4.2-10.2 s | continuous lift, part 0 -> 85.4 mm |
| 10.2 s | hold |

That run: **max lift 85.4 mm, clearance 85.2 mm, `grasped: true`**, original v12
body with the `official-sim` force profile.

Earlier (superseded) fix: the encoder now samples by **simulated time** (`t_s` recorded per frame) at
18 fps over the last 18 s of the run, so the replay is **1.00x real time**, with
the timestamp and speed printed in the corner (`real-time replay (1.00x)`).
`_motion_weighted()` remains as the fallback for runs recorded before `t_s`
existed.

Motion profile shortened in the same pass (`--lift-time 0.7`, `--lift-dwell
0.12`) so the action fits that window. Result with the official URDF force
limits: **max lift 131.6 mm, clearance 117.5 mm, `grasped: true`**, video 18.1 s.

The remaining pauses in the video are real: the servo spends up to ~0.6 s
settling before each new target, and the closure dwell is 0.8 s.

Saved as `simulation_evidence/vla-table-pick-realtime.mp4`.

## 7e. v13 CAD: side-wall grip markers (generated, grip still unstable)

The white pad was a raised block on the **top face**, 24 mm off the centre of
mass. v13 removes it and puts a white plate on **each outer side wall at the
centre of mass**, so the target sits exactly where the jaws close.

Generated by `design/v13_marked/make_marked_body.py` (parametric: thickness,
height, length, output name) from the untouched v12 3MF; only the white object's
mesh is replaced, body geometry, print-bed placement and palette are copied:

| variant | plate | outer gap | file |
|---|---|---|---|
| v13 marker | 1.5 x 30 x 45 mm | 83 mm | `B_Main_Trial200_v13_marked_TwoColour.3mf` |
| v14 boss | 6 x 34 x 50 mm | 92 mm | `B_Main_Trial200_v14_boss6_TwoColour.3mf` |

Honest result: **the contact improved, the pick is still not stable.**

* contact on the marker plates measured **~24 N total normal across 4 contacts**
  (vs 3.7 N on the old top pad) - the jaws do reach the feature now;
* with the hardware force limits (URDF: finger ~20 N) the part lifts 40-73 mm and
  then slowly **rolls out** of the pinch (measured tilt 20 deg before the slip);
* with the official x2real Isaac limits (arm 200, drive 500, mimic unlimited,
  `SNAPFIT_FORCE_PROFILE=official-sim`) the contact rises to 34-47 N and the part
  **wedges out after 11-16 mm**;
* making the plates non-collidable (paint only) loses the grip entirely.

So two failure modes: too little force and the part rolls, too much and the
tapered jaws squeeze it out. The only grasp that measured stable on this gripper
was the **plain lower shell band at the centre of mass** (120-131 mm lift).

Harness changes made while chasing this, and kept:

* `Robot.grasp_centre()` - grip the measured inertial centre, not the bbox centre
  (the C-section's bbox centre is 4.8 mm off);
* closed-loop grasp alignment, 8 iterations on the measured fingertip:
  residual went from **16 mm to 0.9 mm**;
* a 0.6 s settle after the force-limited closure, before the lift;
* `--follow-tilt` lift: rotate the gripper with the part to keep the pads aligned;
* `SNAPFIT_FORCE_PROFILE` (hardware | official-sim) and `SNAPFIT_MARKED_BODY` so
  every variant is reproducible from the command line.

Next attempt: keep the v13 markers as paint (visual target only) but place them at
the **lower shell band** where the grip is stable, and lift from there.

## 7g. Part orientation: the reference arrow points at the other arm

The blue part carries a white reference arrow (a 24 mm flat triangle in the white
material volume, part-local coordinates: shaft at z=28, barbs at z=41.9, tip at
z=52 - so it points along local **+z**). The parts are laid down with Rx(90),
which maps local +z to world **-y**, i.e. the arrow faced the *right* arm while
the right arm is the one doing the picking. Measured in the scene:

| orientation | arrow tip | points at |
|---|---|---|
| yaw 0 (before) | y = -162 mm | right arm (the picking arm) - reversed |
| **yaw 180 (now)** | y = -58 mm, facing +y | **left arm** (the other arm) |

Arms stand at y = -290 mm (right) and +290 mm (left), so +y is "the other arm".

Implemented as `lying_quat(yaw)` (Rz(yaw) on top of the lying orientation) with a
`--blue-yaw` option, default **180 deg**. Re-run with the flipped part:

| field | value |
|---|---|
| alignment residual | 0.0 mm |
| pinch | 29.2 N |
| max lift | **85.1 mm** |
| clearance | **83.0 mm** |
| `grasped` | true |

Video: `simulation_evidence/vla-table-pick-arrow-fixed.mp4` (9.0 s, 1x, 30 fps,
frame-to-frame diff median 0.23, **0 spike frames**).

## 7h. Orange core pick: force profile, not the geometry

The core would not lift from the generic runner (8 contacts at ~21 N, 0.1 mm of
lift) while the same moves in a standalone trial gave 4 contacts at 2.6 N and
57.5 mm. The difference was **not** the sequence, the IK or the recorder - it was
`SNAPFIT_FORCE_PROFILE=official-sim`, which raises the finger effort to 12 N.m.
On a 17 mm tall core that jams the part (22 N per contact) instead of gripping it:

| finger effort | pinch | lift |
|---|---|---|
| hardware (URDF, 1.4 N.m ~ 20 N) | **2.6 N** | **57.5 mm** (3/3 trials) |
| official-sim (12 N.m) | 22 N | 0.1 mm |

`simulation_evidence/core-pick-left-arm.mp4` is the hardware-profile pick, run
through `pick_core.py` (the verified sequence spelled out literally).

Insertion progress (`design/v12_trial200/README.md`: insert until guided, release,
push the last 69 mm):

* **stage A works**: the core is carried in along the body's long axis and 96 mm of
  its 177 mm ends up inside the cavity, with the fingertip iterated back onto the
  commanded point (the arm undershoots a far reach by ~13 mm);
* **the push mechanism works**: pushing at the core's *mid-height* (z = 8.7 mm)
  instead of the fingertip height moved the core 48 mm; at 17 mm the fingertip
  grazed the core's top face and the finger bodies passed above it (zero contacts);
* **stage B reaches 12 mm short** of the seated pose and the core ends at table
  height (z 0..17) instead of inside the guide.

**Solved.** With a 90 mm push stroke the core seats:

| field | value |
|---|---|
| stage A carry-in (held) | **110 of 177 mm** inside (design says ~108) |
| push | one stroke, closed hand at the core's mid-height |
| core origin vs design seated pose | **+4.2 mm** |
| protrusion beyond the body end | **0.0 mm** |
| length overlap with the body | **99.3%** |
| `inserted` | **true** |

Video: `simulation_evidence/core-insert-success.mp4` (9.1 s, 1x, full run).

What made it work, in order:

1. **hardware force profile** - the 12 N.m `official-sim` finger effort jammed the
   17 mm core at 22 N per contact and it never lifted;
2. **the design's own numbers** - `CORE_ASSEMBLY_XYZ = (0, 0, 0.013)` and
   `CORE_START_MM = -69` give a seated core origin 13 mm past the body origin and a
   pull-out pose 82 mm out, i.e. the README's "108 mm in, 69 mm to push";
3. **release in the guide** - carry to the pull-out pose, open, retract;
4. **push at the core's mid-height (8.7 mm)** - at fingertip height (17 mm) the
   hand grazed the core's top face and slid over it with zero contacts;
5. **a 90 mm stroke**, iterated on the measured fingertip, because the left arm
   undershoots this far reach by ~13 mm.

Earlier analysis that turned out to be a red herring: the y-z cross-sections look
like both ends of the cavity are capped, but the core's own rib slots pass through
them, so the axial entry does exist.

Cross-sections of the blue body as it lies on the table (y-z slices at x = 246,
280, 314 mm) show the two side slabs solid from z 10..25 mm over the full length,
with the central cavity open at the top and bottom and **both ends capped**. An
axial insertion therefore has nowhere to enter in this orientation. The design
README supports treating this as a CAD question rather than a control bug:

> The assembly is fixed in an inspection pose, not a mating or elastic simulation.

and

> The core's arrow enters the housing late in insertion.

so the intended path has the core's arrow travelling *into* the body - i.e. the
assembly orientation has the core's arrow pointing toward the body (-Y), not away
from it like the initial table layout the task specifies. That conflict needs a
decision before the insertion can be finished.

## 7i. Assembly plan (agreed): keep everything down on the table

**Decision: option 1 - the blue body stays on the table, braced by the right
gripper; the left gripper inserts the core.** Rejected alternatives:

| option | why not |
|---|---|
| hold the body in the air (option 3) | the 200 mm / 0.3 kg body sags and tilts ~1-2 deg when held at one point, so the 177 mm insertion line is *less* predictable than the table, and the pin step afterwards needs it flat anyway |
| turn the body 90 deg, drop the core in (option 2) | the channel mouth is a 22 mm lip pair and the cavity is 50 mm wide; the core (54 mm) cannot pass vertically, a 90 deg roll of a 200 mm part is a wrist-torque risk, and a free-falling 0.15 kg part is not positionable |

Measured basis for the plan:

* channel band: the cavity is x 250..310 (50 mm) at **z 9..27 mm** on the table;
  the core must ride with its underside at z ~10 mm (last run used 7 mm, was 2 mm
  low, the core's lip caught the body's lip and **shoved the body 372 mm**);
* the core is 54 mm wide; with 8.6 mm fingers the gripper envelope is 71 mm, wider
  than the 50 mm channel, so a held core can only go in ~110 mm of its 177 mm;
* push at the core's **mid-height (8.7 mm)**; at fingertip height (17 mm) the hand
  slid over the top face with zero contacts;
* the left arm undershoots this far reach by ~13 mm, so every carry/push target is
  iterated on the measured fingertip;
* table friction (mu ~1.0) turns a 20-45 N press into 20-45 N of push resistance,
  while the measured insertion resistance is only a few newtons.

Steps to implement, each with an acceptance check:

1. right gripper grasps the blue body and presses it down; **monitor its
   displacement, stop if > 2 mm**;
2. left gripper picks the core (hardware force profile: 1.4 N.m finger effort),
   lifts only until the core's underside is at z ~10 mm;
3. carry in along the channel axis to 110 mm of engagement;
4. release, retract, re-approach the core's free end, push the remaining 69 mm at
   mid-height;
5. accept only if **all three** hold: body displacement <= 10 mm, core within 12 mm
   of `CORE_ASSEMBLY_XYZ` relative to the body's *original* pose, length overlap
   >= 90 %. The earlier "success" (99.3 % overlap) failed the first check - the
   body had been pushed 372 mm - which is exactly what this metric now rejects.

## 7j. Why the axial insertion cannot work (measured, not guessed)

Static ray casts through the meshes (seconds, no physics) settle the geometry:

| measurement | result |
|---|---|
| body cavity width | **60 mm** clear between the side walls (x 250..310), open from z ~9..27 in the middle |
| core width | 54 mm -> fits with ~3 mm a side |
| body ends | **capped**: material at both the +Y and -Y ends, so an axial push only shoves the body |
| gripper envelope with the core gripped | 54 + 2 x 8.6 = **71 mm > 60 mm**, so the fingers cannot enter the tube |
| body top rails | z 27..31, which stops the fingers at ~31 mm above the table |

That explains every failed attempt: the "110 mm inserted" runs were the core
leaning on the body's end cap and **pushing the body 175-372 mm**, and the metric
chased the moved body. Dropping the core in from above (released 22 mm above its
seat because the fingers cannot go lower) made it tumble: it landed standing, 61 mm
tall.

The design's own instruction is the way out: *"Pick the core by pinching its white
rib through the two slots"* - v12 has two 10 x 24 mm slots with an 8 mm rib between
them. Measured slot positions on the core's top face: **x ~270 and x ~297, y ~352-380
mm**, i.e. near the core's +Y end, with the rib at **x ~286**. The 8.6 mm fingers fit
the 10 mm slots, so pinching the rib puts the whole gripper inside the core's
footprint (**54 mm**), which *does* fit the 60 mm tube - the core can then be carried
all the way down and seated instead of being dropped.

Revised next steps:

1. grasp the core through the slots at (x ~285.5, y ~366), closing on the rib;
2. carry it over the body, lower it into the tube (envelope now 54 mm) until the core
   sits at the z 9..27 band;
3. nudge it along the axis the remaining few millimetres to `CORE_ASSEMBLY_XYZ`;
4. accept only with the three-part metric, and additionally require the core's
   underside to be inside the body vertically.

## 10. Synced to the v17/v18 design line and the plan from here

Repo synced to `f5e8f6d` (8 commits): the design moved from **v12 200 % with raised
grasp pads** to **v14-v18 at 150 %**, and the local harness edits (RTC validation,
docs link) were kept.

| part | v12 (200 %) | v17 (150 %) |
|---|---|---|
| A cover | 66 x 54 x 200 | **49.5 x 150 x 28.7** |
| B main | 80 x 52 x 200 | **60 x 150 x 25.5** |
| C core | 54 x 17 x 177 | **43.5 x 132.5 x 12.9** |
| D pin | 20 x 20 x 54 | **15 x 40.5 x 15.3** |
| blue mass | 0.30 kg | **0.126 kg** |

What changed in the design that matters for us:

1. **direct body grips** - the raised pads are gone; each body has an 18 mm white
   band at its geometric centre of mass, flush with the surface. That is exactly the
   "grip the body at the CoM" strategy the simulation already found to work, and the
   v13 marker experiment is obsolete;
2. **assembly eased on purpose** - 120 deg side guides on the body, a lead-in chamfer
   only on the core's entry end, restored core width, nominal elastic give of
   0.075 mm per side. This targets precisely the failure we hit (the core could not
   enter the closed-ended cavity at 200 %);
3. **core grip feature** - one through slot per side, 7.5 x 18 mm, with a 6 mm rib;
   the design instruction is "pinch the rib through the slot". Note the finger is
   8.6 mm thick against a 7.5 mm slot, so the rib has to be pinched from the sides;
4. **natural-language landmarks** replace coded arrows (big white A/B letters, a
   direction arrow, a white ring hole, a white-headed post) - the VLA instructions
   should name these, and the old `arrow_axis` detector needs re-checking against
   the new white volumes.

New code: `experiments/v11/vla/v17_parts.py` loads the four v17 two-colour 3MFs and
normalises each part to a lying pose from its own bounding box (print orientations
differ: A and C lie flat, B and D stand up). `build(..., design="v17")` uses it, keeps
the parts' own lying pose (no extra Rx(90)), and takes drop height and mass from the
loaded mesh. The v12 path is unchanged and both pass the test suite.

### Solved: the parts fit and the axial path is clear

Tessellating the **individual part STEPs** (`v17_step_parts.py`, cached in
`.cache/v17_step_parts.npz`) gives meshes that share the CAD assembly frame, and the
measurements are unambiguous:

| test | result |
|---|---|
| body + core at the CAD assembly pose | **0 contacts** (matches the CAD's "zero solid intersection") |
| core pulled out along the axis in 10 mm steps, 0-200 mm | **clear at every step** |
| core roll 0 vs roll 180, cross-sections at 15 stations | **identical overlap** - no rotation needed |

So the earlier "press fit", "closed end face" and "180 deg roll" conclusions were all
artifacts of the *print-frame* meshes (3MF/STL) being placed at a common origin: their
relative pose is not the assembly pose. The real part is a clean axial slide, exactly as
the design describes, and the user's intuition was right all along.

One remaining modelling point: with a **hollow** body, MuJoCo's mesh-mesh collision
cannot represent "core inside the body cavity" - it reports a constant -19.22 mm
penetration regardless of position (the core counts as inside the closed shell), and the
core falls through the cavity floor. For mating tasks the standard fix is to model the
guide explicitly, which the code already supports: the `fixture` mode gives the core a
**prismatic joint** along the insertion axis, starting pulled out, so the robot pushes it
home and the joint friction represents the fit. That is the next step.

### Earlier analysis: the core was rotated 180 deg about its long axis (superseded)

The assembly STEP arrived (`geometry_exports/Robot_Prop_Language_v17_Assembly_150pct.step`,
4 `MANIFOLD_SOLID_BREP`s). Tessellated with `cascadio` (installed into the venv) it gives
all four solids **in the mated pose**, which removes every frame guess:

| solid | volume mm3 | size mm | bbox centre mm |
|---|---|---|---|
| B_Main | 78,599.6 | 60 x 25.5 x 150 | (0, 0, 0) |
| C_Core | 58,578.8 | 43.5 x 12.95 x 132.5 | (0.3, 0.0, **-1.24**) |
| A_Cover | 47,943.4 | 49.6 x 28.7 x 150 | — |
| D_Pin | 2,395.8 | 15 x 15.3 x 40.5 | — |

So the core sits **essentially concentric** with the body in the final assembly, and the
CAD's "zero solid intersection" claim holds. Placing my meshes at that pose:

| core orientation | contacts | worst penetration |
|---|---|---|
| roll 0 (what the simulator had) | 16 | **-12.95 mm** |
| roll 90 / 270 | 13-16 | -21.7 mm |
| **roll 180** | **1-2** | **-0.00 mm** |

The core is printed one face up but assembled the other way round; my loader had it
unrolled, which is why every attempt jammed at the end face and why ray probes looked
like a closed shell. `v17_parts.LAY_TWIST["orange"] = 180` fixes it.

Consequence for the robot: after picking the core it must **flip it 180 deg about its long
axis** before inserting - the `reorient_part` primitive from the earlier session does
exactly that, and the insertion can then be a straight axial push from the face the white
arrow points at.

### Earlier note: modelled entry mouth (superseded)

The exported meshes are a press fit: the core's cross-section is 43.5 x 12.9 mm and
the entry mouth measured on the end face is about 40 x 11 mm (interference ~1.75 mm
per side horizontally, 0.8 mm vertically). The design calls this elastic give, and
the design renders clearly show an entry mouth on the face the white arrow points at,
so `v17_parts.OPEN_MOUTH` removes the end-face triangles inside a 52 x 21 x 30 mm box
on that side, connecting the face to the existing internal cavity (the body is only
34 % material, so the cavity is real). Triangle count drops 11,740 -> 6,567, so the
cut is applied, but the core still reports a blocking wall 12 mm in - the next step
is to dump the coordinates of the blocking triangle and widen the cut until
`check_entry` shows a clear path.

Everything else in the v17 pipeline works: parts load at 150 % with the correct
masses (blue 0.126 kg, orange 0.063 kg), both arrows point -y in the scene, the
scene builder has `design="v12" | "v17"`, and the test suite is green.

### Earlier: the exported meshes have no entry for the core

The design says the yellow core slides into the blue body along the side the white
arrow points at, and the arrow alignment is already satisfied in the scene (blue
arrow: print +z -> world -y; yellow arrow: print -y -> world -y, so both point -y).
But the exported geometry does not accept the core. Physics evidence, all measured:

| test | result |
|---|---|
| core dropped from 40 mm above the body | rests **on top** (underside 23.5 mm vs body top 27.0 mm) |
| core placed inside the body volume | 14 contacts, **17.5 mm** penetration |
| 666 relative poses searched | no collision-free pose with the core inside |
| core slid in from each of the four sides (arrows aligned) | contact after **6-12 mm** from every face |
| faces probed with rays | 0-19 % open, no mouth large enough |

`experiments/v11/vla/check_entry.py` reproduces that in about ten seconds, so any
new export can be validated immediately:

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.check_entry
```

Until the export contains the guide, the insertion cannot be simulated: the core
simply hits a wall and pushes the body (which is what the earlier 175-372 mm body
displacements were). The check to run on a replacement file is the table above.

### Experiment plan from here

1. **geometry re-baseline (static, seconds)** - with `design="v17"`: cavity clear
   width/height and which face it opens through, the guide chamfer, the core's
   slot/rib coordinates, and IK reach for both arms at the new poses;
2. **pick re-baseline** - right arm on the blue body's white band (CoM), then left
   arm on the core's rib; acceptance: pinch >= 2 N, lift >= 60 mm, no slip;
3. **insert re-baseline** - two-stage design sequence on the eased geometry: carry in
   along the axis until the guides take over, release at the guided pose, push the
   rest; acceptance is the three-part metric (body moved <= 10 mm, core within 12 mm
   of `CORE_ASSEMBLY_XYZ` relative to the body's *original* pose, overlap >= 90 %)
   plus the core's underside inside the body;
4. **fallback if the axial entry still jams** - drop-in from above, now plausible:
   at 150 % the gripped envelope is 43.5 + 2 x 8.6 = 60.7 mm against a cavity that is
   proportionally unchanged;
5. **pin, then cover** - design order is core -> pin -> cover, and inserting the core
   after the cover pushes it open (measured earlier), so keep that order;
6. **VLA** - re-target the instruction vocabulary at the v17 landmarks and re-run the
   chunk arbitration with the accept/reject counts;
7. **evidence** - one 1x real-time video per stage plus a full-assembly video.

Working rules kept from the last round: measure statically before simulating, fail
fast after every stage, and 21 s per recorded experiment (time-budgeted captures).

## 9. Experiment cost: where the time actually goes

Measured on this machine (`/tmp/bench.py`, one process):

| stage | cost | note |
|---|---|---|
| physics step (1 ms) | **0.014 ms** | 1 s of simulation = **14 ms** |
| scene build (USD import + 3MF + mesh dedupe) | **3.7 s** | paid once per process |
| one offscreen render | **47 ms** | mj.Renderer on macOS |
| one capture, 3 views + JPEGs | **145 ms** | |
| one capture, + `overview` render | **759 ms** | the overview render dominates |

So a 28 s run with 4706 captures cost `4706 x 0.15..0.76 s = 12..60 min` while the
physics itself cost **0.4 s**. Recording was ~99.9 % of wall-clock time, and the
`overview` camera alone was most of it.

**Implemented already:** `Recorder` now takes a simulated-time budget per captured
frame (default 0.35 s) instead of capturing every control tick, and the expensive
`overview` render happens only for every 20th frame. Measured end-to-end on the
same pick+insert experiment:

| | before | after |
|---|---|---|
| wall-clock | 16-25 min | **21 s** |
| captures | 4706 | ~60 |

How to run experiments faster (in order of payoff):

1. **do not render during control** - capture on a simulated-time budget (e.g. one
   frame per 0.3-0.5 s) instead of every control tick: 4706 -> ~60 captures, a
   20-40x speedup. `overview` should be rendered once at the end, not per frame;
2. **record state, not pixels** - store `qpos` at 60 Hz (a few kB) during the run and
   render only the frames the video needs afterwards. Rendering is then bounded by
   the video length, not by the control loop;
3. **one process per sweep, one build per process** - 3.7 s per scene build adds up
   across dozens of trials; reuse the model and reset `data` between trials;
4. **parallel processes** - physics is 0.014 ms/step, so four sweeps in parallel
   saturate the machine cheaply;
5. **measure before simulating** - mesh slicing, IK reachability and clearance
   checks are milliseconds and answer most "will it fit" questions. The 372 mm body
   shove would have been caught by a static clearance check against the channel band;
6. **fail fast** - check the pinch force, the alignment residual and the body
   displacement after every stage and abort instead of running the whole sequence.

## 8. Completed assembly via stereo visual servoing

The live VLA loop does not complete an assembly in this scene (§6). The run
that does pass is the repo's stereo visual-servo cover installation, which is
scripted rather than model-driven and is reproducible offline in ~20 s:

```sh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.hinge_demo --out /tmp/hinge-fresh
participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.render_hinge_replay /tmp/hinge-fresh
# -> /tmp/hinge-fresh/hinge-replay.mp4 (8.4 s, three camera views,
#    copied to simulation_evidence/snapfit-cover-assembly-pass.mp4)
```

Measured on this machine (`summary.json`):

| metric | value |
|---|---|
| `passed` | true |
| pivot gap | 3.30 mm (open pose 3.69 mm) |
| hinge-axis error | 1.99 deg (open pose 1.94 deg) |
| worst closure gap / axis error | 3.74 mm / 2.09 deg |
| closed pose error | 1.21 mm / 2.15 deg |

Read this for exactly what it is: stereo visual servoing, **no WALLX actions**,
and `retention_model: idealized rigid retention after hinge alignment` — the
cover is retained by the model, not by a latch or hinge constraint. It proves
the v12 geometry closes and the pivot alignment is measurable; it does not
prove the live VLA can do it, and it is not the MuJoCo scene of §4.

## 9. Diagnostics

`summary.json` per run:

* `grasped` — part lifted >15 mm at any point
* `max_lift_mm`, `final_lift_mm` — vertical displacement per part
* `min_tcp_to_white_mm` — closest fingertip to the white grasp zone
* `max_ik_error_mm`, `max_table_clamp_mm` — tracking and workspace clamping
* `contacts_seen` — prop ↔ gripper contact pairs
* `aborted_chunks`, `final_gripper_opening`, `part_y`, `home_pose`

Per-frame `trace.json`: wire state, per-part lift, TCP-to-pad distance, gripper
opening, contacts and the executed command with its IK error.

## 10. Tests

```sh
participant-guide/.venv/bin/python -m unittest -v \
  demos.test_harness \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.test_sim_robot \
  demos.cup_on_tray.test_cup_agent \
  demos.demo_2_snapfit_carrot.test_snapfit_agent
```

`test_sim_robot.py` skips when MuJoCo or the cached USD is absent, so the suite
still runs on a machine that has not fetched the asset.

## 11. Acceptance for the hackathon

Live WALLX endpoint, front plus two wrist observations, arm state, the agreed
robot and gripper configuration, model replies and executed actions recorded.
CAD poses are reserved for offline evaluation. A cover assembly pass needs both
parts picked up and the cover retained through simulated contact without forced
retention. The prior stereo-marker replay stays excluded.

## Legacy runner (official SDK URDF)

Kept for comparison and for the original API-chain check:

```sh
export SNAPFIT_URDF=/tmp/snapfit-sdk/urdf/quanta_x1/ex001_robot.urdf
git clone https://github.com/X-Square-Robot/sdk_robot.git /tmp/snapfit-sdk
git -C /tmp/snapfit-sdk checkout 63610199bbd70eafd1fc087a015ec5c74a0c906c

SIM=demos.demo_2_snapfit_carrot.experiments.v11.vla.mac_robot
python -m "$SIM" --urdf "$SNAPFIT_URDF" --preview --out /tmp/snapfit-preview
python -m "$SIM" --urdf "$SNAPFIT_URDF" --chunks 6 --out /tmp/snapfit-live
python demos/demo_2_snapfit_carrot/experiments/v11/vla/render_mac_replay.py /tmp/snapfit-live
```

That runner publishes the fingertip as the EE position, cannot express RTC and
draws with a software rasteriser; prefer `sim_robot.py` unless you are comparing
against earlier numbers.

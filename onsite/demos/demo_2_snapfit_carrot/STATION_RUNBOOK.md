# Station runbook — Case 1, team-printed v21/v24 white parts

Everything here is for the **physical station**. It assumes the WebUI owns the
robot session and stopping, and that our relay is inserted by pointing the
WebUI model address at `ws://<mac-ip>:8001`.

---

## 0. Pre-flight (before touching the robot)

| Check | How |
|---|---|
| Four parts printed and deburred | **all white**: A cover plate, B body with the straight slot and two gripper windows (v24), C core, D pin (v24 reprints B/C; A/D are the v21 parts) |
| A/B are a matched pair | Ø12 integral shaft in Ø12.6 bore; never mix the old Ø8/Ø10 parts |
| Mark scheme drawn | per the v21 guide: dot/triangle on the wide faces, one/two lines on the narrow sides, a fixed arrow per part |
| B/C push test | 30 s manual test, see §6 — C enters the straight slot, rides up ~5.7 mm and reaches the D hole |
| Gripper can push C's tail | fingertips-only push; do not clamp C while locking its height. v24: the other arm can hold B by pinching its middle bridge through the two windows |
| Cameras show the parts and the marks | Check all three views before starting |
| Stop control works | Press it once, confirm the session ends |
| Relay can reach WALLX | `python -m demos.harness --passthrough ...` starts without auth errors |
| Laptop IP reachable by the robot | `ws://<mac-ip>:8001`, not `127.0.0.1` |

Credentials, in priority order:

1. `WALLX_HEADERS_FILE` (JSON with `Authorization`)
2. `WALLX_API_KEY`
3. `--guide-key API_Tutorial_and_User_Guide.docx`

---

## 1. Four unknowns that only the station can answer

Resolve these before trusting any planner run.

| # | Unknown | How to resolve | Why it matters |
|---|---|---|---|
| 1 | Can the WebUI model address be changed? | Look for the model/endpoint field | If not, the relay cannot be inserted at all |
| 2 | Who writes the `instruction` the WebUI sends? | `--dump-frame` shows the incoming text | If the organizer's wording is fixed, our planner must ignore it (it does) |
| 3 | Are images base64 strings or raw bytes? | `--dump-frame` prints `images.*.type` | The relay accepts both, but a mismatch changes what you see upstream |
| 4 | Does the WebUI send extra views such as `closeup`? | `--dump-frame` prints `image_keys` | WALLX rejects the whole request on `unexpected_view`; start with `--drop-extra-views` |

How to dump one frame: run `--passthrough --dump-frame`; each session logs one
`frame_dump` line with the instruction, image encodings/lengths, state arm names
and RTC fields — no image contents or credentials. The reply side of every
cycle is logged as `reply.rtc` / `reply.error`. Do not log images or credentials.

---

## 2. Start sequence

### Step 1 — passthrough baseline (always do this first)

```bash
participant-guide/.venv/bin/python -m demos.harness --passthrough \
  --host 0.0.0.0 --port 8001 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

Point the WebUI model address at `ws://<mac-ip>:8001`. Run **2–3 cycles only**
and watch:

- `{"event": "session_start", "goal": ...}` appears once per WebUI session
- `{"event": "chunk", ...}` appears once per model reply
- `instruction` equals the WebUI's text (passthrough must not change it)
- `elapsed_ms` is roughly 1–3 s

If this fails, stop. Do not start the planner on a broken link.

### Step 2 — Case 1 schedule

```bash
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 \
  --host 0.0.0.0 --port 8001 \
  --guide-key API_Tutorial_and_User_Guide.docx
```

No `AGENT_CHAT_URL` is needed: this planner never calls a vision service.

Expected log shape:

```json
{"event": "session_start", "goal": "<whatever the WebUI sent>"}
{"event": "chunk", "index": 0, "stage": "core_push", "instruction": "...", "reason": "core_push 1/15", "elapsed_ms": 1800.0}
```

`stage` and `reason` tell you exactly where the schedule is. The goal text is
ignored on purpose; the stage table comes from `cases.py`.

---

## 3. Measured facts (real WALLX, 2026-11-14)

From a passthrough smoke run with the simulation client:

| Metric | Measured |
|---|---|
| Relay round trip, short smoke run | **1.14 s / 1.42 s / 2.46 s** |
| Relay round trip, sustained 110-request run | **median ~8 s**, max 17.3 s |
| Server `server_timing.infer_ms` | **83–116 ms** |
| Transport + queue share | almost all of the round trip |
| Handshake payload | 6279 bytes, 23 fields |
| Action chunk | `valid_rows=31`, 6 rows executed per cycle |

Short smoke runs under-report latency. Budget from the sustained number in §8:
the 110-request table needs ~880 s and **does not fit the 480 s timeout**.

### Two real failure modes seen in that run

1. **RTC continuation can be rejected.** The first RTC request was refused
   upstream; the client had to drop `use_rtc` and re-send. The relay forwards
   the error unchanged (correct). If the WebUI does not re-anchor by itself, it
   may stall after the first RTC rejection.
2. **The upstream connection can drop mid-session.** The relay used to close
   the downstream with code `1000`, which looks like a normal end in WebUI. It
   now closes with `1011` and logs `Connection closed; end/confirm the session
   in WebUI.` Restart the relay and the WebUI session.

### Session length is not reliable

Observed upstream closes in three separate runs after **1, 3 and 13**
requests. A reconnect-per-request probe (fresh WebSocket for every request,
no RTC) succeeded **14/15** times, so the drop is transport/session flakiness,
not a hard request limit.

Consequence: **a single long-lived upstream connection cannot be assumed to
survive a 110-request schedule.** Until the relay reconnects and retries on a
dropped upstream, plan on short sessions and restarting, or keep the WebUI's
own reconnect behavior. If a run is cut short, the `index` and `stage` in the
relay log tell you exactly where it stopped.

---

## 4. Failure playbook

| Symptom | Likely cause | Action |
|---|---|---|
| Relay prints `Harness failed: ValueError` | Agent raised (schedule complete, or bad request) | Confirm the stage budget is not exhausted; end the session |
| Relay prints `Connection closed` | Upstream or WebUI closed | Restart relay, start a new WebUI session |
| WebUI shows no chunks | Model address wrong, or relay not listening | `nc -z <mac-ip> 8001`; check `Harness listening at ...` |
| `cb_invalid_request` / `cb_prefix_mismatch` | RTC prefix not held by the server | Client should retry without RTC; if it does not, disable RTC in WebUI |
| `unexpected_view` | WebUI sent `closeup` | Confirm with the frame dump; do not send extra views |
| Robot stops every cycle | Relay is synchronous: vision/network time blocks the next chunk | Expected; the schedule avoids per-cycle vision calls |
| Nothing moves but chunks arrive | Model output is out of workspace; WebUI may reject the chunk | Check WebUI logs; consider the passthrough baseline |

---

## 5. Stage table and time budget

Current table (sized for the sustained ~8 s/request measured in §8):

| Stage | Requests | Motion time | Wall clock at 8 s/request |
|---|---:|---:|---:|
| `core_push` | 15 | 3 s | 120 s |
| `pin` | 10 | 2 s | 80 s |
| `ab_seat` | 15 | 3 s | 120 s |
| `fold` | 8 | 1.6 s | 64 s |
| `place` | 7 | 1.4 s | 56 s |
| **total** | **55** | **11 s** | **~440 s** |

480 s leaves ~40 s of margin at the worst-case latency. If the station is
faster (short bursts measured 3.5 s), the schedule finishes early and the relay
closes; the operator can then stop or re-run. Do not shrink below 55: the
request count is the only lever that keeps every stage inside the timeout.

The previous 110-request table (30 / 15 / 30 / 20 / 15) needed ~880 s and could
not finish inside 480 s.

At the end the relay closes with `1011` and asks the operator to confirm in
WebUI. Ending the relay does not stop hardware.

---

## 6. Assembly order and the 30-second check

Recommended order (v19-v21 white table-push design):

```
C core pushed into B's straight slot  ->  D pin  ->  A/B seat on the Ø12 shaft
->  fold  ->  place
```

Hard constraints:

- **C before D**: the pin passes through the core's hole.
- **A/B after C and D**: the design pushes the core on the table while B is
  held, inserts the pin, and only then seats the body on the cover's shaft.
- **B must be held still** (other arm or a table stop) while C is pushed with
  the gripper fingertips.
- **Do not clamp C and lock its height**: it rides up the 12 mm lead-in ramps
  by about 5.7 mm.
- **A/B stay a matched pair**: Ø12 shaft / Ø12.6 hole. When mounting A/B, push
  near the hole, not on the far end of the body.
- D locks the core to the body, so it goes in last among C/D.

**The one thing to verify with the printed parts:** with B held, push C by hand
through the straight slot and check that it reaches the pin-hole alignment and
rises without binding.

| Result | Use |
|---|---|
| C reaches alignment | Keep `cases.py` as is |
| C binds before alignment | Clean the slot and C's nose; keep the order, extend `core_push` |
| C cannot enter at all | Stop and check the print: wrong A/B pair or unremoved supports |

### White parts and the marker language

The station set is printed in one white filament; the marks are drawn by hand
following the design's own scheme (see the module docstring in `cases.py`):

- one fixed orientation arrow per part;
- a **dot** on one wide face, a **triangle** on the other;
- one short line on one narrow side, two lines on the other;
- keep marks away from the gripper occlusion area and the friction surfaces.

`cases.py` carries two tables over the same stages and budgets:

- `--parts v21` (default) — uses the design's shorthand "dot face up, arrow
  forward". Draw the marks first.
- `--parts v21plain` — shape-only wording, safe before marking.

A part that is turned over hides its dot; keep the layout in
`STATION_30MIN.md`.

---

## 7. Shutdown

1. Stop the session in WebUI first.
2. `Ctrl-C` the relay; it prints `Harness exited. Confirm the robot session is stopped in WebUI.`
3. Keep the run log. It is the only record of stage timing and failures.

---

## 8. Simulation rehearsal (2026-11-14)

Setup: `sim_robot` as the WebUI stand-in, v17 four parts, `--guide table`,
`--snap off`, `--no-rtc`, 110 chunks, relay = `schedule_agent --case 1 --parts
v17` with upstream retries enabled. This tests the relay and the schedule, not
the real gripper.

### Full 110-request run

| Observation | Value |
|---|---|
| Requests completed | **110 / 110** |
| Stages reached | all five, exact budgets (30 / 15 / 30 / 20 / 15) |
| Upstream reconnects | **0** (the socket survived the whole run) |
| Accepted / aborted chunks | 78 / 32 |
| Part contacts | **none** |
| Max lift | blue 0.03 mm, orange 0.002 mm, pin 0.001 mm |
| Closest right TCP to the white pad | **93.0 mm** |
| Max IK error | 23.5 mm |
| Weld / snap actuator active | false / false |
| Toy assembled | **no** |

Aborted chunks by stage: `hinge_seat` 1/30, `fold` 5/15, `core` 18/30,
`pin` 2/20, `place` 6/15. The model commands targets the arm cannot reach,
mostly while being told to insert the core.

Reading:

- The relay, the schedule table, the instruction rewrite and the retry path
  all work end to end on a real client and a real model.
- The VLA did **not touch any part**. This matches
  `VLA_BENCHMARK_V17.md` (0/3 pick, 0/3 insert) and the earlier v12 result
  (0 assemblies in 90 inferences).
- The schedule is a **structure**, not a success guarantee. Whether the toy is
  assembled depends on the model's behaviour; the schedule only decides which
  sentence it sees and when.
- `core_to_carriage_mm` and `right_tcp_to_white_mesh_mm` diverge to ~4.5e5 mm
  after t≈9 s. That is a simulation instability in the free carriage body, not
  a relay result. Contact and lift numbers are unaffected.

### Latency degrades under sustained load

Relay round trip, same run (110 requests):

| Window | Mean | Median | Max |
|---|---:|---:|---:|
| requests 1–10 | 4.1 s | 3.3 s | 7.7 s |
| 11–30 | 8.5 s | 8.5 s | 17.3 s |
| 31–60 | 7.0 s | 6.8 s | 12.6 s |
| 61–90 | 9.1 s | 8.5 s | 13.7 s |
| 91–110 | 8.8 s | 8.8 s | 13.6 s |

Sustained median is **~8 s/request**, not the 1–3 s seen in short smoke runs.
The 110-request schedule needs **~870 s** of relay time, which is **1.8× the
480 s budget**.

Consequence: the 110-request table used in this rehearsal could not finish
inside the benchmark timeout at that latency. The table has since been cut to
**55 requests** (15 / 8 / 15 / 10 / 7, see §5), which needs ~440 s at the
sustained rate. Short smoke runs under-report latency; always budget from a
sustained run.

---

## 9. VLA orchestration experiments (2026-11-15)

These runs asked a narrower question than "did it assemble": which execution
and instruction choices move the arm toward the part at all. All used the v17
four-part table scene, the real WALLX endpoint and the perspective wrist views.

### Executed rows per request (no-RTC runs only)

Same instruction ("Move the right gripper straight down 10 cm"), two requests:

| Executed rows | EE delta z | EE delta xy |
|---:|---:|---:|
| 6 | +1.2 mm | 2.2 mm |
| 12 | +3.9 mm | 7.4 mm |
| 20 | -3.8 mm | 33.5 mm |
| **31** | **-102.2 mm** | 54.4 mm |

These runs used `--no-rtc`, so every request re-planned from scratch and the
motion in the later rows was thrown away. **This is not the station loop.**
The guide's 6-row cycle is meant to be paired with RTC: the next request
continues the same plan from row 6, so five or six cycles execute the whole
32-row trajectory. See the RTC subsection below.

### IK tolerance

`--max-ik-error-mm 10` aborted 16 of 20 chunks in one servo run for errors of
only 10-14 mm. At 20 mm the same scene aborted 0 of 20 and the gripper reached
the grasp point. The arm was tracking; the threshold was rejecting it.

### Best grasp attempt

Approach instruction, 31 rows, IK tolerance 20 mm:

| Metric | Result |
|---|---|
| Closest right TCP to the white pad | **5.5 mm** |
| Part contact | one frame, both right fingers on the blue body |
| Blue lift | **0 mm** (pushed down 1.7 mm, never lifted) |
| Chunks accepted / aborted | 20 / 0 |

The model can reach the part but does not close and lift at the right moment.
A separate run with a combined "move, close, lift" sentence stayed 61 mm away.

### Fisheye camera made it worse

The wrist views were re-rendered with the X2Real 5756 equidistant model
(137.2 x 101 deg, f = 255.8 px, cube-map remap; `--fisheye`):

| Camera | Net EE motion | cos(EE move, EE->blue) | Distance to blue |
|---|---:|---:|---:|
| Perspective (current) | 475.7 mm | **+0.819** | 427 -> 262 mm |
| Equidistant fisheye | 102.6 mm | +0.219 | 433 -> 337 mm |

The perspective view is what this model follows. Keep `--fisheye` off; it is
kept only as an option for fidelity work.

### RTC continuation works without `s_model`

Measured against the deployed service:

```
cycle 1  rtc.enabled=false  reason="plain"          plan_number=0
cycle 2  rtc.enabled=true   reason="matched_plan"   plan_number=1  effective_delay=4
```

The accepted request is:

```python
request.update(
    use_rtc=True,
    inference_delay=4,
    prev_action_chunk=np.asarray(previous_rows[6:], dtype=np.float32),  # [N,14]
)
```

- `prev_action_chunk` is the flat `[N,14]` array: left position/rpy/gripper
  then right position/rpy/gripper per row.
- **Do not send `s_model`.** With it, the service returns
  `cb_prefix_mismatch: no unexpired returned plan matches s_model / prefix`.
- The guide's object form is still accepted by the relay, but the deployed
  service wants the flat array.
- The relay (`validate_rtc`) accepts both, with or without `s_model`.

So the intended 6-row + RTC loop is usable. The earlier "RTC does not work"
result was caused by the `s_model` field, not by the service.

### State-feedback planner (no vision)

`servo_agent.py` reads `observation.state` and alternates "move to the blue
body", "move down", "close", "lift". It reached the part (5.5 mm) but then
oscillated and drove the arm to the base. The loop is sound; the model's
instruction following is not a reliable servo. Keep it as a recovery layer, not
as the primary planner.

### 6 rows + RTC: the loop works, the plan does not

After fixing the prefix format (`[N,14]`, no `s_model`), a 15-cycle run at six
rows per cycle returned `rtc.enabled=true` and `reason=matched_plan` on 14 of
15 replies, with zero re-anchors. The relay and the service are fine.

The arm still went the wrong way:

| Run | Right EE start | Right EE end | Blue body |
|---|---|---|---|
| 6 rows + RTC | (216, -169, 422) mm | **(18, -91, 233) mm** | (280, -100, 0) mm |
| 6 rows, no RTC | (212, -170, 418) mm | (6, -62, 231) mm | (280, -100, 0) mm |

The blue body is at x = 280 mm; both runs drive x down toward the base. So
RTC continuation was not the root cause: the model's own plan points away from
the part. The 6-row loop is correct for the station; the VLA's grounding on the
v17 scene is the limit.

Keep the RTC fix: a WebUI that follows the guide must not be rejected by the
relay, and the prefix format is now the one the service accepts.

### Layout and front-camera ablations (both negative)

Two hypotheses were tested with six rows plus RTC and IK tolerance 20 mm.

| Variant | Closest TCP to white pad | cos(EE move, EE->blue) | EE end |
|---|---:|---:|---|
| native layout (parts x=0.28, table 0.0) | 156 mm | +0.590 | (18, -91, 233) mm |
| station layout (parts x=0.39, table 0.24) | 28 mm | +0.022 | (-6, -21, 215) mm |
| station layout + head front camera | 22 mm | +0.085 | (63, -77, 243) mm |

The blue body is at x = 280-390 mm. Every variant ends near x = 0, i.e. at the
robot base. The station layout and the head camera get the TCP close to the
pad (22-28 mm) but do not change the direction of travel.

Instruction probes (station layout, five cycles):

| Instruction | Right EE delta x |
|---|---:|
| "Move the right gripper forward toward the front of the robot." | **-183 mm** |
| "Stop moving and hold the current position." | -16 mm |
| "Move the right gripper to the red shell." | -140 mm |

The model does respond to instructions (the stop command nearly holds), but
"toward the object" maps to -x for every object. Neither the layout nor the
front-camera pose fixes it. This is a VLA grounding limit on the v17 scene, not
a relay, RTC, row-count or camera-pose bug.

The `--front-head` option is kept for fidelity work; the default front camera
stays as before.

### Servo with the station layout, and a frame check

`servo_agent --target 0.39 -0.10 0.28`, station layout, six rows plus RTC,
20 cycles:

| Metric | Result |
|---|---|
| Closest right TCP to the white pad | **10.9 mm** |
| Contacts | 0 |
| Blue lift | 0.04 mm |
| Chunks accepted / aborted | 15 / 5 |

The servo stayed in `approach` for all 20 cycles: its target is an *end
effector* position, but the white pad is where the *TCP* should be, and the
TCP sits 217 mm ahead of the EE. Targeting the pad as an EE point therefore
keeps a ~200 mm error and never reaches the descend/close phases. A corrected
servo must offset the target by `orientation @ [0.217, 0, -0.01]`.

Frame check on the 118 recorded `observation.json` + `wallx.msgpack` pairs:
action row 0 is **17-34 mm** from the observation state. The model's action
frame matches the state frame, so the wrong direction is not a coordinate
convention bug in the sim or the relay.

## 10. Isolated blue-shell grasp with live WALLX (2026-11-15)

The new simulator mode chooses each instruction using the measured right
tool-centre point (TCP), the shell's centre of mass, jaw contacts, and actual
table clearance. The trial allows one recovery. It passes after the shell has
risen 15 mm and then stays at least 5 mm clear of the table in bilateral
right-jaw contact for one continuous simulated second. The shell is free on
the table and snap assistance is off.

The plain feedback mode sent every motion through WALLX. The screened mode
previewed each returned chunk on a copy of the scene and selected a prefix
with measurable progress. The constrained mode also preserved alignment
during lower/raise, isolated the jaw command during closure, and advanced
the simulated arm with its joint servos. It confirmed the final hold under
physics with the last accepted pose and jaw targets. The grasp oracle and
prefix preview depend on simulation state.

| Configuration | Passed | Observation |
|---|---:|---|
| Standard start, feedback only | 0/5 | Two reached descent; none reached closure |
| Standard start, feedback and prefix screening | 0/5 | One reached closure with one jaw touching |
| Top-down, low table, initial TCP at pinch height, constrained + joint servos | 5/5 | Peak shell lift 16.35–21.24 mm; all held 1.02 s |
| Same orientation, initial TCP 20 mm above pinch height, before tightening close depth | 2/5 | Both passes held 1.02 s |
| Same orientation, initial TCP 30 mm above pinch height, before tightening close depth | 0/5 | Four reached the hold check; the longest hold was 0.918 s |
| Same 30 mm start, tighter close depth and more lift proposals | **4/5** | Peak lift 17.01–21.61 mm for the four passes; all held 1.02 s |

In a scripted check on the same scene, the 19 mm-high TCP made bilateral
contact but lost the shell during the lift. At 13 mm above the table it
retained the shell at 75.96 mm of clearance after a 1.1 s hold. This motivated
tightening the close window to within −4 to +2.5 mm of the shell's centre of
mass. The moving grasp trials used live WALLX responses.

The final batch used five independent resets. The first two used shell
positions `(x=.280, y=-.110)` m. The other three used
`(.275, -.110)`, `(.285, -.107)`, and `(.280, -.114)`. The first
trial exhausted descent attempts. Trials 2–5 passed, including two that
needed their allowed recovery. Raw results are in the local run directory
`.cache/blue-grasp-deep-pinch.1Ir4aD`, with one settings file, trace, summary
and set of WALLX replies per trial. The height and starting orientation
were fixed across the five trials. The standard station layout and the
four-part task remain separate validation targets.

For a repeat, start the existing passthrough relay with upstream retries
enabled. Use a new output directory for each trial. Check
`blue_grasp_result.passed` in `summary.json` for the sustained grasp result.

```sh
participant-guide/.venv/bin/python -m demos.harness \
  --passthrough --port 8011 --upstream-retries 4 \
  --guide-key API_Tutorial_and_User_Guide.docx

participant-guide/.venv/bin/python -m \
  demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
  --design v17 --place blue --snap off --no-rtc \
  --blue-grasp-feedback --blue-grasp-screen --blue-grasp-constrain \
  --table 0 --home-x .28 --home-y .11 --home-z .26 \
  --home-pitch 90 --home-yaw 90 --home-opening 1.5 \
  --part-x .28 --place-ys blue=-.11 --chunks 48 --frames 31 \
  --max-ik-error-mm 20 --relay ws://127.0.0.1:8011 \
  --out /tmp/blue-grasp-trial-1
```

### Short instructions do not fix the v17 object gap (2026-11-15)

A cup experiment showed the model plans to a familiar object with a short
verb-first sentence ("Pick up the cup." -> 89 mm endpoint), while longer
sentences move away. The same wording was applied to the v17 parts, with the
guide's neutral arm pose, the station layout, 31-row chunks and IK tolerance
20 mm.

| Instruction | Closest 32-row endpoint to the blue body |
|---|---:|
| "Pick up the blue object." | **123 mm** |
| "Pick up the blue part." | 151 mm |
| "Pick up the blue toy." | 155 mm |
| "Pick up the blue box." | 167 mm |
| "Pick up the blue body." | 168 mm |
| "Pick up the blue block." | 182 mm |

None reaches the part (x = 390 mm); the plans stop around x = 200-300 mm. The
15-chunk schedule contacted the blue body once but lifted 0.6 mm and aborted 8
chunks on IK error.

Reading: instruction length matters, but **object familiarity matters more**.
The cup is planned to 89 mm; the v17 blue body is not, whatever noun is used.
The demo should use a familiar object (cup/spoon) unless the v17 geometry is
redesigned to look like one.

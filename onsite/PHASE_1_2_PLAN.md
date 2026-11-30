# Plan for Phase 1 and Phase 2

Companion to `CLOSED_LOOP_PLAN.md` (sections 8 and 14). Written 2026-11-21.
Status: proposal. No code exists for this yet.

Working assumption for both phases: the VLA (Wall-X) was not trained on our
objects, so we treat it as a black box and map what it does. Both phases are
object-agnostic: they work with any stand-in target, or with none.

## 0. One correction up front

`CLOSED_LOOP_PLAN.md` calls Phase 1 "no code". After reading the relay
(`demos/harness.py`) that needs a correction.

What the relay logs today, per request (`chunk` event): index, stage,
instruction, elapsed time, and a reply summary (reply keys, RTC status, error).
At the start of a session it logs one `frame_dump` line with the image shapes,
the state arm names and the RTC fields. It does not log:

- action values (positions, rotations, gripper) from the reply
- robot state values
- images

So the Phase 1 measurements (how far and in which direction the arm moves for a
given command) cannot come from the current logs. Two ways to get them:

| Mode | How | Cost | Quality |
|---|---|---|---|
| Manual | Ruler or tape grid on the table plus a phone video of each run | No code | Coarse (about 1 cm), slow, depends on the person |
| Wiretap | A tiny addition to the relay that writes a compact summary of each request and reply to a file | A small code change, pulled forward from Phase 2 | Exact numbers, repeatable |

Recommendation: do the manual mode for the first 2 or 3 commands to get moving
today, and build the wiretap (section 2.2 below, reduced form) before the full
set. The wiretap is a strict subset of the Phase 2 recorder, so nothing is
thrown away.

Also note: in passthrough the instruction comes from the WebUI. To test a
different command you change the instruction in the WebUI case, or run a
schedule file with one command per session. Each command is one short session.

## 1. Phase 1: measure the VLA by hand

### 1.1 Goal and outputs

Goal: find out which commands the VLA follows reliably, and whether the target's
position changes what it does.

Outputs:

1. The noise floor: how much two identical requests differ.
2. The primitive table: for each generic command, mean displacement, direction
   and spread.
3. The position test result: do the actions follow a moved target, yes or no.
4. The prompt-variant table: does wording change the result beyond the noise.
5. A filled behavior card (section 1.7).

### 1.2 Safety gates (all runs)

These follow the team's standing rules.

- Do not start any run until a person confirms the arms are clear and a hand is
  on the emergency stop.
- Do not change the WebUI model configuration without the user's approval.
  "Restore Default" can wipe API keys.
- Stop the evaluation in the WebUI before pressing Ctrl+C on the relay.
- Do not start a second control process on the robot.
- Keep each session short (3 requests, then stop). Short sessions limit how far
  the arm can travel on a surprising reply.
- No keys, auth headers or the API Tutorial key in any log, note or photo.
- Use the station's approved Home or Reset procedure between runs.

### 1.3 Setup

- Table: tape a grid on the table, one line every 50 mm, with an origin mark.
  Photograph it once from the front camera view. This gives a px to mm
  reference later.
- Start pose: always the station's Home pose. Record the starting end-effector
  state at the beginning of each session (needed for displacement).
- Stand-in target (for sections 1.5 and 1.6): any simple object (block, cup, a
  tape square). It does not need to look like our parts.
- Lighting and camera positions: fixed for the whole session. Note any change.
- Camera naming: the front camera is mirrored (the robot's right arm appears on
  the image left). In every note, write directions in the robot base frame
  (x, y, z from `observation.state`), and optionally add image-left or
  image-right. Never write just "left".
- Run order: randomize the order of commands and repeats, so drift does not line
  up with one command.

### 1.4 Experiment A: noise floor and primitive table

Noise floor (first, about 10 minutes):

- Send the same command 5 times from the same start pose. Command example:
  "Move the right gripper to the left."
- Record the displacement of each. The spread across these 5 is the noise floor.

Primitive table (about 8 commands, 3 repeats each):

| ID | Command (exact text) | Expected |
|---|---|---|
| P1 | Move the right gripper to the left. | y or x shift, right arm |
| P2 | Move the right gripper to the right. | opposite of P1 |
| P3 | Move the right gripper forward. | x shift |
| P4 | Move the right gripper backward. | opposite of P3 |
| P5 | Move the right gripper up. | z increase |
| P6 | Move the right gripper down. | z decrease |
| P7 | Close the right gripper. | gripper value changes |
| P8 | Open the right gripper. | gripper value changes |

Repeat for the left arm if time allows (P1L to P8L). The wording above is a
starting point. If the VLA's vocabulary is unknown, add variants later (for
example "go left", "slide the gripper left"), one per row.

Per run, record:

- session id, command id, repeat number, start state
- displacement per arm (end-effector position at a chosen row minus start)
- direction (unit vector) and magnitude
- gripper value change
- whether the other arm also moved (both arms always move per the protocol
  notes, so record this)
- elapsed time per request

Which row to use: the reply has 32 rows and row 31 repeats row 30. The robot
client executes only part of a chunk (6 rows plus RTC continuation is the
standard station loop). Record both row 5 and row 30. Judge the physical result
from the manual measurement, because how many rows actually execute is an open
question.

### 1.5 Experiment B: position test (stand-in target)

Question: does the output change when the target moves?

- Put the stand-in target at 4 positions: left, right, near, far (marked on the
  grid).
- Use a command that mentions it, for example "Move the right gripper to the
  cup." Keep the text identical across positions.
- 3 repeats per position.
- Compare the displacement across positions. If the displacement vector does not
  differ between positions by more than the noise floor, the VLA is not using the
  target position.

### 1.6 Experiment C: prompt variants (stand-in target)

Fix one target position. Vary one thing at a time and keep 3 repeats each:

- the object name ("cup", "block", "white square")
- color ("red cup")
- location ("the cup on the left")
- verb ("pick up", "move to", "reach")
- short versus long phrasing

Compare each variant to the baseline wording and to the noise floor.

Parked here, needs demo parts: visual markers on parts and original-color parts.

### 1.7 Metrics and decision rules

All thresholds below are proposals. Adjust after the noise floor is known.

| Quantity | Definition |
|---|---|
| Displacement | End-effector position at a row minus the starting state position |
| Direction | Displacement divided by its length |
| Magnitude | Length of displacement, in mm |
| Spread | Standard deviation of the displacement vector across repeats, in mm |
| Signal to noise | Mean magnitude divided by spread |
| Direction consistency | Average cosine between direction vectors of different repeats |

A command counts as reliable if all three hold:

- signal to noise is at least 2
- direction consistency is at least 0.8
- the physical motion (ruler or video) matches the logged direction

What the results mean:

| Result | Meaning | Next step |
|---|---|---|
| Primitives reliable | Language steering is possible | Phase 5 language loop becomes viable |
| Primitives noisy | The VLA is too random to steer | Raise the repeat count, or fall back to CV for motion |
| Position test: actions follow the target | Some grounding exists | Prompt search (Phase 4) is worth it |
| Position test: no change | No grounding | Use the VLA for coarse moves only |
| Wording changes beat the noise | Prompt matters | Build the prompt search |
| Wording changes within the noise | Prompt does not matter | Skip prompt search for now |

### 1.8 Behavior card template

One row per probe. Keep it as a CSV or markdown table next to the results.

| id | arm | command text | scene | repeats | mean dx dy dz (mm) | magnitude (mm) | spread (mm) | S/N | direction consistency | reliable | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|

The card records what works. It cannot say why, because the VLA stays a black
box.

### 1.9 Time estimate (a guess, confirm on site)

- Noise floor: 10 min
- Primitive table (8 commands x 3 repeats, reset about 1 min each): about 40 min
- Position test: about 20 min
- Prompt variants (6 variants x 3 repeats): about 30 min

About 2 hours in total if resets are quick. Reset time is the main unknown, so
measure it during the noise floor run.

### 1.10 Done when

- The noise floor is known.
- The primitive table has at least 8 rows with a reliable or not-reliable verdict.
- The position test has a yes or no answer.
- The behavior card is saved with the team.

## 2. Phase 2: recorder, scorer and offline probe

Goal: score trials without a person present, and test prompts on recorded data
without moving the robot.

Build order inside the phase, because later parts depend on earlier ones:

1. wiretap (reduced recorder), used by Phase 1
2. safety port
3. full recorder
4. signal extractor
5. offline probe tool

### 2.1 Safety port

Bring these into the relay from the older harness (`xsquare-harness`). They are
not in this repo's relay today.

| Piece | What it does | Note |
|---|---|---|
| HOLD reply | If Wall-X is slow or down, reply with a chunk that keeps the arms still, built from the robot's current state | Whether the robot client accepts our HOLD chunks is unverified. Test with the arms clear before relying on it |
| Action filter | Checks each chunk for bad shape, NaN, a large jump from the current state, large per-row steps, and a workspace box. Replaces an unsafe chunk with HOLD | Start in log-only mode (log what it would block), then switch to enforce after reviewing real chunks. The workspace box is a placeholder until measured |
| Disk logging | Writes events to disk instead of the terminal | Base of the recorder |

Acceptance:

- unit tests for each piece using a fake Wall-X
- with a deliberately bad chunk injected, the robot receives HOLD
- with Wall-X killed mid-session, the relay stays up and replies HOLD

Dependencies and risks:

- The relay today closes the robot connection on its own errors (code 1011). The
  older harness avoided this because a reconnect can restart the task
  mid-motion. Decide before porting whether to keep the new behavior.
- The change touches `demos/harness.py`. Keep edits small and put new code in
  its own folder, per the branching decision.

### 2.2 Wiretap and full recorder

The wiretap is the reduced version, built first. It writes only what Phase 1
needs. The full recorder adds frames and everything else.

Per request, record:

- session id, request index, wall-clock time, elapsed time
- instruction text
- robot state (both arms: position, rotation, gripper)
- reply action chunk: full arrays, or at least rows 0, 5, 15, 30 plus gripper
  values (decide after checking file size)
- RTC fields sent and received
- reply keys, error text if any

Full recorder only:

- the three camera frames as JPEG (as received), plus any extra view
- the exact request metadata needed to replay it (see 2.5)

Layout (from `CLOSED_LOOP_PLAN.md` section 7):

```text
trials/<date>/<trial-id>/
  meta.json
  events.jsonl
  state.jsonl
  frames/<request-index>_<camera>.jpg
  label.json
  score.json
```

Rules:

- Never write request headers, URLs with tokens, or any key into a file.
- Writing must never block or break the relay. On any write error, skip the
  write and log one warning.
- Estimate size before the first full run: frames are the bulk (3 cameras per
  request). Record the measured size per request in `meta.json` so storage can
  be planned.

Acceptance:

- a run of N requests produces N lines in each jsonl file and the matching
  frames
- a scan of the output finds no key or auth header text
- killing the relay mid-run leaves files that still parse up to the last line

### 2.3 Signal extractor

Reads a trial folder and writes per-request and per-trial features. Works
offline, no robot.

Per request:

- end-effector displacement since the previous request (per arm)
- speed and direction
- gripper value and change
- distance to the target region, if a target position is given

Per trial:

- time per stage and request count per stage (stage keys from the team's list)
- total displacement toward the target
- grasp quality: gripper closed on something versus closed fully (stall)
  (needs measured thresholds, placeholders until measured)

Marker tracking (front camera):

- Detect black markers on the white parts, convert pixels to table mm using the
  tape grid photo, and report part position per frame.
- Accuracy is unknown until tested on real frames. Report it as a measured
  number once checked against the grid.

Acceptance:

- on a recorded Phase 1 session, the extractor's displacements match the
  ruler or video measurement within the measurement error
- all features have units written in the output

### 2.4 Scorer

Turns features into stage scores using the rubric (from
`all_demos_atomic_actions.json`, with stage keys agreed by the team). First
version uses only the non-vision signals from section 5.2 of the main plan. A
vision-model check is added later for fuzzy stages. The scorer outputs `score.json`
per trial: stage key, success 0 or 1 or unsure, and the evidence used.

Phase 3 checks the scorer against human labels. Until then, treat its numbers as
unverified.

### 2.5 Offline probe tool

Sends a recorded observation plus a new instruction to Wall-X and scores the
returned chunk. The robot does not move.

What it needs from the recorder:

- the full request exactly as the client sent it (three images, state, embodiment,
  normalization, extra fields), with the instruction replaced
- the original instruction, so the baseline can be replayed

Procedure:

1. Pick a recorded request. Replace the instruction with a candidate.
2. Send it to Wall-X, repeat K times (K at least 3).
3. Compute the same displacement metrics as Phase 1.
4. Compare to the noise floor and the baseline instruction.

Cautions:

- RTC: a replayed request with RTC fields may behave differently. Replay both
  with and without the recorded RTC prefix and note which was used.
- Endpoint load: the service allows about 4 concurrent connections and 2
  requests in flight. Run the probe slowly. Never run it while an official run is
  active, and confirm with the organizers which endpoint it may use (cloud before
  the event, local station endpoint on site).
- Use a read-only view of the recorded files. The probe must never write to the
  trial folders.

Acceptance:

- on a recorded Phase 1 session, the probe's scores for the baseline command
  agree with the live result within the noise floor
- the probe runs unattended for 20 prompts without crashing, and logs any errors
  per request

### 2.6 Tests without the robot

- A fake Wall-X that returns a plausible chunk and can be told to be slow, return
  an error, or return a bad chunk. (The older harness has one to reuse.)
- A recorded sample trial committed as a small fixture (a few requests, low
  resolution frames) so tests run anywhere.
- Unit tests for every metric formula using hand-made inputs with known answers.

### 2.7 Suggested split (roles, not names)

| Role | Owns |
|---|---|
| Operator | Phase 1 runs, resets, ruler and video, the behavior card |
| Builder | Wiretap, safety port, full recorder |
| Analyst | Signal extractor, scorer, offline probe, human labeling script |

One person can hold two roles. The folder layout and field names should be fixed
before the Builder and Analyst start, so their parts fit.

### 2.8 Done when

- Phase 1 can be repeated automatically from a trial folder with the same numbers.
- A trial is scored with no person present.
- The offline probe reproduces the hand measurements within the noise floor.
- Tests pass using the fake Wall-X.

## 3. Risks

- **Reset time** limits how many real runs we get. The offline probe reduces the
  need for them, but only after recording is working.
- **Noise** (earlier tests showed about 65 mm of spread on identical input, on a
  sim scene) may swamp small effects. Raise repeats or aim at large effects.
- **Unknown execution length:** how many rows the robot client executes per
  request is unconfirmed, so displacement from the chunk may not equal what the
  arm does. The ruler check covers this.
- **HOLD acceptance** by the robot client is unverified.
- **Endpoint use:** the offline probe uses Wall-X. Confirm which endpoint and when.
- **Station differences:** results from one scene may not hold in another.

## 4. Parked and open

- Demo-part experiments (colors, markers, original-toy colors).
- Organizer questions: trained objects, directional command support, whether a
  relay that filters actions is allowed.
- Shared storage folder and named owners.

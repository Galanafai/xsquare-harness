# Closed-loop development plan: VLA and vision agent

Status: proposal for the team to review. Nothing here is built yet.
Branch: `galanafai/dev`. Written 2026-11-21.

## 1. Goal

Build a development cycle where a change (an instruction wording, a schedule, a
part marking, a vision-agent rule) can be tested on the robot, scored
automatically from recorded data, and compared with earlier versions, without
anyone judging results by eye.

The cycle exists to answer one question quickly: did this change raise the
number of competition steps we complete?

## 1a. Where we are (2026-11-21)

| Area | State |
|---|---|
| Team agreement on the design | 1 of 3 answers in (Andrew agreed with all 7 decisions). The rest are parked, see section 14 |
| Station data | None recorded yet. All numbers in section 11 come from simulation or early checks |
| VLA behavior | Stuck at the VLA step. Working assumption: Wall-X was not trained on our objects |
| Demo objects | Not usable for testing right now (physically hard, not colored). We may return to them |
| Recorder, scorer, probe tool | Not built. No code is planned until Phase 2 below |
| Vision agent | Not chosen. Placeholder only: `none` (always "unsure"), `manual`, or `api` (TBD) |
| Official-run safety (HOLD, action filter, logging) | Exists in the older harness, not in this repo |

Working principle for now: treat the VLA as a black box and map its behavior
with controlled probes (a behavior card), instead of assuming it will
recognize our parts. Phases 1 and 2 are object-agnostic. They work with any
stand-in target, or with no object at all.

## 2. How the pieces fit

The VLA (Wall-X) receives the camera images itself. A vision agent does not
feed it pixels. The vision agent sits beside the VLA and decides what happens
next.

```text
cameras ─┬────────────────► VLA ──► actions ──► robot client ──┐
         │                   ▲                                 │
         └─► vision agent ───┘                                 │
              judges "is this stage done?"                     │
              picks the next instruction, or says retry / stop │
         ▲─────────────────────────────────────────────────────┘
```

Possible jobs for a vision agent, from easiest to hardest:

1. Stage gate: answer a narrow yes or no question ("is B held by the left
   gripper?") and advance the schedule only on a confident yes.
2. Instruction picker: choose the next instruction from what it sees.
3. Target locator: give the final precision step (CV) a pixel position. Parked
   for now.

No vision agent is chosen yet. This plan builds the scoring loop first so that
the choice can be made from data.

## 3. Principles

- Measure before building. The loop is the product. A vision agent added
  without a scorer only adds another thing to judge by eye.
- Real robot is the main test bed. The simulator does not model the white v21
  and later parts, and its VLA results have not transferred to the station.
- Record everything, label offline. Nobody needs to watch a trial live.
- Never trust an automatic scorer until it has been checked against human
  labels. The dangerous error is a false yes (scorer says done, part is not).
- Development runs may have humans resetting parts and labeling. Official runs
  are fully hands-off. A single config flag must disable every dev-only helper.

## 4. The cycle

1. Hypothesis: write down one change and the stage it should improve.
2. Run N trials on the robot. The relay logs every request, frame, chunk and
   instruction into one folder per trial.
3. Score: the automatic scorer reads the recorded folders and writes
   `score.json` for each trial.
4. Compare: a report puts the new variant next to the baseline.
5. Decide: keep, discard, or run more trials. Small samples only show large
   effects, so prefer big changes over small tuning.

## 5. Scoring

### 5.1 Metrics

| Metric | Meaning | Source |
|---|---|---|
| Stage success (0 or 1) | Stage reached its goal state | Scorer, checked against labels |
| Time per stage | Seconds from stage start to success or timeout | Relay log |
| Requests per stage | Model calls used | Relay log |
| Motion toward target | Did the end effector move toward the target region, and how far | Robot state |
| Grasp quality | Gripper closed on a part (stall) versus on nothing | Robot state |
| Part displacement | Part position change in millimetres | Marker tracking on the front camera |
| Proxy competition score | Steps completed x 10 x K | Rubric from `all_demos_atomic_actions.json` |
| Scorer false-yes rate | Scorer says done, human says not done | Labeled subset |
| Scorer unsure rate | Scorer cannot decide | Scorer output |

The competition scores in 10-point steps and multiplies by K, so partial
credit matters. The rubric should be built from the organizer file
`all_demos_atomic_actions.json`, not from our own guesses.

### 5.2 Signals that need no vision model

Use these first. They are cheap and reliable.

- Gripper reading: closing on a part versus closing on nothing.
- End-effector position and speed from `observation.state`.
- Request count and elapsed time per stage.
- Marker tracking: the parts are white with black markers and the front camera
  is fixed, so simple CV can track part position. "C moved 10 mm into B"
  becomes a number.

### 5.3 Where a vision model is still needed

Fuzzy states such as "seated", "aligned", "fully inserted". Only these stages
should depend on a language-vision model.

## 6. Bootstrapping the scorer without trusting it

1. Record trials.
2. A person labels the recordings offline: scrub the saved frames and mark pass
   or fail at each stage boundary. About 10 seconds per trial. No one stands at
   the robot.
3. Run the automatic scorer on the same recordings and measure agreement,
   focusing on false yes.
4. Collect about 30 to 50 labeled trials before relying on the scorer.
5. When agreement is high, switch to automatic scoring. From then on humans look
   only at trials where the scorer is unsure or two checks disagree.

## 7. Data layout

One folder per trial. Local first, then synced to shared storage (section 9).

```text
trials/<date>/<trial-id>/
  meta.json          variant name, git commit, case, parts version, start time
  events.jsonl       every request, reply summary, stage change, instruction
  state.jsonl        robot state per request (EE pose, gripper)
  frames/            camera frames (front, left_wrist, right_wrist) by request
  label.json         human labels, written later (see below)
  score.json         automatic scores, written by the scorer
```

`label.json` and `score.json` use the same stage keys so they can be compared
directly. Agree on the stage keys with the team before any tool is built.

Rules for logged data:

- Never write API keys or auth headers into any trial file. Check this before
  any sync.
- Keep raw frames out of git. Small files (labels, scores, summaries) may go in
  git.

## 8. Phases

Phase 0 (team alignment and organizer questions) is parked, see section 14.
Tags: **general** means it works with any stand-in object or none.
**demo parts** means it needs our printed parts.

### Phase 1: Measure the VLA by hand (no code, general)

Use passthrough and the logs that already exist. Fill the results into the
behavior card (a table of what the VLA does reliably and how reliably).

1. Baseline: one real frame, 3 repeats, to find the noise floor. (general)
2. Primitive table: about 8 generic commands such as "move the right gripper
   left" or "close the gripper", 3 repeats each. Record direction, distance and
   spread from the robot state log. No objects needed. (general)
3. Position test: move a stand-in target (block, cup, tape mark) left, right,
   near, far, and see whether the actions follow it. (general)
4. Prompt variants: naming, color, side of the table, 3 repeats each, measured
   against the noise floor. (general, with a stand-in target)
5. Visual cues and original-color parts. (demo parts, parked)

Done when we know which commands are reliable (motion larger than spread) and
whether target position affects the output at all.

### Phase 2: Recorder, scorer and offline probe (first code, general)

1. Safety port: HOLD reply, action filter and disk logging into the relay.
2. Trial recorder: one folder per trial (section 7).
3. Signal extractor: gripper state, end-effector motion and marker tracking.
4. Offline probe tool: send recorded frames plus candidate prompts to Wall-X
   without moving the robot and score the returned chunks.

Done when a trial can be scored with no human present, and the probe tool
reproduces the hand measurements from Phase 1.

### Phase 3: Check the scorer

1. A person labels 30 to 50 recorded trials offline.
2. Compare automatic scores with the labels, watching false yes first.

Done when agreement is high enough to trust, and humans only review unsure
trials.

### Phase 4: Self-improving prompt search

1. A language model proposes rewordings, seeded from organizer phrasing and
   past winners.
2. The offline probe scores them on recorded frames.
3. Keep winners, feed failures back, and hold out frames the generator never
   sees to avoid overfitting.
4. A person approves a prompt before it reaches the robot.

Done when the best prompts beat the baseline by more than the noise.

### Phase 5: Vision agent in the loop

1. Compare candidate models offline on labeled frames: false yes first, then
   latency.
2. Use the winner as a stage gate.
3. Add the language loop: measure the offset between gripper and target, pick
   the primitive that reduces it, let the VLA execute, repeat.
4. The final precision step (CV hand-off) stays separate.

Done when the live loop completes stages the baseline could not.

### Phase 6: Freeze for official runs

Lock prompts, schedule and config. Turn off every dev-only helper. Official
runs are fully hands-off.

### Behavior card

A living table with one row per probe: command or prompt, scene, number of
repeats, mean displacement, direction, spread, and a note on whether it beats
the noise floor. It records what works. It cannot explain why, because the
VLA stays a black box.

### Why the safety port is in Phase 2

The relay in this repo has no HOLD reply, no action filter and no disk logging.
HOLD keeps the arms still when Wall-X is slow or down. The action filter blocks
a bad motion chunk before the robot sees it. The disk logging is the base of
the recorder.

## 9. Storage and sharing

| What | Where |
|---|---|
| Raw trials (frames, video, state logs) | Local disk first, then a shared Drive folder |
| Labels, scores, run summaries | Git on `galanafai/dev` |
| Code | Git |

Large frame sets are better synced with the Drive desktop app or `rclone` than
uploaded file by file. Create or share a Drive folder only after the team agrees
who needs access.

## 10. Experiment hygiene

- Reset time will dominate trial cost. Mark each part's start position on the
  table (tape) so trials are comparable.
- Change one thing per variant and record it in `meta.json`.
- Use the same case, parts version and starting layout within a comparison.
- Write down the hypothesis before the trial, not after.
- Keep the baseline running occasionally. Lighting and camera drift can change
  results between sessions.

## 11. Known facts that shape the plan

From the earlier measurements in this repo's docs (simulation and early station
checks, not yet confirmed on the final station link):

- Median round trip through the relay was about 8 s per request, almost all
  transport and queueing. Model inference was about 0.1 s.
- The case limit is 480 s, so a schedule of 55 requests only fits at about 8 s
  per request.
- Under the real 6-row plus RTC execution, the VLA picked parts in 0 of 5
  simulated trials. The A and B physical assembly has not been tried on
  hardware.
- The hosted free vision tier allows about one three-camera check per minute, so
  a vision agent that checks live needs a paid or self-hosted model. Offline
  evaluation on recorded frames is not limited this way.

## 12. Open questions for the team

1. How much robot time is available per hour, and how long does a reset take?
2. Who labels recordings, and when?
3. Which Drive account or folder should hold the trials?
4. Do we adopt the stage keys and folder layout in section 7?
5. Is a custom executor that filters returned action rows allowed on the
   station, or only an unmodified relay? The participant guide suggests it is
   allowed. This should be confirmed before building on it.
6. Which vision model candidates should step 9 compare?

## 13. Out of scope for now

- The final precision step (CV based). Parked on purpose.
- Training or fine-tuning models.
- Any change to the robot client or a second control process on the robot.

## 14. Parked

Set aside for now, not forgotten:

- Team alignment (Phase 0): the 7 decisions in `AGREEMENT_REQUEST.md`. One
  answer is in, the rest are not needed to start Phase 1.
- Organizer questions: what objects and instructions Wall-X was trained on,
  whether directional commands are supported, and whether a relay that filters
  returned actions is allowed.
- Demo-part experiments: colored or original-toy-colored prints, visual cues on
  parts. Physically hard right now.
- Shared Drive folder and named owners.

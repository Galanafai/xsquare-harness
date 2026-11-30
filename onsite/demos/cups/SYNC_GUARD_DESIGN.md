# Synchronous vision guard - target design

Status: design + review of the first implementation already in the working tree
(`verifier.SyncGateJudge` / `InstructionDirector`, `cv_tracker.CyberMagicCV`,
`supervisor._maybe_sync_gate` and the `--sync-gate` flags). The goal of this
document is to make the "check every few chunks, pass through by default,
correct firmly when the pretrained prior takes over" idea precise, and to
separate what is already built from what still needs fixing.

The task used as the example is CyberMagic: the inverted red cup (right arm
only) must be placed over the tennis ball. The mechanism is meant to be
planner-agnostic; the current prompt is not, see gap G10.

## 1. Principles

1. **Pass-through is the default.** A checkpoint that finds nothing wrong
   changes nothing: the step's one fixed instruction goes to Wall-X, the reply
   is forwarded byte for byte. The guard exists to interrupt, not to drive.
2. **Only language-level intervention.** The relay never edits or synthesizes
   actions; it can only choose the instruction the next chunk is generated
   from, send `reset_history`, or stop asking Wall-X (error reply). Everything
   else is evidence, not control.
3. **One source of truth for "done".** With the gate on, the async verifier's
   yes/no streak is disabled; completion comes from the gate plus physical
   interlocks (state, CV), so two loops cannot disagree.
4. **Intervene only from evidence, with a stable voice.** The VLM decides
   *what* is wrong and how severe it is; the wording comes from reviewed
   templates (or validated model text), is held for a fixed number of chunks,
   and escalates only when the same problem persists.
5. **Hard caps everywhere.** Latency budget per gate call, max correction
   chunks, max corrections per run, max added time; on exhaustion the run
   fails with `operator_required` (the client's own safe stop is the only
   hardware stop).
6. **Synchronous means one chunk of reaction time, not zero.** The client
   executes a whole 32-row chunk before it asks again; a correction sent at
   request N changes the chunk generated for request N, and that chunk is the
   first corrected motion. Async checks arrive 1-3 chunks late.

## 2. Architecture: four layers

```
             ┌────────────────────────────── every robot request ──────────────────────────────┐
             │                                                                                  │
 images+state│  L0 CV sentinel (0 ms, deterministic)     L1 interlock (0 ms)                     │
 ───────────►│  cup/ball blobs, dx/dy, lift, covered?     state_done / state_lost / idle reset   │
             │            │                                        │                           │
             │            └──────────────┬─────────────────────────┘                           │
             │                           ▼                                                     │
             │              L2 sync VLM gate - only when a trigger fires                       │
             │              one structured call, <= budget (1.5-2 s)                            │
             │              ok -> pass through; deviate -> stern override + hold N chunks       │
             │              done -> advance (interlocked); lost -> loop back to grasp           │
             │                           │                                                     │
             │                           ▼                                                     │
             │              instruction sent with this request (override / cv-align / step)    │
             └──────────────────────────────────────────────────────────────────────────────────┘
                                    L3 fallback: gate off/error -> async verifier/director,
                                    or abort -> operator_required (no motion requested)
```

Why the layers: the 0 ms layers catch structural problems (grasp/lift/loss)
without spending a VLM call; the VLM gate is reserved for semantic judgment the
CV cannot make (left-arm handover, wrong object, pressing, orientation). That
keeps the gate rare enough to afford a strong model and to keep pass-through
the normal case.

## 3. Per-chunk loop (target; the current code follows this order)

```
decide(observation):
  L0: update CV (only when the plan has cv_done / cv_align_instruction / min_cv_lift)
  L1: state_lost -> loop back to grasp (clears overrides, requests reset_history)
  L1: cv_done candidate (needs 2 consecutive covered frames)
  L1: state_done (gripper width + lift + CV lift)  -> step advances with no VLM
  L2: gate_trigger?
        state_done -> no (already decided)
        cv_done / left-arm sentinel / drift / aligned milestone / idle / hold expired
        / periodic heartbeat (every N chunks, cooldown) -> yes
      if triggered: inspect()  (blocking, <= budget); apply verdict:
         ok       -> clear override
         deviate  -> override = render(issue, severity); hold = chunks(severity);
                     hard -> request reset_history (throttled)
         done     -> advance if physical interlocks allow
         lost     -> loop back to grasp if allowed
         error    -> pass, keep last override until its hold expires
  budget / retry / step skip (unchanged from the stage supervisor)
  instruction = override (while hold > 0) | cv_align_instruction (latched) | step instruction
```

The instruction precedence matters: a live correction always wins over the
CV-align milestone; the step instruction is the fallback. Pass-through means
the third branch, which is the common case.

## 4. Pass-through contract

- No trigger -> zero extra HTTP, zero extra state change, base instruction and
  reply unchanged.
- A checkpoint that returns `ok` must not rewrite the instruction, not even
  "politely"; it clears any previous override (releasing is a first-class
  outcome and is logged).
- The guard must never raise into the relay. On timeout, HTTP error,
  unparseable JSON or unknown enum: return `error`; the loop keeps its current
  instruction (override until hold expiry, otherwise base) and logs the event.
- Never combine this guard with Best-of-N in the same run: BoN switches
  upstream connections and breaks Wall-X's per-connection history, which is the
  most likely cause of the arm shaking seen earlier. The guard corrects one
  connection's intent instead.

## 5. Triggers (what makes the gate fire)

Current implementation (`supervisor._gate_trigger`), with what to change:

| trigger | current rule | assessment |
|---|---|---|
| periodic heartbeat | every 5 chunks, `>= 3` requests, cooldown 2.5 s | fine as a base; 3 is tighter for a strong prior, make it a flag |
| left arm intruding | `left_gripper > 0.12` or `left_x > 0.14` | absolute thresholds, hardcoded; if the left arm's rest x is above 0.14 the gate fires on every checkpoint. Move to the plan, calibrate from logs, prefer deltas |
| CV drift away | `dx < -0.08` or `dx - prev_dx > 0.04`, only non-grasp and `right_gripper >= 0.25` | good; also check y drift and distance growth |
| aligned milestone | CV says cup centered over ball | good; used once (`cv_aligned_latched`) to switch to the straight-down lowering instruction |
| idle stall | right arm near home and idle for 5 s | good; also covers the "VLA froze" case |
| hold expired | an override used up its chunks | good; re-check immediately so release/escalation is timely |
| missing | ball picked up (CV ball moving/gone while cup still on table), cup flipped upright (CV aspect), chunk-seam discontinuity | add; the wrong-object case is the most damaging |
| missing | gate called at step entry | add: first chunk of a step should always be checked before motion |

Sentinel thresholds belong in the plan (a `guard` block), not in the
supervisor, so they can be tuned on site without editing code (gap G12).

## 6. The check call

One synchronous Chat Completions call per triggered checkpoint.

Request:
- system prompt: role = strict reviewer; the task and current stage; the
  constraint list; "most of the time reply ok if the right gripper is making
  reasonable progress without left-arm interference"; explicit output schema.
- user content: stage id, completion question, current instruction, trigger
  name, telemetry string (`elapsed`, right pos/gripper, left pos/gripper, CV
  dx/dy/lift/ball ratio/aligned/covered), and the current camera images. The
  runner takes them from `--verify-cameras`, whose default is front only; for
  CyberMagic pass `front,right_wrist`. When the step uses the start reference,
  the run-start front frame is appended as "INITIAL, before the robot moved".
- `temperature=0`, `max_tokens` ~120-160, `response_format` JSON when the
  provider supports it.

Response schema (already implemented as `GateDecision`):

```json
{"status": "ok|deviate|done|lost",
 "severity": "none|soft|hard",
 "issue": "short diagnosis",
 "reset_history": false,
 "override_instruction": "stern imperative, <= 25 words",
 "hold_chunks": 3}
```

Rules for accepting a verdict:
- unknown enum -> `ok` (pass) with the raw value logged (do not invent danger);
- `done` is the dangerous one: it must pass the physical interlocks
  (min_seconds, previous-step-not-skipped, gripper width band when the step has
  `state_done`, CV lift, and for cover the CV `covered_done` / released
  gripper), and it should require two independent confirmations (see G3);
- `deviate` with `severity=hard` may request `reset_history`, but throttled
  (first hard of an issue plus a minimum interval, not every checkpoint);
- an empty/absurd override must fall back to the template for
  `issue`/severity (see section 7), never to a raw model sentence.

Model choice: the measured-good small model is `gemini-2.5-flash-lite`
(~0.9 s median). The current default `google/gemini-2.5-flash` with
`max_tokens=220` is a stronger but slower reviewer; for a synchronous gate
start with the fast model and optionally escalate to the stronger one only
when a hard correction is about to be issued (two-tier, gap G18). On the
station, also pass `--verify-cameras front,right_wrist`: the gate inherits
that flag, and the default is front only. Reuse the
HTTP connection (the current verifier opens a new TLS connection per call,
~0.2-0.4 s). Hard budget: make the `SyncGateJudge` timeout a flag (currently
12 s, gap G1).

## 7. Correction policy: decide by VLM, word by template

The user requirement is "pass through most of the time, correct firmly when it
goes wrong". The VLM is good at *diagnosis* and bad at *wording* under time
pressure, so split the two:

1. The VLM returns a **violation code** (add a `code` field, or map
   `issue` to codes: `left_arm_used`, `wrong_object`, `midair_release`,
   `cup_lost`, `pressing`, `bad_orientation`, `stall`, `drifting`).
2. The harness renders the instruction from a per-plan template table
   (`stage` x `code` x `level`), with severity mapping: first detection ->
   L1, same code repeated after a hold window -> L2, third -> L3.
3. Only if there is no template for the code may the model text be used, and
   then it must pass a validator: <= 25 words, imperative, contains the
   target object and the right arm, does not name a contradictory action, no
   instructions that release the cup before the rim is on the table.
4. The rendered text stays **identical** for the whole hold window (sticky),
   so Wall-X is not re-planned every chunk. `hold_chunks` is fixed by severity
   (soft: 1-2, hard: 2-3), not chosen by the VLM (gap G7).
5. Escalation is by code, not by a fresh model sentence: the same issue after
   a hold window moves to the next template level.

Example (cover stage, already in `demos/cups/plans` wording):

| code | L1 | L2 | L3 |
|---|---|---|---|
| `left_arm_used` | Use only the right gripper. Keep the left arm still and its gripper closed. | Stop. Do NOT hand the cup to the left arm. Keep the red cup in the right gripper only. | Stop. The left arm must not touch the cup. Put the cup back on the table and pick it up again with the RIGHT gripper only. |
| `midair_release` | Do not open the right gripper. Keep holding the cup. | Stop. Do NOT release the cup in the air. Keep the right gripper closed and lower it straight down. | Stop. Do not let go. Lower the cup until its rim touches the table, then open the right gripper. |
| `wrong_object` | The tennis ball is not the target. Do not pick up the ball. | Stop. Leave the yellow ball on the table. The red cup is the only object to move. | Stop. Do not touch the tennis ball. Move the right gripper to the red cup and grasp it by its sides. |
| `cup_lost` | The cup is not in the gripper. Grasp the red cup again. | Stop moving toward the ball. The red cup must be in the right gripper first. | Stop. Put the right gripper around the red cup and close it. Do not go to the ball until the cup is held. |
| `pressing` | Do not press down on the cup or the ball. | Stop pressing. Raise the cup slightly and lower it gently. | Stop. Do not crush the cup. Raise it 5 cm, align it above the ball, lower it slowly. |

Why not let the VLM write free text: the current prompt asks for a stern
sentence and accepts it verbatim; that works, but it makes wording
irreproducible (a new sentence every hold window), unvalidated (can name the
wrong arm/object), and impossible to A/B. The template path keeps the strong
tone and adds control. Keep the model's sentence in the log for wording ideas.

## 8. Done / lost / abort semantics

- `done` (cover): cup resting opening-down over the ball's start position, ball
  not visible, no gripper holding the cup. Interlocks: `min_seconds`,
  previous-step-not-skipped, CV `covered_done` (ball area < ~12% of start,
  cup within ~0.12 of start ball, cup aspect <= 1.35, gripper released), and a
  second confirmation (a second gate `done`, or gate done + CV done on two
  consecutive chunks). One VLM call alone must not finish the run (gap G3).
- `lost` (post-grasp): right gripper empty above the table and the ball still
  uncovered -> loop back to `grasp` at most `max_loops` times, clear overrides,
  request `reset_history`. This is already in `state_lost` (0 ms) and the gate
  `lost` status.
- Abort: after `max_corrections`, or repeated L3 corrections with no clean
  check, set `no_action = True` -> the relay answers `operator_required` and
  asks Wall-X for nothing. This is the only hard stop available; it is not a
  safety-rated stop.

## 9. Latency budget

Baseline: client cycle ~1.4 s; VLM call at 512 px ~0.9 s (fast model) to
~2 s (flash, 3 images). The gate blocks the reply, so the added time is
exactly the call latency on triggered chunks.

- heartbeat every 5 with cooldown 2.5 s: worst case ~1 checkpoint per 5 chunks,
  +0.9 s/8.4 s (~11 % wall time); anomaly-triggered bursts can be every 2.5 s.
- make a 30-50 chunk run's added time explicit in the log (`sync_gate`
  events carry `latency_ms`); measure p50/p95 on the station before enabling
  corrections.
- hard budget: expose `--gate-timeout` (default 1.8-2.0 s), return `error` on
  timeout and continue; never let the client wait 12 s.
- if the client's request timeout turns out to be below ~2 s, use the fast
  model, 2 images, `max_tokens` 100, and heartbeat every 6-8 chunks.

## 10. Failure modes

- vision outage / timeout / bad JSON -> `error` -> pass-through (keep the last
  override until its hold expires); the run continues open-loop, budgets still
  apply.
- repeated false `ok` while a problem persists -> the next trigger catches it;
  surface in metrics (corrections sent vs. operator-observed problems).
- false `done` -> worst failure for scoring; hence the interlocks and the
  second confirmation. Add a "gate done was blocked" event (already present as
  `gate_done_blocked`).
- `reset_history` spam -> throttle; each reset discards Wall-X's context and
  can itself destabilize the run.
- CV false `covered_done` while the gate errors -> do not promote CV to "done"
  on gate error (gap G4); keep it a candidate that needs a second source.
- gate misconfiguration (plan uses `cv_done`/`use_start_reference` but
  `--sync-gate` not passed) -> validate at startup and warn loudly (gap G15).
- stale start reference after a loop-back -> the ball may have moved; refresh
  the reference at each attempt/step entry when the day's layout changed (G13).

## 11. Integration map (as built in the working tree)

| piece | file | notes |
|---|---|---|
| gate judge + director + prompts | `demos/cups/verifier.py` | `SyncGateJudge.inspect`, `GateDecision`, `InstructionDirector.suggest`; prompts hardcode CyberMagic (G10) |
| fast CV sentinel | `demos/cups/cv_tracker.py` | `CyberMagicCV.update`: dx/dy, lift, ball ratio, aligned, covered; HSV thresholds need labels |
| stage supervisor | `demos/cups/supervisor.py` | `_update_cv`, `_check_cv_done`, `_check_state_lost`, `_check_idle_reset`, `_maybe_sync_gate`, `_gate_trigger`, `_gate_telemetry`, `_maybe_direct` |
| runner flags | `demos/cups/run.py` | `--sync-gate`, `--gate-model`, `--gate-every`, `--gate-cooldown`, `--director-model`, `--director-interval` |
| plan fields | `demos/cups/steps.py` | `state_done`, `state_lost`, `idle_reset_seconds`, `use_start_reference`, `adaptive_director`, `cv_align_instruction`, `cv_done` |
| events | recorder | `sync_gate`, `gate_done_blocked`, `gate_lost_loop_back`, `cv_track`, `cv_aligned_trigger`, `state_lost_loop_back`, `idle_reset_history`, `director_update` |

No relay change is needed: `Harness.serve_request` calls `agent.decide` in
`asyncio.to_thread`, so the blocking gate call delays one reply and not the
relay's event loop.

## 12. Tests and evaluation

Already present: two supervisor gate tests with a fake gate (fast path, hold,
`reset_history`, done interlock). Missing (gap G16):

- `SyncGateJudge` parsing: valid statuses, unknown status -> ok, severity
  normalization, `hold_chunks` clamp, invalid JSON -> error, HTTP error ->
  error, timeout -> error;
- `InstructionDirector` parsing and length caps;
- `CyberMagicCV` on synthetic frames: red cup blob, yellow ball blob, aligned,
  covered, ball hidden by arm (must not be covered without ball-area drop);
- trigger matrix: left-arm sentinel, drift, aligned milestone, idle, hold
  expired, periodic cadence, cooldown, missing-state safety;
- done/lost interlocks: gate done blocked by `min_seconds`, gripper band,
  missing CV, previous-skipped, single confirmation;
- run.py: flags build the gate/director, startup validation for plan/gate
  combinations;
- replay: run the gate over the labeled frames in `.cache/cybermagic/debug/`
  and the 24-frame set described in `demos/cups/README.md`; report
  precision/recall per code, latency, and cost.

## 13. Rollout

1. **Shadow**: add `--gate-shadow` (checks run, nothing is applied; log
   verdicts, latency, trigger rate). Run 3 trials; compare verdicts with what
   the operator sees; calibrate sentinel thresholds from the same logs.
2. **Soft only**: apply soft corrections on the cover stage, 3 trials; watch
   release behavior and seam jitter (`demos/pipeline/jitter.py`).
3. **Hard + reset_history**, then L2/L3 escalation; 5 trials per condition.
4. A/B against the current setup (async verifier + Best-of-N) with the same
   scene marks: success rate, corrections/run, false-positive rate, added wall
   time, and seam metrics.

Metrics to report per condition: operator-verified success (not just the gate
`done`), corrections/run, escalations, resets, aborts, gate calls/run,
added latency p50/p95, requests/run, `boundary_p50/p95` and `reversals` from
`jitter.py`, and the share of seams that follow a correction.

## 14. Known gaps (priority order)

| # | gap | where | change |
|---|---|---|---|
| G1 | gate timeout 12 s, not configurable | `verifier.SyncGateJudge` | expose `--gate-timeout`, default 1.8-2.0 s; timeout -> error -> pass |
| G2 | slow default gate model; gate inherits `--verify-cameras` default front only; 220 tokens | `run.py`, `verifier.py` | default flash-lite; for CyberMagic pass `front,right_wrist` (or default the gate cameras to it); start image only for `use_start_reference`; `max_tokens` 100-120 |
| G3 | cover `done` has no CV/state interlock (single VLM call can finish the run) | `_maybe_sync_gate` done path | require CV `covered_done` + released gripper, and a second gate `done` confirmation |
| G4 | gate error + `cv_done` promotes CV to step completion | `_maybe_sync_gate` error path | on gate error return `pass` (keep CV as candidate), never auto-advance |
| G5 | left-arm sentinel absolute thresholds hardcoded | `_gate_trigger` | move to plan `guard` block; calibrate; prefer relative motion |
| G6 | VLM free-text override accepted unvalidated | `verifier.GateDecision`, supervisor | templates by (stage, code, level) + validator; model text only as fallback |
| G7 | `hold_chunks` chosen by the VLM | `verifier.inspect` | fix by severity, 1-2 soft / 2-3 hard; re-check after hold |
| G8 | `reset_history` on every hard | `_maybe_sync_gate` | throttle: first hard per issue + minimum interval |
| G9 | no shadow mode | `run.py` | `--gate-shadow`: run checks, log, apply nothing |
| G10 | prompt hardcodes CyberMagic, not plan-driven | `verifier.SYNC_GATE_SYSTEM_PROMPT` | build from `plan.goal/context` + step `question` + `guard.constraints` |
| G11 | async director contradicts the stern-correction policy and is unused when the gate is on | `_maybe_direct`, `DIRECTOR_SYSTEM_PROMPT` | remove or restrict to gate-off fallback; one correction voice |
| G12 | trigger thresholds / cadence in the supervisor | `_gate_trigger`, `_decide` | plan `guard` block (thresholds, heartbeat, cooldown) |
| G13 | start reference not refreshed after loop-back/retry | `_start_images` | refresh per attempt when the ball may have moved |
| G14 | missing triggers: ball picked, cup flipped, chunk-seam/instruction churn | `_gate_trigger` | add CV/state and seam checks |
| G15 | no startup validation of plan/gate combination | `run.py` | warn/error when plan needs the gate but it is off, or CV fields are used without CV |
| G16 | no tests for the new gate/CV/director | `test_cups.py` | the list in section 12 |
| G17 | gate observability: no model, images, prompt hash, percentile latency | `sync_gate` event | add fields; aggregate per run |
| G18 | one model tier for all checks | `run.py` | optional two-tier: lite for ok/soft, stronger second opinion before hard/reset |
| G19 | intervention always one chunk late | relay `forward` | optional numeric pre-screen of the reply (left-arm rows, gripper opening) and one re-ask before forwarding |
| G20 | docs still describe async checks and Best-of-N | `demos/cups/README.md`, `TWO_STAGE_TRIAL.md` | update after the design is accepted |

## 15. Open questions

- Actual gate latency on the station with the chosen model and 2-3 images;
  does the client tolerate +2 s on ~20 % of chunks?
- Does the VLA respond better to `STOP. Do NOT ...` (negative) or to a restated
  positive micro-action? Run 3 trials per wording on the same scene marks.
- Does `reset_history` after a handover actually recover, or does it lose the
  step's progress? A/B with the shadow logs.
- Which CV thresholds (aligned 0.065, covered ball ratio 0.12, aspect 1.35)
  match the real frames; the debug frames can label them offline.
- Ball/cup position repeatability between trials (tape marks, start photo);
  without it a correction's effect on success cannot be separated from scene
  variance.
- Is the Chinese-wording plan (`cybermagic_two_stage_zh.json`) an experiment
  worth its own guard language, or should the guard stay English?

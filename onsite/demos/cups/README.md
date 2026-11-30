# Cup pyramid tools

Wall-X is the only thing that moves the arms. Nothing here sends arm positions or
gripper values. These tools only choose the instruction text, which Wall-X reply is
forwarded, what the model sees, and when a step counts as done.

Status: tested offline with fake Wall-X and fake vision servers (`python -m unittest
demos.cups.test_cups`). Nothing has run on the station. All numbers below marked
"placeholder" must be measured on site.

## What is on by default and what is not

| Piece | Default | Where |
|---|---|---|
| Relay keeps the robot connection open on Wall-X or agent errors | ON (`--legacy-close` to undo) | `demos/harness.py` |
| Timeouts 20 s first call, 8 s later (placeholders, `--first-timeout`, `--request-timeout`) | ON | `demos/harness.py` |
| Warm-up request at startup | off (`--prewarm`) | `demos/harness.py` |
| A planner that raises from `decide` still ends the session | ON (`agent_error_closes`); the cups runner opts out | `demos/harness.py` |
| Stage supervisor with strict done check | ON when you start `demos.cups.run` | `supervisor.py`, `steps.py` |
| Vision check (yes / no / unsure) | ON if `AGENT_CHAT_URL` and `AGENT_MODEL` are set | `verifier.py` |
| Gray out non-target cups | off (`--gray-out`), needs organizer OK | `grayout.py` |
| Best-of-N reply selection | off (`--best-of-n N --calibration cal.json`), needs organizer OK | `bestofn.py`, `calibrate.py` |
| Recorder with step events and edited frames | off (`--record-dir`) | `demos/pipeline/recorder.py` |

## Run

```bash
export WALLX_ENDPOINT=...            # local on-site endpoint, or the cloud URL
export AGENT_CHAT_URL=... AGENT_MODEL=... AGENT_API_KEY=...   # vision check; env vars only
python -m demos.cups.run --steps plan.json --host 0.0.0.0 --port 8002 --record-dir trials
```

Without the `AGENT_*` variables nothing advances by vision. Each step then uses its
time budget and the next starts, so the run still finishes in bounded time.

## The step plan

`steps.py` holds a PLACEHOLDER default (pick left cup, place beside, pick third,
place on top). `plans/one_cup.json` is the one-cup test plan used on the station. Copy
one to JSON and edit on site. Per step: `instructions` (one phrasing per attempt),
`question` (what "done" looks like, answered yes or no), `budget_seconds` (wall clock
per attempt, placeholder 30), `min_seconds` (a "yes" counts only after this long,
default 4), `requires_previous_done` (cannot finish by vision if the step before was
skipped), `max_retries`, `confirmations` (default 2), `budget_requests` (optional cap,
0 = none) and `keep` / `target` / `arm` (only used by gray-out and best-of-N). Order the
steps so the easiest scored ones come first.

Behavior to know:

- Advance only after 2 consecutive "yes". "unsure" never counts and by default also
  resets the streak (`--unsure-keeps-streak` to change).
- The vision check runs in the background and never delays a request: one at a time,
  at least `--verify-interval` seconds apart (default 2), front camera only by default
  (`--verify-cameras front,left_wrist,right_wrist`). `--sync-verify` runs it inline.
- A step can carry a fallback (`precondition_question`, `precondition_goto`,
  `precondition_fails`, `precondition_every`, `max_loops`): every few checks the vision
  check asks that question (for example "is the red cup still held?") instead, and
  `precondition_fails` "no" answers in a row send the run back to the earlier step, at
  most `max_loops` times. Found on the station: a later step otherwise runs on after the
  cup was dropped, and "keep holding the cup, move it above the ball" with nothing in the
  gripper sent the arm to the tennis ball.
- Out of time: next phrasing. Out of retries: the step is skipped and the next one
  starts. Prefer ONE fixed phrasing per step: Wall-X keeps a server-side history of the
  last requests, so rotating wording mid-run may confuse it.
- Progress is saved to `runs/cups_progress.json`, keyed by the goal text, and resumed
  after a reconnect only if its last request was under `--resume-window` seconds ago
  (default 180) and the client did not mark the session as a fresh run (see below).
  Use `--reset-progress` to forget it.
- After the last step, `--final-mode error` (default) answers every request with an
  error reply (`task_complete`) and asks Wall-X for nothing; the harness never sends its
  own arm values. MEASURED on the robot client: it retries the request 3 times, then
  runs a safe stop of the arms and the WebUI shows a "model inference failed" /
  communication error popup. So the arms stop, but the run ends with that popup. It is
  not known whether the popup affects scoring. `--final-mode instruction` instead keeps
  sending `--final-instruction` to Wall-X and avoids the popup, but Wall-X may keep
  moving (not measured: an earlier note here that "Stay still" moves the arm was a guess
  from one run and is NOT established).
- A rerun starts at step one: the robot client sends `reset_history: true` on the first
  request of every evaluation run, and the supervisor treats that as a fresh run.
  Progress is resumed only for a session that does not say it is fresh (a reconnect)
  inside `--resume-window`. (Before this, reruns inside the window inherited the previous
  run's progress and could start on the put-down step.)

## Findings from the CyberMagic runs (2026-11-22, tennis ball)

- CORRECTION (2026-11-22): an earlier version of this note said the cup was upright and that
  Wall-X flipped it by handover. That was WRONG. The cup was upside down all along (flat base on
  top, rim on the table); I misread the frames, and the vision model also called it "upright"
  several times, so do not trust either for cup ORIENTATION at the 512 px the check sends. Our
  questions deliberately do not depend on orientation.
- In the direct run Wall-X grabbed the cup with the right gripper, handed it to the left gripper,
  carried it to the ball and dropped it tipped over beside the ball. WHY it switched hands is
  unknown. One guess is that the ball was on the left side of the table, nearer the left arm.
  Untested ideas: put the ball nearer the right arm, and the "Use only the right gripper. Keep
  the left arm still." wording that the plan now uses.
- The supervisor run had NO extra pausing (1.40 s per request, relay about 70 ms, same as
  the direct run). The hesitation was Wall-X hovering when the instruction did not match
  the scene. The cover check was running (about 25 answers, all correctly "no").
- The grasp step was marked done on two "yes" answers about 3 s apart while the cup had
  already been released. Now it needs 3 in a row, and `align` falls back to `grasp` when
  the cup is no longer held.

## Findings from the first real runs (2026-11-22, local Wall-X, one red cup)

Measured on the station, one cup, so treat as first evidence, not as rules.

- **Cycle time is about 1.4 s per request, not 65 ms.** Wall-X answers in about 65 ms,
  but the client runs a "sync C++ dispatcher" that executes the whole 32-row chunk
  before it asks again. A vision check inline adds about 0.9 s on top.
- **Wording matters a lot.** "Pick up the red cup." only hovered. "Gently pick up the
  red cup with the right/left gripper and hold it above the table." made the right
  gripper grasp the cup in both cases. Case 2 (said "left", the RIGHT gripper moved) was
  a real pick and hold for about 35 s. Case 1 tipped the cup. So the arm word did not
  decide the arm (probably the cup's position did), and one run each says little about
  quality: Wall-X varies a lot between runs.
- **Wall-X warns on every request** (`input_warnings`): `rtc_disabled_in_closed_loop`,
  recommending RTC to prevent chunk-boundary jerk and servo lag. The client config
  accepts `async_params.algorithm: "rtc"` with `execute_horizon`, `max_inference_delay`
  and `initial_delay_estimate` (see the client package), and the API Tutorial describes
  6 frames per cycle with `inference_delay` up to 4. The parameter values in
  `local_cups_control_cup_rtc_unconfirmed.json` are UNCONFIRMED: ask an organizer or FAE
  before running it. Do not inject RTC fields from the relay: the prefix depends on how
  many rows the client executed, and here it executes all of them.
- **Request extras the client sends:** `use_history: true`, `reset_history: true` on the
  first request, `policy_mode: "pi05"`; replies carry `history` (server-side, L=4) and
  `grip_check`. The recorder logs these (`request_extras`, `reply_extras`).
- **Vision check on real frames** (16 hand-labelled frames, 7 "held and lifted", 9 not,
  front camera only): `google/gemini-2.5-flash-lite` 16/16 with no false yes and no
  false no, 0.9 s median. Others: `claude-haiku-5.5` 11/16 (5 unsure),
  `gemini-3.1-flash-lite` 11/16 (5 false no), `gemini-3.5-flash-lite` 11/16,
  `gemini-3.7-flash` 12/16, `claude-sonnet-5.5` 13/16; none had a false yes. Small
  sample, my labels: recheck with more frames.
- **CyberMagic runs with a tennis ball (2026-11-22):** the cup was not always on the right
  side as the wording says (in the supervisor run it was top centre with the ball below it),
  and in that run the right arm went for the tennis ball. The scene should match the wording.
  The front camera is NOT mirrored here: the right arm appears on the image right (the docs
  say otherwise), and the verifier prompt no longer claims a mirror. (An earlier version of this
  bullet wrongly said the cup was upright; it was inverted. See the correction above.)
- **Vision check on 24 real frames of those runs** (5 cup held, 19 not: ball held, nothing
  held, or cup standing; my labels): the old question (front only, "inverted cup, rim off
  the table") gave one false yes with `gemini-2.5-flash-lite` (it called a held ball a
  cup, and that wrongly finished the grasp step). With a stricter question ("RED CUP, not
  the ball") and the front plus right_wrist cameras, `gemini-2.5-flash-lite` scored 24/24
  with no false yes at 0.87 s median; the others scored 23/24 or lower. Use
  `--verify-cameras front,right_wrist` for CyberMagic.

- **Immediate stop on a rerun (about 1 s after Start) looks like a case-timeout problem,
  not an endpoint problem.** In 4 hours of client log (46 starts, including teammates'
  direct-to-Wall-X tasks) every immediate stop followed a run that had ended at about
  60 s, which was the case `timeout`, so the WebUI ended it. The next starts of that
  same task were then stopped 0.4 to 1.2 s after Start (before any reply reached the
  relay), until a DIFFERENT task had been run. Runs the operator stopped by hand were
  followed by normal starts. This is a hypothesis from the logs. Workaround: give task
  cases a long `timeout` (ours are 600 s) so only the operator ends a run. If it
  happens anyway, reselect the task or run another task first (untested which of
  these resets it).

## When Wall-X fails

The relay never answers with its own arm values. After a timeout or drop it discards
that connection and retries on a fresh one. If every retry fails the robot gets
`{"error": {"code": "upstream_unavailable", ...}}` and the socket stays open. How the
robot client reacts to that error reply is UNTESTED: check it with the arms clear.
The older harness answered with a "hold" chunk built from the robot's own state; that
is NOT ported, because it would be our own positions.

## Gray-out (organizer approval needed: it edits the model input)

Front camera only. Red blobs (HSV) bigger than 300 px are cups. The step's `keep`
selector (`leftmost:1`, `rightmost:2`, `bottommost:2`, `nearest_right_arm`, `all`,
`none`, see `selectors.py`) says which stay red; the rest are dilated 3 px and replaced
by their gray value, then re-encoded as JPEG quality 90. The recorder saves both
`NNNN_front.jpg` (sent) and `NNNN_front_original.jpg`.

Measured on this station: the robot's right arm enters the front image from the image
RIGHT (the organizer docs say mirrored; the frames disagree), so `nearest_right_arm`
means rightmost. Known weak spot: a held cup that overlaps another cup merges into one
blob. The gray-out only finds RED blobs, so it cannot hide the tennis ball.

## Best-of-N (organizer approval needed: more requests, one reply forwarded unchanged)

Needs a calibration (pixel to table): `python -m demos.cups.calibrate --help`. The relay
sends the same request on N connections (N up to 4) and forwards, byte for byte, the
reply whose last row ends closest to the target (the centroid of the kept cups, mapped
through the calibration). If every extra connection fails the primary reply is used;
if all fail, the error reply above.

Cautions: the repo notes say the service allows about 4 connections and 2 requests in
flight, so N above 2 may serialize and cost latency. RTC continuation state may live
per connection, so a reply from another connection can force a re-anchor; the recorder
logs which connection was chosen and the RTC status so this can be checked.

## Compare settings

```bash
python -m demos.pipeline.steps_report trials/
```

Per flag setting and step: runs, done, skipped, never reached, requests when done and
the vision answers. "Done" means the vision check said yes twice, so spot check a few
runs by eye.

## Station setup notes

- Upload `demos/cups` and `demos/pipeline` with the rest of `demos/` (the quickstart's
  `scp` lines only copy specific files).
- Gray-out and best-of-N need Pillow in the Python that runs the relay. It is unknown
  whether the container's Python has it; `demos.cups.run` says so at startup if not.

## Synchronous guard (design)

A design for replacing async vision checks and Best-of-N with a synchronous
chunk-boundary gate: pass through by default, and only when a check finds a
behavior problem send a firm, templated correction as the next instruction.
See [SYNC_GUARD_DESIGN.md](SYNC_GUARD_DESIGN.md).

# Pick and choose: what is on branch `galanafai/dev`

Written for teammates who want to take parts of this branch into their own work. Nothing here
is merged into `main`. Take only what helps.

Branch: `origin/galanafai/dev`. Main merges into it cleanly (tested with a throwaway merge, nothing
committed). All parts are tested offline (132 tests, `pip install pillow` needed). Where a part has
run on the real station, that is said below. Nothing here is an organizer-approved scoring claim.

```bash
git fetch origin galanafai/dev
git log --oneline origin/main..origin/galanafai/dev        # every commit on the branch
git diff --stat origin/main...origin/galanafai/dev         # every file it touches
```

## How to take a piece

- **Whole folders that do not overlap with your code** (no conflicts possible):
  `git checkout origin/galanafai/dev -- demos/cups demos/pipeline`
- **One commit:** `git cherry-pick <hash>` (hashes below).
- **The relay change touches `demos/harness.py`**, which other work also edits. Read it first:
  `git diff origin/main origin/galanafai/dev -- demos/harness.py`
  and prefer `cherry-pick` or a normal merge over copying the file over yours.
- Run the tests after taking anything:
  `python -m unittest demos.test_harness demos.test_relay_keepopen demos.cups.test_cups demos.pipeline.test_pipeline demos.pipeline.test_steps_report`

## The pieces

| # | Piece | Files | Commits | Station status | Takes with it |
|---|---|---|---|---|---|
| 1 | **Relay stays up**: keeps the robot connection open when Wall-X, a bad request or a hook fails; discards the upstream connection after a timeout and retries on a fresh one; 20 s first call / 8 s later; optional warm-up; a cached handshake if Wall-X is down at session start | `demos/harness.py`, `demos/test_relay_keepopen.py` | `ddf0920` (plus small hook edits in `2330b75`, `8539be1`) | Run on the real robot client. A planner that raises from `decide` still ends the session (SnapFit relies on it). | Nothing else |
| 2 | **Vision check that never raises**: yes / no / unsure from any OpenAI-compatible model, User-Agent and `max_tokens` set (Groq), downscaling, tolerant JSON | `demos/cups/verifier.py`, `imaging.py` | `a1d200b`, `1dcb561` | Run live through OpenRouter. On 24 real frames, `gemini-2.5-flash-lite` with front + right wrist cameras scored 24/24 (see `demos/cups/README.md`) | `imaging.py` imports `jpeg_bytes` from `demos/pipeline/recorder.py` |
| 3 | **Stage supervisor**: fixed steps, advance on N consecutive yes, wall-clock budgets, retry then skip, background vision check, minimum time before a yes counts, fallback to an earlier step when the cup is lost, fresh start on a client rerun | `demos/cups/supervisor.py`, `steps.py`, `run.py`, `plans/*.json` | `682ea8b`, `2330b75`, `839e6ac`, `658e0ac` | Run on the station (one-cup and CyberMagic plans). The CyberMagic align / lower questions are not checked on real frames yet | Pieces 1 and 2 |
| 4 | **Recorder and analysis**: one folder per session with state, Wall-X actions, events, three camera frames, request/reply diagnostics; behavior-card and per-step reports | `demos/pipeline/*` | `3ee1b54`, `b451a43` | Used on the station for every run; the analysis scripts were used to read them | Off unless you pass `--record-dir` |
| 5 | **Gray out non-target red cups** (front camera) | `demos/cups/grayout.py`, `selectors.py`, `relay_hooks.py` | `6b05c97`, `8539be1` | **Never run on the robot.** Edits the model input: ask the organizers first. Cannot hide a tennis ball (red only) | Off by default (`--gray-out`) |
| 6 | **Best-of-N reply selection** + camera calibration | `demos/cups/bestofn.py`, `calibrate.py` | `8539be1` | **Never run on the robot.** Sends several requests per step: ask the organizers first | Off by default (`--best-of-n`) |
| 7 | **CyberMagic plan** (grasp, align, lower) and **one-cup plan** | `demos/cups/plans/` | `e1819d9`, `ee9000d`, `658e0ac` | Run; see the findings | Piece 3 |
| 8 | **Findings from real runs** (the most reusable part) | `demos/cups/README.md` | several | Measured | Nothing |

## Findings worth reading even if you take no code

All from `demos/cups/README.md`, measured on this station on 2026-11-22:

- The client cycle is about **1.4 s per request**. Wall-X answers in 65 ms; the client then executes the
  whole 32-row chunk before asking again.
- **A rerun is stopped about 1 s after Start** when the previous run ended by the case timeout. Case
  timeouts of 600 s avoid it. Hypothesis from the client log, not proven.
- The client sends `reset_history: true` on the first request of every run, which is a reliable "new run" signal.
- Wording matters a lot ("Gently ... hold it just above the table" grasped; "Pick up the red cup." only hovered).
  The arm named in the wording is not reliably obeyed.
- The front camera is **not** mirrored here: the right arm appears on the image right (docs say otherwise).
- When the relay answers with an error, the client retries 3 times, safe-stops the arms and the WebUI
  shows a "model inference failed" popup.
- Wall-X warns on every request that RTC is off. The client config accepts `async_params.algorithm: "rtc"`;
  the parameters are unconfirmed, so ask an organizer before trying it.

## What is not in the repo

API keys and the robot password (env vars and a private file on the robot only), the recordings, and the
station deployment files. How the station was set up, in short: our files live in `/home/xr/cups_service`
on the robot host and `/tmp/cups_service` in the `x2robot-agent-service` container, with relays on ports
8010 (one-cup supervisor), 8011 (direct baseline) and 8012 (CyberMagic supervisor). Each port has its own
WebUI task file in `/home/xr/diversity/`. Do not reuse ports other people are on.

## Known weak spots

- The scene should match the wording exactly (cup upside down and on the right, ball near the
  centre). Wall-X took the cup across to the left arm once for unknown reasons, and in one run
  the right arm went for the tennis ball.
- Vision models (and I) misjudged cup ORIENTATION from the 512 px frames: an inverted cup was
  repeatedly called "upright". The plan's questions avoid orientation on purpose.
- Run to run variation is large; one run proves little.
- The supervisor ends with the error reply described above. `--final-mode instruction` avoids the popup
  but Wall-X may keep moving (not measured).

# Pipeline tools (Phase 1 and 2)

Plan: `PHASE_1_2_PLAN.md` at the repository root. These are the first two tools.

| Tool | What it does |
|---|---|
| `recorder.py` | The relay's "wiretap". Writes one folder per WebUI session: robot state, Wall-X action chunk, events and camera frames |
| `analyze.py` | Reads those folders and prints the Phase 1 behavior card: how far and in which direction each command moves each arm, and whether it is reliable |

See also `demos/cups/README.md` for the cup pyramid supervisor, which records step events
and edited frames into the same trial folders (`python -m demos.pipeline.steps_report`).

Status: tested with a fake Wall-X only (`python -m unittest demos.pipeline.test_pipeline`).
Not yet run against the real station. Treat the first real run as a test of the tools.

## Record

Add `--record-dir` to any relay command (passthrough or `schedule_agent`):

```bash
python -m demos.harness --passthrough --host 0.0.0.0 --port 8001 \
  --record-dir trials --record-tag "noise-floor"
```

- `--record-tag` labels the condition (for example `target-left`). Trials with the
  same command and the same tag are treated as repeats of one probe.
- `--record-no-frames` skips the camera JPEGs and keeps only small logs.
- Folder layout: `trials/<date>/<time>-<command>/` with `meta.json`,
  `events.jsonl`, `state.jsonl`, `actions.jsonl`, `frames/`.
- Raw frames are ignored by git. Never put request headers or keys in these folders.
  The recorder never receives them, and a test checks that.

On the station the relay runs inside the `x2robot-agent-service` container (see
`ONSITE_QUICKSTART.md`). Two extra steps:

1. Upload the `pipeline` folder with the rest of the code:
   `scp -r demos/pipeline <user>@<ROBOT_IP>:/home/xr/snapfit_service/demos/`
   (the `docker cp` step then copies it into the container with everything else).
2. Write to a folder inside the container, then copy it out afterward:
   `--record-dir /tmp/snapfit_service/trials` and
   `docker cp x2robot-agent-service:/tmp/snapfit_service/trials ./trials`.
   Files under `/tmp` can be lost if the container is recreated, so copy them out
   after each session.

These station commands follow the quickstart but have not been run.

## Run Phase 1

1. One command per WebUI session. Stop each session after about 3 requests
   (stop in WebUI first, then Ctrl+C on the relay if needed).
2. Repeat each command at least 3 times (5 for the noise floor). Reset to the
   station's Home pose between runs.
3. Analyze:

```bash
python -m demos.pipeline.analyze trials/ --row 5 --row 30 --csv card.csv
```

Reading the output:

- `row N`: where Wall-X asked the arm to go at row N, minus the current state (mm).
- `executed`: how far the robot really moved between the first and second request,
  from its own state. Needs at least two requests per session.
- `spread_mm`: how much repeats differ. `snr` = mean length divided by spread.
  `consistency` = average cosine between repeats (1 means the same direction).
- `reliable (check physically)`: needs 3+ repeats, `snr` of at least 2 and
  `consistency` of at least 0.8 (change with `--min-snr` and `--min-cos`). The plan
  also asks for a ruler or video check, which this tool cannot do.

Directions are in the robot base frame. The front camera is mirrored, so do not
read image left and right as the robot's.

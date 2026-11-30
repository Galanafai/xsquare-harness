# Project demos

- `demo_3_cybermagic/` contains the one-cup lift/reveal diagnostic task,
  initial scene setup, and a trial log template. Start by connecting directly
  to the station VLA; no custom planner is needed.
- `../ONSITE_DAY1_PLAYBOOK.md` is the station-day plan (Chinese): progress summary,
  the first-30-minute access/connect checklist, the decision tree and the fallback
  plans. Run `participant-guide/.venv/bin/python -m demos.onsite_probe` for the
  connectivity pre-flight.
- `demo_2_snapfit_carrot/` contains the Demo 2 task, planner, synthetic views, and offline tests.
  The full MuJoCo simulation runner is `experiments/v11/vla/sim_robot.py`; see
  [Simulation quick start](demo_2_snapfit_carrot/SIMULATION.md).
- `cup_on_tray/` contains the practice task, planner, and offline tests.
- `harness.py` is our copy of the official relay. The upstream example lives in `participant-guide/`.

From the project root, run both sets of tests:

```bash
participant-guide/.venv/bin/python -m unittest -v \
  demos.cup_on_tray.test_cup_agent \
  demos.demo_2_snapfit_carrot.test_snapfit_agent
```

## Demo 2 at the station

1. Import `demo_2_snapfit_carrot/local_snapfit_carrot.json` in the robot system per the participant guide. Confirm the gripper, set up the preassembled Case 2, and confirm the seated button appearance with the test print.
2. Configure `WALLX_ENDPOINT` and `WALLX_HEADERS_FILE` for the assigned WALLX service. For the tested cloud endpoint, the private JSON file should contain an `Authorization` header with a Bearer token. Configure `AGENT_CHAT_URL`, `AGENT_MODEL` and, if required, `AGENT_API_KEY` for a separate vision-capable Chat Completions service.
3. Start the Demo 2 planner from the project root. Replace the example IP with the Mac's address reachable by the robot.

```bash
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.snapfit_agent \
  --host <ROBOT_IP> --port 8001
```

4. In WebUI, select Case 2 and point the model address to `ws://<mac-ip>:8001`. Keep the benchmark instruction text unchanged for this planner. Verify cameras and the stop control before execution.

The planner replans on each request. After a press request, it ends the relay on the next observation and asks the operator to verify the outcome in WebUI. Ending the relay does not stop hardware. Offline tests mock vision labels and WALLX replies. The visual rule and physical fit still need station validation. Case 1 can be used with the fixed-instruction baseline.

For the station execution-mode decision (relay-only vs a custom model-protocol
executor), see
[Station executor decision](demo_2_snapfit_carrot/STATION_EXECUTOR_DECISION.md).

## Case 1 with the team-printed v21 white parts

See [Station runbook](demo_2_snapfit_carrot/STATION_RUNBOOK.md) for the full
pre-flight, failure playbook and measured latencies, and the
[30-minute station checklist](demo_2_snapfit_carrot/STATION_30MIN.md) for the
one-page version to take to the bench. Short version:

Case 1 is a five-stage open-loop schedule, so it needs no vision service and no
`AGENT_CHAT_URL`. The planner ignores the incoming goal text and advances the
stage table by per-session request count, which keeps it working even if the
station sends the official handle/slider/shell wording.

```bash
# Inspect the 55-request timeline offline (no network, no robot).
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 --dry-run

# Serve the relay for the station WebUI.
participant-guide/.venv/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent \
  --case 1 --parts v21 --host <ROBOT_IP> --port 8001
```

Stages: `core_push` 15 → `pin` 10 → `ab_seat` 15 → `fold` 8 → `place` 7
requests (55 total, about 440 s at the sustained 8 s per request measured on
the real endpoint). The order is the v19-v21 white table-push design from
`design/v21_straight_main_slot/PRINT_AND_ASSEMBLY_GUIDE.txt`: push C into B's
straight slot while B is held, insert D, then seat B on A's Ø12 shaft and fold.

The parts are one white filament with hand-drawn black marks (dot/triangle on
the wide faces, one/two lines on the narrow sides, a fixed arrow per part).
`--parts v21` (default) uses the design's "dot face up, arrow forward" wording;
`--parts v21plain` is the shape-only fallback for unmarked parts.

At the end of the schedule the relay closes with code 1011 and asks the
operator to confirm the result in WebUI.

## Cup practice

```bash
participant-guide/.venv/bin/python -m demos.cup_on_tray.cup_agent
```

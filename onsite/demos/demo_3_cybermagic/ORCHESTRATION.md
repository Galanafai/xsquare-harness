# CyberMagic: operator-gated stages

This relay sends one fixed English sub-instruction per stage and never edits
VLA actions. `--stage full` advances grasp -> align -> lower in one evaluation
only after visual confirmation; individual stage modes remain available.
It records original
observations, the actual outbound request, all three JPEG views, the complete
VLA reply, timestamps, and vision decisions. These are model target actions,
not measured execution trajectories; actual current states come from the next
observation. No visual or robot success has yet been validated on hardware.

## Files

- `orchestrator.py`: stage relay, operator gates, recording, optional vision judge.
- `local_cybermagic_staged.json`: distinct WebUI task using relay port **8003**.
- `local_cybermagic_full.json`: full-flow task, starting with the cup on the table.
- `agent_config.example.json`: credential-free OpenRouter configuration template.
- `test_orchestrator.py`: offline gates and mock-protocol tests.

The old task files and port 8002 schedules remain separate.

## Isolated station deployment

- Branch: `codex/cybermagic-orchestration`.
- Server source: `/home/xr/cybermagic_andrew/src/`.
- Runtime source inside the existing Python environment container:
  `/tmp/cybermagic_andrew/src/`. No existing application source is replaced.
- Private configuration: `/tmp/cybermagic_andrew/private/agent.json`.
- Records: `/tmp/cybermagic_andrew/runs/`.
- Service log: `/tmp/cybermagic_andrew/service_en.log`.
- WebUI task: `cybermagic_andrew_full_en`, Case 1.
- Model configuration name: `cybermagic_andrew_full_wallx`.
- WebUI model address: `ws://127.0.0.1:8003`.

The deployed service starts with `--stage full --vision --vision-every 5`. It does not start
the robot evaluation. Select only the new task when changing UI settings.
Source and private configuration have separate directories; never commit the
private configuration or deployment archive. Existing task files were checked
for name conflicts and unchanged content when the new task was installed.

View the log from a robot SSH terminal:

```bash
docker exec x2robot-agent-service tail -f /tmp/cybermagic_andrew/service_en.log
```

After one inference session, stop in WebUI and restart this isolated service
before another trial. Do not restart the entire container or other services.

## Scene and operator gates

### Full-flow test (recommended)

Start from the initial robot pose with the cup resting upside down on the
right and one fruit on the table. Import `local_cybermagic_full.json`, select
`cybermagic_andrew_full_en`, Case 1, and verify port 8003 in WebUI. Use fruit,
not a substituted paper ball, since the current instructions and judge name fruit.

```bash
docker exec -it -w /tmp/cybermagic_andrew/src x2robot-agent-service /opt/xr/py_env/bin/python -m demos.demo_3_cybermagic.orchestrator --stage full --confirm-stopped --vision --vision-every 5 --agent-config /tmp/cybermagic_andrew/private/agent.json --record-dir /tmp/cybermagic_andrew/runs
```

One evaluation continuously grasps the cup, aligns it above the fruit, lowers
it, and releases. Intermediate COMPLETE labels log `stage_transition` and do
not close the connection. Each next stage is checked immediately on the current
observation before its first action; this can add an extra Gemini call at the
boundary. Periodic checks then occur every five requests within that stage.
Only final COMPLETE closes normally and logs `task_complete`. Uncertainty,
vision failure, and per-stage budget exhaustion end new requests as non-success.
No automatic recovery or blind stage advancement is performed.

The judge receives historical verified-alignment images during lowering,
clearly labeled as historical evidence in addition to the current views.
These reference images are not sent to WALLX. They help check coverage but do
not replace actual observations or guarantee physical success. The JSON time
budget is 480 seconds, and each stage has a separate 30-request maximum.

Stop in WebUI on final completion or abnormal motion. Do not stop/restart
between stages in full mode. The one-session latch still requires restarting
this isolated service before another evaluation.

### Individual-stage diagnostic modes

Use one inverted red cup on the right and one fruit at the center. With motion
stopped, confirm the cup fits over the fruit without pressing. The right
gripper manipulates the cup. "Gently" is a language instruction, not force control.

For the isolated `grasp` test, put only the inverted empty red cup on the table;
fruit is not required. Closed grippers at home are a valid starting state.
Add fruit only for alignment/lowering. The judge applies stage-specific scope,
so later-stage requirements must not reject a valid single-cup grasp test.

| Stage | Fixed instruction goal | Human confirmation before the next stage |
|---|---|---|
| `grasp` | Pick up the inverted cup and hold it just above the table | Cup is held securely, opening down |
| `align` | Move the held cup above the fruit, without lowering or releasing | Cup opening is centered with clearance |
| `lower` | Lower around the fruit and release when the rim rests on the table | Fruit covered, cup stable, gripper released |

Before switching stages, stop the evaluation in WebUI, inspect the scene, stop
the relay, then explicitly restart with the next `--stage`. No in-motion
"Next" button or controller-level pause is implemented. `--confirm-stopped`
is an operator acknowledgement, not an automatic robot-state check.

First verify with station staff whether stopping/starting an evaluation
preserves the held cup and robot pose. If a new evaluation resets or opens the
gripper, use only `grasp` for now; do not try separate `align`/`lower` sessions
until a supported pause/resume mechanism is available.

## Run manually

From the repository root in a prepared Python environment:

```bash
python -m demos.demo_3_cybermagic.orchestrator --stage grasp --dry-run
python -m demos.demo_3_cybermagic.orchestrator --stage grasp --confirm-stopped --record-dir .cache/cybermagic/runs
```

In the station container, with source copied to `/tmp/cybermagic_andrew/src`:

```bash
docker exec -it -w /tmp/cybermagic_andrew/src x2robot-agent-service /opt/xr/py_env/bin/python -m demos.demo_3_cybermagic.orchestrator --stage grasp --confirm-stopped --record-dir /tmp/cybermagic_andrew/src/cybermagic_runs
```

The default upstream is the verified local WALLX address
`ws://<ROBOT_IP>:33677`; override it via `--upstream` for another station.
Both the robot client and agent containers use host networking here.

Upload `local_cybermagic_staged.json` as a new task, refresh/reselect
`cybermagic_andrew_staged_en`, Case 1, and verify the effective WebUI model address is
`ws://127.0.0.1:8003`. Start only when the operator is ready. In manual mode,
observe completion and stop in WebUI yourself. The 30-request budget only
ends new requests; it does not detect completion or advance stages.

One invocation permits one motion session. After observing any inference
request, it refuses later sessions until restarted, including after disconnects
or errors. Connection-only WebUI checks do not consume the session.

## Optional Gemini vision judge through OpenRouter

The selected model is `google/gemini-4-carbon`, pinned for repeatable trials
rather than a moving latest alias. OpenRouter's Gemini Pro Latest page points
to this model as of 2026-11-21:
https://openrouter.ai/~google/gemini-pro-latest

Copy the example into an ignored private location, fill in the exact
vision-capable Gemini model ID and API key, and restrict permissions:

```bash
mkdir -p .cache/cybermagic
cp demos/demo_3_cybermagic/agent_config.example.json .cache/cybermagic/agent.json
chmod 600 .cache/cybermagic/agent.json
```

Never place credentials in task JSON, tracked code, logs, or shell arguments.
The task API and vision API have independent authentication.

```bash
python -m demos.demo_3_cybermagic.orchestrator --stage grasp --confirm-stopped --vision --agent-config .cache/cybermagic/agent.json --record-dir .cache/cybermagic/runs
```

Vision mode sends the current three camera views, robot state, stage criteria,
and instruction history to the configured vision service. The judge returns
`ACTIVE`, `COMPLETE`, or `UNCERTAIN`; it does not generate executable actions.
`ACTIVE` forwards the fixed stage instruction to WALLX. `COMPLETE`, uncertainty,
unknown labels, or API failure end new requests and ask the operator to stop
in WebUI. Completion is a visual estimate requiring human confirmation.
There is no silent fallback from failed vision to blind execution.

On COMPLETE the relay records `stage_complete` and closes the WebSocket normally
(1000), rather than reporting a harness fault. This marks only the selected
stage complete, not the full fruit-cover task. WebUI's evaluation result still
depends on the station client. Uncertainty, API failure, and budget exhaustion
record `operator_required` and remain non-success (1011).

The operator confirmed that WebUI Stop preserves the held cup at this station.
After stopping and inspecting, restart the isolated relay with `--stage align`
to position the held inverted cup above a visible fruit. Keep
`--vision --vision-every 5`. Once alignment is confirmed, stop in WebUI again
and explicitly select `--stage lower`. Do not add or move props during motion.

The `vision` and `vision_error` log events include `vision_ms`, measuring the
actual end-to-end judge-call latency. `vision_start` marks its start.

The default judge interval is every five requests: requests 1, 6, 11, and so on.
Use `--vision-every 1` to check every request or `--vision-every N` to change
the interval. Intermediate observations are recorded but not judged. Vision adds network
latency; measure it against the client's timeout before repeated trials.

On 2026-11-21, the operator reported successful grasping with the five-request
interval. The recorded judge returned COMPLETE on observation index 15 (the
16th observation), citing the cup held inverted clear of the table. This
validates one grasp trial only, not alignment, covering, or repeatable success.

The adapter uses the documented OpenRouter Chat Completions interface:
https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion

## Records and tests

Each session gets a private directory containing:

- `NNNN_original.msgpack`: original observation, before instruction replacement.
- `NNNN_{front,left_wrist,right_wrist}.jpg`: actual model camera views.
- `NNNN_request.msgpack`: initial outbound request with the stage instruction.
- `NNNN_response.msgpack`: complete unmodified WALLX reply.
- `events.jsonl`: timing, instruction, judge evidence, and operator-gate events.

If an upstream reconnect occurs, the shared harness may strip stale RTC fields
for its retry; the request recording is the initial attempt, not every retry.
Logs and images may contain private scene data. The local default record
directory is Git-ignored; container `/tmp` records can be lost on recreation.

```bash
python -m unittest demos.demo_3_cybermagic.test_orchestrator
```

**WebUI Stop and the station emergency stop remain the hardware controls.**
Closing a connection, vision declaring success, or exhausting a budget cannot
cancel actions already queued in the robot client.

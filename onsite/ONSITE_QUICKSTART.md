# On-site quick start

Verified station setup: robot server `<ROBOT_IP>`, SSH user `xr`, local
WALLX service `ws://<ROBOT_IP>:33677`. These addresses are station-specific.
Use the WebUI on the supplied station computer.

## Architecture

```text
WebUI / robot client -> our relay + instruction schedule -> local WALLX
          ^                       :8002                    :33677
          |__________________________________________________|
                 returned actions executed by robot client
```

Our code runs inside the existing `x2robot-agent-service` container. Its
Python environment already has the dependencies. Both this container and
`desktop_client-robot_client-1` use host networking, so the client can reach
the relay at `ws://127.0.0.1:8002`. No Mac relay, SSH tunnel, or package
installation is needed for this setup.

## 1. Connect and upload

On your Mac, open a terminal in the repository root:

```bash
ssh <user>@<ROBOT_IP>
```

On the robot server:

```bash
mkdir -p /home/xr/snapfit_service/demos/demo_2_snapfit_carrot
```

In a separate **Mac terminal**, from the repository root:

```bash
scp demos/harness.py <user>@<ROBOT_IP>:/home/xr/snapfit_service/demos/
scp demos/demo_2_snapfit_carrot/{cases.py,schedule_agent.py} <user>@<ROBOT_IP>:/home/xr/snapfit_service/demos/demo_2_snapfit_carrot/
scp demos/demo_2_snapfit_carrot/local_snapfit_carrot.json <user>@<ROBOT_IP>:/home/xr/diversity/
```

Refresh the WebUI task list and select `snapfit_carrot`. The task name uses
underscores because the station rejected the earlier name containing spaces
and hyphens.

## 2. Deploy and check

In the **robot SSH terminal**:

```bash
docker exec x2robot-agent-service mkdir -p /tmp/snapfit_service
docker cp /home/xr/snapfit_service/demos/. x2robot-agent-service:/tmp/snapfit_service/demos/
docker exec -w /tmp/snapfit_service x2robot-agent-service /opt/xr/py_env/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --parts ab_only --dry-run
```

The offline check prints `ab_assemble` and `total 30 requests`; it does not
move the robot. Files under `/tmp` in this container may be lost when the
container is recreated; repeat the copy step if needed.

## 3. Start the A/B assembly service

Stop any current evaluation in WebUI. Stop an older relay with Ctrl+C before
starting its replacement. Then run in the **robot SSH terminal**:

```bash
docker exec -it -w /tmp/snapfit_service -e WALLX_ENDPOINT=ws://<ROBOT_IP>:33677 x2robot-agent-service /opt/xr/py_env/bin/python -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --parts ab_only --host 127.0.0.1 --port 8002 --dump-frame --upstream-retries 4
```

Keep this terminal open. Expect `Harness listening at ws://127.0.0.1:8002`.
This command uses the local WALLX service without the cloud API credentials.

## 4. Run from WebUI

Select `snapfit_carrot`, **Case 1**, and save this model configuration:

| Field | Value |
|---|---|
| `model_address` | `ws://127.0.0.1:8002` |
| `mode_type` | `EndPose` |
| `infer_type` | `sync` |

Keep the remaining imported parameters, including the station's matching
embodiment. Place A and B within reach, with their mating features visible.
Verify camera views, clear the motion area, and confirm the station stop
procedure before clicking Start/Run.

The `ab_only` instruction asks the left gripper to hold B (the long body)
while the right gripper picks up A (the wide plate), aligns A's integral shaft
with B's large hole, and inserts it slowly. It does not manipulate C/D or
fold the assembly. The schedule overrides the original Case 1 instruction;
the imported task description and scoring still describe the full assembly.

For the first trial, observe 2–3 `chunk` log entries, then **stop in WebUI**.
Expect `session_start`, `frame_dump`, and `stage: ab_assemble`. This is an
instruction-only controller with a 30-request budget, not automatic success
detection. A/B physical assembly success has not yet been verified.

## Update code after editing

There is no automatic reload. After every Python code change:

1. Stop the evaluation in WebUI, then press Ctrl+C in the relay terminal.
2. From the repository root in a **Mac terminal**, upload the changed code:

```bash
scp demos/harness.py <user>@<ROBOT_IP>:/home/xr/snapfit_service/demos/
scp demos/demo_2_snapfit_carrot/{cases.py,schedule_agent.py} <user>@<ROBOT_IP>:/home/xr/snapfit_service/demos/demo_2_snapfit_carrot/
```

3. In the **robot SSH terminal**, copy it into the running container:

```bash
docker cp /home/xr/snapfit_service/demos/. x2robot-agent-service:/tmp/snapfit_service/demos/
```

4. Run the service command from section 3 again. Wait for `Harness listening`,
   then start a new evaluation in WebUI. Keep the model address set to
   `ws://127.0.0.1:8002`.

Python-only changes do not require reimporting the task JSON or restarting
the container. If the task JSON changes, upload it again to
`/home/xr/diversity/` and refresh/reselect the task in WebUI. A GitHub push
alone does not update code on the robot.

## Troubleshooting and stopping

- A WebUI address of `ws://<ROBOT_IP>:33677` bypasses our code and uses the
  task instruction directly. Use `ws://127.0.0.1:8002` for our schedule.
- For a model connection failure, check the relay terminal for errors and
  confirm the upstream address. `nc` success alone does not verify a model
  handshake.
- For an occupied port, check `ss -ltnp 'sport = :8002'` and stop only your
  known older relay. Do not stop unrelated robot services.
- Stop the robot session in WebUI before Ctrl+C in the relay terminal.
  Closing the relay or exhausting its budget is not a hardware stop. Use the
  station's emergency stop for abnormal motion and its approved Home/Reset
  procedure for returning to the initial pose.

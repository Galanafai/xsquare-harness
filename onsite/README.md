# On-site harness: BRIGHT 2026 Embodied Agent Hackathon

This folder is the on-site harness we used at the BRIGHT 2026 Embodied Agent Hackathon, where a hosted vision-language-action model (Wall-X) was the only thing allowed to move the robot arms. The harness never edits or filters the model's actions. It controls only the instruction text, when that text changes, when the run stops, the vision checks, and what gets recorded.

It was built on the team repository started by Yanzhou Pan, with Kuangyuan Sun. This is a snapshot of branch `galanfai_v2_stir` at commit `f4f1f9e`, exported without git history. All runs were fully autonomous: after a run was started there was no human input.

## What is in here

- **Relay** (`demos/harness.py`): sits between the robot client and the model server. Forwards requests and replies byte for byte, logs every chunk, and answers with an error reply when the run is over so no more motion is requested.
- **Recorder** (`demos/pipeline/recorder.py`): a wiretap that writes the robot state, the action chunk and the camera frames of every request, one folder per session.
- **Probes and analysis** (`demos/onsite_probe.py`, `demos/pipeline/analyze.py`): a pre-flight check of the station connection, and a tool that turns recorded probe trials into a behavior card. `steps_report.py`, `two_hand_report.py` and `twist_report.py` report step outcomes, two hand use and wrist rotation for a recorded run.
- **Step supervisor** (`demos/cups/supervisor.py`, `steps.py`, `run.py`): runs a plan of steps. Each step has an instruction, a vision question, a fallback time budget and an optional robot state rule. Steps advance when the vision agent confirms, and a total time limit covers the whole run.
- **Vision agent** (`demos/cups/verifier.py`): asks an OpenAI compatible vision model a yes, no or unsure question about the camera images. It never plans and never touches the arms.
- **Director** (`demos/cups/supervisor.py`): an optional stronger vision model that suggests instruction changes while a step runs.
- **Plans** (`demos/cups/plans/*.json`): the step plans we ran.

## The unscrew, pour and stir plan

`demos/cups/plans/full_chain_v2.json` is the final plan for the drink demo. Three steps, each ended by the vision agent with a fallback time:

1. Unscrew: "Hold the bottle with one hand and twist the cap counterclockwise with the other hand to unscrew it."
2. Pour: "Pour the bottle into the white cup." Done when a wrist tilts and returns upright and the vision agent saw the pour.
3. Stir: "Hold the white cup and hold the spoon and stir the spoon in the cup." This is the last step. When the vision agent confirms it, the relay answers every later request with a task complete reply and asks the model for nothing more. If the run is not finished at 470 seconds, the relay stops asking for motion anyway.

Other plans in the same folder are the isolated tests and wording variants we compared along the way.

## Running it

The vision agent is configured with environment variables only (a chat completions URL, a model name and a key). Nothing secret is stored in this folder. The robot address, user and password are also left out; the docs use placeholders such as `<ROBOT_IP>` and `<user>`.

Tests need no robot and no network:

```
python -m unittest demos.cups.test_cups demos.test_harness demos.test_relay_keepopen demos.pipeline.test_pipeline demos.pipeline.test_two_hand_report
```

At the time of the snapshot all 172 tests passed.

## What was left out

Organizer material, recorded runs, camera frames, logs, datasets, and the CAD and design files for the Demo 2 prop (those belong to Yanzhou Pan's design work, not to this harness) are not included. The Demo 2 code that drives that prop is still here.

# Demo 3: CyberMagic

For the isolated operator-gated relay, Gemini checks, and input/output recording,
see [ORCHESTRATION.md](ORCHESTRATION.md). It uses task
`cybermagic_andrew_staged_en` and port 8003.

Start with a one-cup reveal, a diagnostic subset of the proposal. The full
three-cup shuffle, squeeze-to-hold trick, and prop transfer are not implemented.
No robot success is claimed yet.

## Initial files

| File | Purpose |
|---|---|
| `local_cybermagic.json` | Importable WebUI task with two separately selected cases |
| `SCENE_SETUP.md` | Props, initial layout, and trial procedure |
| `RUN_LOG_TEMPLATE.md` | Record actual motion, settings, and failures |

- **Case 1:** Lift one empty upside-down paper cup with the right gripper.
- **Case 2:** Lift the same cup to reveal a small prop underneath.

Case 2 should be attempted only after Case 1 works reliably. The cases do not
automatically run in sequence. Scoring fields are proposed local checks,
not organizer-approved scoring. Each JSON timeout is 120 seconds; verify the
effective timeout in WebUI since station settings may differ.

## Upload and run

From a **Mac terminal**, at the repository root:

```bash
scp demos/demo_3_cybermagic/local_cybermagic.json <user>@<ROBOT_IP>:/home/xr/diversity/
```

Refresh the station WebUI, select `cybermagic`, and start with Case 1.
Confirm the saved model address is the local VLA endpoint:

```text
ws://<ROBOT_IP>:33677
```

The copied configuration uses Desktop G gripper, EndPose, sync, and public_v2.
Confirm these match the working station configuration. The model address is
station-specific. Saved WebUI overrides may take precedence over imported JSON.

Run directly against VLA first. Do not point this task at the existing
`pick_a` or `ab_only` schedule on port 8002: those replace its instruction.
No new planner, container, Python environment, or dependencies are required.
Direct runs are not recorded by our relay. To capture model inputs/actions,
add a separate recording-only relay later, preserving the direct-run settings.

After changing this task JSON, upload it again and refresh/reselect or reimport
the task. Stop the current evaluation before changing configuration. The
operator starts and stops motion in WebUI; a closed relay is not a hardware stop.

## Next milestones

1. Empty cup grasp and lift with repeatable success.
2. Single-cup reveal with a lightweight prop.
3. Place the cup back without trapping or moving the prop.
4. Consider multiple cups only after recording and understanding single-cup runs.

The proposal's squeeze-and-transfer trick needs separate physical validation;
lifting a cup does not establish that squeezing can hold the hidden prop.

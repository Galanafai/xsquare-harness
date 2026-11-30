# Green cup to tray on macOS

Run from the project root. Follow the [Mac simulation setup](../demo_2_snapfit_carrot/SIMULATION.md) for MuJoCo, ffmpeg, and the legacy official Quanta X1 SDK robot URDF.

```sh
python -m demos.cup_on_tray.mac_rollout \
  --urdf "$SNAPFIT_URDF" --out /tmp/wallx-cup --chunks 12
python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.render_mac_replay /tmp/wallx-cup
```

Use a fresh output directory. Authentication uses the existing `WALLX_HEADERS_FILE` or `WALLX_API_KEY` configuration. If the assigned key is available in the original local organizer guide, pass its path with `--guide-key`. Add `--preview` to render the initial scene without contacting WALLX.

The rollout sends the Desktop SDK's green-cup instruction with current simulated images and poses. It executes six frames from each live WALLX reply, then requests another chunk from the updated state. The cup and tray are local collision geometry. The robot links and joint limits come from the legacy SDK URDF. The shared Mac runner uses approximate camera placement, end-effector IK, and position-driven arms. No physical robot is connected.

Inspect the raw replies, per-frame measurements in `trace.json`, and `wallx-cup-on-tray.mp4`. A placement requires the cup to be upright, supported inside the tray, free of gripper contact, and settled for six consecutive frames.

## VLA rollout result (2026-11-15)

The live VLA run needed two fixes before it could run at all:

- the renderer now writes **640x480** images (the service rejects anything
  below 448x448; the old 512x384 frames returned `vision_resolution_too_low`);
- the rollout retries a dropped upstream socket and reconnects per chunk.

Full run, 12 chunks, six rows per chunk, no RTC:

| Metric | Result |
|---|---|
| Chunks completed | 12 / 12 |
| Peak cup lift | **0.2 mm** |
| Closest right EE to the cup | **79 mm** |
| Cup placed on the tray | **no** |
| Gripper | closed by chunk 2 (0.9 -> 0.15) and stayed closed |

The model closed the gripper long before reaching the cup, then approached to
79 mm and moved away. The task is simpler than the snap-fit assembly, but this
simulation still does not produce a grasp. The station (real camera images,
real layout) remains the only way to tell whether the model does better there.

RTC continuation still returns `cb_prefix_mismatch` from this script even
though the standalone probe matched a plan; the run above therefore used
`--no-rtc`. The prefix format is the flat `[N,14]` array with row 0 replaced by
the current state.

### Micro-step schedule (2026-11-15)

18 chunks, one physical action per instruction (approach 4, descend 3, close 1,
lift 3, move 4, place 3), no RTC:

| Metric | Result |
|---|---|
| Chunks completed | 18 / 18 |
| Peak cup lift | **0.0 mm** |
| Closest right EE to the cup | **156 mm** (the start pose) |
| Cup placed | **no** |

The model did not follow "move to the green cup": the right EE moved away from
the cup (x 290 -> 176 mm, cup at 360 mm) and closed the gripper in free space.
Splitting the sentence made it worse than the full-sentence run (which reached
79 mm).

This is a policy/grounding failure, not a physics failure: the scripted
`results/result.json` places the cup in a local MuJoCo scene with the same
cup/tray geometry. The VLA, however, does not use the observations to reach
the object.

## Official USD scene comparison (2026-11-15)

`usd_rollout.py` runs the same cup/tray task on the official `ex001_6r.usd`
robot with MuJoCo offscreen rendering (three 640x480 views). The cup and tray
are injected into the MJCF written by `sim_robot.build`; nothing in
`demo_2_snapfit_carrot` is modified.

| Run | Chunks | Peak lift | Closest right EE | Placed |
|---|---:|---:|---:|---|
| full sentence, PIL renderer | 12 | 0.2 mm | 79 mm | no |
| full sentence, USD + MuJoCo | 12 | 6.9 mm | 178 mm | no |
| micro-step, PIL renderer | 18 | 0.0 mm | 156 mm | no |
| micro-step, USD + MuJoCo | 18 | 4.9 mm | 186 mm | no |

The model moves **away** from the cup in every variant; the closest approach is
usually the start pose. Replacing the flat PIL renderer with the official USD
robot and MuJoCo shading did not change the behaviour, so the renderer is not
the main cause. The VLA does not use the observations to reach the object.

## Instruction wording matters more than the renderer (2026-11-15)

With the guide's own neutral state and the same cup images, the model's 32-row
plan changes completely with the sentence:

| Instruction | Plan endpoint distance to the cup |
|---|---:|
| "Pick up the cup." | **89 mm** |
| "folding clothes" | 147 mm |
| "Move the right gripper to the cup." | 226 mm |
| "Pick up the green cup and place it on the tray." | 250 mm |

The short verb-first sentence is the only one that plans toward the cup. A
31-row run with it lifted the cup 104 mm, but the cup's tilt reached 152 deg
and `gripper_contacts` stayed 0, so it was launched by a collision, not
grasped. The model can plan the reach; the sim's contact/grasp execution is
the remaining problem.

The guide's exact sample payload returns row-0 positions/rpy within 1 cm /
0.08 rad of the documented response, so the request format and action frame
are correct.

## CV-guided cup approach (2026-11-15)

`vision.py` decodes the front frame and locates the props in world coordinates
(silhouette centre at mid-height, table-plane backprojection):

| Prop | Detected | True | Error |
|---|---|---|---|
| cup at x=0.28 | (0.281, -0.119) | (0.28, -0.11) | 1 / 9 mm |
| cup at x=0.36 | (0.367, -0.149) | (0.36, -0.14) | 7 / 9 mm |
| tray | (0.383, 0.114) | (0.38, 0.11) | 3 / 4 mm |

`cv_rollout.py` moves the TCP above the cup and down to its mid-height with
scripted Cartesian chunks (IK error 0-1 mm), then either asks the VLA to pick
it up or closes the gripper with a scripted chunk.

The grasp still fails: the cup is pushed or launched, `gripper_contacts` stays
0, and a solid cylinder is thrown off the table. The same gripper grasps the
v17 blue shell (4/5 in the other agent's aligned trials), so the remaining
blocker is this cup's geometry/contact in the sim, not the CV or the VLA.

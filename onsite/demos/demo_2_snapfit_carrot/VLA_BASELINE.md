> Superseded for current status by [VLA_BENCHMARK_V17.md](VLA_BENCHMARK_V17.md) (2026-11-14).

# VLA baseline before the v17 benchmark (2026-11-14)

This file freezes what the repository could already answer before the v17
recognition/assembly benchmark work started on branch `sim-vla`.

## Environment

| item | value |
|---|---|
| robot | official X2Real `ex001_6r.usd` (SHA-256 pinned), G gripper |
| renderer | MuJoCo offscreen, 640x480 per view, three API views + closeup |
| wire | `quanta_x1_pro/gripper-g`, `normalization=provided`, 32-frame chunk, 6 rows/cycle, 33.7 ms/row |
| tests | `demos.test_harness`, `test_snapfit_agent`, `vla.test_sim_robot` pass |
| credentials | organizer key readable from `API_Tutorial_and_User_Guide.docx`; endpoint reachable |

## What has been demonstrated so far

| experiment | design | scale | result |
|---|---|---|---|
| v11 staged/direct/probe (WALLX) | v11 | 42 inferences | no full assembly; first grasp 100+ mm short |
| observed four groups (WALLX) | v11 | 8-12 cycles each | 0 grasps |
| v12 nine groups (WALLX) | v12 200 % | 90 inferences | 0 full assemblies; approach 9.9 mm, no closure |
| cover closure (WALLX + harness arc) | v12 | 2 runs | closed; model accepted 3/9 and 0/6 chunks |
| full four-part assembly (WALLX) | v12 | 7 chunks | `assembled=true`, but **accepted 0 / rejected 7** - harness drove the joints |
| v17 C->B scripted insertion | v17 150 % STEP | 1 run | seated -1.41 mm, pinch 2.56 N (weld + guide + snap aids) |
| v17 two-arm hold + insert (scripted) | v17 150 % STEP | 1 run | **passed**: core 0.82 mm from seat, body moved 5.3 mm, pinch 2.58 N; supersedes the table run above |
| v17 A/B drop-and-close | v17 150 % | none | only CAD/geometry checks, no simulation |

## Gaps this benchmark must close

1. **No VLA runner for v17.** The live loop in `sim_robot.py` builds v12 only;
   v17 appears only in scripted runners.
2. **Recognition of v17/v18 landmarks is untested.** White A/B letters, arrows,
   ring, post, root band and seat seam have no visibility or state-classification
   measurements.
3. **No CAD A/B loop.** No repeatable benchmark that changes one design variable
   and reports success-rate deltas.
4. **The first assembly step (C core -> B body) has only been proven scripted.**
   Whether VLA can pick, carry and push it is unknown.

## Known issue found while freezing the baseline

The live runner sent all four rendered views (including `closeup`) in the request.
The service rejects that with `unexpected_view: ["closeup"]` for
`ex_normal/gripper-G`. The v17 benchmark must send exactly `front`, `left_wrist`,
`right_wrist`.

## Open questions

- **Competition rules**: whether a self-designed printed part set may be used at
  the station, or the official Case 2 parts are mandatory. This baseline treats
  the v17/v18 line as an offline benchmark for VLA capability; if the station
  requires official parts, the same benchmark still measures whether the model
  can recognise/assemble the team's design, but not the competition score.
- **Camera calibration**: front intrinsics/extrinsics, wrist 137 deg fisheye and
  the pitch sign are still approximated; recognition results from synthetic
  frames are a coarse screen, not a real-camera guarantee.

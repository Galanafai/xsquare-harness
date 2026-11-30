# CyberMagic two-stage trial

Based on Galanafai's `1a73ab7`. This is an experiment, not a verified covering success.
The original `plans/cybermagic.json` is unchanged.

Use `--steps demos/cups/plans/cybermagic_two_stage.json` with `demos.cups.run`.
Keep the existing background verifier settings (`front,right_wrist`, 2 s minimum
interval, Gemini 2.5 Flash Lite). No image masking or action selection is enabled.

1. **Grasp:** original instruction, minimum 5 s, three positive checks. Stop after
   60 s without success instead of retrying or skipping ahead.
2. **Cover:** one continuous instruction to move the held cup over the tennis ball,
   lower it and release when the rim rests on the table. Two positive final-state
   checks are required. Stop after 90 s without success.

Every second cover check asks whether the cup is still held OR correctly placed.
Two consecutive explicit negative answers end the run for operator inspection.
An uncertain answer breaks that negative streak. Correct release is allowed;
an empty gripper alone does not mean failure. These checks are asynchronous and
can lag the physical event; they are not a hardware stop mechanism.

Failure stops further model requests and returns `operator_required`; it does not
skip to another step or report success. The station client may display an inference
error when this happens. Final success retains the original runner's `task_complete`
error response, which also may display a popup. Use WebUI to stop the evaluation;
no custom joint positions, forces, or emergency-stop behavior are added.

Start from the initial pose with an inverted red cup and a nearby tennis ball in
the right arm's reachable workspace. Confirm the cup fits over the ball. Keep the
layout fixed between trials. Compare grasp success, cup retention during transport,
and actual final placement separately. A hidden ball by itself is not completion.

Shared supervisor options `on_timeout="stop"` and `precondition_action="stop"`
are opt-in. Existing plans retain their skip/fallback behavior.

Validation: 137 offline tests passed, including timeout stopping, loss stopping,
correct-release completion, reset after failure, and no upstream action request
on failure. Physical covering performance remains to be tested.

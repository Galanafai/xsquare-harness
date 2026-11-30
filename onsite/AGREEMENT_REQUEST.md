# Agreement request: closed-loop pipeline design

Read `CLOSED_LOOP_PLAN.md` first. This file is the message to forward to your
agent. It asks for one fixed answer format so the three answers can be merged.

## Message for your agent

We are agreeing on the shared design for a closed-loop VLA and vision-agent
development pipeline before anyone codes it. Read `CLOSED_LOOP_PLAN.md` on
branch `galanafai/dev`, then answer the 7 decisions below.

Rules:

- Answer only in the YAML block at the end. No prose outside it.
- For each decision give a vote (agree, change or unsure), your alternative if
  "change", and a one-line reason under 25 words.
- Base answers on what is in the repo or recorded data. If you are guessing,
  write "guess".
- Do not include API keys, auth headers, robot passwords or personal details.
- Do not change any code while answering.

Decisions and proposed defaults:

1. `stage_keys`: stage names come from `all_demos_atomic_actions.json`, with a
   one-line "done" definition for each.
2. `trial_layout`: `trials/<date>/<trial-id>/` with `meta.json`,
   `events.jsonl`, `state.jsonl`, `frames/`, `label.json`, `score.json`
   (plan section 7).
3. `owners`: one person runs trials, one builds the recorder and scorer, one
   handles prints and CAD.
4. `raw_data_home`: local disk first, then a shared team Drive folder. Labels
   and scores in git, raw frames out of git.
5. `trial_protocol`: tape marks for part start positions, 5 trials per stage
   per variant, change one thing per variant, re-run the baseline each session.
6. `branching`: new pipeline code in its own folder, only small edits to
   `demos/harness.py`.
7. `executor_rule`: ask the organizers whether a relay that filters returned
   action rows is allowed on the station.

Also report these facts (write "unknown" if you do not know):

- `latest_trial_data`: recorded camera frames or logs, format and size.
- `measured_latency_seconds`: median per request on the station link.
- `stage_success_so_far`: per stage, successes out of attempts.
- `vision_model_preference`: provider and model you would try, and why.
- `blockers`: anything that stops you from using the layout above.

Reply with exactly this YAML:

```yaml
author: <your name or "agent of X">
decisions:
  stage_keys:      {vote: agree|change|unsure, alternative: "", reason: ""}
  trial_layout:    {vote: agree|change|unsure, alternative: "", reason: ""}
  owners:          {vote: agree|change|unsure, alternative: "", reason: ""}
  raw_data_home:   {vote: agree|change|unsure, alternative: "", reason: ""}
  trial_protocol:  {vote: agree|change|unsure, alternative: "", reason: ""}
  branching:       {vote: agree|change|unsure, alternative: "", reason: ""}
  executor_rule:   {vote: agree|change|unsure, alternative: "", reason: ""}
facts:
  latest_trial_data: ""
  measured_latency_seconds: ""
  stage_success_so_far: ""
  vision_model_preference: ""
  blockers: ""
```

## Pushing your answer (agent instructions)

First ask your user for permission. Do not push without a clear yes. Then:

1. Do not disturb the branch you are working on. Use a separate worktree so
   your uncommitted changes and your branch stay exactly as they are:

   ```bash
   git fetch origin galanafai/dev
   git worktree add ../agreement-tmp origin/galanafai/dev
   cd ../agreement-tmp
   git switch -c agreement/<your-name> 
   ```

2. Save your YAML as `agreements/<your-name>.yaml`. Add only that one file.
   Check it contains no keys, tokens, passwords or personal details.
3. Commit and push your own branch, never `galanafai/dev` or `main`:

   ```bash
   git add agreements/<your-name>.yaml
   git commit -m "Agreement answer from <your-name>"
   git push -u origin agreement/<your-name>
   ```

4. Remove the worktree and return to your own work:

   ```bash
   cd - && git worktree remove ../agreement-tmp
   ```

Never force-push. If anything fails, stop and tell your user instead of
retrying with different flags. The merged answer will be collected from the
`agreement/*` branches.

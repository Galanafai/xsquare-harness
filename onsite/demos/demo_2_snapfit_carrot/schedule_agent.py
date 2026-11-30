"""Open-loop staged schedule planner for the SnapFit Carrot benchmark.

The planner never calls a vision service and never inspects the goal text. It
advances a per-case stage table by counting model requests in the current
WebUI session, which makes it fully deterministic and cheap to test offline.

One model request executes six action rows (~0.2 s of motion), so a budget of
110 requests is roughly 330 s of wall clock at the measured 3 s per request.

Usage::

    # Print the request timeline without connecting to anything.
    python -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --dry-run

    # Serve the relay for the station WebUI.
    python -m demos.demo_2_snapfit_carrot.schedule_agent --case 1 --port 8001
"""

import argparse
import asyncio

from demos.harness import main
from demos.demo_2_snapfit_carrot.cases import CASES


class ScheduleAgent:
    """Advance a stage table by per-session request count.

    ``history`` is created per WebUI session inside ``Harness.handle``, so
    ``len(history)`` is the session clock: a reconnect restarts at the first
    stage without any mutable agent state. The agent itself is shared across
    sessions, so it must not keep counters of its own.
    """

    def __init__(self, spec):
        self.spec = spec
        self.stage = "start"
        self.reason = ""

    def decide(self, observation, goal, previous, history):
        remaining = len(history)
        for stage in self.spec.stages:
            if remaining < stage.budget:
                self.stage = stage.name
                self.reason = f"{stage.name} {remaining + 1}/{stage.budget}"
                return stage.instruction
            remaining -= stage.budget
        raise ValueError("Schedule complete; operator check")


def timeline(spec):
    """Yield ``(index, stage_name, instruction)`` for every request."""
    index = 0
    for stage in spec.stages:
        for _ in range(stage.budget):
            yield index, stage.name, stage.instruction
            index += 1


def factory(spec):
    """Build the zero-argument-service factory expected by ``harness.main``."""
    return lambda url="", model="", key="": ScheduleAgent(spec)


def total_requests(spec):
    return sum(stage.budget for stage in spec.stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=1)
    parser.add_argument("--parts", default="v21", choices=("v21", "v21plain", "ab_only"),
                        help="v21 = white v19-v21 parts with black-marker landmarks "
                             "(default); v21plain = shape-only; "
                             "ab_only = hold B and insert A's shaft into B")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the request timeline without connecting")
    args, relay_argv = parser.parse_known_args()
    if (args.case, args.parts) not in CASES:
        parser.error(f"no case {args.case} for parts {args.parts}")
    spec = CASES[(args.case, args.parts)]
    if args.dry_run:
        for index, name, text in timeline(spec):
            print(f"{index:3d}  {name:10s}  {text[:56]}")
        print(f"total {total_requests(spec)} requests")
    else:
        try:
            asyncio.run(main(agent_factory=factory(spec),
                             replan_each_request=True,
                             needs_agent_service=False,
                             argv=relay_argv))
        except KeyboardInterrupt:
            print("Harness exited. Confirm the robot session is stopped in WebUI.")

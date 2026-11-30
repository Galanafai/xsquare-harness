"""Run the Demo 1 relay with the vision-driven planner (no fixed step list).

    python -m demos.demo_1_mood_on_the_rocks.plan_run --port 8055 [--config plans/mood_planner.json] [relay flags]

Environment (never printed): WALLX_ENDPOINT / WALLX_API_KEY, AGENT_CHAT_URL, AGENT_MODEL, AGENT_API_KEY.
Wall-X is the only thing that moves the arms; the planner only chooses the instruction text.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from demos.demo_1_mood_on_the_rocks.planner import build_planner


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="planner config JSON (instructions, thresholds)")
    parser.add_argument("--read-interval", type=float, default=1.5, help="seconds between scene reads (default 1.5)")
    parser.add_argument("--sync-read", action="store_true", help="read the scene inline (debugging only)")
    return parser.parse_known_args(argv)


def run(argv=None):
    from demos.harness import main

    args, relay_argv = parse(argv)
    planner = build_planner(args.config, interval_s=args.read_interval, sync=args.sync_read,
                            context="Tabletop with a metal drink can, a red cup and a spoon, two robot arms.")
    if not planner.reader.available:
        print("NOTE: AGENT_CHAT_URL / AGENT_MODEL not set: the planner cannot read the scene and will keep "
              "sending the first instruction.", flush=True)
    meta = {"supervisor": "mood_planner", "read_interval": args.read_interval,
            "vision": planner.reader.available, "model": planner.reader.model}
    asyncio.run(main(agent_factory=lambda url="", model="", key="": planner, replan_each_request=True,
                     needs_agent_service=False, argv=relay_argv, harness_kwargs={"agent_error_closes": False},
                     recorder_meta=meta))


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        print("Harness exited. Confirm the robot session is stopped in WebUI.")
        sys.exit(0)

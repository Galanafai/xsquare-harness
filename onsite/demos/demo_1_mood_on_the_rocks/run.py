"""Run Demo 1 (Mood on the Rocks) relay with SyncGate + stage-level arm filtering.

    python -m demos.demo_1_mood_on_the_rocks.run [--port 8003] [extra demos.cups.run / relay flags]
"""

from __future__ import annotations

import sys
from pathlib import Path

from demos.cups import run as cups_run

DEFAULT_PLAN = Path(__file__).resolve().parent / "plans" / "mood_on_the_rocks.json"


def _with_defaults(argv):
    args = list(argv)
    if "--steps" not in args:
        args = ["--steps", str(DEFAULT_PLAN), *args]
    if "--verify-cameras" not in args:
        args = ["--verify-cameras", "front,right_wrist", *args]
    if "--sync-gate" not in args:
        args = ["--sync-gate", *args]
    return args


def main(argv=None):
    cups_run.run(_with_defaults(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()

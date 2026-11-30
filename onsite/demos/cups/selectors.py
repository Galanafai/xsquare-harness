"""Choosing which red cups a step cares about, by where they appear in the front image.

Pure Python on purpose: step plans validate their selectors at load time, and that
must work on a Python without PIL or numpy.

A selector is ``name`` or ``name:N`` (N cups, default 1):

    all                  every cup stays (nothing is grayed out)
    none                 no cup stays (every cup is grayed out)
    leftmost[:N]         the N cups with the smallest x in the IMAGE
    rightmost[:N]        the N cups with the largest x
    topmost[:N]          smallest y (highest in the image)
    bottommost[:N]       largest y (lowest in the image)
    largest[:N]          biggest areas
    nearest_right_arm[:N]  the robot's right arm appears on the image RIGHT on this
                         station, so this means rightmost
    nearest_left_arm[:N]   likewise leftmost

MEASURED 2026-11-22 on the station: the arm whose gripper state closes on the cup (the
right arm) enters the front image from the RIGHT in every recorded frame. The organizer
docs say the front camera is mirrored (right arm on the image left); that does not match
what the camera shows here, so the mapping follows the frames.
"""

from __future__ import annotations

from dataclasses import dataclass

NAMES = ("all", "none", "leftmost", "rightmost", "topmost", "bottommost", "largest",
         "nearest_right_arm", "nearest_left_arm")


@dataclass(frozen=True)
class Blob:
    label: int
    area: int
    cx: float
    cy: float
    bbox: tuple  # x0, y0, x1, y1 (x1 and y1 exclusive)


def parse_selector(selector):
    """Return (name, count). Raises ValueError for anything not in the grammar."""
    name, _, count = str(selector).strip().partition(":")
    if name not in NAMES:
        raise ValueError(f"unknown cup selector {selector!r}; use one of {NAMES}")
    if count and (not count.isdigit() or int(count) < 1):
        raise ValueError(f"bad count in cup selector {selector!r}")
    return name, int(count) if count else 1


validate_selector = parse_selector

_KEYS = {
    "leftmost": lambda b: b.cx, "nearest_left_arm": lambda b: b.cx,
    "rightmost": lambda b: -b.cx, "nearest_right_arm": lambda b: -b.cx,
    "topmost": lambda b: b.cy, "bottommost": lambda b: -b.cy,
    "largest": lambda b: -b.area,
}


def select_blobs(blobs, selector):
    """The blobs that stay red for this selector (ties broken by label, so stable)."""
    name, count = parse_selector(selector)
    if name == "all":
        return list(blobs)
    if name == "none":
        return []
    return sorted(blobs, key=lambda b: (_KEYS[name](b), b.label))[:count]

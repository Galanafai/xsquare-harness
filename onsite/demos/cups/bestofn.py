"""Best-of-N reply selection.

The relay sends the same request to Wall-X on N connections and forwards ONE reply,
byte for byte. This picks which: the reply whose final row ends with the gripper
closest, on the table plane, to where the current step wants it. Wall-X chunks vary
by tens of millimetres from call to call, so taking the best of a few can help; it
never changes a reply, only chooses among replies Wall-X itself produced.
"""

from __future__ import annotations

import math

ARMS = ("left_ee", "right_ee")


def last_xy(reply, arm):
    """(x, y) of an arm at the last action row, or None if the reply has no actions."""
    try:
        position = reply["actions"][arm]["position"][-1]
        return float(position[0]), float(position[1])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def distance_to_target(reply, target_xy, arm="either"):
    """Metres from the gripper's last row to the target, or None for an unusable reply."""
    if not isinstance(reply, dict) or "error" in reply:
        return None
    arms = ARMS if arm == "either" else (f"{arm}_ee",)
    distances = []
    for name in arms:
        xy = last_xy(reply, name)
        if xy is not None:
            distances.append(math.hypot(xy[0] - target_xy[0], xy[1] - target_xy[1]))
    return min(distances) if distances else None


def pick_closest(replies, target_xy, arm="either"):
    """(index, info) of the reply closest to the target; ties go to the lowest index.

    If no reply is usable, index 0 is returned (the caller then forwards it as is,
    which keeps Wall-X's own error reply intact).
    """
    distances = [distance_to_target(reply, target_xy, arm) for reply in replies]
    usable = [(d, i) for i, d in enumerate(distances) if d is not None]
    if not usable:
        return 0, {"reason": "no_usable_reply"}
    best = min(usable)[1]
    return best, {"distances_m": [None if d is None else round(d, 4) for d in distances],
                  "arm": arm}


def _handover_metrics(reply, state, stage):
    """Extract left-arm handover metrics and right-arm displacement from one reply."""
    if not isinstance(reply, dict) or "error" in reply:
        return None
    try:
        actions = reply["actions"]
        l_pos = actions["left_ee"]["position"]
        l_grip = actions["left_ee"]["gripper"]
        r_pos = actions["right_ee"]["position"]
        r_grip = actions["right_ee"]["gripper"]
        l_cur = (state or {}).get("left_ee", {}).get("position")
    except (KeyError, TypeError):
        return None
    if len(l_pos) == 0 or len(l_grip) == 0 or len(r_pos) == 0:
        return None
    l_ref = l_cur if l_cur is not None else l_pos[0]
    left_move = max(
        math.sqrt((float(p[0]) - float(l_ref[0])) ** 2
                  + (float(p[1]) - float(l_ref[1])) ** 2
                  + (float(p[2]) - float(l_ref[2])) ** 2)
        for p in l_pos
    )
    left_max_grip = max(float(g) for g in l_grip)
    left_max_x = max(float(p[0]) for p in l_pos)
    high_open = 0
    if stage == "cover":
        high_open = sum(
            1 for p, g in zip(r_pos, r_grip) if float(p[2]) > 0.10 and float(g) > 0.70
        )
    r_delta = (
        float(r_pos[-1][0]) - float(r_pos[0][0]),
        float(r_pos[-1][1]) - float(r_pos[0][1]),
        float(r_pos[-1][2]) - float(r_pos[0][2]),
    )
    return {
        "left_move": left_move,
        "left_max_grip": left_max_grip,
        "left_max_x": left_max_x,
        "high_open": high_open,
        "r_delta": r_delta,
    }


def is_primary_clean(reply, state=None, stage=""):
    """True when primary has no handover/mid-air-drop risk -> skip backup requests.

    During grasp, never trigger Best-of-N: small left-arm posture adjustments are
    normal and switching connections disrupts fine cup approach. Only guard
    against true handover (left gripper opening or reaching past x=0.16) or
    mid-air right-gripper release during cover.
    """
    if stage != "cover":
        return True, {"reason": "non_cover_passthrough"}
    m = _handover_metrics(reply, state, stage)
    if m is None:
        return True, {"reason": "unusable_primary"}
    clean = (
        m["left_max_grip"] < 0.15
        and m["left_max_x"] < 0.16
        and m["high_open"] == 0
    )
    return clean, {
        "left_move_m": round(m["left_move"], 4),
        "left_max_grip": round(m["left_max_grip"], 3),
        "left_max_x": round(m["left_max_x"], 3),
        "high_open": m["high_open"],
    }


def _handover_cost(reply, state, stage, prev_right_delta=None, is_primary=False):
    """Lower is better: penalize left-arm handover, mid-air drop, and right-arm jerk."""
    m = _handover_metrics(reply, state, stage)
    if m is None:
        return None
    left_grip_open = max(0.0, m["left_max_grip"] - 0.05)
    left_reach_x = max(0.0, m["left_max_x"] - 0.13)
    cost = (
        10.0 * m["left_move"]
        + 8.0 * left_grip_open
        + 12.0 * left_reach_x
        + 0.5 * m["high_open"]
    )
    if prev_right_delta is not None:
        rd = m["r_delta"]
        jerk = math.sqrt(
            (rd[0] - prev_right_delta[0]) ** 2
            + (rd[1] - prev_right_delta[1]) ** 2
            + (rd[2] - prev_right_delta[2]) ** 2
        )
        cost += 2.0 * jerk
    if is_primary:
        cost -= 0.05  # mild sticky bias against switching on noise
    return cost, m["left_move"], m["left_max_grip"], m["r_delta"]


def pick_right_arm_only(replies, state=None, stage="", prev_right_delta=None):
    """Pick the Wall-X reply with the least left-arm involvement and smoothest right-arm motion."""
    scored = [
        _handover_cost(reply, state, stage, prev_right_delta=prev_right_delta, is_primary=(i == 0))
        for i, reply in enumerate(replies)
    ]
    usable = [(item[0], i) for i, item in enumerate(scored) if item is not None]
    if not usable:
        return 0, {"mode": "no_handover", "reason": "no_usable_reply"}
    best = min(usable)[1]
    return best, {
        "mode": "no_handover",
        "costs": [None if s is None else round(s[0], 3) for s in scored],
        "left_moves_m": [None if s is None else round(s[1], 4) for s in scored],
        "left_max_grips": [None if s is None else round(s[2], 3) for s in scored],
        "chosen_r_delta": [round(v, 4) for v in scored[best][3]],
    }

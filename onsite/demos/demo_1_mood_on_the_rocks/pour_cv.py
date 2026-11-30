"""Fast (<4ms) HSV/contour tracker for red cup + beverage can alignment in front camera."""

from __future__ import annotations

import math

import numpy as np

from demos.cups.cv_tracker import _decode_bgr_small, _largest_blob

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None


def detect_cup_and_can(front_image):
    """Detect the red cup and the beverage can top/body in a front-camera frame."""
    hsv = _decode_bgr_small(front_image)
    if hsv is None:
        return {"cup": None, "can": None}
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 1. Red plastic cup (high-saturation red).
    red_mask = (((h_ch <= 10) | (h_ch >= 165)) & (s_ch >= 90) & (v_ch >= 50)).astype(np.uint8)
    if cv2 is not None:
        k = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, k)
    cup = _largest_blob(red_mask, min_area=120)

    # 2. Beverage can: dark/metallic cylinder or bright silver top above/right of the table,
    # excluding the white wall at top (y < 0.22) and the robot arms on far edges (x < 0.15 or x > 0.85).
    h, w = h_ch.shape
    roi = np.zeros((h, w), dtype=np.uint8)
    roi[int(h * 0.22):int(h * 0.88), int(w * 0.18):int(w * 0.82)] = 1

    # Exclude the red cup region (plus small margin) so the cup's white rim isn't mistaken for the can.
    cup_excl = np.ones((h, w), dtype=np.uint8)
    if cup is not None:
        x1 = max(0, int((cup["x1"] - 0.03) * w))
        x2 = min(w, int((cup["x2"] + 0.03) * w))
        y1 = max(0, int((cup["y1"] - 0.08) * h))
        y2 = min(h, int((cup["y2"] + 0.02) * h))
        cup_excl[y1:y2, x1:x2] = 0

    # Can body (dark/blue/teal/black non-green-table pixels) + silver top (low-sat bright).
    # Green table is roughly H in [65..98], S >= 60, V in [45..160].
    not_table = ~((h_ch >= 62) & (h_ch <= 102) & (s_ch >= 55) & (v_ch >= 35) & (v_ch <= 175))
    not_red = red_mask == 0
    # Can body tends to be darker or blue-ish (H 95..135 or V < 45) inside the central table ROI.
    can_body = (
        ((h_ch >= 95) & (h_ch <= 135) & (s_ch >= 45) & (v_ch >= 25))
        | ((v_ch < 45) & (s_ch < 120))
    )
    can_mask = (can_body & not_table & not_red & (roi == 1) & (cup_excl == 1)).astype(np.uint8)
    if cv2 is not None:
        k = np.ones((3, 3), np.uint8)
        can_mask = cv2.morphologyEx(can_mask, cv2.MORPH_OPEN, k)
    can = _largest_blob(can_mask, min_area=90)
    return {"cup": cup, "can": can}


class PourAlignCV:
    """Stateful per-run CV tracker for can-over-cup pre-pour alignment."""

    def __init__(self, max_dx=0.11):
        self.max_dx = float(max_dx)
        self.reset()

    def reset(self):
        self.start_cup = None
        self.start_can = None

    def update(self, front_image, right_state=None):
        det = detect_cup_and_can(front_image)
        cup, can = det["cup"], det["can"]
        if self.start_cup is None and cup is not None:
            self.start_cup = dict(cup)
        if self.start_can is None and can is not None:
            self.start_can = dict(can)

        ref_cup = cup or self.start_cup
        dx = dy = dist = None
        if can is not None and ref_cup is not None:
            # Horizontal offset between can center and cup center (positive = can is to the right of cup).
            dx = round(can["cx"] - ref_cup["cx"], 4)
            dy = round(can["cy"] - ref_cup["y1"], 4)
            dist = round(math.hypot(dx, dy), 4)

        can_lift = None
        if self.start_can and can is not None:
            can_lift = round(self.start_can["y2"] - can["y2"], 4)

        rg = float(right_state["gripper"]) if (right_state and right_state.get("gripper") is not None) else None
        rz = float(right_state["position"][2]) if (right_state and right_state.get("position")) else None

        aligned_for_pour = bool(
            can is not None and ref_cup is not None
            and dx is not None and abs(dx) <= self.max_dx
            and (rg is None or 0.18 <= rg <= 0.78)
        )
        return {
            "cup": cup,
            "can": can,
            "dx": dx,
            "dy": dy,
            "dist": dist,
            "ball_ratio": None,
            "cup_lift": can_lift,
            "aligned_over_ball": aligned_for_pour,
            "covered_done": False,
            "rz": None if rz is None else round(rz, 4),
            "rg": None if rg is None else round(rg, 3),
        }

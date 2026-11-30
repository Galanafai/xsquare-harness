"""Fast (<3 ms) traditional HSV computer-vision tracker for CyberMagic.

Read-only observation helper: never modifies images sent to Wall-X and never
edits robot actions. Tracks the red cup and yellow-green tennis ball in the
fixed front camera (normalized [0, 1] coordinates) to provide:

* ``aligned_over_ball``: red cup horizontally centered above the tennis ball
  (triggers an immediate switch to a crisp straight-down lowering instruction).
* ``covered_done``: tennis ball area vanished (<12% of frame-0 area), red cup
  resting near the initial ball position, and right gripper released.
"""

from __future__ import annotations

import base64
import io
import math

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when OpenCV is absent locally
    cv2 = None

from PIL import Image


def _decode_bgr_small(payload, target_w=320):
    """Decode JPEG bytes or base64 string into a small uint8 RGB array."""
    if isinstance(payload, str):
        raw = base64.b64decode(payload.split(",", 1)[-1])
    elif isinstance(payload, (bytes, bytearray)):
        raw = bytes(payload)
    else:
        return None
    if cv2 is not None:
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        if w > target_w:
            nh = max(1, int(round(h * target_w / w)))
            bgr = cv2.resize(bgr, (target_w, nh), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    if w > target_w:
        nh = max(1, int(round(h * target_w / w)))
        img = img.resize((target_w, nh), Image.Resampling.BILINEAR)
    hsv = np.asarray(img.convert("HSV"), dtype=np.uint8).copy()
    # PIL HSV has H in 0..255; scale to OpenCV's 0..179 range for uniform thresholds.
    hsv[:, :, 0] = (hsv[:, :, 0].astype(np.uint16) * 180 // 256).astype(np.uint8)
    return hsv


def _largest_blob(mask, min_area):
    """Return normalized bbox/centroid dict for the largest connected component."""
    h, w = mask.shape
    if cv2 is not None:
        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best = None
        for idx in range(1, num):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            if best is None or area > best[0]:
                x = int(stats[idx, cv2.CC_STAT_LEFT])
                y = int(stats[idx, cv2.CC_STAT_TOP])
                bw = int(stats[idx, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
                cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
                best = (area, x, y, bw, bh, cx, cy)
        if best is None:
            return None
        area, x, y, bw, bh, cx, cy = best
    else:
        ys, xs = np.nonzero(mask)
        area = int(len(xs))
        if area < min_area:
            return None
        x, y = int(xs.min()), int(ys.min())
        bw, bh = int(xs.max() - x + 1), int(ys.max() - y + 1)
        cx, cy = float(xs.mean()), float(ys.mean())
    return {
        "cx": round(cx / w, 4),
        "cy": round(cy / h, 4),
        "x1": round(x / w, 4),
        "y1": round(y / h, 4),
        "x2": round((x + bw) / w, 4),
        "y2": round((y + bh) / h, 4),
        "area": area,
        "aspect": round(bw / max(1, bh), 3),
    }


def detect_cup_and_ball(front_image):
    """Detect red cup and yellow-green tennis ball in a front-camera frame."""
    hsv = _decode_bgr_small(front_image)
    if hsv is None:
        return {"cup": None, "ball": None}
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # Red plastic cup: high-saturation red wrapping around H=0/180.
    red_mask = (((h_ch <= 10) | (h_ch >= 165)) & (s_ch >= 95) & (v_ch >= 55)).astype(np.uint8)
    # Neon yellow-green tennis ball on dark green table: bright yellow-green hue + high value.
    ball_mask = ((h_ch >= 22) & (h_ch <= 48) & (s_ch >= 85) & (v_ch >= 115)).astype(np.uint8)

    if cv2 is not None:
        k = np.ones((3, 3), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, k)
        ball_mask = cv2.morphologyEx(ball_mask, cv2.MORPH_OPEN, k)

    cup = _largest_blob(red_mask, min_area=120)
    ball = _largest_blob(ball_mask, min_area=35)
    return {"cup": cup, "ball": ball}


class CyberMagicCV:
    """Stateful per-run CV tracker comparing current front frame against frame 0."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.start_cup = None
        self.start_ball = None
        self.last_ball = None

    def update(self, front_image, right_state=None):
        det = detect_cup_and_ball(front_image)
        cup, ball = det["cup"], det["ball"]
        if self.start_cup is None and cup is not None:
            self.start_cup = dict(cup)
        if self.start_ball is None and ball is not None:
            self.start_ball = dict(ball)
        if ball is not None:
            self.last_ball = dict(ball)

        ref_ball = ball or self.last_ball or self.start_ball
        dx = dy = dist = None
        if cup is not None and ref_ball is not None:
            dx = round(cup["cx"] - ref_ball["cx"], 4)
            dy = round(cup["cy"] - ref_ball["cy"], 4)
            dist = round(math.hypot(dx, dy), 4)

        ball_ratio = None
        if self.start_ball and self.start_ball["area"] > 0:
            ball_ratio = round((ball["area"] if ball else 0) / self.start_ball["area"], 3)

        cup_lift_px = None
        if self.start_cup and cup is not None:
            cup_lift_px = round(self.start_cup["y2"] - cup["y2"], 4)

        rg = float(right_state["gripper"]) if (right_state and right_state.get("gripper") is not None) else None
        rz = float(right_state["position"][2]) if (right_state and right_state.get("position")) else None

        # Cup horizontally centered above the tennis ball while held by right gripper.
        aligned_over_ball = bool(
            cup is not None and ref_ball is not None
            and abs(cup["cx"] - ref_ball["cx"]) <= 0.065
            and (ref_ball["y1"] - 0.36) <= cup["y2"] <= (ref_ball["cy"] + 0.08)
            and (rg is None or 0.25 <= rg <= 0.65)
        )

        # Ball hidden (<12% of initial area), cup resting near initial ball location, gripper released.
        covered_done = bool(
            self.start_ball is not None and cup is not None
            and ball_ratio is not None and ball_ratio < 0.12
            and math.hypot(cup["cx"] - self.start_ball["cx"], cup["cy"] - self.start_ball["cy"]) < 0.12
            and cup["aspect"] <= 1.35
            and (rg is None or rg < 0.12 or rg > 0.75)
        )

        return {
            "cup": cup,
            "ball": ball,
            "dx": dx,
            "dy": dy,
            "dist": dist,
            "ball_ratio": ball_ratio,
            "cup_lift": cup_lift_px,
            "aligned_over_ball": aligned_over_ball,
            "covered_done": covered_done,
            "rz": None if rz is None else round(rz, 4),
            "rg": None if rg is None else round(rg, 3),
        }

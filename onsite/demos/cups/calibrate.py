"""Front camera to table calibration (a homography), for best-of-N reply selection.

Setup, once per station, about 5 minutes:

1. Mark 4 or more points on the table, spread out, not in one line, inside the area
   where cups will be.
2. For each point, hold a gripper over it and read the arm's position from
   ``observation.state`` (reading state is fine; nothing is commanded). A recorded
   trial has it: ``python -m demos.cups.calibrate state <trial-folder>``.
3. In a front frame (saved by the recorder) note the pixel (u, v) of the same point.
4. Write ``points.json``:
       [{"pixel": [u, v], "xy": [x, y]}, ...]      (x, y in metres, robot base frame)
5. ``python -m demos.cups.calibrate fit points.json calibration.json``

The fit reports the error at every point. The end effector position is a reference
point on the gripper, not the fingertip, so expect a few millimetres of bias; the
selection only compares distances, so a constant bias mostly cancels.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WARN_RMS_M = 0.010


def _normalize(points):
    """Hartley normalization: centre at 0 and scale so the mean distance is sqrt(2)."""
    center = points.mean(axis=0)
    scale = np.sqrt(2) / max(np.linalg.norm(points - center, axis=1).mean(), 1e-12)
    matrix = np.array([[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]])
    return matrix, (points - center) * scale


def _check_spread(points, name):
    if np.linalg.svd(points - points.mean(axis=0), compute_uv=False)[-1] < 1e-9 * max(
            1.0, float(np.abs(points).max())):
        raise ValueError(f"the {name} points lie on one line; spread them out")


def fit_homography(pixels, table_xy):
    """3x3 matrix H with table = H applied to pixel (direct linear transform)."""
    pixels = np.asarray(pixels, dtype=float)
    table = np.asarray(table_xy, dtype=float)
    if pixels.shape != table.shape or pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixels and table points must be matching lists of (x, y) pairs")
    if len(pixels) < 4:
        raise ValueError("need at least 4 points")
    _check_spread(pixels, "pixel")
    _check_spread(table, "table")
    t_pix, norm_pix = _normalize(pixels)
    t_tab, norm_tab = _normalize(table)
    rows = []
    for (u, v), (x, y) in zip(norm_pix, norm_tab):
        rows.append([-u, -v, -1, 0, 0, 0, x * u, x * v, x])
        rows.append([0, 0, 0, -u, -v, -1, y * u, y * v, y])
    h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    h = np.linalg.inv(t_tab) @ h @ t_pix
    return h / h[2, 2]


def project(h, pixel):
    """Table (x, y) for one image pixel (u, v)."""
    x, y, w = np.asarray(h, dtype=float) @ np.array([pixel[0], pixel[1], 1.0])
    if abs(w) < 1e-12:
        raise ValueError("pixel projects to infinity")
    return float(x / w), float(y / w)


@dataclass
class Calibration:
    h: np.ndarray
    rms_m: float
    points: list

    def project(self, pixel):
        return project(self.h, pixel)

    def save(self, path):
        Path(path).write_text(json.dumps(
            {"homography": np.asarray(self.h).tolist(), "rms_m": self.rms_m,
             "points": self.points}, indent=2))

    @classmethod
    def load(cls, path):
        raw = json.loads(Path(path).read_text())
        h = np.asarray(raw["homography"], dtype=float)
        if h.shape != (3, 3):
            raise ValueError("calibration file needs a 3x3 homography")
        return cls(h, float(raw.get("rms_m", 0.0)), raw.get("points", []))


def calibrate(points):
    """Fit from [{"pixel": [u, v], "xy": [x, y]}, ...]; also measures the fit error."""
    pixels = [p["pixel"] for p in points]
    table = [p["xy"] for p in points]
    h = fit_homography(pixels, table)
    errors = [float(np.linalg.norm(np.array(project(h, px)) - np.array(xy)))
              for px, xy in zip(pixels, table)]
    return Calibration(h, float(np.sqrt(np.mean(np.square(errors)))), list(points)), errors


def last_state(folder):
    """End effector xy of each arm at the last request of a recorded trial."""
    lines = (Path(folder) / "state.jsonl").read_text().splitlines()
    for line in reversed(lines):
        try:
            state = json.loads(line)["state"]
        except (json.JSONDecodeError, KeyError):
            continue
        return {arm: state[arm]["position"][:2] for arm in state}
    raise ValueError(f"no state found in {folder}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="fit a calibration from points.json")
    fit.add_argument("points", type=Path)
    fit.add_argument("out", type=Path)
    state = sub.add_parser("state", help="print the last end effector xy of a recorded trial")
    state.add_argument("trial", type=Path)
    args = parser.parse_args(argv)

    if args.command == "state":
        for arm, xy in last_state(args.trial).items():
            print(f"{arm}: x={xy[0]:.4f} y={xy[1]:.4f}")
        return 0
    try:
        calibration, errors = calibrate(json.loads(args.points.read_text()))
    except (ValueError, KeyError, TypeError, OSError) as error:
        print(f"Calibration failed: {error}", file=sys.stderr)
        return 1
    for point, error in zip(calibration.points, errors):
        print(f"pixel {point['pixel']} -> error {error * 1000:.1f} mm")
    print(f"rms error {calibration.rms_m * 1000:.1f} mm over {len(errors)} points")
    if calibration.rms_m > WARN_RMS_M:
        print("WARNING: error above 10 mm. Re-measure the points or add more.")
    calibration.save(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

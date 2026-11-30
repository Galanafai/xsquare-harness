"""Gray out the red cups a step does not need, in the front camera frame.

Why: Wall-X sees every red cup, so it may reach for the wrong one. Turning the
others gray changes what it sees, not what it is allowed to do. GRAY, not erased:
an erased cup invites the arm to sweep through it, a gray one still looks like an
obstacle.

Steps (front camera only):

1. Decode the JPEG and find red pixels (HSV: hue near red, saturation and value
   above thresholds), label connected blobs, drop blobs smaller than ``min_area``.
2. Keep the blobs the step's selector names (selectors.py).
3. Dilate the other blobs by a few pixels (so cup edges do not stay red) and replace
   those pixels with their gray value. Kept cups are never touched.
4. Re-encode as JPEG in the same payload form the client sent.

This edits the model's input, so it needs the organizers' OK before use on the
station. It is OFF unless asked for, and both the original and the edited frame are
recorded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from demos.cups import imaging
from demos.cups.selectors import Blob, select_blobs

try:
    from scipy import ndimage
except ImportError:  # the station Python may not have scipy
    ndimage = None


@dataclass(frozen=True)
class GrayOutConfig:
    # PIL's HSV scale is 0..255 for all three channels, so red sits near 0 and near 255.
    hue_tolerance: int = 12      # about 17 degrees either side of pure red
    min_saturation: int = 120
    min_value: int = 70
    min_area: int = 300          # pixels; smaller blobs are noise, not cups
    dilate_px: int = 3
    jpeg_quality: int = 90


def red_mask(rgb, cfg=GrayOutConfig()):
    """Boolean HxW mask of red pixels."""
    hsv = np.asarray(imaging.Image.fromarray(rgb).convert("HSV"))
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    near_red = (hue <= cfg.hue_tolerance) | (hue >= 255 - cfg.hue_tolerance)
    return near_red & (sat > cfg.min_saturation) & (val > cfg.min_value)


def label_mask(mask):
    """Connected components (4-neighbour) of a boolean mask: (labels, count)."""
    if ndimage is not None:
        labels, count = ndimage.label(mask)
        return labels.astype(np.int32), int(count)
    return _label_runs(mask)


def _label_runs(mask):
    """Pure numpy/Python labelling: union overlapping horizontal runs row by row."""
    height = mask.shape[0]
    labels = np.zeros(mask.shape, np.int32)
    parent = [0]

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = []
    for y in range(height):
        row = mask[y]
        if not row.any():
            previous = []
            continue
        edges = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
        runs = []
        for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
            run_id = len(parent)
            parent.append(run_id)
            for p_start, p_end, p_id in previous:
                if p_start < end and start < p_end:
                    parent[find(run_id)] = find(p_id)
            labels[y, start:end] = run_id
            runs.append((start, end, run_id))
        previous = runs
    roots = np.array([find(i) for i in range(len(parent))])
    compact = {root: n for n, root in enumerate(sorted(set(roots) - {0}), start=1)}
    lookup = np.array([compact.get(root, 0) for root in roots], np.int32)
    return lookup[labels], len(compact)


def find_blobs(rgb, cfg=GrayOutConfig()):
    """Red blobs at least ``min_area`` pixels big: (labels image, list of Blob)."""
    labels, count = label_mask(red_mask(rgb, cfg))
    blobs = []
    for label in range(1, count + 1):
        ys, xs = np.nonzero(labels == label)
        if len(xs) < cfg.min_area:
            labels[labels == label] = 0
            continue
        blobs.append(Blob(label=label, area=int(len(xs)), cx=float(xs.mean()), cy=float(ys.mean()),
                          bbox=(int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
    return labels, blobs


def gray_pixels(rgb, labels, gray_labels, keep_labels, cfg=GrayOutConfig()):
    """A copy of ``rgb`` with the listed blobs (dilated) replaced by their gray value."""
    mask = np.isin(labels, list(gray_labels))
    if cfg.dilate_px > 0 and mask.any():
        from PIL import ImageFilter
        grown = imaging.Image.fromarray((mask * 255).astype(np.uint8)).filter(
            ImageFilter.MaxFilter(2 * cfg.dilate_px + 1))
        mask = np.asarray(grown) > 0
    mask &= ~np.isin(labels, list(keep_labels))  # never touch a cup we keep
    out = rgb.copy()
    luma = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.uint8)
    out[mask] = luma[mask][:, None]
    return out


@dataclass
class FrontScene:
    blobs: list
    kept: list
    grayed: list
    target_px: tuple | None  # centroid of the kept cups, in image pixels


def analyze_front(rgb, keep, cfg=GrayOutConfig()):
    """Find the cups and decide which stay red. Returns (scene, labels)."""
    labels, blobs = find_blobs(rgb, cfg)
    kept = select_blobs(blobs, keep)
    kept_labels = {b.label for b in kept}
    grayed = [b for b in blobs if b.label not in kept_labels]
    target = None
    if kept:
        target = (float(np.mean([b.cx for b in kept])), float(np.mean([b.cy for b in kept])))
    return FrontScene(blobs, kept, grayed, target), labels


def apply_gray_out(front_value, keep, cfg=GrayOutConfig()):
    """Gray out the cups not selected by ``keep`` in one camera payload.

    Returns (new payload or None when nothing needed editing, FrontScene).
    """
    rgb = imaging.decode_rgb(front_value)
    scene, labels = analyze_front(rgb, keep, cfg)
    if not scene.grayed:
        return None, scene
    edited = gray_pixels(rgb, labels, [b.label for b in scene.grayed],
                         [b.label for b in scene.kept], cfg)
    return imaging.encode_like(front_value, edited, cfg.jpeg_quality), scene

"""Offline recognition benchmark for the v17/v18 printed landmarks.

The VLA only ever sees the three camera streams; before paying for live rollouts
this script measures what is actually visible and how a vision model labels it:

* renders a fixed set of known states for two scenes
  - ``cb``: yellow core + blue body (first assembly step)
  - ``ab``: red cover A + blue body B (natural-language landmarks / seat state)
* computes white-marker visibility metrics per camera: part pixels, white pixels,
  white/part ratio, white-vs-part contrast, and a black-box "visible" verdict
* optionally asks a vision-capable Chat Completions model to name the state and
  reports a confusion matrix (``--mock`` tests the harness without a model)

    participant-guide/.venv/bin/python -m \\
      demos.demo_2_snapfit_carrot.experiments.v11.vla.check_recognition \\
      --out /tmp/recog-v17

The metrics are a *screen*, not a guarantee: the render is synthetic and the
front camera is uncalibrated against the real station.
"""

import argparse
import base64
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import mujoco as mj

from . import sim_robot as sr
from .run import rotation

VIEWS = ("front", "left_wrist", "right_wrist")
PART_COLOURS = {
    "blue": (54, 140, 249),
    "yellow": (244, 208, 53),
    "red": (165, 34, 50),
}
PART_TO_COLOUR = {"blue": "blue", "orange": "yellow", "green": "red", "purple": "red"}

CB_STATES = (
    "parts_on_table",
    "core_lifted",
    "core_at_mouth",
    "core_half_in",
    "core_seated",
    "core_misaligned",
    "occluded_by_gripper",
)
AB_STATES = (
    "apart",
    "b_over_post",
    "b_rotated",
    "b_seated",
    "occluded_by_gripper",
)
STATE_LABELS = {
    "parts_on_table": "PARTS_ON_TABLE",
    "core_lifted": "CORE_LIFTED",
    "core_at_mouth": "CORE_AT_MOUTH",
    "core_half_in": "CORE_HALF_IN",
    "core_seated": "CORE_SEATED",
    "core_misaligned": "CORE_MISALIGNED",
    "occluded_by_gripper": "OCCLUDED",
    "apart": "APART",
    "b_over_post": "B_OVER_POST",
    "b_rotated": "B_ROTATED",
    "b_seated": "B_SEATED",
}


def _hsv(rgb):
    """Vectorised RGB->HSV on [0,1] floats."""
    maximum = rgb.max(axis=-1)
    minimum = rgb.min(axis=-1)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    safe = delta > 1e-6
    red = safe & (maximum == rgb[..., 0])
    green = safe & (maximum == rgb[..., 1])
    blue = safe & (maximum == rgb[..., 2])
    hue[red] = ((rgb[..., 1][red] - rgb[..., 2][red]) / delta[red]) % 6.0
    hue[green] = (rgb[..., 2][green] - rgb[..., 0][green]) / delta[green] + 2.0
    hue[blue] = (rgb[..., 0][blue] - rgb[..., 1][blue]) / delta[blue] + 4.0
    hue /= 6.0
    saturation = np.where(maximum > 1e-6, delta / np.maximum(maximum, 1e-6), 0.0)
    return hue, saturation, maximum


def masks(image):
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    hue, saturation, value = _hsv(rgb)
    result = {}
    # White landmarks: low saturation and clearly brighter than the grey table.
    result["white"] = (saturation < 0.13) & (value > 0.62)
    for name, (r, g, b) in PART_COLOURS.items():
        target = np.array([r, g, b], dtype=np.float32) / 255.0
        th, ts, tv = _hsv(target)
        dh = np.abs(hue - th)
        dh = np.minimum(dh, 1.0 - dh)
        tolerance = 0.055
        if name == "red":
            tolerance = 0.035
        result[name] = (dh < tolerance) & (saturation > 0.28) & (value > 0.10)
    return result


def _dilate(mask, iterations=3):
    """Small binary dilation without scipy (3x3 cross, repeated)."""
    result = mask.copy()
    for _ in range(iterations):
        padded = np.pad(result, 1, mode="constant", constant_values=False)
        result = (padded[1:-1, 1:-1] | padded[:-2, 1:-1] | padded[2:, 1:-1]
                  | padded[1:-1, :-2] | padded[1:-1, 2:])
    return result


def visibility(image, parts, baseline_white=None):
    """Marker visibility for the parts present in this scene."""
    data = masks(image)
    part_mask = np.zeros(data["white"].shape, dtype=bool)
    per_part = {}
    for name in parts:
        m = data[PART_TO_COLOUR[name]]
        per_part[name] = int(m.sum())
        part_mask |= m
    # White pixels only count when they sit on (or within 3 px of) a part; the
    # robot arm and gripper are also white and would otherwise dominate the count.
    marker_mask = data["white"] & _dilate(part_mask, 3)
    ys, xs = np.nonzero(part_mask)
    if len(xs) < 80:
        return {"part_pixels": int(part_mask.sum()), "white_pixels": 0,
                "white_ratio": 0.0, "contrast": 0.0, "visible": False,
                "per_part_pixels": per_part}
    pad = 18
    x0, x1 = max(0, xs.min() - pad), min(image.width, xs.max() + pad)
    y0, y1 = max(0, ys.min() - pad), min(image.height, ys.max() + pad)
    white = marker_mask[y0:y1, x0:x1]
    part = part_mask[y0:y1, x0:x1]
    white_count = int(white.sum())
    part_count = int(part.sum())
    ratio = white_count / max(1, part_count)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    value = rgb.max(axis=2)[y0:y1, x0:x1]
    white_value = float(value[white].mean()) if white_count else 0.0
    part_value = float(value[part & ~white].mean()) if (part & ~white).any() else 0.0
    contrast = white_value - part_value
    # A marker is "screen-visible" if it covers enough of the part face and is
    # brighter than the coloured surface it sits on.
    visible = bool(white_count >= 50 and ratio > 0.002 and contrast > 0.02)
    result = {
        "part_pixels": part_count,
        "white_pixels": white_count,
        "white_ratio": round(ratio, 5),
        "contrast": round(contrast, 4),
        "visible": visible,
        "per_part_pixels": per_part,
    }
    if baseline_white:
        result["white_vs_baseline"] = round(white_count / max(1, baseline_white), 4)
    return result


def yaw_quat(angle):
    half = angle / 2.0
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)])


class RecognitionScene:
    def __init__(self, out, scene, args):
        self.out = out
        self.scene = scene
        self.args = args
        usd = sr.resolve_usd(None)
        if scene == "cb":
            place = ("blue", "orange")
        else:
            place = ("green", "blue")
        self.robot = sr.Robot(usd, out, place=place, design="v17", guide=False,
                              part_y=args.part_y, home_y=args.home_y, table=args.table,
                              home_x=args.home_x, home_z=args.home_z,
                              home_pitch=args.home_pitch, part_x=args.part_x)
        self.model, self.data = self.robot.model, self.robot.data
        self.base_qpos = self.data.qpos.copy()
        self.parts = tuple(place)
        self.states = CB_STATES if scene == "cb" else AB_STATES

    def free(self, name):
        return self.model.joint(f"{name}_free").qposadr[0]

    def reset(self):
        self.data.qpos[:] = self.base_qpos
        mj.mj_forward(self.model, self.data)

    def set_free(self, name, position, quat=None):
        address = self.free(name)
        if position is not None:
            self.data.qpos[address:address + 3] = position
        if quat is not None:
            self.data.qpos[address + 3:address + 7] = quat

    def body(self, name):
        return np.array(self.data.body(name).xpos, dtype=float)

    def pose(self, state):
        self.reset()
        if self.scene == "cb":
            blue = self.body("blue")
            axis = self.data.body("blue").xmat.reshape(3, 3) @ np.array([0.0, 1.0, 0.0])
            orange = self.body("orange")
            if state == "core_lifted":
                self.set_free("orange", orange + np.array([0, 0, 0.05]))
            elif state == "core_at_mouth":
                self.set_free("orange", blue - axis * 0.055 + np.array([0, 0, 0.006]))
            elif state == "core_half_in":
                self.set_free("orange", blue - axis * 0.022)
            elif state == "core_seated":
                self.set_free("orange", blue)
            elif state == "core_misaligned":
                lateral = np.cross(axis, np.array([0.0, 0, 1.0]))
                self.set_free("orange", blue - axis * 0.055 + lateral * 0.018)
        else:
            green = self.body("green")
            blue = self.body("blue")
            if state == "b_over_post":
                self.set_free("blue", green + np.array([0, 0, 0.06]))
            elif state == "b_rotated":
                self.set_free("blue", green + np.array([0, 0, 0.06]), yaw_quat(np.pi / 2))
            elif state == "b_seated":
                self.set_free("blue", green + np.array([0, 0, 0.025]))
        if state == "occluded_by_gripper":
            target = (self.body("orange") if self.scene == "cb" else self.body("blue")) \
                + np.array([0, 0, 0.11])
            self.robot.ik("left", target, rotation(np.array([0.0, np.pi / 2, np.pi / 2])), 200)
        mj.mj_forward(self.model, self.data)

    def render(self, path):
        path.mkdir(parents=True, exist_ok=True)
        images = self.robot.images()
        metrics = {}
        for view in VIEWS:
            image = Image.fromarray(images[view])
            image.save(path / f"{view}.jpg", quality=92)
            metrics[view] = visibility(image, self.parts)
            marked = image.copy()
            overlay = ImageDraw.Draw(marked)
            overlay.rectangle((0, 0, 70, 18), fill=(15, 18, 24))
            overlay.text((4, 4), view, fill=(220, 230, 240))
            marked.save(path / f"{view}_labeled.jpg", quality=90)
        return metrics


def chat_label(url, model, key, image_path, labels, timeout=60):
    image = base64.b64encode(image_path.read_bytes()).decode("ascii")
    prompt = ("You are inspecting a robot workcell image. Answer with exactly one "
              "label from this list and no other text: " + ", ".join(labels))
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image}},
            ],
        }],
        "temperature": 0,
    }
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(url, json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    text = result["choices"][0]["message"]["content"]
    for label in labels:
        if label.lower() in text.lower():
            return label
    return "UNCLEAR"


def confusion(truth, predicted, labels):
    table = {label: {other: 0 for other in labels} for label in labels}
    for actual, guess in zip(truth, predicted):
        table.setdefault(actual, {other: 0 for other in labels})
        table[actual][guess if guess in labels else "UNCLEAR"] += 1
    correct = sum(table[label].get(label, 0) for label in labels)
    return {"table": table, "correct": correct, "total": len(truth),
            "accuracy": round(correct / max(1, len(truth)), 4)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scene", choices=("cb", "ab"), default="cb")
    parser.add_argument("--part-y", type=float, default=.10)
    parser.add_argument("--home-y", type=float, default=.17)
    parser.add_argument("--home-x", type=float, default=.22)
    parser.add_argument("--home-z", type=float, default=.42)
    parser.add_argument("--home-pitch", type=float, default=45.0)
    parser.add_argument("--part-x", type=float, default=.28)
    parser.add_argument("--table", type=float, default=0.0)
    parser.add_argument("--chat-url", default=os.environ.get("AGENT_CHAT_URL"))
    parser.add_argument("--chat-model", default=os.environ.get("AGENT_MODEL"))
    parser.add_argument("--chat-key", default=os.environ.get("AGENT_API_KEY", ""))
    parser.add_argument("--mock", action="store_true", help="label frames by state to test the matrix")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    scene = RecognitionScene(args.out, args.scene, args)
    rows = []
    baseline = {}
    for state in scene.states:
        scene.pose(state)
        folder = args.out / state
        metrics = scene.render(folder)
        rows.append({"state": state, "label": STATE_LABELS[state], "views": metrics})
        for view in VIEWS:
            white = metrics[view]["white_pixels"]
            if state in ("parts_on_table", "apart"):
                baseline[view] = white
            elif view in baseline:
                metrics[view]["white_vs_baseline"] = round(white / max(1, baseline[view]), 4)
        print(f"{state:22s} white px " +
              " ".join(f"{view}={metrics[view]['white_pixels']}" for view in VIEWS), flush=True)

    # Optional vision-model labelling; without credentials only the metrics run.
    predictions = []
    if args.mock:
        predictions = [row["label"] for row in rows]
    elif args.chat_url and args.chat_model:
        labels = sorted({STATE_LABELS[state] for state in scene.states} | {"UNCLEAR"})
        for state in scene.states:
            image_path = args.out / state / "front.jpg"
            predictions.append(chat_label(args.chat_url, args.chat_model, args.chat_key,
                                          image_path, labels))
        print("VLM predictions:", dict(zip(scene.states, predictions)), flush=True)
    else:
        print("VLM classification skipped: set AGENT_CHAT_URL/AGENT_MODEL (or --mock).",
              flush=True)

    report = {"scene": args.scene, "states": rows, "baseline_white": baseline,
              "vlm": None}
    if predictions:
        labels = sorted({row["label"] for row in rows} | set(predictions) | {"UNCLEAR"})
        report["vlm"] = confusion([row["label"] for row in rows], predictions, labels)
        report["vlm"]["predictions"] = predictions
        print(json.dumps(report["vlm"], indent=2), flush=True)
    (args.out / "recognition.json").write_text(json.dumps(report, indent=2))
    (args.out / "recognition.md").write_text(render_markdown(report, scene.states))
    print(f"wrote {args.out / 'recognition.json'}", flush=True)


def render_markdown(report, states):
    lines = [f"# Recognition screen ({report['scene']})", "",
             "| state | " + " | ".join(VIEWS) + " |",
             "|---|" + "---|" * len(VIEWS)]
    for row in report["states"]:
        cells = []
        for view in VIEWS:
            metric = row["views"][view]
            cells.append(f"{metric['white_pixels']}px / {metric['white_ratio']:.2%}"
                         + (" visible" if metric["visible"] else " faint"))
        lines.append(f"| {row['state']} | " + " | ".join(cells) + " |")
    if report.get("vlm"):
        lines += ["", f"VLM accuracy: {report['vlm']['accuracy']:.2%}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()

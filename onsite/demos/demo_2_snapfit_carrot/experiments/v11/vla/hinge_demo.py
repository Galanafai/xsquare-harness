"""Stereo-guided v12 cover installation in an idealized hinge simulation."""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .hybrid import rpy
from .observed import Simulation
from .run import box, pose, render, rotation, transform, unit
from .visual_pick import approach, move_gripper

PALETTES = (((250, 10, 18), (255, 10, 250), (255, 240, 5)),
            ((5, 250, 240), (10, 20, 255), (125, 10, 250)))
# Three lightweight markers on each removable tracking bracket, in its local frame.
MARKERS = (
    np.array([[-.020, .039, -.052], [.025, .039, -.052], [.002, .039, .050]]),
    np.array([[-.023,  .035, -.051], [.023,  .035, -.051], [0,  .035, .052]]),
)
CAMERAS = ((np.array([.02, -.25, .60]), np.array([.38, 0, .25])),
           (np.array([.07, .29, .66]), np.array([.38, 0, .25])))
# Pivot axes measured in each part's local frame, not world-frame placement.
COVER_PIVOT = np.array([.013466, 0, .090])
BODY_PIVOT = np.array([0, 0, .090])


def ray(image, color, camera):
    rgb = np.asarray(Image.open(io.BytesIO(image)), dtype=float)
    chroma = rgb / np.maximum(rgb.sum(axis=2, keepdims=True), 1)
    signature = np.array(color) / sum(color)
    mask = np.linalg.norm(chroma-signature, axis=2) < .065
    y, x = np.where(mask & (rgb.max(axis=2) > 100))
    if len(x) < 3:
        raise ValueError(f"Tracking marker {color} is occluded")
    eye, look = camera
    forward = unit(look-eye)
    right = unit(np.cross(forward, [0, 0, 1]))
    up = np.cross(right, forward)
    return eye, unit(forward + (x.mean()-256)/345*right - (y.mean()-192)/345*up)


def estimate(images, part):
    points = []
    for color in PALETTES[part]:
        (a, u), (b, v) = [ray(image, color, camera) for image, camera in zip(images, CAMERAS)]
        distance = np.linalg.lstsq(np.column_stack((u, -v)), b-a, rcond=None)[0]
        points.append((a + distance[0]*u + b + distance[1]*v)/2)
    local = MARKERS[part]
    observed = np.array(points)
    u, _, vt = np.linalg.svd((observed-observed.mean(0)).T @ (local-local.mean(0)))
    fix = np.diag([1, 1, np.linalg.det(u @ vt)])
    matrix = u @ fix @ vt
    return pose(matrix, observed.mean(0)-matrix @ local.mean(0))


def cover_goal(body, angle):
    matrix = body[:3, :3] @ rotation([angle, 0, 0]) @ np.diag([-1, -1, 1])
    pivot = transform(BODY_PIVOT, body)
    return pose(matrix, pivot - matrix @ COVER_PIVOT)


def track_views(world):
    scene = world.part_scene()
    for part, colors in enumerate(PALETTES):
        for point, color in zip(transform(MARKERS[part], world.frames[part]), colors):
            scene.append((box(point, (.004, .004, .004)), color))
    return [render(scene, *camera) for camera in CAMERAS]


def angle_error(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b)-1)/2, -1, 1))))


class HingeSimulation(Simulation):
    """Ideal revolute retention test. No CAD snapping or force model."""

    def __init__(self):
        super().__init__("reachable", .21, "v12")
        self.latched = None
        self.engaged = False

    def check_pivot(self):
        cover, body = self.frames[:2]
        gap = np.linalg.norm(transform(COVER_PIVOT, cover)-transform(BODY_PIVOT, body))
        alignment = abs(cover[:3, 0] @ body[:3, 0])
        return float(gap), float(np.degrees(np.arccos(np.clip(alignment, 0, 1))))

    def execute(self, actions, count):
        events = super().execute(actions, count)
        if self.latched is not None and 0 not in self.held:
            self.frames[0] = self.frames[1] @ self.latched
        return events


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    world = HingeSimulation()
    timeline = []
    instruction = "Install the green cover on the blue body"

    def capture(label):
        request, views = world.observation(instruction)
        folder = out / f"{len(timeline):03}"
        folder.mkdir()
        for name, jpeg in views.items():
            (folder / f"{name}.jpg").write_bytes(jpeg)
        timeline.append(label)
        return request

    def execute(label, actions, count):
        for index in range(count):
            world.execute([action[index:index+1] for action in actions], 1)
            if index % 3 == 0 or index == count-1:
                capture(label)

    capture("Start: v12 parts on the table")
    for arm, name in ((1, "blue body"), (0, "green cover")):
        request, _ = world.observation(instruction)
        execute(f"Camera-guided approach: {name}", *approach(request, *world.camera_views()["front"], .21, arm))
        request, _ = world.observation(instruction)
        state = request["observation"]["state"][("left_ee", "right_ee")[arm]]
        xyz = np.array(state["position"])
        execute(f"Close gripper: {name}", *move_gripper(request, xyz, .1, arm))
        request, _ = world.observation(instruction)
        execute(f"Lift: {name}", *move_gripper(request, xyz+[0, 0, .10], .1, arm))

    images = track_views(world)
    for i, image in enumerate(images):
        (out / f"stereo-{i}.jpg").write_bytes(image)
    cover, body = [estimate(images, part) for part in range(2)]
    request, _ = world.observation(instruction)
    state = request["observation"]["state"]
    vectors = [np.r_[state[key]["position"], state[key]["rotation_rpy"], state[key]["gripper"]]
               for key in ("left_ee", "right_ee")]
    tool = pose(rotation(vectors[0][3:6]), vectors[0][:3])
    part_to_tool = np.linalg.solve(cover, tool)

    def move_cover(target, label, opening=.1):
        request, _ = world.observation(instruction)
        left = request["observation"]["state"]["left_ee"]
        start = np.r_[left["position"], left["rotation_rpy"], left["gripper"]]
        end = np.r_[target[:3, 3], rpy(target[:3, :3]), opening]
        end[3:6] = start[3:6] + (end[3:6]-start[3:6]+np.pi)%(2*np.pi)-np.pi
        frames = max(2, int(np.ceil(np.linalg.norm(end[:3]-start[:3])/.005)),
                     int(np.ceil(np.linalg.norm(end[3:6]-start[3:6])/.1)))
        execute(label, [np.linspace(start, end, frames+1)[1:],
                        np.tile(vectors[1], (frames, 1))], frames)

    move_cover(cover_goal(body, np.radians(85)) @ part_to_tool, "Align open cover at the pivot")
    open_gap, open_axis = world.check_pivot()
    world.engaged = open_gap <= .004 and open_axis <= 5
    pivot_samples = [(open_gap, open_axis)]
    if world.engaged:
        for angle in range(80, -1, -5):
            move_cover(cover_goal(body, np.radians(angle)) @ part_to_tool, "Rotate cover closed")
            pivot_samples.append(world.check_pivot())
    gap, alignment = pivot_samples[-1]
    # Capture the achieved relative pose only after maintaining alignment through closure.
    if world.engaged and all(g <= .004 and a <= 5 for g, a in pivot_samples):
        world.latched = np.linalg.solve(world.frames[1], world.frames[0])
    passed = world.latched is not None
    left = world.tool(0)
    if passed:
        move_cover(left, "Release cover", opening=.9)
        request, _ = world.observation(instruction)
        execute("Retract and verify retention", *move_gripper(request, left[:3, 3]+[0, .07, .04], .9, 0))
    if passed:
        request, _ = world.observation(instruction)
        right_xyz = np.array(request["observation"]["state"]["right_ee"]["position"])
        execute("Lift joined parts to verify retention",
                *move_gripper(request, right_xyz + [0, 0, .025], .1, 1))
    closed_error = world.score()["relative_errors_mm_deg"]["A"]
    summary = {"passed": bool(passed and world.held == [None, 1] and closed_error[0] <= 5 and closed_error[1] <= 5),
               "held": world.held, "pivot_gap_mm": gap*1000, "axis_error_deg": alignment,
               "open_pivot_gap_mm": open_gap*1000, "open_axis_error_deg": open_axis,
               "max_closure_gap_mm": max(g for g, _ in pivot_samples)*1000,
               "max_closure_axis_error_deg": max(a for _, a in pivot_samples),
               "control": "stereo visual servo, no WALLX actions",
               "retention_model": "idealized rigid retention after hinge alignment",
               "closed_pose_error_mm_deg": closed_error, "timeline": timeline}
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k != "timeline"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args().out)

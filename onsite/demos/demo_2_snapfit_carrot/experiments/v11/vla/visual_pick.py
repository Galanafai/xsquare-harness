"""Image-guided approach from a calibrated synthetic front camera."""
import base64
import io

import numpy as np
from PIL import Image


def white_pad(request, arm=1):
    jpeg = base64.b64decode(request["observation"]["images"]["front"])
    rgb = np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB"), dtype=int)
    red, green, blue = rgb.transpose(2, 0, 1)
    body = ((blue > red + 38) & (blue > green + 20) if arm == 1
            else (green > red + 24) & (green > blue + 18))
    yy, xx = np.where(body)
    if not len(xx):
        raise ValueError("Target part is outside the front camera")
    bounds = (max(0, yy.min()-15), yy.max()+1, xx.min(), xx.max()+1)
    top, bottom, left, right = bounds
    white = (rgb.min(axis=2) >= 157) & (rgb.max(axis=2)-rgb.min(axis=2) <= 10)
    y, x = np.where(white[top:bottom, left:right])
    if len(x) < 12:
        raise ValueError("White grasp pad is not visible")
    # Ignore the thinner body arrow by finding the densest local white patch.
    point = np.column_stack((x+left, y+top))
    neighbors = np.linalg.norm(point[:, None]-point, axis=2) <= 6
    return point[neighbors[neighbors.sum(axis=1).argmax()]].mean(axis=0)


def approach(request, eye, look, table_height, arm=1):
    """Back-project visible pixels using camera calibration and a height prior."""
    x, y = white_pad(request, arm)
    forward = look-eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    ray = forward + (x-256)/345*right - (y-192)/345*up
    if ray[2] >= 0:
        raise ValueError("Grasp pad ray does not intersect the workspace")
    # Generic raised-pad plane for this prop family, not a target part pose.
    top = table_height + .048
    target = eye + (top-eye[2])/ray[2]*ray
    target[2] += .012
    return move_gripper(request, target, .9, arm)


def move_gripper(request, target, opening, arm):
    state = request["observation"]["state"]
    vectors = [np.r_[state[name]["position"], state[name]["rotation_rpy"], state[name]["gripper"]]
               for name in ("left_ee", "right_ee")]
    final = np.r_[target, vectors[arm][3:6], opening]
    count = max(2, int(np.ceil(np.linalg.norm(target-vectors[arm][:3])/.006)))
    actions = [np.tile(vector, (count, 1)) for vector in vectors]
    actions[arm] = np.linspace(vectors[arm], final, count+1)[1:]
    return actions, count

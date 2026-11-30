"""Equidistant fisheye projection for the X2Robot 5756 wrist module.

Spec (from the X2Real public sensor config):

    640x480 @30fps, EFL 2.5 mm
    FOV: H 137.2 deg, V 101.0 deg, D 179.2 deg
    ideal equidistant projection: r = f * theta, k1..k4 = 0
    cx, cy at the image centre

MuJoCo can only render a perspective camera, so the caller renders six 90 deg
cube faces and this module remaps them into the fisheye image. That is the same
trick the official Isaac Sim stack uses (an OpenCV fisheye camera), just done
after the fact.

The six faces are ordered by the camera-frame axis they look along:

    +x, -x, +y, -y, +z, -z      (x = right, y = up, z = optical axis)

Each face camera is a 90 deg perspective image. For a 640x480 face with a 90 deg
vertical FOV the horizontal FOV is 106.26 deg and the focal length is 240 px,
which covers the 45 deg half-angle a cube face needs.
"""

import numpy as np

WIDTH, HEIGHT = 640, 480
DIAGONAL_FOV_DEG = 179.2
CX, CY = WIDTH / 2.0, HEIGHT / 2.0
# r = f * theta at the image corner: half diagonal / (D/2 in radians).
FOCAL_PX = float(np.hypot(CX, CY) / np.radians(DIAGONAL_FOV_DEG / 2.0))
THETA_MAX = float(np.radians(DIAGONAL_FOV_DEG / 2.0))

# (tag, optical axis n, face x axis, face y axis) in the optical frame.
# x cross y = -n, because a MuJoCo camera looks along -z.
FACE_AXES = (
    ("px", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    ("nx", (-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)),
    ("py", (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("ny", (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    ("pz", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    ("nz", (0.0, 0.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
)
FACE_TAGS = tuple(face[0] for face in FACE_AXES)


def face_focal(width=WIDTH, height=HEIGHT):
    """Focal length of a 90 deg vertical-FOV perspective face image."""
    return (height / 2.0) / np.tan(np.radians(45.0))


def pixel_directions(width=WIDTH, height=HEIGHT):
    """Return (unit directions, inside-circle mask) in the MuJoCo camera frame.

    The frame is x = right, y = up, z = backward (the camera looks along -z),
    which keeps the basis right-handed and matches ``xyaxes``.
    """
    u = np.arange(width, dtype=np.float64) + 0.5
    v = np.arange(height, dtype=np.float64) + 0.5
    x = (u[None, :] - CX) / FOCAL_PX
    y = (CY - v[:, None]) / FOCAL_PX
    r = np.hypot(x, y)
    theta = r  # equidistant
    sin, cos = np.sin(theta), np.cos(theta)
    with np.errstate(invalid="ignore", divide="ignore"):
        dx = np.where(r > 1e-9, sin * x / r, 0.0)
        dy = np.where(r > 1e-9, sin * y / r, 0.0)
    dz = -cos  # forward is -z in the camera frame
    directions = np.stack([dx, dy, dz], axis=-1)
    return directions, r <= THETA_MAX


def _bilinear(image, u, v):
    height, width = image.shape[:2]
    u = np.clip(u, 0.0, width - 1.0)
    v = np.clip(v, 0.0, height - 1.0)
    x0 = np.floor(u).astype(np.int64)
    y0 = np.floor(v).astype(np.int64)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    top = image[y0, x0] * (1.0 - fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (1.0 - fx) + image[y1, x1] * fx
    return top * (1.0 - fy) + bottom * fy


def remap(faces, width=WIDTH, height=HEIGHT):
    """Remap six cube faces into one equidistant fisheye image.

    ``faces`` must be in ``FACE_TAGS`` order and all the same size. Pixels
    outside the 179.2 deg circle are black.
    """
    if len(faces) != len(FACE_AXES):
        raise ValueError("expected six cube faces")
    for face in faces:
        if face.shape[:2] != faces[0].shape[:2]:
            raise ValueError("cube faces must share one size")
    directions, inside = pixel_directions(width, height)
    flat = directions.reshape(-1, 3)
    inside = inside.reshape(-1)
    output = np.zeros((flat.shape[0], 3), dtype=np.float64)
    focal = face_focal(faces[0].shape[1], faces[0].shape[0])
    dominant = np.argmax(np.abs(flat), axis=1)
    sign = np.sign(flat[np.arange(flat.shape[0]), dominant])
    face_index = np.empty(flat.shape[0], dtype=np.int64)
    face_index[(dominant == 0) & (sign > 0)] = 0
    face_index[(dominant == 0) & (sign < 0)] = 1
    face_index[(dominant == 1) & (sign > 0)] = 2
    face_index[(dominant == 1) & (sign < 0)] = 3
    face_index[(dominant == 2) & (sign > 0)] = 4
    face_index[(dominant == 2) & (sign < 0)] = 5
    for index, (_, axis, x_axis, y_axis) in enumerate(FACE_AXES):
        mask = (face_index == index) & inside
        if not mask.any():
            continue
        sample = flat[mask]
        axis = np.asarray(axis, dtype=np.float64)
        x_axis = np.asarray(x_axis, dtype=np.float64)
        y_axis = np.asarray(y_axis, dtype=np.float64)
        depth = sample @ axis
        u = faces[0].shape[1] / 2.0 + focal * (sample @ x_axis) / depth
        v = faces[0].shape[0] / 2.0 - focal * (sample @ y_axis) / depth
        output[mask] = _bilinear(faces[index].astype(np.float64), u, v)
    return np.clip(output, 0, 255).astype(np.uint8).reshape(height, width, 3)

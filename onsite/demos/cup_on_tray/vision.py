"""Online cup/tray detection for the cup-on-tray rollout.

This runs on the raw JPEG frames the WebUI sends in the observation. It is not
an annotation tool: the relay decodes the image, finds the coloured object, and
turns the pixel into a 3D point on the table plane.

The camera model below is the simulation front camera. On the station, replace
``FRONT_CAMERA`` with the calibrated head-camera pose and intrinsics.
"""

import base64
import io

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 640, 480
TABLE_Z = 0.24

# sim_robot front camera: eye, target, vertical FOV (degrees)
FRONT_CAMERA = {
    "eye": np.array([0.95, -0.05, 0.80]),
    "target": np.array([0.30, -0.03, 0.22]),
    "fovy": 52.0,
}


def decode_image(value):
    if isinstance(value, bytes):
        data = value
    else:
        text = value.split(",", 1)[-1]
        data = base64.b64decode(text)
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def color_mask(image, colour):
    """Simple, fast masks for the two saturated props in this scene."""
    rgb = image.astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if colour == "green":
        return (g > 90) & (g > r + 35) & (g > b + 25)
    if colour == "blue":
        return (b > 90) & (b > r + 30) & (b > g + 15)
    raise ValueError(f"unknown colour {colour}")


def largest_blob(mask, min_pixels=40):
    """Return (u, v, pixel_count) for the largest connected component."""
    try:
        from scipy import ndimage  # optional
    except Exception:
        ndimage = None
    if ndimage is not None:
        labels, count = ndimage.label(mask)
        if count == 0:
            return None
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        index = int(np.argmax(sizes)) + 1
        if sizes[index - 1] < min_pixels:
            return None
        ys, xs = np.where(labels == index)
    else:
        ys, xs = np.where(mask)
        if len(xs) < min_pixels:
            return None
    return float(xs.mean()), float(ys.mean()), int(len(xs))


def bottom_pixel(mask):
    """Lowest image row of the mask (the object's table contact)."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    row = int(ys.max())
    columns = xs[ys >= row - 2]
    return float(columns.mean()), float(row)


def camera_basis(camera=FRONT_CAMERA):
    eye = np.asarray(camera["eye"], dtype=float)
    target = np.asarray(camera["target"], dtype=float)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, right, up, forward


def backproject(u, v, table_z=TABLE_Z, camera=FRONT_CAMERA):
    """Pixel -> world point on the table plane."""
    eye, right, up, forward = camera_basis(camera)
    focal = (HEIGHT / 2.0) / np.tan(np.radians(camera["fovy"]) / 2.0)
    dx = (u + 0.5 - WIDTH / 2.0) / focal
    dy = -(v + 0.5 - HEIGHT / 2.0) / focal
    direction = right * dx + up * dy + forward
    if abs(direction[2]) < 1e-9:
        return None
    t = (table_z - eye[2]) / direction[2]
    if t <= 0:
        return None
    return eye + t * direction


def detect_cup(image, table_z=TABLE_Z):
    """Return the cup centre in world coordinates, or None.

    The silhouette centre at mid-height backprojects to the cup axis. The blob
    centroid and the bottom edge are both ~25 mm off because the camera sees a
    cylinder, not a flat disc.
    """
    mask = color_mask(image, "green")
    ys, xs = np.where(mask)
    if len(xs) < 40:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    mid = int(round((y0 + y1) / 2.0))
    row = xs[(ys >= mid - 1) & (ys <= mid + 1)]
    if len(row) == 0:
        return None
    u = (float(row.min()) + float(row.max())) / 2.0
    return backproject(u, float(mid), table_z + 0.038)


def detect_tray(image):
    """Return the tray centre in world coordinates, or None."""
    mask = color_mask(image, "blue")
    blob = largest_blob(mask, min_pixels=200)
    if blob is None:
        return None
    return backproject(blob[0], blob[1])


def describe(image):
    """Convenience for logs and tests."""
    cup = detect_cup(image)
    tray = detect_tray(image)
    return {
        "cup_m": None if cup is None else cup.tolist(),
        "tray_m": None if tray is None else tray.tolist(),
    }

"""Camera payload helpers shared by the vision check and the gray-out.

The WebUI sends each camera either as a base64 string (sometimes a data URL) or
as raw JPEG bytes with a marker in front. Edits must give back the SAME kind of
payload, so the relay forwards what the service expects.
"""

from __future__ import annotations

import base64
import io

import numpy as np

from demos.pipeline.recorder import JPEG_SOI, jpeg_bytes  # noqa: F401  (re-exported)

try:  # PIL is needed for decoding, downscaling and editing frames
    from PIL import Image
except ImportError:  # pragma: no cover - depends on the station Python
    Image = None


def pil_available():
    return Image is not None


def decode_rgb(value):
    """Camera payload to an HxWx3 uint8 array. Raises ValueError if it is not a JPEG."""
    data = jpeg_bytes(value)
    if data is None or Image is None:
        raise ValueError("cannot decode camera payload")
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)


def encode_jpeg(rgb, quality=90):
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def encode_like(original, rgb, quality=90):
    """Encode ``rgb`` as a JPEG and wrap it the way ``original`` was wrapped."""
    jpeg = encode_jpeg(rgb, quality)
    if isinstance(original, (bytes, bytearray)):
        start = bytes(original[:64]).find(JPEG_SOI)
        return bytes(original[:max(start, 0)]) + jpeg
    prefix = ""
    if isinstance(original, str) and original.startswith("data:") and "," in original:
        prefix = original.split(",", 1)[0] + ","
    return prefix + base64.b64encode(jpeg).decode("ascii")


def downscale_b64(value, max_side):
    """A base64 JPEG string whose longest side is at most ``max_side`` pixels.

    Without PIL the original frame is returned unchanged (bigger and slower, but
    still valid).
    """
    data = jpeg_bytes(value)
    if data is None:
        raise ValueError("cannot read camera payload")
    if Image is None:
        return base64.b64encode(data).decode("ascii")
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode("ascii")

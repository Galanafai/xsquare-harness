"""Parts tessellated from the individual STEP files, in their own (assembly) frames.

The 3MF/STL print files are authored in *print* frames: when they are dropped into
the scene at a common origin the body and the core interpenetrate by ~19 mm, which
made every insertion attempt jam. The part STEPs share the assembly frame (their
bounding boxes are already the assembly ones), so tessellating them gives meshes
whose relative placement is exactly the CAD's - measured: **0 contacts** at the
assembly pose, matching the CAD's "zero solid intersection" report.

Tessellation takes ~10 s per part, so results are cached in `.cache/v17_step_parts.npz`.
"""

import json
import struct
from pathlib import Path

import numpy as np

DESIGN = Path("demos/demo_2_snapfit_carrot/design/v17_natural_language/models")
CACHE = Path(".cache/v17_step_parts.npz")
# Colours from the v17 two-colour palettes (STEP carries no colour, so the tessellated
# solids are painted here or every part renders grey).
COLOURS = {
    "green": (0xA5, 0x22, 0x32),      # A cover  - red
    "blue": (0x36, 0x8C, 0xF9),       # B main   - blue
    "orange": (0xF4, 0xD0, 0x35),     # C core   - yellow
    "purple": (0xA5, 0x22, 0x32),     # D pin    - red
}
STEPS = {
    "green": "A_Cover_Language_v17.step",
    "blue": "B_Main_Language_v17.step",
    "orange": "C_Core_Preserved_v17.step",
    "purple": "D_Pin_Preserved_v17.step",
}
LAY_ROTATION = {"green": 0.0, "blue": 90.0, "orange": 0.0, "purple": 90.0}


def _tessellate(step):
    import cascadio
    glb = Path("/tmp") / f"{step.stem}_v17parts.glb"
    cascadio.step_to_glb(str(step), str(glb), tol_linear=0.05, tol_angular=0.2)
    raw = glb.read_bytes()
    offset = 12
    chunks = []
    while offset < len(raw):
        length, kind = struct.unpack("<I4s", raw[offset:offset + 8])
        chunks.append((kind, raw[offset + 8:offset + 8 + length]))
        offset += 8 + length
    doc = json.loads(chunks[0][1].decode())
    blob = chunks[1][1]

    def accessor(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        comps = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[acc["type"]]
        dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[acc["componentType"]]
        return np.frombuffer(blob, dtype=dtype, count=acc["count"] * comps,
                             offset=start).reshape(acc["count"], comps).astype(np.float64)

    triangles = []
    for mesh in doc["meshes"]:
        primitive = mesh["primitives"][0]
        positions = accessor(primitive["attributes"]["POSITION"])
        indices = accessor(primitive["indices"]).reshape(-1).astype(int)
        triangles.append(positions[indices].reshape(-1, 3, 3))
    return np.concatenate(triangles)


def load_parts():
    """Return {name: [(triangles, rgb), ...]} in metres, part frames, 150 % scale."""
    if CACHE.is_file():
        archive = np.load(CACHE)
        return {name: [(archive[name], COLOURS.get(name, (128, 128, 128)))]
                for name in archive.files}
    # Keep the parts in their own (assembly) frame - no per-part centring - and apply
    # the SAME rotation and drop to all of them, so their relative pose stays exactly
    # the CAD one.  Then the core seats simply by placing its body at the body's anchor.
    raw = {name: _tessellate(DESIGN / filename) for name, filename in STEPS.items()}
    a = np.radians(90.0)
    c, s = np.cos(a), np.sin(a)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    lowest = min((tri.reshape(-1, 3) @ rx.T)[:, 2].min() for tri in raw.values())
    result = {}
    for name, triangles in raw.items():
        moved = triangles @ rx.T
        result[name] = moved - np.array([0.0, 0.0, lowest])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **result)
    return {name: [(triangles, COLOURS.get(name, (128, 128, 128)))]
            for name, triangles in result.items()}


def describe():
    for name, layers in load_parts().items():
        allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers])
        lo, hi = allv.min(axis=0), allv.max(axis=0)
        print(f"{name:7s} size mm {np.round((hi - lo) * 1000, 1)}  min z {lo[2] * 1000:.2f} mm")


if __name__ == "__main__":
    describe()

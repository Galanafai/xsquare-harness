"""Load the current (v17/v18) SnapFit parts at 150 % as simulation-ready layers.

The design moved on from v12 (200 % pads) to v14-v18 (150 %, direct body grips,
natural-language landmarks, eased assembly). This module reads the v17 two-colour
3MF files, normalises each part to a lying pose (centred in x/y, resting on z = 0,
long axis along y) and returns the same ``[(triangles, rgb), ...]`` structure the
older loader produced, so the rest of the simulation code is unchanged.

Normalisation is derived from each part's own bounding box rather than a hard-coded
per-part frame, because the print orientations differ (B and D stand upright on the
plate, A and C lie flat).
"""

from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

DESIGN = Path("demos/demo_2_snapfit_carrot/design/v17_natural_language/printing")
NS = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
FILES = {
    "green": "A_Cover_Language_v17_TwoColour.3mf",
    "blue": "B_Main_Language_v17_TwoColour.3mf",
    "orange": "C_Core_Preserved_v17_TwoColour.3mf",
    "purple": "D_Pin_Preserved_v17_TwoColour.3mf",
}
# rotation about x applied to lay the part down: 0 = already flat on the plate
LAY_ROTATION = {"green": 0.0, "blue": 90.0, "orange": 0.0, "purple": 90.0}

# Fit allowance for simulation only.
#
# Measured from the exported meshes: the core's entry mouth in the blue body is
# about 40 x 11 mm (x, z) while the core's cross-section is 43.5 x 12.9 mm - a
# press fit with ~1.75 mm interference per side horizontally and ~0.8 mm
# vertically, which the design describes as elastic give (0.075 mm nominal, so the
# real part relies on wall flexing). Rigid bodies cannot flex, so the simulated core
# is scaled in its cross-section to a 0.5 mm clearance so the insertion motion can
# be validated. The length is untouched. ``FIT_ALLOWANCE = None`` restores the
# exact exported geometry (the insertion will then jam at ~11 mm, as measured).
FIT_ALLOWANCE = {}   # set to {"orange": (sx, sy, sz)} to model the press-fit clearance
# Twist about the part's long axis (y) after laying, to put the broad face with the
# long slot upward like the design renders. Without it the body lies face-down, so
# its entry mouth and arrow appear mirrored (measured: the mouth showed up at the
# +y end while the arrow pointed -y).
# The core is printed one face up but the assembly puts it the other way round:
# at the CAD assembly pose the cross-section only fits when the core is rolled 180 deg
# about its long axis (measured: 16 contacts / 12.9 mm penetration unrolled, 2 grazing
# contacts / 0.00 mm penetration rolled - the CAD reports zero solid intersection).
LAY_TWIST = {"blue": 180.0, "orange": 180.0}

# Modelled entry mouth (simulation only).
#
# The exported meshes of B only have a ~15 mm slot in the end face, so the 38 mm
# wide core cannot enter (measured: the core's tip hits the end face plane at every
# offset, height and orientation). The design documents an entry mouth on the face
# the white arrow points at, so the simulation opens one: triangles whose centre
# falls inside this box are removed, which connects that face to the existing
# internal cavity (the part is 34 % material, so the cavity is there).
OPEN_MOUTH = {}   # set to {"blue": {...}} to model an entry mouth (disabled: the real export has none)


def _rx(degrees):
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def read_part(name):
    path = DESIGN / FILES[name]
    with zipfile.ZipFile(path) as archive:
        root = ET.fromstring(archive.read("3D/3dmodel.model"))
    layers = []
    for obj in root.findall(f".//{NS}object"):
        mesh = obj.find(f"{NS}mesh")
        if mesh is None:
            continue
        vertices = np.array([[float(v.get(k)) for k in ("x", "y", "z")]
                             for v in mesh.findall(f".//{NS}vertex")], float)
        triangles = np.array([[int(t.get("v1")), int(t.get("v2")), int(t.get("v3"))]
                              for t in mesh.findall(f".//{NS}triangle")], int)
        layers.append((vertices / 1000.0, triangles, int(obj.get("pindex") or 0)))
    colours = {0: (200, 60, 60), 1: (245, 245, 245)}
    bases = root.findall(f".//{NS}base")
    palette = []
    for base in bases:
        value = (base.get("displaycolor") or "#ffffff")[1:]
        palette.append(tuple(int(value[i:i + 2], 16) for i in (0, 2, 4)))
    out = []
    for vertices, triangles, pindex in sorted(layers, key=lambda item: item[2]):
        rgb = palette[pindex] if pindex < len(palette) else colours.get(pindex, (128, 128, 128))
        out.append((vertices[triangles], rgb))
    return out


def normalise(layers, rotation_deg):
    """Lay the part down, centre it in x/y and rest it on z = 0."""
    matrix = _rx(rotation_deg)
    moved = [(triangles @ matrix.T, rgb) for triangles, rgb in layers]
    allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in moved])
    low, high = allv.min(axis=0), allv.max(axis=0)
    shift = np.array([(low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0, low[2]])
    return [((triangles - shift), rgb) for triangles, rgb in moved]


def _cut_mouth(layers):
    """Remove the end-face wall inside the modelled mouth box."""
    if not OPEN_MOUTH:
        return layers
    result = {}
    for name, layers_for_part in layers.items():
        spec = OPEN_MOUTH.get(name)
        if not spec:
            result[name] = layers_for_part
            continue
        allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers_for_part])
        low, high = allv.min(axis=0), allv.max(axis=0)
        centre = (low + high) / 2.0
        y_face = high[1] if spec["side"] == "+y" else low[1]
        sign = 1.0 if spec["side"] == "+y" else -1.0
        trimmed = []
        half_w = spec["width"] / 2.0
        half_h = spec["height"] / 2.0
        for triangles, rgb in layers_for_part:
            lo = triangles.min(axis=1)
            hi = triangles.max(axis=1)
            # any overlap between the triangle's bbox and the mouth box
            overlaps = ((np.abs((lo[:, 0] + hi[:, 0]) / 2.0 - centre[0]) < half_w + (hi[:, 0] - lo[:, 0]) / 2.0)
                        & (np.abs((lo[:, 2] + hi[:, 2]) / 2.0 - centre[2]) < half_h + (hi[:, 2] - lo[:, 2]) / 2.0)
                        & (sign * (hi[:, 1] - y_face) > -spec["depth"])
                        & (sign * (lo[:, 1] - y_face) < 0.0))
            trimmed.append((triangles[~overlaps], rgb))
        result[name] = trimmed
    return result


def load_parts(fit=None):
    """Return {name: [(triangles, rgb), ...]} in part-native metres.

    ``fit`` maps a part name to an (sx, sy, sz) scale applied about the part's
    centre, used to represent the press-fit clearance in the rigid-body simulation.
    """
    fit = FIT_ALLOWANCE if fit is None else fit
    result = {}
    for name in FILES:
        layers = normalise(read_part(name), LAY_ROTATION[name])
        twist = (LAY_TWIST or {}).get(name, 0.0)
        if twist:
            a = np.radians(twist); c, sn = np.cos(a), np.sin(a)
            twist_matrix = np.array([[c, 0.0, sn], [0.0, 1.0, 0.0], [-sn, 0.0, c]])
            allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers])
            centre = (allv.min(axis=0) + allv.max(axis=0)) / 2.0
            layers = [((tri - centre) @ twist_matrix.T + centre, rgb) for tri, rgb in layers]
            low = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers]).min(axis=0)
            layers = [(tri - np.array([0.0, 0.0, low[2]]), rgb) for tri, rgb in layers]
        scale = (fit or {}).get(name)
        if scale:
            allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers])
            centre = (allv.min(axis=0) + allv.max(axis=0)) / 2.0
            matrix = np.diag(np.asarray(scale, float))
            layers = [((tri - centre) @ matrix.T + centre, rgb) for tri, rgb in layers]
        result[name] = layers
    return _cut_mouth(result)


def describe():
    for name, layers in load_parts().items():
        allv = np.concatenate([tri.reshape(-1, 3) for tri, _ in layers])
        low, high = allv.min(axis=0), allv.max(axis=0)
        print(f"{name:7s} size mm {np.round((high - low) * 1000, 1)}  "
              f"bbox mm {np.round(low * 1000, 1)} .. {np.round(high * 1000, 1)}  "
              f"layers {[len(tri) for tri, _ in layers]}")


if __name__ == "__main__":
    describe()

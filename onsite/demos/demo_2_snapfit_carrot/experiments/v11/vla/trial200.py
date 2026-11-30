"""Load the two material volumes of each v12 trial part."""
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .run import DESIGN, PRINT_FRAMES

DESIGN_V12 = DESIGN.parent / "v12_trial200"


def load_parts(design_override=None):
    """Load the four v12 parts as (triangles, rgb) layers in part-native frames.

    ``design_override`` maps a part index (0=A, 1=B, 2=C, 3=D) to an alternative
    3MF, so a modified part (e.g. the v13 side-wall markers) can be swapped in
    without touching the rest of the set.
    """
    # 3MF print bed translations, followed by the scaled v11 print-to-native
    # rotation and origin. The v12 input coordinates are already full size.
    offsets = ((128, 128, 0), (128, 128, 0), (128, 128, 0), (128, 128, 0))
    files = sorted((DESIGN_V12 / "printing/full_set").glob("*TwoColour.3mf"))
    override = design_override or {}
    for index, (file, offset, (axes, signs, shift)) in enumerate(
            zip(files, offsets, PRINT_FRAMES, strict=True)):
        if index in override:
            file = Path(override[index])
        with ZipFile(file) as archive:
            root = ET.fromstring(archive.read("3D/3dmodel.model"))
        if root.attrib.get("unit") != "millimeter":
            raise ValueError(f"Unexpected 3MF unit in {file.name}")
        palette = [tuple(bytes.fromhex(base.attrib["displaycolor"][1:7]))
                   for base in root.findall(".//{*}base")]
        layers = []
        for obj in root.findall(".//{*}object"):
            mesh = obj.find("{*}mesh")
            if mesh is None:
                continue
            vertices = np.array([[float(v.attrib[key]) for key in "xyz"]
                                 for v in mesh.findall(".//{*}vertex")])
            faces = np.array([[int(t.attrib[key]) for key in ("v1", "v2", "v3")]
                              for t in mesh.findall(".//{*}triangle")])
            native = ((vertices - offset - 2*np.array(shift)) * signs)[:, np.argsort(axes)] / 1000
            layers.append((native[faces], palette[int(obj.attrib["pindex"])]))
        if len(layers) != 2:
            raise ValueError(f"Expected two material volumes in {file.name}")
        yield layers

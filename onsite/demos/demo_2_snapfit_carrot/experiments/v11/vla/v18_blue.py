"""Load the final v18 blue shell's printable material volumes for rendering."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .v17_parts import NS, normalise

BLUE_PROJECT = (
    Path(__file__).resolve().parents[3] / "design" / "v18_face_marks" / "H2C_projects"
    / "H2C_v18_Plate2_B_Main_150pct.3mf"
)
PRODUCTION_PATH = "{http://schemas.microsoft.com/3dmanufacturing/production/2015/06}path"


def load_blue_visual():
    """Apply component transforms, leaving slicer bed placement out of the scene."""
    with ZipFile(BLUE_PROJECT) as archive:
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
        settings = ET.fromstring(archive.read("Metadata/model_settings.config"))
        palette = json.loads(archive.read("Metadata/project_settings.config"))["filament_colour"]
        build = model.find(f"{NS}build/{NS}item")
        part_id = build.attrib["objectid"]
        assembly = model.find(f".//{NS}object[@id='{part_id}']")
        material = settings.find(f"./object[@id='{part_id}']")
        layers = []
        for component in assembly.findall(f"{NS}components/{NS}component"):
            object_id = component.attrib["objectid"]
            source = ET.fromstring(archive.read(component.attrib[PRODUCTION_PATH].lstrip("/")))
            mesh = source.find(f".//{NS}object[@id='{object_id}']/{NS}mesh")
            vertices = np.array([[float(v.attrib[axis]) for axis in "xyz"]
                                 for v in mesh.findall(f"{NS}vertices/{NS}vertex")])
            faces = np.array([[int(t.attrib[key]) for key in ("v1", "v2", "v3")]
                              for t in mesh.findall(f"{NS}triangles/{NS}triangle")])
            pose = np.fromstring(component.attrib["transform"], sep=" ").reshape(4, 3)
            placed = (vertices @ pose[:3] + pose[3]) / 1000
            extruder = material.find(f"./part[@id='{object_id}']/metadata[@key='extruder']")
            colour = palette[int(extruder.attrib["value"]) - 1].lstrip("#")
            rgb = tuple(int(colour[i:i + 2], 16) for i in (0, 2, 4))
            # Same lying pose as the simulator's v17 shell.
            layers.append((placed[faces] * [-1, -1, 1], rgb))
    return normalise(layers, 90)

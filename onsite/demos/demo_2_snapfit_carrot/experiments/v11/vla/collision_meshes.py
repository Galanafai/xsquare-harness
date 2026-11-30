"""Build convex collision pieces from the full v12 print meshes."""
import argparse
from pathlib import Path

import numpy as np

from .run import PRINT_FRAMES
from .trial200 import DESIGN_V12


def generate(output):
    import coacd

    coacd.set_log_level("warn")
    dtype = np.dtype([("normal", "<f4", 3), ("tri", "<f4", (3, 3)), ("attr", "<u2")])
    directory = DESIGN_V12 / "printing/full_set"
    payload = {}
    for index, color in ((0, "green"), (1, "blue")):
        source = next(directory.glob(f"{'AB'[index]}_*.stl"))
        axes, signs, shift = PRINT_FRAMES[index]
        triangles = np.frombuffer(source.read_bytes(), dtype=dtype, offset=84)["tri"]
        points = ((triangles - 2*np.array(shift)) * signs)[..., np.argsort(axes)]
        vertices, inverse = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
        hulls = coacd.run_coacd(coacd.Mesh(vertices, inverse.reshape(-1, 3)),
                                threshold=.015, resolution=2500, seed=42)
        for number, (v, f) in enumerate(hulls):
            payload[f"{color}_{number:03}_v"] = v / 1000
            payload[f"{color}_{number:03}_f"] = f
        print(f"{color}: {len(hulls)} collision hulls", flush=True)
    np.savez_compressed(output, **payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)

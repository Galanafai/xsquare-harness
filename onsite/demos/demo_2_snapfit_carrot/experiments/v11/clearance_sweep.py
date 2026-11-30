"""Sweep simplified v11 fit envelopes in mm. Run with Python 3."""

import csv
import json
import math
from pathlib import Path
import struct

HERE = Path(__file__).resolve().parent
DESIGN = HERE.parent.parent / "design" / "v11"


def stl_extents(path):
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f"Unexpected binary STL size: {path.name}")
    vertices = [
        struct.unpack_from("<fff", data, 84 + 50 * triangle + 12 + 12 * vertex)
        for triangle in range(count)
        for vertex in range(3)
    ]
    return [max(axis) - min(axis) for axis in zip(*vertices)]


def guide_margin(opening, part, length, angle, offset, lost_clearance):
    # Tilt about the guide entrance. Offset acts toward the same wall as tilt.
    radians = math.radians(angle)
    return (opening - lost_clearance) / 2 - (
        offset + length * math.tan(radians) + part / (2 * math.cos(radians))
    )


def main():
    params = json.loads((DESIGN / "checks/parameters_mm.json").read_text())
    grasp = json.loads((DESIGN / "checks/grasp_checks.json").read_text())
    main_part = params["B_Main_Grasp_v11"]
    core = params["C_Core_ThroughGrip_v11"]
    pin = params["D_Pin_LongGrip_Flats_v11"]
    core_mesh = next((DESIGN / "printing").glob("C_*.stl"))
    _, core_length, core_thickness = stl_extents(core_mesh)
    print(f"Core STL length: {core_length:.3f} mm, thickness: {core_thickness:.3f} mm")

    rows = []

    def record(experiment, length, angle, offset, jaw, lost, margin):
        result = "clear" if margin > 1e-8 else "overlap" if margin < -1e-8 else "touching"
        rows.append((experiment, length, angle, offset, jaw, lost, round(margin, 4), result))

    for lost in (0, 0.2, 0.4):
        for offset in (0, 0.1, 0.25, 0.5):
            for angle in (0, 0.25, 0.5, 1, 2, 3):
                for length in (10, grasp["core_release"]["inserted_leading_length_mm"]):
                    margin = guide_margin(
                        main_part["Cavity_Gap"], core_thickness, length, angle, offset, lost
                    )
                    record("core_guide", length, angle, offset, "", lost, margin)
                margin = guide_margin(
                    core["Bore_Diameter"], pin["Shaft_Diameter"], core_thickness,
                    angle, offset, lost,
                )
                record("pin_shaft", round(core_thickness, 3), angle, offset, "", lost, margin)

    for lost in (0, 0.2, 0.4):
        for jaw in (3, 4, 4.5, 5):
            for offset in (0, 0.25, 0.5, 0.75):
                margin = (core["Pick_Slot_Width"] - lost - jaw) / 2 - offset
                record("core_jaw_slot", "", "", offset, jaw, lost, margin)

    assert len(rows) == 264
    with (HERE / "clearance_sweep.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow([
            "experiment", "engagement_mm", "tilt_deg", "offset_mm",
            "jaw_thickness_mm", "total_clearance_loss_mm", "margin_mm", "result",
        ])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} scenarios")


if __name__ == "__main__":
    main()

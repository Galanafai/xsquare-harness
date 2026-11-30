"""Complete Demo 2 simulation on macOS.

What this runner does
---------------------
* Loads the **official X2Real G-gripper robot** (``ex001_6r.usd``, SHA-256
  pinned) through MuJoCo's OpenUSD importer: official arm/gripper meshes,
  joint limits, finger mimic geometry and wrist-camera mounting frames.
* Renders the three camera streams with MuJoCo's own offscreen renderer
  (real shading/shadows, perspective projection) instead of the flat
  software rasteriser used by ``mac_robot.py``.
* Uses the official WALLX conventions from the participant API guide:
  absolute base-frame pose, ``Rz(yaw) Ry(pitch) Rx(roll)`` Euler angles,
  G-gripper range ``[0, 1.526]`` and the 6-frames-per-cycle execution budget.
* Supports the documented RTC continuation loop (``use_rtc``,
  ``inference_delay``, ``prev_action_chunk``) which the plain relay does not
  cover, and can optionally route requests through ``demos/harness.py``.
* Scores what actually happened: part lift, finger contact, gripper stall
  (fingers blocked by the object), IK/tracking error and TCP-to-part distance.

Examples
--------
Preview (no network, ~10 s)::

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
      --preview --two-parts --out /tmp/sim-preview --video

Live single-part run with RTC::

    participant-guide/.venv/bin/python -m \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.sim_robot \
      --two-parts --chunks 3 --guide-key API_Tutorial_and_User_Guide.docx \
      --out /tmp/sim-live --video

Through the local relay (a second terminal runs ``demos/harness.py``)::

    ... sim_robot --relay ws://127.0.0.1:8001 --chunks 3 --out /tmp/sim-relay
"""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter
import zlib
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from websockets.asyncio.client import connect

from demos.harness import MAX_FRAME_BYTES, WALLX_URL, pack, unpack, validate_request
from .run import ARMS, headers, rotation
from .blue_grasp_feedback import BlueGraspFeedback
from . import blue_cv
from .trial200 import load_parts
from .v17_parts import load_parts as load_v17_parts
from .v17_step_parts import load_parts as load_step_parts
from .v18_blue import BLUE_PROJECT, load_blue_visual
from . import fisheye as fisheye_projection

SIDES = ("left", "right")
TABLE = .24
# Official G-jaw constants (manaenv/assets/robots/ex001_6r.py):
#   EE -> TCP in the gripper frame, API gripper range and simulated drive range.
# The WALLX wire pose is the *gripper base link* pose (the frame x2real calls the
# EE frame and hands to IK); the TCP is that frame plus this offset. Publishing
# the fingertip instead shifts every observation by 217 mm and makes the model
# chase a pose the wrist cannot reach.
TCP = np.array([.217, 0, -.01])
# One WALLX action row is executed over 33.7 ms (API guide: row_dt_s = 0.0337,
# six rows per cycle = 0.2 s). The physics timestep is 1 ms, so a row is 34 physics
# steps. This was a hard-coded ``step(17)`` - correct for the old 2 ms timestep,
# but it made the simulated arm execute every chunk at twice the model's rate
# after the timestep was lowered to 1 ms for contact stability.
FRAME_DT_S = 0.0337
# Cover hinge: the v12 assembly transform is a 180 deg turn about the vertical
# axis through the midpoint of its translation, i.e. (6.733, 0) mm.
HINGE_PIVOT = np.array([.006733, 0.0])
COVER_OPEN = -np.radians(75.0)
# v17/v18 A/B integral post, measured in the STEP assembly frame: the post axis
# is vertical at (0, -67.5) mm, the post top at z = 28.7 mm.  The full-assembly
# scene shifts every part mesh by -V17_POST so this point is the world origin of
# the A/B hinge mount.
V17_POST = np.array([0.0, -0.0675, 0.0])
V17_BLUE_LIFT = 0.030
V17_HINGE_OPEN = -np.pi / 2.0
V17_CORE_PULL = 0.090
V17_PIN_PULL = 0.045
V17_CORE_START = 0.040
V17_PIN_START = 0.020
V17_ASSEMBLY_YAW = -np.pi / 2.0
# The core slides along the body-local +Z into its guide (assembly transform is a
# pure translation of +13 mm), and the integrated pin slides along its own axis:
# its assembly transform is a 90 deg turn about X mapping local +Z to body +Y.
CORE_ASSEMBLY_XYZ = np.array([0.0, 0.0, 0.013])
PIN_ASSEMBLY_XYZ = np.array([0.0, -0.0372, -0.060])
PIN_ASSEMBLY_QUAT = np.array([0.7071068, 0.7071068, 0.0, 0.0])   # w x y z


# Reference arrow direction of each part, in the part's own frame. Measured from
# the white material volume: the arrow is the small (24-triangle) component, its
# tip is the end that collapses to a single vertex.
#   A_Cover  z 28.0..52.0, width 4.0 -> 0.0  -> +z
#   B_Main   z 28.0..52.0, width 1.4 -> 0.0  -> +z
#   C_Core   z -83.3..-59.3, width 0.0 -> 2.8 -> -z   (opposite to the others)
#   D_Pin    z 19.8..26.2, width 0.9 -> 0.0 -> +z
ARROW_LOCAL = {"green": (0.0, 0.0, 1.0), "blue": (0.0, 0.0, 1.0),
               "orange": (0.0, 0.0, -1.0), "purple": (0.0, 0.0, 1.0)}
# Yaw that makes every part's arrow point along world +y (toward the left arm)
# once laid down with Rx(90): local +z maps to -y, so those parts need 180 deg;
# C_Core already points -z, which maps to +y.
ARROW_YAW = {name: (0.0 if direction[2] < 0 else np.pi) for name, direction in ARROW_LOCAL.items()}


def rotation_matrix(roll=0.0, pitch=0.0, yaw=0.0):
    """Rz(yaw) Ry(pitch) Rx(roll), matching the CLI's rpy convention."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def lying_quat(yaw=0.0):
    """Quaternion for the parts lying on the table, rotated by ``yaw`` about world +z.

    The parts are printed standing and laid down with Rx(90); the v12 reference
    arrow sits on the top face pointing along the part's local +z, which Rx(90)
    maps to world -y. ``yaw = 180`` turns it so the arrow faces the other arm.
    """
    half = yaw / 2.0
    q_yaw = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    q_lie = np.array([0.70710678, 0.70710678, 0.0, 0.0])
    w1, x1, y1, z1 = q_yaw
    w2, x2, y2, z2 = q_lie
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
CORE_START_MM = -69.0
GUIDE_PULL_MM = 50.0    # how far the core starts pulled out of the body's mouth
# Two-arm held body: the right arm clamps the blue body, the left arm carries the
# core in and pushes it home. The core is held at its centre of mass, so the hand
# must still be outside the mouth at the hand-off pose: 90 mm of pull-out leaves
# the grip point ~14 mm clear of the mouth face (grip is 66 mm behind the core's
# leading end).
HELD_PULL_MM = 90.0
PIN_START_MM = -25.0
GRIPPER_API_MAX = 1.526
GRIPPER_SIM_OPEN = 1.89
MIMIC_OFFSET_DEG = 4.1827
# Hardware limits from the official SDK URDF (urdf/quanta_x1/ex001_robot.urdf):
#   arm joints 1-3  effort 30 N.m, joints 4-6  9 N.m
#   gripper drive   effort 10 N.m, fingers     20 N (prismatic)
# The finger pad sits roughly 70 mm from its joint, so 20 N at the pad is about
# 1.4 N.m at the finger joint. Using the URDF numbers keeps the simulated grip
# strength honest instead of "as strong as the solver allows".
ARM_EFFORT = (30.0, 30.0, 30.0, 9.0, 9.0, 9.0)
GRIPPER_DRIVE_EFFORT = 10.0
GRIPPER_FINGER_FORCE = 20.0
FINGER_EFFORT = 1.4
# Two force profiles:
#   hardware     - the URDF effort limits above (what the real arm can do)
#   official-sim - what the official x2real Isaac config uses: arm effort_limit
#                  200, gripper drive 500, mimic fingers with no limit. Those are
#                  simulation conveniences, not hardware, but they are the numbers
#                  the reference stack runs with.
FORCE_PROFILE = os.environ.get("SNAPFIT_FORCE_PROFILE", "hardware")
# Gravity feedforward on the arm joints (position-controlled arms do this in the
# real controller; without it the servo hunts against the arm's own weight).
GRAVITY_COMP = os.environ.get("SNAPFIT_GRAVITY_COMP", "1") != "0"
if FORCE_PROFILE == "official-sim":
    ARM_EFFORT = (200.0,) * 6
    GRIPPER_DRIVE_EFFORT = 60.0
    FINGER_EFFORT = 12.0
MIMIC_SCALE = -.5
EX001_SHA = "8e263854dcb0b7e1c2fb08ccf831488d1722543f01e629e4fafa7e8098caacb4"
ROOT = Path(__file__).resolve().parents[5]
ASSET_CACHE = Path(os.environ.get("SNAPFIT_ASSET_CACHE", ROOT / ".cache" / "snapfit-assets"))
DEFAULT_USD = ASSET_CACHE / "ex001_6r.usd"
# v13: the white pad moved to two side-wall marker plates at the centre of mass.
MARKED_BODY = Path(os.environ.get(
    "SNAPFIT_MARKED_BODY",
    ROOT / "demos/demo_2_snapfit_carrot/design/v13_marked/B_Main_Trial200_v13_marked_TwoColour.3mf"))
WIDTH, HEIGHT = 640, 480
VIEWS = ("front", "closeup", "left_wrist", "right_wrist")
# The WALLX observation accepts exactly these three streams. The extra ``closeup``
# render is for humans only: sending it makes the service reject the whole request
# (measured: ``unexpected_view: ["closeup"]`` for ``ex_normal/gripper-G``).
API_VIEWS = ("front", "left_wrist", "right_wrist")

# Approximate room/workcell so wrist views do not look into an empty void.
FLOOR_RGBA = ".30 .29 .28 1"
WALL_RGBA = ".44 .43 .42 1"
TABLE_RGBA = ".47 .45 .42 1"
METAL_WHITE = ".80 .80 .81 1"
PLASTIC_WHITE = ".88 .88 .88 1"
DARK_JOINT = ".20 .20 .22 1"
FINGER = ".055 .058 .062 1"


def usd_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_usd(explicit=None):
    candidates = [explicit, os.environ.get("SNAPFIT_USD"), DEFAULT_USD]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate).expanduser()
        if path.is_file():
            digest = usd_sha256(path)
            if digest != EX001_SHA:
                raise ValueError(f"{path} is not the pinned official G-gripper USD ({digest})")
            return path
    raise SystemExit(
        "Official G-gripper USD not found.\n"
        "Run: python -m demos.demo_2_snapfit_carrot.experiments.v11.vla.fetch_official_assets\n"
        f"or pass --usd /path/to/ex001_6r.usd (SHA-256 {EX001_SHA})"
    )


def quat_from_matrix(matrix):
    t = np.trace(matrix)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        w, x, y, z = s / 4, (matrix[2, 1] - matrix[1, 2]) / s, (matrix[0, 2] - matrix[2, 0]) / s, (matrix[1, 0] - matrix[0, 1]) / s
    elif matrix[0, 0] >= matrix[1, 1] and matrix[0, 0] >= matrix[2, 2]:
        s = np.sqrt(1 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2
        w, x, y, z = (matrix[2, 1] - matrix[1, 2]) / s, s / 4, (matrix[0, 1] + matrix[1, 0]) / s, (matrix[0, 2] + matrix[2, 0]) / s
    elif matrix[1, 1] >= matrix[2, 2]:
        s = np.sqrt(1 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2
        w, x, y, z = (matrix[0, 2] - matrix[2, 0]) / s, (matrix[0, 1] + matrix[1, 0]) / s, s / 4, (matrix[1, 2] + matrix[2, 1]) / s
    else:
        s = np.sqrt(1 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2
        w, x, y, z = (matrix[1, 0] - matrix[0, 1]) / s, (matrix[0, 2] + matrix[2, 0]) / s, (matrix[1, 2] + matrix[2, 1]) / s, s / 4
    return np.array([w, x, y, z])


def camera_frame(eye, target, up=(0, 0, 1)):
    """Return MuJoCo (quat, xyaxes) for a camera at eye looking at target."""
    forward = np.asarray(target, float) - np.asarray(eye, float)
    forward /= np.linalg.norm(forward)
    z = -forward
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    matrix = np.stack([x, y, z], axis=1)
    return quat_from_matrix(matrix), np.concatenate([x, y])


def fmt(values):
    return " ".join(f"{float(value):.9g}" for value in np.ravel(values))


def build(usd, out, two_parts=False, collision_meshes=None, part_y=.13, table=TABLE, hinge=False,
          four_parts=False, fixture=None, part_x=.39, probe_box=False, marked=False, blue_yaw=np.pi,
          place=None, yaw_offsets=None, place_ys=None, design="v12", guide=False, fisheye=False,
          front_head=False, blue_v18_visual=False, full_yaw=V17_ASSEMBLY_YAW):
    """Compose the MJCF scene from the official USD robot plus the v12 props."""
    imported = ET.fromstring(mj.MjSpec.from_file(str(usd)).to_xml())
    asset = imported.find("asset")
    base = imported.find("worldbody/body")
    if base is None or asset is None:
        raise ValueError("Unexpected USD import: no robot body or asset section")
    for joint in list(base.findall("joint")):
        if joint.get("type") == "free":
            base.remove(joint)
    # USD prim paths are not valid MJCF names. Bodies/joints keep the final
    # segment (the official names), meshes/geoms keep the full path sanitised so
    # visual and collision meshes of one link stay distinct.
    for node in imported.iter():
        name = node.get("name")
        if name and "/" in name:
            node.set("name", name.rsplit("/", 1)[-1] if node.tag in ("body", "joint", "site", "camera", "light")
                     else name.strip("/").replace("/", "__"))
        if node.tag == "geom":
            mesh = node.get("mesh")
            if mesh and "/" in mesh:
                node.set("mesh", mesh.strip("/").replace("/", "__"))

    model = ET.Element("mujoco", model="snapfit_sim")
    ET.SubElement(model, "compiler", angle="radian", autolimits="true")
    ET.SubElement(model, "option", timestep=".001", integrator="implicitfast", cone="elliptic",
                  impratio="4")
    visual = ET.SubElement(model, "visual")
    ET.SubElement(visual, "global", offwidth=str(WIDTH * 2), offheight=str(HEIGHT * 2))
    ET.SubElement(visual, "headlight", ambient=".18 .18 .19", diffuse=".38 .38 .38", specular=".05 .05 .05")
    ET.SubElement(visual, "map", znear=".004", zfar="12")
    assets = ET.SubElement(model, "asset")
    assets.extend(asset)
    world = ET.SubElement(model, "worldbody")

    # Room, table and lights: a plausible workcell rather than a void.
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 .05", pos="0 0 0",
                  rgba=FLOOR_RGBA, contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="wall_front", type="box", size=".02 1.8 1.1", pos="2.05 0 1.1",
                  rgba=WALL_RGBA, contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="wall_back", type="box", size=".02 1.8 1.1", pos="-1.15 0 1.1",
                  rgba=WALL_RGBA, contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="wall_left", type="box", size="1.6 .02 1.1", pos=".45 1.8 1.1",
                  rgba=WALL_RGBA, contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="wall_right", type="box", size="1.6 .02 1.1", pos=".45 -1.8 1.1",
                  rgba=WALL_RGBA, contype="0", conaffinity="0")
    ET.SubElement(world, "geom", name="table", type="box", size=".31 .42 .025", pos=f".43 0 {table - .025}",
                  rgba=TABLE_RGBA, friction="1.0 .01 .001")
    ET.SubElement(world, "light", name="key", directional="true", pos="0 0 3", dir="-.45 .25 -1",
                  diffuse=".42 .42 .42", specular=".12 .12 .12", castshadow="true")
    ET.SubElement(world, "light", name="fill", directional="true", pos="0 0 3", dir=".5 -.4 -.6",
                  diffuse=".20 .20 .22", specular=".05 .05 .05")
    ET.SubElement(world, "light", name="rim", directional="true", pos="0 0 3", dir="0 0 -1",
                  diffuse=".07 .07 .07", specular=".02 .02 .02")

    # External camera. The default sits in front of the workspace looking back,
    # which mirrors the robot's own forward direction. ``front_head`` puts the
    # camera behind the arms looking forward, like the EX001 head camera.
    if front_head:
        eye, target = np.array([.02, 0.0, .72]), np.array([.40, 0.0, .18])
        fovy = 53
    else:
        eye, target = np.array([.95, -.05, .80]), np.array([.30, -.03, .22])
        fovy = 52
    quat, _ = camera_frame(eye, target)
    body = ET.SubElement(world, "body", name="front_camera_body", pos=fmt(eye))
    ET.SubElement(body, "camera", name="front", mode="fixed", quat=fmt(quat), fovy=str(fovy))
    if blue_v18_visual:
        head_eye = np.array([.02, 0.0, .72])
        head_quat, _ = camera_frame(head_eye, np.array([.40, 0.0, .18]))
        ET.SubElement(world, "camera", name="policy_front_head", mode="fixed",
                      pos=fmt(head_eye), quat=fmt(head_quat), fovy="53")
    # Close-up of the assembly area: the wide view leaves the 150 mm parts a few
    # dozen pixels tall, which is useless for judging an insertion.
    quat, _ = camera_frame(np.array([.40, -.26, .13]), np.array([.285, -.105, .012]))
    ET.SubElement(body, "camera", name="closeup", mode="fixed", quat=fmt(quat), fovy="45")
    # Overview camera for replay video only.
    quat, _ = camera_frame(np.array([.82, -.62, .62]), np.array([.36, -.04, .17]))
    ET.SubElement(body, "camera", name="overview", mode="fixed", quat=fmt(quat), fovy="48", pos=fmt(np.array([.1, -1.05, .1])))

    # Props from the v12 two-colour 3MF geometry.
    if collision_meshes is not None:
        archive = np.load(collision_meshes)
        collision = dict(archive)
    else:
        collision = {}
    if design == "v17step":
        # Meshes tessellated from the part STEPs: they share the CAD assembly frame,
        # so placing two parts at the same anchor reproduces the real mated pose
        # (measured: zero contacts, and the core slides along the axis freely).
        by_name = load_step_parts()
        materials = [by_name["green"], by_name["blue"], by_name["orange"], by_name["purple"]]
    elif design == "v17":
        # Current design line: 150% parts, direct body grips, natural-language
        # landmarks. The loader returns a dict; the builder wants the classic
        # A/B/C/D order (green, blue, orange, purple).
        by_name = load_v17_parts()
        materials = [by_name["green"], by_name["blue"], by_name["orange"], by_name["purple"]]
    else:
        materials = list(load_parts(design_override={1: MARKED_BODY} if marked else None))
    # Prop layout. Every part is ~200 mm long along Y, so parts placed in the same
    # row need >= 210 mm of pitch; the old 1.9 * part_y offsets made orange and
    # green overlap. ``place`` selects which parts exist; the left arm's parts
    # (green, orange) sit at +part_y and the right arm's (blue, purple) at -part_y.
    if place is None:
        # Fixture / hinge scenes hold all four parts in the jig, so they must all be
        # built; table scenes default to the parts the caller asked for.
        if fixture is not None or hinge:
            place = ("blue", "green", "orange", "purple")
        elif four_parts:
            place = ("blue", "green", "orange", "purple")
        elif two_parts:
            place = ("blue", "green")
        else:
            place = ("blue",)
    place = tuple(place)
    # Pitch: blue and green sit side by side at +-part_y (220 mm apart for the
    # default part_y=0.11, which clears their 200 mm length); orange and purple
    # go one slot further out so nothing interpenetrates. The table ends at
    # +-420 mm in Y, so 3 * part_y is the last usable slot.
    catalogue = {"blue": (1, -part_y, ".24", ".06"),
                 "green": (0, part_y, ".15", ".04"),
                 "orange": (2, 3.0 * part_y, ".12", ".03"),
                 "purple": (3, -3.0 * part_y, ".06", ".02")}
    overrides = place_ys or {}
    props = []
    for name in place:
        if name not in catalogue:
            continue
        index, y, body_mass, grip_mass = catalogue[name]
        props.append((name, index, float(overrides.get(name, y)), body_mass, grip_mass))
    collidable = "green" in place and "orange" in place
    if probe_box:
        # Diagnostic cube: same contact model as the printed parts, but a shape the
        # pads can actually clamp, so friction can be measured on its own.
        # Placed clear of the printed parts so the grasp is not obstructed.
        cube = ET.SubElement(world, "body", name="probe", pos=f"{part_x} {-part_y * 2.2} .020")
        ET.SubElement(cube, "freejoint", name="probe_free")
        ET.SubElement(cube, "geom", name="probe_geom", type="box", size=".020 .020 .020",
                      mass=".050", rgba=".85 .25 .25 1", friction="1.2 .01 .001")
    blue_body = None
    actuators = ET.SubElement(model, "actuator")   # filled by the part loop and the arms
    for color, part_index, y, body_mass, grip_mass in props:
        part_shift = np.zeros(3)
        if design == "v17step":
            _mask = np.concatenate([t[0].reshape(-1, 3) for t in materials[part_index]])
            height = table - float(_mask[:, 2].min()) + 0.0005
            body_mass = f"{float(body_mass) * 0.42:.4f}"
            grip_mass = f"{float(grip_mass) * 0.42:.4f}"
        elif design == "v17":
            # 150% parts: take the drop height and the mass from the loaded mesh
            # instead of the v12 table (the v17 bodies are 27.5 mm tall, not 51 mm,
            # and weigh ~42% of the 200% ones).
            _mask = np.concatenate([t[0].reshape(-1, 3) for t in materials[part_index]])
            height = table - float(_mask[:, 2].min()) + 0.0005
            _volume_factor = 0.42
            body_mass = f"{float(body_mass) * _volume_factor:.4f}"
            grip_mass = f"{float(grip_mass) * _volume_factor:.4f}"
        else:
            height = table + {"green": .030, "blue": .019, "orange": .025, "purple": .012}.get(color, .019)
        if guide == "v17full":
            # Full v17/v18 order: A is fixed with its post up, B is a child of a
            # post mount (vertical seat slide + fold hinge), C and D ride their own
            # mating guides on B.  All four meshes come from the STEP assembly frame
            # and are shifted so the post axis is the mount origin.
            part_shift = -V17_POST
            if color == "green":
                half = full_yaw / 2.0
                part = ET.SubElement(world, "body", name=color,
                                     pos=f"{part_x} {y} {table}",
                                     quat=f"{np.cos(half):.9g} 0 0 {np.sin(half):.9g}")
            elif color == "blue":
                half = full_yaw / 2.0
                mount = ET.SubElement(world, "body", name="blue_mount",
                                      pos=f"{part_x} {y} {table}",
                                      quat=f"{np.cos(half):.9g} 0 0 {np.sin(half):.9g}")
                ET.SubElement(mount, "joint", name="blue_lift", type="slide",
                              axis="0 0 1", range=f"0 {V17_BLUE_LIFT:.9g}",
                              damping="2.0", frictionloss="2.0", armature="0.0005", stiffness="500", springref="0.03")
                ET.SubElement(mount, "joint", name="blue_hinge", type="hinge",
                              axis="0 0 1", range=f"{V17_HINGE_OPEN:.9g} 0",
                              damping="0.05", frictionloss="0.02", armature="0.0005")
                part = ET.SubElement(mount, "body", name=color, pos="0 0 0")
                blue_body = part
            else:
                pull = V17_CORE_PULL if color == "orange" else V17_PIN_PULL
                part = ET.SubElement(blue_body, "body", name=color, pos="0 0 0")
                ET.SubElement(part, "joint", name=f"{color}_slide", type="slide",
                              axis="0 1 0", range=f"{-pull:.9g} 0",
                              damping="0.2", frictionloss="0.2", armature="0.0004")
        elif hinge and color == "green":
            # The v12 cover closes on a real pivot: the CAD assembly transform is
            # a 180 deg turn about the vertical axis through (6.733, 0) mm, so the
            # cover is a child body of the main body with that hinge joint.
            part = ET.SubElement(blue_body, "body", name=color, pos=f"{HINGE_PIVOT[0]:.9g} {HINGE_PIVOT[1]:.9g} 0",
                                 quat="0 0 0 1")
            # Pivot friction: the printed cover holds its angle instead of falling
            # shut under gravity, and needs a push to close - as the real snap
            # pivot does. Without it the closure is not a manipulation task.
            ET.SubElement(part, "joint", name="cover_hinge", type="hinge", axis="0 0 1",
                          range=f"{-np.pi / 2:.9g} 0", damping="0.02", armature="0.002",
                          frictionloss="0.25", solreflimit="0.004 1",
                          solimplimit="0.95 0.99 0.001",
                          stiffness="0.02", springref="-1.3090")
        elif fixture is not None and color == "blue":
            # Fixture mode: the hinged pair is clamped in a jig above the table,
            # like the operator holding both pieces while the cover is closed.
            part = ET.SubElement(world, "body", name=color, pos=fmt(fixture[:3]), quat=fmt(fixture[3:]))
            blue_body = part
        elif fixture is not None and color in ("orange", "purple"):
            # Core and pin keep their real assembly degree of freedom: a prismatic
            # guide/hole. A negative offset is the part pulled out of the guide,
            # so the task is a measured insertion, not a teleport.
            if color == "orange":
                pos, quat, start = CORE_ASSEMBLY_XYZ, None, CORE_START_MM
            else:
                pos, quat, start = PIN_ASSEMBLY_XYZ, PIN_ASSEMBLY_QUAT, PIN_START_MM
            attributes = {"name": color, "pos": fmt(pos)}
            if quat is not None:
                attributes["quat"] = fmt(quat)
            part = ET.SubElement(blue_body, "body", **attributes)
            ET.SubElement(part, "joint", name=f"{color}_slide", type="slide", axis="0 0 1",
                          range="-0.11 0", damping="4", frictionloss="3.0",
                          armature="0.0005")
        elif guide == "table" and color == "orange":
            # Table start: the core is a free body on the table, so the robot can pick
            # it. A carriage on a prismatic guide lives under the body (built below);
            # a weld equality that starts inactive couples the core to it once the
            # robot has brought the core to the mouth.
            part = ET.SubElement(world, "body", name=color, pos=f"{part_x} {y} {height}")
            ET.SubElement(part, "freejoint", name=f"{color}_free")
        elif guide == "held_core" and color == "orange" and blue_body is not None:
            # Two-arm hold + insert: the core starts on the mating guide at the mouth
            # (pulled out 90 mm) while the body itself is free and held by the right
            # gripper. No carriage/weld: the joint is the only mating model.
            part = ET.SubElement(blue_body, "body", name=color, pos="0 0 0")
            ET.SubElement(part, "joint", name=f"{color}_slide", type="slide", axis="0 1 0",
                          range=f"{-HELD_PULL_MM / 1000:.9g} 0", damping="1.0",
                          frictionloss="1.0", armature="0.0004")
        elif guide is True and color == "orange" and blue_body is not None:
            # Assembly guide: the core is a child of the body on a prismatic joint
            # along the body's long axis, starting pulled out of the mouth. The robot
            # pushes it home, and the joint friction stands in for the fit - this is
            # the standard way to model a mating task (mesh-mesh collision cannot
            # represent a part inside a hollow shell, measured: a constant -19.22 mm).
            part = ET.SubElement(blue_body, "body", name=color, pos="0 0 0")
            ET.SubElement(part, "joint", name=f"{color}_slide", type="slide", axis="0 1 0",
                          range=f"{-GUIDE_PULL_MM / 1000:.9g} 0", damping="2.0",
                          frictionloss="2.0", armature="0.0004")
            # The product is a snap fit: once the core is close, the latch pulls it
            # the last few millimetres. Modelled as a weak position actuator that the
            # controller only enables when the core is within the snap zone.
            ET.SubElement(actuators, "position", name=f"{color}_snap", joint=f"{color}_slide",
                          kp="300", forcerange="-15 15",
                          ctrlrange=f"{-GUIDE_PULL_MM / 1000:.9g} 0")
        else:
            attributes = {"name": color, "pos": f"{part_x} {y} {height}"}
            if guide is True and color == "blue":
                # static jig body: bake the yaw into the placement
                half = blue_yaw / 2.0
                attributes["quat"] = f"{np.cos(half):.9g} 0 0 {np.sin(half):.9g}"
            part = ET.SubElement(world, "body", **attributes)
            if not (guide is True and color == "blue"):
                # In guide mode the body is held by the assembly jig (no free joint),
                # so the insertion reaction goes into the jig instead of sliding the
                # part away - the same thing a real cell would do.
                ET.SubElement(part, "freejoint", name=f"{color}_free")
            if color == "blue":
                blue_body = part
        for index, (triangles, rgb) in enumerate(materials[part_index]):
            if np.any(part_shift):
                triangles = triangles + part_shift
            vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
            name = f"{color}_{index}"
            ET.SubElement(assets, "mesh", name=name, vertex=fmt(vertices), face=fmt(faces))
            geom_name = ("prop_white" if index else "prop_blue") if color == "blue" else name
            geom_kwargs = {}
            if guide is True and color == "blue":
                # The body is the static jig in this scene: it must not collide with
                # the guided core (the mesh-mesh test reports the core as "inside" a
                # hollow shell - a constant -19 mm - and locks the joint), but it does
                # not need to collide with anything else either. The core keeps its
                # normal mask so the gripper can still push it.
                geom_kwargs = {"contype": "0", "conaffinity": "0"}
            ET.SubElement(part, "geom", name=geom_name, type="mesh", mesh=name, **geom_kwargs,
                          mass=grip_mass if index else body_mass,
                          rgba=fmt(np.r_[np.asarray(rgb) / 255, 0.0 if blue_v18_visual and color == "blue" else 1.0]),
                          friction="1.2 .01 .001")
            if collision:
                part[-1].set("contype", "0")
                part[-1].set("conaffinity", "0")
        if blue_v18_visual and color == "blue":
            for index, (triangles, rgb) in enumerate(load_blue_visual()):
                vertices, faces = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
                name = f"blue_v18_visual_{index}"
                ET.SubElement(assets, "mesh", name=name, vertex=fmt(vertices), face=fmt(faces))
                ET.SubElement(part, "geom", name=name, type="mesh", mesh=name, mass="0",
                              contype="0", conaffinity="0", rgba=fmt(np.r_[np.asarray(rgb) / 255, 1.0]))
        if collision:
            hulls = [key[:-2] for key in sorted(collision) if key.startswith(color + "_") and key.endswith("_v")]
            if not hulls:
                raise ValueError(f"Collision archive has no hulls for {color}")
            for name in hulls:
                ET.SubElement(assets, "mesh", name=name,
                              vertex=fmt(collision[name + "_v"]), face=fmt(collision[name + "_f"]))
                ET.SubElement(part, "geom", name=f"collision_{name}", type="mesh", mesh=name,
                              mass="0", friction="1.2 .01 .001")

    world.append(base)

    # TCP sites and wrist cameras inside the official gripper mounting frames.
    bodies = {node.get("name"): node for node in base.iter("body")}
    for side in SIDES:
        gripper = bodies[f"{side}_arm_gripper_base_link"]
        ET.SubElement(gripper, "site", name=f"{side}_tcp", pos=fmt(TCP), size=".002")
        # G wrist module: mounted on the gripper base, looking along the approach
        # (+X) with a downward tilt. The real unit is a 137 deg fisheye; a wide
        # perspective projection is the closest MuJoCo approximation.
        forward = np.array([1.0, 0, -.42])
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        ET.SubElement(gripper, "camera", name=f"{side}_wrist", mode="fixed", pos=".104 0 .032",
                      xyaxes=fmt(np.concatenate([right, up])), fovy="101")
        if fisheye:
            # Six 90 deg faces around the wrist optical axis. fisheye_projection.remap()
            # turns them into the 137.2 x 101 deg equidistant image the 5756
            # module actually produces.
            optical = np.stack([right, up, -forward], axis=1)
            for tag, axis, x_axis, y_axis in fisheye_projection.FACE_AXES:
                ET.SubElement(
                    gripper, "camera", name=f"{side}_wrist_cube_{tag}", mode="fixed",
                    pos=".104 0 .032",
                    xyaxes=fmt(np.concatenate([optical @ np.asarray(x_axis, float),
                                               optical @ np.asarray(y_axis, float)])),
                    fovy="90")

    # The imported gripper joints have almost no rotational inertia (the motor
    # and finger links are light), so a position servo on them is numerically
    # unstable: the solver produced a non-finite acceleration and MuJoCo's
    # autoreset then zeroed qpos and ctrl (which is why the gripper looked dead
    # and the arm occasionally jumped to zero). Armature gives them a sane
    # effective inertia.
    for joint in base.iter("joint"):
        name = joint.get("name") or ""
        if "gripper" in name:
            joint.set("armature", "0.02" if name.endswith("_gripper") else "0.002")
            joint.set("damping", "0.5")

    # Realistic materials: the USD shader inputs are empty, so colours are lost
    # by the importer. Recover the intended scheme from the mesh bindings.
    for body_element in base.iter("body"):
        name = body_element.get("name") or ""
        for geom in body_element.findall("geom"):
            geom_name = geom.get("name") or ""
            if "gripper_left_link" in geom_name or "gripper_right_link" in geom_name:
                geom.set("rgba", FINGER)
                # Rubber-like pads: the grasp is friction only, so give the pads
                # a higher coefficient than the printed PLA props.
                geom.set("friction", "2.6 .02 .001")
                geom.set("condim", "4")
                # Stiffer pad contact so a small closure produces a usable normal
                # force instead of mostly elastic give.
                geom.set("solref", "0.004 1")
                geom.set("solimp", "0.95 0.99 0.001")
            elif "gripper" in name and ("camera" in name or "camera" in geom_name):
                geom.set("rgba", DARK_JOINT)
            elif "gripper" in name:
                geom.set("rgba", PLASTIC_WHITE)
            elif "joint" in name or "motor" in geom_name:
                geom.set("rgba", DARK_JOINT)
            else:
                geom.set("rgba", METAL_WHITE)
            # Only the finger pads collide. The USD collision meshes of the arm
            # links overlap at every joint, so leaving them active welds the arm
            # to itself: measured -80 N.m of constraint force on joint 1, which
            # stops the shoulder from tracking at all.
            if "collisions" in geom_name and not name.endswith(("gripper_left_link",
                                                               "gripper_right_link")):
                geom.set("contype", "0")
                geom.set("conaffinity", "0")

    # Gripper drive: the official USD couples the drive joint to both fingers
    # with a linear mimic law. The fingers are positioned kinematically (as in
    # mac_robot.py) so the reported opening stays inside the API range; contact
    # with the object is measured from MuJoCo contact pairs instead of a
    # soft-constraint stall, which proved numerically unstable on macOS.

    if guide in ("table", "held") and blue_body is not None:
        pull = GUIDE_PULL_MM if guide == "table" else HELD_PULL_MM
        carriage = ET.SubElement(blue_body, "body", name="carriage", pos="0 0 0")
        if guide == "held":
            # Two-arm task: the fit is a real slide (joint friction = the mating
            # resistance), the body is held by the right gripper, and no snap motor
            # is present - the arm alone pushes the core home.
            ET.SubElement(carriage, "joint", name="core_slide", type="slide", axis="0 1 0",
                          range=f"{-pull / 1000:.9g} 0", damping="1.0",
                          frictionloss="1.0", armature="0.0004")
        else:
            ET.SubElement(carriage, "joint", name="core_slide", type="slide", axis="0 1 0",
                          range=f"{-pull / 1000:.9g} 0", damping="0.5",
                          frictionloss="0.3", armature="0.0004")
            ET.SubElement(actuators, "position", name="core_snap", joint="core_slide",
                          kp="300", forcerange="-15 15",
                          ctrlrange=f"{-pull / 1000:.9g} 0")
        ET.SubElement(carriage, "geom", name="carriage_geom", type="sphere", size=".002",
                      contype="0", conaffinity="0", mass=".001",
                      rgba=".47 .45 .42 1")
        # weld the core to the carriage once the robot has aligned it
        equality = ET.SubElement(model, "equality")
        ET.SubElement(equality, "weld", name="core_weld", body1="carriage", body2="orange",
                      active="false", solref="0.004 1")


    if guide == "v17full":
        # All four parts are nested in the STEP assembly pose: MuJoCo's convex
        # hulls report them as interpenetrating, while the real solids are
        # complementary.  The joints, not mesh contact, carry each mating pair.
        contact = ET.SubElement(model, "contact")
        for first in ("green", "blue", "orange", "purple"):
            for second in ("green", "blue", "orange", "purple"):
                if first < second:
                    ET.SubElement(contact, "exclude", body1=first, body2=second)
        # Only the left pads are excluded from the blue body: the closed left hand
        # reaches into the mouth to push the core.  The right gripper must be able
        # to grasp the blue body.
        for gripper_body in ("left_arm_gripper_left_link", "left_arm_gripper_right_link",
                             "left_arm_gripper_left_tip_link",
                             "left_arm_gripper_right_tip_link"):
            ET.SubElement(contact, "exclude", body1="blue", body2=gripper_body)

    if guide in ("held", "held_core"):
        # MuJoCo mesh-mesh is convex-hull based, so a nested core reports a
        # constant -19.22 mm penetration and the solid hull blocks the mouth.
        # Exclude the mating pair (the guide carries the fit) and the left
        # gripper's pads from the blue hull, because the real 44 x 14 mm mouth
        # is open and lets the closed hand reach 10 mm inside it.
        contact = ET.SubElement(model, "contact")
        ET.SubElement(contact, "exclude", body1="blue", body2="orange")
        for gripper_body in ("left_arm_gripper_left_link", "left_arm_gripper_right_link",
                             "left_arm_gripper_left_tip_link",
                             "left_arm_gripper_right_tip_link"):
            ET.SubElement(contact, "exclude", body1="blue", body2=gripper_body)

    # Arm position servos. The real X2 arm is torque-limited and compliant; a
    # kinematically pinned arm has infinite stiffness and launches light props
    # out of the workspace on any penetration. Modest PD gains keep tracking
    # tight (~mm) while letting contact forces push the arm back.
    for side in SIDES:
        for index in range(1, 7):
            ET.SubElement(actuators, "position", name=f"{side}_arm_act{index}",
                          joint=f"{side}_arm_joint{index}", kp="320", kv="28",
                          forcerange=f"-{ARM_EFFORT[index - 1]} {ARM_EFFORT[index - 1]}",
                          ctrlrange="-3.2 3.8")
    # Gripper channel: a force-limited servo on the drive joint; the fingers are
    # positioned kinematically from the mimic law in set_opening(). Driving the
    # fingers with their own servos did not close the drive joint at all, and an
    # equality mimic put the fingers outside their range, so the drive plus a
    # kinematic mimic is the model that behaves.
    for side in SIDES:
        ET.SubElement(actuators, "position", name=f"{side}_gripper_act",
                      joint=f"{side}_arm_gripper", kp="14", kv="1.0",
                      forcerange=f"-{GRIPPER_DRIVE_EFFORT} {GRIPPER_DRIVE_EFFORT}",
                      ctrlrange=f"0 {GRIPPER_SIM_OPEN}")
        # Force-limited finger servos: this is what makes the closure physical.
        # The fingers stop when the pinch reaches the force limit instead of
        # driving through the object.
        ET.SubElement(actuators, "position", name=f"{side}_finger_left_act",
                      joint=f"{side}_arm_gripper_left_joint", kp="60", kv="3",
                      forcerange=f"-{FINGER_EFFORT} {FINGER_EFFORT}", ctrlrange="-0.95 0.95")
        ET.SubElement(actuators, "position", name=f"{side}_finger_right_act",
                      joint=f"{side}_arm_gripper_right_joint", kp="60", kv="3",
                      forcerange=f"-{FINGER_EFFORT} {FINGER_EFFORT}", ctrlrange="-0.95 0.95")

    # Actuated gripper. The drive and both fingers each get a force-limited
    # position servo; the finger targets are computed from the drive angle with
    # the official mimic law. This is numerically stable (an equality constraint
    # put the fingers outside their range and welded the drive), and closing the
    # fingers applies a real, limited pinch force instead of teleporting angles.
    path = out / "scene.xml"
    ET.ElementTree(model).write(path)
    mj_model = mj.MjModel.from_xml_path(str(path))
    if marked:
        # The v13 marker plates are paint-like visual targets: the grip has to be
        # on the shell walls (which the pads mesh with), not on a 1.5 mm proud tab
        # that the tapered jaws wedge off. Measured: with the plates collidable the
        # part popped out after 11-16 mm; visual-only markers keep the shell grasp
        # that lifted 131 mm.
        for name in ("prop_white",):
            geom = mj.mj_name2id(mj_model, mj.mjtObj.mjOBJ_GEOM, name)
            if geom >= 0:
                mj_model.geom_contype[geom] = 0
                mj_model.geom_conaffinity[geom] = 0
    return mj_model


def decode_actions(reply):
    values = []
    for arm in ARMS:
        data = reply["actions"][arm]
        position, rpy, gripper = (np.asarray(data[key], dtype=float) for key in ("position", "rotation_rpy", "gripper"))
        if position.shape != (32, 3) or rpy.shape != (32, 3) or gripper.shape not in ((32,), (32, 1)):
            raise ValueError("Unexpected WALLX action shape")
        block = np.column_stack((position, rpy, gripper))
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite WALLX action")
        values.append(block)
    return values


def shift_chunk(actions, executed=6):
    """Build the RTC ``prev_action_chunk`` prefix.

    The deployed service wants one flat float32 ``[N, 14]`` array per row:
    left position/rpy/gripper followed by right position/rpy/gripper. Rows
    before ``executed`` are already on the robot, so the prefix starts at the
    next row. Do not add ``s_model``: with it the service returns
    ``cb_prefix_mismatch`` and the client has to re-anchor.
    """
    left, right = actions["left_ee"], actions["right_ee"]
    count = np.asarray(left["position"]).shape[0]
    rows = []
    for index in range(count):
        rows.append(np.concatenate([
            np.asarray(left["position"][index]).reshape(-1),
            np.asarray(left["rotation_rpy"][index]).reshape(-1),
            np.asarray(left["gripper"][index]).reshape(-1),
            np.asarray(right["position"][index]).reshape(-1),
            np.asarray(right["rotation_rpy"][index]).reshape(-1),
            np.asarray(right["gripper"][index]).reshape(-1),
        ]))
    return np.asarray(rows[executed:], dtype=np.float32)


class Robot:
    """Official G-gripper robot, props and MuJoCo renderer."""

    def __init__(self, usd, out, two_parts=False, collision_meshes=None, part_y=.13, home_y=.17,
                 table=TABLE, home_x=.27, home_z=.40, home_pitch=25.0, upright=False, hinge=False,
                 four_parts=False, fixture=None, part_x=.39, probe_box=False, marked=False,
                 blue_yaw=np.pi, place=None, yaw_offsets=None, place_ys=None, design="v12",
                 guide=False, fisheye=False, front_head=False, home_yaw=0.0, home_opening=.9,
                 blue_v18_visual=False, full_yaw=V17_ASSEMBLY_YAW):
        self.out = out
        self.table = table
        self.hinge = hinge
        self.fixture = fixture
        self.fisheye = fisheye
        self.full = guide == "v17full"
        self.model = build(usd, out, two_parts, collision_meshes, part_y, table, hinge, four_parts,
                           fixture, part_x, probe_box, marked, blue_yaw, place, yaw_offsets,
                           place_ys, design, guide, fisheye, front_head, blue_v18_visual, full_yaw)
        self.data = mj.MjData(self.model)
        # Must match what build() actually placed, otherwise a part that exists
        # but is not listed keeps its default upright pose and topples over.
        if place:
            self.props = tuple(place)
        elif four_parts:
            self.props = ("blue", "green", "orange", "purple")
        else:
            self.props = ("blue", "green") if two_parts else ("blue",)
        if four_parts:
            self.props = (("blue", "green") if two_parts else ("blue",)) + ("orange", "purple")
        self.cover = self.model.joint("cover_hinge").qposadr[0] if hinge else None
        self.slides = {name: self.model.joint(f"{name}_slide").qposadr[0]
                       for name in ("orange", "purple")
                       if fixture is not None and four_parts}
        if hinge:
            self.data.qpos[self.cover] = COVER_OPEN
        if self.full:
            self.data.qpos[self.model.joint("blue_lift").qposadr[0]] = V17_BLUE_LIFT
            self.data.qpos[self.model.joint("blue_hinge").qposadr[0]] = V17_HINGE_OPEN
            self.data.qpos[self.model.joint("orange_slide").qposadr[0]] = -V17_CORE_START
            self.data.qpos[self.model.joint("purple_slide").qposadr[0]] = -V17_PIN_START
        for name, address in self.slides.items():
            # The jig holds each part at its published start offset.
            self.data.qpos[address] = (CORE_START_MM if name == "orange" else PIN_START_MM) / 1000
        for name in self.props:
            if self.full:
                continue
            if hinge and name == "green":
                continue
            if fixture is not None and name in ("blue", "orange", "purple"):
                continue
            if guide == "held_core" and name == "orange":
                # the core is already on the mating guide at the mouth
                self.data.qpos[self.model.joint("orange_slide").qposadr[0]] = -HELD_PULL_MM / 1000
                continue
            if guide in ("table", "held"):
                # carriage pulled out to its start offset; the core itself is free
                pull = GUIDE_PULL_MM if guide == "table" else HELD_PULL_MM
                self.data.qpos[self.model.joint("core_slide").qposadr[0]] = -pull / 1000
                if guide == "table":
                    self.data.ctrl[self.model.actuator("core_snap").id] = -pull / 1000
            elif guide is True and name == "blue":
                # the jig holds it: no free joint, nothing to initialise
                continue
            elif guide and name == "orange":
                # pull the core out of the mouth to its start offset
                self.data.qpos[self.model.joint("orange_slide").qposadr[0]] = -GUIDE_PULL_MM / 1000
                self.data.ctrl[self.model.actuator("orange_snap").id] = -GUIDE_PULL_MM / 1000
                continue
            address = self.model.joint(f"{name}_free").qposadr[0]
            if upright:
                self.data.qpos[address + 3:address + 7] = [1, 0, 0, 0]
            elif design in ("v17", "v17step"):
                # The v17 loader already returns the parts lying flat and centred,
                # so only the yaw may be applied - adding the Rx(90) of the old
                # print frames stood them on end (measured: blue z 0..148 mm).
                yaw = blue_yaw if name == "blue" else ARROW_YAW.get(name, 0.0)
                yaw += (yaw_offsets or {}).get(name, 0.0)
                half = yaw / 2.0
                self.data.qpos[address + 3:address + 7] = [np.cos(half), 0.0, 0.0, np.sin(half)]
            else:
                # Turn every part's reference arrow toward the other arm.
                yaw = blue_yaw if name == "blue" else ARROW_YAW.get(name, 0.0)
                yaw += (yaw_offsets or {}).get(name, 0.0)
                self.data.qpos[address + 3:address + 7] = lying_quat(yaw)
        self.arm_qpos = np.concatenate([
            [self.model.joint(f"{side}_arm_joint{i}").qposadr[0] for i in range(1, 7)] for side in SIDES
        ])
        self.arm_dof = np.concatenate([
            [self.model.joint(f"{side}_arm_joint{i}").dofadr[0] for i in range(1, 7)] for side in SIDES
        ])
        self.joint_q = {
            side: [self.model.joint(f"{side}_arm_joint{i}").qposadr[0] for i in range(1, 7)] for side in SIDES
        }
        self.joint_dof = {
            side: [self.model.joint(f"{side}_arm_joint{i}").dofadr[0] for i in range(1, 7)] for side in SIDES
        }
        self.drive = {side: self.model.joint(f"{side}_arm_gripper").qposadr[0] for side in SIDES}
        self.gripper_act = {side: self.model.actuator(f"{side}_gripper_act").id for side in SIDES}
        self.finger_act = {side: (self.model.actuator(f"{side}_finger_left_act").id,
                                  self.model.actuator(f"{side}_finger_right_act").id) for side in SIDES}

        self.finger_right = {side: self.model.joint(f"{side}_arm_gripper_right_joint").qposadr[0] for side in SIDES}
        self.finger_left = {side: self.model.joint(f"{side}_arm_gripper_left_joint").qposadr[0] for side in SIDES}
        self.arm_act = {side: [self.model.actuator(f"{side}_arm_act{i}").id for i in range(1, 7)] for side in SIDES}
        self.dofs = {side: np.array(self.joint_dof[side], dtype=int) for side in SIDES}
        self.gravity_comp = GRAVITY_COMP
        self.opening = dict.fromkeys(SIDES, home_opening)
        self.renderer = None
        self.white_vertex_adr, self.white_vertex_num = self._white_vertices()
        self.render = self._make_renderer()
        if upright:
            mj.mj_forward(self.model, self.data)
            for name in self.props:
                if hinge and name == "green":
                    continue
                address = self.model.joint(f"{name}_free").qposadr[0]
                self.data.qpos[address + 2] -= self.lowest_vertex(name)
            mj.mj_forward(self.model, self.data)
        for side in SIDES:
            self.set_opening(side, home_opening)
            # Seed the fingers on the mimic law before the first physics step: a
            # violated equality constraint at t=0 is a large force impulse that
            # throws the whole arm off its home pose.
            drive = self.opening[side] * (GRIPPER_SIM_OPEN / GRIPPER_API_MAX)
            right = np.radians(MIMIC_OFFSET_DEG) + np.radians(MIMIC_SCALE) * np.degrees(drive)
            self.data.qpos[self.drive[side]] = drive
            self.data.qpos[self.finger_right[side]] = right
            self.data.qpos[self.finger_left[side]] = -right
            self.set_opening(side, self.opening[side])
        mj.mj_forward(self.model, self.data)
        # Neutral posture: gripper base above and behind the parts, pitched down
        # like the participant API sample (which has the wrist ~0.15 m above the
        # table). Allow a top-down starting pose for isolated grasp tests.
        for side, y in zip(SIDES, (home_y, -home_y)):
            yaw = home_yaw if side == "right" else -home_yaw
            home_orientation = rotation(np.radians([0.0, home_pitch, yaw]))
            self.ik(side, self.tcp_from_wire(np.array([home_x, y, home_z]), home_orientation),
                    home_orientation, 250)
        # The arm is servo driven now, so the home pose has to be latched into the
        # actuator targets or the servos drag it to zero before anything moves.
        for side in SIDES:
            self.set_arm_target(side, self.data.qpos[self.joint_q[side]].copy())
        self.settle(200)

    def lowest_vertex(self, name):
        """Lowest mesh vertex of a prop in the current pose (world z)."""
        low = float("inf")
        for geom in range(self.model.ngeom):
            if self.model.geom_bodyid[geom] != self.model.body(name).id:
                continue
            mesh = self.model.geom_dataid[geom]
            start = self.model.mesh_vertadr[mesh]
            count = self.model.mesh_vertnum[mesh]
            matrix = self.data.geom_xmat[geom].reshape(3, 3)
            points = self.model.mesh_vert[start:start + count] @ matrix.T + self.data.geom_xpos[geom]
            low = min(low, float(points[:, 2].min()))
        return low

    def _white_vertices(self):
        try:
            geom = self.model.geom("prop_white").id
        except KeyError:
            # Scenes without the blue body have no white grip pad.
            return 0, 0
        mesh = self.model.geom_dataid[geom]
        return self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]

    def _make_renderer(self):
        try:
            self.renderer = mj.Renderer(self.model, HEIGHT, WIDTH)
        except Exception as error:  # pragma: no cover - platform dependent
            print(f"MuJoCo renderer unavailable ({type(error).__name__}); previews disabled", flush=True)
            return None

        def render(camera):
            self.renderer.update_scene(self.data, camera=camera)
            return self.renderer.render()

        return render

    def ik(self, side, xyz, orientation, iterations, restarts=6, tolerance_mm=4.0):
        """Damped-least-squares IK with a random-restart fallback.

        A single start frequently lands in a local minimum for slanted or
        near-vertical grasps, which silently saturates the command. Restarts
        only run when the first solution misses the target.
        """
        self._ik_once(side, xyz, orientation, iterations)
        error = float(np.linalg.norm(self.data.site(f"{side}_tcp").xpos - np.asarray(xyz)) * 1000)
        if error <= tolerance_mm or restarts <= 0:
            return
        best = (error, self.data.qpos[self.joint_q[side]].copy())
        limits = np.array([self.model.joint(f"{side}_arm_joint{i}").range for i in range(1, 7)])
        # A stable seed: Python's hash() on strings is randomised per process, so
        # the same grasp point produced different IK restarts in different runs -
        # which is why an approach that repeated perfectly inside one script failed
        # every time from another (8 contacts at 21 N instead of 4 at 2.6 N).
        seed_source = f"{side}:{round(float(xyz[0]), 4)}:{round(float(xyz[1]), 4)}:{round(float(xyz[2]), 4)}"
        generator = np.random.default_rng(zlib.crc32(seed_source.encode()) % (2 ** 32))
        for _ in range(restarts):
            self.data.qpos[self.joint_q[side]] = generator.uniform(limits[:, 0], limits[:, 1])
            self._ik_once(side, xyz, orientation, iterations)
            candidate = float(np.linalg.norm(self.data.site(f"{side}_tcp").xpos - np.asarray(xyz)) * 1000)
            if candidate < best[0]:
                best = (candidate, self.data.qpos[self.joint_q[side]].copy())
            if candidate <= tolerance_mm:
                return
        self.data.qpos[self.joint_q[side]] = best[1]
        mj.mj_forward(self.model, self.data)

    def solve_ik(self, side, xyz, orientation, iterations=40):
        """Return target joint angles for a TCP pose without moving the arm.

        The existing ``ik`` writes the solution straight into ``data.qpos``,
        which teleports the arm and makes any servo loop look non-physical.
        This variant keeps the current state and hands the angles to the
        position servos instead, so the arm has to travel there.
        """
        saved = {address: self.data.qpos[address] for address in self.joint_q[side]}
        self._ik_once(side, xyz, orientation, iterations)
        solution = self.data.qpos[self.joint_q[side]].copy()
        for address, value in saved.items():
            self.data.qpos[address] = value
        mj.mj_forward(self.model, self.data)
        return solution

    def move_tcp(self, side, target, orientation, duration=1.2, opening=None,
                 tick_steps=10, tolerance_mm=1.5, record=None, settle_ticks=40):
        """Move the fingertip to ``target`` with a smooth, physically reachable path.

        A straight Cartesian line frequently crosses a wrist singularity for this
        arm: joint 4 pins at its limit and the servo cannot follow. So the motion
        is interpolated in *joint* space between the current configuration and the
        IK solution for the target - both ends are reachable by construction - and
        a short Cartesian correction finishes the last millimetres.
        """
        target = np.asarray(target, float)
        goal = self.solve_ik(side, target, orientation, iterations=200)
        start = self.data.qpos[self.joint_q[side]].copy()
        limits = np.array([self.model.joint(f"{side}_arm_joint{i}").range for i in range(1, 7)])
        goal = np.clip(goal, limits[:, 0], limits[:, 1])
        profile = _speed_profile(duration, tick_steps, self.model.opt.timestep)
        for fraction in profile:
            for address, actuator, a, b in zip(self.joint_q[side], self.arm_act[side], start, goal):
                self.data.ctrl[actuator] = float(a + (b - a) * fraction)
            if opening is not None:
                self.set_opening(side, opening)
            for _ in range(tick_steps):
                self.step(1)
                if record is not None:
                    record()
            if np.linalg.norm(self.data.site(f"{side}_tcp").xpos - target) * 1000 < tolerance_mm:
                break
        # Settle on the *precomputed* target: re-solving with few iterations
        # returns an inaccurate pose and drags the arm away instead of onto it.
        self.set_arm_target(side, goal, opening)
        for _ in range(settle_ticks):
            for _ in range(tick_steps):
                self.step(1)
                if record is not None:
                    record()
            if np.linalg.norm(self.data.site(f"{side}_tcp").xpos - target) * 1000 < tolerance_mm:
                break

    def hold(self, side, seconds, opening=None, record=None):
        """Hold the current servo targets so the arm settles."""
        steps = max(1, int(round(seconds / self.model.opt.timestep)))
        for _ in range(steps):
            if opening is not None:
                self.set_opening(side, opening)
            self.step(1)
            if record is not None:
                record()

    def set_arm_target(self, side, solution, opening=None):
        for address, actuator, value in zip(self.joint_q[side], self.arm_act[side], solution):
            self.data.ctrl[actuator] = float(value)
        if opening is not None:
            self.set_opening(side, opening)

    def ik_error_mm(self, side, xyz):
        return float(np.linalg.norm(self.data.site(f"{side}_tcp").xpos - np.asarray(xyz)) * 1000)

    def _ik_once(self, side, xyz, orientation, iterations):
        data, model = self.data, self.model
        site = model.site(f"{side}_tcp").id
        indices = self.joint_q[side]
        jpos = np.zeros((3, model.nv))
        jrot = np.zeros_like(jpos)
        dofs = self.joint_dof[side]
        limits = np.array([model.joint(f"{side}_arm_joint{i}").range for i in range(1, 7)])
        for _ in range(iterations):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            matrix = data.site_xmat[site].reshape(3, 3)
            delta = .5 * sum(np.cross(matrix[:, i], orientation[:, i]) for i in range(3))
            error = np.r_[xyz - data.site_xpos[site], .3 * delta]
            mj.mj_jacSite(model, data, jpos, jrot, site)
            jac = np.vstack((jpos, .3 * jrot))[:, dofs]
            update = jac.T @ np.linalg.solve(jac @ jac.T + .002 * np.eye(6), error)
            data.qpos[indices] = np.clip(data.qpos[indices] + np.clip(update, -.035, .035), limits[:, 0], limits[:, 1])
        mj.mj_forward(model, data)

    def set_opening(self, side, opening):
        """Command the gripper in API units [0, 1.526] through force-limited servos.

        Drive and fingers are separate position servos with a finite force
        range, so closing on an object produces a real, bounded pinch force
        instead of writing finger angles into ``qpos`` and interpenetrating.
        """
        self.opening[side] = float(np.clip(opening, 0, GRIPPER_API_MAX))
        drive = self.opening[side] * (GRIPPER_SIM_OPEN / GRIPPER_API_MAX)
        right = np.radians(MIMIC_OFFSET_DEG) + np.radians(MIMIC_SCALE) * np.degrees(drive)
        left_act, right_act = self.finger_act[side]
        self.data.ctrl[self.gripper_act[side]] = drive
        self.data.ctrl[left_act] = -right
        self.data.ctrl[right_act] = right

    def drive_measured(self, side):
        """Drive-equivalent opening (API units) actually reached."""
        return float(self.data.qpos[self.drive[side]]) * (GRIPPER_API_MAX / GRIPPER_SIM_OPEN)

    def hold_arms(self):
        """Feed the current joint targets to the arm servos."""
        for side in SIDES:
            for address, actuator in zip(self.joint_q[side], self.arm_act[side]):
                self.data.ctrl[actuator] = self.data.qpos[address]


    def step(self, count):
        # Gravity feedforward on the arm joints, the way a real position-controlled
        # arm runs. Without it the position servo hunts against the arm's own
        # weight: measured 22 mm of overshoot on a 35 mm descent and a 2.5 s climb
        # back, plus repeated 9 mm sag-and-recover cycles during the lift - which is
        # exactly the "jitter / same action repeating" seen on video.
        if self.gravity_comp:
            dofs = np.concatenate([self.dofs[side] for side in SIDES]) if hasattr(self, "dofs") else None
            for _ in range(count):
                self.data.qfrc_applied[:] = 0.0
                if dofs is not None:
                    self.data.qfrc_applied[dofs] = self.data.qfrc_bias[dofs]
                mj.mj_step(self.model, self.data)
        else:
            for _ in range(count):
                mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)

    def settle(self, count):
        self.hold_arms()
        self.step(count)

    def execute(self, actions, index, *, servo=False):
        diagnostics = {}
        for side, frames in zip(SIDES, actions):
            row = np.asarray(frames[index], dtype=float)
            wire_position = row[:3].copy()
            orientation = rotation(row[3:6])
            # Workspace guard: the model can ask for depths the wrist cannot
            # reach (it has no joint limits in context). Clamp the TCP to a
            # band above the table instead of letting IK saturate silently.
            target = self.tcp_from_wire(wire_position, orientation)
            floor = self.table + .004
            clamp = max(0.0, floor - target[2])
            target[2] = max(floor, target[2])
            joints = self.joint_q[side]
            before = self.data.qpos[joints].copy() if servo else None
            self.ik(side, target, orientation, 8)
            actual = self.data.site(f"{side}_tcp").xpos
            ik_error_mm = float(np.linalg.norm(actual - target) * 1000)
            solution = self.data.qpos[joints].copy()
            if servo:
                self.data.qpos[joints] = before
                mj.mj_forward(self.model, self.data)
            self.set_arm_target(side, solution, opening=row[6])
            diagnostics[side] = {
                "requested_ee_m": row[:3].tolist(),
                "requested_tcp_m": target.tolist(),
                "workspace_clamp_mm": float(clamp * 1000),
                "table_clamp_mm": float(clamp * 1000),
                "ik_error_mm": ik_error_mm,
            }
        # One action row is 33.7 ms of simulated time. Derive the tick count from
        # the timestep so lowering the timestep cannot silently speed the chunk up.
        self.step(max(1, int(round(FRAME_DT_S / self.model.opt.timestep))))
        return diagnostics

    def wire_pose(self, side):
        """Gripper base link pose in the robot base frame (the WALLX EE frame)."""
        body = self.data.body(f"{side}_arm_gripper_base_link")
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def tcp_from_wire(self, position, orientation):
        """Convert a commanded EE (gripper base) pose into the TCP target for IK."""
        return position + orientation @ TCP

    def grasp_contact_force(self, part):
        """Peak normal force between the finger pads and any geom of ``part``.

        Matched by *body* name: the white marker plates are separate geoms of the
        same body, so a geom-name match undercounted the pinch.
        """
        peak = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            bodies = {self.model.body(self.model.geom_bodyid[contact.geom1]).name,
                      self.model.body(self.model.geom_bodyid[contact.geom2]).name}
            if part not in bodies or not any("gripper" in name for name in bodies):
                continue
            force = np.zeros(6)
            mj.mj_contactForce(self.model, self.data, index, force)
            peak = max(peak, abs(float(force[0])))
        return peak

    def pad_contact_force(self, part):
        """Peak normal force between the finger pads and the white grasp pad."""
        peak = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = (self.model.geom(contact.geom1).name or "") + (self.model.geom(contact.geom2).name or "")
            if "prop_white" not in names or "gripper" not in names:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(self.model, self.data, index, force)
            peak = max(peak, abs(float(force[0])))
        return peak

    def grasp_centre(self, part):
        """World centre of mass of a prop (Inertial frame, not the bbox centre).

        The bbox centre of a C-section shell is a few millimetres off the real
        CoM; gripping the bbox centre leaves a moment that slowly rotates the
        part inside the pinch until it slips out.
        """
        return self.data.xipos[self.model.body(part).id].copy()

    def arrow_axis(self, part):
        """World direction of the part's printed reference arrow.

        The arrow is the small (24-triangle) component of the white material
        volume. Recovered from the model mesh at runtime, so a CAD change does not
        silently invalidate a hard-coded constant.
        """
        geom_name = "prop_white" if part == "blue" else f"{part}_1"
        geom = self.model.geom(geom_name).id
        mesh = self.model.geom_dataid[geom]
        start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
        face_start, face_count = self.model.mesh_faceadr[mesh], self.model.mesh_facenum[mesh]
        vertices = self.model.mesh_vert[start:start + count]
        faces = self.model.mesh_face[face_start:face_start + face_count]
        # connected components over shared edges, smallest component = the arrow
        parent = list(range(len(faces)))

        def find(index):
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        edges = {}
        for triangle_index, triangle in enumerate(faces):
            for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
                key = (int(min(a, b)), int(max(a, b)))
                edges.setdefault(key, []).append(triangle_index)
        for shared in edges.values():
            for first, second in zip(shared, shared[1:]):
                root_a, root_b = find(first), find(second)
                if root_a != root_b:
                    parent[root_a] = root_b
        groups = {}
        for triangle_index in range(len(faces)):
            groups.setdefault(find(triangle_index), []).append(triangle_index)
        arrow = min(groups.values(), key=len)
        points = np.unique(np.round(vertices[faces[arrow]].reshape(-1, 3), 9), axis=0)
        axis = int(np.argmax(points.max(axis=0) - points.min(axis=0)))
        low, high = points[:, axis].min(), points[:, axis].max()
        # The tip is the end that narrows to a point; the tail is a flat face. A
        # strict equality count fails (both extremes are single vertices), so
        # compare the cross-section width in a 2 mm band at each end.
        # The purple pin's arrow is only 6.4 mm long, so a fixed 2 mm band would
        # swallow most of it and the tip test would fail; scale with the length.
        band = max(0.0015, 0.12 * float(high - low))
        others = [index for index in range(3) if index != axis]

        def width(value):
            near = points[np.abs(points[:, axis] - value) < band]
            if len(near) < 2:
                return 0.0
            return float(max(near[:, index].max() - near[:, index].min() for index in others))

        tip = low if width(low) < width(high) else high
        tail = high if tip == low else low
        local = np.zeros(3)
        local[axis] = tip - tail
        local = local / np.linalg.norm(local)
        rotation = np.array(self.data.body(part).xmat).reshape(3, 3)
        return rotation @ local

    def arrow_yaw_error(self, part, target=(0.0, 1.0, 0.0)):
        """Signed yaw (rad) that would turn the arrow onto ``target`` in plan view."""
        direction = self.arrow_axis(part)
        flat = np.array([direction[0], direction[1]])
        wanted = np.array([target[0], target[1]])
        if np.linalg.norm(flat) < 1e-6:
            return 0.0
        flat = flat / np.linalg.norm(flat)
        wanted = wanted / np.linalg.norm(wanted)
        cross = flat[0] * wanted[1] - flat[1] * wanted[0]
        angle = math.atan2(cross, float(flat @ wanted))
        return float(angle)

    def reorient_part(self, part, side, target=(0.0, 1.0, 0.0), lift=0.055, record=None,
                      tolerance=math.radians(6.0)):
        """Turn a part in place so its reference arrow points along ``target``.

        Pick it up at the centre of mass, rotate the wrist about the vertical by
        the measured arrow error, put it back down and release. This is what makes
        the flow robust to a mis-oriented initial layout instead of assuming the
        parts were placed correctly.
        """
        error = self.arrow_yaw_error(part, target)
        if abs(error) <= tolerance:
            return 0.0, error
        centre = self.grasp_centre(part)
        low = self.lowest_vertex(part)
        high = self.part_centre(part)[2]
        grip_z = low + 0.5 * (high - low)
        orientation = rotation_matrix(0.0, math.radians(90.0), math.radians(90.0))
        tcp = np.array([centre[0], centre[1], grip_z])
        self.set_opening(side, 0.9)
        self.hold(side, 0.3, opening=0.9, record=record)
        self.move_tcp(side, tcp + np.array([0.0, 0.0, 0.10]), orientation,
                      duration=1.2, opening=1.526, record=record)
        self.move_tcp(side, tcp, orientation, duration=1.2, opening=1.526, record=record)
        self.hold(side, 0.8, opening=0.0, record=record)
        lifted = tcp + np.array([0.0, 0.0, lift])
        self.move_tcp(side, lifted, orientation, duration=1.0, opening=0.0, record=record)
        turn = np.array([[math.cos(error), -math.sin(error), 0.0],
                         [math.sin(error), math.cos(error), 0.0],
                         [0.0, 0.0, 1.0]])
        self.move_tcp(side, lifted, turn @ orientation, duration=1.2, opening=0.0, record=record)
        self.move_tcp(side, tcp, turn @ orientation, duration=1.0, opening=0.0, record=record)
        self.hold(side, 0.4, opening=0.0, record=record)
        self.hold(side, 0.5, opening=1.526, record=record)
        self.move_tcp(side, tcp + np.array([0.0, 0.0, 0.12]), turn @ orientation,
                      duration=1.0, opening=1.526, record=record)
        self.hold(side, 0.6, opening=1.526, record=record)
        return self.arrow_yaw_error(part, target), error

    def part_centre(self, part):
        """Centre of a prop's world bounding box."""
        body = self.model.body(part).id
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for geom in range(self.model.ngeom):
            if self.model.geom_bodyid[geom] != body:
                continue
            mesh = self.model.geom_dataid[geom]
            start = self.model.mesh_vertadr[mesh]
            count = self.model.mesh_vertnum[mesh]
            matrix = self.data.geom_xmat[geom].reshape(3, 3)
            points = self.model.mesh_vert[start:start + count] @ matrix.T + self.data.geom_xpos[geom]
            low = np.minimum(low, points.min(axis=0))
            high = np.maximum(high, points.max(axis=0))
        return (low + high) / 2

    def pregrasp(self, side, part, pitch_deg, standoff_m, opening):
        """Servo the gripper to a standoff pose along the approach axis."""
        orientation = rotation(np.array([0.0, np.radians(pitch_deg), 0.0]))
        approach = orientation @ np.array([1.0, 0, 0])
        target = self.part_centre(part) - approach * standoff_m
        for _ in range(240):
            self.ik(side, target, orientation, 40, restarts=0)
            for address, actuator in zip(self.joint_q[side], self.arm_act[side]):
                self.data.ctrl[actuator] = self.data.qpos[address]
            self.set_opening(side, opening)
            self.step(1)
        return target

    def state(self):
        result = {}
        for side, key in zip(SIDES, ARMS):
            position, orientation = self.wire_pose(side)
            result[key] = {
                "position": position.tolist(),
                "rotation_rpy": _rpy(orientation).tolist(),
                "gripper": float(np.clip(self.drive_measured(side), 0, GRIPPER_API_MAX)),
            }
        return result

    def images(self):
        if self.render is None:
            raise RuntimeError("MuJoCo renderer unavailable")
        result = {}
        for name in VIEWS:
            if self.fisheye and name.endswith("_wrist"):
                faces = [self.render(f"{name}_cube_{tag}") for tag in fisheye_projection.FACE_TAGS]
                result[name] = fisheye_projection.remap(faces)
            else:
                result[name] = self.render(name)
        return result

    def engage_core(self, check=False):
        """Couple the picked core to the guide carriage without moving it.

        The weld's ``relpose`` is set from the *current* relative pose, so engaging the
        guide does not teleport the core. The quaternion conversion used to fall back
        to the identity for relative rotations above 120 deg (trace <= 0), which
        silently snapped the core by up to 180 deg in 0.05 s - the "part jumps into
        place" seen on video. ``mju_mat2Quat`` is used instead because it handles the
        whole rotation range.
        """
        equality = self.model.equality("core_weld")
        carriage = self.data.body("carriage")
        core = self.data.body("orange")
        rotation = carriage.xmat.reshape(3, 3).T
        relative_position = rotation @ (core.xpos - carriage.xpos)
        relative_matrix = np.asarray(rotation @ core.xmat.reshape(3, 3), dtype=float).reshape(9)
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, relative_matrix)
        if check:
            # Report how far the current pose is from the intended (identity) seat
            # relative pose so a caller can refuse to weld a misaligned part.
            angle = math.degrees(2.0 * math.acos(min(1.0, abs(float(quat[0])))))
            print(f"engage: relative offset {np.linalg.norm(relative_position) * 1000:.2f} mm, "
                  f"relative angle {angle:.2f} deg", flush=True)
        self.model.eq_data[equality.id][3:6] = relative_position
        self.model.eq_data[equality.id][6:10] = quat
        self.data.eq_active[equality.id] = 1
        for _ in range(20):
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        return relative_position, quat

    def core_travel_mm(self):
        for name in ("core_slide", "orange_slide"):
            try:
                joint = self.model.joint(name)
            except KeyError:
                continue
            return float(self.data.qpos[joint.qposadr[0]]) * 1000
        raise KeyError("no core guide joint in this scene")

    def slide_travel_mm(self):
        """Core travel for either scene: table carriage (``core_slide``) or fixture guide (``orange_slide``)."""
        for name in ("core_slide", "orange_slide"):
            try:
                return float(self.data.qpos[self.model.joint(name).qposadr[0]]) * 1000
            except KeyError:
                continue
        return None

    def core_to_carriage_mm(self):
        """Distance from the core's centre to the guide carriage (table scene only)."""
        try:
            carriage = self.data.body("carriage")
        except KeyError:
            return None
        centre = np.asarray(self.data.body("orange").xpos, dtype=float)
        return float(np.linalg.norm(centre - np.asarray(carriage.xpos, dtype=float)) * 1000)

    def assist_state(self):
        """Report which model-only aids are active, so a VLA success cannot hide behind them."""
        result = {"weld_active": False, "snap_active": {}}
        try:
            result["weld_active"] = bool(self.data.eq_active[self.model.equality("core_weld").id])
        except KeyError:
            pass
        for name in ("core_snap", "orange_snap"):
            try:
                actuator = self.model.actuator(name)
            except KeyError:
                continue
            result["snap_active"][name] = bool(float(self.model.actuator_gainprm[actuator.id][0]) != 0.0)
        return result

    def disable_snap(self):
        """Make the snap actuator inert (both gain and bias, as assemble_v17.py learned)."""
        for name in ("core_snap", "orange_snap"):
            try:
                actuator = self.model.actuator(name)
            except KeyError:
                continue
            self.model.actuator_gainprm[actuator.id][0] = 0.0
            self.model.actuator_biasprm[actuator.id][1] = 0.0

    def task_progress(self):
        """Cheap per-capture progress snapshot for the v17 benchmark."""
        return {
            "core_travel_mm": self.slide_travel_mm(),
            "core_to_carriage_mm": self.core_to_carriage_mm(),
            **self.assist_state(),
        }

    def white_distance_mm(self):
        try:
            white = self.model.geom("prop_white").id
        except KeyError:
            return float("nan")          # this scene has no two-colour parts
        frame = _pose(self.data.geom_xmat[white].reshape(3, 3), self.data.geom_xpos[white])
        start, count = self.white_vertex_adr, self.white_vertex_num
        points = self.model.mesh_vert[start:start + count] @ frame[:3, :3].T + frame[:3, 3]
        tip = self.data.site("right_tcp").xpos
        return float(np.linalg.norm(points - tip, axis=1).min() * 1000)

    def hinge_axis_world(self):
        """World direction of the cover hinge axis (blue body local +Z)."""
        matrix = self.data.body("blue").xmat.reshape(3, 3)
        axis = matrix @ np.array([0.0, 0.0, 1.0])
        return axis / np.linalg.norm(axis)

    def hinge_point_world(self):
        """A point on the hinge axis (world)."""
        matrix = self.data.body("blue").xmat.reshape(3, 3)
        return self.data.body("blue").xpos + matrix @ np.array([HINGE_PIVOT[0], HINGE_PIVOT[1], 0.0])

    def cover_angle_deg(self):
        return float(np.degrees(self.data.qpos[self.cover])) if self.hinge else None

    def close_cover_by(self, delta_deg):
        """Rotate the hinge (used by the scripted verification path)."""
        if self.hinge:
            self.data.qpos[self.cover] = float(np.clip(self.data.qpos[self.cover] + np.radians(delta_deg),
                                                       *self.model.joint("cover_hinge").range))

    def part_state(self):
        result = {}
        for name in self.props:
            body = self.data.body(name)
            result[name] = {"position": body.xpos.tolist(),
                            "rotation_rpy": _rpy(body.xmat.reshape(3, 3)).tolist()}
        return result

    def contacts(self):
        pairs = set()
        for contact in self.data.contact:
            names = sorted(self.model.body(self.model.geom_bodyid[i]).name for i in (contact.geom1, contact.geom2))
            if any(name in self.props for name in names) and any("gripper" in name or "arm" in name for name in names):
                pairs.add(tuple(names))
        return sorted(pairs)


def _pose(matrix, shift):
    result = np.eye(4)
    result[:3, :3] = matrix
    result[:3, 3] = shift
    return result


def _rpy(matrix):
    return np.array([
        np.arctan2(matrix[2, 1], matrix[2, 2]),
        np.arctan2(-matrix[2, 0], np.hypot(matrix[2, 1], matrix[2, 2])),
        np.arctan2(matrix[1, 0], matrix[0, 0]),
    ])


def jpeg(image):
    import io
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


class Recorder:
    def __init__(self, robot, out, video, interval=0.35, overview=False):
        """``interval`` is a *simulated* time budget per captured frame, not ticks.

        Rendering costs ~47 ms per view (against 0.014 ms per physics step), so
        capturing every control tick made experiments 20-40x slower than the
        physics they were measuring. Storing the state cheaply and rendering on a
        time budget keeps the evidence while cutting wall-clock time.

        ``capture()`` keeps returning the most recently rendered frames when the
        budget skips a render, so callers can always build the next request: a
        VLA cycle is shorter than the budget, and handing back ``False`` made the
        second chunk read ``images.items()`` on a bool.
        """
        self.robot = robot
        self.out = out
        self.video = video
        self.interval = interval
        self.overview = overview
        self.last_capture = -1e9
        self.last_images = None
        self.trace = []
        self.initial = {name: np.array(robot.data.body(name).xpos) for name in robot.props}
        self.frames = 0

    def capture(self, command=None, stage=None, force=False, extra=None):
        now = float(self.robot.data.time)
        if not force and (now - self.last_capture) < self.interval:
            # Never hand a bool back to the caller: the VLA loop assigns this
            # straight into ``images`` and the next request needs an observation.
            return self.last_images
        self.last_capture = now
        images = self.robot.images()
        self.last_images = images
        folder = self.out / f"{self.frames:03}"
        self.frames += 1
        folder.mkdir(exist_ok=True)
        for name, image in images.items():
            (folder / f"{name}.jpg").write_bytes(jpeg(image))
        if self.video and (self.overview or self.frames == 1 or self.frames % 20 == 0):
            # The overview render alone costs ~600 ms; keep a coarse version for the
            # replay inset instead of paying it on every frame. The first capture is
            # always rendered as well: with capture-on-a-time-budget a short run has
            # only a handful of frames, and without one overview the replay had no
            # usable frame at all (encode_video used to key its frame list on it).
            overview = self.robot.render("overview")
            Image.fromarray(overview).resize((320, 240)).save(folder / "overview.jpg", quality=85)
        parts = self.robot.part_state()
        lift = {name: float((parts[name]["position"][2] - self.initial[name][2]) * 1000) for name in self.robot.props}
        record = {
            "t_s": float(self.robot.data.time),
            "state": self.robot.state(),
            "part_lift_mm": lift,
            "prop_lift_mm": lift.get("blue", 0.0),
            "right_tcp_to_white_mesh_mm": self.robot.white_distance_mm(),
            "gripper_opening": {side: self.robot.opening[side] for side in SIDES},
            "command": command,
            "stage": stage,
            "part_contacts": [list(pair) for pair in self.robot.contacts()],
        }
        if extra:
            # Task-specific progress (core travel, seat distance, weld/latch state,
            # core-to-carriage distance) for the v17 benchmark. Kept optional so the
            # scripted runners keep their old trace shape.
            record.update(extra)
        self.trace.append(record)
        return images

    def write(self):
        (self.out / "trace.json").write_text(json.dumps(self.trace, indent=2))


def _motion_weighted(folders, trace, count):
    """Pick frames evenly spaced in *motion*, not in capture index.

    Captures are written once per servo tick, so a slow approach or a servo
    settling phase produces thousands of near-identical frames while the actual
    motion happens in a few dozen. Sampling by index therefore compresses a
    minutes-long run into a slideshow of a few distinct poses - which reads as
    "the same action repeating". Sampling by distance travelled keeps the arm
    moving on screen.
    """
    if not trace or len(trace) != len(folders):
        step = max(1.0, len(folders) / count)
        return [min(int(index * step), len(folders) - 1) for index in range(count)]
    positions = np.array([frame["state"]["right_ee"]["position"] for frame in trace], float)
    lifts = np.array([max(frame.get("part_lift_mm", {"x": 0}).values()) for frame in trace], float)
    motion = np.zeros(len(trace))
    motion[1:] = (np.linalg.norm(np.diff(positions, axis=0), axis=1) * 1000
                  + 0.3 * np.abs(np.diff(lifts)))
    cumulative = np.cumsum(motion)
    if cumulative[-1] <= 0:
        step = max(1.0, len(folders) / count)
        return [min(int(index * step), len(folders) - 1) for index in range(count)]
    indices = np.searchsorted(cumulative, np.linspace(0, cumulative[-1], count)).clip(0, len(folders) - 1)
    indices[0], indices[-1] = 0, len(folders) - 1
    return [int(index) for index in indices]


def encode_video(run_dir, title):
    if not any((run_dir / f"{index:03}" / "front.jpg").exists() for index in range(1000)):
        return None
    # Sort numerically: the folders are "000".."999" then "1000".."2706", and a
    # lexicographic sort puts "1000" before "999" - which scrambled the frame order
    # and made the replay jump back and forth in time (a 15 Hz flicker). Runs
    # longer than 999 captures hit this; shorter ones looked fine.
    # Key the frame list on the camera JPEGs, not on the overview: the overview is
    # only rendered every 20th capture, so keying on it dropped almost every frame
    # of a run that captures on a time budget (24 captures -> a one-frame replay).
    folders = sorted((path.parent for path in run_dir.glob("*/front.jpg")),
                     key=lambda folder: int(folder.name))
    try:
        trace = json.loads((run_dir / "trace.json").read_text())
    except (OSError, ValueError):
        trace = None
    # Trim dead lead-in/lead-out: start on the first frame where the arm actually
    # moves and stop after the motion ends, so the replay opens on the action
    # instead of on several seconds of the servo sitting at the grasp point.
    def _trim(picks, trace):
        if not trace or len(trace) < 3:
            return picks
        positions = np.array([trace[index]["state"]["right_ee"]["position"] for index in picks], float)
        rotations = np.array([trace[index]["state"]["right_ee"]["rotation_rpy"] for index in picks], float)
        lifts = np.array([max(trace[index].get("part_lift_mm", {"x": 0}).values()) for index in picks], float)
        # angle difference wrapped to +-pi, in degrees
        delta_angle = np.degrees(np.abs(np.angle(np.exp(1j * np.diff(rotations, axis=0)))))
        motion = np.zeros(len(picks))
        motion[1:] = (np.linalg.norm(np.diff(positions, axis=0), axis=1) * 1000
                      + np.abs(np.diff(lifts))
                      + delta_angle.sum(axis=1) * 5.0)
        moving = motion > 0.35
        if not moving.any():
            return picks
        first = max(0, int(np.argmax(moving)) - 1)
        last = min(len(picks) - 1, len(moving) - int(np.argmax(moving[::-1])) + 4)
        return picks[first:last]

    # Plain uniform sampling in simulated time at a fixed playback speed.
    #
    # Everything cleverer than this went wrong for a measurable reason: sampling
    # by index strobed (each frame jumped 2 s of motion), sampling by time but
    # re-windowing to the tail dropped the grasp, and sampling by displacement
    # was derailed by an rpy wrap (+-180 deg) that injected a phantom 354 deg
    # rotation. The raw simulation is smooth - per capture the fingertip moves a
    # median of 0.11 mm with a maximum acceleration of 61 mm/s^2 - so a uniform
    # time grid at 30 fps gives smooth, honest motion.
    fps = 30
    speed = float(os.environ.get("SNAPFIT_PLAYBACK", "2.0"))
    speed_flags = None
    if trace and "t_s" in trace[0]:
        stamps = np.array([frame["t_s"] for frame in trace], float)
        window_start, window_end = stamps[0], stamps[-1]
        if os.environ.get("SNAPFIT_WINDOW", "") == "action":
            # Show only the action: from shortly before the fingers start to close
            # until the lift has finished. Played at 1x this is the segment a
            # viewer actually wants to judge.
            closing = np.array([frame["state"]["right_ee"]["gripper"] for frame in trace], float)
            lifts = np.array([max(frame.get("part_lift_mm", {"x": 0}).values()) for frame in trace], float)
            closed = np.where(closing < 0.4 * closing.max())[0]
            start_index = closed[0] if len(closed) else 0
            window_start = max(stamps[0], stamps[start_index] - 2.0)
            peak = lifts.max()
            lifted = np.where(lifts > peak - 1.0)[0]
            window_end = min(stamps[-1], stamps[lifted[0]] + 0.6) if len(lifted) else stamps[-1]
        wanted = np.arange(window_start, window_end, speed / fps)
        picks = [int(np.searchsorted(stamps, value)) for value in wanted]
        picks = [min(index, len(folders) - 1) for index in picks]
        if picks[-1] != len(folders) - 1:
            picks.append(len(folders) - 1)
    else:
        picks = _motion_weighted(folders, trace, 150)
    if os.environ.get("SNAPFIT_TRIM", "1") != "0":
        picks = _trim(picks, trace)
    frames = [folders[index] for index in picks]
    times = [trace[index]["t_s"] for index in picks] if trace and "t_s" in trace[0] else None
    speed = ((times[-1] - times[0]) / (len(frames) / fps)) if times else None

    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    target = run_dir / "wallx-sim.mp4"
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1280x440", "-framerate", str(fps), "-i", "-",
               "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for order, folder in enumerate(frames):
            frame = Image.new("RGB", (1280, 440), (18, 23, 32))
            draw = ImageDraw.Draw(frame)
            draw.text((16, 9), title, font=font, fill="white")
            # Panel 1: the front camera cropped to the grasp area - at full width
            # the arm and the part are a small corner of the frame, which is why
            # the action looked almost static. Panel 2: the same camera wide, so
            # the motion can be seen in context. Panel 3: the wrist camera that
            # actually rides along with the gripper.
            # All three panels come from the fixed external camera, cropped
            # differently. A wrist-mounted view sweeps the entire scene past the
            # lens, which reads as violent flicker (measured: median 10.8 px and
            # peaks of 72 px of apparent motion per frame, versus 0.1 px for the
            # fixed camera).
            for column, (name, label, crop) in enumerate((
                ("front", "External camera (wide)", None),
                ("front", "Grasp area", (150, 40, 630, 400)),
                ("front", "Gripper close-up", (250, 130, 540, 348)))):
                x = 16 + column * 420
                draw.text((x, 45), label, font=font, fill="#b8cde4")
                with Image.open(folder / f"{name}.jpg") as image:
                    if crop:
                        image = image.crop(crop)
                    frame.paste(image.resize((408, 306)), (x, 74))
            overview_path = folder / "overview.jpg"
            if overview_path.exists():
                with Image.open(overview_path) as image:
                    frame.paste(image.resize((160, 120)), (1104, 74))
            stamp = f"t = {times[order]:6.2f} s" if times else f"frame {picks[order]:04d}"
            draw.text((16, 392), stamp, font=small, fill="white")
            if speed:
                draw.text((190, 392), f"playback {speed:.1f}x, full run", font=small, fill="#8fb4d8")
            draw.text((16, 416), "MuJoCo / official X2Real G-gripper / team-printed parts",
                      font=small, fill="#b8cde4")
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg could not encode the replay")
    return target


def _speed_profile(duration, tick_steps, timestep, accel_fraction=.25):
    """Trapezoidal progress fractions for a smooth Cartesian move."""
    ticks = max(1, int(round(duration / (tick_steps * timestep))))
    fractions = []
    for index in range(1, ticks + 1):
        t = index / ticks
        if t < accel_fraction:
            value = (t * t) / (2 * accel_fraction * (1 - accel_fraction))
        elif t > 1 - accel_fraction:
            value = 1 - ((1 - t) ** 2) / (2 * accel_fraction * (1 - accel_fraction))
        else:
            value = (t - accel_fraction / 2) / (1 - accel_fraction)
        fractions.append(min(1.0, max(0.0, value)))
    return fractions


def _slerp_matrix(start, goal, fraction):
    if fraction <= 0:
        return start.copy()
    if fraction >= 1:
        return goal.copy()
    a = quat_from_matrix(start)
    b = quat_from_matrix(goal)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    if dot > 0.9995:
        value = a + fraction * (b - a)
    else:
        theta = math.acos(min(1.0, dot))
        value = (math.sin((1 - fraction) * theta) * a + math.sin(fraction * theta) * b) / math.sin(theta)
    return _matrix_from_quat(value / np.linalg.norm(value))


def _matrix_from_quat(quat):
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _commands(trace):
    """Yield (frame, side) for frames that carry per-side command diagnostics."""
    for frame in trace:
        command = frame.get("command")
        if isinstance(command, dict) and all(side in command for side in SIDES):
            for side in SIDES:
                yield frame, side


def score(robot, recorder, settings):
    lifts = {name: 0.0 for name in robot.props}
    for frame in recorder.trace:
        for name, value in frame["part_lift_mm"].items():
            lifts[name] = max(lifts[name], value)
    final = recorder.trace[-1] if recorder.trace else {}
    travels = [frame["core_travel_mm"] for frame in recorder.trace
               if frame.get("core_travel_mm") is not None]
    carriage_distances = [frame["core_to_carriage_mm"] for frame in recorder.trace
                          if frame.get("core_to_carriage_mm") is not None]
    return {
        **settings,
        "frames": recorder.frames,
        "max_lift_mm": lifts,
        "final_lift_mm": final.get("part_lift_mm", {}),
        "grasped": {name: bool(lifts[name] > 15.0) for name in robot.props},
        "min_tcp_to_white_mm": min((frame["right_tcp_to_white_mesh_mm"] for frame in recorder.trace), default=None),
        "max_ik_error_mm": max((frame["command"][side]["ik_error_mm"] for frame, side in _commands(recorder.trace)),
                               default=None),
        "max_table_clamp_mm": max((frame["command"][side]["table_clamp_mm"] for frame, side in _commands(recorder.trace)),
                                  default=None),
        "final_gripper_opening": (recorder.trace[-1]["gripper_opening"] if recorder.trace else None),
        "contacts_seen": sorted({tuple(pair) for frame in recorder.trace for pair in frame["part_contacts"]}),
        # v17 benchmark metrics; None on scenes without a core guide.
        "final_core_travel_mm": (travels[-1] if travels else None),
        "min_core_travel_mm": (min(travels) if travels else None),
        "final_core_to_carriage_mm": (carriage_distances[-1] if carriage_distances else None),
        "min_core_to_carriage_mm": (min(carriage_distances) if carriage_distances else None),
        "weld_ever_active": any(frame.get("weld_active") for frame in recorder.trace),
        "snap_ever_active": any(any(frame.get("snap_active", {}).values()) for frame in recorder.trace),
        "accepted_chunks": settings.get("accepted_chunks"),
        "aborted_chunks": settings.get("aborted_chunks"),
        "chunk_progress": settings.get("chunk_progress", []),
    }


def default_instruction(design, guide, place):
    """Instruction that matches the scene the runner actually builds."""
    if design in ("v17", "v17step"):
        if guide == "fixture":
            return ("Push the yellow core along the blue body's guide until it seats. "
                    "Keep the push along the body's long axis.")
        if place and "orange" in place:
            return ("Grasp the yellow core from the table by its middle, lift it clear of "
                    "the table, and carry it to the blue body's entry guide.")
    return "Grasp the white pad on the blue body with the right gripper and lift it off the table."


async def run(args):
    usd = resolve_usd(args.usd)
    args.out.mkdir(parents=True, exist_ok=False)
    guide = {"none": False, "table": "table", "fixture": True}[args.guide]
    place = tuple(args.place) if args.place else None
    place_ys = None
    if getattr(args, "place_ys", None):
        place_ys = {}
        for item in args.place_ys:
            name, _, value = item.partition("=")
            if name not in ("green", "blue", "orange", "purple") or not value:
                raise ValueError(f"--place-ys expects part=y, got {item!r}")
            place_ys[name] = float(value)
    if args.instruction is None:
        args.instruction = default_instruction(args.design, args.guide, place)
    robot = Robot(usd, args.out, two_parts=(args.two_parts and place is None),
                  collision_meshes=args.collision_meshes, part_y=args.part_y,
                  home_y=args.home_y, table=args.table, home_x=args.home_x,
                  home_z=args.home_z, home_pitch=args.home_pitch, upright=args.upright,
                  hinge=args.hinge, four_parts=args.four_parts, part_x=args.part_x,
                  blue_yaw=np.pi + np.radians(args.blue_yaw_offset),
                  design=args.design, guide=guide, place=place, place_ys=place_ys,
                  fisheye=args.fisheye, front_head=args.front_head, home_yaw=args.home_yaw,
                  home_opening=args.home_opening, blue_v18_visual=args.blue_v18_visual)
    if args.snap == "off":
        # A VLA success must not come from the model-only latch actuator.
        robot.disable_snap()
    recorder = Recorder(robot, args.out, args.video, interval=args.capture_interval)
    grasp = None
    if args.blue_grasp_feedback and not args.blue_cv_grasp:
        grasp = BlueGraspFeedback(robot, screen=args.blue_grasp_screen,
                                  constrain=args.blue_grasp_constrain, align=args.blue_grasp_align,
                                  split_align=args.blue_grasp_split_align,
                                  reanchor_align=args.blue_grasp_reanchor_align,
                                  axis_screen=args.blue_grasp_axis_screen,
                                  directional_align=args.blue_grasp_directional_align,
                                  compare_targets=args.blue_grasp_compare_targets,
                                  screen_hold=args.blue_grasp_screen_hold,
                                  fine_center=args.blue_grasp_fine_center,
                                  descent_feedback=args.blue_grasp_descent_feedback)
    settings = {
        "instruction": args.instruction,
        "task": args.task,
        "design": args.design,
        "blue_visual_project": BLUE_PROJECT.name if args.blue_v18_visual else None,
        "fisheye": args.fisheye,
        "front_head": args.front_head,
        "place": list(place) if place else None,
        "guide": args.guide,
        "snap": args.snap,
        "chunks": args.chunks,
        "frames_per_chunk": args.frames,
        "two_parts": args.two_parts,
        "rtc": args.rtc and not args.preview,
        "relay": args.relay,
        "max_ik_error_mm_limit": args.max_ik_error_mm,
        "robot_asset": usd.name,
        "robot_sha256": EX001_SHA,
        "table_height": args.table,
        "upright": args.upright,
        "home_pose": {"x": args.home_x, "y": args.home_y, "z": args.home_z,
                      "pitch_deg": args.home_pitch, "right_yaw_deg": args.home_yaw,
                      "gripper_opening": args.home_opening},
        "camera_resolution": [WIDTH, HEIGHT],
        "frame_dt_s": FRAME_DT_S,
        "capture_interval_s": args.capture_interval,
        "blue_grasp_feedback": args.blue_grasp_feedback,
        "blue_grasp_screen": args.blue_grasp_screen,
        "blue_grasp_constrain": args.blue_grasp_constrain,
        "blue_grasp_align": args.blue_grasp_align,
        "blue_grasp_split_align": args.blue_grasp_split_align,
        "blue_grasp_reanchor_align": args.blue_grasp_reanchor_align,
        "blue_grasp_axis_screen": args.blue_grasp_axis_screen,
        "blue_grasp_directional_align": args.blue_grasp_directional_align,
        "blue_grasp_compare_targets": args.blue_grasp_compare_targets,
        "blue_grasp_screen_hold": args.blue_grasp_screen_hold,
        "blue_grasp_fine_center": args.blue_grasp_fine_center,
        "blue_grasp_descent_feedback": args.blue_grasp_descent_feedback,
        "blue_grasp_geometric_align": args.blue_grasp_geometric_align,
        "part_y": args.part_y,
        "part_x": args.part_x,
        "place_ys": place_ys,
        "blue_cv_grasp": args.blue_cv_grasp,
        "blue_cv_reanchor": args.blue_cv_reanchor,
        "blue_cv_wallx_head_view": args.blue_cv_wallx_head_view,
        "blue_cv_screen_wrist_translation": args.blue_cv_screen_wrist_translation,
        "blue_cv_pick_prompt": args.blue_cv_pick_prompt,
        "blue_yaw_offset_deg": args.blue_yaw_offset,
    }
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2))
    if args.pregrasp:
        robot.pregrasp(args.pregrasp_arm, args.pregrasp, args.grasp_pitch,
                       args.pregrasp_standoff, args.pregrasp_opening)
        recorder.capture(stage="pregrasp", extra=robot.task_progress())
    started = perf_counter()
    images = recorder.capture(extra=robot.task_progress())
    cv_ready = False
    if args.blue_cv_grasp:
        detect_start = perf_counter()
        detection = blue_cv.estimate_shell(images["front"], robot.table)
        settings["cv_estimation_ms"] = (perf_counter() - detect_start) * 1000
        if detection is not None:
            centre, yaw = detection

            def capture_cv(stage="cv_align"):
                return recorder.capture(stage=stage, force=True, extra=robot.task_progress())

            orientation = blue_cv.align_shell(robot, centre, yaw, capture_cv)
            images = recorder.last_images
            grasp = BlueGraspFeedback(robot, screen=True, constrain=True,
                                      observed_centre=centre, max_retries=0,
                                      vertical_reanchor=args.blue_cv_reanchor,
                                      screen_wrist_translation=args.blue_cv_screen_wrist_translation,
                                      pick_prompt=args.blue_cv_pick_prompt,
                                      screen_hold=args.blue_grasp_screen_hold,
                                      descent_feedback=args.blue_grasp_descent_feedback)
            grasp.start_z = float(recorder.initial["blue"][2])
            tcp = robot.data.site("right_tcp").xpos
            expected = centre + [0, 0, blue_cv.STANDOFF]
            actual_rotation = robot.wire_pose("right")[1]
            error_cos = (np.trace(orientation.T @ actual_rotation) - 1) / 2
            orientation_error = float(np.degrees(np.arccos(np.clip(error_cos, -1, 1))))
            cv_ready = (grasp.stage == "descend" and np.linalg.norm(tcp - expected) <= .010
                        and orientation_error <= 10)
            # Use the shell state for scoring only, after the vision-based motion.
            physical_centre = robot.grasp_centre("blue")
            shell_axis = robot.data.body("blue").xmat.reshape(3, 3)[:, 1]
            yaw_error = np.degrees(np.arccos(np.clip(abs(orientation[:, 1] @
                                                        np.cross(shell_axis, [0, 0, 1])), 0, 1)))
            settings.update({
                "cv_centre_m": centre.tolist(),
                "cv_yaw_deg": float(np.degrees(yaw)),
                "cv_shell_centre_error_mm": float(np.linalg.norm(centre[:2] - physical_centre[:2]) * 1000),
                "cv_shell_axis_error_deg": float(yaw_error),
                "cv_tcp_xy_error_mm": float(np.linalg.norm(tcp[:2] - physical_centre[:2]) * 1000),
                "cv_aligned_state_sha256": hashlib.sha256(
                    np.r_[robot.data.qpos, robot.data.qvel, robot.data.ctrl].tobytes()
                ).hexdigest(),
            })
        settings["cv_alignment_reached"] = cv_ready
        settings["cv_alignment_wall_s"] = perf_counter() - started
    if args.blue_grasp_geometric_align:
        # Diagnostic control: use the measured shell pose to establish a
        # grasp-ready pose, then hand control back to WALLX for the grasp.
        orientation = rotation(np.radians([0.0, 90.0, 90.0]))
        center = robot.grasp_centre("blue")
        for height in (.10, .031):
            robot.move_tcp("right", center + [0, 0, height], orientation,
                           duration=1.6, opening=1.5)
            images = recorder.capture(stage="geometric_align", force=True, extra=robot.task_progress())
        grasp.observe()
        settings["geometric_alignment_reached"] = grasp.stage == "descend"
    recorder.write()
    await asyncio.sleep(0)
    aborted = 0
    accepted = 0
    chunk_progress = []
    hold_steps = max(1, round(FRAME_DT_S / robot.model.opt.timestep))
    wallx_calls = 0
    wallx_wait_s = 0.0

    if args.preview:
        print(f"Preview written to {args.out} ({recorder.frames} frame)", flush=True)
    elif args.blue_cv_grasp and not cv_ready:
        print("CV alignment did not reach the requested pose", flush=True)
    elif args.blue_cv_grasp == "scripted":
        blue_cv.scripted_grasp(robot, grasp, centre, orientation, hold_steps, capture_cv)
    else:
        url = args.relay or WALLX_URL
        async with connect(url, additional_headers=headers(args) if not args.relay else {},
                           proxy=None, ping_interval=None, compression=None, max_size=MAX_FRAME_BYTES) as ws:
            unpack(await asyncio.wait_for(ws.recv(), 120))
            previous = None
            previous_instruction = None
            for cycle in range(args.chunks):
                instruction = grasp.instruction() if grasp else args.instruction
                policy_images = {name: jpeg(images[name]) for name in API_VIEWS if name in images}
                if args.blue_cv_wallx_head_view:
                    policy_images["front"] = jpeg(robot.render("policy_front_head"))
                    (args.out / f"{cycle:03}_policy_front.jpg").write_bytes(policy_images["front"])
                request = {
                    "instruction": instruction,
                    "normalization": "provided",
                    "embodiment": "quanta_x1_pro/gripper-g",
                    "observation": {
                        "images": {name: base64.b64encode(data).decode() for name, data in policy_images.items()},
                        "state": robot.state(),
                    },
                }
                if previous is not None and args.rtc and instruction == previous_instruction:
                    request["use_rtc"] = True
                    request["inference_delay"] = 4
                    # The deployed service accepts RTC without s_model; sending
                    # it returns cb_prefix_mismatch. The prefix is a flat
                    # [N,14] float32 array of the rows not yet executed.
                    request["prev_action_chunk"] = shift_chunk(previous, args.frames)
                validate_request(request)
                call_start = perf_counter()
                await ws.send(pack(request))
                wallx_calls += 1
                reply_bytes = await asyncio.wait_for(ws.recv(), 120)
                wallx_wait_s += perf_counter() - call_start
                reply = unpack(reply_bytes)
                if isinstance(reply, dict) and "error" in reply:
                    error = reply["error"]
                    code = error.get("code") if isinstance(error, dict) else str(error).split(":", 1)[0]
                    if "use_rtc" in request and code in ("cb_prefix_mismatch", "cb_invalid_request"):
                        # The server no longer has the plan we were continuing:
                        # drop RTC for one cycle and re-anchor on fresh state.
                        print(f"RTC re-anchor ({code}); retrying without a prefix", flush=True)
                        for key in ("use_rtc", "inference_delay", "prev_action_chunk"):
                            request.pop(key, None)
                        await ws.send(pack(request))
                        wallx_calls += 1
                        reply_bytes = await asyncio.wait_for(ws.recv(), 120)
                        reply = unpack(reply_bytes)
                if isinstance(reply, dict) and "error" in reply:
                    raise RuntimeError(f"WALLX error: {reply['error']}")
                (args.out / f"{cycle:03}_wallx.msgpack").write_bytes(reply_bytes)
                actions = decode_actions(reply)
                frame_limit = args.frames
                selected_axis = None
                selected_relative = None
                if grasp and grasp.screen:
                    actions, frame_limit, selected_axis, selected_relative = grasp.choose_actions(
                        actions, args.frames, args.max_ik_error_mm, hold_steps)
                tracked = frame_limit > 0
                stage = grasp.stage if grasp else None
                rows_executed = 0
                for index in range(frame_limit):
                    command = robot.execute(actions, index, servo=args.blue_grasp_constrain)
                    rows_executed += 1
                    if grasp:
                        grasp.observe()
                    ik_error = max(command[side]["ik_error_mm"] for side in SIDES)
                    stop = ik_error > args.max_ik_error_mm or (grasp and grasp.stage != stage)
                    # Force a capture on the last row of every chunk: the time
                    # budget alone is coarser than a chunk (6 x 33.7 ms = 0.2 s),
                    # so the next request would reuse a stale observation and the
                    # trace would hold too few rows to score the run.
                    images = recorder.capture(command, force=(stop or index == frame_limit - 1),
                                              extra=robot.task_progress())
                    recorder.write()
                    # Safety supervisor: a target the arm cannot track means the
                    # chunk is out of the workspace. Stop the chunk and re-anchor
                    # next cycle instead of dragging the arm into joint limits.
                    if ik_error > args.max_ik_error_mm:
                        tracked = False
                        print(f"chunk rejected: IK error {max(command[side]['ik_error_mm'] for side in SIDES):.1f} mm",
                              flush=True)
                        break
                    if stop:
                        break
                previous = reply["actions"] if tracked and rows_executed == args.frames else None
                previous_instruction = instruction
                aborted += not tracked
                accepted += bool(tracked)
                if args.blue_grasp_constrain and grasp.stage == "hold":
                    # Preserve the last VLA targets while testing the grip under
                    # physics. Asking for a fresh trajectory can undo the lift.
                    while grasp.stage == "hold":
                        robot.step(hold_steps)
                        grasp.observe()
                        images = recorder.capture(stage="hold_check", force=grasp.stage != "hold",
                                                  extra=robot.task_progress())
                    recorder.write()
                progress = robot.task_progress()
                if grasp and not grasp.terminal:
                    grasp.finish_chunk(stage)
                chunk_progress.append({
                    "chunk": cycle + 1,
                    "accepted": bool(tracked),
                    "travel_mm": progress["core_travel_mm"],
                    "core_to_carriage_mm": progress["core_to_carriage_mm"],
                    "max_lift_mm": max(recorder.trace[-1]["part_lift_mm"].values()),
                    **({"stage": stage, "instruction": instruction, "rows": rows_executed,
                        "selected_axis": selected_axis,
                        "selected_relative": True if selected_relative == "wrist" else selected_relative,
                        "selected_wrist_translation": selected_relative == "wrist",
                        **grasp.snapshot()} if grasp else {}),
                })
                print(f"cycle {cycle + 1}/{args.chunks}: max lift "
                      f"{max(recorder.trace[-1]['part_lift_mm'].values()):.1f} mm, "
                      f"gripper {recorder.trace[-1]['gripper_opening']}, "
                      f"travel {progress['core_travel_mm']} mm, "
                      f"core-to-carriage {progress['core_to_carriage_mm']} mm", flush=True)
                if grasp:
                    print(f"  {stage}: {grasp.snapshot()}", flush=True)
                    if grasp.terminal:
                        break

    recorder.write()
    settings["aborted_chunks"] = aborted
    settings["accepted_chunks"] = accepted
    settings["chunk_progress"] = chunk_progress
    if args.blue_cv_grasp:
        settings.update(wallx_calls=wallx_calls, wallx_wait_s=wallx_wait_s,
                        trial_wall_s=perf_counter() - started,
                        trial_sim_s=float(robot.data.time - recorder.trace[0]["t_s"]))
    summary = score(robot, recorder, settings)
    if grasp:
        summary["blue_grasp_result"] = grasp.snapshot()
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: summary[key] for key in
                      ("frames", "grasped", "max_lift_mm", "min_tcp_to_white_mm",
                       "final_core_travel_mm", "min_core_to_carriage_mm",
                       "accepted_chunks", "aborted_chunks", "contacts_seen")}, indent=2))
    if args.video:
        title = f"WALLX / SNAPFIT {args.design.upper()} / {args.guide.upper()} / official X2Real G-gripper"
        video = encode_video(args.out, title)
        if video:
            print(f"Replay video: {video}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--usd", type=Path, help="official ex001_6r.usd (SHA-256 pinned)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--guide-key", type=Path, help="participant DOCX containing the WALLX key")
    parser.add_argument("--instruction", default=None,
                        help="VLA instruction; default depends on design/guide/place")
    parser.add_argument("--design", choices=("v12", "v17", "v17step"), default="v12",
                        help="v12 200%% 3MF, v17 150%% two-colour 3MF, v17step STEP-tessellated")
    parser.add_argument("--place", nargs="+", choices=("green", "blue", "orange", "purple"),
                        help="parts to place (v17 table/fixture benchmarks use: blue orange)")
    parser.add_argument("--place-ys", nargs="+", metavar="PART=Y",
                        help="override the lateral placement of individual parts, e.g. orange=0.10 blue=-0.10")
    parser.add_argument("--guide", choices=("none", "table", "fixture"), default="none",
                        help="table: free core + carriage weld; fixture: jig body + prismatic core")
    parser.add_argument("--snap", choices=("on", "off"), default="on",
                        help="off zeroes the snap actuator so a VLA run cannot be helped by it")
    parser.add_argument("--task", default="vla", help="label recorded in settings/summary")
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--frames", type=int, default=6, help="executed frames per cycle (guide: 6)")
    parser.add_argument("--fisheye", action="store_true",
                        help="render the wrist views with the 5756 equidistant fisheye model")
    parser.add_argument("--front-head", action="store_true",
                        help="place the front camera behind the arms looking forward (head camera)")
    parser.add_argument("--two-parts", action="store_true")
    parser.add_argument("--upright", action="store_true", help="stand the parts on their long axis")
    parser.add_argument("--hinge", action="store_true", help="attach the cover on its real pivot (open 90 deg)")
    parser.add_argument("--four-parts", action="store_true",
                        help="load all four v12 parts: cover, main body, core, integrated pin")
    parser.add_argument("--part-y", type=float, default=.13, help="part offset from the centre line (m)")
    parser.add_argument("--part-x", type=float, default=.39, help="part distance in front of the robot (m)")
    parser.add_argument("--home-y", type=float, default=.17, help="home EE offset from the centre line (m)")
    parser.add_argument("--home-x", type=float, default=.27, help="home EE x in the base frame (m)")
    parser.add_argument("--home-z", type=float, default=.40, help="home EE z in the base frame (m)")
    parser.add_argument("--home-pitch", type=float, default=25.0, help="home downward pitch (deg)")
    parser.add_argument("--home-yaw", type=float, default=0.0, help="right home yaw (deg), mirrored on the left")
    parser.add_argument("--home-opening", type=float, default=.9, help="initial gripper opening (API units)")
    parser.add_argument("--table", type=float, default=.24, help="table top height in the robot base frame (m)")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--rtc", action=argparse.BooleanOptionalAction, default=True,
                        help="use the documented RTC continuation loop (default: on)")
    parser.add_argument("--relay", help="ws://host:port of a running demos/harness.py")
    parser.add_argument("--collision-meshes", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--pregrasp", choices=("blue", "green", "orange", "purple"),
                        help="servo to a standoff grasp pose first")
    parser.add_argument("--pregrasp-arm", choices=("left", "right"), default="right")
    parser.add_argument("--pregrasp-standoff", type=float, default=.06, help="standoff along the approach axis (m)")
    parser.add_argument("--pregrasp-opening", type=float, default=1.1, help="gripper opening at the standoff (API units)")
    parser.add_argument("--grasp-pitch", type=float, default=45.0, help="approach pitch for pregrasp (deg)")
    parser.add_argument("--max-ik-error-mm", type=float, default=10.0,
                        help="reject a chunk when the arm cannot track a target within this error")
    parser.add_argument("--blue-grasp-feedback", action="store_true",
                        help="gate WALLX instructions on measured TCP, contact and blue lift")
    parser.add_argument("--blue-v18-visual", action="store_true",
                        help="render the final v18 blue print while retaining v17 collision and mass")
    parser.add_argument("--blue-cv-grasp", choices=("scripted", "wallx"),
                        help="align from the front-view blue silhouette, then select the grasp controller")
    parser.add_argument("--blue-cv-reanchor", action="store_true",
                        help="screen relative WALLX descent and lift alongside absolute targets")
    parser.add_argument("--blue-cv-wallx-head-view", action="store_true",
                        help="send the head-style front view to WALLX, retaining the original CV camera")
    parser.add_argument("--blue-cv-screen-wrist-translation", action="store_true",
                        help="also screen the model's wrist translation while retaining measured wrist orientation")
    parser.add_argument("--blue-cv-pick-prompt", action="store_true",
                        help="screen complete pick proposals alongside requests to lower the gripper")
    parser.add_argument("--blue-yaw-offset", type=float, default=0.0,
                        help="rotate the blue shell from its normal table orientation, in degrees")
    parser.add_argument("--blue-grasp-screen", action="store_true",
                        help="preview WALLX rows and execute only a prefix that advances the grasp")
    parser.add_argument("--blue-grasp-constrain", action="store_true",
                        help="constrain WALLX targets to the motion used in each grasp stage")
    parser.add_argument("--blue-grasp-align", action="store_true",
                        help="require measured top-down alignment and use position feedback in approach prompts")
    parser.add_argument("--blue-grasp-split-align", action="store_true",
                        help="ask WALLX separately for approach translation and wrist rotation")
    parser.add_argument("--blue-grasp-reanchor-align", action="store_true",
                        help="apply WALLX's relative alignment motion from the measured starting pose")
    parser.add_argument("--blue-grasp-axis-screen", action="store_true",
                        help="screen both the complete proposal and individual axes during alignment")
    parser.add_argument("--blue-grasp-directional-align", action="store_true",
                        help="give WALLX the measured wrist-angle correction as a language instruction")
    parser.add_argument("--blue-grasp-compare-targets", action="store_true",
                        help="compare absolute targets and relative WALLX motion during alignment, descent and lift")
    parser.add_argument("--blue-grasp-screen-hold", action="store_true",
                        help="screen lift candidates by previewing the one-second hold under physics")
    parser.add_argument("--blue-grasp-fine-center", action="store_true",
                        help="request fine centering over the shell after wrist alignment")
    parser.add_argument("--blue-grasp-descent-feedback", action="store_true",
                        help="give WALLX the measured depth to the pinch plane and clamp downward overshoot")
    parser.add_argument("--blue-grasp-geometric-align", action="store_true",
                        help="servo to a grasp-ready pose using the simulated shell position before WALLX")
    parser.add_argument("--capture-interval", type=float, default=0.35,
                        help="simulated seconds between rendered evidence frames; "
                             "the VLA loop still forces one per chunk boundary")
    args = parser.parse_args(argv)
    if args.chunks < 1 or args.frames < 1 or args.frames > 31:
        parser.error("--chunks >= 1 and 1 <= --frames <= 31")
    if args.capture_interval <= 0:
        parser.error("--capture-interval must be > 0")
    if args.blue_cv_grasp:
        if not args.blue_v18_visual or args.front_head or args.blue_grasp_align or args.rtc:
            parser.error("--blue-cv-grasp requires --blue-v18-visual --no-rtc and the default front camera and alignment flags")
        args.blue_grasp_feedback = args.blue_grasp_screen = args.blue_grasp_constrain = True
    if args.blue_cv_reanchor and args.blue_cv_grasp != "wallx":
        parser.error("--blue-cv-reanchor requires --blue-cv-grasp wallx")
    if args.blue_cv_wallx_head_view and args.blue_cv_grasp != "wallx":
        parser.error("--blue-cv-wallx-head-view requires --blue-cv-grasp wallx")
    if args.blue_cv_screen_wrist_translation and not args.blue_cv_reanchor:
        parser.error("--blue-cv-screen-wrist-translation requires --blue-cv-reanchor")
    if args.blue_cv_pick_prompt and not args.blue_cv_screen_wrist_translation:
        parser.error("--blue-cv-pick-prompt requires --blue-cv-screen-wrist-translation")
    if args.blue_v18_visual and (args.design != "v17" or args.place != ["blue"]):
        parser.error("--blue-v18-visual requires --design v17 --place blue")
    if args.blue_grasp_feedback and (args.place != ["blue"] or args.snap != "off"
                                     or args.pregrasp or args.guide != "none"):
        parser.error("--blue-grasp-feedback requires --place blue --snap off, with no guide or pregrasp")
    if args.blue_grasp_screen and (not args.blue_grasp_feedback or args.rtc):
        parser.error("--blue-grasp-screen requires --blue-grasp-feedback --no-rtc")
    if args.blue_grasp_constrain and not args.blue_grasp_screen:
        parser.error("--blue-grasp-constrain requires --blue-grasp-screen")
    if args.blue_grasp_align and not args.blue_grasp_constrain:
        parser.error("--blue-grasp-align requires --blue-grasp-constrain")
    if args.blue_grasp_split_align and not args.blue_grasp_align:
        parser.error("--blue-grasp-split-align requires --blue-grasp-align")
    if args.blue_grasp_reanchor_align and not args.blue_grasp_split_align:
        parser.error("--blue-grasp-reanchor-align requires --blue-grasp-split-align")
    if args.blue_grasp_axis_screen and not args.blue_grasp_reanchor_align:
        parser.error("--blue-grasp-axis-screen requires --blue-grasp-reanchor-align")
    if args.blue_grasp_directional_align and not args.blue_grasp_axis_screen:
        parser.error("--blue-grasp-directional-align requires --blue-grasp-axis-screen")
    if args.blue_grasp_compare_targets and not args.blue_grasp_axis_screen:
        parser.error("--blue-grasp-compare-targets requires --blue-grasp-axis-screen")
    if args.blue_grasp_screen_hold and not (args.blue_grasp_compare_targets or args.blue_cv_reanchor):
        parser.error("--blue-grasp-screen-hold requires --blue-grasp-compare-targets or --blue-cv-reanchor")
    if args.blue_grasp_fine_center and not args.blue_grasp_axis_screen:
        parser.error("--blue-grasp-fine-center requires --blue-grasp-axis-screen")
    if args.blue_grasp_descent_feedback and not (args.blue_grasp_compare_targets or args.blue_cv_reanchor):
        parser.error("--blue-grasp-descent-feedback requires --blue-grasp-compare-targets or --blue-cv-reanchor")
    if args.blue_grasp_geometric_align and not args.blue_grasp_align:
        parser.error("--blue-grasp-geometric-align requires --blue-grasp-align")
    if not 0 <= args.home_opening <= GRIPPER_API_MAX:
        parser.error(f"--home-opening must be in [0, {GRIPPER_API_MAX}]")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()

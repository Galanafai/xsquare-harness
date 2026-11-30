"""Offline checks for the Demo 2 MuJoCo simulation runner.

These do not touch the network. They skip when MuJoCo, the OpenUSD importer or
the pinned official G-gripper asset is missing, so the suite still runs on a
machine that has not fetched the 95 MB robot.

    participant-guide/.venv/bin/python -m unittest -v \
      demos.demo_2_snapfit_carrot.experiments.v11.vla.test_sim_robot
"""

import tempfile
import unittest

import numpy as np
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[5]

try:
    import mujoco as mj
except ImportError:  # pragma: no cover - environment dependent
    mj = None

from demos.harness import validate_request


def _usd_path():
    for candidate in (ROOT / ".cache" / "snapfit-assets" / "ex001_6r.usd",):
        if candidate.is_file():
            return candidate
    return None


@unittest.skipIf(mj is None, "MuJoCo is not installed")
class BlueGraspFeedbackTests(unittest.TestCase):
    def test_cv_estimates_a_rotated_shell_from_the_front_projection(self):
        from PIL import Image, ImageDraw

        from demos.cup_on_tray.vision import FRONT_CAMERA, camera_basis
        from .blue_cv import SHELL_MID_HEIGHT, estimate_shell

        centre = np.array([.28, -.11, SHELL_MID_HEIGHT])
        yaw = np.radians(70)
        angle = np.linspace(0, 2 * np.pi, 80, endpoint=False)
        along = np.array([np.cos(yaw), np.sin(yaw), 0])
        across = np.array([-np.sin(yaw), np.cos(yaw), 0])
        contour = centre + .075 * np.cos(angle)[:, None] * along + .03 * np.sin(angle)[:, None] * across
        eye, right, up, forward = camera_basis()
        focal = 240 / np.tan(np.radians(FRONT_CAMERA["fovy"]) / 2)
        direction = contour - eye
        u = 320 + focal * (direction @ right) / (direction @ forward)
        v = 240 - focal * (direction @ up) / (direction @ forward)

        image = Image.new("RGB", (640, 480))
        self.assertIsNone(estimate_shell(np.asarray(image), 0))
        ImageDraw.Draw(image).polygon(list(zip(u, v)), fill=(54, 140, 249))
        measured, measured_yaw = estimate_shell(np.asarray(image), 0)
        np.testing.assert_allclose(measured, centre, atol=.004)
        self.assertAlmostEqual(np.degrees(measured_yaw), 70, delta=3)

    def test_v18_print_visual_matches_the_v17_shell_envelope(self):
        from .v17_parts import load_parts
        from .v18_blue import load_blue_visual

        original = load_parts()["blue"]
        updated = load_blue_visual()
        self.assertEqual([rgb for _, rgb in updated], [(54, 140, 249), (255, 255, 255)])
        vertices = np.concatenate([tri.reshape(-1, 3) for tri, _ in updated])
        original_vertices = np.concatenate([tri.reshape(-1, 3) for tri, _ in original])
        np.testing.assert_allclose(vertices.min(0), original_vertices.min(0), atol=1e-6)
        np.testing.assert_allclose(vertices.max(0), original_vertices.max(0), atol=1e-6)
        self.assertGreater(len(updated[1][0]), len(original[1][0]))

    def test_alignment_requires_jaw_orientation_as_well_as_position(self):
        from .blue_grasp_feedback import BlueGraspFeedback
        from .run import rotation

        tcp = np.array([.28, -.11, .043])
        blue = np.array([.28, -.11, .013])
        pose = rotation(np.radians([0, 90, 0]))
        data = SimpleNamespace(site=lambda name: SimpleNamespace(xpos=tcp),
                               body=lambda name: SimpleNamespace(xpos=blue))
        robot = SimpleNamespace(data=data, grasp_centre=lambda name: blue,
                                contacts=list, drive_measured=lambda side: 1.1,
                                wire_pose=lambda side: (tcp, pose))
        grasp = BlueGraspFeedback(robot, screen=True, constrain=True, align=True)
        self.assertEqual(grasp.stage, "approach")
        pose = rotation(np.radians([0, 90, 90]))
        grasp.observe()
        self.assertEqual(grasp.stage, "descend")

    def test_split_alignment_records_position_and_orientation_separately(self):
        from .blue_grasp_feedback import BlueGraspFeedback
        from .run import rotation

        tcp = np.array([.32, -.11, .043])
        blue = np.array([.28, -.11, .013])
        pose = np.eye(3)
        data = SimpleNamespace(site=lambda name: SimpleNamespace(xpos=tcp),
                               body=lambda name: SimpleNamespace(xpos=blue))
        robot = SimpleNamespace(data=data, grasp_centre=lambda name: blue,
                                contacts=list, drive_measured=lambda side: 1.1,
                                wire_pose=lambda side: (tcp, pose))
        grasp = BlueGraspFeedback(robot, screen=True, constrain=True, align=True, split_align=True)
        self.assertFalse(grasp.snapshot()["reached_above"])
        tcp[0] = .28
        grasp.observe()
        self.assertEqual(grasp.stage, "orient")
        self.assertTrue(grasp.snapshot()["reached_above"])
        self.assertFalse(grasp.snapshot()["reached_aligned"])
        pose = rotation(np.radians([0, 90, 90]))
        grasp.observe()
        self.assertEqual(grasp.stage, "descend")
        self.assertTrue(grasp.snapshot()["reached_aligned"])

    def test_uses_tcp_and_requires_one_continuous_second_with_both_fingers(self):
        from .blue_grasp_feedback import BlueGraspFeedback

        tcp = np.array([.39, -.13, .32])
        blue = np.array([.39, -.13, .28])
        contacts = []
        data = SimpleNamespace(site=lambda name: SimpleNamespace(xpos=tcp),
                               body=lambda name: SimpleNamespace(xpos=blue), time=0.0)
        robot = SimpleNamespace(data=data, grasp_centre=lambda name: blue,
                                contacts=lambda: contacts, drive_measured=lambda side: 1.0,
                                lowest_vertex=lambda name: blue[2] - .04, table=.24)
        grasp = BlueGraspFeedback(robot)
        self.assertEqual(grasp.stage, "descend")
        tcp[2] = .29
        grasp.observe()
        self.assertEqual(grasp.stage, "close")
        left = ("blue", "right_arm_gripper_left_link")
        right = ("blue", "right_arm_gripper_right_link")
        contacts.append(left)
        grasp.observe()
        self.assertEqual(grasp.stage, "close")
        contacts.append(right)
        grasp.observe()
        self.assertEqual(grasp.stage, "lift")
        blue[2] += .02
        tcp[2] += .02
        grasp.observe()
        data.time = .99
        grasp.observe()
        self.assertFalse(grasp.snapshot()["passed"])
        data.time = 1.0
        grasp.observe()
        self.assertTrue(grasp.snapshot()["passed"])

    def test_only_one_retry(self):
        from .blue_grasp_feedback import BlueGraspFeedback

        class FakeFeedback(BlueGraspFeedback):
            def measure(self):
                self.xy, self.z = .2, .02
                self.opening, self.finger_contacts, self.lift_mm = 1.0, 0, 0.0

        robot = SimpleNamespace(data=SimpleNamespace(body=lambda name: SimpleNamespace(xpos=[0, 0, 0])))
        grasp = FakeFeedback(robot)
        for _ in range(grasp.CHUNK_LIMIT["approach"]):
            grasp.finish_chunk("approach")
        self.assertEqual(grasp.stage, "retry")
        for _ in range(grasp.CHUNK_LIMIT["retry"]):
            grasp.finish_chunk("retry")
        self.assertEqual(grasp.stage, "failed")
        self.assertEqual(grasp.failures, ["approach", "retry"])

    def test_constrained_lift_preserves_alignment_and_pinch_target(self):
        from .blue_grasp_feedback import BlueGraspFeedback

        arm = {"position": [.28, -.11, .23], "rotation_rpy": [0, 0, 0], "gripper": .18}
        feedback = BlueGraspFeedback.__new__(BlueGraspFeedback)
        feedback.stage = "lift"
        feedback.split_align = False
        feedback.robot = SimpleNamespace(
            state=lambda: {"left_ee": arm, "right_ee": arm},
            opening={"right": .08},
            tcp_from_wire=lambda position, orientation: position,
        )
        sample = np.array([[.15, .07, .26, 1, 1, 1, .9],
                           [.31, .08, .20, 2, 2, 2, .03]])
        left, right = feedback.constrain_actions((sample, sample))
        np.testing.assert_allclose(left, [list(arm["position"] + arm["rotation_rpy"]) + [.18]] * 2)
        np.testing.assert_allclose(right, [[.28, -.11, .26, 0, 0, 0, .08],
                                           [.28, -.11, .23, 0, 0, 0, .03]])

    def test_reanchored_rotation_uses_only_model_delta_and_fixes_tcp(self):
        from .blue_grasp_feedback import BlueGraspFeedback
        from .run import rotation

        arm = {"position": [.28, -.11, .30], "rotation_rpy": [0, 0, .1], "gripper": 1.0}
        offset = np.array([.217, 0, -.01])
        feedback = BlueGraspFeedback.__new__(BlueGraspFeedback)
        feedback.stage = "orient"
        feedback.split_align = True
        feedback.reanchor_align = True
        feedback.robot = SimpleNamespace(
            state=lambda: {"left_ee": arm, "right_ee": arm},
            tcp_from_wire=lambda position, orientation: position + orientation @ offset,
        )
        actions = np.array([[0, 0, 0, 0, 0, .3, 1], [0, 0, 0, 0, 0, .5, 1]])
        _, right = feedback.constrain_actions((actions, actions), axis=2)
        np.testing.assert_allclose(right[:, 5], [.1, .3])
        tcp = np.asarray(arm["position"]) + rotation(arm["rotation_rpy"]) @ offset
        for row in right:
            np.testing.assert_allclose(row[:3] + rotation(row[3:6]) @ offset, tcp)

    def test_wrist_translation_preserves_orientation_and_clips_at_observed_depth(self):
        from .blue_grasp_feedback import BlueGraspFeedback
        from .run import rotation

        arm = {"position": [.28, -.11, .26], "rotation_rpy": [0, np.pi / 2, 0], "gripper": 1.4}
        offset = np.array([.217, 0, -.01])
        feedback = BlueGraspFeedback.__new__(BlueGraspFeedback)
        feedback.stage = "descend"
        feedback.split_align = False
        feedback.descent_feedback = False
        feedback.observed_centre = np.array([.28, -.11, .013])
        feedback.robot = SimpleNamespace(
            state=lambda: {"left_ee": arm, "right_ee": arm},
            tcp_from_wire=lambda position, orientation: position + orientation @ offset,
        )
        actions = np.array([[.4, 0, .30, 0, 1.5, 0, .7],
                            [.45, 0, .25, 0, 1.2, 0, .4]])
        _, rows = feedback.constrain_actions((actions, actions), relative="wrist")
        np.testing.assert_allclose(rows[:, :2], [[.28, -.11], [.28, -.11]])
        np.testing.assert_allclose(rows[:, 3:6], [[0, np.pi / 2, 0]] * 2)
        self.assertAlmostEqual((rows[1, :3] + rotation(rows[1, 3:6]) @ offset)[2], .014)
        np.testing.assert_allclose(rows[:, 6], 1.4)


@unittest.skipIf(mj is None, "MuJoCo is not installed")
class SimRobotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from demos.demo_2_snapfit_carrot.experiments.v11.vla import sim_robot

        cls.sim = sim_robot
        usd = _usd_path()
        if usd is None:
            raise unittest.SkipTest(
                "official G-gripper USD not cached; run fetch_official_assets first")
        try:
            mj.MjSpec.from_file(str(usd))
        except Exception as error:  # pragma: no cover - importer availability
            raise unittest.SkipTest(f"OpenUSD importer unusable: {type(error).__name__}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.robot = sim_robot.Robot(usd, Path(cls.tmp.name), two_parts=True, part_y=.09,
                                    home_y=.17, home_x=.22, home_z=.42, home_pitch=45.0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_asset_hash_is_pinned(self):
        self.assertEqual(len(self.sim.EX001_SHA), 64)
        usd = _usd_path()
        self.assertEqual(self.sim.usd_sha256(usd), self.sim.EX001_SHA)

    def test_official_frames_and_limits(self):
        model = self.robot.model
        for side in ("left", "right"):
            body = model.body(f"{side}_arm_gripper_base_link")
            self.assertGreater(body.id, 0)
            self.assertAlmostEqual(model.joint(f"{side}_arm_gripper").range[1], 1.89, places=6)
            self.assertIsNotNone(model.camera(f"{side}_wrist"))
        self.assertIsNotNone(model.camera("front"))
        self.assertTrue(model.geom("prop_white"))

    def test_state_matches_participant_api_contract(self):
        state = self.robot.state()
        # The wire pose is the gripper base link, not the fingertip: the API
        # sample (0.2825, -0.0510, 0.3906) only lines up with the base frame.
        position = state["right_ee"]["position"]
        # The arm is servo driven, so it settles a few millimetres from the
        # commanded home pose under gravity.
        self.assertLess(abs(position[0] - .22), .08)
        self.assertLess(abs(position[2] - .40), .08)
        self.assertTrue(0 <= state["right_ee"]["gripper"] <= self.sim.GRIPPER_API_MAX)
        # Build a full request and validate it with the relay's own checker.
        request = {
            "embodiment": "quanta_x1_pro/gripper-g",
            "normalization": "provided",
            "instruction": "pick",
            "observation": {"images": {name: "aW1hZ2U=" for name in self.sim.VIEWS},
                            "state": state},
        }
        validate_request(request)

    def test_wire_round_trip_returns_home_pose(self):
        """A chunk that repeats the current pose must not move the robot."""
        state = self.robot.state()
        rows = []
        for arm in ("left_ee", "right_ee"):
            row = [*state[arm]["position"], *state[arm]["rotation_rpy"], 0.9]
            rows.append([list(row) for _ in range(32)])
        before = {side: self.robot.wire_pose(side)[0].copy() for side in ("left", "right")}
        self.robot.execute(rows, 0)
        for side in ("left", "right"):
            drift = (self.robot.wire_pose(side)[0] - before[side]) * 1000
            self.assertLess(float(abs(drift).max()), 15.0, f"{side} drifted {drift}")

    def test_workspace_clamp_and_diagnostics(self):
        rows = [[[.30, -.09, .05, 0, .45, 0, .5]] * 32, [[.30, -.09, .05, 0, .45, 0, .5]] * 32]
        diagnostics = self.robot.execute(rows, 0)
        for side, values in diagnostics.items():
            self.assertGreater(values["workspace_clamp_mm"], 0)
            self.assertLess(values["ik_error_mm"], 1000)

    def test_four_part_scene_matches_the_v12_design(self):
        """The scene loads the real v12 geometry, not an approximation."""
        import numpy as np

        from .trial200 import load_parts

        expected = {"A_Cover": (66.06, 53.83, 200.0), "B_Main": (80.0, 51.87, 200.0),
                    "C_Core": (54.0, 17.26, 176.7), "D_Pin": (20.0, 20.4, 54.0)}
        for (name, (envelope)), layers in zip(expected.items(), load_parts()):
            vertices = np.concatenate([triangles.reshape(-1, 3) for triangles, _ in layers])
            size = (vertices.max(axis=0) - vertices.min(axis=0)) * 1000
            for got, want in zip(size, envelope):
                self.assertLess(abs(got - want), 0.1, f"{name}: {size} vs {envelope}")
            self.assertEqual(len(layers), 2, f"{name} should carry both colour volumes")

    def test_hinged_cover_moves_on_one_axis(self):
        import math

        from .sim_robot import Robot

        usd = _usd_path()
        with tempfile.TemporaryDirectory() as folder:
            robot = Robot(usd, Path(folder), two_parts=True, four_parts=True, part_y=.10,
                          home_y=.14, table=0.0, home_x=.24, home_z=.40, home_pitch=35.0,
                          hinge=True, fixture=np.array([0.36, -0.04, 0.16, 1, 0, 0, 0]))
            axis = robot.hinge_axis_world()
            self.assertAlmostEqual(abs(axis[2]), 1.0, places=6)
            self.assertIsNotNone(robot.cover)
            robot.data.qpos[robot.cover] = math.radians(-45)
            mj.mj_forward(robot.model, robot.data)
            self.assertAlmostEqual(robot.cover_angle_deg(), -45.0, places=6)

    def test_scripted_assembly_reaches_every_part_target(self):
        """All four real parts can be driven to their assembled values offline."""
        import math as _math

        from .assemble_vla import Assembler
        from .sim_robot import COVER_OPEN, CORE_START_MM, PIN_START_MM, Recorder, Robot

        usd = _usd_path()
        with tempfile.TemporaryDirectory() as folder:
            robot = Robot(usd, Path(folder), two_parts=True, four_parts=True, part_y=.10,
                          home_y=.14, table=0.0, home_x=.24, home_z=.40, home_pitch=35.0,
                          hinge=True, fixture=np.array([0.36, -0.04, 0.16, 1, 0, 0, 0]))
            recorder = Recorder(robot, Path(folder), False)
            recorder.capture(stage="start")
            assembly = Assembler(robot, recorder, "right")
            starts = {stage.name: assembly.value(stage) for stage in assembly.stages}
            self.assertAlmostEqual(starts["core"], CORE_START_MM / 1000, places=6)
            self.assertAlmostEqual(starts["pin"], PIN_START_MM / 1000, places=6)
            self.assertAlmostEqual(starts["cover"], COVER_OPEN, places=6)
            for stage in assembly.stages:
                assembly.current = stage
                assembly.grasp(stage)
                assembly.drive(stage, stage.target - assembly.value(stage))
                assembly.release(stage)
            self.assertTrue(all(assembly.done(stage) for stage in assembly.stages))
            self.assertLess(abs(_math.degrees(assembly.value(assembly.stages[2]))), 4.0)

    def test_gripper_mimic_follows_drive(self):
        """The drive is servo driven and the fingers follow the official mimic law."""
        self.robot.set_opening("right", 0.0)
        self.robot.settle(600)
        closed = self.robot.data.qpos[self.robot.finger_right["right"]]
        closed_drive = self.robot.data.qpos[self.robot.drive["right"]]
        self.robot.set_opening("right", self.sim.GRIPPER_API_MAX)
        self.robot.settle(600)
        opened = self.robot.data.qpos[self.robot.finger_right["right"]]
        opened_drive = self.robot.data.qpos[self.robot.drive["right"]]
        self.assertLess(closed_drive, opened_drive)                 # drive closed
        self.assertGreater(closed, opened)                          # fingers followed
        self.assertGreater(abs(closed - opened), 0.5)
        # With the URDF force limits the pads meet each other before the joint
        # reaches its nominal closed angle (0.073 rad), so only the direction and
        # the rough magnitude are asserted - the exact stop depends on the
        # contact stiffness.
        self.assertLess(abs(closed), 0.25)


if __name__ == "__main__":
    unittest.main()

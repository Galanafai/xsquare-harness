import unittest

import numpy as np

from .observed import Simulation, VisualPlanner
from .run import transform


class ObservedTests(unittest.TestCase):
    def test_grasp_release_and_fall_are_driven_by_action_frames(self):
        world = Simulation("reachable")
        points = world.sample[1]
        surface = transform(points, world.frames[1])
        grasp = surface[surface[:, 2].argmax()]

        def command(xyz, opening):
            left = np.array([[*world.ee[0], 0, 0, 0, .9]])
            right = np.array([[*xyz, 0, 0, 0, opening]])
            return world.execute([left, right], 1)

        self.assertEqual(command(grasp, .1), [["grasp", "right_ee", "B"]])
        raised = grasp + [0, 0, .05]
        command(raised, .1)
        self.assertEqual(command(raised, .9), [["release", "right_ee", "B"]])
        for _ in range(12):
            command(raised, .9)
        self.assertAlmostEqual(transform(points, world.frames[1])[:, 2].min(), world.table_height)
        self.assertFalse(world.score()["assembled"])

    def test_visual_stage_needs_two_consecutive_confirmations(self):
        class Vision:
            def __init__(self):
                self.labels = iter(("main_lifted", "CONTINUE", "main_lifted", "main_lifted"))

            def decide(self, *_):
                return next(self.labels)

        planner = VisualPlanner(Vision())
        for _ in range(3):
            planner.decide({})
            self.assertEqual(planner.index, 0)
        planner.decide({})
        self.assertEqual(planner.index, 1)

    def test_v12_image_approach_reaches_blue_part_with_open_gripper(self):
        from .visual_pick import approach

        world = Simulation("reachable", .21, "v12")
        request, _ = world.observation("Pick up the blue body")
        actions, count = approach(request, *world.camera_views()["front"], .21)
        self.assertEqual(world.execute(actions, count), [])
        self.assertLess(world.diagnostics[-1]["blue_surface_mm"], 12)
        self.assertGreater(world.opening[1], .55)

    def test_v12_loads_full_size_colour_geometry(self):
        world = Simulation("reachable", .21, "v12")
        expected = [[66.06, 53.834, 200], [80, 51.87, 200],
                    [54, 17.264, 176.7], [20, 20.4, 54]]
        for mesh, dimensions, frame, layers in zip(world.mesh, expected, world.frames, world.layers):
            np.testing.assert_allclose(np.ptp(mesh.reshape(-1, 3), axis=0)*1000, dimensions, atol=.001)
            self.assertAlmostEqual(transform(mesh, frame)[..., 2].min(), .21)
            self.assertEqual(layers[1][1], (245, 245, 245))

    def test_v12_two_image_guided_pickups_keep_both_parts_held(self):
        from .visual_pick import approach, move_gripper

        world = Simulation("reachable", .21, "v12")
        for arm, part in ((1, "B"), (0, "A")):
            request, _ = world.observation("Pick up the part")
            self.assertEqual(world.execute(*approach(request, *world.camera_views()["front"], .21, arm)), [])
            request, _ = world.observation("Close the gripper")
            contact = world.execute(*move_gripper(request, world.ee[arm], .1, arm))
            self.assertEqual(contact[0][2], part)
            request, _ = world.observation("Lift the part")
            world.execute(*move_gripper(request, world.ee[arm] + [0, 0, .04], .1, arm))
        self.assertEqual(world.held, [0, 1])

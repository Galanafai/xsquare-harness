import unittest

import numpy as np

from .hybrid import approach_grasp, approach_seat, model_prefix, recover, state_vector
from .run import Workspace


class HybridTests(unittest.TestCase):
    def test_recovery_assembles_from_scattered_parts_without_seeding(self):
        world = Workspace()
        for stage in world.stages:
            with self.subTest(stage=stage.name):
                self.assertTrue(recover(world, stage))
        for index in (4, 1, 7, 9):
            distance, angle = world.errors(world.stages[index])
            self.assertLessEqual(distance, .001)
            self.assertLessEqual(angle, 1)

    def test_approach_leaves_part_on_table_and_gripper_open(self):
        world = Workspace()
        stage = world.stages[0]
        approach_grasp(world, stage)
        self.assertIsNone(world.held[stage.arm])
        np.testing.assert_array_equal(world.frames[stage.part], world.start[stage.part])
        self.assertGreater(world.opening[stage.arm], .55)

    def test_model_prefix_selects_progress_without_mutating_world(self):
        world = Workspace()
        stage = world.stages[0]
        approach_grasp(world, stage)
        actions = [np.tile(state_vector(world, arm), (2, 1)) for arm in range(2)]
        actions[stage.arm][0, 2] -= .006
        actions[stage.arm][0, 6] = .1
        actions[stage.arm][1] = actions[stage.arm][0]
        actions[stage.arm][1, 2] += .020
        self.assertEqual(model_prefix(world, actions, stage, 2), (True, 2))
        self.assertIsNone(world.held[stage.arm])

    def test_preseat_leaves_part_short_of_target_and_still_held(self):
        world = Workspace()
        for stage in world.stages:
            if stage.name in ("seat_core", "seat_pin"):
                self.assertTrue(approach_seat(world, stage))
                distance, angle = world.errors(stage)
                self.assertAlmostEqual(distance, .010)
                self.assertLessEqual(angle, 1)
                self.assertEqual(world.held[stage.arm], stage.part)
            self.assertTrue(recover(world, stage))

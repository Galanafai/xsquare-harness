"""Projection checks for the 5756 equidistant fisheye remap."""

import unittest

import numpy as np

from demos.demo_2_snapfit_carrot.experiments.v11.vla import fisheye


class ProjectionTests(unittest.TestCase):
    def test_center_points_along_the_optical_axis(self):
        directions, inside = fisheye.pixel_directions()
        center = directions[fisheye.HEIGHT // 2, fisheye.WIDTH // 2]
        np.testing.assert_allclose(center, [0.0, 0.0, -1.0], atol=0.01)
        self.assertTrue(inside[fisheye.HEIGHT // 2, fisheye.WIDTH // 2])

    def test_image_edges_point_up_down_left_right(self):
        directions, _ = fisheye.pixel_directions()
        middle_row = fisheye.HEIGHT // 2
        middle_col = fisheye.WIDTH // 2
        right = directions[middle_row, -2]
        left = directions[middle_row, 1]
        top = directions[1, middle_col]
        bottom = directions[-2, middle_col]
        self.assertGreater(right[0], 0.7)
        self.assertLess(left[0], -0.7)
        self.assertGreater(top[1], 0.7)
        self.assertLess(bottom[1], -0.7)

    def test_focal_length_matches_the_datasheet(self):
        # half diagonal / (D/2) = 400 px / 1.5638 rad
        self.assertAlmostEqual(fisheye.FOCAL_PX, 255.78, places=1)

    def test_remap_selects_the_right_cube_face(self):
        colors = {
            "px": (255, 0, 0), "nx": (0, 255, 0), "py": (0, 0, 255),
            "ny": (255, 255, 0), "pz": (255, 0, 255), "nz": (0, 255, 255),
        }
        faces = [np.full((fisheye.HEIGHT, fisheye.WIDTH, 3), colors[tag], np.uint8)
                 for tag in fisheye.FACE_TAGS]
        image = fisheye.remap(faces)
        self.assertEqual(image.shape, (fisheye.HEIGHT, fisheye.WIDTH, 3))
        self.assertEqual(image.dtype, np.uint8)
        row, col = fisheye.HEIGHT // 2, fisheye.WIDTH // 2
        np.testing.assert_array_equal(image[row, col], colors["nz"])
        np.testing.assert_array_equal(image[row, -2], colors["px"])
        np.testing.assert_array_equal(image[row, 1], colors["nx"])
        np.testing.assert_array_equal(image[1, col], colors["py"])
        np.testing.assert_array_equal(image[-2, col], colors["ny"])

    def test_remap_rejects_wrong_face_count(self):
        with self.assertRaises(ValueError):
            fisheye.remap([np.zeros((8, 8, 3), np.uint8)])


if __name__ == "__main__":
    unittest.main()

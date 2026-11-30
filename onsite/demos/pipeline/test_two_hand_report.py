import math
import unittest

from demos.pipeline.two_hand_report import analyse


def state(lg, lroll, rg, rroll, lz=0.0, rz=0.0):
    f = lambda g, r, z: {"gripper": g, "rotation_rpy": [math.radians(r), 0.0, 0.0], "position": [0, 0, z]}
    return {"left_ee": f(lg, lroll, lz), "right_ee": f(rg, rroll, rz)}


class TwoHandReportTests(unittest.TestCase):
    def test_left_holds_the_cup_and_right_pours(self):
        states = [state(0, 0, 0, 0)] * 2 + [state(0.5, 2, 0.4, 5)] * 3 + [state(0.5, 3, 0.4, -60)] * 4 + [state(0.5, 1, 0.4, -5)]
        r = analyse(states)
        self.assertEqual(r["both_holding"], 8)
        self.assertEqual(r["right_ee"]["longest_tilt_while_other_holds_steady"], 4)
        self.assertEqual(r["left_ee"]["longest_tilt_while_other_holds_steady"], 0)
        self.assertEqual(r["right_ee"]["max_tilt_deg"], 60.0)

    def test_one_hand_only_has_no_two_hand_pour(self):
        states = [state(0, 0, 0.4, -70)] * 6
        r = analyse(states)
        self.assertEqual(r["both_holding"], 0)
        self.assertEqual(r["right_ee"]["longest_tilt_while_other_holds_steady"], 0)

    def test_a_cup_held_by_the_rim_with_open_fingers_counts_as_holding(self):
        # left gripper command 0.00 but the hand is lifted: it holds the cup; right tilts the bottle
        states = [state(0.0, 5, 0.4, -85, lz=0.12)] * 5
        r = analyse(states)
        self.assertEqual(r["both_holding"], 5)
        self.assertEqual(r["right_ee"]["longest_tilt_while_other_holds_steady"], 5)

    def test_the_other_hand_must_stay_steady(self):
        states = [state(0.5, 40, 0.4, -60)] * 5                   # both tilt: not a hold-and-pour
        r = analyse(states)
        self.assertEqual(r["right_ee"]["longest_tilt_while_other_holds_steady"], 0)


if __name__ == "__main__":
    unittest.main()

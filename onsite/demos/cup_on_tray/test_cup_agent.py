"""Offline tests with simulated vision classifications."""

import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from demos.cup_on_tray.cup_agent import CupAgent
from demos.harness import VisionAgent


class CupAgentTests(unittest.TestCase):
    def setUp(self):
        self.agent = CupAgent("http://localhost/unused", "mock-vision")

    def decide(self, status, previous):
        goal = "Pick up the cup and place it upright on the tray."
        with patch.object(VisionAgent, "decide", return_value=status):
            return self.agent.decide({}, goal, previous, [previous])

    def test_cup_still_on_table_retries_grasp(self):
        self.assertEqual(
            self.decide("ON_TABLE", "Lift the cup."),
            "Grasp the cup and lift it clear of the table.",
        )

    def test_held_cup_moves_to_placement(self):
        self.assertEqual(
            self.decide("HELD", "Lift the cup."),
            "Place the cup upright on the tray and release it.",
        )

    def test_released_cup_on_tray_requests_operator_stop(self):
        log = io.StringIO()
        with redirect_stdout(log), self.assertRaisesRegex(ValueError, "Operator"):
            self.decide("DONE", "Place the cup on the tray.")
        self.assertIn("End the session in WebUI", log.getvalue())

    def test_uncertain_or_unrecognized_status_requests_operator_stop(self):
        for status in ("UNCERTAIN", "unexpected"):
            with self.subTest(status=status):
                with redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                    self.decide(status, "Lift the cup.")

"""Tests for the Case 1 staged schedule planner and its relay wiring."""

import unittest

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from demos.harness import Harness, pack, unpack
from demos.demo_2_snapfit_carrot.cases import CASE_1_V21, CASE_1_V21_PLAIN, CASES
from demos.demo_2_snapfit_carrot.schedule_agent import (
    ScheduleAgent, factory, timeline, total_requests,
)

ARMS = ("left_ee", "right_ee")
COLOUR_WORDS = ("red", "blue", "yellow", "green", "orange", "purple")


class WhitePartWordingTests(unittest.TestCase):
    """v19-v21 white set: one filament, hand-drawn black marks."""

    def test_no_table_names_a_colour(self):
        for spec in (CASE_1_V21, CASE_1_V21_PLAIN):
            for stage in spec.stages:
                for colour in COLOUR_WORDS:
                    self.assertNotIn(colour, stage.instruction.lower(),
                                     f"{spec.parts}/{stage.name}")

    def test_default_table_uses_the_design_mark_language(self):
        text = " ".join(stage.instruction for stage in CASE_1_V21.stages).lower()
        for word in ("dot", "arrow", "face up"):
            self.assertIn(word, text)

    def test_plain_table_describes_the_parts_by_shape(self):
        text = " ".join(stage.instruction for stage in CASE_1_V21_PLAIN.stages).lower()
        for shape in ("wide cover plate", "long white body", "thin white bar",
                      "small white pin", "thick white shaft", "round hole"):
            self.assertIn(shape, text)

    def test_both_tables_keep_the_v21_order_slot_and_pin_and_budget(self):
        # The white table-push design inserts C and D before A/B.
        for spec in (CASE_1_V21, CASE_1_V21_PLAIN):
            self.assertEqual([stage.name for stage in spec.stages],
                             ["core_push", "pin", "ab_seat", "fold", "place"])
            self.assertEqual([stage.budget for stage in spec.stages],
                             [15, 10, 15, 8, 7])
            self.assertEqual(total_requests(spec), 55)

    def test_v21_is_the_default_and_plain_is_selectable(self):
        self.assertIs(CASES[(1, "v21")], CASE_1_V21)
        self.assertIs(CASES[(1, "v21plain")], CASE_1_V21_PLAIN)


def observation(goal):
    return {
        "embodiment": "quanta_x1_pro/gripper-g",
        "normalization": "provided",
        "instruction": goal,
        "observation": {
            "state": {name: {"position": [0.29, 0.02, 0.37],
                             "rotation_rpy": [0, 0, 0], "gripper": 0.1}
                      for name in ARMS},
            "images": {name: "aW1hZ2U=" for name in
                       ("front", "left_wrist", "right_wrist")},
        },
    }


class ScheduleUnitTests(unittest.TestCase):
    def test_every_request_index_maps_to_the_expected_stage(self):
        agent = ScheduleAgent(CASE_1_V21)
        expected = list(timeline(CASE_1_V21))
        self.assertEqual(len(expected), total_requests(CASE_1_V21))
        for index, _, instruction in expected:
            self.assertEqual(agent.decide({}, "ignored", None, ["x"] * index),
                             instruction)

    def test_stage_boundaries(self):
        agent = ScheduleAgent(CASE_1_V21)
        index = 0
        for stage in CASE_1_V21.stages:
            for offset in (0, stage.budget - 1):
                agent.decide({}, "ignored", None, ["x"] * (index + offset))
                self.assertEqual(agent.stage, stage.name, index + offset)
            index += stage.budget

    def test_exhausted_schedule_asks_operator(self):
        with self.assertRaisesRegex(ValueError, "Schedule complete"):
            ScheduleAgent(CASE_1_V21).decide(
                {}, "ignored", None, ["x"] * total_requests(CASE_1_V21))

    def test_goal_text_is_ignored(self):
        agent = ScheduleAgent(CASE_1_V21)
        first = CASE_1_V21.stages[0].instruction
        self.assertEqual(agent.decide({}, "Case 1 official wording", None, []), first)
        self.assertEqual(agent.decide({}, "anything at all", None, []), first)

    def test_factory_needs_no_agent_service(self):
        self.assertIsInstance(factory(CASE_1_V21)(), ScheduleAgent)


class ScheduleRelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_relay_drives_all_stages_and_normalizes_the_goal(self):
        received = []
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})

        async def backend(ws):
            await ws.send(metadata)
            try:
                async for frame in ws:
                    received.append(unpack(frame)["instruction"])
                    await ws.send(response)
            except ConnectionClosedError:
                pass

        total = total_requests(CASE_1_V21)
        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, factory(CASE_1_V21)(), agent_every=1, verbose=False)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    goal = "Assemble the SnapFit Carrot toy."
                    for index in range(total):
                        # Change spacing and case mid-run: the normalized
                        # session key must not reset the schedule.
                        text = ("  assemble   THE snapfit carrot toy.  "
                                if index == 40 else goal)
                        await client.send(pack(observation(text)))
                        self.assertEqual(await client.recv(), response)
                    await client.send(pack(observation(goal)))
                    with self.assertRaises(ConnectionClosedError):
                        await client.recv()

        expected = [instruction for _, _, instruction in timeline(CASE_1_V21)]
        self.assertEqual(received, expected)


if __name__ == "__main__":
    unittest.main()

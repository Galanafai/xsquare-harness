"""No hardware or paid API calls: exercise stage gates and wire preservation."""

import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from demos.harness import pack, unpack
from demos.demo_3_cybermagic.orchestrator import (
    CyberMagicRelay, OperatorGate, Recorder, StageAgent, STAGES, vision_factory,
)


def observation():
    return {
        "embodiment": "quanta_x1_pro/gripper-g",
        "normalization": "provided",
        "instruction": "Use the right cup to cover the fruit.",
        "observation": {
            "images": {view: b"\xff\xd8test\xff\xd9" for view in
                       ("front", "left_wrist", "right_wrist")},
            "state": {arm: {"position": [0.2, 0.1, 0.3],
                            "rotation_rpy": [0, 0, 0], "gripper": 0.1}
                      for arm in ("left_ee", "right_ee")},
        },
        "control_context": {"station": "preserve-this"},
    }


class Assessor:
    def __init__(self, status):
        self.status, self.reason = status, "mock image evidence"

    def decide(self, *args):
        return self.status


class StageTests(unittest.TestCase):
    def test_full_sequence_progresses_only_on_observed_completion(self):
        class ScriptedAssessor(Assessor):
            def __init__(self):
                super().__init__(None)
                self.statuses = iter(["ACTIVE", "COMPLETE", "ACTIVE",
                                      "COMPLETE", "ACTIVE", "COMPLETE"])
                self.calls = 0

            def decide(self, *args):
                self.calls += 1
                return next(self.statuses)

        with tempfile.TemporaryDirectory() as root:
            assessor = ScriptedAssessor()
            recorder = Recorder(root, "full")
            agent = StageAgent("full", recorder, max_requests=6, assessor=assessor,
                               auto_advance=True)
            history = []
            for index in range(15):
                expected_stage = ("grasp", "align", "lower")[index // 5]
                instruction = agent.decide(observation(), "full goal", None, history)
                history.append(instruction)
                self.assertEqual(instruction, STAGES[expected_stage]["instruction"])
            with self.assertRaises(OperatorGate) as final:
                agent.decide(observation(), "full goal", None, history)
            self.assertTrue(final.exception.completed)
            self.assertEqual(agent.stage, "lower")
            self.assertEqual(assessor.calls, 6)
            self.assertEqual(assessor.reference_images, observation()["observation"]["images"])
            transitions = [json.loads(s) for s in (recorder.path / "events.jsonl").read_text().splitlines()
                           if json.loads(s)["event"] == "stage_transition"]
            self.assertEqual([t["to_stage"] for t in transitions], ["align", "lower"])
            self.assertEqual(len(list(recorder.path.glob("*_original.msgpack"))), 16)

    def test_full_sequence_requires_vision_and_never_advances_on_uncertainty(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "requires vision"):
                StageAgent("full", Recorder(root, "full"), auto_advance=True)
            agent = StageAgent("full", Recorder(root, "full"),
                               assessor=Assessor("UNCERTAIN"), auto_advance=True)
            with self.assertRaises(OperatorGate) as stopped:
                agent.decide(observation(), "full goal", None, [])
            self.assertFalse(stopped.exception.completed)
            self.assertEqual(agent.stage, "grasp")

    def test_default_checks_first_and_sixth_requests(self):
        class CountingAssessor(Assessor):
            calls = 0

            def decide(self, *args):
                self.calls += 1
                return super().decide(*args)

        with tempfile.TemporaryDirectory() as root:
            assessor = CountingAssessor("ACTIVE")
            agent = StageAgent("grasp", Recorder(root, "grasp"), assessor=assessor)
            history = []
            for index in range(6):
                history.append(agent.decide(observation(), "goal", None, history))
                self.assertEqual(assessor.calls, 1 if index < 5 else 2)

    def test_grasp_judge_does_not_require_fruit_or_an_already_held_cup(self):
        class ScopeAssessor:
            reason = "empty cup on table is a valid start"

            def decide(self, observation, prompt, previous, history):
                self.prompt = prompt
                return "ACTIVE"

        with tempfile.TemporaryDirectory() as root:
            assessor = ScopeAssessor()
            agent = StageAgent("grasp", Recorder(root, "grasp"), assessor=assessor)
            instruction = agent.decide(observation(), "cover the fruit", None, [])
            self.assertEqual(instruction, STAGES["grasp"]["instruction"])
            self.assertIn("No fruit is required or expected", assessor.prompt)
            self.assertIn("both grippers are closed at home", assessor.prompt)
            self.assertNotIn("Do not infer hidden fruit coverage", assessor.prompt)

    def test_completion_uncertainty_and_unknown_labels_gate_before_actions(self):
        for status in ("COMPLETE", "UNCERTAIN", "unexpected"):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as root:
                recorder = Recorder(root, "grasp")
                agent = StageAgent("grasp", recorder, assessor=Assessor(status))
                with self.assertRaises(OperatorGate):
                    agent.decide(observation(), "goal", None, [])
                self.assertEqual(agent.stage, "grasp")
                self.assertTrue((recorder.path / "0000_front.jpg").exists())

    def test_vision_failure_has_no_blind_fallback(self):
        class FailedAssessor:
            def decide(self, *args):
                raise TimeoutError("private API details must not be logged")
        with tempfile.TemporaryDirectory() as root:
            recorder = Recorder(root, "align")
            agent = StageAgent("align", recorder, assessor=FailedAssessor())
            with self.assertRaises(OperatorGate):
                agent.decide(observation(), "goal", None, [])
            self.assertNotIn("private API details", (recorder.path / "events.jsonl").read_text())

    def test_budget_never_advances_to_another_stage(self):
        with tempfile.TemporaryDirectory() as root:
            agent = StageAgent("grasp", Recorder(root, "grasp"), max_requests=1)
            self.assertEqual(agent.decide(observation(), "goal", None, []),
                             STAGES["grasp"]["instruction"])
            with self.assertRaises(OperatorGate):
                agent.decide(observation(), "goal", None, ["previous"])
            self.assertEqual(agent.stage, "grasp")

    def test_vision_requires_explicit_model_and_key(self):
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(ValueError, "AGENT_MODEL"):
                vision_factory()

    def test_vision_adapter_sends_three_images_and_accepts_status(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "private.json"
            config.write_text(json.dumps({"model": "google/gemini-test",
                                          "api_key": "mock-test-key"}))
            reply = {"choices": [{"message": {"content": json.dumps(
                {"instruction": "ACTIVE", "reason": "cup remains on table"})}}]}
            with patch.dict("os.environ", {}, clear=True), patch(
                "urllib.request.urlopen",
                return_value=io.BytesIO(json.dumps(reply).encode()),
            ) as request:
                assessor = vision_factory(config)()
                status = assessor.decide(observation(), "judge stage", None, [])
            self.assertEqual(status, "ACTIVE")
            outbound = request.call_args.args[0]
            self.assertEqual(outbound.full_url,
                             "https://openrouter.ai/api/v1/chat/completions")
            self.assertEqual(outbound.get_header("Authorization"), "Bearer mock-test-key")
            body = json.loads(outbound.data)
            self.assertEqual(body["model"], "google/gemini-test")
            content = body["messages"][1]["content"]
            self.assertEqual(len([c for c in content if c["type"] == "image_url"]), 3)


class RelayTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_flow_keeps_one_connection_until_final_completion(self):
        statuses = iter(["ACTIVE", "COMPLETE", "ACTIVE", "COMPLETE", "ACTIVE", "COMPLETE"])

        class FullAssessor(Assessor):
            def decide(self, *args):
                return next(statuses)

        received = []
        response = pack({"actions": {"mock": True}})

        async def backend(ws):
            await ws.send(pack({"model": "mock"}))
            async for frame in ws:
                received.append(unpack(frame))
                await ws.send(response)

        with tempfile.TemporaryDirectory() as root:
            async with serve(backend, "127.0.0.1", 0) as upstream:
                url = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
                relay = CyberMagicRelay(url, stage="full", record_dir=root,
                                       vision_every=1,
                                       assessor_factory=lambda: FullAssessor(None))
                async with serve(relay.handle, "127.0.0.1", 0) as server:
                    local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    async with connect(local) as client:
                        await client.recv()
                        for _ in range(3):
                            await client.send(pack(observation()))
                            self.assertEqual(await client.recv(), response)
                        await client.send(pack(observation()))
                        with self.assertRaises(ConnectionClosedOK):
                            await client.recv()
            self.assertEqual([r["instruction"] for r in received],
                             [STAGES[s]["instruction"] for s in ("grasp", "align", "lower")])
            self.assertTrue(all(len(r["observation"]["images"]) == 3 for r in received))
            records = list(Path(root).glob("*/events.jsonl"))
            events = [json.loads(s)["event"] for s in records[0].read_text().splitlines()]
            self.assertEqual(events.count("stage_transition"), 2)
            self.assertIn("task_complete", events)

    async def test_completion_is_normal_close_but_uncertainty_is_not_success(self):
        for status, expected_error, expected_event in (
            ("COMPLETE", ConnectionClosedOK, "stage_complete"),
            ("UNCERTAIN", ConnectionClosedError, "operator_required"),
        ):
            received = []

            async def backend(ws):
                await ws.send(pack({"model": "mock"}))
                async for frame in ws:
                    received.append(frame)

            with self.subTest(status=status), tempfile.TemporaryDirectory() as root:
                async with serve(backend, "127.0.0.1", 0) as upstream:
                    url = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
                    relay = CyberMagicRelay(url, stage="align", record_dir=root,
                                           assessor_factory=lambda: Assessor(status))
                    async with serve(relay.handle, "127.0.0.1", 0) as server:
                        local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                        async with connect(local) as client:
                            await client.recv()
                            await client.send(pack(observation()))
                            with self.assertRaises(expected_error):
                                await client.recv()
                self.assertEqual(received, [])
                records = list(Path(root).glob("*/events.jsonl"))
                events = [json.loads(s)["event"] for s in records[0].read_text().splitlines()]
                self.assertIn(expected_event, events)

    async def test_actions_and_control_fields_preserved_recorded_and_no_auto_restart(self):
        received = []
        response = pack({"actions": {"left_ee": {"test": [1]},
                                     "right_ee": {"test": [2]}},
                         "diagnostic": "unchanged"})

        async def backend(ws):
            await ws.send(pack({"model": "mock"}))
            async for frame in ws:
                received.append(unpack(frame))
                await ws.send(response)

        with tempfile.TemporaryDirectory() as root:
            async with serve(backend, "127.0.0.1", 0) as upstream:
                url = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
                relay = CyberMagicRelay(url, stage="grasp", record_dir=root,
                                       assessor_factory=lambda: Assessor("ACTIVE"))
                async with serve(relay.handle, "127.0.0.1", 0) as server:
                    local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                    # A connection-only model probe must not consume the stage.
                    async with connect(local) as client:
                        await client.recv()
                    # Yield until the server has released its first connection.
                    for _ in range(100):
                        if not relay.lock.locked():
                            break
                        await asyncio.sleep(0.001)
                    async with connect(local) as client:
                        await client.recv()
                        await client.send(pack(observation()))
                        self.assertEqual(await client.recv(), response)
                    for _ in range(100):
                        if not relay.lock.locked():
                            break
                        await asyncio.sleep(0.001)
                    async with connect(local) as client:
                        with self.assertRaises(ConnectionClosedError):
                            await client.recv()
            self.assertEqual(len(received), 1)
            actual = received[0]
            expected = observation()
            expected["instruction"] = STAGES["grasp"]["instruction"]
            self.assertEqual(actual, expected)
            recordings = list(Path(root).glob("*/0000_response.msgpack"))
            self.assertEqual(len(recordings), 1)
            self.assertEqual(recordings[0].read_bytes(), response)
            original = unpack((recordings[0].parent / "0000_original.msgpack").read_bytes())
            self.assertEqual(original, observation())
            events = [json.loads(s) for s in (recordings[0].parent / "events.jsonl").read_text().splitlines()]
            self.assertIn("vision", [e["event"] for e in events])


if __name__ == "__main__":
    unittest.main()

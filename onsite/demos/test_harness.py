"""Protocol and relay checks for the Demo 2 harness, including the RTC loop.

No robot and no real WALLX connection is used: a loopback WebSocket stands in
for the model service.
"""

import contextlib
import io
import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from demos.harness import (Harness, build_agent, frame_schema, pack, reply_status,
                           unpack, validate_request)

ARMS = ("left_ee", "right_ee")


def observation(goal="Assemble the SnapFit Carrot."):
    return {
        "embodiment": "quanta_x1_pro/gripper-g",
        "normalization": "provided",
        "instruction": goal,
        "observation": {
            "state": {name: {"position": [0.29, 0.02, 0.37], "rotation_rpy": [0, 0, 0], "gripper": 0.1}
                      for name in ARMS},
            "images": {name: "aW1hZ2U=" for name in ("front", "left_wrist", "right_wrist")},
        },
    }


def chunk(frames=27):
    return {arm: {"position": [[0.3, 0.0, 0.4]] * frames,
                  "rotation_rpy": [[0.0, 0.0, 0.0]] * frames,
                  "gripper": [0.2] * frames} for arm in ARMS}


def rtc_request():
    request = observation()
    request.update(use_rtc=True, inference_delay=4, prev_action_chunk=chunk(), s_model=6)
    return request


class Planner:
    def __init__(self):
        self.reason = "test"

    def decide(self, obs, goal, previous, history):
        return "Shifted instruction."


class StationDiagnosticsTests(unittest.TestCase):
    def test_raw_jpeg_bytes_views_are_accepted(self):
        # The service advertises 'jpeg_bytes' as a supported transport; a WebUI
        # that uses it must not be rejected by the relay.
        request = observation()
        for name in ("front", "left_wrist", "right_wrist"):
            request["observation"]["images"][name] = b"\xff\xd8\xff\xe0jpeg"
        validate_request(request)

    def test_empty_or_non_jpeg_view_is_rejected(self):
        for bad in ("", b"", 123):
            request = observation()
            request["observation"]["images"]["front"] = bad
            with self.assertRaises(ValueError):
                validate_request(request)

    def test_frame_schema_never_copies_image_payloads(self):
        request = rtc_request()
        schema = frame_schema(request)
        self.assertEqual(schema["image_keys"], ["front", "left_wrist", "right_wrist"])
        for view in schema["images"].values():
            self.assertLessEqual(set(view), {"type", "chars", "bytes", "data_url", "jpeg_prefix"})
            self.assertEqual(view["type"], "str")
        self.assertEqual(schema["instruction"], "Assemble the SnapFit Carrot.")
        self.assertEqual(schema["rtc"]["use_rtc"], True)
        self.assertEqual(schema["rtc"]["s_model"], 6)
        self.assertIn("arms", schema["rtc"]["prev_action_chunk"])
        encoded = json.dumps(schema)
        self.assertNotIn("aW1hZ2U=", encoded)          # base64 payload stays out
        self.assertNotIn(str([0.3, 0.0, 0.4]), encoded)  # action rows stay out

    def test_frame_schema_reports_bytes_transport(self):
        request = observation()
        request["observation"]["images"]["front"] = b"\xff\xd8\xff\xe0" + b"0" * 100
        self.assertEqual(frame_schema(request)["images"]["front"],
                         {"type": "bytes", "bytes": 104})

    def test_reply_status_keeps_rtc_and_error_only(self):
        reply = {"actions": {"left_ee": {}}, "rtc": {"enabled": True,
                                                     "reason": "matched_plan",
                                                     "plan_number": 1,
                                                     "effective_delay": 4,
                                                     "unused": "x"},
                 "server_timing": {"infer_ms": 90}}
        status = reply_status(reply)
        self.assertEqual(status["rtc"], {"enabled": True, "reason": "matched_plan",
                                         "plan_number": 1, "effective_delay": 4})
        self.assertNotIn("actions", status)
        self.assertEqual(reply_status({"error": {"code": "cb_prefix_mismatch"}})["error"],
                         "{'code': 'cb_prefix_mismatch'}")


class FrameDumpTests(unittest.IsolatedAsyncioTestCase):
    async def test_frame_dump_is_one_line_per_session_and_carries_no_payloads(self):
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True},
                         "rtc": {"enabled": True, "reason": "matched_plan"}})

        async def backend(ws):
            await ws.send(metadata)
            async for _ in ws:
                await ws.send(response)

        captured = io.StringIO()
        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, None, dump_frame=True)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    with contextlib.redirect_stdout(captured):
                        for _ in range(2):
                            await client.send(pack(observation()))
                            await client.recv()

        lines = [json.loads(line) for line in captured.getvalue().splitlines()
                 if line.startswith("{")]
        dumps = [line for line in lines if line.get("event") == "frame_dump"]
        self.assertEqual(len(dumps), 1)
        self.assertEqual(dumps[0]["image_keys"], ["front", "left_wrist", "right_wrist"])
        self.assertEqual(dumps[0]["rtc"], {})
        self.assertNotIn("aW1hZ2U=", captured.getvalue())
        chunks = [line for line in lines if line.get("event") == "chunk"]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["reply"]["rtc"], {"enabled": True,
                                                     "reason": "matched_plan"})


    async def test_drop_extra_views_keeps_the_three_documented_cameras(self):
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})
        seen = []

        async def backend(ws):
            await ws.send(metadata)
            async for frame in ws:
                seen.append(unpack(frame))
                await ws.send(response)

        request = observation()
        request["observation"]["images"]["closeup"] = "Y2xvc2U="
        captured = io.StringIO()
        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, None, dump_frame=True, drop_extra_views=True)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    with contextlib.redirect_stdout(captured):
                        await client.send(pack(request))
                        await client.recv()

        self.assertEqual(sorted(seen[0]["observation"]["images"]),
                         ["front", "left_wrist", "right_wrist"])
        dump = [json.loads(line) for line in captured.getvalue().splitlines()
                if line.startswith("{") and '"frame_dump"' in line][0]
        self.assertIn("closeup", dump["image_keys"])
        self.assertTrue(dump["dropped_extra_views"])


class RtcValidationTests(unittest.TestCase):
    def test_plain_request_still_valid(self):
        validate_request(observation())

    def test_documented_rtc_request_is_accepted(self):
        validate_request(rtc_request())

    def test_partial_rtc_is_rejected(self):
        for field in ("use_rtc", "inference_delay", "prev_action_chunk"):
            request = rtc_request()
            request.pop(field)
            with self.assertRaises(ValueError):
                validate_request(request)

    def test_use_rtc_false_without_a_previous_chunk_is_accepted(self):
        request = rtc_request()
        request.pop("prev_action_chunk")
        request.pop("inference_delay")
        request["use_rtc"] = False
        validate_request(request)
        request["prev_action_chunk"] = rtc_request()["prev_action_chunk"]
        with self.assertRaises(ValueError):       # false WITH a chunk is still malformed
            validate_request(request)

    def test_rtc_without_s_model_is_accepted(self):
        # The deployed service accepts RTC without s_model; the guide omits it.
        request = rtc_request()
        request.pop("s_model")
        validate_request(request)

    def test_flat_rtc_prefix_is_accepted(self):
        request = rtc_request()
        rows = []
        for arm in ("left_ee", "right_ee"):
            block = request["prev_action_chunk"][arm]
            for index in range(np.asarray(block["position"]).shape[0]):
                rows.append(np.concatenate([
                    np.asarray(block["position"][index]).reshape(-1),
                    np.asarray(block["rotation_rpy"][index]).reshape(-1),
                    np.asarray(block["gripper"][index]).reshape(-1),
                ]))
        flat = np.asarray(rows, dtype=np.float32)
        # [left|right] per row, 14 columns.
        left = flat[:27]
        right = flat[27:]
        request["prev_action_chunk"] = np.concatenate([left, right], axis=1)
        validate_request(request)

    def test_flat_rtc_prefix_wrong_width_is_rejected(self):
        request = rtc_request()
        request["prev_action_chunk"] = np.zeros((27, 13), dtype=np.float32)
        with self.assertRaises(ValueError):
            validate_request(request)

    def test_malformed_rtc_is_rejected(self):
        cases = (
            lambda r: r.update(use_rtc=False),
            lambda r: r.update(use_rtc="yes"),
            lambda r: r.update(inference_delay=6),
            lambda r: r.update(inference_delay=True),
            lambda r: r.update(s_model=32),
            lambda r: r.update(s_model="6"),
            lambda r: r.update(prev_action_chunk=[]),
            lambda r: r["prev_action_chunk"].pop("right_ee"),
            lambda r: r["prev_action_chunk"]["left_ee"].update(gripper=[0.2]),
            lambda r: r["prev_action_chunk"]["left_ee"].update(position=[[float("nan")] * 3] * 27),
            lambda r: r["prev_action_chunk"]["left_ee"].update(gripper=[0.2] * 26),
        )
        for change in cases:
            request = rtc_request()
            change(request)
            with self.assertRaises(ValueError):
                validate_request(request)


class RelayRtcTests(unittest.IsolatedAsyncioTestCase):
    async def test_relay_forwards_rtc_unchanged_and_only_rewrites_instruction(self):
        received = []
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})

        async def backend(ws):
            await ws.send(metadata)
            async for frame in ws:
                received.append(unpack(frame))
                await ws.send(response)

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, Planner(), agent_every=1)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    for request in (observation(), rtc_request()):
                        await client.send(pack(request))
                        self.assertEqual(await client.recv(), response)

        first, second = received
        self.assertEqual(first["instruction"], "Shifted instruction.")
        self.assertEqual(second["instruction"], "Shifted instruction.")
        for key in ("use_rtc", "inference_delay", "s_model"):
            self.assertEqual(second[key], rtc_request()[key])
        for arm in ARMS:
            for field in ("position", "rotation_rpy", "gripper"):
                self.assertEqual(np.asarray(second["prev_action_chunk"][arm][field]).shape,
                                 np.asarray(rtc_request()["prev_action_chunk"][arm][field]).shape)
        self.assertEqual(second["observation"], observation()["observation"])


class CountingPlanner:
    def __init__(self):
        self.reason = "test"
        self.seen = []

    def decide(self, obs, goal, previous, history):
        self.seen.append(len(history))
        return "Counting instruction."


class SessionClockTests(unittest.IsolatedAsyncioTestCase):
    async def run_requests(self, planner, requests):
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})

        async def backend(ws):
            await ws.send(metadata)
            async for frame in ws:
                await ws.send(response)

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, planner, agent_every=1, verbose=False)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    for request in requests:
                        await client.send(pack(request))
                        self.assertEqual(await client.recv(), response)

    async def test_history_outlives_eight_requests(self):
        planner = CountingPlanner()
        await self.run_requests(planner, [observation() for _ in range(20)])
        self.assertEqual(planner.seen, list(range(20)))

    async def test_goal_spacing_and_case_do_not_reset_the_session(self):
        planner = CountingPlanner()
        await self.run_requests(planner, [
            observation("Assemble the toy."),
            observation("  assemble   THE toy.  "),
        ])
        self.assertEqual(planner.seen, [0, 1])

    async def test_a_real_goal_change_resets_the_session(self):
        planner = CountingPlanner()
        await self.run_requests(planner, [
            observation("Assemble the toy."),
            observation("Place the cup on the tray."),
        ])
        self.assertEqual(planner.seen, [0, 0])


class UpstreamCloseTests(unittest.IsolatedAsyncioTestCase):
    async def test_upstream_drop_closes_downstream_with_1011(self):
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})

        async def backend(ws):
            await ws.send(metadata)
            async for frame in ws:
                await ws.send(response)
                await ws.close()
                return

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, Planner(), agent_every=1, verbose=False,
                            upstream_retries=0, keep_open=False)  # legacy behaviour
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    await client.send(pack(observation()))
                    self.assertEqual(await client.recv(), response)
                    await client.send(pack(observation()))
                    with self.assertRaises(ConnectionClosedError):
                        await client.recv()
                    self.assertEqual(client.close_code, 1011)


class UpstreamRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_dropped_upstream_is_reconnected_and_rtc_is_dropped(self):
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})
        seen = []
        connections = {"count": 0}

        async def backend(ws):
            connections["count"] += 1
            await ws.send(metadata)
            async for frame in ws:
                seen.append(unpack(frame))
                if connections["count"] == 1:
                    # Drop the socket instead of replying.
                    await ws.close()
                    return
                await ws.send(response)

        async with serve(backend, "127.0.0.1", 0) as upstream:
            uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
            relay = Harness(uri, {}, Planner(), agent_every=1, verbose=False,
                            upstream_retries=1, retry_delay=0)
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                async with connect(local) as client:
                    await client.recv()
                    await client.send(pack(rtc_request()))
                    self.assertEqual(await client.recv(), response)

        self.assertEqual(connections["count"], 2)
        self.assertEqual(len(seen), 2)
        self.assertIn("use_rtc", seen[0])
        self.assertNotIn("use_rtc", seen[1])
        self.assertNotIn("prev_action_chunk", seen[1])
        self.assertEqual(seen[1]["instruction"], "Shifted instruction.")
        self.assertEqual(seen[1]["observation"], observation()["observation"])


class AgentServiceTests(unittest.TestCase):
    def test_planner_without_service_needs_no_env(self):
        seen = []

        def factory(url, model, key):
            seen.append((url, model, key))
            return object()

        args = SimpleNamespace(passthrough=False)
        with patch.dict(os.environ, {}, clear=True):
            agent = build_agent(args, factory, needs_agent_service=False)
        self.assertIsNotNone(agent)
        self.assertEqual(seen, [("", "", "")])

    def test_vision_planner_still_requires_env(self):
        args = SimpleNamespace(passthrough=False)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "AGENT_CHAT_URL"):
                build_agent(args, lambda *a: object(), needs_agent_service=True)

    def test_passthrough_builds_no_agent(self):
        args = SimpleNamespace(passthrough=True)
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(
                build_agent(args, lambda *a: object(), needs_agent_service=True))


if __name__ == "__main__":
    unittest.main()

"""Exercise the Demo 2 relay using loopback WebSockets and mock vision."""

import base64
import unittest
from pathlib import Path
from unittest.mock import patch

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from demos.harness import Harness, VisionAgent, pack, unpack
from demos.demo_2_snapfit_carrot.snapfit_agent import (
    ALIGN, BUTTON_GOAL, GRASP, PRESS, SnapFitAgent,
)


class SnapFitTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_press_and_session_reset(self):
        views = Path(__file__).with_name("synthetic_views")
        pose = {"position": [0.29, 0.02, 0.37], "rotation_rpy": [0, 0, 0], "gripper": 0.1}
        request = pack({
            "instruction": BUTTON_GOAL,
            "normalization": "provided",
            "embodiment": "quanta_x1_pro/gripper-g",
            "observation": {
                "images": {
                    name: base64.b64encode((views / f"{name}.jpg").read_bytes()).decode()
                    for name in ("front", "left_wrist", "right_wrist")
                },
                "state": {"left_ee": pose, "right_ee": pose},
            },
        })
        metadata = pack({"model": "mock-wallx"})
        response = pack({"actions": {"mock": True}})
        instructions = []

        async def model(ws):
            await ws.send(metadata)
            try:
                async for frame in ws:
                    instructions.append(unpack(frame)["instruction"])
                    await ws.send(response)
            except ConnectionClosedError:
                self.assertEqual(ws.close_code, 1011)

        async with serve(model, "127.0.0.1", 0) as upstream:
            upstream_port = upstream.sockets[0].getsockname()[1]
            relay = Harness(
                f"ws://127.0.0.1:{upstream_port}",
                agent=SnapFitAgent("http://localhost/unused", "mock-vision"),
                agent_every=1,
            )
            async with serve(relay.handle, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                for ending in ("PARTIAL", "ALIGNED", "SEATED", "UNCERTAIN"):
                    with self.subTest(ending=ending), patch.object(
                        VisionAgent, "decide", side_effect=["ON_TABLE", "HELD", "ALIGNED", ending]
                    ):
                        async with connect(f"ws://127.0.0.1:{port}") as client:
                            self.assertEqual(await client.recv(), metadata)
                            for _ in range(3):
                                await client.send(request)
                                self.assertEqual(await client.recv(), response)
                            await client.send(request)
                            with self.assertRaises(ConnectionClosedError):
                                await client.recv()
        self.assertEqual(instructions, [GRASP, ALIGN, PRESS] * 4)

    def test_wrong_case_stops_before_calling_vision(self):
        agent = SnapFitAgent("http://localhost/unused", "mock-vision")
        with patch.object(VisionAgent, "decide") as vision:
            with self.assertRaisesRegex(ValueError, "Operator"):
                agent.decide({}, "Assemble the entire toy.", None, [])
            vision.assert_not_called()

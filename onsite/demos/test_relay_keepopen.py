"""The relay must keep the robot connection open when Wall-X or our own code fails.

A loopback WebSocket stands in for Wall-X; no robot and no network.
"""

import asyncio
import unittest

from websockets.asyncio.client import connect
from websockets.asyncio.server import serve

from demos.harness import Harness, build_prewarm_request, pack, unpack
from demos.test_harness import Planner, observation

METADATA = pack({"model": "mock-wallx"})


def reply(tag):
    return pack({"actions": {"tag": tag}})


class Flaky:
    """A fake Wall-X whose behaviour per connection can be scripted."""

    def __init__(self):
        self.connections = 0
        self.requests = []
        self.mode = "ok"  # ok | stall
        self.stale_on_first = False

    async def __call__(self, ws):
        self.connections += 1
        number = self.connections
        await ws.send(METADATA)
        async for frame in ws:
            self.requests.append(unpack(frame))
            if self.mode == "stall" or (self.stale_on_first and number == 1):
                await asyncio.sleep(0.5)  # longer than the relay timeout
                try:
                    await ws.send(reply("stale"))
                except Exception:
                    pass
                return
            await ws.send(reply("fresh"))


async def start(backend, **options):
    upstream = await serve(backend, "127.0.0.1", 0).__aenter__()
    uri = f"ws://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
    defaults = dict(agent_every=1, verbose=False, upstream_retries=1, retry_delay=0,
                    first_request_timeout=0.2, request_timeout=0.2)
    defaults.update(options)
    relay = Harness(uri, {}, defaults.pop("agent", Planner()), **defaults)
    server = await serve(relay.handle, "127.0.0.1", 0).__aenter__()
    local = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    return upstream, server, relay, local


async def stop(*servers):
    for server in servers:
        await server.__aexit__(None, None, None)


class KeepOpenTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_discards_the_connection_and_retries_on_a_fresh_one(self):
        backend = Flaky()
        backend.stale_on_first = True
        upstream, server, _, local = await start(backend)
        try:
            async with connect(local) as client:
                await client.recv()
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["actions"]["tag"], "fresh")
                # The next request must not receive the late "stale" reply.
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["actions"]["tag"], "fresh")
        finally:
            await stop(server, upstream)
        self.assertGreaterEqual(backend.connections, 2)

    async def test_total_wallx_failure_gives_an_error_reply_not_a_closed_socket(self):
        backend = Flaky()
        backend.mode = "stall"
        upstream, server, _, local = await start(backend, upstream_retries=0)
        try:
            async with connect(local) as client:
                await client.recv()
                await client.send(pack(observation()))
                error = unpack(await client.recv())["error"]
                self.assertEqual(error["code"], "upstream_unavailable")
                self.assertNotIn("actions", unpack(pack({"error": error})))
                backend.mode = "ok"  # Wall-X recovers: the same robot socket works again
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["actions"]["tag"], "fresh")
        finally:
            await stop(server, upstream)

    async def test_a_planner_that_raises_still_ends_the_session_by_default(self):
        class Finished(Planner):
            def decide(self, obs, goal, previous, history):
                raise ValueError("schedule complete")

        upstream, server, _, local = await start(Flaky(), agent=Finished())
        try:
            async with connect(local) as client:
                await client.recv()
                await client.send(pack(observation()))
                with self.assertRaises(Exception):
                    await asyncio.wait_for(client.recv(), 2)
                self.assertEqual(client.close_code, 1011)
        finally:
            await stop(server, upstream)

    async def test_agent_error_and_bad_request_do_not_close_the_robot(self):
        class Broken(Planner):
            calls = 0

            def decide(self, obs, goal, previous, history):
                Broken.calls += 1
                if Broken.calls == 1:
                    raise ValueError("operator intervention")
                return "Fine now."

        backend = Flaky()
        upstream, server, _, local = await start(backend, agent=Broken(),
                                                 agent_error_closes=False)
        try:
            async with connect(local) as client:
                await client.recv()
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["error"]["code"], "harness_error")
                bad = observation()
                bad["normalization"] = "none"
                await client.send(pack(bad))
                self.assertEqual(unpack(await client.recv())["error"]["code"], "harness_error")
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["actions"]["tag"], "fresh")
        finally:
            await stop(server, upstream)

    async def test_cached_handshake_is_served_when_wallx_is_down_at_session_start(self):
        backend = Flaky()
        upstream, server, relay, local = await start(backend, upstream_retries=0)
        try:
            async with connect(local) as client:
                await client.recv()  # first session caches the real handshake
        finally:
            await stop(upstream)  # Wall-X goes away
        try:
            async with connect(local) as client:
                self.assertEqual(await client.recv(), METADATA)
                await client.send(pack(observation()))
                self.assertEqual(unpack(await client.recv())["error"]["code"],
                                 "upstream_unavailable")
        finally:
            await stop(server)

    async def test_legacy_mode_still_closes_on_failure(self):
        backend = Flaky()
        backend.mode = "stall"
        upstream, server, _, local = await start(backend, upstream_retries=0, keep_open=False)
        try:
            async with connect(local) as client:
                await client.recv()
                await client.send(pack(observation()))
                with self.assertRaises(Exception):
                    await asyncio.wait_for(client.recv(), 2)
                self.assertEqual(client.close_code, 1011)
        finally:
            await stop(server, upstream)


class PrewarmTests(unittest.IsolatedAsyncioTestCase):
    async def test_prewarm_sends_one_synthetic_request_and_discards_the_reply(self):
        backend = Flaky()
        upstream, server, relay, _ = await start(backend, first_request_timeout=2)
        try:
            result = await relay.prewarm()
        finally:
            await stop(server, upstream)
        self.assertTrue(result["ok"])
        self.assertEqual(len(backend.requests), 1)
        self.assertEqual(backend.requests[0]["instruction"], "Stay still.")
        self.assertNotIn("control_context", backend.requests[0])

    async def test_prewarm_failure_is_reported_not_raised(self):
        relay = Harness("ws://127.0.0.1:1", {}, None, verbose=False)
        result = await relay.prewarm()
        self.assertFalse(result["ok"])
        self.assertIn("error", result)

    def test_prewarm_request_is_a_valid_observation(self):
        from demos.harness import validate_request
        validate_request(build_prewarm_request())


if __name__ == "__main__":
    unittest.main()

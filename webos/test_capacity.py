import asyncio
import json
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from bridge import application
from capacity import MAX_QUEUED_BYTES, MAX_WAITERS, Capacity, WaitUnavailable


class CapacityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = Capacity()
        self.order = []

    def slot(self, *, group="q", slots=1, wait=5, size=1024, connected=lambda: True):
        return self.pool.slot(group, slots, wait, size, connected)

    async def submit(self, name, **kwargs):
        async with self.slot(**kwargs):
            self.order.append(name)

    def assert_clean(self):
        self.assertFalse(self.pool.groups)
        self.assertEqual((self.pool.queued, self.pool.queued_bytes), (0, 0))

    async def test_first_waiter_cancelled_before_an_opening(self):
        async with self.slot(wait=0):
            first = asyncio.create_task(self.submit("cancel"))
            second = asyncio.create_task(self.submit("next"))
            await asyncio.sleep(0)
            self.assertEqual(self.pool.queued, 2)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            self.assertEqual(self.pool.queued, 1)
            self.assertFalse(self.order)
        await second
        self.assertEqual(self.order, ["next"])
        self.assert_clean()

    async def test_cancel_at_wakeup_releases_capacity(self):
        for _ in range(25):
            async with self.slot():
                first = asyncio.create_task(self.submit("cancel"))
                second = asyncio.create_task(self.submit("next"))
                await asyncio.sleep(0)
            first.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await first
            await second
            self.assert_clean()
        self.assertEqual(self.order, ["next"] * 25)

    async def test_two_slots_independent_models_and_no_wait_by_default(self):
        async with self.slot(slots=2):
            async with self.slot(slots=2):
                older = asyncio.create_task(self.submit("first", slots=2))
                newer = asyncio.create_task(self.submit("second", slots=2))
                await asyncio.sleep(0)
                await self.submit("other", group="n")
                await self.submit("ordinary", wait=0)
                self.assertEqual(self.order, ["other", "ordinary"])
            await asyncio.gather(older, newer)
        self.assertEqual(self.order, ["other", "ordinary", "first", "second"])
        self.assert_clean()

    async def test_timeout_disconnect_and_size_limits(self):
        online = True
        async with self.slot():
            with self.assertRaises(WaitUnavailable):
                await self.submit("late", wait=0.012)
            with self.assertRaises(WaitUnavailable):
                await self.submit("oversized", size=MAX_QUEUED_BYTES + 1)
            lost = asyncio.create_task(self.submit("gone", connected=lambda: online))
            await asyncio.sleep(0)
            online = False
            with self.assertRaises(ConnectionResetError):
                await lost
            self.assertFalse(self.order)
            tasks = [asyncio.create_task(self.submit(i)) for i in range(MAX_WAITERS)]
            await asyncio.sleep(0)
            with self.assertRaises(WaitUnavailable):
                await self.submit("overflow")
        await asyncio.gather(*tasks)
        self.assertEqual(self.order, list(range(MAX_WAITERS)))
        self.assert_clean()


class WaitThroughBridge(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.pool = Capacity()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []
        self.keys = {"Bearer fixture1", "Bearer fixture2"}
        gw = web.Application()

        async def auth(request):
            if request.headers.get("Authorization") not in self.keys:
                return web.json_response({}, status=401)
            return web.json_response({"data": [{"id": m, "webos": {"slots": 1}} for m in ("q", "n")]})

        async def complete(request):
            data = await request.json()
            key = request.headers["Authorization"]
            if key not in self.keys:
                return web.json_response({}, status=401)
            ident = request.headers["Idempotency-Key"]
            model = data["model"]
            self.calls.append((key, ident, model))
            self.assertNotIn("X-Qcodex-Wait-Seconds", request.headers)
            if ident == "stream":
                res = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await res.prepare(request)
                for part, finish in (({"role": "assistant", "content": "first"}, None), ({}, "stop")):
                    chunk = {
                        "id": "chatcmpl-live",
                        "created": 1,
                        "model": model,
                        "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": part, "finish_reason": finish}],
                    }
                    await res.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                    if not finish:
                        self.entered.set()
                        await self.release.wait()
                await res.write(b"data: [DONE]\n\n")
                return res
            if ident == "block":
                self.entered.set()
                await self.release.wait()
            if ident == "legacy-busy":
                return web.json_response(
                    {"error": {"code": "tier_busy", "message": "busy"}}, status=429, headers={"Retry-After": "2"}
                )
            return web.json_response({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            })

        gw.router.add_get("/v1/models", auth)
        gw.router.add_post("/v1/chat/completions", complete)
        upstream = TestServer(gw)
        await upstream.start_server()
        self.addAsyncCleanup(upstream.close)
        with patch("bridge.Capacity", return_value=self.pool):
            app = application(str(upstream.make_url("/v1")))
        self.client = TestClient(TestServer(app, handler_cancellation=True))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.addCleanup(self.release.set)

    async def call(self, name, *, model="q", wait="5", key="fixture2", text="hello"):
        headers = {"Authorization": "Bearer " + key}
        if name:
            headers["Idempotency-Key"] = name
        if wait is not None:
            headers["X-Qcodex-Wait-Seconds"] = wait
        async with self.client.post(
            "/v1/responses", headers=headers, json={"model": model, "input": text}
        ) as res:
            return res.status, await res.json()

    async def block(self):
        task = asyncio.create_task(self.call("block", wait=None, key="fixture1"))
        await asyncio.wait_for(self.entered.wait(), 10)
        return task

    async def queued(self, expected):
        async with asyncio.timeout(3):
            while self.pool.queued != expected:
                await asyncio.sleep(0.005)

    async def test_new_client_waits_in_order_legacy_and_other_model_continue(self):
        block = await self.block()
        older = asyncio.create_task(self.call("a"))
        await self.queued(1)
        newer = asyncio.create_task(self.call("b", key="fixture1"))
        await self.queued(2)
        self.assertEqual((await self.call("cross", model="n"))[0], 200)
        status, payload = await self.call("legacy-busy", wait=None)
        self.assertEqual((status, payload["error"]["code"]), (429, "tier_busy"))
        self.assertEqual([c[1] for c in self.calls], ["block", "cross", "legacy-busy"])
        self.release.set()
        self.assertEqual([r[0] for r in await asyncio.gather(block, older, newer)], [200] * 3)
        self.assertEqual(self.calls[-2:], [("Bearer fixture2", "a", "q"), ("Bearer fixture1", "b", "q")])
        self.assertFalse(self.pool.groups)

    async def test_stream_reserves_until_the_terminal_event(self):
        async with self.client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer fixture1", "Idempotency-Key": "stream"},
            json={"model": "q", "input": "hello", "stream": True},
        ) as stream:
            self.assertEqual(stream.status, 200)
            await asyncio.wait_for(self.entered.wait(), 5)
            part = await asyncio.wait_for(stream.content.readline(), 5)
            self.assertIn(b"event: response.", part)
            following = asyncio.create_task(self.call("following"))
            await self.queued(1)
            self.assertEqual([c[1] for c in self.calls], ["stream"])
            self.release.set()
            self.assertIn(b"event: response.completed", await stream.read())
            self.assertEqual((await following)[0], 200)
            self.assertEqual([c[1] for c in self.calls], ["stream", "following"])
        self.assertFalse(self.pool.groups)

    async def test_timeout_stop_and_revocation_while_waiting(self):
        block = await self.block()
        status, body = await self.call("timeout", wait="1")
        self.assertEqual((status, body["error"]["code"]), (429, "capacity_wait_ended"))
        stopped = asyncio.create_task(self.call("stop"))
        await self.queued(1)
        stopped.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await stopped
        await self.queued(0)
        revoked = asyncio.create_task(self.call("revoked"))
        await self.queued(1)
        self.keys.remove("Bearer fixture2")
        self.release.set()
        self.assertEqual((await block)[0], 200)
        self.assertEqual((await revoked)[0], 401)
        self.assertEqual([c[1] for c in self.calls], ["block"])
        self.assertFalse(self.pool.groups)

    async def test_invalid_input_credentials_and_preferences_bypass_wait(self):
        block = await self.block()
        self.assertEqual((await self.call("invalid", key="absent"))[0], 401)
        for value in ("0", "61", "-1", "2.5", "a", "002"):
            self.assertEqual((await self.call("invalid", wait=value))[0], 400)
        self.assertEqual((await self.call(None))[0], 400)
        status, body = await self.call("invalid-input", text=[{"role": "assistant", "content": None}])
        self.assertEqual(status, 400)
        self.assertIn("input[0].message", body["error"]["message"])
        self.assertEqual(self.pool.queued, 0)
        self.release.set()
        self.assertEqual((await block)[0], 200)
        self.assertEqual([c[1] for c in self.calls], ["block"])

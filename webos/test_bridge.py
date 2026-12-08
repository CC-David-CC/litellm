import asyncio
import unittest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bridge import application


class CallerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.names = {"Bearer key-a": "account-a", "Bearer key-b": "account-b"}
        gateway = web.Application()

        async def auth(request):
            if request.headers.get("Authorization") not in self.names:
                return web.json_response({"error": {"code": "invalid_api_key"}}, status=401)
            return web.json_response({"data": [{"id": "qwen4-fast"}]})

        async def complete(request):
            data = await request.json()
            self.calls.append(
                (
                    self.names[request.headers["Authorization"]],
                    request.headers.get("X-Forwarded-For"),
                    request.headers.get("Idempotency-Key"),
                    data,
                    "X-Account" in request.headers,
                )
            )
            return web.json_response(
                {
                    "id": "chatcmpl-ok",
                    "created": 1,
                    "model": "qwen4-fast",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                },
                headers={"X-Request-ID": request.headers["Idempotency-Key"]},
            )

        gateway.router.add_get("/v1/models", auth)
        gateway.router.add_post("/v1/chat/completions", complete)
        backend = TestServer(gateway)
        await backend.start_server()
        self.addAsyncCleanup(backend.close)
        self.client = TestClient(TestServer(application(str(backend.make_url("/v1")))))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def test_concurrent_callers_keep_separate_identity_and_request_ids(self):
        async def call(key, ip):
            headers = {
                "Authorization": "Bearer " + key,
                "X-Forwarded-For": ip,
                "Idempotency-Key": key,
                "X-Account": "ignored",
            }
            async with self.client.post(
                "/v1/responses", headers=headers, json={"model": "qwen4-fast", "input": "hello"}
            ) as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers["X-Request-ID"], key)
                self.assertEqual((await response.json())["output"][0]["content"][0]["text"], "ok")

        await asyncio.gather(call("key-a", "192.0.2.1"), call("key-b", "2001:db8::2"))
        self.assertCountEqual(
            [(a, ip, k) for a, ip, k, _, _ in self.calls],
            [("account-a", "192.0.2.1", "key-a"), ("account-b", "2001:db8::2", "key-b")],
        )
        self.assertTrue(all(not extra and "max_tokens" not in body for _, _, _, body, extra in self.calls))

    async def test_invalid_credentials_and_stateful_request_never_admitted(self):
        for key, extra, status in (
            ("wrong", {}, 401),
            ("key-a", {"previous_response_id": "other-response"}, 400),
            ("key-a", {"tools": [{"type": "web_search"}]}, 400),
        ):
            async with self.client.post(
                "/v1/responses",
                headers={"Authorization": "Bearer " + key},
                json={"model": "qwen4-fast", "input": "hi", **extra},
            ) as reply:
                self.assertEqual(reply.status, status)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()

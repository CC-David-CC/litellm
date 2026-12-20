import asyncio
import json
import unittest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bridge import InvalidRequest, application, gateway_url, translate


class GatewayAddress(unittest.TestCase):
    def test_only_loopback_port_selection(self):
        self.assertEqual(gateway_url("38555"), "http://127.0.0.1:38555/v1")
        for port in ("0", "80", "65536", "38555@other", "38555/x", "1.2", "", " 9999"):
            with self.assertRaises(ValueError):
                gateway_url(port)


class ReplyWindow(unittest.TestCase):
    def test_default_upper_bound_and_explicit_reply_budget(self):
        payload = {"model": "sample", "input": "Hello"}
        for limit in (1, 32768, 32769, 400000):
            with self.subTest(limit=limit):
                chat, _ = translate(payload, {"sample"}, {"sample": limit})
                self.assertEqual(chat["max_tokens"], limit)
        chat, _ = translate(dict(payload, max_output_tokens=97), {"sample"}, {"sample": 400000})
        self.assertEqual(chat["max_tokens"], 97)

    def test_bad_per_model_budgets_are_rejected_before_admission(self):
        payload = {"model": "sample", "input": "Hello"}
        for value in (True, 0, -1, "400000", 400001, None):
            with self.subTest(value=value), self.assertRaisesRegex(InvalidRequest, "per-model output limit"):
                translate(payload, {"sample"}, {"sample": value})


class CallerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.codex_attribution = []
        self.fork_parents = []
        self.names = {"Bearer key-a": "account-a", "Bearer key-b": "account-b"}
        gateway = web.Application()

        async def auth(request):
            if request.headers.get("Authorization") not in self.names:
                return web.json_response({"error": {"code": "invalid_api_key"}}, status=401)
            return web.json_response({"data": [{"id": "qwen4-fast"}]})

        async def complete(request):
            data = await request.json()
            self.fork_parents.append(request.headers.get("X-WebOS-QCodex-Fork-Parent"))
            self.codex_attribution.append(tuple(request.headers.get("X-WebOS-QCodex-" + part)
                                                for part in ("Thread", "Turn", "Goal")))
            self.calls.append(
                (
                    self.names[request.headers["Authorization"]],
                    request.headers.get("X-Forwarded-For"),
                    request.headers.get("Idempotency-Key"),
                    data,
                    "X-Account" in request.headers,
                )
            )
            if data.get("stream"):
                response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await response.prepare(request)
                for delta, finish in (
                    ({"role": "assistant"}, None),
                    ({"reasoning_content": "Fixture reasoning."}, None),
                    ({"content": "ok"}, None),
                    ({}, "stop"),
                ):
                    chunk = {
                        "id": "chatcmpl-stream",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": data["model"],
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    await response.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                await response.write(b"data: [DONE]\n\n")
                return response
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

    async def test_goal_attribution_requires_a_valid_thread_and_turn(self):
        from uuid import uuid4

        thread, turn, goal = (str(uuid4()) for _ in range(3))
        for context, expected in [
            (dict(thread_id=thread, turn_id=turn, webos_goal_id=goal), (thread, turn, goal)),
            (dict(thread_id=thread, turn_id="unfinished", webos_goal_id=goal), (thread, None, None)),
            (dict(turn_id=turn, webos_goal_id=goal), (None, None, None)),
        ]:
            async with self.client.post("/v1/responses",
                    headers={"Authorization":"Bearer key-a", "Idempotency-Key": str(uuid4())},
                    json={"model":"qwen4-fast","input":"hi","client_metadata":context}) as response:
                self.assertEqual(response.status, 200)
                await response.read()
            self.assertEqual(self.codex_attribution[-1], expected)
            self.assertEqual(self.calls[-1][0], "account-a")

    async def test_fork_attribution_is_bound_to_the_child_thread_and_turn(self):
        from uuid import uuid4

        parent, thread, turn = (str(uuid4()) for _ in range(3))
        nested = dict(forked_from_thread_id=parent, thread_id=thread, turn_id=turn)
        cases = [
            ("matching", json.dumps(nested), parent),
            ("missing", None, None),
            ("incomplete", "{", None),
            ("array", "[]", None),
            ("self", json.dumps(dict(nested, forked_from_thread_id=thread)), None),
            ("invalid parent", json.dumps(dict(nested, forked_from_thread_id="invalid")), None),
            ("other turn", json.dumps(dict(nested, turn_id=str(uuid4()))), None),
            ("other thread", json.dumps(dict(nested, thread_id=str(uuid4()))), None),
            ("over byte limit", json.dumps(dict(nested, label="é" * 4100), ensure_ascii=False), None),
        ]
        for name, raw, expected in cases:
            with self.subTest(name=name):
                context = {"thread_id": thread, "turn_id": turn, "x-codex-turn-metadata": raw}
                async with self.client.post(
                    "/v1/responses", headers={"Authorization": "Bearer key-a", "Idempotency-Key": str(uuid4())},
                    json={"model": "qwen4-fast", "input": "test", "client_metadata": context},
                ) as response:
                    self.assertEqual(response.status, 200)
                    await response.read()
                self.assertEqual(self.fork_parents[-1], expected)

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

    async def test_tool_results_precede_queued_follow_ups(self):
        items = [
            {"role": "user", "content": "Run two fixture commands."},
            {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "call_a"},
            {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "call_b"},
            {"role": "user", "content": "First follow-up"},
            {"type": "function_call_output", "call_id": "call_b", "output": "Result B"},
            {"role": "user", "content": "Second follow-up"},
            {"type": "function_call_output", "call_id": "call_a", "output": "Result A"},
        ]
        async with self.client.post(
            "/v1/responses", headers={"Authorization": "Bearer key-a", "Idempotency-Key": "tool-order"},
            json={"model": "qwen4-fast", "input": items},
        ) as response:
            self.assertEqual(response.status, 200)

        messages = self.calls[0][3]["messages"]
        self.assertEqual([message["role"] for message in messages], ["user", "assistant", "tool", "tool", "user", "user"])
        self.assertEqual([call["id"] for call in messages[1]["tool_calls"]], ["call_a", "call_b"])
        self.assertEqual(
            [(message["tool_call_id"], message["content"]) for message in messages[2:4]],
            [("call_b", "Result B"), ("call_a", "Result A")],
        )
        self.assertEqual([message["content"] for message in messages[4:]], ["First follow-up", "Second follow-up"])

    async def test_binary_tool_history_can_be_replayed_without_changing_other_text(self) -> None:
        original = "café\x00a\nb\x00" + r"\x00" + "\x00"
        expected = "café\\x00a\nb" + r"\x00\x00\x00"
        for retry in (False, True):
            items = [
                {"role": "user", "content": "Check output."},
                {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "call_a"},
                {"type": "function_call_output", "call_id": "call_a", "output": original},
            ]
            if retry:
                items.append({"role": "user", "content": "Continue"})
            async with self.client.post(
                "/v1/responses", headers={"Authorization": "Bearer key-a", "Idempotency-Key": f"history-{retry}"},
                json={"model": "qwen4-fast", "input": items, "stream": retry},
            ) as response:
                self.assertEqual(response.status, 200)
                await response.read()
            messages = self.calls[-1][3]["messages"]
            self.assertEqual(messages[2], {"role": "tool", "content": expected, "tool_call_id": "call_a"})
            self.assertEqual(len(messages), 4 if retry else 3)
            if retry:
                self.assertEqual(messages[-1]["content"], "Continue")

    async def test_only_tool_text_is_escaped_in_mixed_output(self) -> None:
        image = "data:image/png;base64,AAAA"
        items = [
            {"role": "user", "content": r"prompt\x00"},
            {"type": "custom_tool_call", "name": "render", "input": "a", "call_id": "call_b"},
            {"type": "custom_tool_call_output", "call_id": "call_b", "output": [
                {"type": "input_text", "text": "file\x00name"},
                {"type": "input_image", "image_url": image},
            ]},
        ]
        async with self.client.post(
            "/v1/responses", headers={"Authorization": "Bearer key-a", "Idempotency-Key": "mixed"},
            json={"model": "qwen4-fast", "input": items},
        ) as response:
            self.assertEqual(response.status, 200)
        messages = self.calls[-1][3]["messages"]
        self.assertEqual(messages[0]["content"], r"prompt\x00")
        text, picture = messages[2]["content"]
        self.assertEqual(text, {"type": "text", "text": r"file\x00name"})
        self.assertEqual(picture["image_url"]["url"], image)

    async def test_missing_or_unmatched_tool_results_are_rejected(self):
        items = [
            {"role": "user", "content": "Run the fixture command."},
            {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "call_a"},
            {"role": "user", "content": "Follow-up"},
        ]
        result = {"type": "function_call_output", "call_id": "call_a", "output": "Result A"}
        for tail in (
            [],
            [{**result, "call_id": "unmatched"}],
            [result, result],
            [{"role": "assistant", "content": "Another assistant turn"}, result],
        ):
            with self.subTest(tail=tail):
                async with self.client.post(
                    "/v1/responses", headers={"Authorization": "Bearer key-a", "Idempotency-Key": "invalid-tool-history"},
                    json={"model": "qwen4-fast", "input": items + tail},
                ) as response:
                    self.assertEqual(response.status, 400)
        self.assertFalse(self.calls)

    async def test_reasoning_item_has_an_empty_summary_before_the_first_delta(self):
        async with self.client.post(
            "/v1/responses",
            headers={"Authorization": "Bearer key-a"},
            json={"model": "qwen4-fast", "input": "hello", "stream": True, "reasoning": {"effort": "low"}},
        ) as response:
            self.assertEqual(response.status, 200)
            events = [json.loads(line[6:]) for line in (await response.text()).splitlines() if line.startswith("data: ")]

        delta_index, delta = next(
            (index, event) for index, event in enumerate(events) if event["type"] == "response.reasoning_summary_text.delta"
        )
        item = next(
            event["item"] for event in events[:delta_index]
            if event["type"] == "response.output_item.added" and event["item"]["id"] == delta["item_id"]
        )
        self.assertEqual(item["summary"], [])
        self.assertEqual(delta["delta"], "Fixture reasoning.")
        self.assertEqual(events[-1]["type"], "response.completed")


if __name__ == "__main__":
    unittest.main()

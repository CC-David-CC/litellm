"""Check the Responses boundary against a synthetic metered inference catalog."""

import json
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bridge import application
from structured_output import RECAP_SCHEMA, RESULT, TITLE_SCHEMA

GPU = "qwen4-llm-49-gpu"
CPU = "qwen4-r730-cpu"
NEMO = "nemochonk-llm-60-gpu"
READ = {"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {}}}
GRAMMAR = 'root ::= "yes"'


def response_schema(schema=TITLE_SCHEMA, name="codex_output_schema"):
    return {"type": "json_schema", "name": name, "schema": schema, "strict": True}


class DirectOutputTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.chats = []
        self.content = '{"title":"Check status"}'
        self.capabilities = ["json_object", "json_schema", "gbnf"]
        self.reject = False

        async def catalog(request):
            entries = []
            for model in (GPU, CPU, NEMO, "qwen4-r730-gpu", "future-route"):
                entries.append({
                    "id": model,
                    "webos": {
                        "structured_output": self.capabilities,
                        "processor": "cpu" if model == CPU else "gpu",
                        "reasoning_efforts": ["low", "high", "max"] if model == NEMO else ["off", "low", "high"],
                    },
                })
            return web.json_response({"data": entries})

        async def complete(request):
            body = await request.json()
            self.chats.append(body)
            headers = {"X-Request-ID": "fixture-request"}
            if self.reject:
                return web.json_response({"error": {"code": "structured_output_failed"}}, status=502, headers=headers)
            base = {"id": "chatcmpl-direct", "created": 42, "model": body["model"]}
            usage = {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11}
            message = {"role": "assistant", "content": self.content}
            if body.get("stream"):
                response = web.StreamResponse(headers={**headers, "Content-Type": "text/event-stream"})
                await response.prepare(request)
                for delta, finish in ((message, None), ({}, "stop")):
                    frame = dict(base, object="chat.completion.chunk",
                                 choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
                    if finish:
                        frame["usage"] = usage
                    await response.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                await response.write(b"data: [DONE]\n\n")
                return response
            finish = "stop"
            if body.get("tools"):
                fn = {"name": RESULT, "arguments": self.content}
                message["content"] = None
                message["tool_calls"] = [{"type": "function", "id": "call_1", "function": fn}]
                finish = "tool_calls"
            return web.json_response(
                dict(base, object="chat.completion", usage=usage,
                     choices=[{"index": 0, "message": message, "finish_reason": finish}]),
                headers=headers,
            )

        backend = web.Application()
        backend.router.add_get("/v1/models", catalog)
        backend.router.add_post("/v1/chat/completions", complete)
        stub = TestServer(backend)
        await stub.start_server()
        self.addAsyncCleanup(stub.close)
        self.client = TestClient(TestServer(application(str(stub.make_url("/v1")))))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, **options):
        self.chats.clear()
        return await self.client.post(
            "/v1/responses", json={"model": GPU, "input": "Check status", **options},
            headers={"Authorization": "Bearer fixture", "Idempotency-Key": "once"},
        )

    async def check(self, **options):
        response = await self.post(**options)
        self.assertEqual(response.status, 200, await response.text())
        self.assertEqual(response.headers.get("X-Request-ID"), "fixture-request")
        if options.get("stream"):
            events = [json.loads(s[6:]) for s in (await response.text()).splitlines() if s.startswith("data: ")]
            self.assertEqual([e["type"] for e in events if e["type"] == "response.completed"], ["response.completed"])
            payload = events[-1]["response"]
        else:
            payload = await response.json()
        self.assertEqual(payload["output"][0]["content"][0]["text"], self.content)
        self.assertEqual(payload["usage"]["input_tokens"], 7)
        self.assertEqual(payload["usage"]["output_tokens"], 4)
        self.assertEqual(len(self.chats), 1)
        return self.chats[0]

    async def test_direct_json_and_grammar_with_streaming_and_usage(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.content = '{"id":42}'
                chat = await self.check(text={"format": {"type": "json_object"}}, stream=stream)
                self.assertEqual(chat["response_format"], {"type": "json_object"})
                self.assertNotIn("tools", chat)
                self.content = "yes"
                chat = await self.check(grammar=GRAMMAR, stream=stream)
                self.assertEqual(chat["grammar"], GRAMMAR)
                self.assertNotIn("response_format", chat)
                self.assertEqual(chat.get("stream", False), stream)

    async def test_direct_support_follows_the_advertised_capabilities(self):
        for model in (GPU, NEMO, CPU, "future-route"):
            with self.subTest(model=model):
                chat = await self.check(model=model, text={"format": response_schema()})
                self.assertEqual(chat["response_format"]["json_schema"]["schema"], TITLE_SCHEMA)
                self.assertNotIn("tools", chat)
        self.capabilities = []
        chat = await self.check(text={"format": response_schema()})
        self.assertEqual(chat["tools"][-1]["function"]["name"], RESULT)
        self.assertNotIn("response_format", chat)
        for payload in ({"grammar": GRAMMAR}, {"text": {"format": {"type": "json_object"}}}):
            self.assertEqual((await self.post(**payload)).status, 400)
            self.assertFalse(self.chats)

    async def test_qcodex_179_title_limit_is_separate_from_normal_replies(self):
        schema = {**TITLE_SCHEMA, "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 35}}}
        title = {"format": response_schema(schema)}
        for model in (GPU, NEMO, "qwen4-r730-gpu"):
            for explicit, expected in ((None, 512), (1, 1), (100, 100), (400000, 512)):
                with self.subTest(model=model, limit=explicit):
                    options = {} if explicit is None else {"max_output_tokens": explicit}
                    chat = await self.check(
                        model=model, text=title, stream=True, tools=[], tool_choice="auto",
                        reasoning={"effort": "none"}, **options,
                    )
                    self.assertEqual(chat.get("max_tokens"), expected)
                    self.assertEqual(chat["reasoning_effort"], "low" if model == NEMO else "off")
                    self.assertEqual(chat["response_format"]["json_schema"]["schema"], schema)
                    for key in ("tools", "tool_choice", "parallel_tool_calls"):
                        self.assertNotIn(key, chat)
            plain = await self.check(model=model)
            self.assertNotIn("max_tokens", plain)
            for fmt in (response_schema(RECAP_SCHEMA), response_schema(schema, "customer_title"),
                        {**response_schema(schema), "strict": False}):
                other = await self.check(model=model, text={"format": fmt}, max_output_tokens=400000)
                self.assertEqual(other["max_tokens"], 400000)
        for value in (0, -1, True, "512", 1.5, 400001):
            self.assertEqual((await self.post(text=title, max_output_tokens=value)).status, 400)
            self.assertFalse(self.chats)

    async def test_lowest_available_metadata_effort_and_regular_requests(self):
        for schema, content in ((TITLE_SCHEMA, self.content),
                                (RECAP_SCHEMA, '{"summary":"Done","next_action":null}'),
                                (RECAP_SCHEMA, '{"summary":"Done","next_action":"Review"}')):
            self.content = content
            for model, effort, expected, name in (
                (GPU, "none", "off", "codex_output_schema"),
                (NEMO, "none", "low", "codex_output_schema"),
                (NEMO, "high", "high", "codex_output_schema"),
                (NEMO, "none", "off", "another_schema"),
            ):
                with self.subTest(model=model, effort=effort, name=name):
                    chat = await self.check(model=model, text={"format": response_schema(schema, name)},
                                            reasoning={"effort": effort})
                    self.assertEqual(chat["reasoning_effort"], expected)
                    self.assertEqual(chat["response_format"]["json_schema"]["schema"], schema)
                    self.assertNotIn("tools", chat)

    async def test_optional_cpu_tools_and_interactive_gpu_tools(self):
        for model in (GPU, CPU):
            chat = await self.check(model=model, tools=[READ], tool_choice="auto", parallel_tool_calls=True,
                                    text={"format": response_schema()})
            if model == CPU:
                self.assertIn("response_format", chat)
                self.assertFalse({"tools", "tool_choice", "parallel_tool_calls"}.intersection(chat))
            else:
                self.assertNotIn("response_format", chat)
                self.assertEqual([t["function"]["name"] for t in chat["tools"]], ["read_file", RESULT])
                self.assertEqual(chat["tool_choice"], "required")

    async def test_bad_or_conflicting_options_fail_before_inference(self):
        for payload in (
            {"grammar": GRAMMAR, "tools": [READ]},
            {"grammar": GRAMMAR, "text": {"format": response_schema()}},
            {"grammar": 3}, {"grammar": " "}, {"grammar": None},
            {"grammar": GRAMMAR, "tool_choice": "required"},
            {"text": ["wrong"]}, {"text": {"format": "json"}},
            {"text": {"format": {}}}, {"text": {"format": {"type": "other"}}},
            {"text": {"format": {"type": "json_object"}}, "tools": [READ]},
            {"model": CPU, "text": {"format": response_schema()}, "tools": [READ], "tool_choice": "required"},
            {"model": CPU, "text": {"format": response_schema()}, "tools": [READ],
             "tool_choice": {"type": "function", "name": "read_file"}},
        ):
            with self.subTest(payload=payload):
                response = await self.post(**payload)
                self.assertEqual(response.status, 400)
                self.assertFalse(self.chats)

    async def test_upstream_constraint_failure_is_never_replayed(self):
        self.reject = True
        response = await self.post(grammar=GRAMMAR, stream=True)
        self.assertEqual(response.status, 502)
        self.assertEqual(response.headers["X-Request-ID"], "fixture-request")
        self.assertEqual(len(self.chats), 1)
        self.assertNotIn("response.completed", await response.text())

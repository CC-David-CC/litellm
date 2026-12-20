import asyncio
import json
import unittest
from uuid import uuid4

from aiohttp import ClientResponse, web
from aiohttp.test_utils import TestClient, TestServer
from bridge import application

MODEL = "qwen4-llm-49-gpu"
NEMO = "nemochonk-llm-60-gpu"
FUNCTION_ONLY = "fixture-function-only"
TITLE = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 36}},
    "required": ["title"],
    "additionalProperties": False,
}
READ = {"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {}}}


class StructuredTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.calls = []
        self.result = '{"title":"Prepare a résumé"}'
        self.function = ""
        self.finish = "tool_calls"
        self.rid = str(uuid4())
        self.answer = "complete"
        self.goal = str(uuid4())
        self.sent = asyncio.Event()
        self.cancelled = asyncio.Event()

        async def models(request: web.Request) -> web.Response:
            if request.headers.get("Authorization") != "Bearer fixture":
                return web.json_response({}, status=401)
            limited = {"id": NEMO, "webos": {"reasoning_efforts": ["low", "high", "max"]}}
            return web.json_response({"data": [{"id": MODEL}, limited, {"id": FUNCTION_ONLY}]})

        async def complete(request: web.Request) -> web.StreamResponse:
            data = await request.json()
            self.calls.append((request.headers, data))
            self.sent.set()
            if self.answer == "busy":
                return web.json_response({"error": "busy"}, status=429, headers={"Retry-After": "2"})
            if self.answer == "slow":
                try:
                    await asyncio.sleep(30)
                finally:
                    self.cancelled.set()
            headers = {"X-Request-ID": self.rid, "X-WebOS-Worker-Group": MODEL}
            if self.answer == "truncated":
                return web.Response(body=b'{"choices":[{', headers=headers, content_type="application/json")
            name = self.function or data["tools"][-1]["function"]["name"]
            call = {"id": "call_1", "type": "function", "function": {"name": name, "arguments": self.result}}
            calls = [call, call] if self.answer == "multiple" else [call]
            message = {"role": "assistant", "content": "", "tool_calls": calls}
            return web.json_response(
                {
                    "id": "chatcmpl-answer",
                    "object": "chat.completion",
                    "created": 42,
                    "model": MODEL,
                    "choices": [{"index": 0, "message": message, "finish_reason": self.finish}],
                    "usage": {"prompt_tokens": 17, "completion_tokens": 8, "total_tokens": 25},
                },
                headers=headers,
            )

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", complete)
        backend = TestServer(app)
        await backend.start_server()
        self.addAsyncCleanup(backend.close)
        self.client = TestClient(TestServer(application(str(backend.make_url("/v1")))))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, stream: bool, schema: object = TITLE, **overrides: object) -> ClientResponse:
        output = {"type": "json_schema", "name": "codex_output_schema", "strict": True, "schema": schema}
        data = {
            "model": MODEL,
            "input": "Name this conversation",
            "stream": stream,
            "store": False,
            "text": {"format": output},
            "tools": [READ],
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "client_metadata": {"thread_id": str(uuid4()), "turn_id": str(uuid4()), "webos_goal_id": self.goal},
            "max_output_tokens": 80,
            **overrides,
        }
        return await self.client.post(
            "/v1/responses", json=data, headers={"Authorization": "Bearer fixture", "Idempotency-Key": "once"}
        )

    async def completed(self, response: ClientResponse, stream: bool) -> dict[str, object]:
        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers["X-Request-ID"], self.rid)
        self.assertEqual(response.headers["X-WebOS-Worker-Group"], MODEL)
        if stream:
            events = [json.loads(s[6:]) for s in (await response.text()).splitlines() if s.startswith("data: ")]
            self.assertEqual(events[-1]["type"], "response.completed")
            self.assertEqual(sum(item["type"] == "response.completed" for item in events), 1)
            self.assertIn("response.output_item.done", [event["type"] for event in events])
            return events[-1]["response"]
        return await response.json()

    async def test_native_title_and_usage_in_both_response_modes(self) -> None:
        for stream in (True, False):
            with self.subTest(stream=stream):
                self.calls.clear()
                response = await self.post(stream)
                result = await self.completed(response, stream)
                ((headers, payload),) = self.calls
                self.assertEqual(headers["Authorization"], "Bearer fixture")
                self.assertEqual(headers["Idempotency-Key"], "once")
                self.assertEqual(headers["X-WebOS-QCodex-Goal"], self.goal)
                self.assertEqual(payload["model"], MODEL)
                self.assertEqual(payload["max_tokens"], 80)
                self.assertNotIn("response_format", payload)
                self.assertEqual(payload["tools"][-1]["function"]["parameters"], TITLE)
                self.assertFalse(payload["parallel_tool_calls"])
                self.assertEqual(payload["tool_choice"], "required")
                (item,) = result["output"]
                self.assertEqual(item["type"], "message")
                (field,) = item["content"]
                self.assertEqual(json.loads(field["text"]), json.loads(self.result))
                self.assertEqual(result["usage"]["input_tokens"], 17)
                self.assertEqual(result["usage"]["output_tokens"], 8)

    async def test_nemo_title_uses_supported_effort_only_for_native_title(self) -> None:
        custom = {"format": {"type": "json_schema", "name": "other", "strict": True, "schema": TITLE}}
        for model, effort, options, expected in (
            (NEMO, "none", {}, "low"),
            (NEMO, "off", {}, "low"),
            (NEMO, "high", {}, "high"),
            (NEMO, "none", {"text": custom}, "off"),
            (MODEL, "none", {}, "off"),
        ):
            with self.subTest(model=model, effort=effort, expected=expected):
                self.calls.clear()
                response = await self.post(False, model=model, reasoning={"effort": effort}, **options)
                self.assertEqual(response.status, 200)
                await response.read()
                ((_, payload),) = self.calls
                self.assertEqual(payload["model"], model)
                self.assertEqual(payload["reasoning_effort"], expected)

    async def test_recap_next_action_is_required_but_may_be_null(self) -> None:
        recap = {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "minLength": 1, "maxLength": 700},
                "next_action": {"type": ["string", "null"], "maxLength": 200},
            },
            "required": ["summary", "next_action"],
            "additionalProperties": False,
        }
        for stream, action in ((True, None), (False, "Review results")):
            self.result = json.dumps({"summary": "Tests passed", "next_action": action})
            result = await self.completed(await self.post(stream, recap, tools=[], model=FUNCTION_ONLY), stream)
            self.assertEqual(json.loads(result["output"][0]["content"][0]["text"]), json.loads(self.result))
        for extra in ({}, {"next_action": 42}, {"next_action": "a" * 201}):
            self.result = json.dumps({"summary": "Tests passed", **extra})
            self.assertEqual((await self.post(False, recap, tools=[], model=FUNCTION_ONLY)).status, 502)
        self.assertEqual(len(self.calls), 5)
        self.result = json.dumps({"summary": "Checked", "next_action": None})
        response = await self.post(False, recap, model=NEMO, reasoning={"effort": "none"})
        self.assertEqual(response.status, 200)
        self.assertEqual(self.calls[-1][1]["reasoning_effort"], "low")

    async def test_real_client_function_stays_a_function(self) -> None:
        self.function = READ["name"]
        self.result = '{"path":"draft.txt"}'
        for stream in (True, False):
            with self.subTest(stream=stream):
                result = await self.completed(await self.post(stream), stream)
                (item,) = result["output"]
                self.assertEqual(item["type"], "function_call")
                self.assertEqual(item["name"], self.function)
                self.assertEqual(item["arguments"], self.result)
                self.assertEqual(item["call_id"], "call_1")

    async def test_data_only_and_nested_schema(self) -> None:
        schema = {
            "type": "object",
            "required": ["notes"],
            "additionalProperties": False,
            "properties": {"notes": {"type": "array", "items": TITLE, "maxItems": 2}},
        }
        self.result = '{"notes":[{"title":"Prepare samples"}]}'
        result = await self.completed(await self.post(False, schema, tool_choice="none"), False)
        ((_, payload),) = self.calls
        (tool,) = payload["tools"]
        self.assertEqual(payload["tool_choice"]["function"]["name"], tool["function"]["name"])
        self.assertEqual(json.loads(result["output"][0]["content"][0]["text"]), json.loads(self.result))

    async def test_no_client_tools(self) -> None:
        output = {"type": "json_schema", "name": "short_title", "schema": TITLE, "strict": True}
        response = await self.client.post(
            "/v1/responses",
            json={"model": FUNCTION_ONLY, "input": "Summarize the task", "text": {"format": output}},
            headers={"Authorization": "Bearer fixture"},
        )
        result = await self.completed(response, False)
        ((_, payload),) = self.calls
        (tool,) = payload["tools"]
        self.assertEqual(payload["tool_choice"]["function"]["name"], tool["function"]["name"])
        self.assertEqual(json.loads(result["output"][0]["content"][0]["text"]), json.loads(self.result))

    async def test_invalid_request_is_not_metered(self) -> None:
        for schema in (
            [],
            {},
            dict(TITLE, required=[]),
            dict(TITLE, properties={"title": {"type": ["string", "number"]}}),
            dict(TITLE, properties={"title": {"type": ["string", "null"], "pattern": ".*"}}),
            dict(TITLE, additionalProperties=True),
            dict(TITLE, **{"$ref": "#"}),
            dict(TITLE, properties={"title": {"type": "string", "pattern": ".*"}}),
            dict(TITLE, properties={"title": {"type": "string", "maxLength": -1}}),
            dict(TITLE, description="x" * 20000),
        ):
            self.assertEqual((await self.post(True, schema)).status, 400)
        for extra in (
            {"tool_choice": "required"},
            {"tools": [dict(READ, name="structured_response")]},
            {"tools": [{"type": "web_search"}]},
        ):
            self.assertEqual((await self.post(False, **extra)).status, 400)
        self.assertFalse(self.calls)

    async def test_native_title_display_limit_is_not_a_generic_string_coercion(self) -> None:
        name = "Draft welcome letter in watercolors.txt"
        self.result = json.dumps({"title": "  " + name + "  "})
        result = await self.completed(await self.post(True), True)
        self.assertEqual(json.loads(result["output"][0]["content"][0]["text"]), {"title": name[:36]})
        other = {"format": {"type": "json_schema", "name": "article", "strict": True, "schema": TITLE}}
        self.assertEqual((await self.post(True, text=other)).status, 502)

    async def test_never_send_invalid_or_partial_data_or_retry(self) -> None:
        for mode in ("multiple", "truncated", "complete"):
            self.answer = mode
            for value in (
                '{"title":"first","title":"last"}',
                '{"title":""}',
                '{"title":"ok","extra":1}',
                "not JSON",
                '{"title":true}',
                '{"title":" ? "}',
                '{"title":"\\ud800"}',
            ):
                self.result = value
                before = len(self.calls)
                response = await self.post(True)
                self.assertEqual(response.status, 502)
                self.assertEqual(response.headers["X-Request-ID"], self.rid)
                self.assertNotIn("response.completed", await response.text())
                self.assertEqual(len(self.calls), before + 1)
                if mode != "complete":
                    break
        self.result = '{"title":"Even if valid"}'
        self.finish = "length"
        self.assertEqual((await self.post(False)).status, 502)
        self.finish = "tool_calls"
        self.function = "not_declared"
        self.assertEqual((await self.post(False)).status, 502)

    async def test_busy_is_passed_back_once(self) -> None:
        self.answer = "busy"
        response = await self.post(True)
        self.assertEqual(response.status, 429)
        self.assertEqual(response.headers["Retry-After"], "2")
        self.assertEqual(len(self.calls), 1)

    async def test_disconnecting_closes_pending_call(self) -> None:
        self.answer = "slow"
        task = asyncio.create_task(self.post(True))
        await asyncio.wait_for(self.sent.wait(), timeout=5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(self.cancelled.wait(), timeout=5)
        self.assertEqual(len(self.calls), 1)

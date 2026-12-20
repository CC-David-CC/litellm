"""Exercise Responses round trips through a local Chat Completions endpoint."""

import copy
import json
import unittest
from typing import Final

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from bridge import application, translate

MODELS: Final = ("qwen4-llm-49-gpu", "nemochonk-llm-60-gpu")
USER: Final = {"role": "user", "content": "Check a sample"}
NOTE: Final = {"reasoning_content": "Check the fixture."}
ANSWER: Final = {"content": "Ready"}


def call(n: int, args: str = "{}") -> dict:
    return {"index": n, "id": f"call_{n}", "type": "function", "function": {"name": "read", "arguments": args}}


def result(n: int) -> dict:
    return {"type": "function_call_output", "call_id": f"call_{n}", "output": "one\x00two"}


class ConversationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.requests = []
        self.callers = []
        self.deltas = [ANSWER]
        self.finish = "stop"
        self.last_delta: dict[str, object] = {}
        self.end = True
        self.busy = False

        async def models(_: web.Request) -> web.Response:
            return web.json_response({"data": [{"id": model} for model in MODELS]})

        async def chat(request: web.Request) -> web.StreamResponse:
            body = await request.json()
            self.callers.append(request.headers["Authorization"])
            self.requests.append(body)
            if self.busy:
                return web.json_response({"error": {"code": "tier_busy"}}, status=429, headers={"Retry-After": "2"})
            base = {"id": "chatcmpl-fixture", "model": body["model"], "created": 1}
            if not body.get("stream"):
                message = {"role": "assistant", "content": None}
                for delta in self.deltas:
                    message.update(delta)
                choice = {"index": 0, "message": message, "finish_reason": self.finish}
                return web.json_response({**base, "object": "chat.completion", "choices": [choice]})
            stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await stream.prepare(request)
            frames: Final = [{"role": "assistant"}, *self.deltas, self.last_delta]
            for index, delta in enumerate(frames):
                finish: Final = self.finish if index == len(frames) - 1 else None
                choice: Final = {"index": 0, "delta": delta, "finish_reason": finish}
                chunk = {**base, "object": "chat.completion.chunk", "choices": [choice]}
                await stream.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            if self.end:
                await stream.write(b"data: [DONE]\n\n")
            return stream

        gateway = web.Application()
        gateway.router.add_get("/v1/models", models)
        gateway.router.add_post("/v1/chat/completions", chat)
        backend = TestServer(gateway)
        await backend.start_server()
        self.addAsyncCleanup(backend.close)
        self.client = TestClient(TestServer(application(str(backend.make_url("/v1")))))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(
        self, model: str, history: list, stream: bool = True, caller: str = "fixture", *, tools: list | None = None
    ) -> tuple[int, dict, dict | list]:
        async with self.client.post(
            "/v1/responses",
            json={"model": model, "input": history, "stream": stream, **({"tools": tools} if tools else {})},
            headers={"Authorization": "Bearer " + caller},
        ) as response:
            if response.content_type == "text/event-stream":
                body = [
                    json.loads(line[5:]) for line in (await response.text()).splitlines() if line.startswith("data:")
                ]
            else:
                body = await response.json()
            return response.status, dict(response.headers), body

    async def test_craft_namespaces_do_not_share_same_named_commands(self) -> None:
        names = ["mcp__wordcraft", "mcp__solidcraft"]
        tool = {"name": "execute", "type": "function", "description": "Run a native operation",
                "parameters": {"type": "object", "properties": {}}}
        tools = [{"type": "namespace", "name": name, "description": name, "tools": [dict(tool)]} for name in names]
        expected = [name + "__execute" for name in names]
        for source, target in (MODELS, MODELS[::-1]):
            for stream in (True, False):
                with self.subTest(source=source, stream=stream):
                    calls = [call(0), call(1)]
                    for item, name in zip(calls, expected, strict=True):
                        item["function"]["name"] = name
                    self.deltas = [{"tool_calls": calls}]
                    self.finish = "tool_calls"
                    async with self.client.post(
                        "/v1/responses",
                        json={"model": source, "input": [USER], "stream": stream, "tools": tools},
                        headers={"Authorization": "Bearer fixture"},
                    ) as reply:
                        self.assertEqual(reply.status, 200, await reply.text())
                        if stream:
                            events = [json.loads(s[5:]) for s in (await reply.text()).splitlines()
                                      if s.startswith("data:")]
                            self.assertEqual(events[-1]["type"], "response.completed")
                            output = events[-1]["response"]["output"]
                            done = [event["item"] for event in events if event["type"] == "response.output_item.done"]
                            self.assertEqual(done, output)
                        else:
                            output = (await reply.json())["output"]
                    self.assertEqual([t["function"]["name"] for t in self.requests[-1]["tools"]], expected)
                    self.assertEqual([(t.get("namespace"), t["name"]) for t in output],
                                     [(name, "execute") for name in names])
                    history = [USER, *output, result(1), result(0), USER]
                    original = copy.deepcopy(history)
                    wire, _ = translate({"model": target, "tools": tools, "input": history}, set(MODELS), {})
                    replay = [c for m in wire["messages"] for c in m.get("tool_calls", [])]
                    self.assertEqual([c["function"]["name"] for c in replay], expected)
                    self.assertEqual([c["id"] for c in replay], ["call_0", "call_1"])
                    self.assertEqual(history, original)

    async def test_round_trip_and_switch_models(self) -> None:
        for origin, target in (MODELS, MODELS[::-1]):
            for stream in (True, False):
                for parts, kinds in (
                    ([ANSWER], ["message"]),
                    ([NOTE], ["reasoning"]),
                    ([NOTE, ANSWER], ["reasoning", "message"]),
                    ([{"tool_calls": [call(0)]}], ["function_call"]),
                    (
                        [NOTE, ANSWER, {"tool_calls": [call(0), call(1)]}],
                        ["reasoning", "message", "function_call", "function_call"],
                    ),
                ):
                    with self.subTest(model=origin, stream=stream, kinds=kinds):
                        self.deltas = parts
                        count = kinds.count("function_call")
                        self.finish = "tool_calls" if count else "stop"
                        code, _, data = await self.post(origin, [USER], stream)
                        self.assertEqual(code, 200)
                        if stream:
                            self.assertEqual(data[-1]["type"], "response.completed")
                            output = data[-1]["response"]["output"]
                            committed = [e["item"] for e in data if e["type"] == "response.output_item.done"]
                            self.assertEqual(committed, output)
                        else:
                            output = data["output"]
                        self.assertEqual([i["type"] for i in output], kinds)
                        if "reasoning" in kinds:
                            self.assertEqual(output[0]["summary"][0]["text"], NOTE["reasoning_content"])
                        history = [USER, *output, *[result(i) for i in reversed(range(count))], USER]
                        original = copy.deepcopy(history)
                        chat, _ = translate({"model": target, "input": history}, set(MODELS), {})
                        self.assertEqual(history, original)
                        self.assertEqual(chat["model"], target)
                        assistant = chat["messages"][1]
                        if "reasoning" in kinds:
                            self.assertEqual(assistant["reasoning_content"], NOTE["reasoning_content"])
                        if "message" in kinds:
                            self.assertIn(ANSWER["content"], str(assistant["content"]))
                        self.assertEqual(
                            [c["id"] for c in assistant.get("tool_calls", [])], [f"call_{i}" for i in range(count)]
                        )
                        for i, item in enumerate(chat["messages"][2:-1]):
                            self.assertEqual(item["tool_call_id"], f"call_{count - 1 - i}")
                            self.assertEqual(item["content"], r"one\x00two")

    async def test_saved_binary_results_survive_another_turn_without_mutation(self) -> None:
        for model, size, offsets in ((MODELS[0], 368, (149, 288, 351)), (MODELS[1], 36071, (35151, 35290, 35353))):
            output = "".join("\x00" if i in offsets else "x" for i in range(size))
            function = {"type": "function_call", "name": "read", "arguments": "{}", "call_id": "call_0"}
            for retry in (False, True):
                history = [USER, function, {**result(0), "output": output}]
                if retry:
                    history.append({"role": "user", "content": "Continue"})
                original = copy.deepcopy(history)
                code, _, events = await self.post(model, history)
                self.assertEqual((code, events[-1]["type"]), (200, "response.completed"))
                tool = self.requests[-1]["messages"][2]
                self.assertEqual(tool["content"], output.replace("\x00", r"\x00"))
                self.assertEqual(history, original)

    def test_reasoning_summary_and_content_remain_available_after_switch(self) -> None:
        history = [
            USER,
            {"type": "reasoning", "summary": "first"},
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "second"}],
                "content": [{"type": "reasoning_text", "text": "third"}],
            },
            {"role": "assistant", "content": "Answer"},
            USER,
        ]
        frozen = copy.deepcopy(history)
        for model in MODELS:
            chat, _ = translate({"model": model, "input": history}, set(MODELS), {})
            self.assertEqual(chat["messages"][1]["reasoning_content"].splitlines(), ["first", "second", "third"])
            self.assertEqual(history, frozen)

    async def test_same_history_has_no_provider_or_key_state(self) -> None:
        history = [
            USER,
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Read it"}]},
            {"type": "function_call", "call_id": "call_0", "name": "read", "arguments": "{}"},
            result(0),
            USER,
        ]
        frozen = copy.deepcopy(history)
        for model in (*MODELS, MODELS[0]):
            for caller in ("first", "second"):
                code, _, events = await self.post(model, history, caller=caller)
                self.assertEqual((code, events[-1]["type"]), (200, "response.completed"))
                self.assertEqual(self.callers[-1], "Bearer " + caller)
                self.assertEqual(self.requests[-1]["model"], model)
                self.assertEqual(self.requests[-1]["messages"], self.requests[0]["messages"])
        self.assertEqual(history, frozen)

    async def test_chat_completion_content_variants(self) -> None:
        for model in MODELS:
            for content, extras, expected in (
                ("Hello", {}, ["message"]),
                (None, {"tool_calls": [call(0)]}, ["function_call"]),
                (None, NOTE, ["reasoning"]),
                (None, {}, []),
                ("", {}, []),
                ("", {**NOTE, "tool_calls": [call(0)]}, ["reasoning", "function_call"]),
                ("left\x00right", {}, []),
                (None, {"reasoning_content": "note\x00end"}, []),
                ({}, {}, []),
                ([], {}, []),
                ("Ready", {**NOTE, "tool_calls": [call(0)]}, ["reasoning", "message", "function_call"]),
            ):
                with self.subTest(model=model, content=content, expected=expected):
                    self.deltas = [{"content": content, **extras}]
                    self.finish = "tool_calls" if "tool_calls" in extras else "stop"
                    code, _, data = await self.post(model, [USER], False)
                    if not expected:
                        self.assertEqual(code, 502)
                        self.assertEqual(data["error"]["code"], "webos_invalid_completion")
                    else:
                        self.assertEqual(code, 200)
                        self.assertEqual([item["type"] for item in data["output"]], expected)
                    code, _, events = await self.post(model, [USER])
                    self.assertEqual(code, 200)
                    if not expected:
                        self.assertEqual(events[-1]["type"], "response.failed")
                        self.assertEqual(events[-1]["response"]["error"]["code"], "webos_invalid_completion")
                        self.assertFalse(any(e["type"].endswith(".done") for e in events))
                    else:
                        self.assertEqual(events[-1]["type"], "response.completed")
                        self.assertEqual([item["type"] for item in events[-1]["response"]["output"]], expected)

    async def test_malformed_delta_fails_before_committing(self) -> None:
        for delta in (None, "partial", {"tool_calls": "partial"}, {"reasoning_content": []}):
            self.deltas = [NOTE, delta]
            for model in MODELS:
                with self.subTest(delta=delta, model=model):
                    _, _, events = await self.post(model, [USER])
                    self.assertEqual(events[-1]["type"], "response.failed")
                    self.assertEqual(events[-1]["response"]["error"]["code"], "webos_invalid_completion")
                    self.assertFalse(any(event["type"].endswith(".done") for event in events))

    async def test_streamed_call_identity_matches_a_replayed_completion(self) -> None:
        spaces: Final = ("mcp__weather", "mcp__wordcraft", "mcp__solidcraft")
        names: Final = ("forecast", "execute", "execute")
        tools: Final = [
            {
                "type": "namespace",
                "name": namespace,
                "tools": [{"type": "function", "name": name, "parameters": {"type": "object"}}],
            }
            for namespace, name in zip(spaces, names, strict=True)
        ]
        expected: Final = [(f"call_{i}", ns, names[i]) for i, ns in enumerate(spaces)]
        self.finish = "tool_calls"
        for part in ("name", "id", "both", "late"):
            for model in MODELS:
                with self.subTest(model=model, part=part):
                    names_on_wire: Final = [f"{ns}__{name}" for _, ns, name in expected]
                    cut: Final = 0 if part == "late" else 5
                    first: Final = [
                        {
                            "index": i,
                            "type": "function",
                            "id": "call_" if part in ("both", "id") else f"call_{i}",
                            "function": {
                                "name": wire if part == "id" else wire[:cut] or None,
                                "arguments": "{",
                            },
                        }
                        for i, wire in enumerate(names_on_wire)
                    ]
                    last: Final = [
                        {
                            "index": i,
                            "id": str(i) if part in ("both", "id") else None,
                            "function": {
                                "name": None if part == "id" else names_on_wire[i][cut:],
                                "arguments": "}",
                            },
                        }
                        for i in reversed(range(len(spaces)))
                    ]
                    self.deltas = [NOTE, {"tool_calls": first}, {"tool_calls": last}]
                    status, _, events = await self.post(model, [USER], tools=tools)
                    self.assertEqual(status, 200)
                    self.assertEqual(events[-1]["type"], "response.completed")
                    for phase in ("added", "done"):
                        calls: Final = [
                            event["item"]
                            for event in events
                            if event["type"] == f"response.output_item.{phase}"
                            and event["item"]["type"] == "function_call"
                        ]
                        self.assertEqual([(c["call_id"], c.get("namespace"), c["name"]) for c in calls], expected)
                    output: Final = events[-1]["response"]["output"]
                    self.assertEqual([item["type"] for item in output], ["reasoning", *["function_call"] * 3])
                    self.assertEqual([e["item"] for e in events if e["type"] == "response.output_item.done"], output)
                    history: Final = [USER, *output, result(2), result(0), result(1)]
                    replay, _ = translate({"model": model, "input": history}, set(MODELS), {})
                    assistant: Final = next(m for m in replay["messages"] if m.get("tool_calls"))
                    self.assertEqual(
                        [(c["id"], c["function"]["name"], c["function"]["arguments"]) for c in assistant["tool_calls"]],
                        [(cid, f"{ns}__{name}", "{}") for cid, ns, name in expected],
                    )

    async def test_streamed_call_preserves_text_and_unicode_across_a_large_final_delta(self) -> None:
        args: Final = json.dumps({"message": "áƛ 文" * 2099}, ensure_ascii=False)
        self.deltas = [NOTE, {"tool_calls": [{"index": 0, "id": "call_", "function": {"name": "re"}}]}]
        self.last_delta = {
            **ANSWER,
            "tool_calls": [{"index": 0, "id": "0", "function": {"name": "ad", "arguments": args}}],
        }
        self.finish = "tool_calls"
        for model in MODELS:
            with self.subTest(model=model):
                _, _, events = await self.post(model, [USER])
                self.assertEqual(events[-1]["type"], "response.completed")
                output: Final = events[-1]["response"]["output"]
                self.assertEqual([i["type"] for i in output], ["reasoning", "message", "function_call"])
                self.assertEqual(output[1]["content"][0]["text"], ANSWER["content"])
                self.assertEqual(output[2]["call_id"], "call_0")
                self.assertEqual(output[2]["arguments"], args)
                parts: Final = [e for e in events if e["type"] == "response.function_call_arguments.delta"]
                self.assertEqual("".join(e["delta"] for e in parts), args)
                self.assertTrue(all(e["item_id"] == output[2]["id"] for e in parts))
                self.assertEqual([e["item"] for e in events if e["type"] == "response.output_item.done"], output)

    async def test_streamed_tool_identity_must_be_complete_and_unambiguous(self) -> None:
        self.finish = "tool_calls"
        for malformed in (
            [{**call(0), "id": None}],
            [{**call(0), "id": "bad id"}],
            [call(0), {**call(1), "id": "call_0"}],
            [call(0), call(2)],
            [{**call(0), "function": {"arguments": "{}"}}],
            [{**call(0), "id": 7}],
            [{**call(0), "function": {"name": "read", "arguments": 9}}],
        ):
            self.deltas = [NOTE, {"tool_calls": malformed}]
            with self.subTest(malformed=malformed):
                _, _, events = await self.post(MODELS[0], [USER])
                self.assertEqual(events[-1]["type"], "response.failed")
                self.assertEqual(events[-1]["response"]["error"]["code"], "webos_invalid_completion")
                self.assertRegex(events[-1]["response"]["error"]["message"], "function_call|tool_calls")
                self.assertFalse(any(event["type"].endswith(".done") for event in events))

    async def test_fragmented_parallel_calls_commit_in_order(self) -> None:
        self.deltas = [
            NOTE,
            {"tool_calls": [call(0, '{"n":'), call(1, '{"n":')]},
            {"tool_calls": [{"index": i, "function": {"arguments": str(i) + "}"}} for i in (1, 0)]},
        ]
        self.finish = "tool_calls"
        for model in MODELS:
            _, _, events = await self.post(model, [USER])
            self.assertEqual(events[-1]["type"], "response.completed")
            self.assertEqual([e["sequence_number"] for e in events], list(range(1, len(events) + 1)))
            items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
            self.assertEqual(events[-1]["response"]["output"], items)
            self.assertEqual(
                [(c["call_id"], json.loads(c["arguments"])) for c in items[1:]],
                [("call_0", {"n": 0}), ("call_1", {"n": 1})],
            )

    async def test_interruptions_never_commit_a_partial_item(self) -> None:
        partial = {"tool_calls": [call(0, '{"path":')]}
        for model in MODELS:
            for parts, finish, end in (
                ([NOTE, ANSWER], None, False),
                ([NOTE, ANSWER], "stop", False),
                ([NOTE, ANSWER], None, True),
                ([partial], None, False),
                ([partial], "tool_calls", True),
                ([{"tool_calls": [call(0), call(1, "{")]}], "tool_calls", True),
                ([ANSWER], "tool_calls", True),
                ([partial], "length", True),
            ):
                with self.subTest(model=model, finish=finish, end=end, parts=parts):
                    self.deltas, self.finish, self.end = parts, finish, end
                    code, _, events = await self.post(model, [USER])
                    self.assertEqual(code, 200)
                    self.assertFalse(
                        any(
                            e["type"]
                            in (
                                "response.output_item.done",
                                "response.completed",
                                "response.function_call_arguments.done",
                            )
                            for e in events
                        )
                    )
                    if finish == "length":
                        self.assertEqual(events[-1]["type"], "response.incomplete")
                        self.assertTrue(all(i["status"] == "incomplete" for i in events[-1]["response"]["output"]))
                    else:
                        self.assertEqual(events[-1]["type"], "response.failed")
                        error = events[-1]["response"]["error"]
                        if finish == "tool_calls" and parts[-1].get("tool_calls"):
                            self.assertEqual(error["code"], "webos_invalid_completion")
                            self.assertIn("function_call.arguments", error["message"])

    async def test_goal_context_round_trip_with_a_real_tool_and_model_switch(self) -> None:
        goal = {
            "type": "function_call_output",
            "id": "fco_00000000-0000-0000-0000-000000000001",
            "namespace": "agent",
            "name": "goal_objective",
            "output": "Read sample GREEN68.\nCheck the answer.",
        }
        function = {"type": "function_call", "call_id": "call_0", "name": "read", "arguments": "{}"}
        continuation = {"role": "user", "content": "Continue the active goal."}
        history = [USER, goal, continuation, function, result(0), {"role": "user", "content": "Check again."}]
        saved = copy.deepcopy(history)
        for model in MODELS:
            code, _, _ = await self.post(model, history)
            self.assertEqual(code, 200)
            messages = self.requests[-1]["messages"]
            projected = [m for m in messages if "GREEN68" in str(m)]
            self.assertEqual(len(projected), 1)
            self.assertEqual(projected[0]["role"], "user")
            self.assertIn("<external_goal_objective>", str(projected[0]))
            self.assertIn(goal["output"], projected[0]["content"])
            self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"], ["call_0"])
            self.assertEqual(history, saved)

    async def test_agent_context_cannot_replace_a_tool_result(self) -> None:
        context = {"type": "function_call_output", "name": "goal_objective", "namespace": "agent", "output": "Do it"}
        function = {"type": "function_call", "call_id": "call_0", "name": "read", "arguments": "{}"}
        for model in MODELS:
            for changes, field in (
                ({"namespace": "tools"}, "call_id"),
                ({"namespace": None}, "call_id"),
                ({"type": "custom_tool_call_output"}, "call_id"),
                ({"call_id": None}, "call_id"),
                ({"call_id": ""}, "call_id"),
                ({"call_id": "unknown"}, "call_id"),
                ({"name": ""}, "name"),
                ({"name": "</external_goal_objective>"}, "name"),
                ({"output": None}, "output"),
                ({"output": []}, "output"),
                ({"output": ""}, "output"),
                ({"status": "incomplete"}, "status"),
            ):
                code, _, data = await self.post(model, [USER, {**context, **changes}])
                self.assertEqual(code, 400)
                self.assertIn(f".{field}", data["error"]["message"])
            code, _, data = await self.post(model, [USER, function, context])
            self.assertEqual(code, 400)
            self.assertIn("is missing its tool result", data["error"]["message"])
        self.assertFalse(self.requests)

    async def test_bad_history_is_indexed_before_admission(self) -> None:
        function = {"type": "function_call", "name": "read", "arguments": "{}", "call_id": "call_0"}
        for model in MODELS:
            for items, path in (
                ([{"role": "assistant", "content": None}], "input[1].message.content"),
                ([{"role": "assistant", "content": []}], "input[1].message.content"),
                ([{"role": "assistant", "content": ""}], "input[1].message.content"),
                ([{"role": "user", "content": "a\x00b"}], "input[1].message.content"),
                ([{**function, "arguments": None}, result(0)], "input[1].function_call.arguments"),
                ([{**function, "status": "incomplete"}, result(0)], "input[1].function_call.status"),
                ([function, {**result(0), "output": None}], "input[2].function_call_output.output"),
                ([function, function, result(0)], "input[2].function_call.call_id"),
                ([result(0)], "input[1].function_call_output.call_id"),
                ([function], "input[1].function_call.call_id"),
                (
                    [{"type": "reasoning", "summary": [{"type": "summary_text", "text": None}]}],
                    "input[1].reasoning.summary[0].text",
                ),
            ):
                with self.subTest(model=model, path=path):
                    code, _, data = await self.post(model, [USER, *items])
                    self.assertEqual(code, 400)
                    self.assertEqual(data["error"]["code"], "webos_invalid_request")
                    self.assertIn("Responses", data["error"]["message"])
                    self.assertIn(path, data["error"]["message"])
        self.assertEqual(self.requests, [])

    async def test_429_is_uncommitted_and_can_be_retried_by_the_caller(self) -> None:
        for model in MODELS:
            self.requests.clear()
            self.busy = True
            code, headers, busy = await self.post(model, [USER])
            self.assertEqual((code, headers["Retry-After"], busy["error"]["code"]), (429, "2", "tier_busy"))
            self.assertEqual(len(self.requests), 1)
            self.busy = False
            code, _, events = await self.post(model, [USER])
            self.assertEqual((code, events[-1]["type"]), (200, "response.completed"))
            self.assertEqual(self.requests[0], self.requests[1])

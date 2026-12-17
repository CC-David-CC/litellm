"""Stateless Responses translation for the WebOS inference gateway."""

import asyncio
import json
import os
import socket
from collections.abc import AsyncIterator
from typing import Final
from uuid import UUID

from aiohttp import ClientError, ClientResponse, ClientSession, ClientTimeout, DummyCookieJar, web
from litellm.responses.litellm_completion_transformation.streaming_iterator import LiteLLMCompletionStreamingIterator
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig as Translation,
)
from litellm.types.llms.openai import AllMessageValues, OutputItemAddedEvent
from litellm.types.utils import ModelResponseStream
from structured_output import INVALID, NOT_JSON, StructuredOutput, completed_chunks, configure

LIMIT: Final = 128 * 1024 * 1024
CODEX_TURN_METADATA_BYTES: Final = 8096


def gateway_url(port: str) -> str:
    if not port.isascii() or not port.isdecimal() or not 1024 <= int(port) <= 65535:
        raise ValueError("Invalid loopback inference port")
    return f"http://127.0.0.1:{int(port)}/v1"


GATEWAY: Final = gateway_url(os.environ.get("WEBOS_INFERENCE_HTTP_PORT", "38141"))
PARAMS: Final = frozenset(
    {
        "model",
        "input",
        "instructions",
        "stream",
        "stream_options",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "reasoning",
        "store",
        "include",
        "prompt_cache_key",
        "text",
        "client_metadata",
        "metadata",
        "max_output_tokens",
        "temperature",
        "top_p",
        "truncation",
    }
)
CLIENT: Final = web.AppKey("client", ClientSession)


class InvalidRequest(ValueError):
    pass


def error(status: int, message: str) -> web.Response:
    return web.json_response(
        {"error": {"message": message, "type": "invalid_request_error" if status < 500 else "api_error"}},
        status=status,
        headers={"Cache-Control": "no-store"},
    )


def reply_headers(response: ClientResponse) -> dict[str, str]:
    return {
        "Cache-Control": "no-store",
        **{
            name: response.headers[name]
            for name in ("X-Request-ID", "Retry-After", "WWW-Authenticate", "X-WebOS-Worker-Group")
            if name in response.headers
        },
    }


async def passthrough(response: ClientResponse) -> web.Response:
    return web.Response(
        status=response.status,
        body=await response.read(),
        headers=reply_headers(response),
        content_type="application/json",
    )


def client_tool(tool: object) -> bool:
    if not isinstance(tool, dict):
        return False
    if tool.get("type") in ("function", "custom"):
        return True
    members = tool.get("tools")
    return (
        tool.get("type") == "namespace"
        and isinstance(members, list)
        and all(isinstance(member, dict) and member.get("type") in ("function", "custom") for member in members)
    )


def order_tool_results(messages: list[AllMessageValues]) -> list[AllMessageValues]:
    ordered: Final[list[AllMessageValues]] = []
    follow_ups: Final[list[AllMessageValues]] = []
    pending: Final[set[str]] = set()
    for message in messages:
        if message["role"] == "tool":
            call_id: Final = message["tool_call_id"]
            if call_id not in pending:
                raise InvalidRequest("Tool results must match a pending tool call ID.")
            pending.remove(call_id)
        elif pending:
            if message["role"] != "user":
                raise InvalidRequest("A tool result is required for each pending call.")
            follow_ups.append(message)
            continue
        elif message["role"] == "assistant":
            pending.update(call["id"] for call in message.get("tool_calls") or ())

        ordered.append(message)
        if follow_ups and not pending:
            ordered.extend(follow_ups)
            follow_ups.clear()

    if pending:
        raise InvalidRequest("Supply tool results before requesting the next completion.")
    return ordered


def translate(data: dict, aliases: set[str], limits: dict) -> tuple[dict, StructuredOutput | None]:
    if not isinstance(data, dict) or data.keys() - PARAMS:
        raise InvalidRequest("Unsupported Responses parameter. Send input history inline and use client-side tools.")
    if data.get("model") not in aliases:
        raise InvalidRequest("Select a model listed by /v1/models.")
    if not isinstance(data.get("input"), (str, list)) or type(data.get("stream", False)) is not bool:
        raise InvalidRequest("Supply input and an optional boolean stream flag.")
    if data.get("store", False) is not False or data.get("truncation") not in (None, "disabled"):
        raise InvalidRequest("Use store=false and send the conversation history in input.")
    tools = data.get("tools", [])
    if not isinstance(tools, list) or not all(client_tool(t) for t in tools):
        raise InvalidRequest("Only client-executed function tools are supported.")
    if not isinstance(data.get("input"), str):
        if len(data["input"]) > 4096:
            raise InvalidRequest("Supply up to 4096 input items.")
        for item in data["input"]:
            if not isinstance(item, dict) or item.get("type") not in (
                None,
                "message",
                "reasoning",
                "function_call",
                "function_call_output",
                "custom_tool_call",
                "custom_tool_call_output",
            ):
                raise InvalidRequest("Unsupported input item. Send messages, reasoning, or client-side tool history.")
    reasoning = data.get("reasoning") or {}
    if (
        not isinstance(reasoning, dict)
        or reasoning.keys() - {"effort", "summary"}
        or reasoning.get("summary") not in (None, "none")
    ):
        raise InvalidRequest("Invalid reasoning options.")
    effort = reasoning.get("effort")
    options = {
        k: data[k]
        for k in (
            "instructions",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "max_output_tokens",
            "temperature",
            "top_p",
            "text",
        )
        if k in data
    }
    chat = Translation.transform_responses_api_request_to_chat_completion_request(
        model=data["model"],
        input=data["input"],
        responses_api_request=options,
        stream=data.get("stream", False),
        custom_llm_provider="custom_openai",
    )
    chat.pop("custom_llm_provider", None)
    chat["messages"] = order_tool_results(chat["messages"])
    if (
        not isinstance(limits, dict)
        or limits.keys() - aliases
        or any(type(limit) is not int or not 1 <= limit <= 32768 for limit in limits.values())
    ):
        raise InvalidRequest("Invalid per-model output limit.")
    if "max_tokens" not in chat and data["model"] in limits:
        chat["max_tokens"] = limits[data["model"]]
    if effort not in (None, "provider"):
        chat["reasoning_effort"] = "off" if effort == "none" else effort
    if data.get("prompt_cache_key") is not None:
        chat["prompt_cache_key"] = data["prompt_cache_key"]
    try:
        output = configure(chat)
    except ValueError as exc:
        raise InvalidRequest(INVALID) from exc
    return chat, output


class ChatChunks:
    logging_obj = None

    def __init__(self, response: ClientResponse, completed: tuple[ModelResponseStream, ...] = ()):
        self.response = response
        self.completed = completed
        self.chunks = self.read()

    async def read(self) -> AsyncIterator[ModelResponseStream]:
        if self.completed:
            for item in self.completed:
                yield item
            return
        async for line in self.response.content:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                return
            chunk = json.loads(payload)
            if "error" in chunk:
                raise ValueError("Upstream stream failed.")
            yield ModelResponseStream(**chunk)
        raise ValueError("Upstream stream ended before completion.")

    def __anext__(self):
        return self.chunks.__anext__()

    async def aclose(self):
        await self.chunks.aclose()


async def send_stream(
    request: web.Request, upstream: ClientResponse, data: dict, completed: tuple[ModelResponseStream, ...] = ()
) -> web.StreamResponse:
    downstream = web.StreamResponse(headers={**reply_headers(upstream), "Content-Type": "text/event-stream"})
    iterator = LiteLLMCompletionStreamingIterator(
        model=data["model"],
        litellm_custom_stream_wrapper=ChatChunks(upstream, completed),
        request_input=data["input"],
        responses_api_request=data,
        custom_llm_provider="custom_openai",
    )
    await downstream.prepare(request)
    try:
        async for event in iterator:
            outgoing: Final = (
                event.model_copy(update={"item": event.item.model_copy(update={"summary": []})})
                if isinstance(event, OutputItemAddedEvent)
                and getattr(event.item, "type", None) == "reasoning"
                and getattr(event.item, "summary", None) is None
                else event
            )
            await downstream.write(
                f"event: {outgoing.type}\ndata: {outgoing.model_dump_json(exclude_none=True)}\n\n".encode()
            )
    except (ClientError, TimeoutError, ValueError, IndexError, KeyError, TypeError):
        await downstream.write(
            b'event: error\ndata: {"type":"error","code":"upstream_error","message":"Incomplete upstream response."}\n\n'
        )
    finally:
        await iterator.aclose()
    return downstream


def fork_parent(raw: object, thread: str, turn: str) -> str | None:
    if not isinstance(raw, str) or len(raw) > CODEX_TURN_METADATA_BYTES:
        return None
    try:
        if len(raw.encode("utf-8")) > CODEX_TURN_METADATA_BYTES:
            return None
        details = json.loads(raw)
        if not isinstance(details, dict) or details.get("thread_id") != thread or details.get("turn_id") != turn:
            return None
        parent = details.get("forked_from_thread_id")
        if isinstance(parent, str):
            parent = str(UUID(parent))
            if parent != thread:
                return parent
    except (ValueError, RecursionError):
        pass
    return None


def application(gateway: str = GATEWAY) -> web.Application:
    app = web.Application(client_max_size=LIMIT + 1, handler_args={"auto_decompress": False})
    limit_error: Final = f"The JSON body exceeds {LIMIT // (1024 * 1024)} MiB."

    async def client_lifecycle(app):
        async with ClientSession(
            timeout=ClientTimeout(total=920, connect=5, sock_read=905),
            cookie_jar=DummyCookieJar(),
            read_bufsize=1024 * 1024,
        ) as client:
            app[CLIENT] = client
            yield

    async def responses(request):
        auth = request.headers.getall("Authorization", [])
        if len(auth) != 1 or not auth[0].lower().startswith("bearer "):
            return error(401, "A WebOS API key is required.")
        headers = {"Authorization": auth[0]}
        async with app[CLIENT].get(gateway + "/models", headers=headers, allow_redirects=False) as models:
            if models.status != 200:
                return await passthrough(models)
            aliases = {m["id"] for m in (await models.json())["data"]}
        if request.content_type != "application/json" or request.headers.get("Content-Encoding"):
            return error(400, "Provide uncompressed JSON.")
        if request.content_length is not None and request.content_length > LIMIT:
            return error(413, limit_error)
        try:
            raw = await request.read()
            if len(raw) > LIMIT:
                return error(413, limit_error)
            data = json.loads(raw)
            del raw
            limits = json.loads(request.headers.get("X-Qcodex-Output-Limits", "{}"))
            chat, output = await asyncio.to_thread(translate, data, aliases, limits)
            wire = json.dumps(chat, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        except web.HTTPRequestEntityTooLarge:
            return error(413, limit_error)
        except InvalidRequest as exc:
            return error(400, str(exc))
        except (ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError):
            return error(400, "Invalid model, input, tools, or unsupported Responses options.")
        del chat
        metadata = data.get("client_metadata")
        if isinstance(metadata, dict):
            for field, header in (("thread_id", "X-WebOS-QCodex-Thread"), ("turn_id", "X-WebOS-QCodex-Turn"),
                                  ("webos_goal_id", "X-WebOS-QCodex-Goal")):
                value = metadata.get(field)
                if isinstance(value, str):
                    try:
                        headers[header] = str(UUID(value))
                    except ValueError:
                        pass
            if "X-WebOS-QCodex-Thread" not in headers:
                headers.pop("X-WebOS-QCodex-Turn", None)
            if "X-WebOS-QCodex-Turn" not in headers:
                headers.pop("X-WebOS-QCodex-Goal", None)
            else:
                parent = fork_parent(metadata.get("x-codex-turn-metadata"), headers["X-WebOS-QCodex-Thread"],
                                     headers["X-WebOS-QCodex-Turn"])
                if parent is not None:
                    headers["X-WebOS-QCodex-Fork-Parent"] = parent
        for name in ("X-Forwarded-For", "Idempotency-Key"):
            values = request.headers.getall(name, [])
            if len(values) > 1:
                return error(400, f"Duplicate {name} header.")
            if values:
                headers[name] = values[0]
        async with app[CLIENT].post(
            gateway + "/chat/completions",
            data=wire,
            headers={**headers, "Content-Type": "application/json"},
            allow_redirects=False,
        ) as upstream:
            if upstream.status != 200:
                return await passthrough(upstream)
            if output is None and data.get("stream"):
                return await send_stream(request, upstream, data)
            if output is not None:
                try:
                    answer = await asyncio.to_thread(output.decode, await upstream.json())
                    chunks = completed_chunks(answer) if data.get("stream") else ()
                except (ClientError, ValueError, TypeError, AttributeError, KeyError, IndexError, RecursionError):
                    failure = error(502, NOT_JSON)
                    failure.headers.update(reply_headers(upstream))
                    return failure
                if chunks:
                    return await send_stream(request, upstream, data, chunks)
            else:
                answer = await upstream.json()
            response = Translation.transform_chat_completion_response_to_responses_api_response(
                request_input=data["input"], responses_api_request=data, chat_completion_response=answer
            )
            return web.Response(
                text=response.model_dump_json(exclude_none=True),
                content_type="application/json",
                headers=reply_headers(upstream),
            )

    @web.middleware
    async def availability(request, handler):
        try:
            return await handler(request)
        except (ClientError, TimeoutError):
            return error(503, "The WebOS gateway is unavailable.")

    app.middlewares.append(availability)
    app.cleanup_ctx.append(client_lifecycle)
    app.router.add_post("/v1/responses", responses)
    return app


if __name__ == "__main__":
    if os.environ.get("LISTEN_PID") != str(os.getpid()) or os.environ.get("LISTEN_FDS") != "1":
        raise SystemExit("Start the bridge through its systemd socket.")
    web.run_app(application(), sock=socket.socket(fileno=3), access_log=None, handler_cancellation=True)

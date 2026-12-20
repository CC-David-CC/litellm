"""Stateless Responses translation for the WebOS inference gateway."""

import asyncio
import json
import os
import socket
from collections.abc import AsyncIterator
from typing import Final
from uuid import UUID

from aiohttp import ClientError, ClientResponse, ClientSession, ClientTimeout, DummyCookieJar, web
from capacity import Capacity, WaitUnavailable
from conversation import (
    InvalidCompletion,
    InvalidRequest,
    StreamedCalls,
    check_projection,
    check_provider_fields,
    checked_answer,
    checked_input,
    checked_response,
    committed_events,
)
from litellm.responses.litellm_completion_transformation.streaming_iterator import LiteLLMCompletionStreamingIterator
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig as Translation,
)
from litellm.types.llms.openai import AllMessageValues, ChatCompletionToolMessage
from litellm.types.utils import ModelResponseStream
from structured_output import (
    INVALID,
    NOT_JSON,
    RECAP_SCHEMA,
    TITLE_SCHEMA,
    StructuredOutput,
    completed_chunks,
    configure,
)

LIMIT: Final = 128 * 1024 * 1024
TITLE_MAX_TOKENS: Final = 512
WEBOS_TITLE_SCHEMA: Final = {
    **TITLE_SCHEMA,
    "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 35}},
}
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
        "grammar",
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


def error(status: int, message: str) -> web.Response:
    detail = {"message": message, "type": "invalid_request_error" if status < 500 else "api_error"}
    if status in (400, 502):
        detail["code"] = "webos_invalid_request" if status == 400 else "webos_invalid_completion"
    return web.json_response(
        {"error": detail},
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


def printable_tool_result(message: ChatCompletionToolMessage) -> ChatCompletionToolMessage:
    """Expose binary separators to the model without rewriting the caller's saved result."""
    content: Final = message["content"]
    if isinstance(content, str):
        return {**message, "content": content.replace("\x00", r"\x00")}
    if not isinstance(content, list):
        raise InvalidRequest("Chat Completions tool result must contain text or a list of content parts.")
    return {
        **message,
        "content": [
            {**part, "text": part["text"].replace("\x00", r"\x00")}
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            else part
            for part in content
        ],
    }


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
            message = printable_tool_result(message)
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


def requested_format(data: dict) -> dict | None:
    """Check the Responses shape before LiteLLM reads its options."""
    text = data.get("text")
    if text is None:
        return None
    if not isinstance(text, dict):
        raise InvalidRequest("Responses text must be an object.")
    if "format" not in text:
        return None
    fmt = text["format"]
    if not isinstance(fmt, dict) or fmt.get("type") not in ("text", "json_schema", "json_object"):
        raise InvalidRequest("Responses text.format must specify text, json_schema or json_object.")
    if fmt["type"] == "json_schema":
        if not isinstance(fmt.get("name"), str) or not isinstance(fmt.get("schema"), dict):
            raise InvalidRequest("Responses text.format.json_schema requires a name and an object schema.")
    elif len(fmt) != 1:
        raise InvalidRequest("Unexpected Responses text.format field.")
    return fmt


def output_transport(
    data: dict, fmt: dict | None, chat: dict, provider: dict
) -> tuple[StructuredOutput | None, bool]:
    """Choose a single metered completion using this route's advertised output support."""
    advertised = provider.get("structured_output", ())
    formats = advertised if isinstance(advertised, (tuple, list)) else ()
    optional = data.get("tool_choice", "auto") in ("auto", "none")
    if "grammar" in data:
        grammar = data["grammar"]
        if "gbnf" not in formats or not isinstance(grammar, str) or not grammar.strip():
            raise InvalidRequest("Responses grammar requires inline GBNF on a route that supports it.")
        if fmt is not None or data.get("tools") or not optional:
            raise InvalidRequest("Responses grammar requires a direct answer without tools or text.format.")
        chat["grammar"] = grammar
        return None, False
    if fmt is None or fmt["type"] == "text":
        return None, False

    # PCC validates the entire answer before emitting constrained text.
    # Interactive GPU turns can still request a client function through the tool transport.
    if fmt["type"] in formats and (not chat.get("tools") or provider.get("processor") == "cpu"):
        if not optional:
            raise InvalidRequest("Responses direct output cannot satisfy a required tool choice.")
        for key in ("tools", "tool_choice", "parallel_tool_calls"):
            chat.pop(key, None)
        if fmt["type"] == "json_object":
            chat["response_format"] = fmt
            return None, False
        spec = {k: value for k, value in fmt.items() if k != "type"}
        chat["response_format"] = {"type": "json_schema", "json_schema": spec}
        metadata = (
            spec["name"] == "codex_output_schema"
            and spec.get("strict") is True
            and spec["schema"] in (WEBOS_TITLE_SCHEMA, TITLE_SCHEMA, RECAP_SCHEMA)
        )
        # Native QCodex reaches this boundary without the browser's signed
        # relay. Give its exact tool-free title the same small budget, once.
        if metadata and spec["schema"] == WEBOS_TITLE_SCHEMA and not data.get("tools"):
            limit = chat.get("max_tokens", TITLE_MAX_TOKENS)
            if type(limit) is not int or not 1 <= limit <= 400000:
                raise InvalidRequest("Responses max_output_tokens must be an integer from 1 to 400000.")
            chat["max_tokens"] = min(limit, TITLE_MAX_TOKENS)
        return None, metadata

    if fmt["type"] != "json_schema":
        raise InvalidRequest("Responses json_object requires a compatible direct-output route without tools.")
    try:
        output = configure(chat)
    except ValueError as exc:
        raise InvalidRequest(INVALID) from exc
    if output is None:
        raise InvalidRequest(INVALID)
    return output, output.codex_metadata


def translate(
    data: dict, aliases: set[str], limits: dict, efforts: tuple[str, ...] = (), provider: dict | None = None
) -> tuple[dict, StructuredOutput | None]:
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
    fmt = requested_format(data)
    history = checked_input(data["input"])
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
        input=history,
        responses_api_request=options,
        stream=data.get("stream", False),
        custom_llm_provider="custom_openai",
    )
    chat.pop("custom_llm_provider", None)
    chat["messages"] = order_tool_results(chat["messages"])
    check_projection(chat["messages"])
    if (
        not isinstance(limits, dict)
        or limits.keys() - aliases
        or any(type(limit) is not int or not 1 <= limit <= 400000 for limit in limits.values())
    ):
        raise InvalidRequest("Invalid per-model output limit.")
    if "max_tokens" not in chat and data["model"] in limits:
        chat["max_tokens"] = limits[data["model"]]
    if effort not in (None, "provider"):
        chat["reasoning_effort"] = "off" if effort == "none" else effort
    if data.get("prompt_cache_key") is not None:
        chat["prompt_cache_key"] = data["prompt_cache_key"]
    output, metadata = output_transport(data, fmt, chat, provider or {})
    if (
        metadata
        and chat.get("reasoning_effort") == "off"
        and "low" in efforts
        and "off" not in efforts
        and "none" not in efforts
    ):
        chat["reasoning_effort"] = "low"
    return chat, output


class ChatChunks:
    logging_obj = None

    def __init__(self, response: ClientResponse, completed: tuple[ModelResponseStream, ...] = ()):
        self.finish = ""
        self.response = response
        self.completed = completed
        self.chunks = self.read()

    async def read(self) -> AsyncIterator[ModelResponseStream]:
        if self.completed:
            self.finish = self.completed[-1].choices[0].finish_reason
            for item in self.completed:
                yield item
            return
        pending: Final = StreamedCalls()
        async for line in self.response.content:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                if not self.finish:
                    raise InvalidCompletion("Chat Completions ended without a finish reason.")
                return
            chunk = json.loads(payload)
            if not isinstance(chunk, dict):
                raise InvalidCompletion("Chat Completions stream requires an object per event.")
            if "error" in chunk:
                raise ValueError("Upstream stream failed.")
            choices = chunk.get("choices")
            if not isinstance(choices, list):
                raise InvalidCompletion("Chat Completions stream is missing its choices.")
            if choices:
                if self.finish or len(choices) != 1 or not isinstance(choices[0], dict):
                    raise InvalidCompletion("Chat Completions returned an unexpected choice.")
                delta = choices[0].get("delta")
                if not isinstance(delta, dict):
                    raise InvalidCompletion("Chat Completions assistant.delta requires an object.")
                check_provider_fields(delta, delta=True)
                self.finish = choices[0].get("finish_reason") or ""
                for fragment in delta.get("tool_calls") or ():
                    pending.add(fragment)
                if "tool_calls" in delta:
                    fields: Final = {key: value for key, value in delta.items() if key != "tool_calls"}
                    if not fields and not self.finish and not chunk.get("usage"):
                        continue
                    chunk = {**chunk, "choices": [{**choices[0], "delta": fields}]}
            try:
                if choices and self.finish and pending:
                    tail: Final = chunk["choices"][0]
                    if tail["delta"]:
                        text: Final = {**tail, "finish_reason": None}
                        yield ModelResponseStream(**{**chunk, "usage": None, "choices": [text]})
                        chunk = {**chunk, "choices": [{**tail, "delta": {}}]}
                    for part in pending.deltas():
                        entry: Final = {"index": 0, "delta": {"tool_calls": [part]}, "finish_reason": None}
                        yield ModelResponseStream(**{**chunk, "usage": None, "choices": [entry]})
                yield ModelResponseStream(**chunk)
            except InvalidCompletion:
                raise
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                raise InvalidCompletion("Invalid Chat Completions assistant.delta.") from exc
        raise ValueError("Upstream stream ended before completion.")

    def __anext__(self):
        return self.chunks.__anext__()

    async def aclose(self):
        await self.chunks.aclose()


async def send_stream(
    request: web.Request, upstream: ClientResponse, data: dict, completed: tuple[ModelResponseStream, ...] = ()
) -> web.StreamResponse:
    downstream = web.StreamResponse(headers={**reply_headers(upstream), "Content-Type": "text/event-stream"})
    chunks = ChatChunks(upstream, completed)
    iterator = LiteLLMCompletionStreamingIterator(
        model=data["model"],
        litellm_custom_stream_wrapper=chunks,
        request_input=data["input"],
        responses_api_request=data,
        custom_llm_provider="custom_openai",
    )
    await downstream.prepare(request)
    staged: Final[list[dict]] = []
    sequence = 0

    async def send(event: dict) -> None:
        nonlocal sequence
        sequence += 1
        line = json.dumps(
            {**event, "sequence_number": sequence}, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        await downstream.write(f"event: {event['type']}\ndata: {line}\n\n".encode())

    async def fail(code: str, message: str) -> None:
        reason = {"code": code, "message": message}
        await send({"type": "response.failed", "response": {"status": "failed", "error": reason}})

    try:
        async for event in iterator:
            outgoing = event.model_dump(mode="json", exclude_none=True)
            kind = outgoing["type"]
            if kind == "response.output_item.added" and outgoing["item"]["type"] == "reasoning":
                outgoing["item"].setdefault("summary", [])
            if kind.endswith(".done"):
                staged.append(outgoing)
                continue
            if kind in ("response.completed", "response.incomplete"):
                response = checked_response(outgoing["response"], chunks.finish)
                outgoing["response"] = response
                if (kind == "response.incomplete") != (chunks.finish == "length"):
                    raise InvalidCompletion("Chat Completions and Responses disagree about completion.")
                if kind == "response.completed":
                    for done in committed_events(staged, response):
                        await send(done)
                await send(outgoing)
                return downstream
            await send(outgoing)
        raise InvalidCompletion("Chat Completions ended before completion.")
    except InvalidCompletion as exc:
        await fail("webos_invalid_completion", str(exc))
    except (ClientError, TimeoutError, ValueError, IndexError, KeyError, TypeError):
        await fail("upstream_error", "The Chat Completions stream was interrupted before the reply finished.")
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

    capacity = Capacity()

    async def client_lifecycle(app):
        async with ClientSession(
            timeout=ClientTimeout(total=None, connect=5, sock_read=800020),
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
            catalog = {m["id"]: m.get("webos", {}) for m in (await models.json())["data"]}
        if request.content_type != "application/json" or request.headers.get("Content-Encoding"):
            return error(400, "Provide uncompressed JSON.")
        if request.content_length is not None and request.content_length > LIMIT:
            return error(413, limit_error)
        try:
            raw = await request.read()
            if len(raw) > LIMIT:
                return error(413, limit_error)
            data = json.loads(raw)
            body_bytes = len(raw)
            del raw
            limits = json.loads(request.headers.get("X-Qcodex-Output-Limits", "{}"))
            model = data.get("model") if isinstance(data, dict) else None
            efforts = tuple(catalog.get(model, {}).get("reasoning_efforts", ()))
            chat, output = await asyncio.to_thread(translate, data, set(catalog), limits, efforts, catalog.get(model))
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
            for field, header in (
                ("thread_id", "X-WebOS-QCodex-Thread"),
                ("turn_id", "X-WebOS-QCodex-Turn"),
                ("webos_goal_id", "X-WebOS-QCodex-Goal"),
            ):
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
                parent = fork_parent(
                    metadata.get("x-codex-turn-metadata"),
                    headers["X-WebOS-QCodex-Thread"],
                    headers["X-WebOS-QCodex-Turn"],
                )
                if parent is not None:
                    headers["X-WebOS-QCodex-Fork-Parent"] = parent
        for name in ("X-Forwarded-For", "Idempotency-Key"):
            values = request.headers.getall(name, [])
            if len(values) > 1:
                return error(400, f"Duplicate {name} header.")
            if values:
                headers[name] = values[0]
        wait = 0
        preference = request.headers.getall("X-Qcodex-Wait-Seconds", [])
        if preference:
            value = preference[0]
            if (
                len(preference) != 1
                or not 1 <= len(value) <= 2
                or not value.isascii()
                or not value.isdecimal()
                or not 1 <= int(value) <= 60
                or not headers.get("Idempotency-Key", "").strip()
            ):
                return error(400, "X-Qcodex-Wait-Seconds requires 1 to 60 seconds and an Idempotency-Key.")
            wait = int(value)
        slots = catalog[model].get("slots", 0)

        def connected() -> bool:
            transport = request.transport
            return transport is not None and not transport.is_closing()

        async with (
            capacity.slot(model, slots, wait, body_bytes + len(wire), connected),
            app[CLIENT].post(
                gateway + "/chat/completions",
                data=wire,
                headers={**headers, "Content-Type": "application/json"},
                allow_redirects=False,
            ) as upstream,
        ):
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
            try:
                answer = checked_answer(answer)
                response = Translation.transform_chat_completion_response_to_responses_api_response(
                    request_input=data["input"], responses_api_request=data, chat_completion_response=answer
                )
                result = checked_response(
                    response.model_dump(mode="json", exclude_none=True), answer["choices"][0]["finish_reason"]
                )
            except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
                message = (
                    str(exc) if isinstance(exc, InvalidCompletion) else "Invalid Chat Completions assistant reply."
                )
                failure = error(502, message)
                failure.headers.update(reply_headers(upstream))
                return failure
            return web.json_response(result, headers=reply_headers(upstream))

    @web.middleware
    async def availability(request, handler):
        try:
            return await handler(request)
        except WaitUnavailable as exc:
            return web.json_response(
                {"error": {"code": "capacity_wait_ended", "type": "rate_limit_error", "message": str(exc)}},
                status=429,
                headers={"Cache-Control": "no-store", "Retry-After": "2"},
            )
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

"""Validate Responses items at the WebOS Chat Completions boundary."""

import json
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from io import StringIO
from typing import Final, NoReturn

FUNCTION: Final = re.compile(r"[a-zA-Z0-9_-]{1,64}")
CALLS: Final = ("function_call", "custom_tool_call")
RESULTS: Final = ("function_call_output", "custom_tool_call_output")


class InvalidRequest(ValueError):
    pass


class InvalidCompletion(ValueError):
    pass


def _reject(path: str, problem: str) -> NoReturn:
    raise InvalidRequest(f"Responses {path} {problem}. Correct the item before retrying.")


def _text(value: object, path: str, *, result: bool = False) -> None:
    if not isinstance(value, str):
        _reject(path, "requires a text string")
    elif not result and "\x00" in value:
        _reject(path, "contains a zero byte")
    else:
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            _reject(path, "contains invalid Unicode")


def _parts(value: object, path: str, *, result: bool = False, reasoning: bool = False) -> None:
    if not isinstance(value, list):
        _text(value, path, result=result)
        return
    for index, part in enumerate(value):
        field: Final = f"{path}[{index}]"
        if not isinstance(part, dict):
            _reject(field, "requires a typed content part")
        elif not reasoning and part.get("type") == "input_image":
            image = part.get("image_url")
            if not isinstance(image, str) or not image.startswith("data:image/"):
                _reject(f"{field}.image_url", "requires an embedded image")
        elif part.get("type") in (
            ("summary_text", "reasoning_text", "output_text") if reasoning else ("input_text", "output_text", "text")
        ):
            _text(part.get("text"), f"{field}.text", result=result)
        else:
            _reject(field, "has an unsupported content part")


def _has_text(content: object) -> bool:
    return (isinstance(content, str) and bool(content)) or (
        isinstance(content, list) and any(isinstance(part, dict) and part.get("text") for part in content)
    )


def _call_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= 256
        and value.isascii()
        and value.isprintable()
        and " " not in value
    )


class StreamedCalls:
    """Chat Completions splits every field by index. Responses needs a final name and ID at item creation."""

    def __init__(self) -> None:
        self._parts: defaultdict[int, tuple[StringIO, StringIO, StringIO]] = defaultdict(
            lambda: (StringIO(), StringIO(), StringIO())
        )

    def __bool__(self) -> bool:
        return bool(self._parts)

    def add(self, tool: Mapping[str, object]) -> None:
        index: Final = tool.get("index")
        if type(index) is not int or not 0 <= index < 128:
            raise InvalidCompletion("Chat Completions assistant.delta.tool_calls has an invalid index.")
        function: Final = tool.get("function")
        if tool.get("type") not in (None, "function") or function is not None and not isinstance(function, dict):
            raise InvalidCompletion("Chat Completions assistant.delta.tool_calls has an invalid function.")
        fields: Final = (tool.get("id"), (function or {}).get("name"), (function or {}).get("arguments"))
        for target, part in zip(self._parts[index], fields, strict=True):
            if isinstance(part, str):
                target.write(part)
            elif part is not None:
                raise InvalidCompletion("Chat Completions assistant.delta.tool_calls requires text fragments.")

    def deltas(self) -> Iterator[dict[str, object]]:
        if sorted(self._parts) != list(range(len(self._parts))):
            raise InvalidCompletion("Chat Completions assistant.delta.tool_calls skipped a call index.")
        seen: Final[set[str]] = set()
        for index in range(len(self._parts)):
            identifier, operation, arguments = self._parts[index]
            call_id: Final = identifier.getvalue()
            name: Final = operation.getvalue()
            if not _call_id(call_id) or call_id in seen or not FUNCTION.fullmatch(name):
                raise InvalidCompletion("Chat Completions function_call has an invalid name or duplicate call ID.")
            seen.add(call_id)
            arguments.seek(0)
            yield {
                "index": index,
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": arguments.read(2048)},
            }
            while part := arguments.read(2048):
                yield {"index": index, "function": {"arguments": part}}


def _reasoning_for_translation(item: dict, path: str) -> dict:
    # LiteLLM prefers content to summary. Keep both when a saved item contains both fields.
    texts: list[str] = []
    for key in ("summary", "content"):
        parts = item.get(key)
        if parts is not None:
            _parts(parts, f"{path}.{key}", reasoning=True)
            texts.extend([parts] if isinstance(parts, str) else [part["text"] for part in parts])
    if not any(text.strip() for text in texts):
        _reject(path, "has no reasoning text")
    return {**item, "summary": [], "content": "\n".join(texts)}


def checked_input(history: str | list) -> str | list:
    if isinstance(history, str):
        _text(history, "input")
        return history
    if len(history) > 4096:
        raise InvalidRequest("Supply up to 4096 Responses input items.")
    projected = list(history)
    pending: Final[dict[str, str]] = {}
    for index, item in enumerate(history):
        if not isinstance(item, dict):
            _reject(f"input[{index}]", "requires a Responses item")
        kind = item.get("type", "message")
        if kind not in ("message", "reasoning", *CALLS, *RESULTS):
            _reject(f"input[{index}].type", "is unsupported")
        path = f"input[{index}].{kind}"
        if item.get("status") not in (None, "completed"):
            _reject(f"{path}.status", "is unfinished")
        if kind == "message":
            if pending and item.get("role") != "user":
                _reject(path, "precedes an outstanding tool result")
            if item.get("role") not in ("system", "developer", "user", "assistant"):
                _reject(f"{path}.role", "is unsupported")
            _parts(item.get("content"), f"{path}.content")
            if item["role"] == "assistant" and not _has_text(item["content"]):
                _reject(f"{path}.content", "is an empty assistant message")
        elif kind == "function_call_output" and "call_id" not in item and item.get("namespace") == "agent":
            # Codex carries untrusted additional context (including /goal) as a
            # named, unpaired output. Use its user-message fallback for chat.
            name = item.get("name")
            if not isinstance(name, str) or not FUNCTION.fullmatch(name):
                _reject(f"{path}.name", "requires a valid agent context name")
            value = item.get("output")
            _text(value, f"{path}.output")
            if not value.strip():
                _reject(f"{path}.output", "requires non-empty agent context")
            projected[index] = {
                "type": "message",
                "role": "user",
                "content": f"<external_{name}>{value}</external_{name}>",
            }
        elif kind == "reasoning":
            if item.get("encrypted_content"):
                _reject(f"{path}.encrypted_content", "cannot be serialized to Chat Completions")
            projected[index] = _reasoning_for_translation(item, path)
        else:
            call_id = item.get("call_id")
            if not _call_id(call_id):
                _reject(f"{path}.call_id", "requires a valid call ID")
            if kind in CALLS:
                if call_id in pending:
                    _reject(f"{path}.call_id", "duplicates a pending call")
                if not isinstance(item.get("name"), str) or not FUNCTION.fullmatch(item["name"]):
                    _reject(f"{path}.name", "requires a valid function name")
                argument = "arguments" if kind == "function_call" else "input"
                _text(item.get(argument), f"{path}.{argument}")
                pending[call_id] = path
            else:
                if call_id not in pending:
                    _reject(f"{path}.call_id", "does not match a pending call")
                _parts(item.get("output"), f"{path}.output", result=True)
                del pending[call_id]
    if pending:
        _reject(f"{next(iter(pending.values()))}.call_id", "is missing its tool result")
    return projected


def check_projection(messages: list) -> None:
    for index, message in enumerate(messages):
        if message["role"] == "assistant" and not (
            _has_text(message.get("content")) or message.get("tool_calls") or message.get("reasoning_content")
        ):
            raise InvalidRequest(f"Chat Completions messages[{index}].assistant has no text, reasoning or tool calls.")


def check_provider_fields(message: dict, *, delta: bool = False) -> None:
    path = "assistant.delta" if delta else "assistant"
    for key in ("content", "reasoning_content"):
        value = message.get(key)
        if value is not None and (not isinstance(value, str) or "\x00" in value):
            raise InvalidCompletion(f"Chat Completions {path}.{key} requires text without zero bytes or null.")
    tools = message.get("tool_calls")
    if tools is not None:
        if not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools):
            raise InvalidCompletion(f"Chat Completions {path}.tool_calls requires an array of calls.")
        for tool in tools:
            function = tool.get("function")
            if function is not None and not isinstance(function, dict):
                raise InvalidCompletion(f"Chat Completions {path}.tool_calls has an invalid function.")


def checked_answer(answer: dict) -> dict:
    """Validate the provider envelope before LiteLLM converts it into typed items."""
    choices = answer.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise InvalidCompletion("Chat Completions requires one assistant choice.")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise InvalidCompletion("Chat Completions choice is missing its assistant message.")
    check_provider_fields(message)
    content = message.get("content")
    if not content and choice.get("finish_reason") != "length":
        if not (message.get("tool_calls") or message.get("reasoning_content")):
            raise InvalidCompletion("Chat Completions assistant has no text, reasoning or tool calls.")
        if content == "":
            # Do not turn an empty string alongside a tool or reasoning into a separate message.
            return {**answer, "choices": [{**choice, "message": {**message, "content": None}}]}
    return answer


def _completed_call(item: dict, seen: set[str]) -> None:
    call_id = item.get("call_id")
    name = item.get("name")
    if not _call_id(call_id) or call_id in seen or not isinstance(name, str) or not FUNCTION.fullmatch(name):
        raise InvalidCompletion("Chat Completions function_call has an invalid name or duplicate call ID.")
    seen.add(call_id)
    try:
        args = json.loads(item["arguments"])
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise InvalidCompletion("Chat Completions function_call.arguments is incomplete or invalid JSON.") from exc
    if not isinstance(args, dict):
        raise InvalidCompletion("Chat Completions function_call.arguments must be a JSON object.")


def checked_response(response: dict, finish: str) -> dict:
    if finish not in ("stop", "tool_calls", "length"):
        raise InvalidCompletion("Chat Completions stream is missing a supported finish reason.")
    incomplete = finish == "length"
    items: Final[list[dict]] = []
    calls: Final[set[str]] = set()
    for raw in response["output"]:
        item = dict(raw)
        kind = item.get("type")
        if kind == "reasoning" and "summary" not in item:
            summary = [{"type": "summary_text", "text": block["text"]} for block in item.pop("content", [])]
            item.pop("role", None)
            item["summary"] = summary
        if incomplete:
            item["status"] = "incomplete"
        elif kind == "function_call":
            _completed_call(item, calls)
        elif kind in ("message", "reasoning"):
            parts = item.get("summary" if kind == "reasoning" else "content")
            if not isinstance(parts, list) or not any(p.get("text") for p in parts):
                raise InvalidCompletion(f"Chat Completions {kind} has no text.")
        else:
            raise InvalidCompletion("Chat Completions returned an unsupported output item.")
        items.append(item)
    if not incomplete and (not items or finish == "tool_calls" and not calls):
        raise InvalidCompletion("Chat Completions is missing a completed output item.")
    return {**response, "output": items}


def committed_events(staged: list[dict], response: dict) -> list[dict]:
    items: Final = response["output"]
    finished: Final = [event for event in staged if event["type"] == "response.output_item.done"]
    if sorted(event["output_index"] for event in finished) != list(range(len(items))):
        raise InvalidCompletion("Chat Completions output items are incomplete.")
    for event in finished:
        item = items[event["output_index"]]
        if event["item"]["id"] != item["id"] or event["item"]["type"] != item["type"]:
            raise InvalidCompletion("Chat Completions output item identity changed.")
    return [
        {**event, "item": items[event["output_index"]]} if event["type"] == "response.output_item.done" else event
        for event in sorted(staged, key=lambda part: part["output_index"])
    ]

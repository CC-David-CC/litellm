"""Constrained Responses output on the metered WebOS function transport."""

import json
import re
from dataclasses import dataclass
from typing import Final

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from litellm.types.utils import ModelResponseStream

RESULT: Final = "structured_response"
NAME: Final = re.compile(r"[A-Za-z0-9_-]{1,64}")
INVALID: Final = "Unsupported output schema. Use a closed object with required, typed fields."
NOT_JSON: Final = "The model did not return a complete answer in the requested format."
TITLE_SCHEMA: Final = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 1, "maxLength": 36}},
    "required": ["title"],
    "additionalProperties": False,
}

RECAP_SCHEMA: Final = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "minLength": 1, "maxLength": 700},
        "next_action": {"type": ["string", "null"], "maxLength": 200},
    },
    "required": ["summary", "next_action"],
    "additionalProperties": False,
}


def _check_schema(node: object, depth: int = 0) -> None:
    if depth > 5 or not isinstance(node, dict):
        raise ValueError(INVALID)
    kind = node.get("type")
    keys = node.keys() - {"type", "description", "title"}
    if depth == 0 and kind != "object":
        raise ValueError(INVALID)
    if kind == "object":
        fields = node.get("properties")
        if (
            keys != {"properties", "required", "additionalProperties"}
            or node["additionalProperties"] is not False
            or not isinstance(fields, dict)
            or not 1 <= len(fields) <= 64
            or not isinstance(node["required"], list)
            or set(node["required"]) != fields.keys()
        ):
            raise ValueError(INVALID)
        for key, field in fields.items():
            if not NAME.fullmatch(key):
                raise ValueError(INVALID)
            _check_schema(field, depth + 1)
    elif kind == "array" and keys <= {"items", "minItems", "maxItems"}:
        _check_schema(node.get("items"), depth + 1)
    elif not (
        (kind == "string" and keys <= {"enum", "minLength", "maxLength"})
        or (kind == ["string", "null"] and keys <= {"minLength", "maxLength"})
        or (kind in ("integer", "number") and keys <= {"enum", "minimum", "maximum"})
        or (kind == "boolean" and not keys)
    ):
        raise ValueError(INVALID)
    if "enum" in node and (
        not isinstance(node["enum"], list)
        or not 1 <= len(node["enum"]) <= 128
        or any(type(value) not in (str, int, float) for value in node["enum"])
    ):
        raise ValueError(INVALID)


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError(NOT_JSON)
    return result


@dataclass(frozen=True)
class StructuredOutput:
    validator: Draft202012Validator
    client_names: frozenset[str]
    codex_title: bool
    codex_metadata: bool

    def decode(self, result: dict[str, object]) -> dict[str, object]:
        choices = result.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            raise ValueError(NOT_JSON)
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError(NOT_JSON)
        calls = message.get("tool_calls")
        if choice.get("finish_reason") != "tool_calls" or not isinstance(calls, list) or len(calls) != 1:
            raise ValueError(NOT_JSON)
        call = calls[0]
        fn = call.get("function") if isinstance(call, dict) else None
        if not isinstance(fn, dict) or call.get("type") != "function" or not isinstance(fn.get("arguments"), str):
            raise ValueError(NOT_JSON)
        if fn.get("name") in self.client_names:
            if message.get("content") == "":
                return {**result, "choices": [{**choice, "message": {**message, "content": None}}]}
            return result
        args = fn["arguments"]
        if fn.get("name") != RESULT or len(args) > 262144:
            raise ValueError(NOT_JSON)
        value = json.loads(args, object_pairs_hook=_unique)
        if self.codex_title and isinstance(value, dict) and isinstance(value.get("title"), str):
            # Match the TUI's parse_thread_title, including its limit in Unicode characters.
            title = value["title"].strip().strip("\"'`“”‘’")
            value = {**value, "title": " ".join(title.split()).rstrip(".?!").rstrip()[:36]}
        if not self.validator.is_valid(value):
            raise ValueError(NOT_JSON)
        content = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        content.encode("utf-8")
        answer = {key: field for key, field in message.items() if key != "tool_calls"}
        return {
            **result,
            "choices": [{**choice, "finish_reason": "stop", "message": {**answer, "content": content}}],
        }


def configure(chat: dict[str, object]) -> StructuredOutput | None:
    fmt = chat.get("response_format")
    if not isinstance(fmt, dict) or fmt.get("type") != "json_schema":
        return None
    spec = fmt.get("json_schema")
    if (
        not isinstance(spec, dict)
        or not isinstance(spec.get("name"), str)
        or not NAME.fullmatch(spec["name"])
        or type(spec.get("strict", True)) is not bool
        or chat.get("tool_choice", "auto") not in ("auto", "none")
    ):
        raise ValueError(INVALID)
    schema = spec.get("schema")
    if len(json.dumps(schema, allow_nan=False)) > 16384:
        raise ValueError(INVALID)
    _check_schema(schema)
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError(INVALID) from exc
    tools = chat.get("tools", []) if chat.get("tool_choice") != "none" else []
    if not isinstance(tools, list) or len(tools) >= 128:
        raise ValueError(INVALID)
    clients = frozenset(tool["function"]["name"] for tool in tools)
    if RESULT in clients:
        raise ValueError("Use a different function name for structured responses.")
    native = spec["name"] == "codex_output_schema" and spec.get("strict") is True
    codex_title = native and schema == TITLE_SCHEMA
    fn = {
        "name": RESULT,
        "description": (
            "Give a short task title in two or three words. Keep it under 36 characters."
            if codex_title
            else "Return your final answer using exactly this JSON schema."
        ),
        "parameters": schema,
        "strict": True,
    }
    # A single metered completion is buffered until the result is valid, even for SSE callers.
    del chat["response_format"]
    chat.pop("stream_options", None)
    chat.update(
        tools=[*tools, {"type": "function", "function": fn}],
        tool_choice="required" if tools else {"type": "function", "function": {"name": RESULT}},
        parallel_tool_calls=False,
        stream=False,
    )
    metadata = codex_title or (native and schema == RECAP_SCHEMA)
    return StructuredOutput(Draft202012Validator(schema), clients, codex_title, metadata)


def completed_chunks(result: dict[str, object]) -> tuple[ModelResponseStream, ModelResponseStream]:
    choices = result["choices"]
    if not isinstance(choices, list):
        raise TypeError(NOT_JSON)
    choice = choices[0]
    message = choice["message"]
    base = {key: result[key] for key in ("id", "created", "model")}
    if "tool_calls" in message:
        message = {**message, "tool_calls": [{"index": 0, **message["tool_calls"][0]}]}
    return (
        ModelResponseStream(**base, choices=[{"index": 0, "delta": message, "finish_reason": None}]),
        ModelResponseStream(
            **base,
            choices=[{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
            usage=result.get("usage"),
        ),
    )

"""Tool calls in model output: `<tool_call>` blocks with a JSON (Hermes, Qwen2.5/3) or XML (Qwen3-Coder, Qwen3.5) body."""

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"

# A function block must be closed, so a call cut off by max_tokens is never mistaken for a complete one.
_FUNCTION = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
_PARAMETER = re.compile(
    r"<parameter=([^>]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.DOTALL
)


@dataclass
class ParsedToolCall:
    name: str
    arguments: str  # JSON-encoded, as the OpenAI API expects
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:24]}")

    def to_openai(self, index: int | None = None) -> dict[str, Any]:
        call = {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }
        return call if index is None else {"index": index, **call}


def _prefix_overlap(text: str, tag: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of `tag`."""
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


def _schema_type(tools: list[dict[str, Any]], name: str, param: str) -> Any:
    for tool in tools:
        function = tool["function"]
        if function["name"] == name:
            properties = (function.get("parameters") or {}).get("properties", {})
            return properties.get(param, {}).get("type")
    return None


def _coerce(value: str, schema_type: Any) -> Any:
    # XML parameter values are bare text; decode them as JSON unless the schema says string.
    if schema_type == "string" or (
        isinstance(schema_type, list) and "string" in schema_type
    ):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_tool_call(body: str, tools: list[dict[str, Any]]) -> ParsedToolCall | None:
    body = body.strip()

    if function := _FUNCTION.search(body):
        name = function.group(1).strip()
        arguments = {
            key.strip(): _coerce(value.strip(), _schema_type(tools, name, key.strip()))
            for key, value in _PARAMETER.findall(function.group(2))
        }
        return ParsedToolCall(name, json.dumps(arguments))

    try:
        data = json.loads(body)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("name"), str):
        return None

    arguments = data.get("arguments", data.get("parameters", {}))
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    return ParsedToolCall(data["name"], json.dumps(arguments))


class ToolCallSplitter:
    """Split a stream of text deltas into answer text and parsed tool calls.

    Matching runs on a buffer, so a `<tool_call>` tag split across deltas is still found.
    Whitespace that only separates tool calls is dropped, so it doesn't show up as content.
    """

    def __init__(self, tools: list[dict[str, Any]]):
        self.tools = tools
        self.pending = ""
        self.in_call = False
        self.blank = ""
        self.calls = 0

    def feed(self, delta: str) -> Iterator[str | ParsedToolCall]:
        self.pending += delta

        while True:
            if self.in_call:
                end = self.pending.find(TOOL_CLOSE)
                if end == -1:
                    return
                body = self.pending[:end]
                self.pending = self.pending[end + len(TOOL_CLOSE) :]
                self.in_call = False
                yield from self._call(body, TOOL_CLOSE)
                continue

            start = self.pending.find(TOOL_OPEN)
            if start == -1:
                # Hold back a tail that could be the start of `<tool_call>`.
                cut = len(self.pending) - _prefix_overlap(self.pending, TOOL_OPEN)
                text, self.pending = self.pending[:cut], self.pending[cut:]
                yield from self._text(text)
                return

            text = self.pending[:start]
            self.pending = self.pending[start + len(TOOL_OPEN) :]
            self.in_call = True
            yield from self._text(text)

    def close(self) -> Iterator[str | ParsedToolCall]:
        if self.in_call:
            # Some models stop on EOS without writing `</tool_call>`.
            self.in_call = False
            yield from self._call(self.pending, "")
        else:
            yield from self._text(self.pending)
        self.pending = ""

        if self.blank and not self.calls:
            yield self.blank
        self.blank = ""

    def _text(self, text: str) -> Iterator[str]:
        if not text:
            return
        if not text.strip():
            self.blank += text
            return
        yield self.blank + text
        self.blank = ""

    def _call(self, body: str, closing: str) -> Iterator[str | ParsedToolCall]:
        call = parse_tool_call(body, self.tools)
        if call is None:
            # Unparseable: return it as text rather than lose what the model wrote.
            yield from self._text(f"{TOOL_OPEN}{body}{closing}")
            return
        self.blank = ""
        self.calls += 1
        yield call


def split_tool_calls(
    text: str, tools: list[dict[str, Any]]
) -> tuple[str, list[ParsedToolCall]]:
    splitter = ToolCallSplitter(tools)
    items = [*splitter.feed(text), *splitter.close()]
    content = "".join(item for item in items if isinstance(item, str))
    return content, [item for item in items if isinstance(item, ParsedToolCall)]

"""Tool calls in model output: JSON/XML blocks (Qwen, Hermes) and native Gemma 4 calls."""

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

TOOL_OPEN = "<tool_call>"
TOOL_CLOSE = "</tool_call>"
_ATEM_OPEN = "atem:function_calls"
_ATEM_CLOSE = "</atem:function_calls>"
_TOOL_TAGS = {
    TOOL_OPEN: TOOL_CLOSE,
    "<|tool_call>": "<tool_call|>",
    f"<{_ATEM_OPEN}>": _ATEM_CLOSE,
    _ATEM_OPEN: _ATEM_CLOSE,
}
_TOOL_START = re.compile(
    "|".join(
        rf"(?<!<){re.escape(tag)}" if tag == _ATEM_OPEN else re.escape(tag)
        for tag in _TOOL_TAGS
    )
)

# A function block must be closed, so a call cut off by max_tokens is never mistaken for a complete one.
_FUNCTION = re.compile(r"<function=([^>]+)>(.*?)</function>", re.DOTALL)
_PARAMETER = re.compile(
    r"<parameter=([^>]+)>(.*?)(?:</parameter>|(?=<parameter=)|\Z)", re.DOTALL
)
_ATEM_INVOKE = re.compile(
    r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)</atem:invoke>', re.DOTALL
)
_ATEM_PARAMETER = re.compile(
    r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)</atem:parameter>', re.DOTALL
)
_GEMMA_CALL = re.compile(r"call:\s*([\w.-]+)\s*(\{.*\})", re.DOTALL)
_GEMMA_STRING = '<|"|>'
_GEMMA_BOUNDARY = re.compile(r'<\|"\|>|<tool_call\|>')
_GEMMA_TOKEN = re.compile(
    r'\s+|(?P<string><\|"\|>.*?<\|"\|>)'
    r"""|(?P<quoted>"(?:\\.|[^"\\])*"|'[^']*')"""
    r"""|(?P<bare>[^{}\[\]:,\s"'<>|]+)|[{}\[\]:,]""",
    re.DOTALL,
)
_JSON_SCALAR = re.compile(
    r"true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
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


def _gemma_arguments(body: str) -> dict[str, Any]:
    # Normalize bare keys and sentinel-quoted strings, leaving structure validation to JSON.
    tokens = []
    position = 0
    while position < len(body):
        token = _GEMMA_TOKEN.match(body, position)
        if token is None:
            raise ValueError("Invalid Gemma tool arguments")
        position = token.end()
        value = token.group()
        is_key = body[position:].lstrip().startswith(":")
        if token.lastgroup == "string":
            # Gemma strings are literal: JSON quotes and backslashes are not escapes here.
            value = json.dumps(value[len(_GEMMA_STRING) : -len(_GEMMA_STRING)])
        elif token.lastgroup == "quoted":
            if not is_key:
                raise ValueError("Expected a Gemma string delimiter")
            value = json.dumps(value[1:-1]) if value.startswith("'") else value
        elif token.lastgroup == "bare":
            if is_key:
                value = json.dumps(value)
            elif not _JSON_SCALAR.fullmatch(value):
                raise ValueError("Invalid Gemma scalar")
        tokens.append(value)
    return json.loads("".join(tokens))


def parse_tool_call(body: str, tools: list[dict[str, Any]]) -> ParsedToolCall | None:
    body = body.strip()

    if gemma := _GEMMA_CALL.fullmatch(body):
        try:
            arguments = _gemma_arguments(gemma.group(2))
        except (ValueError, RecursionError):
            return None
        return ParsedToolCall(gemma.group(1), json.dumps(arguments))

    if function := _FUNCTION.search(body):
        name = function.group(1).strip()
        arguments = {
            key.strip(): _coerce(value.strip(), _schema_type(tools, name, key.strip()))
            for key, value in _PARAMETER.findall(function.group(2))
        }
        # Qwen4 sometimes puts the entire object in one XML parameter named arguments.
        wrapped = arguments.get("arguments")
        if set(arguments) == {"arguments"} and isinstance(wrapped, dict):
            for tool in tools:
                function = tool["function"]
                if function["name"] != name:
                    continue
                properties = (function.get("parameters") or {}).get("properties", {})
                if (
                    "arguments" not in properties
                    and wrapped.keys() <= properties.keys()
                ):
                    arguments = wrapped
                break
        return ParsedToolCall(name, json.dumps(arguments))

    if body.startswith(_ATEM_OPEN):
        return None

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

    Matching runs on a buffer, so a tool-call tag split across deltas is still found.
    Whitespace that only separates tool calls is dropped, so it doesn't show up as content.
    """

    def __init__(self, tools: list[dict[str, Any]]):
        self.tools = tools
        self.pending = ""
        self.in_call = False
        self.opening = TOOL_OPEN
        self.closing = TOOL_CLOSE
        self.blank = ""
        self.calls = 0

    def feed(self, delta: str) -> Iterator[str | ParsedToolCall]:
        self.pending += delta

        while True:
            if self.in_call:
                end = self._call_end()
                if end == -1:
                    return
                body = self.pending[:end]
                self.pending = self.pending[end + len(self.closing) :]
                self.in_call = False
                if self.closing == _ATEM_CLOSE:
                    yield from self._atem_calls(body)
                else:
                    yield from self._call(body, self.closing)
                continue

            start = _TOOL_START.search(self.pending)
            if start is None:
                # Hold back a tail that could be the start of a tool-call tag.
                cut = len(self.pending) - max(
                    _prefix_overlap(self.pending, tag) for tag in _TOOL_TAGS
                )
                text, self.pending = self.pending[:cut], self.pending[cut:]
                yield from self._text(text)
                return

            text = self.pending[: start.start()]
            self.opening = start.group()
            self.closing = _TOOL_TAGS[self.opening]
            self.pending = self.pending[start.end() :]
            self.in_call = True
            yield from self._text(text)

    def _call_end(self) -> int:
        if self.closing in (TOOL_CLOSE, _ATEM_CLOSE):
            return self.pending.find(self.closing)
        in_string = False
        for boundary in _GEMMA_BOUNDARY.finditer(self.pending):
            if boundary.group() == _GEMMA_STRING:
                in_string = not in_string
            elif not in_string:
                return boundary.start()
        return -1

    def close(self) -> Iterator[str | ParsedToolCall]:
        if self.in_call:
            if self.closing == _ATEM_CLOSE:
                yield from self._text(f"{self.opening}{self.pending}")
                self.in_call = False
                self.pending = ""
                return
            # Some models stop on EOS without writing the closing tag.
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
            yield from self._text(f"{self.opening}{body}{closing}")
            return
        self.blank = ""
        self.calls += 1
        yield call

    def _atem_calls(self, body: str) -> Iterator[str | ParsedToolCall]:
        position = 0
        calls = []
        for invoke in _ATEM_INVOKE.finditer(body):
            if body[position : invoke.start()].strip():
                calls = []
                break
            name, parameters = invoke.groups()
            arguments = {
                key: _coerce(value.strip(), _schema_type(self.tools, name, key))
                for key, value in _ATEM_PARAMETER.findall(parameters)
            }
            if len(_ATEM_PARAMETER.findall(parameters)) != len(
                re.findall(r"<atem:parameter\b", parameters)
            ):
                calls = []
                break
            calls.append(ParsedToolCall(name, json.dumps(arguments)))
            position = invoke.end()
        if not calls or body[position:].strip():
            yield from self._text(f"{self.opening}{body}{self.closing}")
            return
        self.blank = ""
        self.calls += len(calls)
        yield from calls


def split_tool_calls(
    text: str, tools: list[dict[str, Any]]
) -> tuple[str, list[ParsedToolCall]]:
    splitter = ToolCallSplitter(tools)
    items = [*splitter.feed(text), *splitter.close()]
    content = "".join(item for item in items if isinstance(item, str))
    return content, [item for item in items if isinstance(item, ParsedToolCall)]

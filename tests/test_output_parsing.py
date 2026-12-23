import asyncio
import json

import pytest

from malax.tool_calls import ParsedToolCall, ToolCallSplitter, split_tool_calls
from malax.vlm_runner import Delta, ThinkSplitter, starts_in_reasoning
from malax.server import (
    ChatCompletionsRequest,
    GenerationStats,
    chat_completion_object,
    stream_chat_chunks,
)


SEARCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_tools",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
            },
        },
    }
]

MUSE_OUTPUT = (
    "to=self<|message|>Check the todo list for today.\n\n"
    "123456789\n"
    "* I need to find the tools to check the todo list.\n"
    '* Keywords: "todo", "tasks", "list", "today".\n'
    "<|eom|><|start|>assistant to=commentary<|message|>"
    "Let me check, Monsieur. One moment.<|eom|>"
    "<|start|>assistant to=search_tools<|message|>"
    'atem:function_calls <atem:invoke name="search_tools"> '
    '<atem:parameter name="query">todo list tasks today</atem:parameter> '
    "</atem:invoke> </atem:function_calls>"
    "<|eom|>"
)


def parse_muse_output(chunks):
    splitter = ThinkSplitter(False, prompt="<|start|>assistant")
    deltas = [delta for chunk in chunks for delta in splitter.feed(chunk)]
    deltas.extend(splitter.close())

    tools = ToolCallSplitter(SEARCH_TOOLS)
    items = [
        item
        for delta in deltas
        if not delta.reasoning
        for item in tools.feed(delta.text)
    ]
    items.extend(tools.close())
    reasoning = "".join(delta.text for delta in deltas if delta.reasoning)
    content = "".join(item for item in items if isinstance(item, str))
    calls = [item for item in items if isinstance(item, ParsedToolCall)]
    return reasoning, content, calls


@pytest.mark.parametrize("chunks", [[MUSE_OUTPUT], list(MUSE_OUTPUT)])
def test_muse_message_channels_and_atem_tool_call(chunks):
    reasoning, content, calls = parse_muse_output(chunks)

    assert "Check the todo list" in reasoning
    assert "I need to find the tools" in reasoning
    assert "Let me check, Monsieur" in content
    assert "<|" not in content
    assert "atem:" not in content
    [call] = calls
    assert call.name == "search_tools"
    assert json.loads(call.arguments) == {"query": "todo list tasks today"}


def test_muse_output_becomes_streamed_reasoning_content_and_tool_call():
    splitter = ThinkSplitter(False, prompt="<|start|>assistant")
    deltas = [delta for char in MUSE_OUTPUT for delta in splitter.feed(char)]
    deltas.extend(splitter.close())

    async def generated():
        for delta in deltas:
            yield delta

    request = ChatCompletionsRequest(
        model="kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        messages=[{"role": "user", "content": "Check the todo list for today."}],
        tools=SEARCH_TOOLS,
    )
    events = asyncio.run(
        collect_events(
            stream_chat_chunks(
                chunks=generated(),
                stats=GenerationStats(),
                request=request,
                completion_id="chatcmpl-test",
                tools=SEARCH_TOOLS,
            )
        )
    )

    payloads = [
        json.loads(event[6:]) for event in events if event.startswith("data: {")
    ]
    reasoning = "".join(
        payload["choices"][0]["delta"].get("reasoning_content", "")
        for payload in payloads
        if payload["choices"]
    )
    content = "".join(
        payload["choices"][0]["delta"].get("content", "")
        for payload in payloads
        if payload["choices"]
    )
    calls = [
        call
        for payload in payloads
        if payload["choices"]
        for call in payload["choices"][0]["delta"].get("tool_calls", [])
    ]

    assert "I need to find the tools" in reasoning
    assert "Let me check, Monsieur" in content
    assert "atem:" not in content
    [call] = calls
    assert call["function"]["name"] == "search_tools"
    assert json.loads(call["function"]["arguments"]) == {
        "query": "todo list tasks today"
    }
    assert payloads[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_muse_output_becomes_batch_reasoning_content_and_tool_call():
    reasoning, content, calls = parse_muse_output([MUSE_OUTPUT])
    request = ChatCompletionsRequest(
        model="kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit",
        messages=[{"role": "user", "content": "Check the todo list for today."}],
        tools=SEARCH_TOOLS,
    )

    response = chat_completion_object(
        request=request,
        completion_id="chatcmpl-test",
        text=content,
        stats=GenerationStats(),
        tool_calls=calls,
        reasoning=reasoning,
    )
    message = response["choices"][0]["message"]

    assert "I need to find the tools" in message["reasoning_content"]
    assert "Let me check, Monsieur" in message["content"]
    [call] = message["tool_calls"]
    assert call["function"]["name"] == "search_tools"
    assert json.loads(call["function"]["arguments"]) == {
        "query": "todo list tasks today"
    }
    assert response["choices"][0]["finish_reason"] == "tool_calls"


async def collect_events(events):
    return [event async for event in events]


def test_muse_start_header_can_be_split_after_prompt_suffix():
    splitter = ThinkSplitter(False, prompt="<|start|>assistant")
    deltas = [
        *splitter.feed("to=self<|mes"),
        *splitter.feed("sage|>hidden<|eom|>"),
        *splitter.close(),
    ]

    assert [(delta.text, delta.reasoning) for delta in deltas] == [("hidden", True)]


def test_tool_markup_inside_muse_reasoning_is_not_parsed_as_a_call():
    reasoning, content, calls = parse_muse_output(
        [
            'to=self<|message|>Use <atem:invoke name="search_tools">'
            '<atem:parameter name="query">later</atem:parameter>'
            "</atem:invoke> as an example.<|eom|>"
        ]
    )

    assert "<atem:invoke" in reasoning
    assert content == ""
    assert not calls


def test_atem_calls_parse_across_chunk_boundaries():
    text = (
        'atem:function_calls <atem:invoke name="search_tools"> '
        '<atem:parameter name="query">today</atem:parameter> </atem:invoke> '
        "</atem:function_calls>"
    )
    splitter = ToolCallSplitter(SEARCH_TOOLS)
    items = [item for char in text for item in splitter.feed(char)]
    items.extend(splitter.close())

    [call] = [item for item in items if isinstance(item, ParsedToolCall)]
    assert call.name == "search_tools"
    assert json.loads(call.arguments) == {"query": "today"}
    assert not any(isinstance(item, str) for item in items)


def test_atem_multiple_invokes_and_typed_parameters():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                },
            },
        },
        *SEARCH_TOOLS,
    ]
    text = (
        "atem:function_calls "
        '<atem:invoke name="lookup"><atem:parameter name="count">3</atem:parameter>'
        "</atem:invoke> "
        '<atem:invoke name="search_tools"><atem:parameter name="query">today</atem:parameter>'
        "</atem:invoke> </atem:function_calls>"
    )

    content, calls = split_tool_calls(text, tools)

    assert content == ""
    assert [call.name for call in calls] == ["lookup", "search_tools"]
    assert json.loads(calls[0].arguments) == {"count": 3}
    assert json.loads(calls[1].arguments) == {"query": "today"}


def test_truncated_atem_invoke_is_not_executed():
    content, calls = split_tool_calls(
        'atem:function_calls <atem:invoke name="search_tools">'
        '<atem:parameter name="query">today</atem:parameter>',
        SEARCH_TOOLS,
    )

    assert not calls
    assert "<atem:invoke" in content


def test_existing_think_json_tool_call_and_plain_text_formats_remain_supported():
    think = ThinkSplitter(False)
    deltas = [
        *think.feed("answer <think>private"),
        *think.feed(" thought</think>!"),
        *think.close(),
    ]
    assert "".join(delta.text for delta in deltas if delta.reasoning) == (
        "private thought"
    )
    assert "".join(delta.text for delta in deltas if not delta.reasoning) == (
        "answer !"
    )

    content, calls = split_tool_calls(
        'before <tool_call>{"name":"search_tools","arguments":{"query":"today"}}'
        "</tool_call> after",
        SEARCH_TOOLS,
    )
    assert content == "before  after"
    assert [call.name for call in calls] == ["search_tools"]
    assert starts_in_reasoning("prompt<think>")


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call><function=search_tools><parameter=query>today</parameter>"
        "</function></tool_call>",
        '<|tool_call>call: search_tools {query: <|"|>today<|"|>}<tool_call|>',
    ],
)
def test_existing_xml_and_gemma_tool_call_formats_remain_supported(text):
    content, calls = split_tool_calls(text, SEARCH_TOOLS)

    assert content == ""
    [call] = calls
    assert call.name == "search_tools"
    assert json.loads(call.arguments) == {"query": "today"}


WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
MUSE_WEATHER_OUTPUT = (
    "I'll check the current weather in Paris for you.<atem:function_calls>\n"
    '<atem:invoke name="get_weather">\n'
    '<atem:parameter name="city">Paris</atem:parameter>\n'
    "</atem:invoke>\n</atem:function_calls>"
)
QWEN4_WEATHER_OUTPUT = (
    "<tool_call>\n<function=get_weather>\n<parameter=arguments>\n"
    '{"city": "Paris"}\n</parameter>\n</function>\n</tool_call>'
)


@pytest.mark.parametrize(
    "text, expected_content",
    [
        (MUSE_WEATHER_OUTPUT, "I'll check the current weather in Paris for you."),
        (QWEN4_WEATHER_OUTPUT, ""),
    ],
    ids=["muse-bracketed-atem", "qwen4-xml-arguments"],
)
def test_live_model_tool_formats_at_every_chunk_boundary(text, expected_content):
    for chunks in (
        [text],
        list(text),
        *([text[:boundary], text[boundary:]] for boundary in range(len(text) + 1)),
    ):
        splitter = ToolCallSplitter(WEATHER_TOOLS)
        items = [item for chunk in chunks for item in splitter.feed(chunk)]
        items.extend(splitter.close())

        assert (
            "".join(item for item in items if isinstance(item, str)) == expected_content
        )
        [call] = [item for item in items if isinstance(item, ParsedToolCall)]
        assert call.name == "get_weather"
        assert json.loads(call.arguments) == {"city": "Paris"}


@pytest.mark.parametrize(
    "text",
    [
        MUSE_WEATHER_OUTPUT,
        QWEN4_WEATHER_OUTPUT,
    ],
    ids=["muse-bracketed-atem", "qwen4-xml-arguments"],
)
def test_live_model_tool_formats_in_chat_stream(text):
    async def generated():
        for char in text:
            yield Delta(char)

    request = ChatCompletionsRequest(
        model="local-parser-regression",
        messages=[
            {"role": "user", "content": "What's the weather in Paris right now?"}
        ],
        tools=WEATHER_TOOLS,
    )
    events = asyncio.run(
        collect_events(
            stream_chat_chunks(
                chunks=generated(),
                stats=GenerationStats(),
                request=request,
                completion_id="chatcmpl-test",
                tools=WEATHER_TOOLS,
            )
        )
    )
    choices = [
        json.loads(event[6:])["choices"][0]
        for event in events
        if event.startswith("data: {") and json.loads(event[6:])["choices"]
    ]
    [call] = [
        call for choice in choices for call in choice["delta"].get("tool_calls", [])
    ]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}
    assert choices[-1]["finish_reason"] == "tool_calls"
    content = "".join(choice["delta"].get("content", "") for choice in choices)
    assert "atem:" not in content
    assert "<" not in content


@pytest.mark.parametrize(
    "arguments, properties, expected",
    [
        (
            {"arguments": {"city": "Paris"}},
            {"city": {"type": "string"}},
            {"city": "Paris"},
        ),
        (
            {"arguments": {"city": "Paris"}},
            {"arguments": {"type": "object"}},
            {"arguments": {"city": "Paris"}},
        ),
        ({"arguments": {"city": "Paris"}}, {}, {"arguments": {"city": "Paris"}}),
        (
            {"arguments": {"other": "Paris"}},
            {"city": {"type": "string"}},
            {"arguments": {"other": "Paris"}},
        ),
        (
            {"arguments": {"city": "Paris"}, "units": "metric"},
            {"city": {"type": "string"}},
            {"arguments": {"city": "Paris"}, "units": "metric"},
        ),
    ],
)
def test_xml_argument_wrapper_respects_tool_schema(arguments, properties, expected):
    tools = [
        {
            "type": "function",
            "function": {"name": "lookup", "parameters": {"properties": properties}},
        }
    ]
    parameters = "".join(
        f"<parameter={name}>{json.dumps(value)}</parameter>"
        for name, value in arguments.items()
    )
    content, calls = split_tool_calls(
        f"<tool_call><function=lookup>{parameters}</function></tool_call>", tools
    )

    assert content == ""
    [call] = calls
    assert json.loads(call.arguments) == expected


def test_json_argument_named_arguments_is_not_unwrapped():
    content, calls = split_tool_calls(
        '<tool_call>{"name":"get_weather","arguments":{"arguments":{"city":"Paris"}}}'
        "</tool_call>",
        WEATHER_TOOLS,
    )

    assert content == ""
    [call] = calls
    assert json.loads(call.arguments) == {"arguments": {"city": "Paris"}}


@pytest.mark.parametrize("opening", ["atem:function_calls", "<atem:function_calls>"])
@pytest.mark.parametrize("closing", ["", "</atem:function_calls>"])
def test_incomplete_atem_parameter_is_preserved_as_text(opening, closing):
    text = (
        f'{opening}<atem:invoke name="get_weather">'
        '<atem:parameter name="city">Paris</atem:invoke>'
        f"{closing}"
    )
    content, calls = split_tool_calls(text, WEATHER_TOOLS)

    assert content == text
    assert not calls

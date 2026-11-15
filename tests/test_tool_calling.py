import json

import pytest

from conftest import MODEL

pytestmark = pytest.mark.slow

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
ASK_WEATHER = [{"role": "user", "content": "What's the weather in Paris right now?"}]


def create(client, **kwargs):
    return client.chat.completions.create(model=MODEL, temperature=0, **kwargs)


def assert_weather_call(name, arguments):
    assert name == "get_weather"
    assert "paris" in json.loads(arguments)["city"].lower()


def test_calls_tool(client):
    choice = create(client, messages=ASK_WEATHER, tools=[WEATHER]).choices[0]

    assert choice.finish_reason == "tool_calls"
    [call] = choice.message.tool_calls
    assert call.id and call.type == "function"
    assert_weather_call(call.function.name, call.function.arguments)


def test_tool_markup_does_not_leak_into_content(client):
    # Whatever native syntax the model uses must be parsed out, not passed through as text.
    message = create(client, messages=ASK_WEATHER, tools=[WEATHER]).choices[0].message
    assert not message.content or "tool_call" not in message.content


def test_answers_directly_when_no_tool_is_needed(client):
    choice = create(
        client,
        messages=[
            {"role": "user", "content": "What is 2 + 2? Reply with just the number."}
        ],
        tools=[WEATHER],
    ).choices[0]

    assert choice.finish_reason == "stop"
    assert not choice.message.tool_calls
    assert "4" in choice.message.content


def test_tool_choice_none_suppresses_calls(client):
    choice = create(
        client, messages=ASK_WEATHER, tools=[WEATHER], tool_choice="none"
    ).choices[0]

    assert choice.finish_reason == "stop"
    assert not choice.message.tool_calls


def test_uses_tool_result(client):
    # History is spelled out, so this checks prompt rendering independently of call parsing.
    history = [
        *ASK_WEATHER,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 31°C"},
    ]
    choice = create(client, messages=history, tools=[WEATHER]).choices[0]

    assert choice.finish_reason == "stop"
    assert "31" in choice.message.content


def test_stream_tool_call(client):
    calls: dict[int, dict[str, str]] = {}
    content = ""
    finish_reasons = []

    for chunk in create(client, messages=ASK_WEATHER, tools=[WEATHER], stream=True):
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        content += choice.delta.content or ""
        for tc in choice.delta.tool_calls or []:
            entry = calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
            entry["id"] = tc.id or entry["id"]
            if tc.function:
                entry["name"] += tc.function.name or ""
                entry["arguments"] += tc.function.arguments or ""
        if choice.finish_reason:
            finish_reasons.append(choice.finish_reason)

    assert finish_reasons == ["tool_calls"]
    [call] = calls.values()
    assert call["id"]
    assert_weather_call(call["name"], call["arguments"])
    assert "tool_call" not in content

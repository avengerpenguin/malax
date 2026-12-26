import json

import pytest

from conftest import MODEL

pytestmark = pytest.mark.slow

GGUF_MODEL = "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
GEMMA_MODEL = "unsloth/gemma-4-E2B-it-GGUF:Q4_0"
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


@pytest.fixture(params=[MODEL, GGUF_MODEL, GEMMA_MODEL], ids=["mlx", "gguf", "gemma"])
def tool_model(request):
    return request.param


def create(client, model, **kwargs):
    return client.chat.completions.create(model=model, temperature=0, **kwargs)


def assert_weather_call(name, arguments):
    assert name == "get_weather"
    assert "paris" in json.loads(arguments)["city"].lower()


@pytest.mark.parametrize(
    "model",
    [
        MODEL,
        "mlx-community/Qwen3.5-0.8B-MLX-4bit",
        GGUF_MODEL,
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M",
        GEMMA_MODEL,
    ],
)
def test_calls_tool(client, model):
    choice = create(client, model, messages=ASK_WEATHER, tools=[WEATHER]).choices[0]

    assert choice.finish_reason == "tool_calls"
    [call] = choice.message.tool_calls
    assert call.id and call.type == "function"
    assert_weather_call(call.function.name, call.function.arguments)
    assert "tool_call" not in (choice.message.content or "")


@pytest.mark.parametrize(
    "model",
    [
        "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0",
        "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
        "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
    ],
)
@pytest.mark.local_only
@pytest.mark.parametrize("stream", [False, True], ids=["batch", "stream"])
def test_calls_tool_large_models(client, model, stream):
    response = create(
        client, model, messages=ASK_WEATHER, tools=[WEATHER], stream=stream
    )
    if stream:
        content = assert_weather_stream(response)
    else:
        choice = response.choices[0]
        assert choice.finish_reason == "tool_calls", choice
        [call] = choice.message.tool_calls
        assert call.id and call.type == "function"
        assert_weather_call(call.function.name, call.function.arguments)
        content = choice.message.content or ""

    for marker in ("tool_call", "atem:", "to=self", "<|", "<think>", "</think>"):
        assert marker not in content


def test_answers_directly_when_no_tool_is_needed(client, tool_model):
    choice = create(
        client,
        tool_model,
        messages=[
            {"role": "user", "content": "What is 2 + 2? Reply with just the number."}
        ],
        tools=[WEATHER],
    ).choices[0]

    assert choice.finish_reason == "stop"
    assert not choice.message.tool_calls
    assert "4" in choice.message.content


def test_tool_choice_none_suppresses_calls(client, tool_model):
    choice = create(
        client, tool_model, messages=ASK_WEATHER, tools=[WEATHER], tool_choice="none"
    ).choices[0]

    assert choice.finish_reason == "stop"
    assert not choice.message.tool_calls


def test_uses_tool_result(client, tool_model):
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
    choice = create(client, tool_model, messages=history, tools=[WEATHER]).choices[0]

    assert choice.finish_reason == "stop"
    assert "31" in choice.message.content


def test_stream_tool_call(client, tool_model):
    assert_weather_stream(
        create(client, tool_model, messages=ASK_WEATHER, tools=[WEATHER], stream=True)
    )


def assert_weather_stream(chunks):
    calls: dict[int, dict[str, str]] = {}
    content = ""
    finish_reasons = []

    for chunk in chunks:
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        content += choice.delta.content or ""
        for tc in choice.delta.tool_calls or []:
            entry = calls.setdefault(
                tc.index, {"id": "", "type": "", "name": "", "arguments": ""}
            )
            entry["id"] = tc.id or entry["id"]
            entry["type"] = tc.type or entry["type"]
            if tc.function:
                entry["name"] += tc.function.name or ""
                entry["arguments"] += tc.function.arguments or ""
        if choice.finish_reason:
            finish_reasons.append(choice.finish_reason)

    assert finish_reasons == ["tool_calls"], (finish_reasons, content)
    [call] = calls.values()
    assert call["id"] and call["type"] == "function"
    assert_weather_call(call["name"], call["arguments"])
    assert "tool_call" not in content
    return content

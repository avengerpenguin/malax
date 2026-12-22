from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import pytest
from fastapi import HTTPException
from httpx import Request, Response
from huggingface_hub.errors import GatedRepoError

from malax import gguf_runner
from malax.gguf_runner import stream_gguf_generate
from malax.lm_runner import stream_lm_generate
from malax.mlx_runtime import ActiveModel
from malax.server import GenerationResponse, generation_runner
from malax.vlm_runner import Delta, GenerationStats, stream_mlx_generate


def test_load_gguf_matches_quant_case_insensitively(monkeypatch):
    import llama_cpp

    loaded = object()
    downloaded = []
    monkeypatch.setattr(llama_cpp, "Llama", lambda **kwargs: loaded)
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: ["gemma-3-1b-it-q4_0.gguf"],
    )
    monkeypatch.setattr(
        gguf_runner,
        "hf_hub_download",
        lambda **kwargs: downloaded.append(kwargs["filename"]) or "weights.gguf",
    )

    assert gguf_runner.load_gguf("google/gemma", "Q4_0") is loaded
    assert downloaded == ["gemma-3-1b-it-q4_0.gguf"]


def test_load_gguf_reports_gated_repository(monkeypatch):
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: ["gemma-3-1b-it-q4_0.gguf"],
    )
    request = Request(
        "GET", "https://huggingface.co/google/gemma/resolve/main/model.gguf"
    )
    response = Response(403, request=request)

    def gated_download(**kwargs):
        raise GatedRepoError("gated", response=response)

    monkeypatch.setattr(gguf_runner, "hf_hub_download", gated_download)
    with pytest.raises(HTTPException, match="accept its license") as error:
        gguf_runner.load_gguf("google/gemma", "Q4_0")
    assert error.value.status_code == 403


@pytest.mark.parametrize(
    "model, image_urls, expected",
    [
        ("owner/model", [], stream_lm_generate),
        ("owner/model", ["https://example.org/image.jpg"], stream_mlx_generate),
        ("owner/model:Q4_K_M", [], stream_gguf_generate),
    ],
)
def test_generation_runner_selects_backend(model, image_urls, expected):
    assert generation_runner(model, image_urls) is expected


def test_generation_runner_rejects_gguf_image_inputs():
    with pytest.raises(HTTPException, match="GGUF image inputs"):
        generation_runner("owner/model:Q4_K_M", ["https://example.org/image.jpg"])


@pytest.mark.parametrize(
    "path, inputs",
    [
        ("responses", {"input": "hello"}),
        ("chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
        (
            "chat/completions",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        ),
    ],
    ids=["responses", "chat", "chat-with-tools"],
)
def test_gguf_stream_reports_load_error_before_sse(
    http_client, monkeypatch, path, inputs
):
    def fail_load(repo, quant):
        raise HTTPException(404, f"Missing {repo}:{quant}")

    monkeypatch.setattr(gguf_runner, "load_gguf", fail_load)
    response = http_client.post(
        f"/v1/{path}", json={"model": "owner/model:Q4_K_M", "stream": True, **inputs}
    )
    assert response.status_code == 404
    assert response.json() == {"detail": "Missing owner/model:Q4_K_M"}


@pytest.mark.parametrize("offer_tools", [True, False], ids=["tools", "history-only"])
def test_gguf_render_prompt_includes_tool_context(offer_tools):
    class GGUFModel:
        metadata = {
            "tokenizer.chat_template": (
                "{% for tool in tools or [] %}{{ tool.function.description }}\n{% endfor %}"
                "{% for message in messages %}"
                "{% for call in message.tool_calls or [] %}"
                "{{ call.function.name }}: {{ call.function.arguments.city }}\n"
                "{% endfor %}"
                "{% if message.role == 'tool' %}"
                "{{ message.tool_call_id }}: {{ message.content }}\n"
                "{% endif %}{% endfor %}"
            )
        }

        def token_bos(self):
            return -1

        def token_eos(self):
            return -1

        def tokenize(self, prompt, **kwargs):
            return list(prompt)

    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 31°C"},
    ]
    tools = [
        {
            "type": "function",
            "function": {"name": "get_weather", "description": "Weather"},
        }
    ]

    prompt, _ = gguf_runner.render_prompt(
        GGUFModel(), messages, tools=tools if offer_tools else None
    )

    assert prompt.splitlines() == [
        *(["Weather"] if offer_tools else []),
        "get_weather: Paris",
        "call_1: Sunny, 31°C",
    ]


def test_gemma_render_prompt_adapts_tools_and_history():
    class GGUFModel:
        metadata = {
            "general.architecture": "gemma3",
            "tokenizer.chat_template": (
                "{% for message in messages %}{{ message.role }}: {{ message.content }}\n"
                "{% endfor %}"
            ),
        }

        def token_bos(self):
            return -1

        def token_eos(self):
            return -1

        def tokenize(self, prompt, **kwargs):
            return list(prompt)

    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Paris"},
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 31°C"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ]

    prompt, _ = gguf_runner.render_prompt(GGUFModel(), messages, tools)

    assert (
        'assistant: <tool_call>{"name":"get_weather","arguments":{"city": "Paris"}}</tool_call>'
        in prompt
    )
    assert "user: Tool result for call_1: Sunny, 31°C" in prompt
    assert "Be concise." in prompt
    assert "Get current weather." in prompt


@pytest.mark.asyncio
async def test_interrupted_gguf_stream_closes_before_model_switch(monkeypatch):
    lifecycle = []

    def record(event):
        lifecycle.append((event, get_ident()))

    class GGUFModel:
        def close(self):
            record("close GGUF model")

    def load_gguf(repo, quant):
        record("load GGUF model")
        return GGUFModel()

    def generate(model, **kwargs):
        try:
            record("generate GGUF text")
            yield Delta("hello")
        finally:
            record("close GGUF iterator")

    async def events(deltas):
        async for delta in deltas:
            yield delta.text

    async def send(message):
        if message["type"] == "http.response.body":
            assert message["body"] == b"hello"
            raise OSError("client disconnected")

    monkeypatch.setattr(gguf_runner, "load_gguf", load_gguf)
    monkeypatch.setattr(gguf_runner, "generate_gguf", generate)

    def load_mlx():
        record("load MLX model")
        return object()

    with ThreadPoolExecutor(max_workers=1) as executor:
        active_model = ActiveModel(executor)
        chunks = stream_gguf_generate(
            active_model=active_model,
            model_name="owner/model:Q4_K_M",
            max_tokens=10,
            temperature=None,
            top_p=None,
            messages=[],
            images=[],
            stats=GenerationStats(),
        )
        response = GenerationResponse(chunks, events, preflight=True)
        with pytest.raises(OSError, match="client disconnected"):
            await response.stream_response(send)
        assert not active_model.lock.locked()
        async with active_model.session():
            await active_model.load("owner/model", load_mlx, backend="lm")
            await active_model.unload()

    assert [event for event, _ in lifecycle] == [
        "load GGUF model",
        "generate GGUF text",
        "close GGUF iterator",
        "close GGUF model",
        "load MLX model",
    ]
    worker_ids = {thread_id for _, thread_id in lifecycle}
    assert len(worker_ids) == 1 and get_ident() not in worker_ids


@pytest.mark.asyncio
async def test_active_model_reloads_same_repo_for_different_backends():
    executor = ThreadPoolExecutor(max_workers=1)
    active_model = ActiveModel(executor)
    try:
        lm_model = await active_model.load("same/repo", object, backend="lm")
        vlm_model = await active_model.load("same/repo", object, backend="vlm")

        assert vlm_model is not lm_model
        assert active_model.name == "same/repo"
        assert active_model.backend == "vlm"
    finally:
        await active_model.unload()
        executor.shutdown(wait=True)

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import pytest
from fastapi import HTTPException
from httpx import Request, Response
from huggingface_hub.errors import GatedRepoError

from malax import gguf_runner
from malax.gguf_runner import stream_gguf_generate
from malax.mlx_runtime import ActiveModel
from malax.server import GenerationResponse, generation_runner
from malax.vlm_runner import Delta, GenerationStats, stream_mlx_generate


def test_load_gguf_matches_quant_case_insensitively(monkeypatch):
    from malax import llama_binding

    loaded = object()
    downloaded = []
    constructor_options = {}

    def load(**kwargs):
        constructor_options.update(kwargs)
        return loaded

    monkeypatch.setattr(llama_binding, "EngramLlama", load)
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
    assert constructor_options["use_mmap"] is True
    assert constructor_options["use_mlock"] is False


@pytest.mark.parametrize("quant", ["IQ4_XS", "UD-IQ4_XS"])
def test_parse_gguf_model_id_accepts_qwen4_selector(quant):
    assert gguf_runner.parse_gguf_model_id(f"unsloth/Qwen4-35B-A3B-GGUF:{quant}") == (
        "unsloth/Qwen4-35B-A3B-GGUF",
        quant,
    )


@pytest.mark.parametrize("tag", ["not-a-quant", "release.v2+test", "UD-"])
def test_parse_gguf_model_id_accepts_literal_tag(tag):
    assert gguf_runner.parse_gguf_model_id(f"owner/repo:{tag}") == (
        "owner/repo",
        tag,
    )


@pytest.mark.parametrize("model", ["owner/repo", "owner/repo:"])
def test_parse_gguf_model_id_accepts_default_selection(model):
    assert gguf_runner.parse_gguf_model_id(model) == ("owner/repo", "")


def test_parse_gguf_model_id_rejects_invalid_repository_with_tag():
    with pytest.raises(HTTPException) as error:
        gguf_runner.parse_gguf_model_id("owner//repo:tag")
    assert error.value.status_code == 400


def test_parse_gguf_model_id_keeps_local_model_ids_out_of_hf_routing():
    assert gguf_runner.parse_gguf_model_id("local-model") is None


def test_load_gguf_short_selector_still_matches_ud_file(monkeypatch):
    from malax import llama_binding

    downloaded = []
    monkeypatch.setattr(llama_binding, "EngramLlama", lambda **kwargs: object())
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: ["Qwen4-35B-A3B-UD-IQ4_XS.gguf"],
    )
    monkeypatch.setattr(
        gguf_runner,
        "hf_hub_download",
        lambda **kwargs: downloaded.append(kwargs["filename"]) or "weights.gguf",
    )

    gguf_runner.load_gguf("unsloth/Qwen4-35B-A3B-GGUF", "IQ4_XS")

    assert downloaded == ["Qwen4-35B-A3B-UD-IQ4_XS.gguf"]


def test_load_gguf_downloads_complete_qwen4_shard_set(monkeypatch, tmp_path):
    from malax import llama_binding

    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    files = [
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XXS/Qwen4-35B-A3B-UD-IQ4_XXS-00001-of-00002.gguf",
        "UD-IQ4_XS/mmproj-UD-IQ4_XS.gguf",
    ]
    snapshot = tmp_path / "snapshot"
    downloaded = []
    constructor_options = {}

    def download(**kwargs):
        downloaded.append(kwargs)
        return str(snapshot)

    def load(**kwargs):
        constructor_options.update(kwargs)
        return object()

    monkeypatch.setattr(llama_binding, "EngramLlama", load)
    monkeypatch.setattr(gguf_runner, "list_repo_files", lambda repo_id: files)
    monkeypatch.setattr(gguf_runner, "snapshot_download", download, raising=False)

    gguf_runner.load_gguf(repo, "UD-IQ4_XS")

    expected = sorted(files[:2])
    assert downloaded == [{"repo_id": repo, "allow_patterns": expected}]
    assert constructor_options["model_path"] == str(snapshot / expected[0])


def test_gguf_weight_files_includes_unquantized_model_and_split_weights():
    files = [
        "model.gguf",
        "split/model-00002-of-00002.gguf",
        "split/model-00001-of-00002.gguf",
        "mmproj-model.gguf",
        "model-mtp.gguf",
        "model-adapter.gguf",
    ]

    assert gguf_runner.gguf_weight_files(files) == [
        (None, ("model.gguf",)),
        (
            None,
            (
                "split/model-00001-of-00002.gguf",
                "split/model-00002-of-00002.gguf",
            ),
        ),
    ]


def test_gguf_selector_matches_literal_case_insensitive_tokens():
    candidates = gguf_runner.gguf_weight_files(
        [
            "model-BF16.gguf",
            "nested/model-f16.gguf",
            "first/Q4_K_M/model-Q4_K_M.gguf",
            "second/model-q4_k_m.gguf",
        ]
    )

    assert gguf_runner.select_gguf_weight_files(candidates, "F16") == (
        "nested/model-f16.gguf",
    )
    assert gguf_runner.select_gguf_weight_files(candidates, "Q4_K_M") == (
        "first/Q4_K_M/model-Q4_K_M.gguf",
    )
    assert gguf_runner.select_gguf_weight_files(candidates, "Q4.+M") is None


@pytest.mark.parametrize(
    "files, expected",
    [
        (
            ["model-Q8_0.gguf", "model-Q4_K.gguf", "model-Q4_K_M.gguf"],
            ("model-Q4_K_M.gguf",),
        ),
        (["model-IQ4_XS.gguf", "model-IQ3_M.gguf"], ("model-IQ4_XS.gguf",)),
        (["model.gguf"], ("model.gguf",)),
    ],
    ids=[
        "preferred-default",
        "fallback-first",
        "unquantized-fallback",
    ],
)
def test_default_gguf_selection_prefers_known_quants_then_first_file(files, expected):
    assert (
        gguf_runner.select_gguf_weight_files(gguf_runner.gguf_weight_files(files))
        == expected
    )


def test_load_gguf_selects_first_literal_tag_match(monkeypatch):
    from malax import llama_binding

    downloaded = []
    monkeypatch.setattr(llama_binding, "EngramLlama", lambda **kwargs: object())
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: ["first/model-Q4_K_M.gguf", "second/model-Q4_K_M.gguf"],
    )
    monkeypatch.setattr(
        gguf_runner,
        "hf_hub_download",
        lambda **kwargs: downloaded.append(kwargs["filename"]) or "weights.gguf",
    )

    gguf_runner.load_gguf("owner/repo", "Q4_K_M")

    assert downloaded == ["first/model-Q4_K_M.gguf"]


def test_load_gguf_uses_default_for_unquantized_bare_repository(monkeypatch):
    from malax import llama_binding

    downloaded = []
    monkeypatch.setattr(llama_binding, "EngramLlama", lambda **kwargs: object())
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: ["fallback.gguf", "preferred-Q4_K_M.gguf"],
    )
    monkeypatch.setattr(
        gguf_runner,
        "hf_hub_download",
        lambda **kwargs: downloaded.append(kwargs["filename"]) or "weights.gguf",
    )

    gguf_runner.load_gguf("owner/repo")

    assert downloaded == ["preferred-Q4_K_M.gguf"]


@pytest.mark.parametrize(
    "files",
    [
        ["UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"],
        [
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-1-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ],
    ],
    ids=["incomplete", "noncanonical-numbering"],
)
def test_load_gguf_rejects_incomplete_or_noncanonical_shard_sets(monkeypatch, files):
    monkeypatch.setattr(gguf_runner, "list_repo_files", lambda repo: files)

    with pytest.raises(HTTPException) as error:
        gguf_runner.load_gguf("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS")

    assert error.value.status_code == 404


def test_load_gguf_uses_first_matching_complete_shard_set(monkeypatch, tmp_path):
    from malax import llama_binding

    snapshot = tmp_path / "snapshot"
    downloaded = []
    monkeypatch.setattr(llama_binding, "EngramLlama", lambda **kwargs: object())
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: [
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            "other/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "other/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ],
    )
    monkeypatch.setattr(
        gguf_runner,
        "snapshot_download",
        lambda **kwargs: downloaded.append(kwargs) or str(snapshot),
        raising=False,
    )

    gguf_runner.load_gguf("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS")

    assert downloaded == [
        {
            "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
            "allow_patterns": [
                "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
                "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
            ],
        }
    ]


def test_load_gguf_translates_split_download_errors(monkeypatch):
    def fail_download(**kwargs):
        raise OSError("download failed")

    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: [
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ],
    )
    monkeypatch.setattr(
        gguf_runner,
        "snapshot_download",
        fail_download,
        raising=False,
    )

    with pytest.raises(HTTPException) as raised:
        gguf_runner.load_gguf("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS")

    assert raised.value.status_code == 502


@pytest.mark.parametrize(
    "setting",
    ["mmap", "lazy-mode", "tensor-buft-override"],
    ids=["load-mode-mmap", "lazy-mode-on", "cpu-tensor-override"],
)
def test_load_gguf_sets_qwen4_engram_native_loading_flags(
    monkeypatch, tmp_path, setting
):
    import ctypes

    from llama_cpp import llama_cpp as llama_cpp_api

    class StopBeforeLoading(Exception):
        pass

    class TensorBuftOverride(ctypes.Structure):
        _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]

    filenames = [
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
    ]
    snapshot = tmp_path / "snapshot"
    for filename in filenames:
        weight = snapshot / filename
        weight.parent.mkdir(parents=True, exist_ok=True)
        weight.write_bytes(b"")
    monkeypatch.setattr(
        gguf_runner,
        "list_repo_files",
        lambda repo: list(reversed(filenames)),
    )
    monkeypatch.setattr(
        gguf_runner,
        "snapshot_download",
        lambda **kwargs: str(snapshot),
        raising=False,
    )

    def inspect_native_params(model_path, params):
        import gc

        gc.collect()
        if setting == "mmap":
            assert params.load_mode == llama_cpp_api.LLAMA_LOAD_MODE_MMAP, (
                "--load-mode mmap is not set on native model params"
            )
        elif setting == "lazy-mode":
            assert params.lazy_mode == llama_cpp_api.LLAMA_LAZY_MODE_ON, (
                "--lazy-mode on is not set on native model params"
            )
        else:
            overrides = params.tensor_buft_overrides
            assert overrides, (
                "-ot per_layer_token_embd=CPU is missing from native model params"
            )
            override_array = ctypes.cast(overrides, ctypes.POINTER(TensorBuftOverride))
            assert override_array[0].pattern == b"per_layer_token_embd"

            cpu_buffer_type = llama_cpp_api._lib.ggml_backend_cpu_buffer_type
            cpu_buffer_type.argtypes = []
            cpu_buffer_type.restype = ctypes.c_void_p
            assert override_array[0].buft == cpu_buffer_type(), (
                "per_layer_token_embd is not assigned to the native CPU buffer type"
            )
            assert override_array[1].pattern is None
            assert override_array[1].buft is None

        raise StopBeforeLoading()

    monkeypatch.setattr(
        llama_cpp_api, "llama_model_load_from_file", inspect_native_params
    )
    model_id = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
    with pytest.raises(StopBeforeLoading):
        gguf_runner.load_gguf(*gguf_runner.parse_gguf_model_id(model_id))


def test_llama_binding_rejects_missing_native_parameter(monkeypatch):
    from malax.llama_binding import BindingConfigurationError, _configure_model_params

    class IncompleteParams:
        _fields_ = [("load_mode", int), ("tensor_buft_overrides", int)]

    with pytest.raises(BindingConfigurationError, match="lazy_mode"):
        _configure_model_params(IncompleteParams())


def test_llama_binding_rejects_missing_cpu_buffer_type(monkeypatch):
    from types import SimpleNamespace

    from malax import llama_binding

    class CompleteParams:
        _fields_ = [
            ("load_mode", int),
            ("lazy_mode", int),
            ("tensor_buft_overrides", int),
        ]

    fake_api = SimpleNamespace(
        LLAMA_LOAD_MODE_MMAP=1,
        LLAMA_LAZY_MODE_ON=2,
        _lib=SimpleNamespace(),
    )
    monkeypatch.setattr(llama_binding, "llama_cpp", fake_api)
    with pytest.raises(
        llama_binding.BindingConfigurationError, match="CPU buffer type"
    ):
        llama_binding._configure_model_params(CompleteParams())


def test_llama_binding_keeps_override_storage_instance_local():
    import ctypes

    from malax.llama_binding import EngramLlama, llama_cpp

    class Holder:
        model_params = EngramLlama.model_params

    first = Holder()
    second = Holder()
    first.model_params = llama_cpp.llama_model_default_params()
    second.model_params = llama_cpp.llama_model_default_params()

    assert first.model_params.tensor_buft_overrides != 0
    assert second.model_params.tensor_buft_overrides != 0
    assert ctypes.addressof(first._engram_tensor_buft_overrides) != ctypes.addressof(
        second._engram_tensor_buft_overrides
    )


def test_llama_binding_does_not_change_upstream_defaults():
    from malax.llama_binding import llama_cpp

    params = llama_cpp.llama_model_default_params()
    assert params.lazy_mode == llama_cpp.LLAMA_LAZY_MODE_AUTO
    assert params.tensor_buft_overrides is None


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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, image_urls, weight_sets, expected",
    [
        ("local-model", [], [], stream_mlx_generate),
        ("owner/model", [], [], stream_mlx_generate),
        (
            "owner/model",
            ["https://example.org/image.jpg"],
            [],
            stream_mlx_generate,
        ),
        (
            "owner/model",
            [],
            [(None, ("model.gguf",))],
            stream_gguf_generate,
        ),
        ("owner/model:Q4_K_M", [], [], stream_gguf_generate),
        (
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
            [],
            [],
            stream_gguf_generate,
        ),
    ],
    ids=[
        "local-model-text",
        "bare-mlx-text",
        "bare-mlx-image",
        "bare-gguf",
        "tagged",
        "qwen4",
    ],
)
async def test_generation_runner_selects_backend(
    monkeypatch, model, image_urls, weight_sets, expected
):
    import malax.server as server

    monkeypatch.setattr(server, "list_gguf_weight_files", lambda repo: weight_sets)

    assert await generation_runner(model, image_urls) is expected


@pytest.mark.asyncio
async def test_generation_runner_rejects_bare_gguf_image_inputs(monkeypatch):
    import malax.server as server

    monkeypatch.setattr(
        server, "list_gguf_weight_files", lambda repo: [(None, ("model.gguf",))]
    )
    with pytest.raises(HTTPException, match="GGUF image inputs"):
        await generation_runner("owner/model", ["https://example.org/image.jpg"])


@pytest.mark.parametrize(
    "path, model, quant, inputs",
    [
        ("responses", "owner/model:Q4_K_M", "Q4_K_M", {"input": "hello"}),
        (
            "chat/completions",
            "owner/model:Q4_K_M",
            "Q4_K_M",
            {"messages": [{"role": "user", "content": "hello"}]},
        ),
        (
            "chat/completions",
            "owner/model:Q4_K_M",
            "Q4_K_M",
            {
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
            },
        ),
        (
            "chat/completions",
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
            "UD-IQ4_XS",
            {"messages": [{"role": "user", "content": "hello"}]},
        ),
        (
            "responses",
            "owner/model",
            "",
            {"input": "hello"},
        ),
        (
            "chat/completions",
            "owner/model",
            "",
            {"messages": [{"role": "user", "content": "hello"}]},
        ),
    ],
    ids=[
        "responses",
        "chat",
        "chat-with-tools",
        "qwen4-ud-selector",
        "bare-responses",
        "bare-chat",
    ],
)
def test_gguf_stream_reports_load_error_before_sse(
    http_client, monkeypatch, path, model, quant, inputs
):
    load_requests = []

    def fail_load(repo, quant):
        load_requests.append((repo, quant))
        suffix = f":{quant}" if quant else ""
        raise HTTPException(404, f"Missing {repo}{suffix}")

    monkeypatch.setattr(gguf_runner, "load_gguf", fail_load)
    if not model.partition(":")[1]:
        import malax.server as server

        monkeypatch.setattr(
            server,
            "list_gguf_weight_files",
            lambda repo: [(None, ("model.gguf",))],
        )
    response = http_client.post(
        f"/v1/{path}", json={"model": model, "stream": True, **inputs}
    )
    assert response.status_code == 404
    assert response.json() == {"detail": f"Missing {model}"}
    assert load_requests == [(model.partition(":")[0], quant)]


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
            await active_model.load("owner/model", load_mlx, backend="vlm")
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
async def test_active_model_reuses_same_repo_for_text_and_image_requests():
    executor = ThreadPoolExecutor(max_workers=1)
    active_model = ActiveModel(executor)
    try:
        text_model = await active_model.load("same/repo", object, backend="vlm")
        image_model = await active_model.load("same/repo", object, backend="vlm")

        assert image_model is text_model
        assert active_model.name == "same/repo"
        assert active_model.backend == "vlm"
    finally:
        await active_model.unload()
        executor.shutdown(wait=True)

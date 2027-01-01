import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
from types import SimpleNamespace

import mlx.core as mx
import pytest
from conftest import ChatCompletionsAPI, ResponsesAPI
from starlette.requests import Request

from malax import gguf_runner, llama_binding, server, vlm_runner
from malax.mlx_runtime import ActiveModel, PromptCacheSlot
from malax.server import (
    ChatCompletionsRequest,
    ChatStreamOptions,
    InputContent,
    InputMessage,
    ResponsesRequest,
    chat_completion_object,
    chat_usage,
    response_object,
    responses_usage,
    stream_chat_chunks,
    stream_response_events,
)
from malax.vlm_runner import Delta, GenerationStats


class Recorder:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _client(responses_result, chat_result):
    return SimpleNamespace(
        responses=Recorder(responses_result),
        chat=SimpleNamespace(completions=Recorder(chat_result)),
    )


def test_responses_wrapper_history_and_image_format():
    client = _client(
        SimpleNamespace(output_text="ok", status="completed", usage=None), None
    )
    api = ResponsesAPI(client)

    result = api.create(
        system="System",
        history=[("user", "Earlier question"), ("assistant", "Earlier answer")],
        user="Current question",
        image_url="https://example.test/image.png",
    )

    assert result.cached_tokens == result.input_tokens == 0
    call = client.responses.calls[0]
    assert call["instructions"] == "System"
    assert call["input"] == [
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Current question"},
                {"type": "input_image", "image_url": "https://example.test/image.png"},
            ],
        },
    ]


def test_chat_wrapper_history_and_image_format():
    client = _client(
        None,
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok"), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=12,
                prompt_tokens_details=SimpleNamespace(cached_tokens=4),
            ),
        ),
    )
    api = ChatCompletionsAPI(client)

    result = api.create(
        system="System",
        history=[("user", "Earlier question"), ("assistant", "Earlier answer")],
        user="Current question",
        image_url="https://example.test/image.png",
    )

    assert (result.input_tokens, result.cached_tokens) == (12, 4)
    assert client.chat.completions.calls[0]["messages"] == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Current question"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.test/image.png"},
                },
            ],
        },
    ]


@pytest.mark.parametrize("api_name", ["responses", "chat"])
def test_stream_wrappers_keep_history_and_return_text(api_name):
    history = [("user", "Old question"), ("assistant", "Old answer")]
    if api_name == "responses":
        client = _client(
            [SimpleNamespace(type="response.output_text.delta", delta="answer")], None
        )
        text = ResponsesAPI(client).stream(user="current", history=history)
        assert client.responses.calls[0]["input"] == [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "current"},
        ]
    else:
        client = _client(
            None,
            [
                SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="answer"))]
                )
            ],
        )
        text = ChatCompletionsAPI(client).stream(user="current", history=history)
        assert client.chat.completions.calls[0]["messages"] == [
            {"role": "user", "content": "Old question"},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "current"},
        ]

    assert text == "answer"


def test_wrappers_read_cached_and_total_input_usage():
    responses_client = _client(
        SimpleNamespace(
            output_text="ok",
            status="completed",
            usage=SimpleNamespace(
                input_tokens=15,
                input_tokens_details=SimpleNamespace(cached_tokens=5),
            ),
        ),
        None,
    )
    chat_client = _client(
        None,
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok"), finish_reason="stop"
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=15,
                prompt_tokens_details=SimpleNamespace(cached_tokens=5),
            ),
        ),
    )

    for result in (
        ResponsesAPI(responses_client).create(user="hello"),
        ChatCompletionsAPI(chat_client).create(user="hello"),
    ):
        assert (result.cached_tokens, result.input_tokens) == (5, 15)
        assert result.cached_tokens < result.input_tokens


def test_usage_serialization_for_batch_and_terminal_streams():
    stats = GenerationStats(tokens=3, prompt_tokens=12, cached_tokens=4)
    assert responses_usage(stats) == {
        "input_tokens": 12,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens": 3,
        "total_tokens": 15,
    }
    assert chat_usage(stats) == {
        "prompt_tokens": 12,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens": 3,
        "total_tokens": 15,
    }

    response_request = ResponsesRequest(model="model", input="hello")
    response_batch = response_object(
        request=response_request,
        response_id="resp_test",
        message_id="msg_test",
        reasoning_id="rs_test",
        stats=stats,
        text="ok",
    )
    assert response_batch["usage"] == responses_usage(stats)

    chat_request = ChatCompletionsRequest(
        model="model", messages=[{"role": "user", "content": "hello"}]
    )
    chat_batch = chat_completion_object(
        request=chat_request,
        completion_id="chat_test",
        text="ok",
        stats=stats,
    )
    assert chat_batch["usage"] == chat_usage(stats)

    async def generated():
        yield Delta("ok")

    async def response_events():
        return [
            event
            async for event in stream_response_events(
                chunks=generated(),
                stats=stats,
                request=response_request,
                response_id="resp_test",
                message_id="msg_test",
                reasoning_id="rs_test",
            )
        ]

    final_response_event = json.loads(
        asyncio.run(response_events())[-1].split("data: ")[1]
    )
    assert final_response_event["response"]["usage"] == responses_usage(stats)

    async def chat_events():
        request = ChatCompletionsRequest(
            model="model",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            stream_options=ChatStreamOptions(include_usage=True),
        )
        return [
            event
            async for event in stream_chat_chunks(
                chunks=generated(),
                stats=stats,
                request=request,
                completion_id="chat_test",
            )
        ]

    chat_payloads = [
        json.loads(event.removeprefix("data: "))
        for event in asyncio.run(chat_events())
        if event.startswith("data: {")
    ]
    assert chat_payloads[-1]["usage"] == chat_usage(stats)


@pytest.mark.parametrize(
    "endpoint,key,expected,image",
    [
        ("responses", None, None, False),
        ("responses", "", None, False),
        ("responses", " none ", None, False),
        ("responses", "session-a", "session-a", False),
        ("chat", None, None, False),
        ("chat", "none", None, False),
        ("chat", "session-a", "session-a", False),
        ("responses", "session-a", None, True),
        ("chat", "session-a", None, True),
    ],
)
def test_routes_forward_normalized_key_only_for_text(
    monkeypatch, endpoint, key, expected, image
):
    seen = {}

    def runner(**kwargs):
        seen.update(kwargs)

        async def generated():
            yield Delta("ok")

        return generated()

    async def choose_runner(_model, _image_urls):
        return runner

    async def no_images(_urls):
        return []

    monkeypatch.setattr(server, "generation_runner", choose_runner)
    monkeypatch.setattr(server, "fetch_images", no_images)
    request_scope = Request(
        {"type": "http", "method": "POST", "path": "/test", "headers": []}
    )

    if endpoint == "responses":
        body = ResponsesRequest(
            model="owner/model",
            input=(
                [
                    InputMessage(
                        role="user",
                        content=[
                            InputContent(
                                type="input_image",
                                image_url="https://example.test/a.png",
                            )
                        ],
                    )
                ]
                if image
                else "hello"
            ),
            prompt_cache_key=key,
        )
        asyncio.run(server.responses(body, object(), request_scope))
    else:
        body = ChatCompletionsRequest(
            model="owner/model",
            messages=[
                {
                    "role": "user",
                    "content": (
                        [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.test/a.png"},
                            }
                        ]
                        if image
                        else "hello"
                    ),
                }
            ],
            prompt_cache_key=key,
        )
        asyncio.run(server.chat_completions(body, object(), request_scope))

    assert seen.get("prompt_cache_key") == expected


class FakeTokenizer:
    bos_token = None

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, **_kwargs
    ):
        rendered = "\n".join(
            f"{message['role']}:{message.get('content', '')}" for message in messages
        )
        return rendered + ("\nassistant:" if add_generation_prompt else "")

    def encode(self, text, *, add_special_tokens):
        return ([1] if add_special_tokens else []) + [ord(char) + 2 for char in text]


class FakeKVCache:
    def __init__(self):
        self.state = mx.array([], dtype=mx.int32)
        self.offset = 0

    def is_trimmable(self):
        return True

    def trim(self, tokens):
        if tokens:
            self.state = self.state[:-tokens]
            self.offset -= tokens


class RotatingKVCache(FakeKVCache):
    max_size = 10_000


FakeRotatingKVCache = RotatingKVCache


class FakeActiveModel:
    def __init__(self):
        self.model = SimpleNamespace(
            language_model=object(), config=SimpleNamespace(model_type="test")
        )
        self.tokenizer = FakeTokenizer()
        self.prompt_cache = None

    @asynccontextmanager
    async def session(self):
        yield

    async def load(self, *_args, **_kwargs):
        return self.model, self.tokenizer, self.model.config

    async def run(self, function, *args, **kwargs):
        return function(*args, **kwargs)


def _install_fake_mlx(monkeypatch, *, stream_chunks=("answer",), rotating=False):
    prefill_inputs = []
    prefill_kv_bits = []
    generation_inputs = []
    generation_kv_bits = []

    def apply_chat_template(processor, _config, messages, **kwargs):
        return processor.apply_chat_template(messages, tokenize=False, **kwargs)

    monkeypatch.setattr(vlm_runner, "apply_chat_template", apply_chat_template)

    def make_cache(_model):
        cache_type = FakeRotatingKVCache if rotating else FakeKVCache
        return [cache_type()]

    def stream_generate(_model, _processor, prompt, images=None, **kwargs):
        tokens = vlm_runner._tokenize_prompt(_processor, _model.config, prompt)
        cache = kwargs.get("prompt_cache")
        cache_state = kwargs.get("prompt_cache_state")
        reused_tokens = 0
        if cache_state is not None and cache_state.cache is not None:
            prefix_tokens = cache_state.find_prefix_length(tokens)
            tokens_to_drop = vlm_runner._cache_trim_amount(cache, prefix_tokens)
            if 0 < prefix_tokens < len(tokens) and tokens_to_drop is not None:
                assert vlm_runner._trim_cache(cache, tokens_to_drop)
                reused_tokens = prefix_tokens
        fresh_tokens = tokens[reused_tokens:]
        prefill_inputs.append(fresh_tokens)
        generation_inputs.append(fresh_tokens)
        generation_kv_bits.append(kwargs.get("kv_bits"))
        if cache_state is not None:
            prefill_kv_bits.append(kwargs.get("kv_bits"))
        cache[0].state = mx.concatenate(
            [cache[0].state, mx.array(fresh_tokens + [999], dtype=mx.int32)]
        )
        cache[0].offset += len(fresh_tokens) + 1

        def generate():
            for index, text in enumerate(stream_chunks):
                yield SimpleNamespace(
                    text=text,
                    generation_tokens=index + 1,
                    prompt_tokens=len(tokens),
                    cached_tokens=reused_tokens,
                    finish_reason="stop" if index == len(stream_chunks) - 1 else None,
                )
            if cache_state is not None:
                cache_state.update(tokens + [999], cache)

        return generate()

    monkeypatch.setattr(vlm_runner, "make_prompt_cache", make_cache)
    monkeypatch.setattr(vlm_runner, "stream_generate", stream_generate)
    return prefill_inputs, generation_inputs, prefill_kv_bits, generation_kv_bits


async def _run_text_turn(active_model, messages, key, stats=None):
    stats = stats or GenerationStats()
    chunks = vlm_runner.stream_mlx_generate(
        active_model=active_model,
        model_name="local/test",
        max_tokens=8,
        temperature=0,
        top_p=None,
        messages=messages,
        images=[],
        stats=stats,
        prompt_cache_key=key,
    )
    text = "".join([delta.text async for delta in chunks])
    return text, stats


def test_mlx_checkpoint_reuses_only_verified_prompt_prefix(monkeypatch):
    prefill_inputs, generation_inputs, _, _ = _install_fake_mlx(monkeypatch)

    async def exercise():
        active = FakeActiveModel()
        first_messages = [
            {"role": "system", "content": "Remember details."},
            {"role": "user", "content": "The branch is feat/issue-42."},
        ]
        first_text, first_stats = await _run_text_turn(active, first_messages, "agent")
        first_slot = active.prompt_cache
        assert first_text == "answer"
        assert first_stats.cached_tokens == 0
        assert first_slot is not None
        assert first_slot.state[0].state.tolist() == list(first_slot.tokens)

        second_messages = [
            *first_messages,
            {"role": "assistant", "content": first_text},
            {"role": "user", "content": "What is the branch?"},
        ]
        _, second_stats = await _run_text_turn(active, second_messages, "agent")
        second_slot = active.prompt_cache

        assert second_stats.cached_tokens == len(first_slot.tokens)
        assert 0 < second_stats.cached_tokens < second_stats.prompt_tokens
        assert tuple(second_slot.tokens[: len(first_slot.tokens)]) == first_slot.tokens
        second_prompt = _prompt_tokens(active.tokenizer, second_messages)
        assert prefill_inputs[1] == list(second_prompt[len(first_slot.tokens) :])
        assert generation_inputs[1] == list(second_prompt[len(first_slot.tokens) :])
        # Generation mutated its working cache, not the independent prompt-only checkpoint.
        assert second_slot.state[0].state.tolist() == list(second_slot.tokens)

    asyncio.run(exercise())


def _prompt_tokens(tokenizer, messages):
    config = SimpleNamespace(model_type="test")
    prompt = vlm_runner.render_prompt(tokenizer, config, messages, 0, None)
    return vlm_runner._tokenize_prompt(tokenizer, config, prompt)


def test_mlx_divergent_prefix_key_switch_and_opt_out_are_cold(monkeypatch):
    prefill_inputs, _, _, _ = _install_fake_mlx(monkeypatch)

    async def exercise():
        active = FakeActiveModel()
        first = [{"role": "user", "content": "First conversation."}]
        await _run_text_turn(active, first, "agent")

        divergent = [{"role": "user", "content": "Different conversation."}]
        _, diverged_stats = await _run_text_turn(active, divergent, "agent")
        assert diverged_stats.cached_tokens == 0
        assert prefill_inputs[-1] == _prompt_tokens(active.tokenizer, divergent)

        _, switched_stats = await _run_text_turn(active, divergent, "other-agent")
        assert switched_stats.cached_tokens == 0

        _, disabled_stats = await _run_text_turn(active, divergent, " NONE ")
        assert disabled_stats.cached_tokens == 0
        assert active.prompt_cache is None
        assert (await _run_text_turn(active, divergent, ""))[1].cached_tokens == 0
        assert active.prompt_cache is None

    asyncio.run(exercise())


def test_mlx_oversized_checkpoint_is_not_retained(monkeypatch):
    _install_fake_mlx(monkeypatch)
    monkeypatch.setattr(vlm_runner, "MAX_PROMPT_CACHE_BYTES", 1)

    async def exercise():
        active = FakeActiveModel()
        messages = [
            {"role": "user", "content": "A prompt long enough for cache bytes."}
        ]
        _, stats = await _run_text_turn(active, messages, "agent")
        assert stats.cached_tokens == 0
        assert active.prompt_cache is None

    asyncio.run(exercise())


@pytest.mark.parametrize("prompt_length", [4900, 5100])
def test_mlx_rotating_cache_disables_quantization_for_keyed_prefill_and_decode(
    monkeypatch, prompt_length
):
    _, _, prefill_kv_bits, generation_kv_bits = _install_fake_mlx(
        monkeypatch, rotating=True
    )

    async def exercise():
        active = FakeActiveModel()
        messages = [
            {"role": "user", "content": "x" * prompt_length},
        ]
        _, stats = await _run_text_turn(active, messages, "rotating")
        checkpoint_tokens = len(active.prompt_cache.tokens)
        _, followup_stats = await _run_text_turn(
            active,
            [
                *messages,
                {"role": "assistant", "content": "answer"},
                {"role": "user", "content": "Follow up."},
            ],
            "rotating",
        )

        assert (stats.prompt_tokens > 5000) == (prompt_length > 5000)
        assert stats.cached_tokens == 0
        assert followup_stats.cached_tokens == checkpoint_tokens
        assert 0 < followup_stats.cached_tokens < followup_stats.prompt_tokens
        assert prefill_kv_bits == [None, None]
        assert generation_kv_bits == [None, None]

    asyncio.run(exercise())


def test_mlx_rotating_cache_disables_quantization_for_unkeyed_generation(monkeypatch):
    _, _, prefill_kv_bits, generation_kv_bits = _install_fake_mlx(
        monkeypatch, rotating=True
    )

    async def exercise():
        active = FakeActiveModel()
        messages = [{"role": "user", "content": "x" * 5100}]
        _, stats = await _run_text_turn(active, messages, None)

        assert stats.prompt_tokens > 5000
        assert not prefill_kv_bits
        assert generation_kv_bits == [None]
        assert active.prompt_cache is None

    asyncio.run(exercise())


@pytest.mark.parametrize("key", [None, "standard"])
def test_mlx_standard_cache_keeps_eight_bit_quantization(monkeypatch, key):
    _, _, prefill_kv_bits, generation_kv_bits = _install_fake_mlx(monkeypatch)

    async def exercise():
        active = FakeActiveModel()
        messages = [{"role": "user", "content": "x" * 5100}]
        await _run_text_turn(active, messages, key)

        assert prefill_kv_bits == ([8] if key else [])
        assert generation_kv_bits == [8]

    asyncio.run(exercise())


def test_mlx_quantization_policy_checks_mixed_and_nested_cache_types():
    assert vlm_runner._kv_cache_bits([FakeKVCache(), FakeKVCache()]) == 8
    assert vlm_runner._kv_cache_bits([FakeKVCache(), FakeRotatingKVCache()]) is None
    assert (
        vlm_runner._kv_cache_bits(
            [
                FakeKVCache(),
                SimpleNamespace(caches=[FakeKVCache(), FakeRotatingKVCache()]),
            ]
        )
        is None
    )


def test_mlx_template_turn_end_is_added_without_stopping_channel_ends():
    from mlx_vlm.utils import StoppingCriteria

    token_ids = {"<end_of_turn>": 2, "<|eom|>": 3, "<|eot|>": 4, "<|eot_id|>": 5}
    tokenizer = SimpleNamespace(
        add_eos_token=True,
        unk_token_id=0,
        convert_tokens_to_ids=lambda token: token_ids.get(token, 0),
    )
    tokenizer.stopping_criteria = StoppingCriteria([1], tokenizer)

    for _ in range(2):
        vlm_runner._add_template_turn_end_tokens(
            tokenizer, "<end_of_turn><|eom|><|eot|><|im_end|>"
        )

    assert tokenizer.stopping_criteria.eos_token_ids == [1, 2, 4]
    assert tokenizer.stopping_criteria(2)
    assert not tokenizer.stopping_criteria(3)


def test_mlx_template_turn_end_skips_boolean_tokenizer_flag():
    tokenizer = SimpleNamespace(add_eos_token=True)

    vlm_runner._add_template_turn_end_tokens(tokenizer, "<|im_end|>")


@pytest.mark.parametrize(
    "tokens,expected",
    [
        (mx.array([3, 4]), [1, 2, 3, 4]),
        (mx.array([[3, 4]]), [[1, 2, 3, 4]]),
    ],
)
def test_schema_logits_processor_receives_full_prompt_after_cache_reuse(
    tokens, expected
):
    observed = []

    def processor(tokens, logits):
        observed.append(tokens.tolist())
        return logits

    wrapped = vlm_runner._prefix_logits_processors([processor], [1, 2])

    wrapped[0](tokens, mx.array([0.0]))

    assert observed == [expected]


def test_engram_binding_round_trips_bounded_native_prompt_state(monkeypatch):
    native_calls = []
    binding = llama_binding.EngramLlama.__new__(llama_binding.EngramLlama)
    binding._stack = ExitStack()
    binding._ctx = SimpleNamespace(ctx=object())
    binding.n_tokens = 8
    binding._requires_eval = False

    def get_data(_ctx, buffer, size, seq_id):
        assert size == 3
        assert seq_id == 0
        for index, value in enumerate((1, 2, 3)):
            buffer[index] = value
        return size

    def set_data(_ctx, buffer, size, seq_id):
        native_calls.append((bytes(buffer[:size]), seq_id))
        return size

    monkeypatch.setattr(
        llama_binding.llama_cpp, "llama_state_seq_get_size", lambda *_: 3
    )
    monkeypatch.setattr(llama_binding.llama_cpp, "llama_state_seq_get_data", get_data)
    monkeypatch.setattr(llama_binding.llama_cpp, "llama_state_seq_set_data", set_data)

    state = binding.save_prompt_state()

    assert state == b"\x01\x02\x03"
    assert binding.restore_prompt_state(state, 7)
    assert native_calls == [(state, 0)]
    assert binding.n_tokens == 7
    assert binding._requires_eval


def test_engram_binding_skips_oversized_prompt_state(monkeypatch):
    binding = llama_binding.EngramLlama.__new__(llama_binding.EngramLlama)
    binding._stack = ExitStack()
    binding._ctx = SimpleNamespace(ctx=object())
    monkeypatch.setattr(llama_binding, "MAX_GGUF_PROMPT_STATE_BYTES", 2)
    monkeypatch.setattr(
        llama_binding.llama_cpp, "llama_state_seq_get_size", lambda *_: 3
    )

    assert binding.save_prompt_state() is None


def test_mlx_cancelled_generation_does_not_publish_checkpoint(monkeypatch):
    _install_fake_mlx(monkeypatch, stream_chunks=("part one", "part two"))

    async def exercise():
        active = FakeActiveModel()
        chunks = vlm_runner.stream_mlx_generate(
            active_model=active,
            model_name="local/test",
            max_tokens=8,
            temperature=0,
            top_p=None,
            messages=[{"role": "user", "content": "Cancel me."}],
            images=[],
            stats=GenerationStats(),
            prompt_cache_key="agent",
        )
        assert (await anext(chunks)).text == "part one"
        assert active.prompt_cache is None
        await chunks.aclose()
        assert active.prompt_cache is None

    asyncio.run(exercise())


def test_active_model_unload_and_model_switch_clear_prompt_slot():
    async def exercise():
        with ThreadPoolExecutor(max_workers=1) as executor:
            active = ActiveModel(executor)
            await active.load("first/model", object, backend="lm")
            await active.run(
                setattr,
                active,
                "prompt_cache",
                PromptCacheSlot("agent", "lm", (1, 2), state=[FakeKVCache()]),
            )
            await active.load("second/model", object, backend="lm")
            assert active.prompt_cache is None
            await active.run(
                setattr,
                active,
                "prompt_cache",
                PromptCacheSlot("agent", "lm", (1, 2), state=[FakeKVCache()]),
            )
            await active.unload()
            assert active.prompt_cache is None

    asyncio.run(exercise())


class FakeGGUFModel:
    def __init__(self, *, trim_result=True, prompt_tokens=12):
        self.trim_result = trim_result
        self.prompt_tokens = prompt_tokens
        self.n_tokens = 0
        self.trim_calls = []
        self.eval_calls = []
        self.restore_calls = []
        self.generate_calls = []
        self._model = SimpleNamespace(vocab=object())

    def n_ctx(self):
        return 4096

    def trim_prompt_suffix(self, prefix_tokens):
        self.trim_calls.append(prefix_tokens)
        if self.trim_result:
            self.n_tokens = prefix_tokens
        return self.trim_result

    def reset(self):
        self.n_tokens = 0

    def evaluate_tokens(self, tokens):
        self.eval_calls.append(list(tokens))
        self.n_tokens += len(tokens)

    eval = evaluate_tokens

    def save_prompt_state(self):
        return b"prompt-state"

    def restore_prompt_state(self, state, token_count):
        self.restore_calls.append((state, token_count))
        self.n_tokens = token_count
        return True

    def generate(self, tokens, **kwargs):
        self.generate_calls.append((list(tokens), kwargs))
        if kwargs.get("reset"):
            self.n_tokens = 0
        self.n_tokens += len(tokens)
        yield 99

    def detokenize(self, _tokens, *, special):
        assert special
        return b"x"


def _collect_gguf(model, active, key, prompt_tokens):
    stats = GenerationStats()
    chunks = gguf_runner.generate_gguf(
        model,
        messages=[],
        tools=None,
        max_tokens=1,
        temperature=0,
        top_p=None,
        schema=None,
        stats=stats,
        prompt_cache_key=key,
        active_model=active,
    )
    return list(chunks), stats


def test_gguf_reuses_only_common_prompt_prefix_and_counts_after_eval(monkeypatch):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    old_prompt = (1, 2, 3, 4)
    new_prompt = [1, 2, 3, 5, 6]
    active = SimpleNamespace(prompt_cache=PromptCacheSlot("agent", "gguf", old_prompt))
    model = FakeGGUFModel()
    monkeypatch.setattr(
        gguf_runner, "render_prompt", lambda *_args: ("prompt", new_prompt)
    )
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    chunks, stats = _collect_gguf(model, active, "agent", new_prompt)

    assert [chunk.text for chunk in chunks] == ["x"]
    assert model.trim_calls == [3]
    suffix, options = model.generate_calls[0]
    assert suffix == [5, 6]
    assert not model.eval_calls
    assert options["reset"] is False
    assert stats.prompt_tokens == len(new_prompt)
    assert stats.cached_tokens == 3
    assert stats.cached_tokens < stats.prompt_tokens
    assert active.prompt_cache.tokens == tuple(new_prompt)
    assert active.prompt_cache.state == b"prompt-state"
    assert 99 not in active.prompt_cache.tokens


def test_gguf_identical_prompt_leaves_one_fresh_token(monkeypatch):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    tokens = [1, 2, 3, 4]
    active = SimpleNamespace(
        prompt_cache=PromptCacheSlot("agent", "gguf", tuple(tokens))
    )
    model = FakeGGUFModel()
    monkeypatch.setattr(gguf_runner, "render_prompt", lambda *_args: ("prompt", tokens))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    _, stats = _collect_gguf(model, active, "agent", tokens)

    assert model.trim_calls == [len(tokens) - 1]
    assert model.generate_calls[0][0] == [tokens[-1]]
    assert not model.eval_calls
    assert stats.cached_tokens == len(tokens) - 1


@pytest.mark.parametrize("trim_result", [False, "raise"])
def test_gguf_trim_rejection_falls_back_to_full_cold_prefill(monkeypatch, trim_result):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    tokens = [1, 2, 3, 4, 5]
    active = SimpleNamespace(
        prompt_cache=PromptCacheSlot("agent", "gguf", (1, 2, 3, 7))
    )
    model = FakeGGUFModel(trim_result=trim_result)
    if trim_result == "raise":
        model.trim_prompt_suffix = lambda _prefix: (_ for _ in ()).throw(
            RuntimeError("native trim failed")
        )
    monkeypatch.setattr(gguf_runner, "render_prompt", lambda *_args: ("prompt", tokens))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    _, stats = _collect_gguf(model, active, "agent", tokens)

    assert not model.eval_calls
    assert model.generate_calls[0][0] == tokens
    assert model.generate_calls[0][1]["reset"] is True
    assert stats.cached_tokens == 0
    assert active.prompt_cache.tokens == tuple(tokens)
    assert active.prompt_cache.state == b"prompt-state"


def test_gguf_restores_native_prompt_state_when_trim_is_rejected(monkeypatch):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    old_tokens = (1, 2, 3, 4)
    tokens = [1, 2, 3, 4, 5]
    active = SimpleNamespace(
        prompt_cache=PromptCacheSlot(
            "agent", "gguf", old_tokens, state=b"prior-prompt-state"
        )
    )
    model = FakeGGUFModel(trim_result=False)
    monkeypatch.setattr(gguf_runner, "render_prompt", lambda *_args: ("prompt", tokens))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    _, stats = _collect_gguf(model, active, "agent", tokens)

    assert model.trim_calls == [len(old_tokens)]
    assert model.restore_calls == [(b"prior-prompt-state", len(old_tokens))]
    assert not model.eval_calls
    assert model.generate_calls[0][0] == tokens[-1:]
    assert model.generate_calls[0][1]["reset"] is False
    assert stats.cached_tokens == len(old_tokens)
    assert stats.cached_tokens < stats.prompt_tokens


@pytest.mark.parametrize("key", [None, "", " none ", "other-agent"])
def test_gguf_disabled_or_switched_key_runs_cold(monkeypatch, key):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    tokens = [1, 2, 3, 4]
    active = SimpleNamespace(prompt_cache=PromptCacheSlot("agent", "gguf", (1, 2, 3)))
    model = FakeGGUFModel()
    monkeypatch.setattr(gguf_runner, "render_prompt", lambda *_args: ("prompt", tokens))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    _, stats = _collect_gguf(model, active, key, tokens)

    assert model.trim_calls == []
    assert model.generate_calls[0][0] == tokens
    assert model.generate_calls[0][1]["reset"] is True
    assert stats.cached_tokens == 0
    if key and key.strip().lower() != "none":
        assert active.prompt_cache.key == key
    else:
        assert active.prompt_cache is None


def test_gguf_cancelled_generation_does_not_publish_checkpoint(monkeypatch):
    pytest.importorskip("llama_cpp")
    import llama_cpp

    tokens = [1, 2, 3, 4]
    active = SimpleNamespace(prompt_cache=PromptCacheSlot("agent", "gguf", (1, 2, 3)))
    model = FakeGGUFModel()

    def generate(_tokens, **kwargs):
        model.generate_calls.append((list(_tokens), kwargs))
        yield 99
        yield 100

    model.generate = generate
    monkeypatch.setattr(gguf_runner, "render_prompt", lambda *_args: ("prompt", tokens))
    monkeypatch.setattr(llama_cpp, "llama_vocab_is_eog", lambda *_args: False)

    chunks = gguf_runner.generate_gguf(
        model,
        messages=[],
        tools=None,
        max_tokens=2,
        temperature=0,
        top_p=None,
        schema=None,
        stats=GenerationStats(),
        prompt_cache_key="agent",
        active_model=active,
    )
    assert next(chunks).text == "x"
    assert active.prompt_cache is None
    chunks.close()
    assert active.prompt_cache is None


def test_engram_llama_native_trim_adapter_updates_position():
    pytest.importorskip("llama_cpp")
    from malax.llama_binding import EngramLlama

    calls = []
    model = object.__new__(EngramLlama)
    model._stack = SimpleNamespace(close=lambda: None)
    model._ctx = SimpleNamespace(
        kv_cache_seq_rm=lambda *args: calls.append(args) or True
    )
    model.n_tokens = 9
    model._requires_eval = False

    assert model.trim_prompt_suffix(4)
    assert calls == [(-1, 4, -1)]
    assert model.n_tokens == 4
    assert model._requires_eval is True


def test_engram_llama_native_trim_rejection_keeps_position():
    pytest.importorskip("llama_cpp")
    from malax.llama_binding import EngramLlama

    model = object.__new__(EngramLlama)
    model._stack = SimpleNamespace(close=lambda: None)
    model._ctx = SimpleNamespace(kv_cache_seq_rm=lambda *_args: False)
    model.n_tokens = 9
    model._requires_eval = False

    assert not model.trim_prompt_suffix(4)
    assert model.n_tokens == 9
    assert model._requires_eval is False

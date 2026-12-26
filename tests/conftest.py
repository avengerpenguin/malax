import base64
import gc
from pathlib import Path
import mlx.core as mx

import pytest
from openai import OpenAI
from fastapi.testclient import TestClient

from dataclasses import dataclass

MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
DEFAULT_MAX_TOKENS = 4096
HERE = Path(__file__).parent


def data_uri(name: str, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode((HERE / name).read_bytes()).decode()}"


@pytest.fixture(scope="session")
def server():
    from malax.server import app

    return app


@pytest.fixture(scope="session")
def http_client(server):
    with TestClient(server) as c:
        yield c


@pytest.fixture(scope="session")
def client(http_client):
    return OpenAI(
        api_key="dummy",
        base_url="http://testserver/v1",
        http_client=http_client,
    )


@dataclass
class Result:
    text: str
    truncated: bool
    cached_tokens: int = 0
    input_tokens: int = 0


def _usage_value(usage, name, default=0):
    if usage is None:
        return default
    if isinstance(usage, dict):
        return usage.get(name, default)
    return getattr(usage, name, default)


def _result_usage(usage, input_name, details_name):
    details = _usage_value(usage, details_name, None)
    return (
        _usage_value(usage, input_name) or 0,
        _usage_value(details, "cached_tokens") or 0,
    )


class ResponsesAPI:
    def __init__(self, client):
        self.client = client

    def _content(self, user, image_url):
        if image_url is None:
            return user
        return [
            {"type": "input_text", "text": user},
            {"type": "input_image", "image_url": image_url},
        ]

    def _input(self, user, image_url, history):
        return [
            *[{"role": role, "content": text} for role, text in history or []],
            {"role": "user", "content": self._content(user, image_url)},
        ]

    def create(
        self,
        *,
        user,
        model=MODEL,
        system=None,
        image_url=None,
        history=None,
        max_tokens=DEFAULT_MAX_TOKENS,
        prompt_cache_key="none",
        **sampling,
    ) -> Result:
        kwargs = {"max_output_tokens": max_tokens} if max_tokens is not None else {}
        r = self.client.responses.create(
            model=model,
            instructions=system,
            input=self._input(user, image_url, history),
            prompt_cache_key=prompt_cache_key,
            **kwargs,
            **sampling,
        )
        input_tokens, cached_tokens = _result_usage(
            getattr(r, "usage", None),
            "input_tokens",
            "input_tokens_details",
        )
        return Result(
            text=r.output_text,
            truncated=r.status == "incomplete",
            cached_tokens=cached_tokens,
            input_tokens=input_tokens,
        )

    def stream(
        self,
        *,
        user,
        model=MODEL,
        history=None,
        max_tokens=DEFAULT_MAX_TOKENS,
        prompt_cache_key="none",
        **sampling,
    ) -> str:
        kwargs = {"max_output_tokens": max_tokens} if max_tokens is not None else {}
        events = self.client.responses.create(
            model=model,
            input=self._input(user, None, history),
            stream=True,
            prompt_cache_key=prompt_cache_key,
            **kwargs,
            **sampling,
        )
        return "".join(
            e.delta for e in events if e.type == "response.output_text.delta"
        )


class ChatCompletionsAPI:
    def __init__(self, client):
        self.client = client

    def _messages(self, user, system, image_url, history=None):
        content = (
            user
            if image_url is None
            else [
                {"type": "text", "text": user},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]
        )
        system_msg = [{"role": "system", "content": system}] if system else []
        history_messages = [
            {"role": role, "content": text} for role, text in history or []
        ]
        return [*system_msg, *history_messages, {"role": "user", "content": content}]

    def create(
        self,
        *,
        user,
        model=MODEL,
        system=None,
        image_url=None,
        history=None,
        max_tokens=DEFAULT_MAX_TOKENS,
        prompt_cache_key="none",
        **sampling,
    ) -> Result:
        kwargs = {"max_tokens": max_tokens} if max_tokens is not None else {}
        c = self.client.chat.completions.create(
            model=model,
            messages=self._messages(user, system, image_url, history),
            prompt_cache_key=prompt_cache_key,
            **kwargs,
            **sampling,
        )
        choice = c.choices[0]
        return Result(
            text=choice.message.content,
            truncated=choice.finish_reason == "length",
            cached_tokens=_usage_value(
                _usage_value(getattr(c, "usage", None), "prompt_tokens_details", None),
                "cached_tokens",
            )
            or 0,
            input_tokens=_usage_value(getattr(c, "usage", None), "prompt_tokens") or 0,
        )

    def stream(
        self,
        *,
        user,
        model=MODEL,
        history=None,
        max_tokens=DEFAULT_MAX_TOKENS,
        prompt_cache_key="none",
        **sampling,
    ) -> str:
        kwargs = {"max_tokens": max_tokens} if max_tokens is not None else {}
        chunks = self.client.chat.completions.create(
            model=model,
            messages=self._messages(user, None, None, history),
            stream=True,
            prompt_cache_key=prompt_cache_key,
            **kwargs,
            **sampling,
        )
        return "".join(
            ch.choices[0].delta.content
            for ch in chunks
            if ch.choices and ch.choices[0].delta.content
        )


@pytest.fixture(params=[ResponsesAPI, ChatCompletionsAPI], ids=["responses", "chat"])
def api(request, client):
    return request.param(client)


@pytest.fixture(
    params=[
        # Thinking switched off in template, </think> in prompt
        "mlx-community/Qwen3.5-0.8B-MLX-4bit",
        "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
        # Writes <think> tag itself
        "mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-4bit",
        "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF:Q4_K_M",
        # Doesn't think
        "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
        "bartowski/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M",
        # Uses sliding window RotatingKVCache so reproduces NotImplementedError: RotatingKVCache Quantization NYI
        # In mlx-lm where we cannot set kv_bits on these models
        "mlx-community/gemma-3-1b-it-4bit",
        # Large models used for full coverage, but only when run locally
        pytest.param(
            "unsloth/Muse-Glimmer-1.5-30B-GGUF:Q8_0",
            marks=pytest.mark.local_only,
        ),
        pytest.param(
            "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
            marks=pytest.mark.local_only,
        ),
        pytest.param(
            "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit", marks=pytest.mark.local_only
        ),
    ],
)
def model(request):
    return request.param


@pytest.fixture(autouse=True)
def cleanup_mlx_memory():
    yield
    gc.collect()
    mx.clear_cache()

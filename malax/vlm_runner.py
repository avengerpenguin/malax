"""Text generation, with optional image inputs, via mlx-vlm."""

import copy
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from huggingface_hub.errors import RepositoryNotFoundError
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image

from malax.mlx_runtime import ActiveModel


@dataclass
class GenerationStats:
    tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str | None = None

    def truncated(self, limit: int) -> bool:
        # Prefer the library's own verdict; fall back to comparing against the limit.
        if self.finish_reason is not None:
            return self.finish_reason == "length"
        return self.tokens >= limit


def uses_tools(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> bool:
    return bool(tools) or any(
        m["role"] == "tool" or m.get("tool_calls") for m in messages
    )


def with_image_placeholders(
    messages: list[dict[str, Any]], count: int
) -> list[dict[str, Any]]:
    """Put `count` image parts in the last user message, where HF processor templates expect them."""
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    if not count or not users:
        return messages
    i = users[-1]
    parts = [{"type": "image"}] * count + [
        {"type": "text", "text": messages[i]["content"]}
    ]
    return [*messages[:i], {**messages[i], "content": parts}, *messages[i + 1 :]]


def render_prompt(
    processor: Any,
    config: Any,
    messages: list[dict[str, Any]],
    num_images: int,
    tools: list[dict[str, Any]] | None,
) -> str:
    if not uses_tools(messages, tools):
        return apply_chat_template(processor, config, messages, num_images=num_images)

    # Use the HF template directly, so the tool list and tool-call history are rendered
    # in the model's own syntax rather than relying on mlx_vlm to pass them through.
    renderer = processor if num_images else getattr(processor, "tokenizer", processor)
    return renderer.apply_chat_template(
        with_image_placeholders(messages, num_images),
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
    )


# The largest integer JavaScript (and so most JSON clients) can represent exactly.
MAX_SAFE_INTEGER = 2**53 - 1


def bound_integers(node: Any) -> Any:
    """Cap unbounded integers, so greedy decoding can't loop on digits until max_tokens."""
    if isinstance(node, list):
        return [bound_integers(item) for item in node]
    if not isinstance(node, dict):
        return node

    out = {key: bound_integers(value) for key, value in node.items()}
    types = out.get("type")
    if types == "integer" or (isinstance(types, list) and "integer" in types):
        if "minimum" not in out and "exclusiveMinimum" not in out:
            out["minimum"] = -MAX_SAFE_INTEGER
        if "maximum" not in out and "exclusiveMaximum" not in out:
            out["maximum"] = MAX_SAFE_INTEGER
    return out


def json_logits_processors(processor: Any, schema: dict[str, Any]) -> list[Any]:
    """Constrain decoding to JSON matching `schema`. Built per request, since it tracks the sequence."""
    try:
        # Imported here so the server still starts without llguidance installed.
        from mlx_vlm.structured import build_json_schema_logits_processor

        tokenizer = getattr(processor, "tokenizer", processor)
        return [
            build_json_schema_logits_processor(
                tokenizer, bound_integers(copy.deepcopy(schema))
            )
        ]
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="Structured output needs llguidance: pip install llguidance",
        )


async def stream_mlx_generate(
    *,
    active_model: ActiveModel,
    model_name: str,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    messages: list[dict[str, str]],
    images: list[Image.Image],
    stats: GenerationStats,
    tools: list[dict[str, Any]] | None = None,
    schema: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Stream text deltas; `stats` is filled in as generation goes, and is final once the stream ends."""
    async with active_model.session():
        try:
            model, processor, config = await active_model.load(
                model_name, lambda: (*load(model_name), load_config(model_name))
            )
        except RepositoryNotFoundError:
            # Hugging Face also reports gated or private repos this way (it answers 401 for missing repos too).
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found on Hugging Face or in the local cache",
            )
        prompt = render_prompt(processor, config, messages, len(images), tools)

        extra: dict[str, Any] = {}
        if schema is not None:
            # Compiling the grammar walks the whole vocabulary, so keep it off the event loop.
            extra["logits_processors"] = await active_model.run(
                json_logits_processors, processor, schema
            )

        print(
            f"[{model_name}] starting prompt prefill/generation",
            flush=True,
        )

        chunks = stream_generate(
            model,
            processor,
            prompt,
            images or None,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            verbose=True,
            **extra,
        )

        # Each step runs on the single MLX thread; the lock is held until the stream ends.
        while (chunk := await active_model.run(next, chunks, None)) is not None:
            # Not one chunk per token: mlx_vlm yields an extra result after the loop to flush the
            # detokenizer, so trust its own running count instead of counting chunks.
            stats.tokens = getattr(chunk, "generation_tokens", None) or stats.tokens
            stats.prompt_tokens = (
                getattr(chunk, "prompt_tokens", 0) or stats.prompt_tokens
            )
            stats.finish_reason = (
                getattr(chunk, "finish_reason", None) or stats.finish_reason
            )
            if chunk.text:
                yield chunk.text

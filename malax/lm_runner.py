"""Text-only generation via mlx-lm."""

import copy
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub.errors import RepositoryNotFoundError
import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import generate_step, stream_generate
from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper

from malax.mlx_runtime import ActiveModel, PromptCacheSlot
from malax.vlm_runner import (
    Delta,
    GenerationStats,
    ThinkSplitter,
    json_logits_processors,
    starts_in_reasoning,
)


def render_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    add_generation_prompt: bool = True,
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


MAX_PROMPT_CACHE_BYTES = 256 * 1024**2
_TEMPLATE_TURN_END_TOKENS = ("<end_of_turn>", "<|eot_id|>", "<|im_end|>", "<|eot|>")


@dataclass
class _PreparedPrompt:
    tokens: list[int]
    prefix_tokens: int
    reused_tokens: int
    kv_bits: int | None
    cache: Any
    checkpoint: PromptCacheSlot | None


def _normalize_cache_key(key: str | None) -> str | None:
    if key is None:
        return None
    key = key.strip()
    return None if not key or key.lower() == "none" else key


def _tokenize_prompt(tokenizer: Any, prompt: str) -> list[int]:
    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)
    add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(
        tokenizer.bos_token
    )
    return tokenizer.encode(prompt, add_special_tokens=add_special_tokens)


def _common_prefix_length(first: list[int] | tuple[int, ...], second: list[int]) -> int:
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index
    return min(len(first), len(second))


def _cache_bytes(cache: Any) -> int:
    return sum(
        value.nbytes
        for layer in cache
        for _, value in tree_flatten(layer.state)
        if isinstance(value, mx.array)
    )


def _has_rotating_cache(cache: Any) -> bool:
    if isinstance(cache, RotatingKVCache):
        return True
    children = getattr(cache, "caches", None)
    if children is None and isinstance(cache, (list, tuple)):
        children = cache
    return children is not None and any(
        _has_rotating_cache(child) for child in children
    )


def _kv_cache_bits(cache: Any) -> int | None:
    return None if _has_rotating_cache(cache) else 8


def _add_template_turn_end_tokens(tokenizer: Any, prompt: str) -> None:
    add_eos_token = getattr(tokenizer, "add_eos_token", None)
    if add_eos_token is None:
        return
    for token in _TEMPLATE_TURN_END_TOKENS:
        if token in prompt:
            add_eos_token(token)


def _invalidate_prompt_cache(active_model: ActiveModel, key: str | None) -> None:
    slot = getattr(active_model, "prompt_cache", None)
    if key is None or (slot is not None and (slot.key != key or slot.backend != "lm")):
        active_model.prompt_cache = None


def _prepare_prompt(
    active_model: ActiveModel,
    model: Any,
    tokenizer: Any,
    prompt: str,
    stable_prompt: str,
    key: str,
    report_progress: Any,
) -> _PreparedPrompt:
    tokens = _tokenize_prompt(tokenizer, prompt)
    stable_tokens = _tokenize_prompt(tokenizer, stable_prompt)
    prefix_tokens = min(
        _common_prefix_length(tokens, stable_tokens), max(len(tokens) - 1, 0)
    )

    slot = active_model.prompt_cache
    reused_tokens = 0
    if (
        slot is not None
        and slot.key == key
        and slot.backend == "lm"
        and slot.state is not None
        and len(slot.tokens) <= prefix_tokens
        and tuple(tokens[: len(slot.tokens)]) == slot.tokens
    ):
        try:
            cache = copy.deepcopy(slot.state)
            reused_tokens = len(slot.tokens)
        except Exception:  # noqa: BLE001 - an uncopyable snapshot is a cold-cache miss.
            active_model.prompt_cache = None
            cache = make_prompt_cache(model)
    else:
        cache = make_prompt_cache(model)

    kv_bits = _kv_cache_bits(cache)
    report_progress(reused_tokens, len(tokens))
    missing_prefix = tokens[reused_tokens:prefix_tokens]
    if missing_prefix:
        for _ in generate_step(
            mx.array(missing_prefix),
            model,
            max_tokens=0,
            prompt_cache=cache,
            kv_bits=kv_bits,
            kv_group_size=64,
            prompt_progress_callback=lambda processed, _total: report_progress(
                reused_tokens + processed, len(tokens)
            ),
        ):
            pass
    report_progress(prefix_tokens, len(tokens))

    checkpoint = None
    try:
        cache_size = _cache_bytes(cache)
        if prefix_tokens and 0 < cache_size <= MAX_PROMPT_CACHE_BYTES:
            checkpoint = PromptCacheSlot(
                key=key,
                backend="lm",
                tokens=tuple(tokens[:prefix_tokens]),
                state=copy.deepcopy(cache),
            )
    except Exception:  # noqa: BLE001 - snapshots are optional and bounded.
        checkpoint = None

    return _PreparedPrompt(
        tokens=tokens,
        prefix_tokens=prefix_tokens,
        reused_tokens=reused_tokens,
        kv_bits=kv_bits,
        cache=cache,
        checkpoint=checkpoint,
    )


def _prefix_logits_processors(
    processors: list[Any], prefix_tokens: list[int]
) -> list[Any]:
    prefix = mx.array(prefix_tokens)

    class PrefixProcessor:
        def __init__(self, processor):
            self.processor = processor

        def __call__(self, tokens, logits):
            return self.processor(mx.concatenate([prefix, tokens]), logits)

    return [PrefixProcessor(processor) for processor in processors]


async def stream_lm_generate(
    *,
    active_model: ActiveModel,
    model_name: str,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    messages: list[dict[str, Any]],
    images: list[Any],
    stats: GenerationStats,
    prompt_cache_key: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    schema: dict[str, Any] | None = None,
) -> AsyncGenerator[Delta, None]:
    """Stream text-only MLX-LM deltas and fill in generation statistics."""
    if images:
        raise ValueError("mlx-lm generation does not support image inputs")

    async with active_model.session():
        try:
            model, tokenizer = await active_model.load(
                model_name,
                lambda: load(
                    model_name,
                    tokenizer_config={"trust_remote_code": True},
                ),
                backend="lm",
            )
        except RepositoryNotFoundError:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found on Hugging Face or in the "
                f"local cache",
            )

        cache_key = _normalize_cache_key(prompt_cache_key)
        await active_model.run(_invalidate_prompt_cache, active_model, cache_key)
        try:
            prompt = render_prompt(tokenizer, messages, tools)
            _add_template_turn_end_tokens(tokenizer, prompt)
            splitter = (
                ThinkSplitter(starts_in_reasoning(prompt), prompt)
                if schema is None
                else None
            )

            extra: dict[str, Any] = {}
            if schema is not None:
                # LLGuidance checks the tokenizer's type, not just its attributes.
                hf_tokenizer = (
                    tokenizer._tokenizer
                    if isinstance(tokenizer, TokenizerWrapper)
                    else tokenizer
                )
                extra["logits_processors"] = await active_model.run(
                    json_logits_processors,
                    hf_tokenizer,
                    schema,
                )

            def report_prompt_progress(
                processed_tokens: int, total_tokens: int
            ) -> None:
                print(
                    f"[{model_name}] prompt prefill: {processed_tokens}/{total_tokens} tokens",
                    flush=True,
                )

            prepared = None
            stream_prompt: Any = prompt
            kv_bits = 8
            if cache_key is not None:
                stable_prompt = render_prompt(
                    tokenizer, messages, tools, add_generation_prompt=False
                )
                prepared = await active_model.run(
                    _prepare_prompt,
                    active_model,
                    model,
                    tokenizer,
                    prompt,
                    stable_prompt,
                    cache_key,
                    report_prompt_progress,
                )
                stream_prompt = prepared.tokens[prepared.prefix_tokens :]
                extra["prompt_cache"] = prepared.cache
                kv_bits = prepared.kv_bits
                extra["prompt_progress_callback"] = lambda processed, _total: (
                    report_prompt_progress(
                        prepared.prefix_tokens + processed, len(prepared.tokens)
                    )
                )
                stats.prompt_tokens = len(prepared.tokens)
                stats.cached_tokens = prepared.reused_tokens
                if "logits_processors" in extra:
                    extra["logits_processors"] = await active_model.run(
                        _prefix_logits_processors,
                        extra["logits_processors"],
                        prepared.tokens[: prepared.prefix_tokens],
                    )
            else:
                prompt_cache = await active_model.run(make_prompt_cache, model)
                kv_bits = await active_model.run(_kv_cache_bits, prompt_cache)
                extra["prompt_cache"] = prompt_cache

            print(
                f"[{model_name}] starting prompt prefill/generation",
                flush=True,
            )

            prompt_progress_callback = extra.pop(
                "prompt_progress_callback", report_prompt_progress
            )
            chunks = stream_generate(
                model,
                tokenizer,
                stream_prompt,
                max_tokens=max_tokens,
                sampler=make_sampler(
                    temp=temperature if temperature is not None else 0.0,
                    top_p=top_p if top_p is not None else 0.0,
                ),
                prompt_progress_callback=prompt_progress_callback,
                kv_bits=kv_bits,
                kv_group_size=64,
                **extra,
            )
        finally:
            # A retained setup traceback must not keep the model alive after unload.
            del model

        # Keep MLX work on the single worker and hold the lock until decoding ends.
        try:
            while (chunk := await active_model.run(next, chunks, None)) is not None:
                stats.tokens = getattr(chunk, "generation_tokens", None) or stats.tokens
                stats.prompt_tokens = (
                    len(prepared.tokens)
                    if prepared is not None
                    else getattr(chunk, "prompt_tokens", 0) or stats.prompt_tokens
                )
                stats.finish_reason = (
                    getattr(chunk, "finish_reason", None) or stats.finish_reason
                )
                if chunk.text:
                    for delta in (
                        splitter.feed(chunk.text) if splitter else [Delta(chunk.text)]
                    ):
                        yield delta
        finally:
            with CancelScope(shield=True):
                await active_model.run(chunks.close)

        for delta in splitter.close() if splitter else []:
            yield delta

        if prepared is not None and prepared.checkpoint is not None:
            await active_model.run(
                setattr, active_model, "prompt_cache", prepared.checkpoint
            )

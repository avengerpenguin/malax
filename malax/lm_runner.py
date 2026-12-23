"""Text-only generation via mlx-lm."""

from collections.abc import AsyncGenerator
from typing import Any

from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub.errors import RepositoryNotFoundError
from mlx_lm import load
from mlx_lm.generate import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.tokenizer_utils import TokenizerWrapper

from malax.mlx_runtime import ActiveModel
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
) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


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

        try:
            prompt = render_prompt(tokenizer, messages, tools)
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

            print(
                f"[{model_name}] starting prompt prefill/generation",
                flush=True,
            )

            chunks = stream_generate(
                model,
                tokenizer,
                prompt,
                max_tokens=max_tokens,
                sampler=make_sampler(
                    temp=temperature if temperature is not None else 0.0,
                    top_p=top_p if top_p is not None else 0.0,
                ),
                prompt_progress_callback=report_prompt_progress,
                kv_bits=8,  # start at 8; drop to 4 for huge contexts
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
                    getattr(chunk, "prompt_tokens", 0) or stats.prompt_tokens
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

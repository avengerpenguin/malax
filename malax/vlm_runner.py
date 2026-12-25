"""Text generation, with optional image inputs, via mlx-vlm."""

import json
from collections.abc import AsyncGenerator, Iterator
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub.errors import RepositoryNotFoundError
from mlx_vlm import load, stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config
from PIL import Image

from malax.mlx_runtime import ActiveModel

# Inline reasoning delimiters used by models (e.g. Qwen3.x) without a separate reasoning channel.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
MESSAGE_START = "<|start|>"
MESSAGE_OPEN = "<|message|>"
MESSAGE_END = "<|eom|>"
_MESSAGE_TOKENS = (MESSAGE_START, MESSAGE_OPEN, MESSAGE_END)


@dataclass(frozen=True)
class Delta:
    """A piece of generated text, tagged as either reasoning or answer."""

    text: str
    reasoning: bool = False


def _partial_tag(text: str, tag: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of `tag`."""
    for size in range(min(len(text), len(tag) - 1), 0, -1):
        if text.endswith(tag[:size]):
            return size
    return 0


class ThinkSplitter:
    """Split streamed text into reasoning and answer, dropping the think tags themselves.

    Works on a buffer rather than single chunks, so a tag split across chunks is still found.
    Whitespace at the start of each section is trimmed, since templates pad around the tags.
    """

    def __init__(self, in_reasoning: bool, prompt: str = ""):
        self.in_reasoning = in_reasoning
        self.pending = ""
        self.in_header = False
        self.header = ""
        if prompt:
            start = prompt.rfind(MESSAGE_START)
            message = prompt.rfind(MESSAGE_OPEN)
            if start > message:
                self.header = prompt[start + len(MESSAGE_START) :].strip()
                self.in_header = self.header.startswith("assistant")
        self.trim = True

    def feed(self, text: str) -> Iterator[Delta]:
        self.pending += text

        while True:
            if self.in_header:
                found = self.pending.find(MESSAGE_OPEN)
                if found == -1:
                    keep = _partial_tag(self.pending, MESSAGE_OPEN)
                    self.header += self.pending[: len(self.pending) - keep]
                    self.pending = self.pending[len(self.pending) - keep :]
                    return
                self.header += self.pending[:found]
                self.pending = self.pending[found + len(MESSAGE_OPEN) :]
                self.in_header = False
                self.in_reasoning = _is_self_recipient(self.header)
                self.header = ""
                self.trim = True
                continue

            structural = [
                (self.pending.find(token), token)
                for token in (*_MESSAGE_TOKENS, THINK_OPEN, THINK_CLOSE)
            ]
            structural = [(index, token) for index, token in structural if index >= 0]
            if structural:
                found, tag = min(structural, key=lambda item: item[0])
                yield from self._emit(self.pending[:found])
                self.pending = self.pending[found + len(tag) :]
                if tag == MESSAGE_START:
                    self.in_header = True
                    self.header = ""
                elif tag == MESSAGE_END:
                    self.in_reasoning = False
                    self.trim = True
                else:
                    self.in_reasoning = tag == THINK_OPEN
                    self.trim = True
                continue

            tokens = (*_MESSAGE_TOKENS, THINK_OPEN, THINK_CLOSE)
            keep = max(_partial_tag(self.pending, token) for token in tokens)
            yield from self._emit(self.pending[: len(self.pending) - keep])
            self.pending = self.pending[len(self.pending) - keep :]
            return

    def close(self) -> Iterator[Delta]:
        if self.in_header:
            self.header += self.pending
            self.pending = ""
            return
        yield from self._emit(self.pending)
        self.pending = ""

    def _emit(self, text: str) -> Iterator[Delta]:
        if self.trim:
            text = text.lstrip()
        if text:
            self.trim = False
            yield Delta(text, self.in_reasoning)


def _is_self_recipient(header: str) -> bool:
    header = header.strip()
    if header.startswith("assistantto=self"):
        return True
    if header.startswith("assistant"):
        header = header[len("assistant") :].lstrip()
    return any(part == "to=self" for part in header.split())


def starts_in_reasoning(prompt: str) -> bool:
    """Thinking templates open the think block in the prompt, so generation starts mid-reasoning."""
    return prompt.rstrip().endswith(THINK_OPEN)


@dataclass
class GenerationStats:
    tokens: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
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
        return apply_chat_template(
            processor, config, messages, num_images=num_images, enable_thinking=False
        )

    # Use the HF template directly, so the tool list and tool-call history are rendered
    # in the model's own syntax rather than relying on mlx_vlm to pass them through.
    renderer = processor if num_images else getattr(processor, "tokenizer", processor)
    return renderer.apply_chat_template(
        with_image_placeholders(messages, num_images),
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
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


# Keep the expensive vocabulary conversion only as long as its tokenizer lives.
_guidance_tokenizers: WeakKeyDictionary = WeakKeyDictionary()


def json_logits_processors(processor: Any, schema: dict[str, Any]) -> list[Any]:
    """Constrain decoding to JSON matching `schema`. Built per request, since it tracks the sequence."""
    try:
        # Imported here so the server still starts without llguidance installed.
        from llguidance import JsonCompiler
        from llguidance.hf import from_tokenizer
        from mlx_vlm.structured import LLGuidanceLogitsProcessor

        tokenizer = getattr(processor, "tokenizer", processor)
        if (guidance_tokenizer := _guidance_tokenizers.get(tokenizer)) is None:
            guidance_tokenizer = _guidance_tokenizers[tokenizer] = from_tokenizer(
                tokenizer
            )
        grammar = JsonCompiler(separators=(", ", ": "), whitespace_pattern="").compile(
            json.dumps(bound_integers(schema))
        )
        return [LLGuidanceLogitsProcessor(grammar, guidance_tokenizer)]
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
) -> AsyncGenerator[Delta, None]:
    """Stream tagged text deltas; `stats` is filled in as generation goes, and is final once the stream ends."""
    async with active_model.session():
        try:
            model, processor, config = await active_model.load(
                model_name,
                lambda: (*load(model_name), load_config(model_name)),
                backend="vlm",
            )
        except RepositoryNotFoundError:
            # Hugging Face also reports gated or private repos this way (it answers 401 for missing repos too).
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found on Hugging Face or in the local cache",
            )
        prompt = render_prompt(processor, config, messages, len(images), tools)
        # A JSON grammar forbids think tags, so constrained output is always answer.
        splitter = (
            ThinkSplitter(starts_in_reasoning(prompt), prompt)
            if schema is None
            else None
        )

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
            kv_bits=8,  # start at 8; drop to 4 for huge contexts
            kv_group_size=64,
            verbose=True,
            **extra,
        )
        del model

        # Each step runs on the single MLX thread; the lock is held until the stream ends.
        try:
            while (chunk := await active_model.run(next, chunks, None)) is not None:
                # mlx_vlm yields an extra result to flush the detokenizer, so trust its count.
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

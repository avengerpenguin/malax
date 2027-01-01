"""Text generation, with optional image inputs, via mlx-vlm."""

import copy
import importlib
import json
from collections.abc import AsyncGenerator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import mlx.core as mx
from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub import snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
from mlx.utils import tree_flatten
from mlx_vlm import load, stream_generate
from mlx_vlm.generate import PromptCacheState
from mlx_vlm.models.cache import make_prompt_cache
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config, should_add_special_tokens
from PIL import Image

from malax.mlx_runtime import ActiveModel

# Inline reasoning delimiters used by models (e.g. Qwen3.x) without a separate reasoning channel.
THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
MESSAGE_START = "<|start|>"
MESSAGE_OPEN = "<|message|>"
MESSAGE_END = "<|eom|>"
_MESSAGE_TOKENS = (MESSAGE_START, MESSAGE_OPEN, MESSAGE_END)
OFFLOAD_CACHE_DIR = Path.home() / ".cache" / "mlx-vlm-offloaded"
MAX_PROMPT_CACHE_BYTES = 256 * 1024**2
_TEMPLATE_TURN_END_TOKENS = ("<end_of_turn>", "<|eot_id|>", "<|im_end|>", "<|eot|>")


def _prepare_external_ple_model(source_path: Path, target_path: Path) -> None:
    for module_name in (
        "mlx_vlm.models.qwen4_exp.ple_storage",
        "mlx_vlm.models.qwen4.ple_storage",
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name and not module_name.startswith(
                f"{error.name}."
            ):
                raise
            continue
        prepare = getattr(module, "prepare_external_ple_model", None)
        if prepare is None:
            raise RuntimeError(
                f"{module_name} does not provide prepare_external_ple_model"
            )
        prepare(source_path, target_path)
        return

    raise RuntimeError(
        "This model contains Qwen n-gram embeddings, but the installed mlx-vlm "
        "does not provide Qwen PLE offloading support. Upgrade mlx-vlm."
    )


def resolve_model_path(model_name: str) -> str:
    """
    Resolves a HF repo ID (or local path) and prepares an external PLE/n-gram
    offloaded directory if the model uses an n-gram table.
    """
    # Local model directories should remain loadable without a Hugging Face lookup.
    model_path = Path(model_name).expanduser()
    local_dir = (
        model_path
        if model_path.is_dir()
        else Path(snapshot_download(repo_id=model_name))
    )

    # 2. Check if this model actually has n-gram shards
    index_file = local_dir / "model.safetensors.index.json"
    if not index_file.exists():
        return str(local_dir)

    weight_map = json.loads(index_file.read_text()).get("weight_map", {})
    has_ngram = any("ngram_embedding" in key.lower() for key in weight_map)
    if not has_ngram:
        return str(local_dir)

    # 3. Build a deterministic cache directory name tied to the HF commit hash
    safe_name = str(model_name).replace("/", "--")
    commit_hash = local_dir.name
    offloaded_dir = OFFLOAD_CACHE_DIR / f"{safe_name}--{commit_hash}"

    # 4. Prepare the memory-mapped view once if not already built
    if not (offloaded_dir / "config.json").exists():
        print(f"[{model_name}] Preparing SSD offloaded n-gram view...", flush=True)
        offloaded_dir.mkdir(parents=True, exist_ok=True)
        _prepare_external_ple_model(local_dir, offloaded_dir)

    return str(offloaded_dir)


def _normalize_cache_key(key: str | None) -> str | None:
    if key is None:
        return None
    key = key.strip()
    return None if not key or key.lower() == "none" else key


def _tokenize_prompt(processor: Any, config: Any, prompt: str) -> list[int]:
    tokenizer = getattr(processor, "tokenizer", processor)
    add_special_tokens = should_add_special_tokens(
        config.get("model_type", "")
        if isinstance(config, dict)
        else getattr(config, "model_type", ""),
        processor,
    )
    return list(tokenizer.encode(prompt, add_special_tokens=add_special_tokens))


def _common_prefix_length(first: list[int] | tuple[int, ...], second: list[int]) -> int:
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index
    return min(len(first), len(second))


def _cache_bytes(cache: Any) -> int:
    return sum(
        value.nbytes
        for layer in cache
        for _, value in tree_flatten(
            (getattr(layer, "state", None), getattr(layer, "meta_state", None))
        )
        if isinstance(value, mx.array)
    )


def _has_rotating_cache(cache: Any) -> bool:
    if type(cache).__name__ in {"RotatingKVCache", "BufferedRotatingKVCache"}:
        return True
    children = getattr(cache, "caches", None)
    if children is None and isinstance(cache, (list, tuple)):
        children = cache
    return children is not None and any(
        _has_rotating_cache(child) for child in children
    )


def _cache_layers(cache: Any) -> Iterator[Any]:
    for layer in cache:
        children = getattr(layer, "caches", None)
        if children is None and isinstance(layer, (list, tuple)):
            children = layer
        if children is None:
            yield layer
        else:
            yield from _cache_layers(children)


def _cache_is_trimmable(cache: Any) -> bool:
    layers = list(_cache_layers(cache))
    return bool(layers) and all(
        callable(getattr(layer, "is_trimmable", None)) and layer.is_trimmable()
        for layer in layers
    )


def _kv_cache_bits(cache: Any) -> int | None:
    return None if _has_rotating_cache(cache) else 8


def _cache_fully_retained(cache: Any) -> bool:
    children = getattr(cache, "caches", None)
    if children is not None:
        return all(_cache_fully_retained(child) for child in children)
    start_position = getattr(cache, "start_position", None)
    if start_position is not None:
        return int(start_position) == 0
    max_size = getattr(cache, "max_size", None)
    if max_size is not None:
        return int(getattr(cache, "offset", 0) or 0) <= int(max_size)
    return True


def _cache_trim_amount(cache: Any, prefix_tokens: int) -> int | None:
    raw_offsets = [getattr(layer, "offset", None) for layer in cache]
    if not raw_offsets or any(offset is None for offset in raw_offsets):
        return None
    offsets = [int(offset or 0) for offset in raw_offsets]
    if offsets and min(offsets) < prefix_tokens:
        return None
    cached_tokens = max(offsets, default=0)
    tokens_to_drop = max(0, cached_tokens - prefix_tokens)
    if tokens_to_drop and not all(
        callable(getattr(layer, "is_trimmable", None))
        and layer.is_trimmable()
        and _cache_fully_retained(layer)
        for layer in cache
    ):
        return None
    return tokens_to_drop


def _cache_exact_reuse_possible(cache: Any, token_count: int) -> bool:
    layers = list(_cache_layers(cache))
    offsets = [
        int(offset)
        for layer in layers
        if (offset := getattr(layer, "offset", None)) is not None
    ]
    return (
        bool(offsets)
        and all(offset == token_count for offset in offsets)
        and all(_cache_fully_retained(layer) for layer in layers)
    )


def _trim_cache(cache: Any, tokens_to_drop: int) -> bool:
    if not tokens_to_drop:
        return True
    for layer in cache:
        trim = getattr(layer, "trim", None)
        if trim is None:
            return False
        trim(tokens_to_drop)
    return True


def _invalidate_prompt_cache(active_model: ActiveModel, key: str | None) -> None:
    slot = getattr(active_model, "prompt_cache", None)
    if key is None or (slot is not None and (slot.key != key or slot.backend != "vlm")):
        active_model.prompt_cache = None


@dataclass
class _PreparedPrompt:
    tokens: list[int]
    stable_tokens: list[int]
    prefix_tokens: int
    reused_tokens: int
    prior_cached_tokens: int
    cache: Any
    cache_state: PromptCacheState | None
    kv_bits: int | None
    checkpoint_slot: Any | None = None
    prefilled: bool = False


def _prepare_prompt(
    active_model: ActiveModel,
    model: Any,
    processor: Any,
    config: Any,
    prompt: str,
    stable_prompt: str,
    key: str | None,
) -> _PreparedPrompt:
    tokens = _tokenize_prompt(processor, config, prompt)
    stable_tokens = _tokenize_prompt(processor, config, stable_prompt)
    prefix_tokens = min(
        _common_prefix_length(tokens, stable_tokens), max(len(tokens) - 1, 0)
    )

    slot = getattr(active_model, "prompt_cache", None)
    cache_state = PromptCacheState() if key is not None else None
    reused_tokens = 0
    cache = None
    if (
        key is not None
        and slot is not None
        and slot.key == key
        and slot.backend == "vlm"
        and slot.state is not None
        and len(slot.tokens) <= prefix_tokens
        and tuple(tokens[: len(slot.tokens)]) == slot.tokens
    ):
        try:
            cache = copy.deepcopy(slot.state)
            reused_tokens = len(slot.tokens)
            can_trim = _cache_trim_amount(cache, reused_tokens) is not None
            exact_state = _cache_exact_reuse_possible(cache, reused_tokens)
            if can_trim or exact_state:
                cache_state.cache = cache
                cache_state.token_ids = list(slot.tokens)
            else:
                cache = None
        except Exception:  # noqa: BLE001 - an uncopyable snapshot is a cold-cache miss.
            active_model.prompt_cache = None
            cache = None

    if cache is None or not reused_tokens:
        cache = make_prompt_cache(model.language_model)
        if cache_state is not None:
            cache_state.cache = None
            cache_state.token_ids = None

    return _PreparedPrompt(
        tokens=tokens,
        stable_tokens=stable_tokens,
        prefix_tokens=prefix_tokens,
        reused_tokens=reused_tokens,
        prior_cached_tokens=reused_tokens,
        cache=cache,
        cache_state=cache_state,
        kv_bits=_kv_cache_bits(cache),
    )


def _prefill_stable_prompt(
    key: str,
    model: Any,
    processor: Any,
    stable_prompt: str,
    prepared: _PreparedPrompt,
) -> _PreparedPrompt:
    cache_state = prepared.cache_state
    if cache_state is None:
        return prepared

    chunks = stream_generate(
        model,
        processor,
        stable_prompt,
        max_tokens=0,
        temperature=0.0,
        top_p=1.0,
        prompt_cache=prepared.cache,
        prompt_cache_state=cache_state,
        kv_bits=prepared.kv_bits,
        kv_group_size=64,
        verbose=False,
    )
    results = []
    try:
        results.extend(chunks)
    finally:
        chunks.close()

    if (
        not results
        or getattr(results[-1], "prompt_tokens", None) != len(prepared.stable_tokens)
        or not _cache_exact_reuse_possible(prepared.cache, len(prepared.stable_tokens))
    ):
        prepared.cache = make_prompt_cache(model.language_model)
        prepared.cache_state = PromptCacheState()
        prepared.reused_tokens = 0
        prepared.prior_cached_tokens = 0
        return prepared

    cache_state.update(prepared.stable_tokens, prepared.cache)
    prepared.reused_tokens = len(prepared.stable_tokens)
    prepared.prefilled = True
    prepared.checkpoint_slot = _make_prompt_cache_slot(
        key=key,
        cache=prepared.cache,
        tokens=prepared.stable_tokens,
        prefix_tokens=len(prepared.stable_tokens),
        full_tokens=prepared.stable_tokens,
    )
    return prepared


def _make_prompt_cache_slot(
    key: str,
    cache: Any,
    tokens: list[int],
    prefix_tokens: int,
    full_tokens: list[int] | None = None,
) -> Any | None:
    if not prefix_tokens:
        return None
    try:
        checkpoint = copy.deepcopy(cache)
        tokens_to_drop = _cache_trim_amount(checkpoint, prefix_tokens)
        checkpoint_tokens = tokens[:prefix_tokens]
        if tokens_to_drop is None or not _trim_cache(checkpoint, tokens_to_drop):
            checkpoint = copy.deepcopy(cache)
            if full_tokens is None or not _cache_exact_reuse_possible(
                checkpoint, len(full_tokens)
            ):
                return None
            checkpoint_tokens = full_tokens
        cache_size = _cache_bytes(checkpoint)
        if not 0 < cache_size <= MAX_PROMPT_CACHE_BYTES:
            return None
        from malax.mlx_runtime import PromptCacheSlot

        return PromptCacheSlot(
            key=key,
            backend="vlm",
            tokens=tuple(checkpoint_tokens),
            state=checkpoint,
        )
    except Exception:  # noqa: BLE001 - cache snapshots are optional and bounded.
        return None


def _add_template_turn_end_tokens(tokenizer: Any, prompt: str) -> None:
    criteria = getattr(tokenizer, "stopping_criteria", None)
    convert_token = getattr(tokenizer, "convert_tokens_to_ids", None)
    if criteria is None or not callable(convert_token):
        return
    for token in _TEMPLATE_TURN_END_TOKENS:
        if token in prompt:
            token_id = convert_token(token)
            if (
                isinstance(token_id, int)
                and token_id != getattr(tokenizer, "unk_token_id", None)
                and token_id not in criteria.eos_token_ids
            ):
                criteria.add_eos_token_ids(token_id)


def _prefix_logits_processors(
    processors: list[Any], prefix_tokens: list[int]
) -> list[Any]:
    prefix = mx.array(prefix_tokens)

    class PrefixProcessor:
        def __init__(self, processor):
            self.processor = processor

        def __call__(self, tokens, logits):
            prompt_prefix = (
                prefix
                if tokens.ndim == 1
                else mx.broadcast_to(prefix, (*tokens.shape[:-1], prefix.shape[-1]))
            )
            return self.processor(
                mx.concatenate([prompt_prefix, tokens], axis=-1), logits
            )

    return [PrefixProcessor(processor) for processor in processors]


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
    *,
    add_generation_prompt: bool = True,
) -> str:
    if not uses_tools(messages, tools):
        return apply_chat_template(
            processor,
            config,
            messages,
            add_generation_prompt=add_generation_prompt,
            num_images=num_images,
            enable_thinking=False,
        )

    # Use the HF template directly, so the tool list and tool-call history are rendered
    # in the model's own syntax rather than relying on mlx_vlm to pass them through.
    renderer = processor if num_images else getattr(processor, "tokenizer", processor)
    return renderer.apply_chat_template(
        with_image_placeholders(messages, num_images),
        tools=tools or None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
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
    prompt_cache_key: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    schema: dict[str, Any] | None = None,
) -> AsyncGenerator[Delta, None]:
    """Stream tagged text deltas and fill `stats` as generation proceeds."""
    async with active_model.session():
        try:

            def load_model():
                resolved_path = resolve_model_path(model_name)
                return (*load(resolved_path), load_config(resolved_path))

            model, processor, config = await active_model.load(
                model_name,
                load_model,
                backend="vlm",
            )
        except RepositoryNotFoundError:
            raise HTTPException(
                status_code=404,
                detail=f"Model '{model_name}' not found on Hugging Face or in the local cache",
            )
        try:
            cache_key = _normalize_cache_key(prompt_cache_key) if not images else None
            await active_model.run(_invalidate_prompt_cache, active_model, cache_key)
            prompt = render_prompt(processor, config, messages, len(images), tools)
            await active_model.run(
                _add_template_turn_end_tokens,
                getattr(processor, "tokenizer", processor),
                prompt,
            )
            prepared = None
            if images:
                prompt_cache = await active_model.run(
                    make_prompt_cache, model.language_model
                )
                kv_bits = await active_model.run(_kv_cache_bits, prompt_cache)
                prompt_cache_state = None
            else:
                stable_prompt = render_prompt(
                    processor,
                    config,
                    messages,
                    0,
                    tools,
                    add_generation_prompt=False,
                )
                prepared = await active_model.run(
                    _prepare_prompt,
                    active_model,
                    model,
                    processor,
                    config,
                    prompt,
                    stable_prompt,
                    cache_key,
                )
                if cache_key is not None and not _cache_is_trimmable(prepared.cache):
                    prepared = await active_model.run(
                        _prefill_stable_prompt,
                        cache_key,
                        model,
                        processor,
                        stable_prompt,
                        prepared,
                    )
                    await active_model.run(
                        setattr,
                        active_model,
                        "prompt_cache",
                        prepared.checkpoint_slot,
                    )
                prompt_cache = prepared.cache
                prompt_cache_state = prepared.cache_state
                kv_bits = prepared.kv_bits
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
                if prepared is not None and prepared.reused_tokens:
                    extra["logits_processors"] = await active_model.run(
                        _prefix_logits_processors,
                        extra["logits_processors"],
                        prepared.tokens[: prepared.reused_tokens],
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
                prompt_cache=prompt_cache,
                kv_bits=kv_bits,  # start at 8; drop to 4 for huge contexts
                kv_group_size=64,
                verbose=True,
                **(
                    {"prompt_cache_state": prompt_cache_state}
                    if prompt_cache_state is not None
                    else {}
                ),
                **extra,
            )
        except BaseException:
            del model
            raise
        del model

        # Each step runs on the single MLX thread; the lock is held until the stream ends.
        try:
            while (chunk := await active_model.run(next, chunks, None)) is not None:
                # mlx_vlm yields an extra result to flush the detokenizer, so trust its count.
                stats.tokens = getattr(chunk, "generation_tokens", None) or stats.tokens
                stats.prompt_tokens = (
                    getattr(chunk, "prompt_tokens", 0) or stats.prompt_tokens
                )
                cached_tokens = getattr(chunk, "cached_tokens", 0) or 0
                if prepared is not None and prepared.prefilled:
                    cached_tokens = min(cached_tokens, prepared.prior_cached_tokens)
                stats.cached_tokens = cached_tokens or stats.cached_tokens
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

        if (
            cache_key is not None
            and prepared is not None
            and not prepared.prefilled
            and prepared.cache_state is not None
            and prepared.cache_state.cache is not None
        ):
            checkpoint = await active_model.run(
                _make_prompt_cache_slot,
                cache_key,
                prepared.cache_state.cache,
                prepared.tokens,
                prepared.prefix_tokens,
            )
            if checkpoint is not None:
                await active_model.run(
                    setattr, active_model, "prompt_cache", checkpoint
                )

        for delta in splitter.close() if splitter else []:
            yield delta

"""Text-only GGUF inference on the shared model worker."""

import json
import re
from codecs import getincrementaldecoder
from collections.abc import AsyncGenerator, Generator, Iterable
from contextlib import closing
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import HFValidationError, validate_repo_id

from malax.mlx_runtime import ActiveModel, PromptCacheSlot
from malax.vlm_runner import (
    Delta,
    GenerationStats,
    ThinkSplitter,
    bound_integers,
    starts_in_reasoning,
)

if TYPE_CHECKING:
    from llama_cpp import Llama

_QUANT = re.compile(r"(?:UD-)?[A-Za-z0-9][A-Za-z0-9_]*", re.IGNORECASE)
_SHARD = re.compile(r"-(?P<index>[0-9]+)-of-(?P<count>[0-9]+)$")
_PROJECTOR = re.compile(r"(?:^|[-_.])mmproj(?:[-_.]|$)", re.IGNORECASE)
_SIDECAR = re.compile(
    r"(?:^|[-_.])(?:adapter|draft|mtp|projector|vision[-_]projector)(?:[-_.]|$)",
    re.IGNORECASE,
)
_DEFAULT_QUANTS = ("Q4_K_M", "Q4_K", "Q8_0")


def parse_gguf_model_id(model_name: str) -> tuple[str, str] | None:
    """Return (repo, selector), allowing repository-only default selection."""
    repo, separator, quant = model_name.partition(":")
    if repo.count("/") != 1:
        if separator:
            raise HTTPException(
                400, "Expected a Hugging Face model ID of the form owner/repo[:tag]"
            )
        return None
    try:
        validate_repo_id(repo)
    except HFValidationError as exc:
        if not separator:
            return None
        raise HTTPException(
            400, "Invalid Hugging Face repository ID in model identifier"
        ) from exc
    return repo, quant if separator else ""


def gguf_file_quant(filename: str) -> str | None:
    """Extract the selector suffix of a standalone GGUF weight file."""
    path = PurePosixPath(filename)
    stem = path.stem
    if (
        path.suffix.casefold() != ".gguf"
        or _SHARD.search(stem)
        or _is_gguf_sidecar(stem)
    ):
        return None
    prefix, _, quant = stem.rpartition("-")
    if prefix and _QUANT.fullmatch(quant):
        if prefix.casefold().endswith("-ud"):
            prefix = prefix[:-3]
            if not prefix:
                return None
            quant = f"UD-{quant}"
        return quant
    return None


def _is_gguf_sidecar(stem: str) -> bool:
    return bool(_PROJECTOR.search(stem) or _SIDECAR.search(stem))


def _is_gguf_weight_file(filename: str) -> bool:
    path = PurePosixPath(filename)
    return path.suffix.casefold() == ".gguf" and not _is_gguf_sidecar(path.stem)


def _matches_selector(filename: str, selector: str) -> bool:
    """Match a literal llama.cpp tag token, not a regular expression."""
    haystack = filename.casefold()
    needle = selector.casefold()
    offset = 0
    while (index := haystack.find(needle, offset)) >= 0:
        end = index + len(needle)
        if (index == 0 or haystack[index - 1] in "-./") and (
            end == len(haystack) or haystack[end] in "-."
        ):
            return True
        offset = index + 1
    return False


def gguf_weight_files(
    filenames: Iterable[str],
) -> list[tuple[str | None, tuple[str, ...]]]:
    """Return model GGUF selectors and standalone or complete split weight files."""
    candidates: list[tuple[int, str | None, tuple[str, ...]]] = []
    shard_groups: dict[
        tuple[str, str, int], tuple[int, str | None, dict[int, str] | None]
    ] = {}

    for order, filename in enumerate(filenames):
        path = PurePosixPath(filename)
        stem = path.stem
        shard = _SHARD.search(stem) if _is_gguf_weight_file(filename) else None
        if shard:
            base_stem = stem[: shard.start()]
            quant = gguf_file_quant(f"{base_stem}.gguf")
            if len(shard.group("index")) != 5 or len(shard.group("count")) != 5:
                continue
            index = int(shard.group("index"))
            count = int(shard.group("count"))
            if count < 2 or index > count:
                continue

            key = (path.parent.as_posix(), base_stem, count)
            group = shard_groups.get(key)
            if group is None:
                shard_groups[key] = (order, quant, {index: filename})
            else:
                first_order, group_quant, shards = group
                if shards is None or index in shards:
                    shard_groups[key] = (first_order, group_quant, None)
                else:
                    shards[index] = filename
            continue

        if _is_gguf_weight_file(filename):
            candidates.append((order, gguf_file_quant(filename), (filename,)))

    for (_, _, count), (order, quant, shards) in shard_groups.items():
        if shards is None or len(shards) != count:
            continue
        if any(index not in shards for index in range(1, count + 1)):
            continue
        candidates.append(
            (order, quant, tuple(shards[index] for index in range(1, count + 1)))
        )

    return [
        (selector, files)
        for _, selector, files in sorted(candidates, key=lambda item: item[0])
    ]


def list_gguf_weight_files(repo: str) -> list[tuple[str | None, tuple[str, ...]]]:
    """List complete model weight sets, translating Hugging Face errors for routes."""
    try:
        return gguf_weight_files(list_repo_files(repo))
    except GatedRepoError as exc:
        raise HTTPException(
            403,
            f"Access to gated GGUF repository '{repo}' is restricted; accept its license and authenticate with Hugging Face",
        ) from exc
    except RepositoryNotFoundError as exc:
        raise HTTPException(404, f"Hugging Face repository '{repo}' not found") from exc
    except (HfHubHTTPError, OSError, RuntimeError) as exc:
        raise HTTPException(502, f"Could not list GGUF weights in '{repo}'") from exc


def select_gguf_weight_files(
    weight_sets: list[tuple[str | None, tuple[str, ...]]], selector: str = ""
) -> tuple[str, ...] | None:
    """Choose the first matching file set, or llama.cpp's default quant preference."""
    if selector:
        return next(
            (
                files
                for _, files in weight_sets
                if any(_matches_selector(filename, selector) for filename in files)
            ),
            None,
        )

    for preferred in _DEFAULT_QUANTS:
        preferred_set = next(
            (
                files
                for _, files in weight_sets
                if any(_matches_selector(filename, preferred) for filename in files)
            ),
            None,
        )
        if preferred_set is not None:
            return preferred_set
    return weight_sets[0][1] if weight_sets else None


def load_gguf(repo: str, quant: str = "") -> "Llama":
    try:
        from malax.llama_binding import BindingConfigurationError, EngramLlama
    except (ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(
            501, "GGUF support requires a working llama-cpp-python install"
        ) from exc

    selector = quant
    try:
        filenames = select_gguf_weight_files(list_gguf_weight_files(repo), selector)
        if filenames is None:
            detail = (
                f"No GGUF weight file matching tag '{selector}' in '{repo}'"
                if selector
                else f"No GGUF model weights found in '{repo}'"
            )
            raise HTTPException(404, detail)
        if len(filenames) > 1:
            snapshot_path = snapshot_download(
                repo_id=repo, allow_patterns=list(filenames)
            )
            path = str(Path(snapshot_path).joinpath(*PurePosixPath(filenames[0]).parts))
        else:
            path = hf_hub_download(repo_id=repo, filename=filenames[0])
    except GatedRepoError as exc:
        raise HTTPException(
            403,
            f"Access to gated GGUF repository '{repo}' is restricted; accept its license and authenticate with Hugging Face",
        ) from exc
    except RepositoryNotFoundError as exc:
        raise HTTPException(404, f"GGUF repository '{repo}' not found") from exc
    except (HfHubHTTPError, OSError, RuntimeError) as exc:
        raise HTTPException(502, f"Could not resolve GGUF weights in '{repo}'") from exc

    try:
        return EngramLlama(
            model_path=path,
            n_gpu_layers=-1,
            n_ctx=65_536,
            use_mmap=True,
            use_mlock=False,
            verbose=False,
        )
    except BindingConfigurationError as exc:
        raise HTTPException(
            501, f"Installed llama-cpp-python cannot configure GGUF loading: {exc}"
        ) from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(
            500, f"Could not load GGUF weights '{filenames[0]}'"
        ) from exc


def render_prompt(
    model: "Llama",
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
) -> tuple[str, list[int]]:
    from jinja2 import TemplateError
    from transformers.utils.chat_template_utils import render_jinja_template

    template = model.metadata.get("tokenizer.chat_template") or model.metadata.get(
        "tokenizer.chat_template.default"
    )
    if not template:
        raise HTTPException(400, "GGUF model has no embedded chat template")

    architecture = str(model.metadata.get("general.architecture", "")).lower()
    if architecture == "gemma3" or "<start_of_turn>" in template:
        messages = _gemma_messages(messages, tools)
        tools = None

    def special_token(token: int) -> str:
        return (
            model.detokenize([token], special=True).decode("utf-8")
            if token >= 0
            else ""
        )

    bos = special_token(model.token_bos())
    try:
        (prompt,), _ = render_jinja_template(
            conversations=[messages],
            chat_template=template,
            tools=tools,
            add_generation_prompt=True,
            bos_token=bos,
            eos_token=special_token(model.token_eos()),
            enable_thinking=False,
        )
    except (TemplateError, ValueError) as exc:
        raise HTTPException(400, f"Could not render GGUF chat template: {exc}") from exc

    tokens = model.tokenize(
        prompt.encode("utf-8"),
        add_bos=not (bos and prompt.startswith(bos)),
        special=True,
    )
    return prompt, tokens


def _gemma_messages(
    messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
) -> list[dict[str, str]]:
    tool_prompt = ""
    if tools:
        descriptions = []
        for tool in tools:
            function = tool["function"]
            descriptions.append(
                f"- {function['name']}: {function.get('description', '')}\n"
                f"  Parameters: {json.dumps(function.get('parameters', {}))}"
            )
        tool_prompt = (
            "You may call one of these tools when needed:\n"
            + "\n".join(descriptions)
            + '\nIf a tool is needed, respond only with <tool_call>{"name":"TOOL_NAME",'
            '"arguments":{...}}</tool_call>. Use the exact tool name and provide '
            "arguments matching its parameter schema. Do not include any other text "
            "in a tool call. If no tool is needed, answer normally.\n\n"
        )

    converted: list[dict[str, str]] = []
    system_content = []
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system":
            system_content.append(str(content))
        elif role == "assistant":
            content = str(content)
            for call in message.get("tool_calls") or []:
                function = call["function"]
                content += (
                    f'<tool_call>{{"name":{json.dumps(function["name"])},'
                    f'"arguments":{json.dumps(function.get("arguments", {}))}}}</tool_call>'
                )
            converted.append({"role": "assistant", "content": content})
        elif role == "tool":
            converted.append(
                {
                    "role": "user",
                    "content": f"Tool result for {message.get('tool_call_id', '')}: {content}",
                }
            )
        else:
            converted.append({"role": "user", "content": str(content)})

    if system_content:
        tool_prompt = "\n".join(system_content) + "\n\n" + tool_prompt
    if tool_prompt:
        first_user = next(
            (message for message in converted if message["role"] == "user"), None
        )
        if first_user is None:
            converted.insert(0, {"role": "user", "content": tool_prompt.rstrip()})
        else:
            first_user["content"] = tool_prompt + first_user["content"]
    return converted


def _normalize_prompt_cache_key(key: str | None) -> str | None:
    if key is None:
        return None
    key = key.strip()
    return None if not key or key.lower() == "none" else key


def _invalidate_prompt_cache(active_model: ActiveModel, key: str | None) -> None:
    slot = getattr(active_model, "prompt_cache", None)
    if key is None or (
        slot is not None and (slot.key != key or slot.backend != "gguf")
    ):
        active_model.prompt_cache = None


def _prompt_suffix(
    model: Any,
    active_model: ActiveModel | None,
    key: str | None,
    tokens: list[int],
) -> tuple[list[int], bool, int]:
    slot = getattr(active_model, "prompt_cache", None)
    reused_tokens = 0
    suffix = tokens
    reset = True
    if (
        key is not None
        and slot is not None
        and slot.key == key
        and slot.backend == "gguf"
        and slot.tokens
    ):
        common = 0
        for old, new in zip(slot.tokens, tokens):
            if old != new:
                break
            common += 1
        prefix = min(common, max(len(tokens) - 1, 0))
        trim = getattr(model, "trim_prompt_suffix", None)
        if prefix and trim is not None:
            try:
                trimmed = trim(prefix)
            except Exception:  # noqa: BLE001 - rejected trimming falls back cold.
                trimmed = False
            if trimmed:
                reused_tokens = prefix
                suffix = tokens[prefix:]
                reset = False
            else:
                restore = getattr(model, "restore_prompt_state", None)
                state_tokens = len(slot.tokens)
                if (
                    slot.state is not None
                    and state_tokens > 0
                    and state_tokens <= prefix
                    and state_tokens < len(tokens)
                    and restore is not None
                ):
                    try:
                        restored = restore(slot.state, state_tokens)
                    except Exception:  # noqa: BLE001 - rejected state falls back cold.
                        restored = False
                    if restored:
                        reused_tokens = state_tokens
                        suffix = tokens[state_tokens:]
                        reset = False

    if active_model is not None:
        # The single native context is now either trimmed or about to be reset.
        # A new prompt checkpoint is published only after generation completes.
        active_model.prompt_cache = None
    return suffix, reset, reused_tokens


def generate_gguf(
    model: "Llama",
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    schema: dict[str, Any] | None,
    stats: GenerationStats,
    prompt_cache_key: str | None = None,
    active_model: ActiveModel | None = None,
) -> Generator[Delta, None, None]:
    from llama_cpp import LlamaGrammar, llama_vocab_is_eog

    prompt, tokens = render_prompt(model, messages, tools)
    stats.prompt_tokens = len(tokens)
    stats.cached_tokens = 0
    remaining = model.n_ctx() - stats.prompt_tokens
    if remaining <= 0:
        raise HTTPException(
            400, "GGUF prompt leaves no room in the model context window"
        )
    if not tokens:
        raise HTTPException(400, "GGUF chat template produced an empty prompt")

    grammar = None
    if schema is not None:
        try:
            grammar = LlamaGrammar.from_json_schema(
                json.dumps(bound_integers(schema)), verbose=False
            )
        except (
            AssertionError,
            KeyError,
            NotImplementedError,
            TypeError,
            ValueError,
        ) as exc:
            raise HTTPException(400, f"Unsupported GGUF JSON schema: {exc}") from exc

    # Constrained output is answer text even if the template opened a think block.
    splitter = (
        ThinkSplitter(starts_in_reasoning(prompt), prompt) if schema is None else None
    )
    decoder = getincrementaldecoder("utf-8")(errors="replace")
    stats.finish_reason = "length"
    key = _normalize_prompt_cache_key(prompt_cache_key)
    generation_tokens, reset, reused_tokens = _prompt_suffix(
        model, active_model, key, tokens
    )
    checkpoint_state = None
    save_prompt_state = getattr(model, "save_prompt_state", None)
    generated = model.generate(
        generation_tokens,
        temp=temperature if temperature is not None else 0.0,
        top_p=top_p if top_p is not None else 1.0,
        top_k=0,
        min_p=0.0,
        repeat_penalty=1.0,
        grammar=grammar,
        reset=reset,
    )
    suffix_evaluated = False
    with closing(generated):
        for _ in range(min(max_tokens, remaining)):
            token = next(generated, None)
            if (
                key is not None
                and active_model is not None
                and checkpoint_state is None
                and save_prompt_state is not None
                and token is not None
                and model.n_tokens == len(tokens)
            ):
                try:
                    checkpoint_state = save_prompt_state()
                except Exception:  # noqa: BLE001 - state snapshots are optional.
                    checkpoint_state = None
            if reused_tokens and not suffix_evaluated:
                stats.cached_tokens = reused_tokens
                suffix_evaluated = True
            # Match llama-cpp's completion usage: end-of-generation tokens are not billed.
            if token is None or llama_vocab_is_eog(model._model.vocab, token):
                stats.finish_reason = "stop"
                break
            stats.tokens += 1
            text = decoder.decode(model.detokenize([token], special=True))
            if text:
                yield from splitter.feed(text) if splitter else [Delta(text)]

    if text := decoder.decode(b"", final=True):
        yield from splitter.feed(text) if splitter else [Delta(text)]
    if splitter:
        yield from splitter.close()
    if key is not None and active_model is not None:
        active_model.prompt_cache = PromptCacheSlot(
            key=key,
            backend="gguf",
            tokens=tuple(tokens),
            state=checkpoint_state,
        )


async def stream_gguf_generate(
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
    parsed = parse_gguf_model_id(model_name)
    if parsed is None:
        raise HTTPException(400, "GGUF requires a Hugging Face repository ID")
    if images:
        raise HTTPException(400, "GGUF image inputs are not supported yet")
    if max_tokens <= 0:
        raise HTTPException(400, "GGUF max tokens must be positive")

    repo, quant = parsed
    cache_key = _normalize_prompt_cache_key(prompt_cache_key)
    async with active_model.session():
        model = await active_model.load(
            model_name,
            lambda: load_gguf(repo, quant),
            backend="gguf",
            cleanup=lambda model: model.close(),
        )
        await active_model.run(_invalidate_prompt_cache, active_model, cache_key)
        chunks = generate_gguf(
            model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            schema=schema,
            stats=stats,
            prompt_cache_key=cache_key,
            active_model=active_model,
        )
        try:
            while (chunk := await active_model.run(next, chunks, None)) is not None:
                yield chunk
        finally:
            with CancelScope(shield=True):
                await active_model.run(chunks.close)

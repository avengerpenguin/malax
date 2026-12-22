"""Text-only GGUF inference on the shared model worker."""

import json
import re
from codecs import getincrementaldecoder
from collections.abc import AsyncGenerator, Generator
from contextlib import closing
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Any

from anyio import CancelScope
from fastapi import HTTPException
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    RepositoryNotFoundError,
)
from huggingface_hub.utils import HFValidationError, validate_repo_id

from malax.mlx_runtime import ActiveModel
from malax.vlm_runner import (
    Delta,
    GenerationStats,
    ThinkSplitter,
    bound_integers,
    starts_in_reasoning,
)

if TYPE_CHECKING:
    from llama_cpp import Llama

_QUANT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_]*")
_SHARD = re.compile(r"-[0-9]+-of-[0-9]+$")
_PROJECTOR = re.compile(r"(?:^|[-_.])mmproj(?:[-_.]|$)", re.IGNORECASE)


def parse_gguf_model_id(model_name: str) -> tuple[str, str] | None:
    """Return (repo, quant) for GGUF; a bare model ID keeps the MLX path."""
    repo, separator, quant = model_name.partition(":")
    if not separator:
        return None
    if repo.count("/") != 1 or not _QUANT.fullmatch(quant):
        raise HTTPException(
            400, "Expected a GGUF model ID of the form owner/repo:quant"
        )
    try:
        validate_repo_id(repo)
    except HFValidationError as exc:
        raise HTTPException(400, "Invalid Hugging Face GGUF repository ID") from exc
    return repo, quant


def gguf_file_quant(filename: str) -> str | None:
    """Extract the selector suffix of a standalone GGUF weight file."""
    path = PurePosixPath(filename)
    stem = path.stem
    if path.suffix != ".gguf" or _SHARD.search(stem) or _PROJECTOR.search(stem):
        return None
    prefix, _, quant = stem.rpartition("-")
    if prefix and _QUANT.fullmatch(quant):
        return quant
    return None


def load_gguf(repo: str, quant: str) -> "Llama":
    try:
        from llama_cpp import Llama
    except (ImportError, OSError, RuntimeError) as exc:
        raise HTTPException(
            501, "GGUF support requires a working llama-cpp-python install"
        ) from exc

    suffix = f"-{quant}.gguf"
    try:
        matches = sorted(
            f
            for f in list_repo_files(repo)
            if (file_quant := gguf_file_quant(f)) is not None
            and file_quant.casefold() == quant.casefold()
        )
        if not matches:
            raise HTTPException(404, f"No GGUF file ending in '{suffix}' in '{repo}'")
        if len(matches) != 1:
            raise HTTPException(
                400, f"Multiple GGUF files ending in '{suffix}' in '{repo}'"
            )
        path = hf_hub_download(repo_id=repo, filename=matches[0])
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
        return Llama(model_path=path, n_gpu_layers=-1, n_ctx=8192, verbose=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise HTTPException(500, f"Could not load GGUF weights '{matches[0]}'") from exc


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
) -> Generator[Delta, None, None]:
    from llama_cpp import LlamaGrammar, llama_vocab_is_eog

    prompt, tokens = render_prompt(model, messages, tools)
    stats.prompt_tokens = len(tokens)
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
    splitter = ThinkSplitter(starts_in_reasoning(prompt)) if schema is None else None
    decoder = getincrementaldecoder("utf-8")(errors="replace")
    stats.finish_reason = "length"
    generated = model.generate(
        tokens,
        temp=temperature if temperature is not None else 0.0,
        top_p=top_p if top_p is not None else 1.0,
        top_k=0,
        min_p=0.0,
        repeat_penalty=1.0,
        grammar=grammar,
    )
    with closing(generated):
        for _ in range(min(max_tokens, remaining)):
            token = next(generated, None)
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
    tools: list[dict[str, Any]] | None = None,
    schema: dict[str, Any] | None = None,
) -> AsyncGenerator[Delta, None]:
    parsed = parse_gguf_model_id(model_name)
    if parsed is None:
        raise HTTPException(400, "GGUF requires a quant in owner/repo:quant")
    if images:
        raise HTTPException(400, "GGUF image inputs are not supported yet")
    if max_tokens <= 0:
        raise HTTPException(400, "GGUF max tokens must be positive")

    repo, quant = parsed
    async with active_model.session():
        model = await active_model.load(
            model_name,
            lambda: load_gguf(repo, quant),
            backend="gguf",
            cleanup=lambda model: model.close(),
        )
        chunks = generate_gguf(
            model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            schema=schema,
            stats=stats,
        )
        try:
            while (chunk := await active_model.run(next, chunks, None)) is not None:
                yield chunk
        finally:
            with CancelScope(shield=True):
                await active_model.run(chunks.close)

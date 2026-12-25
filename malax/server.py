import asyncio
import base64
import binascii
import io
import itertools
import json
import logging
import os
import time
import urllib.parse
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import mlx.core as mx
import requests
from anyio import CancelScope
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, Response, StreamingResponse
from huggingface_hub import scan_cache_dir
from huggingface_hub.utils import CacheNotFound
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.formparsers import MultiPartParser
from starlette.types import Send

from malax.gguf_runner import (
    gguf_weight_files,
    list_gguf_weight_files,
    parse_gguf_model_id,
    stream_gguf_generate,
)
from malax.lm_runner import stream_lm_generate
from malax.mflux_runner import (
    ImageEditRequest,
    ImageGenerationRequest,
    ImageTask,
    models_for_repo,
    run_mflux,
)
from malax.mlx_runtime import ActiveModel
from malax.tool_calls import ParsedToolCall, ToolCallSplitter, split_tool_calls
from malax.tts_runner import SpeechRequest, check_format, run_speech
from malax.vlm_runner import Delta, GenerationStats, stream_mlx_generate

USER_AGENT = os.getenv("HTTP_USER_AGENT", "malax/0.1 (local ML gateway)")
# MLX keeps freed buffers for reuse; uncapped, that cache can be as big as the model itself.
MLX_CACHE_LIMIT_GB = float(os.getenv("MLX_CACHE_LIMIT_GB", "2"))
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "50")) * 1024**2)
# Starlette spools uploads over 1MB to a temp file. Images must never touch the disk, so raise the
# threshold to the request cap; images_edits rejects anything bigger before parsing the form.
MultiPartParser.spool_max_size = MAX_UPLOAD_BYTES


class InputContent(BaseModel):
    type: str
    text: str | None = None
    image_url: str | None = None


class InputMessage(BaseModel):
    role: str
    content: str | list[InputContent]


DEFAULT_MAX_TOKENS = 512


class ResponsesRequest(BaseModel):
    model: str
    input: str | list[InputMessage]
    instructions: str | None = None
    prompt_cache_key: str | None = None
    max_output_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False


class ChatImageURL(BaseModel):
    url: str
    detail: str | None = None


class ChatContentPart(BaseModel):
    type: str
    text: str | None = None
    # The spec uses {"url": ...}; some legacy clients send a bare string.
    image_url: ChatImageURL | str | None = None


class ChatToolCallFunction(BaseModel):
    name: str
    arguments: str = ""  # JSON-encoded


class ChatToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ChatToolCallFunction


class ChatMessage(BaseModel):
    role: str
    # None is valid for assistant messages that only carried tool calls.
    content: str | list[ChatContentPart] | None = None
    tool_calls: list[ChatToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ChatFunction(BaseModel):
    name: str
    description: str | None = None
    # Templates read parameters.properties, so never leave it out.
    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    strict: bool | None = None


class ChatTool(BaseModel):
    type: Literal["function"] = "function"
    function: ChatFunction


class ChatNamedFunction(BaseModel):
    name: str


class ChatNamedToolChoice(BaseModel):
    type: Literal["function"] = "function"
    function: ChatNamedFunction


class ChatStreamOptions(BaseModel):
    include_usage: bool = False


class ChatJSONSchema(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")
    strict: bool | None = None


class ChatResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"]
    json_schema: ChatJSONSchema | None = None


class ChatCompletionsRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    prompt_cache_key: str | None = None
    # Legacy clients send max_tokens; newer SDKs send max_completion_tokens.
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    stream: bool = False
    stream_options: ChatStreamOptions | None = None
    tools: list[ChatTool] | None = None
    tool_choice: Literal["none", "auto", "required"] | ChatNamedToolChoice | None = None
    parallel_tool_calls: bool = True
    response_format: ChatResponseFormat | None = None

    def token_limit(self) -> int:
        return self.max_completion_tokens or self.max_tokens or DEFAULT_MAX_TOKENS


@asynccontextmanager
async def lifespan(app: FastAPI):
    executor = ThreadPoolExecutor(max_workers=1)
    active_model = ActiveModel(executor)
    # Small enough to stay loaded beside a large chat or image model; the shared single-worker
    # executor still runs all MLX work one call at a time.
    speech_model = ActiveModel(executor)
    app.state.active_model = active_model
    app.state.speech_model = speech_model
    mx.set_cache_limit(int(MLX_CACHE_LIMIT_GB * 1024**3))
    print("Local ML gateway starting")

    yield

    await speech_model.unload()
    await active_model.unload()
    executor.shutdown(wait=True, cancel_futures=False)


app = FastAPI(
    title="MaLaX: Local MLX Gateway",
    lifespan=lifespan,
)

_REQUEST_ERROR_LOGGER = logging.getLogger("uvicorn.error")
_MAX_LOG_DETAIL_CHARS = 1024
_MAX_LOG_MODEL_CHARS = 512


def _bounded_log_text(value: Any, limit: int) -> str:
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value, ensure_ascii=True, default=str, separators=(",", ":"))
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _log_request_error(request: Request, status_code: int, **diagnostics: Any) -> None:
    payload = {
        "method": _bounded_log_text(request.method, 16),
        # Exclude the query string, which can contain credentials or user data.
        "path": _bounded_log_text(request.url.path, 512),
        "status_code": status_code,
        **diagnostics,
    }
    level = logging.ERROR if status_code >= 500 else logging.WARNING
    _REQUEST_ERROR_LOGGER.log(
        level,
        "HTTP request rejected: %s",
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
    )


def _request_model_diagnostic(request: Request, body: Any = None) -> dict[str, str]:
    model = getattr(request.state, "model", None)
    if not isinstance(model, str) and isinstance(body, dict):
        model = body.get("model")
    if not isinstance(model, str):
        return {}
    return {"model": _bounded_log_text(model, _MAX_LOG_MODEL_CHARS)}


def _validation_diagnostics(exc: RequestValidationError) -> list[dict[str, Any]]:
    errors = exc.errors()
    diagnostics = []
    for error in errors[:20]:
        diagnostics.append(
            {
                "loc": [_bounded_log_text(part, 128) for part in error.get("loc", ())],
                "msg": _bounded_log_text(error.get("msg", ""), 256),
                "type": _bounded_log_text(error.get("type", ""), 128),
            }
        )
    if len(errors) > len(diagnostics):
        diagnostics.append({"omitted": len(errors) - len(diagnostics)})
    return diagnostics


@app.exception_handler(StarletteHTTPException)
async def log_http_exception(request: Request, exc: StarletteHTTPException) -> Response:
    if exc.status_code >= 400:
        _log_request_error(
            request,
            exc.status_code,
            detail=_bounded_log_text(exc.detail, _MAX_LOG_DETAIL_CHARS),
            **_request_model_diagnostic(request),
        )
    return await http_exception_handler(request, exc)


@app.exception_handler(RequestValidationError)
async def log_request_validation_error(
    request: Request, exc: RequestValidationError
) -> Response:
    _log_request_error(
        request,
        422,
        errors=_validation_diagnostics(exc),
        **_request_model_diagnostic(request, exc.body),
    )
    return await request_validation_exception_handler(request, exc)


def get_active_model(request: Request) -> ActiveModel:
    return request.app.state.active_model


def get_speech_model(request: Request) -> ActiveModel:
    return request.app.state.speech_model


ActiveModelDep = Annotated[ActiveModel, Depends(get_active_model)]
SpeechModelDep = Annotated[ActiveModel, Depends(get_speech_model)]


IMAGE_ENDPOINTS: dict[ImageTask, str] = {
    "generate": "/v1/images/generations",
    "edit": "/v1/images/edits",
}


def active_model_id(name: str | None) -> str | None:
    """Image models are keyed by a JSON blob of load-time fields; chat models by repo id."""
    try:
        return json.loads(name)["model"]
    except (TypeError, ValueError, KeyError):
        return name


def list_cached_models_sync(active_name: str | None) -> list[dict[str, Any]]:
    """Model repos in the Hugging Face cache, shaped like OpenAI model objects."""
    try:
        cache = scan_cache_dir()
    except CacheNotFound:
        return []

    active = active_model_id(active_name)
    entries = []

    for repo in sorted(cache.repos, key=lambda r: r.repo_id.lower()):
        if repo.repo_type != "model":
            continue

        # Extensions beyond id/object/created/owned_by; the OpenAI SDK ignores unknown fields.
        common = {
            "object": "model",
            "created": int(repo.last_modified),
            "owned_by": repo.repo_id.partition("/")[0]
            if "/" in repo.repo_id
            else "local",
            "repo_id": repo.repo_id,
            "size_on_disk": repo.size_on_disk,
        }

        image_models = models_for_repo(repo.repo_id)

        if not image_models:
            # The same repo-relative path can appear in several cached revisions.
            files = {
                file.file_path.relative_to(revision.snapshot_path)
                for revision in repo.revisions
                for file in revision.files
            }
            suffixes = {file.suffix.lower() for file in files}
            model_ids = []
            if ".gguf" not in suffixes or ".safetensors" in suffixes:
                model_ids.append(repo.repo_id)
            if ".gguf" in suffixes and "/" in repo.repo_id:
                weight_sets = {
                    weight_set
                    for revision in repo.revisions
                    for weight_set in gguf_weight_files(
                        file.file_path.relative_to(revision.snapshot_path).as_posix()
                        for file in revision.files
                    )
                }
                quants = Counter(quant for quant, _ in weight_sets if quant is not None)
                model_ids.extend(
                    f"{repo.repo_id}:{quant}"
                    for quant in sorted(quants)
                    if quants[quant] == 1
                )
            entries.extend(
                {"id": model_id, **common, "active": active == model_id}
                for model_id in model_ids
            )
            continue

        for model in image_models:
            entries.append(
                {
                    "id": model.id,
                    **common,
                    "endpoint": IMAGE_ENDPOINTS[model.task],
                    "active": active == model.id,
                }
            )

    return entries


def decode_data_uri(uri: str) -> bytes:
    """Decode a data URI (RFC 2397), e.g. 'data:image/png;base64,iVBOR...'."""
    header, sep, payload = uri[len("data:") :].partition(",")
    if not sep:
        raise HTTPException(status_code=400, detail="Malformed data URI: missing ','")

    if header.split(";")[-1].strip().lower() == "base64":
        try:
            # Clients sometimes wrap long base64 payloads; strip whitespace before strict decoding.
            return base64.b64decode("".join(payload.split()), validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(
                status_code=400, detail="Malformed data URI: invalid base64 payload"
            )

    return urllib.parse.unquote_to_bytes(payload)


def decode_image(data: bytes, error: str) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception:  # noqa: BLE001 - convert image decoder failures to HTTP 400.
        raise HTTPException(status_code=400, detail=error)
    return image


def fetch_image(url: str) -> Image.Image:
    """Load an input image from an http(s) URL or a base64 data URI, fully decoded in memory."""
    if url.startswith("data:"):
        data = decode_data_uri(url)
        source = "data URI"
    else:
        response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
        response.raise_for_status()
        data = response.content
        source = url
    return decode_image(data, f"Input image from {source} is not a readable image")


def to_chat_messages(
    request: ResponsesRequest,
) -> tuple[list[dict[str, str]], list[str]]:
    """Flatten Responses input into text-only chat messages plus a list of image URLs."""
    items = (
        [InputMessage(role="user", content=request.input)]
        if isinstance(request.input, str)
        else request.input
    )

    messages = []
    images = []

    if request.instructions:
        messages.append({"role": "system", "content": request.instructions})

    for item in items:
        if isinstance(item.content, str):
            messages.append({"role": item.role, "content": item.content})
            continue

        texts = []
        for part in item.content:
            if part.type == "input_text":
                texts.append(part.text)
            elif part.type == "input_image":
                images.append(part.image_url)
        messages.append({"role": item.role, "content": "\n".join(texts)})

    return messages, images


def template_tool_call(call: ChatToolCall) -> dict[str, Any]:
    """OpenAI sends arguments as a JSON string; chat templates iterate over them as a dict."""
    raw = call.function.arguments
    try:
        arguments = json.loads(raw) if raw.strip() else {}
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=f"Arguments of tool call '{call.id}' are not valid JSON",
        )
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": arguments},
    }


def chat_to_messages(
    request: ChatCompletionsRequest,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Flatten Chat Completions messages into text-only chat messages plus a list of image URLs."""
    messages = []
    images = []

    for message in request.messages:
        # "developer" is the newer name for "system"; chat templates only know "system".
        role = "system" if message.role == "developer" else message.role

        if message.content is None or isinstance(message.content, str):
            content = message.content or ""
        else:
            texts = []
            for part in message.content:
                if part.type == "text":
                    texts.append(part.text or "")
                elif part.type == "image_url" and part.image_url is not None:
                    url = (
                        part.image_url
                        if isinstance(part.image_url, str)
                        else part.image_url.url
                    )
                    images.append(url)
            content = "\n".join(texts)

        entry: dict[str, Any] = {"role": role, "content": content}
        if message.tool_calls:
            entry["tool_calls"] = [template_tool_call(c) for c in message.tool_calls]
        if message.tool_call_id is not None:
            entry["tool_call_id"] = message.tool_call_id
        if role == "tool" and message.name:
            entry["name"] = message.name
        messages.append(entry)

    return messages, images


def active_tools(request: ChatCompletionsRequest) -> list[dict[str, Any]] | None:
    """The tools to show the model, after checking tool_choice against them."""
    choice = request.tool_choice
    if choice == "none":
        return None

    tools = [tool.model_dump(exclude_none=True) for tool in request.tools or []]
    if choice == "required" and not tools:
        raise HTTPException(
            status_code=400, detail="tool_choice 'required' needs at least one tool"
        )
    if isinstance(choice, ChatNamedToolChoice):
        named = [t for t in tools if t["function"]["name"] == choice.function.name]
        if not named:
            raise HTTPException(
                status_code=400,
                detail=f"tool_choice names '{choice.function.name}', which is not in tools",
            )
        # Without constrained decoding, offering only the named tool is the strongest push available.
        return named
    return tools or None


def output_schema(request: ChatCompletionsRequest) -> dict[str, Any] | None:
    """The JSON schema to constrain decoding to, or None for free text."""
    fmt = request.response_format
    if fmt is None or fmt.type == "text":
        return None
    if fmt.type == "json_object":
        return {"type": "object"}
    if fmt.json_schema is None or fmt.json_schema.schema_ is None:
        raise HTTPException(
            status_code=400,
            detail="response_format 'json_schema' needs json_schema.schema",
        )
    return fmt.json_schema.schema_


def with_format_instruction(
    messages: list[dict[str, Any]], schema: dict[str, Any]
) -> list[dict[str, Any]]:
    """Tell the model the format the grammar will enforce, so it cooperates instead of fighting it."""
    instruction = (
        "Respond only with a JSON object."
        if schema == {"type": "object"}
        else f"Respond only with JSON matching this schema:\n{json.dumps(schema)}"
    )
    if messages and messages[0]["role"] == "system":
        first = messages[0]
        return [
            {**first, "content": f"{first['content']}\n\n{instruction}".strip()},
            *messages[1:],
        ]
    return [{"role": "system", "content": instruction}, *messages]


async def fetch_images(urls: list[str]) -> list[Image.Image]:
    return list(
        await asyncio.gather(*(asyncio.to_thread(fetch_image, url) for url in urls))
    )


async def generation_runner(
    model: str,
    image_urls: list[str],
) -> Callable[..., AsyncGenerator[Delta, None]]:
    parsed = parse_gguf_model_id(model)
    if parsed is None:
        return stream_mlx_generate if image_urls else stream_lm_generate
    repo, selector = parsed
    if not selector:
        weight_sets = await asyncio.to_thread(list_gguf_weight_files, repo)
        if not weight_sets:
            return stream_mlx_generate if image_urls else stream_lm_generate
    if image_urls:
        raise HTTPException(400, "GGUF image inputs are not supported yet")
    return stream_gguf_generate


def normalize_prompt_cache_key(key: str | None) -> str | None:
    if key is None:
        return None
    key = key.strip()
    return None if not key or key.lower() == "none" else key


@asynccontextmanager
async def closing_stream(chunks: AsyncGenerator):
    try:
        yield chunks
    finally:
        # Starlette can cancel the entire scope when the connection closes.
        with CancelScope(shield=True):
            await chunks.aclose()


class GenerationResponse(StreamingResponse):
    def __init__(
        self,
        chunks: AsyncGenerator[Delta, None],
        events: Callable[[AsyncGenerator[Delta, None]], AsyncGenerator[str, None]],
        *,
        preflight: bool,
    ):
        self.chunks = chunks
        self.events = events
        self.preflight = preflight
        super().__init__((), media_type="text/event-stream")

    async def stream_response(self, send: Send) -> None:
        async with closing_stream(self.chunks):
            # GGUF loading, template rendering and grammar setup are lazy. Surface any
            # startup error before Starlette sends the HTTP status and SSE headers.
            first = await anext(self.chunks, None) if self.preflight else None

            async def replay():
                if first is not None:
                    yield first
                async for delta in self.chunks:
                    yield delta

            async with closing_stream(replay()) as replayed:
                async with closing_stream(self.events(replayed)) as events:
                    self.body_iterator = events
                    await super().stream_response(send)


async def collect(chunks: AsyncGenerator[Delta, None]) -> tuple[str, str]:
    """Drain a stream into (answer, reasoning)."""
    text: list[str] = []
    reasoning: list[str] = []
    async with closing_stream(chunks):
        async for delta in chunks:
            (reasoning if delta.reasoning else text).append(delta.text)
    return "".join(text), "".join(reasoning)


def response_object(
    *,
    request: ResponsesRequest,
    response_id: str,
    message_id: str,
    reasoning_id: str,
    stats: GenerationStats,
    text: str | None,
    reasoning: str = "",
    truncated: bool = False,
) -> dict[str, Any]:
    if text is None:
        status = "in_progress"
    elif truncated:
        status = "incomplete"
    else:
        status = "completed"

    output = []
    if reasoning:
        output.append(
            {
                "type": "reasoning",
                "id": reasoning_id,
                "status": status,
                "summary": [],
                "content": [{"type": "reasoning_text", "text": reasoning}],
            }
        )
    if text is not None:
        output.append(
            {
                "type": "message",
                "id": message_id,
                "status": status,
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )

    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "incomplete_details": {"reason": "max_output_tokens"} if truncated else None,
        "model": request.model,
        "output": output,
        "max_output_tokens": request.max_output_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "usage": responses_usage(stats) if text is not None else None,
    }


async def stream_response_events(
    *,
    chunks: AsyncGenerator[Delta, None],
    stats: GenerationStats,
    request: ResponsesRequest,
    response_id: str,
    message_id: str,
    reasoning_id: str,
) -> AsyncGenerator[str, None]:
    sequence = itertools.count()

    def event(type_: str, **fields: Any) -> str:
        payload = {"type": type_, "sequence_number": next(sequence), **fields}
        return f"event: {type_}\ndata: {json.dumps(payload)}\n\n"

    ids = {
        "request": request,
        "response_id": response_id,
        "message_id": message_id,
        "reasoning_id": reasoning_id,
    }

    yield event(
        "response.created", response=response_object(**ids, stats=stats, text=None)
    )

    text = ""
    reasoning = ""
    async for delta in chunks:
        if delta.reasoning:
            reasoning += delta.text
            yield event(
                "response.reasoning_text.delta",
                item_id=reasoning_id,
                output_index=0,
                content_index=0,
                delta=delta.text,
            )
            continue

        text += delta.text
        yield event(
            "response.output_text.delta",
            item_id=message_id,
            # The reasoning item, when present, comes first in the output list.
            output_index=1 if reasoning else 0,
            content_index=0,
            delta=delta.text,
            logprobs=[],
        )

    truncated = stats.truncated(request.max_output_tokens)
    yield event(
        "response.incomplete" if truncated else "response.completed",
        response=response_object(
            **ids,
            stats=stats,
            text=text,
            reasoning=reasoning,
            truncated=truncated,
        ),
    )


def responses_usage(stats: GenerationStats) -> dict[str, Any]:
    return {
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {"cached_tokens": stats.cached_tokens},
        "output_tokens": stats.tokens,
        "total_tokens": stats.prompt_tokens + stats.tokens,
    }


def chat_usage(stats: GenerationStats) -> dict[str, Any]:
    return {
        "prompt_tokens": stats.prompt_tokens,
        "prompt_tokens_details": {"cached_tokens": stats.cached_tokens},
        "completion_tokens": stats.tokens,
        "total_tokens": stats.prompt_tokens + stats.tokens,
    }


def chat_finish_reason(request: ChatCompletionsRequest, stats: GenerationStats) -> str:
    return "length" if stats.truncated(request.token_limit()) else "stop"


def chat_completion_object(
    *,
    request: ChatCompletionsRequest,
    completion_id: str,
    text: str,
    stats: GenerationStats,
    tool_calls: list[ParsedToolCall] = (),
    reasoning: str = "",
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": (text or None) if tool_calls else text,
    }
    if reasoning:
        # The de facto field for OpenAI-compatible servers (vLLM, DeepSeek, LiteLLM).
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = [call.to_openai() for call in tool_calls]

    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls"
                if tool_calls
                else chat_finish_reason(request, stats),
                "logprobs": None,
            }
        ],
        "usage": chat_usage(stats),
    }


async def stream_chat_chunks(
    *,
    chunks: AsyncGenerator[Delta, None],
    stats: GenerationStats,
    request: ChatCompletionsRequest,
    completion_id: str,
    tools: list[dict[str, Any]] | None = None,
) -> AsyncGenerator[str, None]:
    created = int(time.time())

    def chunk(
        delta: dict[str, Any] | None = None,
        finish_reason: str | None = None,
        **extra: Any,
    ) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": []
            if delta is None
            else [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish_reason,
                    "logprobs": None,
                }
            ],
            **extra,
        }
        return f"data: {json.dumps(payload)}\n\n"

    yield chunk({"role": "assistant", "content": ""})

    splitter = ToolCallSplitter(tools) if tools else None
    max_calls = None if request.parallel_tool_calls else 1
    calls = 0

    def deltas(items):
        nonlocal calls
        for item in items:
            if isinstance(item, str):
                yield {"content": item}
            elif max_calls is None or calls < max_calls:
                # Each call is sent whole, in one delta; clients join argument fragments either way.
                call = item.to_openai(index=calls)
                calls += 1
                yield {"tool_calls": [call]}

    async for delta in chunks:
        if delta.reasoning:
            yield chunk({"reasoning_content": delta.text})
            continue
        # Only answer text can hold tool calls; reasoning often mentions them in passing.
        for item in deltas(splitter.feed(delta.text) if splitter else [delta.text]):
            yield chunk(item)

    for item in deltas(splitter.close() if splitter else []):
        yield chunk(item)

    finish_reason = "tool_calls" if calls else chat_finish_reason(request, stats)
    yield chunk({}, finish_reason)

    if request.stream_options and request.stream_options.include_usage:
        yield chunk(usage=chat_usage(stats))

    yield "data: [DONE]\n\n"


@app.get("/health")
async def health(active_model: ActiveModelDep, speech_model: SpeechModelDep):
    def describe(slot: ActiveModel) -> dict[str, Any]:
        return {
            "active": slot.name,
            "busy": slot.lock.locked(),
            "waiting_requests": slot.waiting_requests,
        }

    return {
        "status": "ok",
        "model": describe(active_model),
        "speech": describe(speech_model),
    }


@app.get("/v1/models")
async def list_models(active_model: ActiveModelDep):
    # Scanning the cache walks the filesystem, so keep it off the event loop.
    return {
        "object": "list",
        "data": await asyncio.to_thread(list_cached_models_sync, active_model.name),
    }


@app.get("/v1/models/{model:path}")
async def retrieve_model(model: str, active_model: ActiveModelDep):
    # `:path` because HF repo ids contain a slash, e.g. "mlx-community/Qwen2.5-VL-7B-Instruct-4bit".
    for entry in await asyncio.to_thread(list_cached_models_sync, active_model.name):
        if entry["id"] == model:
            return entry
    raise HTTPException(
        status_code=404, detail=f"Model '{model}' not found in the Hugging Face cache"
    )


@app.post("/v1/responses")
async def responses(
    request: ResponsesRequest, active_model: ActiveModelDep, http_request: Request
):
    http_request.state.model = request.model
    messages, image_urls = to_chat_messages(request)
    runner = await generation_runner(request.model, image_urls)
    images = await fetch_images(image_urls)

    stats = GenerationStats()
    chunks = runner(
        active_model=active_model,
        model_name=request.model,
        max_tokens=request.max_output_tokens,
        temperature=request.temperature,
        top_p=request.top_p,
        messages=messages,
        images=images,
        stats=stats,
        **(
            {"prompt_cache_key": normalize_prompt_cache_key(request.prompt_cache_key)}
            if not image_urls
            else {}
        ),
    )
    ids = {
        "request": request,
        "response_id": f"resp_{uuid.uuid4().hex}",
        "message_id": f"msg_{uuid.uuid4().hex}",
        "reasoning_id": f"rs_{uuid.uuid4().hex}",
    }

    if request.stream:
        return GenerationResponse(
            chunks,
            lambda deltas: stream_response_events(chunks=deltas, stats=stats, **ids),
            preflight=runner is stream_gguf_generate,
        )

    text, reasoning = await collect(chunks)
    truncated = stats.truncated(request.max_output_tokens)
    return response_object(
        **ids,
        stats=stats,
        text=text,
        reasoning=reasoning,
        truncated=truncated,
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionsRequest,
    active_model: ActiveModelDep,
    http_request: Request,
):
    http_request.state.model = request.model
    # Validate before fetching images or loading a model, so bad requests fail fast.
    tools = active_tools(request)
    schema = output_schema(request)
    if tools:
        # A JSON constraint would make tool-call markup impossible to emit; tools take precedence.
        schema = None

    messages, image_urls = chat_to_messages(request)
    runner = await generation_runner(request.model, image_urls)
    if schema is not None:
        messages = with_format_instruction(messages, schema)
    images = await fetch_images(image_urls)

    stats = GenerationStats()
    chunks = runner(
        active_model=active_model,
        model_name=request.model,
        max_tokens=request.token_limit(),
        temperature=request.temperature,
        top_p=request.top_p,
        messages=messages,
        images=images,
        stats=stats,
        tools=tools,
        schema=schema,
        **(
            {"prompt_cache_key": normalize_prompt_cache_key(request.prompt_cache_key)}
            if not image_urls
            else {}
        ),
    )
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"

    if request.stream:
        return GenerationResponse(
            chunks,
            lambda deltas: stream_chat_chunks(
                chunks=deltas,
                stats=stats,
                request=request,
                completion_id=completion_id,
                tools=tools,
            ),
            preflight=runner is stream_gguf_generate,
        )

    text, reasoning = await collect(chunks)
    content, tool_calls = split_tool_calls(text, tools) if tools else (text, [])
    if not request.parallel_tool_calls:
        tool_calls = tool_calls[:1]
    return chat_completion_object(
        request=request,
        completion_id=completion_id,
        text=content,
        stats=stats,
        tool_calls=tool_calls,
        reasoning=reasoning,
    )


@app.post("/v1/images/generations")
async def images_generations(
    request: ImageGenerationRequest, active_model: ActiveModelDep
):
    return await run_mflux(active_model, request, "generate")


@app.post("/v1/audio/speech")
async def audio_speech(request: SpeechRequest, speech_model: SpeechModelDep):
    media_type = check_format(request)
    return Response(
        content=await run_speech(speech_model, request), media_type=media_type
    )


def decode_upload(index: int, filename: str | None, data: bytes) -> Image.Image:
    """Fully decode in memory, so truncated or non-image uploads fail here rather than mid-generation."""
    return decode_image(
        data, f"Upload {index} ('{filename}') is empty or not a readable image"
    )


@app.post("/v1/images/edits")
async def images_edits(http_request: Request, active_model: ActiveModelDep):
    # Checked before parsing so no upload can exceed the in-memory spool and spill to disk.
    length = http_request.headers.get("content-length")
    if length is None:
        raise HTTPException(status_code=411, detail="Content-Length is required")
    if int(length) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail=f"Request exceeds {MAX_UPLOAD_BYTES // 1024**2}MB"
        )

    form = await http_request.form()

    # The OpenAI SDK sends a list of images as `image[]` and a single image as `image`.
    uploads = form.getlist("image[]") or form.getlist("image")
    if not uploads or not all(isinstance(u, UploadFile) for u in uploads):
        raise HTTPException(
            status_code=400, detail="At least one image file is required"
        )
    if "mask" in form:
        raise HTTPException(status_code=400, detail="mask is not supported")

    # Multipart has no arrays; the SDK sends lists as repeated `key[]` fields.
    fields: dict[str, Any] = {}
    for key in form:
        if key in ("image", "image[]"):
            continue
        if key.endswith("[]"):
            fields[key[:-2]] = form.getlist(key)
        else:
            fields[key] = form[key]

    try:
        request = ImageEditRequest(**fields)
    except ValidationError as e:
        # e.errors() can hold the raw exception from a model_validator in `ctx`; e.json() stringifies it.
        raise HTTPException(
            status_code=422, detail=json.loads(e.json(include_url=False))
        )

    images = [
        decode_upload(i, upload.filename, await upload.read())
        for i, upload in enumerate(uploads)
    ]
    return await run_mflux(active_model, request, "edit", images=images)


INDEX_HTML = Path(__file__).parent / "index.html"


@app.get("/", include_in_schema=False)
async def serve_ui():
    return FileResponse(INDEX_HTML)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=5276, workers=1, timeout_keep_alive=3600)

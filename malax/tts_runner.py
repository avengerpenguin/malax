"""Text to speech via mlx-audio."""

import inspect
import io
import json
import wave
from typing import Any, Literal

import mlx.core as mx
import numpy as np
from fastapi import HTTPException
from huggingface_hub.errors import RepositoryNotFoundError
from mlx_audio.tts.utils import load_model
from pydantic import BaseModel, Field

from malax.mlx_runtime import ActiveModel

SpeechFormat = Literal["mp3", "opus", "aac", "flac", "wav", "pcm"]
# Formats encodable with the standard library; the others need an encoder (e.g. ffmpeg).
SPEECH_MEDIA_TYPES: dict[str, str] = {"wav": "audio/wav", "pcm": "audio/pcm"}
# OpenAI defines `pcm` as raw 24kHz 16-bit mono, so clients play it without a header.
PCM_SAMPLE_RATE = 24_000


class SpeechRequest(BaseModel):
    model: str
    input: str = Field(min_length=1, max_length=4096)
    # OpenAI also accepts {"id": "voice_..."} for custom voices; plain names cover mlx-audio's presets.
    voice: str
    instructions: str | None = Field(None, max_length=4096)
    response_format: SpeechFormat = "mp3"
    speed: float = Field(1.0, ge=0.25, le=4.0)

    def model_key(self) -> str:
        # JSON like image models, so a repo id loaded for chat is never reused for speech;
        # server.active_model_id already unwraps it for /v1/models.
        return json.dumps({"model": self.model, "task": "speech"})


def check_format(request: SpeechRequest) -> str:
    """Return the media type, rejecting unsupported formats before any model loads."""
    media_type = SPEECH_MEDIA_TYPES.get(request.response_format)
    if media_type is None:
        raise HTTPException(
            status_code=400,
            detail=f"response_format '{request.response_format}' is not supported yet; "
            f"use one of {sorted(SPEECH_MEDIA_TYPES)}",
        )
    return media_type


def generate_kwargs(model: Any, request: SpeechRequest) -> dict[str, Any]:
    """Only pass what the client set, and refuse options this model would silently drop."""
    params = inspect.signature(model.generate).parameters
    kwargs: dict[str, Any] = {"text": request.input, "voice": request.voice}

    if request.speed != 1.0:
        if "speed" not in params:
            raise HTTPException(
                status_code=400, detail=f"'{request.model}' does not take speed"
            )
        kwargs["speed"] = request.speed

    if request.instructions:
        # Qwen3-TTS CustomVoice/VoiceDesign call this `instruct`.
        if "instruct" not in params:
            raise HTTPException(
                status_code=400, detail=f"'{request.model}' does not take instructions"
            )
        kwargs["instruct"] = request.instructions

    return kwargs


def to_float32(audio: mx.array) -> np.ndarray:
    # bf16 models can return bfloat16, which numpy can't convert directly.
    return np.array(audio.astype(mx.float32)).reshape(-1)


async def synthesize(
    speech_model: ActiveModel, model: Any, kwargs: dict[str, Any]
) -> tuple[np.ndarray, int]:
    """Step the generator on the MLX thread, one segment at a time, so chat tokens can interleave."""
    segments = []
    sample_rate = getattr(model, "sample_rate", None)
    results = model.generate(**kwargs)
    while (result := await speech_model.run(next, results, None)) is not None:
        segments.append(await speech_model.run(to_float32, result.audio))
        sample_rate = getattr(result, "sample_rate", None) or sample_rate

    if not segments or sample_rate is None:
        raise HTTPException(status_code=500, detail="Model produced no audio")
    return np.concatenate(segments), int(sample_rate)


def resample(audio: np.ndarray, rate: int, target: int) -> np.ndarray:
    """Linear interpolation; fine for speech, and only used when a model's rate differs from 24kHz."""
    if rate == target:
        return audio
    positions = np.arange(round(len(audio) * target / rate)) * (rate / target)
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)


def encode_audio(audio: np.ndarray, sample_rate: int, fmt: str) -> bytes:
    """Float samples in [-1, 1] to mono 16-bit little-endian PCM, raw or in a WAV container."""
    if fmt == "pcm":
        audio, sample_rate = (
            resample(audio, sample_rate, PCM_SAMPLE_RATE),
            PCM_SAMPLE_RATE,
        )
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    if fmt == "pcm":
        return pcm16

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16)
    return buffer.getvalue()


async def run_speech(speech_model: ActiveModel, request: SpeechRequest) -> bytes:
    """`speech_model` is its own slot, so TTS stays resident beside the chat or image model."""
    async with speech_model.session():
        try:
            model = await speech_model.load(
                request.model_key(), lambda: load_model(request.model)
            )
        except RepositoryNotFoundError:
            # Hugging Face also reports gated or private repos this way.
            raise HTTPException(
                status_code=404,
                detail=f"Model '{request.model}' not found on Hugging Face or in the local cache",
            )
        except ValueError as e:
            # mlx-audio raises this for repos whose architecture it can't run as TTS.
            raise HTTPException(
                status_code=400,
                detail=f"'{request.model}' is not a supported TTS model: {e}",
            )

        kwargs = generate_kwargs(model, request)
        audio, sample_rate = await synthesize(speech_model, model, kwargs)

    # Encoding is plain numpy, so it runs after the lock is released.
    return encode_audio(audio, sample_rate, request.response_format)

import wave
from pathlib import Path

TTS_MODEL = "mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
# TODO: Remove this when I've heard the results and favour Kokoro for tests when this working
PROD_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit"


def test_speech_returns_wav(client):
    speech_file_path = Path(__file__).parent / "speech.wav"
    with client.audio.speech.with_streaming_response.create(
        model=TTS_MODEL,
        voice="serena",
        input="The quick brown fox jumped over the lazy dog.",
        response_format="wav",
    ) as response:
        response.stream_to_file(speech_file_path)
    with wave.open(str(speech_file_path)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
        assert wav.getnframes() > 0


def test_speech_returns_wav_better_model(client):
    speech_file_path = Path(__file__).parent / "speech_prod.wav"
    with client.audio.speech.with_streaming_response.create(
        model=PROD_MODEL,
        voice="serena",
        input="The quick brown fox jumped over the lazy dog.",
        response_format="wav",
    ) as response:
        response.stream_to_file(speech_file_path)
    with wave.open(str(speech_file_path)) as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
        assert wav.getnframes() > 0

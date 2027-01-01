import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

from conftest import data_uri
from malax.vlm_runner import GenerationStats, stream_mlx_generate

OTTER = (
    "https://upload.wikimedia.org/wikipedia/commons/d/d3/Fischotter%2C_Lutra_Lutra.JPG"
)
GOLDFISH = "Invent a name for a pet goldfish."


def test_answers_question(api):
    r = api.create(
        system="You are a coding assistant that talks like a pirate.",
        user="How do I check if a Python object is an instance of a class?",
    )
    assert "isinstance" in r.text


def test_text_runner_does_not_leak_prefill_progress_into_output(monkeypatch, capsys):
    class FakeActiveModel:
        def __init__(self):
            self.model = SimpleNamespace(
                language_model=object(), config=SimpleNamespace(model_type="test")
            )
            self.processor = SimpleNamespace(
                apply_chat_template=lambda *_args, **_kwargs: "prompt",
                encode=lambda text, *, add_special_tokens: list(range(len(text))),
            )

        @asynccontextmanager
        async def session(self):
            yield

        async def load(self, *_args, **_kwargs):
            return self.model, self.processor, self.model.config

        async def run(self, function, *args, **kwargs):
            return function(*args, **kwargs)

    def fake_stream_generate(*_args, **_kwargs):
        print("prompt prefill: 0/10 tokens")
        print("prompt prefill: 4/10 tokens")
        print("prompt prefill: 10/10 tokens")
        yield SimpleNamespace(
            text="answer",
            generation_tokens=1,
            prompt_tokens=10,
            finish_reason="stop",
        )

    monkeypatch.setattr("malax.vlm_runner.stream_generate", fake_stream_generate)
    monkeypatch.setattr("malax.vlm_runner.make_prompt_cache", lambda _model: [])

    async def generate():
        chunks = stream_mlx_generate(
            active_model=FakeActiveModel(),
            model_name="test/model",
            max_tokens=10,
            temperature=None,
            top_p=None,
            messages=[{"role": "user", "content": "hello"}],
            images=[],
            stats=GenerationStats(),
        )
        return "".join([delta.text async for delta in chunks])

    response_text = asyncio.run(generate())
    output = capsys.readouterr().out

    assert response_text == "answer"
    assert "prompt prefill: 0/10 tokens" in output
    assert "prompt prefill: 4/10 tokens" in output
    assert "prompt prefill: 10/10 tokens" in output
    assert "prompt prefill" not in response_text


def test_basic_question(api, model):
    r = api.create(
        model=model,
        user="What is two plus two?",
        temperature=0,
    )
    assert "4" in r.text or "four" in r.text.lower()


def test_stream(api, model):
    out = api.stream(
        model=model,
        user="Count from 1 to 5 separated by spaces.",
        temperature=0,
        max_tokens=512,
    )
    assert all(str(n) in out for n in range(1, 6))


def test_truncates_at_token_limit(api):
    r = api.create(
        user="Write a long essay about the history of the Python language.",
        max_tokens=16,
    )
    assert r.truncated


def test_stops_naturally_under_token_limit(api):
    # A reply that ends on its own must not be reported as truncated, even with a tight limit.
    r = api.create(
        user="Reply with only the word 'yes' and nothing else.",
        temperature=0,
        max_tokens=32,
    )
    assert "yes" in r.text.lower(), (
        f"model didn't follow the prompt, so this test proves nothing: {r.text!r}"
    )
    assert not r.truncated


def test_temperature_zero_is_deterministic(api):
    def ask():
        return api.create(user=GOLDFISH, temperature=0, max_tokens=32)

    assert ask().text == ask().text


def test_high_temperature_varies(api):
    def ask():
        return api.create(user=GOLDFISH, temperature=1.5, top_p=0.95, max_tokens=32)

    assert ask().text != ask().text


def test_image_input(api):
    r = api.create(
        system="You are a helpful assistant that describes images.",
        user="What is in this image?",
        image_url=OTTER,
    )
    assert "otter" in r.text


def test_data_uri_image_input(api):
    # The UI's only image path, and it needs no network.
    r = api.create(
        user="What fruit is in this image? Answer in one word.",
        image_url=data_uri("apple.jpg", "image/jpeg"),
        temperature=0,
    )
    assert "apple" in r.text.lower()

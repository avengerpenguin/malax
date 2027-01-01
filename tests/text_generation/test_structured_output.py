import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from malax import vlm_runner
from malax.mlx_runtime import ActiveModel
from malax.vlm_runner import GenerationStats
from conftest import MODEL

pytestmark = pytest.mark.slow

PERSON_SCHEMA = {
    "name": "person",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": False,
    },
}
EXTRACT = [{"role": "user", "content": "Ada Lovelace died in 1852, aged 36."}]


def content(client, model=MODEL, **kwargs) -> str:
    return (
        client.chat.completions.create(model=model, temperature=0, **kwargs)
        .choices[0]
        .message.content
    )


def test_json_object(client):
    text = content(
        client,
        messages=[
            {"role": "user", "content": "List the three primary colours as JSON."}
        ],
        response_format={"type": "json_object"},
    )
    assert isinstance(json.loads(text), dict)


@pytest.mark.asyncio
async def test_failed_json_setup_does_not_prevent_unload(monkeypatch):
    class Model:
        language_model = object()
        config = SimpleNamespace(model_type="test")

    class Tokenizer:
        def encode(self, text, *, add_special_tokens):
            return [*([1] if add_special_tokens else []), *range(len(text))]

    tokenizer = Tokenizer()

    def fail_setup(tokenizer, schema):
        raise ValueError("Cannot build JSON logits processor")

    monkeypatch.setattr(vlm_runner, "resolve_model_path", lambda _name: "local/test")
    monkeypatch.setattr(
        vlm_runner, "load", lambda *_args, **_kwargs: (Model(), tokenizer)
    )
    monkeypatch.setattr(vlm_runner, "load_config", lambda _path: Model.config)
    monkeypatch.setattr(vlm_runner, "render_prompt", lambda *args, **kwargs: "prompt")
    monkeypatch.setattr(vlm_runner, "make_prompt_cache", lambda _model: [])
    monkeypatch.setattr(vlm_runner, "json_logits_processors", fail_setup)

    with ThreadPoolExecutor(max_workers=1) as executor:
        active_model = ActiveModel(executor)
        chunks = vlm_runner.stream_mlx_generate(
            active_model=active_model,
            model_name=MODEL,
            max_tokens=8,
            temperature=0,
            top_p=None,
            messages=EXTRACT,
            images=[],
            stats=GenerationStats(),
            schema={"type": "object"},
        )
        with pytest.raises(
            ValueError, match="Cannot build JSON logits processor"
        ) as error:
            await anext(chunks)

        await active_model.unload()
        assert error.value.__traceback__ is not None


def test_json_schema(client):
    data = json.loads(
        content(
            client,
            messages=EXTRACT,
            response_format={"type": "json_schema", "json_schema": PERSON_SCHEMA},
        )
    )
    assert data.keys() == {"name", "age"}
    assert "ada" in data["name"].lower() and data["age"] == 36


def test_schema_holds_when_prompt_asks_otherwise(client, model):
    # Proves enforcement rather than cooperation; only constrained decoding passes this.
    data = json.loads(
        content(
            client,
            model,
            messages=[{"role": "user", "content": "Write a short poem about the sea."}],
            response_format={"type": "json_schema", "json_schema": PERSON_SCHEMA},
        )
    )
    assert data.keys() == {"name", "age"} and isinstance(data["age"], int)


def test_sdk_parse_with_pydantic_model(client, model):
    # The SDK builds the strict schema itself, so this covers what real clients send.
    class Person(BaseModel):
        name: str
        age: int

    completion = client.chat.completions.parse(
        model=model, temperature=0, messages=EXTRACT, response_format=Person
    )
    person = completion.choices[0].message.parsed
    assert person is not None and person.age == 36


def test_stream_json_schema(client, model):
    chunks = client.chat.completions.create(
        model=model,
        temperature=0,
        messages=EXTRACT,
        response_format={"type": "json_schema", "json_schema": PERSON_SCHEMA},
        stream=True,
    )
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert json.loads(text).keys() == {"name", "age"}

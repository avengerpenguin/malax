import json

import pytest
from pydantic import BaseModel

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


def content(client, **kwargs) -> str:
    return (
        client.chat.completions.create(model=MODEL, temperature=0, **kwargs)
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


def test_schema_holds_when_prompt_asks_otherwise(client):
    # Proves enforcement rather than cooperation; only constrained decoding passes this.
    data = json.loads(
        content(
            client,
            messages=[{"role": "user", "content": "Write a short poem about the sea."}],
            response_format={"type": "json_schema", "json_schema": PERSON_SCHEMA},
        )
    )
    assert data.keys() == {"name", "age"} and isinstance(data["age"], int)


def test_sdk_parse_with_pydantic_model(client):
    # The SDK builds the strict schema itself, so this covers what real clients send.
    class Person(BaseModel):
        name: str
        age: int

    completion = client.chat.completions.parse(
        model=MODEL, temperature=0, messages=EXTRACT, response_format=Person
    )
    person = completion.choices[0].message.parsed
    assert person is not None and person.age == 36


def test_stream_json_schema(client):
    chunks = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=EXTRACT,
        response_format={"type": "json_schema", "json_schema": PERSON_SCHEMA},
        stream=True,
    )
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert json.loads(text).keys() == {"name", "age"}

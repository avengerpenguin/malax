import re
import uuid


def test_multi_turn_prompt_cache(api, model):
    cache_key = f"test-pet-recall-{uuid.uuid4().hex}"
    system = "You are a helpful assistant. Answer briefly."
    first_prompt = "My cat is named Mango. What kind of animal is my pet?"

    # Turn 1: seeds the KV cache for `cache_key`
    r1 = api.create(
        model=model,
        system=system,
        user=first_prompt,
        temperature=0,
        prompt_cache_key=cache_key,
    )
    assert r1.text
    assert r1.cached_tokens == 0

    # Turn 2: reuses the cached prefix and appends the follow-up turn
    r2 = api.create(
        model=model,
        system=system,
        history=[
            ("user", first_prompt),
            ("assistant", r1.text),
        ],
        user="What is my cat's name?",
        temperature=0,
        prompt_cache_key=cache_key,
    )
    assert r2.text and re.search(r"\bmango\b", r2.text, re.IGNORECASE), r2
    assert 0 < r2.cached_tokens < r2.input_tokens

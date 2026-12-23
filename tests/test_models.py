import pytest

from conftest import MODEL


ZIMAGE_REPO = "filipstrand/Z-Image-Turbo-mflux-4bit"
ZIMAGE = f"z_image.ZImage/{ZIMAGE_REPO}"
GGUF_REPO = "unsloth/Qwen3-0.6B-GGUF"
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
MIXED_REPO = "owner/mixed"
SPLIT_REPO = "owner/split-only"
SPLIT_REVISION_REPO = "owner/split-across-revisions"
PLAIN_GGUF_REPO = "owner/plain-gguf"


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    from malax import server

    def cache_files(repo_id, *files, revision="0" * 40):
        repo = tmp_path / f"models--{repo_id.replace('/', '--')}"
        snapshot = repo / "snapshots" / revision
        for filename in files:
            path = snapshot / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()

    for repo_id in (MODEL, ZIMAGE_REPO):
        cache_files(repo_id, "config.json")
    cache_files(
        GGUF_REPO,
        "config.json",
        "Qwen3-0.6B-Q4_K_M.gguf",
        "weights/Qwen3-0.6B-Q8_0.gguf",
        "Qwen3-0.6B-Q5_K_M.gguf",
        "weights/Qwen3-0.6B-Q5_K_M.gguf",
        "mmproj-Q4_K_M.gguf",
        "mmproj-F16.gguf",
    )
    cache_files(GGUF_REPO, "Qwen3-0.6B-Q4_K_M.gguf", revision="1" * 40)
    cache_files(
        QWEN4_REPO,
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        "UD-IQ4_XXS/Qwen4-35B-A3B-UD-IQ4_XXS-00001-of-00002.gguf",
    )
    cache_files(MIXED_REPO, "model-Q4_K_M.gguf", "model.safetensors")
    cache_files(SPLIT_REPO, "model-Q4_K_M-00001-of-00002.gguf")
    cache_files(
        SPLIT_REVISION_REPO,
        "model-Q4_K_M-00001-of-00002.gguf",
    )
    cache_files(
        SPLIT_REVISION_REPO,
        "model-Q4_K_M-00002-of-00002.gguf",
        revision="1" * 40,
    )
    cache_files(PLAIN_GGUF_REPO, "weights/model.gguf")

    scan_cache_dir = server.scan_cache_dir
    monkeypatch.setattr(server, "scan_cache_dir", lambda: scan_cache_dir(tmp_path))


def test_list_models(client, model_cache):
    models = client.models.list()
    model_names = [model.id for model in models.data]
    assert MODEL in model_names
    assert ZIMAGE in model_names


def test_gguf_models_include_quant_suffix(client, model_cache):
    models = client.models.list()
    assert [model.id for model in models.data if model.repo_id == GGUF_REPO] == [
        f"{GGUF_REPO}:Q4_K_M",
        f"{GGUF_REPO}:Q8_0",
    ]
    assert [model.id for model in models.data if model.repo_id == QWEN4_REPO] == [
        f"{QWEN4_REPO}:UD-IQ4_XS",
    ]
    assert [model.id for model in models.data if model.repo_id == MIXED_REPO] == [
        MIXED_REPO,
        f"{MIXED_REPO}:Q4_K_M",
    ]
    assert not any(model.repo_id == SPLIT_REPO for model in models.data)
    assert not any(model.repo_id == SPLIT_REVISION_REPO for model in models.data)
    assert not any(model.repo_id == PLAIN_GGUF_REPO for model in models.data)
    assert not any(model.id.endswith(":None") for model in models.data)


def test_retrieve_active_gguf_quant(http_client, model_cache, server, monkeypatch):
    active_id = f"{GGUF_REPO}:Q4_K_M"
    monkeypatch.setattr(server.state.active_model, "name", active_id)

    response = http_client.get(f"/v1/models/{active_id}")
    assert response.status_code == 200
    assert response.json()["id"] == active_id
    assert response.json()["active"] is True
    assert not http_client.get(f"/v1/models/{GGUF_REPO}:Q8_0").json()["active"]
    assert http_client.get(f"/v1/models/{GGUF_REPO}").status_code == 404


def test_image_models_advertise_their_endpoint(client, model_cache):
    entries = {m.id: m for m in client.models.list().data}
    assert entries[ZIMAGE].endpoint == "/v1/images/generations"
    assert getattr(entries[MODEL], "endpoint", None) is None


def test_retrieve_model(http_client, model_cache):
    # Plain HTTP: the slash in repo ids is the point, and SDKs may percent-encode it.
    assert http_client.get(f"/v1/models/{MODEL}").json()["id"] == MODEL
    assert http_client.get("/v1/models/nobody/nothing").status_code == 404


def test_health_and_ui(http_client):
    assert http_client.get("/health").json()["status"] == "ok"
    ui = http_client.get("/")
    assert ui.status_code == 200 and "<main" in ui.text


@pytest.mark.slow
@pytest.mark.local_only
def test_switches_between_chat_and_image_models(client):
    def active():
        return [m.id for m in client.models.list().data if getattr(m, "active", False)]

    def ask():
        return client.chat.completions.create(
            model=MODEL, max_tokens=8, messages=[{"role": "user", "content": "Say hi."}]
        )

    ask()
    assert active() == [MODEL]

    client.images.generate(
        model=ZIMAGE, prompt="a red square", size="256x256", extra_body={"steps": 2}
    )
    # Image models are keyed by JSON; active_model_id must unwrap it.
    assert active() == [ZIMAGE]

    assert ask().choices[0].message.content  # and back again, after unload

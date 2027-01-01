import json
import logging

import pytest
from fastapi import HTTPException

from malax.vlm_runner import Delta

CHAT = {"model": "-", "messages": [{"role": "user", "content": "hello"}]}
LOG_PREFIX = "HTTP request rejected: "


@pytest.fixture
def add_test_route():
    from malax.server import app

    added_routes = []

    def add(path, endpoint):
        app.add_api_route(path, endpoint, methods=["GET"])
        route = app.router.routes[-1]
        added_routes.append(route)
        return route

    yield add

    for route in added_routes:
        app.router.routes.remove(route)


def rejected_requests(caplog):
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == "uvicorn.error" and record.getMessage().startswith(LOG_PREFIX)
    ]


def logged_details(caplog):
    return [
        json.loads(message[len(LOG_PREFIX) :]) for message in rejected_requests(caplog)
    ]


def test_chat_400_logs_actionable_diagnostic(http_client, caplog):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions", json={**CHAT, "tool_choice": "required"}
    )

    assert response.status_code == 400
    assert response.json() == {
        "detail": "tool_choice 'required' needs at least one tool"
    }
    [details] = logged_details(caplog)
    assert details["status_code"] == 400
    assert details["path"] == "/v1/chat/completions"
    assert "needs at least one tool" in details["detail"]


@pytest.mark.parametrize(
    "content, expected_error",
    [
        (b'{"model":"owner/repo:Q4_K_M"}', "Field required"),
        (b'{"model":', "JSON decode error"),
    ],
    ids=["missing-field", "malformed-json"],
)
def test_validation_failures_log_field_diagnostics(
    http_client, caplog, content, expected_error
):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions",
        content=content,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    [details] = logged_details(caplog)
    assert details["status_code"] == 422
    assert details["path"] == "/v1/chat/completions"
    assert any(expected_error in error["msg"] for error in details["errors"])
    assert all("input" not in error for error in details["errors"])
    if expected_error == "Field required":
        assert details["model"] == "owner/repo:Q4_K_M"
    else:
        assert "model" not in details


def test_validation_log_excludes_body_headers_and_query(http_client, caplog):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions?token=query-secret",
        json={
            "model": "owner/repo:Q4_K_M",
            "prompt": "body-secret",
        },
        headers={"authorization": "Bearer header-secret"},
    )

    assert response.status_code == 422
    [message] = rejected_requests(caplog)
    assert "body-secret" not in message
    assert "header-secret" not in message
    assert "query-secret" not in message
    details = json.loads(message[len(LOG_PREFIX) :])
    assert details["path"] == "/v1/chat/completions"
    assert details["model"] == "owner/repo:Q4_K_M"


def test_malformed_huggingface_model_id_is_logged(http_client, caplog):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions",
        json={**CHAT, "model": "owner//repo:tag"},
    )

    assert response.status_code == 400
    [details] = logged_details(caplog)
    assert "Expected a Hugging Face model ID" in details["detail"]
    assert details["model"] == "owner//repo:tag"


@pytest.mark.parametrize(
    "path, payload",
    [
        (
            "/v1/chat/completions",
            {**CHAT, "model": "owner//repo:tag"},
        ),
        (
            "/v1/responses",
            {"model": "owner//repo:tag", "input": "private prompt"},
        ),
    ],
    ids=["chat", "responses"],
)
def test_model_id_is_logged_for_generation_route_errors(
    http_client, caplog, path, payload
):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(path, json=payload)

    assert response.status_code == 400
    [details] = logged_details(caplog)
    assert details["model"] == "owner//repo:tag"
    assert "private prompt" not in rejected_requests(caplog)[0]


def test_model_id_log_is_escaped_and_bounded(http_client, caplog):
    model = "owner//repo:bad\n\x00" + "x" * 700
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post("/v1/chat/completions", json={**CHAT, "model": model})

    assert response.status_code == 400
    [message] = rejected_requests(caplog)
    assert r"owner//repo:bad\n\u0000" in message
    details = json.loads(message[len(LOG_PREFIX) :])
    assert details["model"].startswith("owner//repo:bad\n\x00")
    assert len(details["model"]) <= 512


def test_validation_failure_logs_only_string_model_from_body(http_client, caplog):
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions",
        json={
            "model": "owner/repo:Q4_K_M",
            "prompt": "prompt-secret",
        },
        headers={"authorization": "Bearer header-secret"},
    )

    assert response.status_code == 422
    [message] = rejected_requests(caplog)
    details = json.loads(message[len(LOG_PREFIX) :])
    assert details["model"] == "owner/repo:Q4_K_M"
    assert "prompt-secret" not in message
    assert "header-secret" not in message


def test_full_qwen4_selector_reaches_gguf_loader(http_client, caplog, monkeypatch):
    import malax.gguf_runner as gguf_runner

    model = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
    load_requests = []

    def fail_load(repo, quant):
        load_requests.append((repo, quant))
        raise HTTPException(404, "weights unavailable")

    monkeypatch.setattr(gguf_runner, "load_gguf", fail_load)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions",
        json={**CHAT, "model": model, "stream": True},
    )

    assert response.status_code == 404
    assert load_requests == [("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS")]
    [details] = logged_details(caplog)
    assert details["model"] == model


def test_http_exception_headers_and_response_are_preserved(
    http_client, caplog, add_test_route
):
    async def reject():
        raise HTTPException(
            status_code=418,
            detail="diagnostic",
            headers={"X-Request-Error": "preserved"},
        )

    add_test_route("/_test/exception-headers", reject)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.get("/_test/exception-headers")

    assert response.status_code == 418
    assert response.json() == {"detail": "diagnostic"}
    assert response.headers["x-request-error"] == "preserved"
    assert len(logged_details(caplog)) == 1


def test_http_error_log_escapes_and_bounds_detail(http_client, caplog, add_test_route):
    diagnostic = "first line\nsecond line\x00" + "x" * 2000

    async def reject():
        raise HTTPException(status_code=400, detail=diagnostic)

    add_test_route("/_test/long-diagnostic", reject)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.get("/_test/long-diagnostic")

    assert response.status_code == 400
    [message] = rejected_requests(caplog)
    assert r"first line\nsecond line\u0000" in message
    assert "\nsecond line" not in message
    details = json.loads(message[len(LOG_PREFIX) :])
    assert len(details["detail"]) <= 1024
    assert details["detail"].startswith("first line\nsecond line\x00")


def test_handled_server_error_logs_at_error_level(http_client, caplog, add_test_route):
    async def unavailable():
        raise HTTPException(status_code=503, detail="model backend unavailable")

    add_test_route("/_test/unavailable", unavailable)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.get("/_test/unavailable")

    assert response.status_code == 503
    [record] = [
        record
        for record in caplog.records
        if record.name == "uvicorn.error" and record.getMessage().startswith(LOG_PREFIX)
    ]
    assert record.levelno == logging.ERROR


def test_gguf_stream_startup_failure_is_logged(http_client, caplog, monkeypatch):
    import malax.server as server

    async def fail_before_first_token(**kwargs):
        raise HTTPException(status_code=502, detail="GGUF startup failed")
        yield  # Make this an async generator.

    monkeypatch.setattr(server, "stream_gguf_generate", fail_before_first_token)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post(
        "/v1/chat/completions",
        json={**CHAT, "model": "owner/repo:Q4_K_M", "stream": True},
    )

    assert response.status_code == 502
    assert response.json() == {"detail": "GGUF startup failed"}
    [details] = logged_details(caplog)
    assert details["detail"] == "GGUF startup failed"


def test_successful_generation_is_not_logged_as_rejected(
    http_client, caplog, monkeypatch
):
    import malax.server as server

    async def generate(**kwargs):
        yield Delta("answer")

    monkeypatch.setattr(server, "stream_mlx_generate", generate)
    caplog.set_level(logging.WARNING, logger="uvicorn.error")
    response = http_client.post("/v1/chat/completions", json=CHAT)

    assert response.status_code == 200
    assert rejected_requests(caplog) == []

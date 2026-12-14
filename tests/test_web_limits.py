"""Body/response caps, timeouts, rate limits, and the typed error shape."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from unboundcode.config import ServiceConfig, Settings
from unboundcode.web.ingress import reset_caches
from unboundcode.web.middleware import ServiceGuardMiddleware, _LIMITER


@pytest.fixture
def limited_app(tmp_path, monkeypatch):
    settings = Settings(
        service=ServiceConfig(
            max_request_bytes=1024,
            chat_max_request_bytes=256,
            max_response_bytes=1024,
            request_timeout_seconds=1,
            rate_limit_per_minute=3,
            mutation_limit_per_minute=3,
        )
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    reset_caches()
    _LIMITER._entries.clear()

    app = FastAPI()
    app.add_middleware(ServiceGuardMiddleware)

    @app.get("/api/_ok")
    async def ok():
        return {"ok": True}

    @app.post("/api/_echo")
    async def echo():
        return {"ok": True}

    @app.get("/api/_big")
    async def big():
        return {"data": "x" * 4_000}

    @app.get("/api/_boom")
    async def boom():
        raise RuntimeError("secret traceback detail")

    @app.get("/api/_slow")
    async def slow():
        await asyncio.sleep(5)
        return {"ok": True}

    client = TestClient(app)
    yield client
    client.close()
    _LIMITER._entries.clear()


def test_request_cap_rejects_before_decode(limited_app) -> None:
    response = limited_app.post(
        "/api/_echo",
        content=b"x" * 2_000,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413
    assert response.json() == {
        "error": "Request body is too large",
        "code": "PAYLOAD_TOO_LARGE",
    }


def test_response_cap_is_a_typed_error_not_truncated_json(limited_app) -> None:
    response = limited_app.get("/api/_big")
    assert response.status_code == 413
    body = response.json()
    assert body["code"] == "RESPONSE_TOO_LARGE"
    assert "data" not in body


def test_rate_limit_returns_429_with_retry_after(limited_app) -> None:
    codes = [limited_app.get("/api/_ok").status_code for _ in range(4)]
    assert codes[:3] == [200, 200, 200]
    assert codes[3] == 429
    response = limited_app.get("/api/_ok")
    assert response.status_code == 429
    assert int(response.headers["retry-after"]) >= 1


def test_unhandled_error_has_no_traceback(limited_app) -> None:
    response = limited_app.get("/api/_boom")
    assert response.status_code == 500
    assert response.json() == {
        "error": "Internal server error",
        "code": "INTERNAL_ERROR",
    }
    assert "secret traceback detail" not in response.text
    assert "RuntimeError" not in response.text


def test_timeout_returns_504(limited_app) -> None:
    response = limited_app.get("/api/_slow")
    assert response.status_code == 504
    assert response.json()["code"] == "GATEWAY_TIMEOUT"

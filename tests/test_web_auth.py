"""Route authentication inventory, nonce, cookie, bearer, and WS rejection."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from unboundcode.auth.session import SessionManager
from unboundcode.web import auth as web_auth
from unboundcode.web.ingress import reset_caches
from unboundcode.web.middleware import _LIMITER
from unboundcode.web.server import create_app

_EXEMPT = {
    "/api/auth/bootstrap",
    "/api/messaging/telegram/webhook",
    "/api/messaging/whatsapp/webhook",
    "/api/messaging/webhook/incoming",
    "/api/{full_path:path}",
}


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manager = SessionManager(config_dir=tmp_path)
    monkeypatch.setattr(web_auth, "_manager", manager)
    monkeypatch.setattr(web_auth, "_nonce_path", tmp_path / "web" / "nonces.json")
    reset_caches()
    _LIMITER._entries.clear()
    # Auth/route tests must not replay the developer's real inbound inbox.
    application = create_app(replay_inbox=False)
    yield application
    _LIMITER._entries.clear()


def _flatten(application):
    for route in application.routes:
        if type(route).__name__ == "_IncludedRouter":
            for context in route.effective_candidates():
                methods = set(getattr(context, "methods", set()) or set())
                yield context.path, methods, context.dependant
        elif hasattr(route, "dependant"):
            yield route.path, set(getattr(route, "methods", set()) or set()), route.dependant


def _has_auth(dependant) -> bool:
    if dependant is None:
        return False
    for dependency in dependant.dependencies:
        if dependency.call is web_auth.require_dashboard_session:
            return True
        if _has_auth(dependency):
            return True
    return False


def test_route_inventory_is_exact(app) -> None:
    seen = set()
    for path, methods, dependant in _flatten(app):
        if not path.startswith("/api"):
            continue
        seen.add(path)
        if path in _EXEMPT:
            assert not _has_auth(dependant), f"{path} should be exempt"
            continue
        if not methods:
            # The chat WebSocket authenticates inside the route.
            assert path == "/api/chat"
            continue
        assert _has_auth(dependant), f"{path} is missing the session dependency"
    assert _EXEMPT <= seen
    assert "/api/settings" in seen
    assert "/api/mcp/servers" in seen


def test_unauthenticated_settings_is_401(app) -> None:
    client = TestClient(app)
    try:
        response = client.get("/api/settings")
        assert response.status_code == 401
        assert response.json()["code"] == "UNAUTHORIZED"
    finally:
        client.close()


def test_bootstrap_nonce_single_use_and_cookie(app) -> None:
    nonce = web_auth.mint_bootstrap_nonce()
    client = TestClient(app)
    try:
        first = client.get(
            f"/api/auth/bootstrap?nonce={nonce}", follow_redirects=False
        )
        assert first.status_code == 303
        cookie = first.headers["set-cookie"].lower()
        assert "httponly" in cookie
        assert "samesite=strict" in cookie
        assert "domain=" not in cookie

        second = client.get(
            f"/api/auth/bootstrap?nonce={nonce}", follow_redirects=False
        )
        assert second.status_code == 401
    finally:
        client.close()


def test_bearer_token_authenticates(app, tmp_path: Path) -> None:
    session = web_auth.get_session_manager().create_session(
        name="script", session_type="api", ttl_seconds=60
    )
    client = TestClient(app)
    try:
        response = client.get(
            "/api/settings",
            headers={"Authorization": f"Bearer {session.token}"},
        )
        assert response.status_code == 200
        wrong = client.get(
            "/api/settings", headers={"Authorization": "Bearer wrong-token"}
        )
        assert wrong.status_code == 401
    finally:
        client.close()


def test_mutation_requires_client_header(app) -> None:
    session = web_auth.get_session_manager().create_session(
        name="dashboard", session_type="api", ttl_seconds=60
    )
    client = TestClient(app)
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    try:
        missing = client.post("/api/memory/jobs/tick")
        assert missing.status_code == 403
        assert missing.json()["code"] == "FORBIDDEN"

        accepted = client.post(
            "/api/memory/jobs/tick",
            headers={"X-UnboundCode-Client": "dashboard"},
        )
        assert accepted.status_code == 200
        assert {"woken", "running", "queue_depth", "owner"} <= set(
            accepted.json()
        )
    finally:
        client.close()


def test_websocket_rejected_before_accept(app) -> None:
    client = TestClient(app)
    try:
        with pytest.raises(Exception) as exc:
            with client.websocket_connect("/api/chat") as socket:
                socket.receive_text()
        assert getattr(exc.value, "code", None) == 1008
    finally:
        client.close()


def test_websocket_rejects_foreign_origin(app) -> None:
    session = web_auth.get_session_manager().create_session(
        name="dashboard", session_type="api", ttl_seconds=60
    )
    client = TestClient(app)
    try:
        for origin in (
            "https://attacker.example",
            "http://127.0.0.1.evil.example",
        ):
            with pytest.raises(Exception) as exc:
                with client.websocket_connect(
                    "/api/chat",
                    headers={
                        "origin": origin,
                        "cookie": f"{web_auth.COOKIE_NAME}={session.token}",
                    },
                ) as socket:
                    socket.receive_text()
            assert getattr(exc.value, "code", None) == 1008, origin
    finally:
        client.close()


def test_skill_name_cannot_escape_directory(app) -> None:
    session = web_auth.get_session_manager().create_session(
        name="dashboard", session_type="api", ttl_seconds=60
    )
    client = TestClient(app)
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    try:
        response = client.post(
            "/api/skills/create",
            json={"name": "../escape"},
            headers={"X-UnboundCode-Client": "dashboard"},
        )
        assert response.status_code == 400
        assert not (Path.home() / ".unboundcode" / "escape.yaml").exists()
    finally:
        client.close()


def test_health_is_unauthenticated_and_has_no_paths(app) -> None:
    client = TestClient(app)
    try:
        response = client.get("/v1/health")
        assert response.status_code == 503
        body = response.json()
        assert {
            "status",
            "version",
            "uptime",
            "queue_depth",
            "memory_ok",
            "static_ok",
            "worker_owner",
            "daemon_state",
        } <= set(body)
        assert "project" not in response.text.lower()
    finally:
        client.close()


def test_static_dashboard_and_next_asset_load(app) -> None:
    import re

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        match = re.search(r'/_next/static/[^"\']+\.js', page.text)
        assert match is not None
        asset = client.get(match.group(0))
        assert asset.status_code == 200


def test_provider_key_is_not_written_to_environment(monkeypatch) -> None:
    from unboundcode.web.routes import chat

    monkeypatch.setattr(
        "unboundcode.onboarding.get_provider_api_key",
        lambda provider: "unit-test-secret-key",
    )
    monkeypatch.setattr(
        "unboundcode.onboarding.load_config",
        lambda: {"default_provider": "openai", "providers": {}},
    )
    before = os.environ.get("OPENAI_API_KEY")
    provider = chat._provider_for({"provider": "openai"})
    assert os.environ.get("OPENAI_API_KEY") == before
    assert provider.config.api_key == "unit-test-secret-key"


def test_localhost_is_canonicalized_only_on_the_server_port(app) -> None:
    session = web_auth.get_session_manager().create_session(
        name="canonical", session_type="api", ttl_seconds=60
    )
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    try:
        redirected = client.get(
            "/", headers={"Host": "localhost:8765"}, follow_redirects=False
        )
        assert redirected.status_code == 307
        assert redirected.headers["location"] == "http://127.0.0.1:8765/"

        api = client.get("/api/settings", headers={"Host": "localhost:8765"})
        assert api.status_code == 401
        assert api.json()["code"] == "UNAUTHORIZED"

        rejected = client.get(
            "/api/settings", headers={"Host": "localhost:3000"}
        )
        assert rejected.status_code == 403

        # The dev proxy uses localhost:3000 while the backend listens on 8765;
        # that Host is allowed only for an explicitly dev server.
        dev_app = create_app(dev=True)
        dev_client = TestClient(dev_app, base_url="http://127.0.0.1:8765")
        dev_client.cookies.set(web_auth.COOKIE_NAME, session.token)
        try:
            dev = dev_client.get(
                "/api/settings", headers={"Host": "localhost:3000"}
            )
            assert dev.status_code == 200
        finally:
            dev_client.close()
    finally:
        client.close()


def test_foreign_host_is_rejected_and_no_cors_headers(app) -> None:
    session = web_auth.get_session_manager().create_session(
        name="dashboard", session_type="api", ttl_seconds=60
    )
    client = TestClient(app)
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    try:
        for host in (
            "attacker.example",
            "127.0.0.1.evil.example",
            "localhost.evil.example",
        ):
            hijacked = client.get("/api/settings", headers={"Host": host})
            assert hijacked.status_code == 403, host
        normal = client.get("/api/settings")
        assert normal.status_code == 200
        assert not any(
            key.lower().startswith("access-control-")
            for key in normal.headers
        )
    finally:
        client.close()

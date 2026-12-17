"""Regression tests for the seventh messaging review (N54-N61).

Covers layers 1 (daemon task flow), 2 (web dashboard / ingress),
3 (security and privacy), and 9 (message formatting and chunking).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import unboundcode.messaging as messaging
from unboundcode.config import MessagingConfig, ServiceConfig, Settings
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    OutgoingMessage,
    Platform,
    TelegramAdapter,
    WebhookAdapter,
    _split_message,
)
from unboundcode.web.ingress import reset_caches
from unboundcode.web.middleware import _LIMITER
from unboundcode.web.server import create_app


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


# ── Layer 1: daemon task flow ──────────────────────────────────────────


def test_n54_task_queue_preserves_cross_process_push_and_recovers_running(
    tmp_path: Path,
) -> None:
    """TaskQueue must not drop another process's task and must recover RUNNING."""

    from unboundcode.autonomous.daemon import DaemonTask, TaskQueue, TaskStatus

    queue_dir = tmp_path / "daemon"
    first = TaskQueue(queue_dir)
    task_a = DaemonTask(description="first", source="messaging:telegram:1")
    first.push(task_a)
    popped = first.pop()
    assert popped is not None and popped.task_id == task_a.task_id

    other = TaskQueue(queue_dir)
    task_b = DaemonTask(description="second", source="messaging:telegram:2")
    other.push(task_b)

    # The first process holds stale state. Completing its task must keep B.
    first.complete(task_a.task_id, "done")
    reloaded = TaskQueue(queue_dir)
    done = reloaded.get(task_a.task_id)
    queued = reloaded.get(task_b.task_id)
    assert done is not None and done.status == TaskStatus.COMPLETED
    assert queued is not None and queued.status == TaskStatus.QUEUED

    # Pop B (leaving it RUNNING) so the retry task is the only queued one.
    assert reloaded.pop() is not None
    retry_task = DaemonTask(description="retry", source="manual", max_retries=1)
    reloaded.push(retry_task)
    assert reloaded.pop() is not None
    # Retry semantics: requeued failure returns False; final failure True.
    assert reloaded.fail(retry_task.task_id, "boom") is False
    assert reloaded.pop() is not None
    assert reloaded.fail(retry_task.task_id, "boom") is True

    # A crash leaves the popped task RUNNING; the next daemon start requeues it.
    assert reloaded.recover_running() == 1
    recovered = reloaded.get(task_b.task_id)
    assert recovered is not None and recovered.status == TaskStatus.QUEUED
    assert reloaded.pop() is not None


def test_n55_task_command_uses_chat_rate_limit(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N55: /task starts a model run, so it shares the chat rate limits."""

    from unboundcode.autonomous.daemon import AgentDaemon

    settings = Settings(
        messaging=MessagingConfig(
            allow_task_from_chat=True,
            max_chat_messages_per_minute=1,
            max_total_chat_messages_per_minute=10,
        )
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr(
        AgentDaemon,
        "read_status",
        staticmethod(lambda: {"status": "running"}),
    )
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.register_chat(Platform.TELEGRAM, "42")
    message = IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="/task write a regression test",
    )

    first = asyncio.run(messenger.handle_incoming(message))
    assert first is not None and "submitted" in first.lower()
    second = asyncio.run(messenger.handle_incoming(message))
    assert second is not None and "slow down" in second.lower()


# ── Layer 2: web dashboard and ingress ────────────────────────────────


def test_n57_public_webhook_host_allowed_only_on_ingress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N57: a tunnel may forward the configured public Host to webhooks only."""

    settings = Settings(
        service=ServiceConfig(public_base_url="https://hooks.example.test")
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr("unboundcode.web.server.get_settings", lambda: settings)
    monkeypatch.setattr(
        "unboundcode.messaging._messenger",
        Messenger(config_path=tmp_path / "messaging.json"),
    )
    reset_caches()
    _LIMITER._entries.clear()
    client = TestClient(create_app(replay_inbox=False))
    try:
        accepted = client.post(
            "/api/messaging/telegram/webhook",
            json={"update_id": 1},
            headers={
                "Host": "hooks.example.test",
                "X-Forwarded-For": "203.0.113.5",
                "X-Telegram-Bot-Api-Secret-Token": "secret",
            },
        )
        # The Host guard let it reach the route; no adapter is configured.
        assert accepted.status_code == 503

        bad_host = client.post(
            "/api/messaging/telegram/webhook",
            json={},
            headers={
                "Host": "evil.example.test",
                "X-Forwarded-For": "203.0.113.5",
            },
        )
        assert bad_host.status_code == 403

        dashboard = client.get(
            "/api/messaging/status",
            headers={"Host": "hooks.example.test"},
        )
        assert dashboard.status_code == 403
    finally:
        client.close()
        reset_caches()
        _LIMITER._entries.clear()


# ── Layer 3: security and privacy ─────────────────────────────────────


def test_n56_webhook_url_is_not_logged_or_reported(
    home: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """N56: webhook URLs embed tokens (Slack/Discord); never log or expose them."""

    monkeypatch.setattr(messaging, "SEND_RETRY_DELAY_SECONDS", 0.001)
    url = "https://hooks.slack.com/services/T000/B000/SUPERSECRETTOKEN"
    adapter = WebhookAdapter(url, "signing-secret")

    class _Client:
        is_closed = False

        async def post(self, url: str, json: dict, headers: dict) -> Any:
            raise httpx.ConnectError(f"failed for {url}")

    adapter._http = _Client()  # type: ignore[assignment]
    with caplog.at_level(logging.ERROR):
        assert not asyncio.run(
            adapter.send(
                OutgoingMessage(
                    platform=Platform.WEBHOOK, chat_id="chat", text="hello"
                )
            )
        )
    assert "SUPERSECRETTOKEN" not in caplog.text
    assert "SUPERSECRETTOKEN" not in adapter._last_error

    messenger = Messenger(config_path=home / "messaging.json")
    messenger.adapters = {Platform.WEBHOOK: adapter}
    adapter._last_error = f"Webhook failed for {url}"
    status = messenger.get_status()
    assert "SUPERSECRETTOKEN" not in str(status)


def test_n58_dashboard_test_message_uses_redacted_send(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N58: the test endpoint must pass through Messenger.send redaction."""

    from unboundcode.auth.session import SessionManager
    from unboundcode.web import auth as web_auth

    class _Adapter:
        platform = Platform.TELEGRAM

        def __init__(self) -> None:
            self.sent: list[str] = []
            self._last_error = ""
            self._last_api_error = ""

        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            self.sent.append(message.text)
            return True

        async def close(self) -> None:
            pass

    adapter = _Adapter()
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.adapters = {Platform.TELEGRAM: adapter}
    monkeypatch.setattr("unboundcode.messaging._messenger", messenger)

    manager = SessionManager(config_dir=tmp_path / "web")
    monkeypatch.setattr(web_auth, "_manager", manager)
    session = manager.create_session(
        name="dash", session_type="api", ttl_seconds=60
    )
    client = TestClient(create_app(replay_inbox=False))
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2"
    try:
        response = client.post(
            "/api/messaging/test",
            json={
                "platform": "telegram",
                "chat_id": "42",
                "text": f"test key {secret}",
            },
            headers={"X-UnboundCode-Client": "dashboard"},
        )
        assert response.status_code == 200
        assert response.json()["ok"] is True
        assert adapter.sent
        assert secret not in adapter.sent[0]
        assert "[REDACTED]" in adapter.sent[0]
    finally:
        client.close()


# ── Layer 9: message formatting and chunking ──────────────────────────


def test_n59_split_message_preserves_indentation_and_utf16_limit() -> None:
    """N59: splits keep code indentation and count emoji as two units."""

    text = "\n".join(f"    item{index}" for index in range(60))
    chunks = _split_message(text, 120)
    assert len(chunks) > 1
    assert all(_units(chunk) <= 120 for chunk in chunks)
    assert all(chunk.startswith("    item") for chunk in chunks)

    emoji = "\U0001F600" * 30
    emoji_chunks = _split_message(emoji, 20)
    assert len(emoji_chunks) == 3
    assert all(_units(chunk) <= 20 for chunk in emoji_chunks)
    assert "".join(emoji_chunks) == emoji


def test_n60_telegram_chunks_use_utf16_limit_and_quote_only_first() -> None:
    """N60: Telegram counts UTF-16 units; only chunk one quotes the message."""

    adapter = TelegramAdapter("token")
    calls: list[dict[str, Any]] = []

    async def fake_send(data: dict[str, Any]) -> dict[str, Any]:
        calls.append(dict(data))
        return {"ok": True}

    adapter._send_message_request = fake_send  # type: ignore[method-assign]
    message = OutgoingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        text="\U0001F600" * 2100,
        reply_to_message_id="7",
    )
    assert asyncio.run(adapter.send(message)) is True
    assert len(calls) >= 2
    assert all(_units(call["text"]) <= 4000 for call in calls)
    assert "reply_to_message_id" in calls[0]
    assert all("reply_to_message_id" not in call for call in calls[1:])


def test_n61_webhook_splits_long_message_with_signature() -> None:
    """N61: a long generic webhook reply is split and each chunk is signed."""

    class _Response:
        status_code = 204

    class _Client:
        is_closed = False

        def __init__(self) -> None:
            self.calls: list[tuple[dict[str, Any], dict[str, str]]] = []

        async def post(
            self, url: str, json: dict[str, Any], headers: dict[str, str]
        ) -> _Response:
            self.calls.append((dict(json), dict(headers)))
            return _Response()

    adapter = WebhookAdapter("https://hooks.example.test/hook", "secret")
    client = _Client()
    adapter._http = client  # type: ignore[assignment]
    text = " ".join(["word"] * 700)
    assert asyncio.run(
        adapter.send(
            OutgoingMessage(
                platform=Platform.WEBHOOK, chat_id="chat", text=text
            )
        )
    )
    assert len(client.calls) >= 2
    assert all(
        _units(payload["text"]) <= 2000 for payload, _ in client.calls
    )
    assert all(
        headers.get("X-Webhook-Signature") for _, headers in client.calls
    )

"""Regression tests for the ninth messaging review (layers 7-8).

Covers provider API details (N67-N68) and cross-platform runtime behavior
(N69): Telegram webhook conflicts, Twilio verification/prefixes, Green API
extended text, Discord payloads, webhook URL checks, Windows-safe atomic
replacement, unreadable config protection, PID checks, and UTF-8 status.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import unboundcode.auth.file_security as file_security
import unboundcode.messaging as messaging
import unboundcode.messaging_attach as messaging_attach
from unboundcode.config import ServiceConfig, Settings
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    OutgoingMessage,
    Platform,
    TelegramAdapter,
    WebhookAdapter,
    WhatsAppAdapter,
    WhatsAppGreenAPIAdapter,
    is_valid_webhook_url,
)
from unboundcode.messaging_attach import (
    AttachmentHost,
    AttachmentStore,
    PollingLock,
    await_attachment,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr("unboundcode.config._settings", Settings())
    return tmp_path


class _FakeLock:
    def release(self) -> None:
        pass


class _Response:
    def __init__(
        self,
        status_code: int,
        data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._data = data
        self.headers = headers or {}
        self.text = ""

    def json(self) -> Any:
        if isinstance(self._data, Exception):
            raise self._data
        return self._data


def _tg_update(update_id: int, text: str) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "date": int(time.time()),
            "text": text,
            "chat": {"id": 42, "type": "private"},
            "from": {"id": 42, "first_name": "owner"},
        },
    }


# ── Layer 7: provider API details (N67-N68) ───────────────────────────


def test_n67_telegram_drain_retries_failed_delete_webhook(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    state = {"deletes": 0, "cleared": False, "gets": 0, "seen": []}

    async def fake_delete_webhook() -> bool:
        state["deletes"] += 1
        if state["deletes"] == 1:
            return False
        state["cleared"] = True
        return True

    async def fake_get_updates(
        offset: int = 0, timeout: int = 30
    ) -> list[dict[str, Any]]:
        if not state["cleared"]:
            adapter._last_api_error = (
                "Conflict: can't use getUpdates while webhook is active"
            )
            return []
        adapter._last_api_error = ""
        state["gets"] += 1
        if state["gets"] == 1:
            return [_tg_update(10, "stale")]
        if state["gets"] == 2:
            return []
        stop.set()
        return [_tg_update(11, "new")]

    async def fake_get_me() -> dict[str, Any]:
        return {"username": "bot"}

    class _Messenger:
        adapters: dict[Any, Any] = {}
        _registered_chats: dict[Any, Any] = {}

        async def process_and_reply(self, message: IncomingMessage) -> None:
            state["seen"].append(message.text)

    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)

    asyncio.run(
        adapter.start_polling(
            _Messenger(), interval=0.01, shutdown_event=stop  # type: ignore[arg-type]
        )
    )
    assert state["deletes"] >= 2
    assert state["seen"] == ["new"]


def test_n67_attachment_drain_rejects_api_and_delete_errors(
    home: Path,
) -> None:
    class _Telegram:
        _last_api_error = ""
        deleted = 0

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            self._last_api_error = "Conflict: webhook is active"
            return []

        async def delete_webhook(self) -> bool:
            self.deleted += 1
            return True

    class _GreenError:
        _last_api_error = ""

        async def receive_notification(self):
            self._last_api_error = "API down"
            return None

    class _GreenDeleteFail:
        _last_api_error = ""

        async def receive_notification(self):
            return {"receiptId": 5, "body": {}}

        async def delete_notification(self, receipt: Any) -> bool:
            return False

    record = {
        "platform": "telegram",
        "chat_id": "42",
        "profile": "developer",
        "session_key": "s1",
        "sender_id": "42",
        "created_at": time.time(),
    }

    async def scenario() -> None:
        store = AttachmentStore(home / "attach.json")
        messenger = type("_M", (), {"adapters": {}})()
        host = AttachmentHost(
            object(), record, store=store, messenger=messenger, offset=0
        )
        telegram = _Telegram()
        with pytest.raises(RuntimeError, match="webhook"):
            await host._drain(telegram)
        assert telegram.deleted == 1
        with pytest.raises(RuntimeError, match="API down"):
            await host._drain(_GreenError())
        with pytest.raises(RuntimeError, match="deleteNotification"):
            await host._drain(_GreenDeleteFail())

    asyncio.run(scenario())


def test_n67_handshake_clears_stale_telegram_webhook(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "s1")

    class _Adapter:
        platform = Platform.TELEGRAM
        _last_api_error = ""

        def __init__(self) -> None:
            self.cleared = False
            self.deletes = 0
            self.sent_attach = False

        def is_configured(self) -> bool:
            return True

        def poll_identity(self) -> str:
            return "identity"

        async def delete_webhook(self) -> bool:
            self.deletes += 1
            self.cleared = True
            return True

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            await asyncio.sleep(0.001)
            if not self.cleared:
                self._last_api_error = "Conflict: webhook is active"
                return []
            self._last_api_error = ""
            if not self.sent_attach:
                self.sent_attach = True
                return [_tg_update(13, f"/attach {code}")]
            return []

        async def handle_webhook(self, update: dict[str, Any]):
            message = update.get("message")
            if not message:
                return None
            return IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id=str(message["chat"]["id"]),
                sender_id=str(message["from"]["id"]),
                sender_name="owner",
                text=message["text"],
                timestamp=message["date"],
                message_id=str(message["message_id"]),
            )

    adapter = _Adapter()

    class _Messenger:
        adapters = {Platform.TELEGRAM: adapter}

    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)
    real_sleep = asyncio.sleep

    async def fast_sleep(_: float) -> None:
        await real_sleep(0.001)

    monkeypatch.setattr(messaging_attach.asyncio, "sleep", fast_sleep)

    async def scenario() -> AttachmentHost:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "s1",
            code,
            store=store,
            messenger=_Messenger(),
            ttl=30,
        )
        assert host is not None
        host._stop.set()
        for task in host._tasks:
            task.cancel()
        await asyncio.gather(*host._tasks, return_exceptions=True)
        return host

    host = asyncio.run(scenario())
    assert adapter.deletes == 1
    assert host.chat_id == "42"


def test_n68_twilio_setup_verifies_before_saving(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unboundcode.cli import app

    real = Messenger(config_path=home / "cli-twilio.json")
    monkeypatch.setattr(messaging, "get_messenger", lambda: real)
    import unboundcode.terminal_menu as terminal_menu

    monkeypatch.setattr(terminal_menu, "pick", lambda *args, **kwargs: "twilio")
    runner = CliRunner()

    async def bad_account(self: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(WhatsAppAdapter, "get_account", bad_account)
    bad = runner.invoke(
        app,
        ["messaging", "setup", "whatsapp"],
        input=" AC1 \n token \n +1555 \n",
    )
    assert bad.exit_code == 1
    assert not (home / "cli-twilio.json").exists()

    async def good_account(self: Any) -> dict[str, Any]:
        return {"sid": self.account_sid}

    monkeypatch.setattr(WhatsAppAdapter, "get_account", good_account)
    good = runner.invoke(
        app,
        ["messaging", "setup", "whatsapp"],
        input=" AC1 \n token \n +1555 \n",
    )
    assert good.exit_code == 0, good.output
    saved = json.loads((home / "cli-twilio.json").read_text(encoding="utf-8"))
    twilio = saved["adapters"]["whatsapp"]
    assert twilio["backend"] == "twilio"
    assert twilio["account_sid"] == "AC1"
    assert twilio["auth_token"] == "token"
    assert twilio["from_number"] == "whatsapp:+1555"
    assert "messaging pair" in good.output
    assert "restart" in good.output.lower()
    assert Platform.WHATSAPP in real.adapters


def test_n68_web_twilio_setup_verifies_credentials(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from unboundcode.auth.capabilities import Capability
    from unboundcode.auth.session import SessionManager
    from unboundcode.web import auth as web_auth
    from unboundcode.web.server import create_app

    settings = Settings(
        service=ServiceConfig(public_base_url="https://unit.test/")
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr("unboundcode.web.server.get_settings", lambda: settings)
    messenger = Messenger(config_path=home / "web-twilio.json")
    monkeypatch.setattr("unboundcode.messaging._messenger", messenger)
    manager = SessionManager(config_dir=home)
    monkeypatch.setattr(web_auth, "_manager", manager)
    session = manager.create_session(
        name="dash", session_type="api", ttl_seconds=60
    )
    session.capabilities.grant(
        Capability.SYSTEM_CONFIG,
        granted_by="test",
        reason="twilio setup test",
    )
    client = TestClient(create_app())
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    headers = {"X-UnboundCode-Client": "dashboard"}
    payload = {
        "account_sid": " AC2 ",
        "auth_token": " token ",
        "from_number": "+1666",
    }
    try:
        async def bad_account(self: Any) -> dict[str, Any]:
            return {}

        monkeypatch.setattr(WhatsAppAdapter, "get_account", bad_account)
        bad = client.post(
            "/api/messaging/whatsapp/setup", json=payload, headers=headers
        )
        assert bad.status_code == 200
        assert bad.json()["ok"] is False
        assert not (home / "web-twilio.json").exists()

        async def good_account(self: Any) -> dict[str, Any]:
            return {"sid": self.account_sid}

        monkeypatch.setattr(WhatsAppAdapter, "get_account", good_account)
        good = client.post(
            "/api/messaging/whatsapp/setup", json=payload, headers=headers
        )
        assert good.status_code == 200, good.text
        body = good.json()
        assert body["ok"] is True
        assert body["from_number"] == "whatsapp:+1666"
        assert body["webhook_url"] == (
            "https://unit.test/api/messaging/whatsapp/webhook"
        )
        saved = json.loads(
            (home / "web-twilio.json").read_text(encoding="utf-8")
        )
        assert saved["adapters"]["whatsapp"]["account_sid"] == "AC2"
        assert (
            saved["adapters"]["whatsapp"]["from_number"] == "whatsapp:+1666"
        )
    finally:
        client.close()


def test_n68_discord_payload_green_extended_text_and_url_validation(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert is_valid_webhook_url("https://example.test/hook") is True
    assert is_valid_webhook_url(" http://localhost:8000/hook ") is True
    assert is_valid_webhook_url("not-a-url") is False
    assert is_valid_webhook_url("ftp://example.test/hook") is False

    messenger = Messenger(config_path=home / "hook.json")
    with pytest.raises(ValueError, match="Webhook URL"):
        messenger.configure_webhook("not-a-url", "secret")
    with pytest.raises(ValueError, match="Webhook URL"):
        messenger.configure_webhook("ftp://example.test/hook", "secret")
    assert Platform.WEBHOOK not in messenger.adapters
    assert WebhookAdapter("not-a-url").is_configured() is False

    captured: list[dict[str, Any]] = []

    class _Client:
        async def post(self, url: str, **kwargs: Any) -> _Response:
            captured.append({"url": url, **kwargs})
            return _Response(204, headers={})

    adapter = WebhookAdapter(
        "https://discord.com/api/webhooks/123/secret-token", "signing-secret"
    )

    async def fake_client() -> _Client:
        return _Client()

    monkeypatch.setattr(adapter, "_client", fake_client)
    sent = asyncio.run(
        adapter.send(
            OutgoingMessage(
                platform=Platform.WEBHOOK,
                chat_id="ignored",
                text="hello from UnboundCode",
            )
        )
    )
    assert sent is True
    posted = captured[0]
    assert posted["json"] == {"content": "hello from UnboundCode"}
    expected_sig = hmac.new(
        b"signing-secret",
        json.dumps(posted["json"]).encode(),
        hashlib.sha256,
    ).hexdigest()
    assert posted["headers"]["X-Webhook-Signature"] == expected_sig

    generic_captured: list[dict[str, Any]] = []

    class _GenericClient:
        async def post(self, url: str, **kwargs: Any) -> _Response:
            generic_captured.append({"url": url, **kwargs})
            return _Response(200, headers={})

    generic = WebhookAdapter("https://example.test/hook", "secret")

    async def generic_client() -> _GenericClient:
        return _GenericClient()

    monkeypatch.setattr(generic, "_client", generic_client)
    assert asyncio.run(
        generic.send(
            OutgoingMessage(
                platform=Platform.WEBHOOK,
                chat_id="chan",
                text="custom",
            )
        )
    )
    payload = generic_captured[0]["json"]
    assert payload["text"] == "custom"
    assert payload["source"] == "unboundcode"
    assert payload["chat_id"] == "chan"
    assert payload["timestamp"].endswith("+00:00")

    green = WhatsAppGreenAPIAdapter("1", "token")
    extended = {
        "typeWebhook": "incomingMessageReceived",
        "body": {
            "idMessage": "m1",
            "timestamp": 123,
            "senderData": {
                "chatId": "123@c.us",
                "sender": "123@c.us",
                "senderName": "Owner",
            },
            "messageData": {
                "typeMessage": "extendedTextMessage",
                "extendedTextMessageData": {"text": "see https://x.test"},
            },
        },
    }
    msg = asyncio.run(green.handle_webhook(extended))
    assert msg is not None
    assert msg.text == "see https://x.test"
    assert msg.chat_id == "123@c.us"


def test_n68_twilio_account_check_and_normalization() -> None:
    adapter = WhatsAppAdapter(" AC1 ", " token ", " +1555 ")
    assert adapter.account_sid == "AC1"
    assert adapter.auth_token == "token"
    assert adapter.from_number == "whatsapp:+1555"

    client_calls: list[dict[str, Any]] = []

    class _Client:
        def __init__(self, response: _Response) -> None:
            self.response = response

        async def get(self, url: str, auth: Any = None) -> _Response:
            client_calls.append({"url": url, "auth": auth})
            return self.response

    ok = _Client(_Response(200, {"sid": "AC1"}))
    adapter._http = None  # type: ignore[assignment]

    async def use(client: _Client) -> _Client:
        async def get_client() -> _Client:
            return client

        adapter._client = get_client  # type: ignore[method-assign]
        return client

    asyncio.run(use(ok))
    assert asyncio.run(adapter.get_account()) == {"sid": "AC1"}
    assert client_calls[-1]["url"].endswith("/Accounts/AC1.json")
    assert client_calls[-1]["auth"] == ("AC1", "token")

    bad = _Client(_Response(401, {"message": "bad"}))
    asyncio.run(use(bad))
    assert asyncio.run(adapter.get_account()) == {}
    assert "HTTP 401" in adapter._last_error


# ── Layer 8: cross-platform runtime (N69) ─────────────────────────────


@pytest.mark.skipif(os.name != "nt", reason="Windows sharing locks only")
def test_n69_replace_file_retries_windows_sharing_denial(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = home / "source.tmp"
    target = home / "target.json"
    source.write_text("new", encoding="utf-8")
    target.write_text("old", encoding="utf-8")
    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(a: Any, b: Any) -> None:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError("sharing violation")
        real_replace(a, b)

    monkeypatch.setattr(file_security.os, "replace", flaky_replace)
    monkeypatch.setattr(file_security.time, "sleep", lambda _: None)
    file_security.replace_file(source, target)
    assert calls["n"] == 3
    assert target.read_text(encoding="utf-8") == "new"
    assert not source.exists()


def test_n69_unreadable_config_is_not_overwritten(home: Path) -> None:
    config_path = home / "bad-messaging.json"
    original = "{not valid json"
    config_path.write_text(original, encoding="utf-8")
    messenger = Messenger(config_path=config_path)
    assert Platform.TELEGRAM not in messenger.adapters

    with pytest.raises(RuntimeError, match="unreadable"):
        messenger.configure_telegram("111:token")
    assert config_path.read_text(encoding="utf-8") == original
    assert Platform.TELEGRAM not in messenger.adapters

    with pytest.raises(RuntimeError, match="unreadable"):
        messenger.register_chat(Platform.TELEGRAM, "42")
    assert config_path.read_text(encoding="utf-8") == original


def test_n69_pid_alive_and_utf8_status_read(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert messaging_attach._pid_alive(os.getpid()) is True
    assert messaging_attach._pid_alive(0) is False

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait(timeout=15)
    assert messaging_attach._pid_alive(proc.pid) is False

    status_dir = home / ".unboundcode" / "daemon"
    status_dir.mkdir(parents=True, exist_ok=True)
    (status_dir / "status.json").write_text(
        json.dumps({"status": "running", "project_path": "C:/café"}),
        encoding="utf-8",
    )
    from unboundcode.autonomous.daemon import AgentDaemon

    status = AgentDaemon.read_status()
    assert status is not None
    assert status["project_path"] == "C:/café"

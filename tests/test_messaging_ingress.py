"""Signature vectors, replay/dedupe, owner gating, and single-use pairing."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from unboundcode.config import ServiceConfig, Settings
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    Platform,
    consume_pair_code,
    create_pair_code,
)
from unboundcode.web.ingress import reset_caches, sign_generic
from unboundcode.web.middleware import _LIMITER
from unboundcode.web.server import create_app


class FakeAdapter:
    platform = Platform.TELEGRAM

    def __init__(self, platform: Platform, secret: str = "") -> None:
        self.platform = platform
        self.secret = secret
        self.webhook_secret = secret
        self.bot_token = "bot"
        self.auth_token = "twilio-token"
        self.account_sid = "AC123"
        self.message: IncomingMessage | None = None
        self.sent: list[Any] = []

    def is_configured(self) -> bool:
        return True

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        return self.message

    async def send(self, msg) -> bool:
        self.sent.append(msg)
        return True

    async def get_me(self) -> dict:
        return {"username": "bot"}

    async def set_webhook(self, url: str, secret_token: str | None = None) -> bool:
        return True

    async def delete_webhook(self) -> bool:
        return True

    def validate_signature(self, url: str, params: dict, signature: str) -> bool:
        return True


def _message(platform: Platform, chat_id: str = "chat-1", text: str = "hello") -> IncomingMessage:
    return IncomingMessage(
        platform=platform,
        chat_id=chat_id,
        sender_id="sender",
        sender_name="Sender",
        text=text,
        message_id="msg-1",
    )


@pytest.fixture
def ingress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        service=ServiceConfig(public_base_url="https://unit.test")
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr("unboundcode.web.server.get_settings", lambda: settings)
    monkeypatch.setattr(
        "unboundcode.messaging._pair_path", lambda: tmp_path / "pair.json"
    )
    reset_caches()
    _LIMITER._entries.clear()

    messenger = Messenger(config_path=tmp_path / "messaging.json")
    telegram = FakeAdapter(Platform.TELEGRAM, secret="telegram-secret")
    whatsapp = FakeAdapter(Platform.WHATSAPP)
    webhook = FakeAdapter(Platform.WEBHOOK, secret="webhook-secret")
    messenger.adapters = {
        Platform.TELEGRAM: telegram,
        Platform.WHATSAPP: whatsapp,
        Platform.WEBHOOK: webhook,
    }
    monkeypatch.setattr("unboundcode.messaging._messenger", messenger)

    from unboundcode.web.inbox import InboundInbox

    inbox = InboundInbox(tmp_path / "inbox.sqlite3")
    monkeypatch.setattr(
        "unboundcode.web.routes.messaging.get_inbox", lambda: inbox
    )

    client = TestClient(create_app())
    yield {
        "client": client,
        "messenger": messenger,
        "telegram": telegram,
        "whatsapp": whatsapp,
        "webhook": webhook,
        "tmp_path": tmp_path,
    }
    client.close()
    inbox.close()
    reset_caches()
    _LIMITER._entries.clear()


def test_telegram_secret_accepts_and_rejects(ingress) -> None:
    client = ingress["client"]
    telegram = ingress["telegram"]
    telegram.message = _message(Platform.TELEGRAM)
    payload = {"update_id": 10, "message": {"text": "hello"}}

    wrong = client.post(
        "/api/messaging/telegram/webhook",
        json=payload,
        headers={"X-Telegram-Bot-Api-Secret-Token": "wrong"},
    )
    assert wrong.status_code == 401
    assert telegram.sent == []

    accepted = client.post(
        "/api/messaging/telegram/webhook",
        json=payload,
        headers={"X-Telegram-Bot-Api-Secret-Token": "telegram-secret"},
    )
    assert accepted.status_code == 200
    assert len(telegram.sent) == 1


def test_telegram_dedupe_by_update_id(ingress) -> None:
    client = ingress["client"]
    telegram = ingress["telegram"]
    telegram.message = _message(Platform.TELEGRAM)
    payload = {"update_id": 11, "message": {"text": "hello"}}
    headers = {"X-Telegram-Bot-Api-Secret-Token": "telegram-secret"}

    assert client.post(
        "/api/messaging/telegram/webhook", json=payload, headers=headers
    ).status_code == 200
    assert client.post(
        "/api/messaging/telegram/webhook", json=payload, headers=headers
    ).status_code == 200
    assert len(telegram.sent) == 1


def test_twilio_signature_vector_and_host_independence(ingress) -> None:
    client = ingress["client"]
    whatsapp = ingress["whatsapp"]
    whatsapp.message = _message(Platform.WHATSAPP, chat_id="whatsapp:+1")
    params = {
        "AccountSid": "AC123",
        "Body": "hi",
        "From": "whatsapp:+1",
        "MessageSid": "SM-vector-1",
        "To": "whatsapp:+2",
    }
    url = "https://unit.test/api/messaging/whatsapp/webhook"
    combined = url + "".join(f"{key}{params[key]}" for key in sorted(params))
    signature = base64.b64encode(
        hmac.new(b"twilio-token", combined.encode(), hashlib.sha1).digest()
    ).decode()

    forged_url = "http://testserver/api/messaging/whatsapp/webhook"
    forged_combined = forged_url + "".join(
        f"{key}{params[key]}" for key in sorted(params)
    )
    forged = base64.b64encode(
        hmac.new(b"twilio-token", forged_combined.encode(), hashlib.sha1).digest()
    ).decode()
    rejected = client.post(
        "/api/messaging/whatsapp/webhook",
        data=params,
        headers={"X-Twilio-Signature": forged},
    )
    assert rejected.status_code == 403

    accepted = client.post(
        "/api/messaging/whatsapp/webhook",
        data=params,
        headers={"X-Twilio-Signature": signature},
    )
    assert accepted.status_code == 200
    assert len(whatsapp.sent) == 1


def test_generic_timestamp_window_and_replay(ingress) -> None:
    client = ingress["client"]
    webhook = ingress["webhook"]
    webhook.message = _message(Platform.WEBHOOK, chat_id="channel")
    body = json.dumps({"text": "hi", "chat_id": "channel", "message_id": "m-1"}).encode()
    now = int(time.time())

    old = client.post(
        "/api/messaging/webhook/incoming",
        content=body,
        headers={"X-UnboundCode-Signature": sign_generic("webhook-secret", now - 301, body)},
    )
    assert old.status_code == 401

    bad_hex = client.post(
        "/api/messaging/webhook/incoming",
        content=body,
        headers={"X-UnboundCode-Signature": f"t={now},v1={'z' * 64}"},
    )
    assert bad_hex.status_code == 401

    signature = sign_generic("webhook-secret", now, body)
    first = client.post(
        "/api/messaging/webhook/incoming",
        content=body,
        headers={"X-UnboundCode-Signature": signature},
    )
    assert first.status_code == 200
    assert len(webhook.sent) == 1

    replay = client.post(
        "/api/messaging/webhook/incoming",
        content=body,
        headers={"X-UnboundCode-Signature": signature},
    )
    assert replay.status_code == 200
    assert len(webhook.sent) == 1


def test_generic_dedupe_by_message_id(ingress) -> None:
    client = ingress["client"]
    webhook = ingress["webhook"]
    webhook.message = _message(Platform.WEBHOOK, chat_id="channel")
    now = int(time.time())

    first_body = json.dumps({"text": "hi", "chat_id": "channel", "message_id": "same"}).encode()
    second_body = json.dumps({"text": "hi", "chat_id": "channel", "message_id": "same"}).encode()
    for offset, body in enumerate((first_body, second_body)):
        response = client.post(
            "/api/messaging/webhook/incoming",
            content=body,
            headers={
                "X-UnboundCode-Signature": sign_generic(
                    "webhook-secret", now + offset, body
                )
            },
        )
        assert response.status_code == 200
    assert len(webhook.sent) == 1


def test_unpaired_chat_gets_refusal_and_no_agent(ingress) -> None:
    import asyncio

    messenger = ingress["messenger"]
    calls: list[IncomingMessage] = []

    async def handler(msg: IncomingMessage) -> str:
        calls.append(msg)
        return "agent reply"

    messenger.set_handler(handler)
    reply = asyncio.run(
        messenger.handle_incoming(_message(Platform.TELEGRAM, text="do work"))
    )
    assert calls == []
    assert "not paired" in (reply or "").lower()
    assert messenger.is_registered(Platform.TELEGRAM, "chat-1") is False


def test_pairing_is_single_use_and_expires(ingress) -> None:
    messenger = ingress["messenger"]
    code = create_pair_code()
    assert consume_pair_code(code) is True
    assert consume_pair_code(code) is False

    expired = create_pair_code()
    path = ingress["tmp_path"] / "pair.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["expires_at"] = time.time() - 1
    path.write_text(json.dumps(data), encoding="utf-8")
    assert consume_pair_code(expired) is False

    code = create_pair_code()
    assert (
        messenger.pair(
            Platform.TELEGRAM, "new-chat", code, sender_id="new-chat"
        )
        is True
    )
    assert messenger.is_registered(Platform.TELEGRAM, "new-chat") is True
    assert messenger.is_owner(Platform.TELEGRAM, "new-chat") is True
    assert messenger.pair(Platform.TELEGRAM, "second-chat", code) is False


def test_auto_registration_is_off_by_default(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.messaging._pair_path", lambda: tmp_path / "pair.json"
    )
    messenger = Messenger(config_path=tmp_path / "messaging.json")
    assert messenger._auto_register is False
    # The dead auto_register() helper is gone (audit finding 14): pairing is
    # the only way in, and an unpaired chat stays unregistered.
    assert not hasattr(messenger, "auto_register")
    assert messenger.is_registered(Platform.TELEGRAM, "stranger") is False


def test_owner_removal_on_disk_is_seen_on_the_next_message(tmp_path: Path) -> None:
    config_path = tmp_path / "messaging.json"
    messenger = Messenger(config_path=config_path)
    messenger.register_chat(Platform.TELEGRAM, "owner-chat")
    assert messenger.is_registered(Platform.TELEGRAM, "owner-chat")

    data = json.loads(config_path.read_text(encoding="utf-8"))
    data["registered_chats"]["telegram"] = []
    data["owner_chats"].pop("telegram", None)
    config_path.write_text(json.dumps(data), encoding="utf-8")

    assert messenger.is_registered(Platform.TELEGRAM, "owner-chat") is False
    assert messenger.is_owner(Platform.TELEGRAM, "owner-chat") is False


def test_twilio_setup_refuses_without_public_url(tmp_path, monkeypatch) -> None:
    from unboundcode.auth.session import SessionManager
    from unboundcode.web import auth as web_auth

    settings = Settings(service=ServiceConfig(public_base_url=""))
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr(
        "unboundcode.messaging._pair_path", lambda: tmp_path / "pair.json"
    )
    messenger = Messenger(config_path=tmp_path / "messaging.json")
    monkeypatch.setattr("unboundcode.messaging._messenger", messenger)
    manager = SessionManager(config_dir=tmp_path)
    monkeypatch.setattr(web_auth, "_manager", manager)
    session = manager.create_session(name="dash", session_type="api", ttl_seconds=60)
    # Messaging setup persists credentials, so it requires SYSTEM_CONFIG —
    # grant it the way the loopback bootstrap session does.
    from unboundcode.auth.capabilities import Capability

    session.capabilities.grant(
        Capability.SYSTEM_CONFIG,
        granted_by="test",
        reason="messaging setup test",
    )

    client = TestClient(create_app())
    client.cookies.set(web_auth.COOKIE_NAME, session.token)
    try:
        response = client.post(
            "/api/messaging/whatsapp/setup",
            json={"account_sid": "AC1", "auth_token": "token"},
            headers={"X-UnboundCode-Client": "dashboard"},
        )
        assert response.status_code == 400
        assert response.json()["code"] == "INVALID_REQUEST"
    finally:
        client.close()

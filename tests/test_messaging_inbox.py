"""Durable inbox: persist-before-ack, one row per SID, and startup replay."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from unboundcode.config import ServiceConfig, Settings
from unboundcode.messaging import IncomingMessage, Messenger, Platform
from unboundcode.web.inbox import InboundInbox
from unboundcode.web.ingress import reset_caches
from unboundcode.web.server import create_app


class FakeWhatsApp:
    """A Twilio adapter whose parse step can be made to fail on purpose."""

    platform = Platform.WHATSAPP
    auth_token = "twilio-token"
    account_sid = "AC123"

    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.fail_parse = False

    def is_configured(self) -> bool:
        return True

    def validate_signature(self, url: str, params: dict, signature: str) -> bool:
        return True

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        if self.fail_parse:
            raise RuntimeError("parse failed")
        return IncomingMessage(
            platform=Platform.WHATSAPP,
            chat_id=payload.get("From", "whatsapp:+1"),
            sender_id=payload.get("From", ""),
            sender_name="Sender",
            text=payload.get("Body", ""),
            message_id=payload.get("MessageSid"),
        )

    async def send(self, msg) -> bool:
        self.sent.append(msg)
        return True


@pytest.fixture
def inbox_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(service=ServiceConfig(public_base_url="https://unit.test"))
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr("unboundcode.web.server.get_settings", lambda: settings)
    monkeypatch.setattr(
        "unboundcode.messaging._pair_path", lambda: tmp_path / "pair.json"
    )
    reset_caches()

    store = InboundInbox(tmp_path / "inbox.sqlite3")
    monkeypatch.setattr(
        "unboundcode.web.routes.messaging.get_inbox", lambda: store
    )

    messenger = Messenger(config_path=tmp_path / "messaging.json")
    whatsapp = FakeWhatsApp()
    messenger.adapters = {Platform.WHATSAPP: whatsapp}
    monkeypatch.setattr("unboundcode.messaging._messenger", messenger)

    client = TestClient(create_app())
    yield client, whatsapp, store
    client.close()
    store.close()
    reset_caches()


def _params(message_sid: str = "SM-1") -> dict[str, str]:
    return {
        "AccountSid": "AC123",
        "Body": "hi",
        "From": "whatsapp:+1",
        "MessageSid": message_sid,
        "To": "whatsapp:+2",
    }


def _post(client: TestClient, params: dict[str, str]):
    url = "https://unit.test/api/messaging/whatsapp/webhook"
    combined = url + "".join(f"{key}{params[key]}" for key in sorted(params))
    signature = base64.b64encode(
        hmac.new(b"twilio-token", combined.encode(), hashlib.sha1).digest()
    ).decode()
    return client.post(
        "/api/messaging/whatsapp/webhook",
        data=params,
        headers={"X-Twilio-Signature": signature},
    )


def test_webhook_stores_then_delivers(inbox_app) -> None:
    client, whatsapp, store = inbox_app

    response = _post(client, _params())

    assert response.status_code == 200
    row = store.get("SM-1")
    assert row is not None
    assert row["status"] == "done"
    assert store.pending_count() == 0
    assert len(whatsapp.sent) == 1


def test_duplicate_sid_replies_once(inbox_app) -> None:
    client, whatsapp, store = inbox_app

    assert _post(client, _params()).status_code == 200
    assert _post(client, _params()).status_code == 200

    assert len(whatsapp.sent) == 1
    assert store.pending_count() == 0


def test_failed_row_is_reported_and_replayed(inbox_app) -> None:
    client, whatsapp, store = inbox_app
    whatsapp.fail_parse = True

    assert _post(client, _params("SM-2")).status_code == 200
    row = store.get("SM-2")
    assert row is not None
    assert row["status"] == "failed"
    assert "parse failed" in row["last_error"]

    # A retry of a row that already failed must not be acknowledged as handled.
    assert _post(client, _params("SM-2")).status_code == 503

    # The next start retries it instead of leaving it failed forever.
    from unboundcode.web.routes.messaging import replay_pending_inbox

    whatsapp.fail_parse = False
    assert asyncio.run(replay_pending_inbox()) == 1
    assert store.get("SM-2")["status"] == "done"
    assert len(whatsapp.sent) == 1


def test_one_row_per_sid_and_reopen_keeps_payload(tmp_path: Path) -> None:
    store = InboundInbox(tmp_path / "inbox.sqlite3")

    assert store.record("SM-1", platform="whatsapp", payload={"Body": "hi"}) == (
        True,
        "pending",
    )
    assert store.record("SM-1", platform="whatsapp", payload={"Body": "again"}) == (
        False,
        "pending",
    )
    assert store.payload("SM-1") == {"Body": "hi"}
    store.close()

    reopened = InboundInbox(tmp_path / "inbox.sqlite3")
    try:
        assert reopened.payload("SM-1") == {"Body": "hi"}
        assert reopened.pending_count() == 1
    finally:
        reopened.close()


def test_claim_is_exclusive_and_stale_rows_return_to_pending(tmp_path: Path) -> None:
    store = InboundInbox(tmp_path / "inbox.sqlite3")
    try:
        store.record("SM-1", platform="whatsapp", payload={})

        assert store.claim("SM-1") is True
        assert store.claim("SM-1") is False
        assert store.pending_count() == 0

        assert store.reset_stale() == 1
        assert store.get("SM-1")["status"] == "pending"
        assert store.pending_count() == 1
    finally:
        store.close()


def test_rows_older_than_the_replay_window_are_not_retried(tmp_path: Path) -> None:
    store = InboundInbox(tmp_path / "inbox.sqlite3")
    try:
        store.record("SM-old", platform="whatsapp", payload={})
        # Age the row the way a long outage would, then simulate a restart.
        store._connection().execute(
            "UPDATE inbound_message SET received_at = received_at - 86401"
        )

        assert store.reset_stale() == 0
        assert store.get("SM-old")["status"] == "failed"
        assert store.get("SM-old")["last_error"] == "expired before delivery"
        assert store.pending_rows() == []
    finally:
        store.close()


def test_reading_an_absent_inbox_does_not_create_it(tmp_path: Path) -> None:
    store = InboundInbox(tmp_path / "missing.sqlite3")
    try:
        assert store.reset_stale() == 0
        assert store.pending_rows() == []
        assert store.pending_count() == 0
        assert not (tmp_path / "missing.sqlite3").exists()
    finally:
        store.close()

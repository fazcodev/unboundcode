"""Regression tests for the fourth messaging review (N33–N38)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

import unboundcode.messaging as messaging
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    Platform,
    TelegramAdapter,
)
from unboundcode.messaging_attach import (
    ApprovalBroker,
    AttachmentHost,
    AttachmentStore,
    _approval_digest,
    _callback_incoming,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def test_n33_daemon_chat_approval_uses_safe_digest() -> None:
    from unboundcode.autonomous.daemon import _chat_approval_prompt

    assert (
        _chat_approval_prompt(
            "bash_execute", {"command": "cat secret"}, "manual"
        )
        is None
    )
    write = _chat_approval_prompt(
        "file_write",
        {"path": "a.txt", "content": "launch code 1234"},
        "manual",
    )
    assert write is not None
    assert "a.txt" in write
    assert "launch code" not in write
    move = _chat_approval_prompt(
        "file_move",
        {"source": "C:/a", "destination": "C:/b"},
        "Protected directory",
    )
    assert move is not None
    assert "C:/a" in move and "C:/b" in move
    assert (
        _chat_approval_prompt("memory_save", {"content": "launch code"}, "manual")
        is None
    )
    assert (
        _approval_digest("file_move", {"source": "a", "destination": "b"})
        is not None
    )


def test_n34_daemon_polling_waits_for_lock_and_recovers(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    attempts = {"n": 0}
    waiting_error: dict[str, str] = {}

    class _Lock:
        def release(self) -> None:
            pass

    def fake_acquire(platform: Any, owner: str = "daemon") -> Any:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return None
        waiting_error["value"] = adapter._last_error
        return _Lock()

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        stop.set()
        return []

    async def fake_delete_webhook() -> dict:
        return {"ok": True}

    async def fake_get_me() -> dict:
        return {"username": "bot"}

    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.01)
    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock", fake_acquire
    )
    monkeypatch.setattr(
        "unboundcode.messaging_attach.last_polling_refusal",
        lambda platform: "telegram polling refused: held by attachment (pid 1)",
    )

    asyncio.run(adapter.start_polling(object(), interval=0.01, shutdown_event=stop))  # type: ignore[arg-type]
    assert attempts["n"] == 2
    assert "held by attachment" in waiting_error.get("value", "")
    assert adapter._last_error == ""


def test_n35_active_host_forwards_other_chats_to_default(home: Path) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None
    seen: list[str] = []

    class _Messenger:
        def __init__(self) -> None:
            self.adapters: dict[Any, Any] = {}

        async def process_and_reply(self, message: IncomingMessage) -> None:
            seen.append(message.text)

    class _Adapter:
        def __init__(self) -> None:
            self.calls = 0

        def is_configured(self) -> bool:
            return True

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            self.calls += 1
            if self.calls == 1:
                return [
                    {
                        "update_id": 5,
                        "message": {
                            "message_id": 9,
                            "date": int(time.time()),
                            "text": "hello from chat 99",
                            "chat": {"id": 99},
                            "from": {"id": 99, "first_name": "other"},
                        },
                    }
                ]
            await asyncio.sleep(60)
            return []

        async def handle_webhook(self, update: dict[str, Any]):
            message = update["message"]
            return IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id=str(message["chat"]["id"]),
                sender_id=str(message["from"]["id"]),
                sender_name="other",
                text=message["text"],
                timestamp=message["date"],
                message_id=str(message["message_id"]),
            )

        async def send(self, message: Any) -> bool:
            return True

    async def scenario() -> None:
        adapter = _Adapter()
        messenger = _Messenger()
        messenger.adapters = {Platform.TELEGRAM: adapter}
        host = AttachmentHost(object(), record, store=store, messenger=messenger)
        poll = asyncio.create_task(host._poll(adapter))
        for _ in range(100):
            if seen:
                break
            await asyncio.sleep(0.01)
        host._stop.set()
        poll.cancel()
        await asyncio.gather(poll, return_exceptions=True)
        if host._default_tasks:
            await asyncio.gather(*list(host._default_tasks), return_exceptions=True)

    asyncio.run(scenario())
    assert seen == ["hello from chat 99"]


def test_n36_approval_denies_quickly_when_prompt_send_fails(home: Path) -> None:
    store = AttachmentStore(home / "attach.json", approval_seconds=60)
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    class _Adapter:
        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            return False

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _Adapter()}

    async def scenario() -> tuple[str, float, dict[str, Any]]:
        host = AttachmentHost(object(), record, store=store, messenger=_Messenger())
        broker = ApprovalBroker(host)
        started = time.monotonic()
        answer = await asyncio.wait_for(
            asyncio.to_thread(
                broker.request, "file_read", {"path": "a.py"}, "ask"
            ),
            timeout=5,
        )
        elapsed = time.monotonic() - started
        pending = dict(broker._pending)
        return answer, elapsed, pending

    answer, elapsed, pending = asyncio.run(scenario())
    assert answer == "n"
    assert elapsed < 3.0
    assert pending == {}


def test_n37_stop_does_not_point_to_blocked_start(home: Path) -> None:
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.register_chat(Platform.TELEGRAM, "42")

    def message(text: str) -> IncomingMessage:
        return IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id="42",
            sender_id="42",
            sender_name="owner",
            text=text,
        )

    reply = asyncio.run(messenger.handle_incoming(message("/stop")))
    assert reply is not None
    assert "no longer paired" in reply
    assert "/pair" in reply
    assert "/start" not in reply
    assert messenger.is_registered(Platform.TELEGRAM, "42") is False
    restart = asyncio.run(messenger.handle_incoming(message("/start")))
    assert restart is not None and "not paired" in restart.lower()


def test_n38_callback_message_uses_button_message_id_not_query_id() -> None:
    with_id = _callback_incoming(
        Platform.TELEGRAM,
        {
            "id": "cb1",
            "data": "/status",
            "from": {"id": 42, "first_name": "owner"},
            "message": {
                "message_id": 77,
                "chat": {"id": 42, "type": "private"},
            },
        },
    )
    assert with_id is not None
    assert with_id.message_id == "77"
    without_id = _callback_incoming(
        Platform.TELEGRAM,
        {
            "id": "cb1",
            "data": "/status",
            "from": {"id": 42},
            "message": {"chat": {"id": 42}},
        },
    )
    assert without_id is not None
    assert without_id.message_id == ""

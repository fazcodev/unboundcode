"""Regression tests for the messaging audit fixes (UNBOUNDCODE-MESSAGING-AUDIT.md).

Covers findings 1 (adapter dedupe), 2 (default handler), 4 (watermarks),
7 (approval digest), 8 (WhatsApp group guard), 9 (registry reload),
11 (unified polling delivery), 13 (per-chat serialization), 15 (callbacks).
"""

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
    TelegramChatHandler,
    WhatsAppGreenAPIAdapter,
    load_poll_watermark,
    save_poll_watermark,
)
from unboundcode.messaging_attach import (
    AttachmentHost,
    AttachmentStore,
    PollingLock,
    _approval_digest,
    _next_message,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


# ── Finding 1: polling adapters own a dedupe cache ─────────────────────


def test_polling_adapters_have_dedupe_cache() -> None:
    assert hasattr(TelegramAdapter("token"), "dedupe")
    assert hasattr(WhatsAppGreenAPIAdapter("1", "token"), "dedupe")


class _FakeMessenger:
    def __init__(self) -> None:
        self.seen: list[IncomingMessage] = []

    async def process_and_reply(self, msg: IncomingMessage) -> None:
        self.seen.append(msg)


def test_telegram_polling_processes_an_update_without_crashing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real start_polling loop (finding 1): one update in, one reply out."""

    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    messenger = _FakeMessenger()
    calls = {"n": 0}

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        calls["n"] += 1
        if calls["n"] == 1:
            return []  # backlog drain: nothing queued
        if calls["n"] == 2:
            stop.set()
            return [
                {
                    "update_id": 41,
                    "message": {
                        "message_id": 1,
                        "date": int(time.time()),
                        "text": "hello",
                        "chat": {"id": 42},
                        "from": {"id": 42, "first_name": "owner"},
                    },
                }
            ]
        return []

    async def fake_delete_webhook() -> dict:
        return {}

    async def fake_get_me() -> dict:
        return {"username": "bot"}

    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )

    async def scenario() -> None:
        await adapter.start_polling(messenger, interval=0.01, shutdown_event=stop)  # type: ignore[arg-type]

    asyncio.run(scenario())
    assert [m.text for m in messenger.seen] == ["hello"]
    # Finding 4: the watermark advanced past the processed update.
    assert load_poll_watermark(Platform.TELEGRAM) >= 42


class _FakeLock:
    def release(self) -> None:
        pass


# ── Finding 2: Messenger installs the default chat handler ─────────────


def test_messenger_has_default_handler(home: Path) -> None:
    messenger = Messenger(config_path=home / "messaging.json")
    assert messenger._message_handler is not None


# ── Finding 4: watermarks round-trip and never go backwards ────────────


def test_watermark_round_trip(home: Path) -> None:
    assert load_poll_watermark(Platform.TELEGRAM) == 0
    save_poll_watermark(Platform.TELEGRAM, 100)
    assert load_poll_watermark(Platform.TELEGRAM) == 100
    save_poll_watermark(Platform.TELEGRAM, 50)  # must not regress
    assert load_poll_watermark(Platform.TELEGRAM) == 100
    save_poll_watermark(Platform.WHATSAPP, 7)
    assert load_poll_watermark(Platform.WHATSAPP) == 7


# ── Finding 7: approval digest never carries payloads ──────────────────


def test_approval_digest_hides_file_bodies_and_commands() -> None:
    digest = _approval_digest(
        "file_write", {"path": "src/a.py", "content": "SECRET_BODY" * 100}
    )
    assert digest is not None
    assert "SECRET_BODY" not in digest
    assert "src/a.py" in digest
    # Shell commands cannot be judged from a digest: fail closed.
    assert _approval_digest("bash_execute", {"command": "rm -rf /"}) is None
    # Ordinary calls still summarize.
    ordinary = _approval_digest("file_read", {"path": "README.md"})
    assert ordinary is not None and "README.md" in ordinary


# ── Finding 8: WhatsApp group chats are ignored ────────────────────────


def test_whatsapp_group_messages_are_ignored() -> None:
    adapter = WhatsAppGreenAPIAdapter("1", "token")
    payload = {
        "body": {
            "idMessage": "m1",
            "senderData": {"chatId": "123@g.us", "sender": "999@c.us"},
            "messageData": {
                "typeMessage": "textMessage",
                "textMessageData": {"textMessage": "hi all"},
            },
        }
    }
    assert asyncio.run(adapter.handle_webhook(payload)) is None


# ── Finding 9: registry reloads before mutating ────────────────────────


def test_register_chat_preserves_chats_paired_by_another_process(
    home: Path,
) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.register_chat(Platform.TELEGRAM, "111")
    second = Messenger(config_path=path)
    second.register_chat(Platform.TELEGRAM, "222")
    # The first process must not clobber "222" when it registers "333".
    first.register_chat(Platform.TELEGRAM, "333")
    reloaded = Messenger(config_path=path)
    assert reloaded.is_registered(Platform.TELEGRAM, "111")
    assert reloaded.is_registered(Platform.TELEGRAM, "222")
    assert reloaded.is_registered(Platform.TELEGRAM, "333")


# ── Finding 13: one chat's turns are serialized ────────────────────────


def test_chat_handler_serializes_one_chat(home: Path) -> None:
    handler = TelegramChatHandler()
    order: list[str] = []

    class _Response:
        content = "ok"

    class _Provider:
        async def chat(self, messages: Any, temperature: float = 0.7) -> Any:
            order.append("start")
            await asyncio.sleep(0.05)
            order.append("end")
            return _Response()

    handler._provider = _Provider()  # type: ignore[assignment]
    handler._provider_choice = ("x", "y", "z")
    # _get_provider would otherwise rebuild a real provider from settings.
    handler._get_provider = lambda: handler._provider  # type: ignore[method-assign]

    def msg(text: str) -> IncomingMessage:
        return IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id="42",
            sender_id="42",
            sender_name="owner",
            text=text,
        )

    async def scenario() -> None:
        await asyncio.gather(handler(msg("one")), handler(msg("two")))

    asyncio.run(scenario())
    # Serialized: the second turn does not start until the first ends.
    assert order == ["start", "end", "start", "end"]
    history = handler._histories["42"]
    assert [h["role"] for h in history] == ["user", "assistant", "user", "assistant"]


# ── Post-fix review R1–R8 ──────────────────────────────────────────────


def _tg_update(update_id: int, text: str) -> dict[str, Any]:
    return {
        "update_id": update_id,
        "message": {
            "message_id": update_id,
            "date": int(time.time()),
            "text": text,
            "chat": {"id": 42},
            "from": {"id": 42, "first_name": "owner"},
        },
    }


class _HandshakeAdapter:
    """Telegram-shaped fake: get_updates + handle_webhook, like the real one."""

    def __init__(self, batches: list[list[dict[str, Any]]]) -> None:
        self.batches = batches
        self.calls = 0

    def is_configured(self) -> bool:
        return True

    async def get_updates(self, offset: int = 0, timeout: int = 30):
        self.calls += 1
        if self.batches:
            return self.batches.pop(0)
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


def test_r1_handshake_scans_past_non_attach_messages(home: Path) -> None:
    """R1: a non-attach message must not livelock the handshake — the
    /attach later in the same batch is still found, and the skipped id is
    remembered without advancing the persisted watermark past it."""
    adapter = _HandshakeAdapter(
        [[_tg_update(10, "hello"), _tg_update(11, "/attach CODE1234")]]
    )
    skipped: set[int] = set()

    async def scenario() -> tuple[IncomingMessage | None, int]:
        return await _next_message(adapter, 0, skipped)

    message, offset = asyncio.run(scenario())
    assert message is not None and message.text == "/attach CODE1234"
    assert offset == 12
    assert skipped == {10}
    # The watermark was NOT advanced past the skipped message.
    assert load_poll_watermark(Platform.TELEGRAM) == 0


def test_r1_no_attach_batch_advances_in_memory_only(home: Path) -> None:
    adapter = _HandshakeAdapter([[_tg_update(5, "hi"), _tg_update(6, "yo")]])
    skipped: set[int] = set()

    async def scenario() -> tuple[IncomingMessage | None, int]:
        return await _next_message(adapter, 0, skipped)

    message, offset = asyncio.run(scenario())
    assert message is None
    assert offset == 7  # in-memory advance, no livelock
    assert skipped == {5, 6}
    assert load_poll_watermark(Platform.TELEGRAM) == 0


def test_r2_attached_host_persists_watermark(home: Path) -> None:
    """R2: the attached poller persists its offset after each batch."""
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    class _Adapter:
        def __init__(self) -> None:
            self.sent: list[str] = []
            self.calls = 0

        def is_configured(self) -> bool:
            return True

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            self.calls += 1
            await asyncio.sleep(0.01)  # a real long-poll blocks; yield here too
            if self.calls == 1:
                return [_tg_update(99, "/help")]
            return []

        async def handle_webhook(self, update: dict[str, Any]):
            message = update["message"]
            return IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                sender_id="42",
                sender_name="owner",
                text=message["text"],
                timestamp=int(time.time()),
                message_id="99",
            )

        async def send(self, message: Any) -> bool:
            self.sent.append(message.text)
            return True

    class _Messenger:
        def __init__(self, adapter: _Adapter) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}

    async def scenario() -> None:
        host = AttachmentHost(
            object(), record, store=store, messenger=_Messenger(_Adapter())
        )
        # One batch, then stop: run _poll as a task and stop it after the
        # watermark lands (the loop itself only exits on _stop).
        poll = asyncio.create_task(
            host._poll(host.messenger.adapters[Platform.TELEGRAM])
        )
        for _ in range(100):
            if load_poll_watermark(Platform.TELEGRAM) >= 100:
                break
            await asyncio.sleep(0.02)
        host._stop.set()
        poll.cancel()
        await asyncio.gather(poll, return_exceptions=True)

    asyncio.run(scenario())
    assert load_poll_watermark(Platform.TELEGRAM) >= 100


def test_r4_polling_lock_records_owner_kind(tmp_path: Path) -> None:
    """R4: the daemon's lock names the daemon, not an attachment."""
    path = tmp_path / "telegram.lock"
    daemon_lock = PollingLock(Platform.TELEGRAM, path=path, owner="daemon")
    assert daemon_lock.acquire()[0] is True
    try:
        from unboundcode.service import worker_lock

        owner = worker_lock.current_owner(path) or {}
        assert owner.get("owner") == "daemon"
        # And a terminal attach refusal names the daemon + its remedy.
        other = PollingLock(Platform.TELEGRAM, path=path)
        acquired, reason = other.acquire()
        assert acquired is False
        assert "daemon" in reason and "agent stop" in reason
    finally:
        daemon_lock.release()


def test_r5_digest_hides_free_text_arguments() -> None:
    """R5: free-text string args (memory content, queries) never reach chat."""
    digest = _approval_digest(
        "memory_save", {"content": "the launch code is 1234", "scope": "project"}
    )
    assert digest is not None
    assert "launch code" not in digest
    assert "scope=project" in digest
    # Numeric/bool flags are still shown (safe to judge).
    flagged = _approval_digest("file_read", {"path": "a.py", "offset": 5})
    assert flagged is not None and "offset=5" in flagged


def test_r7_callback_message_has_no_fabricated_timestamp(
    home: Path,
) -> None:
    """R7: callback_query has no date; timestamp must be 0, not now()."""
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    async def scenario() -> float:
        host = AttachmentHost(object(), record, store=store, messenger=object())
        message = host._callback_message(
            {
                "id": "cb1",
                "data": "/status",
                "from": {"id": 42, "first_name": "owner"},
                "message": {"chat": {"id": 42}},
            }
        )
        assert message is not None
        return float(message.timestamp or 0)

    assert asyncio.run(scenario()) == 0.0


def test_r8_detach_cancels_the_turn_task(home: Path) -> None:
    """R8: on detach timeout the turn task is cancelled, not just announced."""
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    class _Adapter:
        def __init__(self) -> None:
            self.sent: list[str] = []

        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            self.sent.append(message.text)
            return True

    class _Messenger:
        def __init__(self, adapter: _Adapter) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}

    async def scenario() -> tuple[bool, _Adapter]:
        adapter = _Adapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_Messenger(adapter)
        )
        cancelled: list[bool] = []

        async def slow_turn() -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled.append(True)
                raise

        task = asyncio.create_task(slow_turn())
        host._turn_task = task
        host._tasks.append(task)
        host._running = True
        store.detach_wait_seconds = 0
        await host.detach("requested")
        return bool(cancelled), adapter

    was_cancelled, adapter = asyncio.run(scenario())
    assert was_cancelled is True
    assert any("A running turn was stopped." in text for text in adapter.sent)

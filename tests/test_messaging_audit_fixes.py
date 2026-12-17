"""Regression tests for the messaging audit fixes (UNBOUNDCODE-MESSAGING-AUDIT.md).

Covers findings 1 (adapter dedupe), 2 (default handler), 4 (watermarks),
7 (approval digest), 8 (WhatsApp group guard), 9 (registry reload),
11 (unified polling delivery), 13 (per-chat serialization), 15 (callbacks).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

import unboundcode.messaging as messaging
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    OutgoingMessage,
    Platform,
    TelegramAdapter,
    TelegramChatHandler,
    WhatsAppAdapter,
    WhatsAppGreenAPIAdapter,
    load_poll_watermark,
    reset_poll_watermark,
    save_poll_watermark,
)
from unboundcode.messaging_attach import (
    ApprovalBroker,
    AttachmentHost,
    AttachmentStore,
    PollingLock,
    _approval_digest,
    _next_message,
    await_attachment,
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
    history = handler._histories["telegram:42"]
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
    /attach later in the same batch is still found, consuming only up to
    and including it, without advancing the persisted watermark."""
    adapter = _HandshakeAdapter(
        [[_tg_update(10, "hello"), _tg_update(11, "/attach CODE1234")]]
    )

    async def scenario() -> tuple[IncomingMessage | None, int]:
        return await _next_message(adapter, 0)

    message, offset = asyncio.run(scenario())
    assert message is not None and message.text == "/attach CODE1234"
    assert offset == 12
    # The watermark was NOT advanced past the skipped message.
    assert load_poll_watermark(Platform.TELEGRAM) == 0


def test_r1_no_attach_batch_advances_in_memory_only(home: Path) -> None:
    adapter = _HandshakeAdapter([[_tg_update(5, "hi"), _tg_update(6, "yo")]])

    async def scenario() -> tuple[IncomingMessage | None, int]:
        return await _next_message(adapter, 0)

    message, offset = asyncio.run(scenario())
    assert message is None
    assert offset == 7  # in-memory advance, no livelock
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


# ── Post-fix review N1–N14 ─────────────────────────────────────────────


def test_n1_handshake_answers_skipped_telegram_messages(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N1: Telegram's offset acknowledges earlier updates, so the handshake
    must answer skipped messages instead of consuming them silently."""
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    adapter = _HandshakeAdapter(
        [[_tg_update(10, "hello"), _tg_update(11, f"/attach {code}")]]
    )

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}
            self.seen: list[str] = []

        async def process_and_reply(self, msg: IncomingMessage) -> None:
            self.seen.append(msg.text)

    messenger = _Messenger()
    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)

    async def scenario() -> AttachmentHost:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "agent:main:s1",
            code,
            store=store,
            messenger=messenger,
            ttl=30,
        )
        assert host is not None
        for task in host._tasks:
            task.cancel()
        await asyncio.gather(*host._tasks, return_exceptions=True)
        return host

    host = asyncio.run(scenario())
    assert host.chat_id == "42"
    assert messenger.seen == ["hello"]
    assert load_poll_watermark(Platform.TELEGRAM) >= 12


def test_n2_whatsapp_poller_skips_receipts_at_or_below_watermark(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N2: a notification whose delete failed must not replay after restart."""
    save_poll_watermark(Platform.WHATSAPP, 50)
    adapter = WhatsAppGreenAPIAdapter("1", "token")
    stop = asyncio.Event()
    deleted: list[int] = []
    calls = {"n": 0}

    def payload(receipt: int, text: str, message_id: str) -> dict[str, Any]:
        return {
            "receiptId": receipt,
            "typeWebhook": "incomingMessageReceived",
            "body": {
                "idMessage": message_id,
                "timestamp": int(time.time()),
                "senderData": {
                    "chatId": "123@c.us",
                    "sender": "123@c.us",
                    "senderName": "owner",
                },
                "messageData": {
                    "typeMessage": "textMessage",
                    "textMessageData": {"textMessage": text},
                },
            },
        }

    async def fake_receive() -> dict[str, Any] | None:
        calls["n"] += 1
        if calls["n"] == 1:
            return payload(50, "old", "m50")
        if calls["n"] == 2:
            stop.set()
            return payload(51, "new", "m51")
        return None

    async def fake_delete(receipt: int) -> bool:
        deleted.append(receipt)
        return True

    monkeypatch.setattr(adapter, "receive_notification", fake_receive)
    monkeypatch.setattr(adapter, "delete_notification", fake_delete)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    messenger = _FakeMessenger()

    asyncio.run(adapter.start_polling(messenger, interval=0.01, shutdown_event=stop))
    assert [m.text for m in messenger.seen] == ["new"]
    assert deleted == [50, 51]
    assert load_poll_watermark(Platform.WHATSAPP) == 51


def test_n2_attached_host_skips_old_whatsapp_receipt(home: Path) -> None:
    save_poll_watermark(Platform.WHATSAPP, 10)
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.WHATSAPP, "developer", "agent:main:s1")
    record = store.consume_code(
        code, Platform.WHATSAPP, "123@c.us", "123@c.us"
    )
    assert record is not None
    deleted: list[int] = []

    class _Adapter:
        def __init__(self) -> None:
            self.calls = 0

        def is_configured(self) -> bool:
            return True

        async def receive_notification(self) -> dict[str, Any] | None:
            self.calls += 1
            if self.calls == 1:
                return {"receiptId": 10}
            if self.calls == 2:
                return {"receiptId": 11}
            await asyncio.sleep(0.05)
            return None

        async def delete_notification(self, receipt: int) -> bool:
            deleted.append(receipt)
            return True

        async def handle_webhook(self, notification: dict[str, Any]):
            if notification.get("receiptId") == 11:
                return IncomingMessage(
                    platform=Platform.WHATSAPP,
                    chat_id="123@c.us",
                    sender_id="123@c.us",
                    sender_name="owner",
                    text="new",
                    timestamp=time.time(),
                )
            return None

        async def send(self, message: Any) -> bool:
            return True

    class _Messenger:
        def __init__(self, adapter: _Adapter) -> None:
            self.adapters = {Platform.WHATSAPP: adapter}

    async def scenario() -> tuple[AttachmentHost, _Adapter]:
        adapter = _Adapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_Messenger(adapter)
        )
        poll = asyncio.create_task(host._poll(adapter))
        for _ in range(100):
            if not host._queue.empty():
                break
            await asyncio.sleep(0.01)
        host._stop.set()
        poll.cancel()
        await asyncio.gather(poll, return_exceptions=True)
        return host, adapter

    host, _ = asyncio.run(scenario())
    assert host._queue.get_nowait() == "new"
    assert deleted == [10, 11]
    assert load_poll_watermark(Platform.WHATSAPP) == 11


def test_n3_watermark_resets_when_credentials_change(home: Path) -> None:
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.configure_telegram("token-one")
    save_poll_watermark(Platform.TELEGRAM, 100)
    messenger.configure_telegram("token-one")
    assert load_poll_watermark(Platform.TELEGRAM) == 100
    messenger.configure_telegram("token-two")
    assert load_poll_watermark(Platform.TELEGRAM) == 0

    messenger.configure_whatsapp_green("1", "tok")
    save_poll_watermark(Platform.WHATSAPP, 50)
    messenger.configure_whatsapp_green("2", "tok")
    assert load_poll_watermark(Platform.WHATSAPP) == 0


def test_n4_config_save_preserves_other_process_adapter(home: Path) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.configure_telegram("token")
    second = Messenger(config_path=path)
    second.configure_webhook("https://example.test/hook", "secret")
    first.register_chat(Platform.TELEGRAM, "111")
    reloaded = Messenger(config_path=path)
    assert Platform.WEBHOOK in reloaded.adapters
    assert reloaded.adapters[Platform.WEBHOOK].webhook_url == "https://example.test/hook"
    assert reloaded.is_registered(Platform.TELEGRAM, "111")


def test_n4_remove_platform_preserves_other_platform(home: Path) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.configure_telegram("token")
    first.register_chat(Platform.TELEGRAM, "111")
    second = Messenger(config_path=path)
    second.configure_webhook("https://example.test/hook", "secret")
    second.register_chat(Platform.WEBHOOK, "chan")
    removed = first.remove_platform(Platform.TELEGRAM)
    assert removed is not None
    reloaded = Messenger(config_path=path)
    assert Platform.TELEGRAM not in reloaded.adapters
    assert Platform.WEBHOOK in reloaded.adapters
    assert reloaded.is_registered(Platform.WEBHOOK, "chan")


def test_n6_approval_close_wakes_pending_request(home: Path) -> None:
    store = AttachmentStore(home / "attach.json", approval_seconds=60)

    class _Host:
        def __init__(self) -> None:
            self.store = store
            self.loop = None
            self.sent: list[str] = []

        async def send(self, text: str) -> None:
            self.sent.append(text)

    async def scenario() -> str:
        host = _Host()
        host.loop = asyncio.get_running_loop()
        broker = ApprovalBroker(host)  # type: ignore[arg-type]
        task = asyncio.create_task(
            asyncio.to_thread(
                broker.request, "file_read", {"path": "a.py"}, "ask"
            )
        )
        for _ in range(100):
            if broker._pending:
                break
            await asyncio.sleep(0.01)
        assert broker._pending
        broker.close()
        return await asyncio.wait_for(task, timeout=2)

    assert asyncio.run(scenario()) == "n"


def test_n7_turn_loop_suppresses_failure_after_detach(home: Path) -> None:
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

    class _Agent:
        host: Any = None

        async def run_remote_turn(self, *args: Any, **kwargs: Any) -> str:
            self.host._stop.set()
            raise RuntimeError("boom")

    async def scenario() -> _Adapter:
        adapter = _Adapter()
        agent = _Agent()
        host = AttachmentHost(
            agent, record, store=store, messenger=_Messenger(adapter)
        )
        agent.host = host
        host._queue.put_nowait("hi")
        await asyncio.wait_for(host._turn_loop(), timeout=2)
        return adapter

    adapter = asyncio.run(scenario())
    assert adapter.sent == []


def test_n8_chat_model_pick_notifies_terminal(home: Path) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    class _Console:
        def __init__(self) -> None:
            self.lines: list[str] = []

        def print(self, text: str) -> None:
            self.lines.append(str(text))

    class _Agent:
        def __init__(self) -> None:
            self.console = _Console()

    async def scenario() -> list[str]:
        host = AttachmentHost(_Agent(), record, store=store, messenger=object())
        host._persist_session_choice("openai", "gpt-4o")
        return host.agent.console.lines

    lines = asyncio.run(scenario())
    assert any("auto-routing paused" in line for line in lines)


def test_n11_whatsapp_timestamp_is_parsed() -> None:
    adapter = WhatsAppGreenAPIAdapter("1", "token")
    payload = {
        "typeWebhook": "incomingMessageReceived",
        "body": {
            "idMessage": "m1",
            "timestamp": 1_700_000_000,
            "senderData": {"chatId": "123@c.us", "sender": "123@c.us"},
            "messageData": {
                "typeMessage": "textMessage",
                "textMessageData": {"textMessage": "hi"},
            },
        },
    }
    message = asyncio.run(adapter.handle_webhook(payload))
    assert message is not None
    assert message.timestamp == 1_700_000_000.0


def test_n10_chat_handler_keys_history_by_platform() -> None:
    handler = TelegramChatHandler()
    telegram = IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="hi",
    )
    whatsapp = IncomingMessage(
        platform=Platform.WHATSAPP,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="hi",
    )
    assert handler._key(telegram) != handler._key(whatsapp)


def test_n12_handshake_lock_refusal_names_handshake(tmp_path: Path) -> None:
    path = tmp_path / "telegram.lock"
    first = PollingLock(Platform.TELEGRAM, path=path, owner="attach-handshake")
    assert first.acquire()[0] is True
    try:
        second = PollingLock(Platform.TELEGRAM, path=path)
        acquired, reason = second.acquire()
        assert acquired is False
        assert "waiting for an attach code" in reason
    finally:
        first.release()


def test_n4_set_transport_persists_without_clobbering_adapter(home: Path) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.configure_telegram("token")
    second = Messenger(config_path=path)
    second.set_transport(Platform.TELEGRAM, "webhook")
    reloaded = Messenger(config_path=path)
    assert reloaded.get_transport(Platform.TELEGRAM) == "webhook"
    assert reloaded.adapters[Platform.TELEGRAM].bot_token == "token"


def test_n4_registry_save_preserves_other_process_transport(home: Path) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.configure_telegram("token")
    second = Messenger(config_path=path)
    second.set_transport(Platform.TELEGRAM, "webhook")
    first.register_chat(Platform.TELEGRAM, "111")
    reloaded = Messenger(config_path=path)
    assert reloaded.get_transport(Platform.TELEGRAM) == "webhook"
    assert reloaded.is_registered(Platform.TELEGRAM, "111")


def test_finding3_daemon_refusal_sets_adapter_error(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = TelegramAdapter("token")
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": None,
    )
    monkeypatch.setattr(
        "unboundcode.messaging_attach.last_polling_refusal",
        lambda platform: "telegram polling refused: held by daemon (pid 1)",
    )
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.01)
    stop = asyncio.Event()

    async def scenario() -> str:
        task = asyncio.create_task(
            adapter.start_polling(_FakeMessenger(), shutdown_event=stop)  # type: ignore[arg-type]
        )
        await asyncio.sleep(0.05)
        error = adapter._last_error
        stop.set()
        await asyncio.wait_for(task, timeout=1)
        return error

    assert "held by daemon" in asyncio.run(scenario())


def test_n10_default_chat_history_persists(tmp_path: Path) -> None:
    path = tmp_path / "history.json"

    class _Response:
        content = "ok"

    class _Provider:
        async def chat(self, messages: Any, temperature: float = 0.7) -> Any:
            return _Response()

    def make_handler() -> TelegramChatHandler:
        handler = TelegramChatHandler(history_path=path)
        handler._provider = _Provider()  # type: ignore[assignment]
        handler._provider_choice = ("x", "y", "z")
        handler._get_provider = lambda: handler._provider  # type: ignore[method-assign]
        return handler

    message = IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="hi",
    )
    asyncio.run(make_handler()(message))
    reloaded = make_handler()
    assert reloaded._histories["telegram:42"][0]["content"] == "hi"
    assert reloaded._histories["telegram:42"][1]["content"] == "ok"
    reloaded.clear_history("telegram:42")
    assert "telegram:42" not in make_handler()._histories


# ── Second post-fix review N13–N20 ─────────────────────────────────────


def test_n13_whatsapp_delete_failure_retries_without_dropping_message(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N13: a failed delete must discard the dedupe entry so the retry sends."""

    adapter = WhatsAppGreenAPIAdapter("1", "token")
    stop = asyncio.Event()
    messenger = _FakeMessenger()
    calls = {"n": 0, "delete": 0}

    def payload() -> dict[str, Any]:
        return {
            "receiptId": 5,
            "typeWebhook": "incomingMessageReceived",
            "body": {
                "idMessage": "m5",
                "timestamp": int(time.time()),
                "senderData": {
                    "chatId": "123@c.us",
                    "sender": "123@c.us",
                    "senderName": "owner",
                },
                "messageData": {
                    "typeMessage": "textMessage",
                    "textMessageData": {"textMessage": "hello"},
                },
            },
        }

    async def fake_receive() -> dict[str, Any] | None:
        calls["n"] += 1
        if calls["n"] <= 2:
            return payload()
        stop.set()
        return None

    async def fake_delete(receipt: int) -> bool:
        calls["delete"] += 1
        return calls["delete"] > 1

    monkeypatch.setattr(adapter, "receive_notification", fake_receive)
    monkeypatch.setattr(adapter, "delete_notification", fake_delete)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    asyncio.run(adapter.start_polling(messenger, interval=0.01, shutdown_event=stop))
    assert [m.text for m in messenger.seen] == ["hello"]
    assert calls["delete"] == 2
    assert load_poll_watermark(Platform.WHATSAPP) == 5


def test_n14_telegram_get_updates_serializes_allowed_updates() -> None:
    """N14: Telegram requires allowed_updates as one JSON string, not repeats."""

    adapter = TelegramAdapter("token")
    captured: dict[str, Any] = {}

    class _Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"ok": True, "result": []}

    class _Client:
        is_closed = False

        async def get(self, url: str, params: dict, timeout: int) -> _Response:
            captured.update(params)
            return _Response()

    adapter._http = _Client()  # type: ignore[assignment]
    asyncio.run(adapter.get_updates(offset=7, timeout=1))
    assert json.loads(captured["allowed_updates"]) == [
        "message",
        "callback_query",
    ]
    assert captured["offset"] == 7


def test_n15_telegram_polling_error_sets_status_and_backs_off(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    calls = {"n": 0}

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        calls["n"] += 1
        if calls["n"] == 1:
            return []  # first-run drain
        adapter._last_api_error = "network down"
        stop.set()
        return []

    async def fake_delete_webhook() -> dict:
        return {}

    async def fake_get_me() -> dict:
        return {"username": "bot"}

    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    asyncio.run(
        adapter.start_polling(_FakeMessenger(), interval=0.01, shutdown_event=stop)  # type: ignore[arg-type]
    )
    assert "network down" in adapter._last_error
    assert calls["n"] == 2


def test_n15_whatsapp_polling_error_sets_status_and_backs_off(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_poll_watermark(Platform.WHATSAPP, 1)
    adapter = WhatsAppGreenAPIAdapter("1", "token")
    stop = asyncio.Event()

    async def fake_receive() -> dict[str, Any] | None:
        adapter._last_api_error = "green down"
        stop.set()
        return None

    monkeypatch.setattr(adapter, "receive_notification", fake_receive)
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    asyncio.run(
        adapter.start_polling(_FakeMessenger(), interval=0.01, shutdown_event=stop)  # type: ignore[arg-type]
    )
    assert "green down" in adapter._last_error


def test_n16_handshake_lock_owner_becomes_attachment(tmp_path: Path) -> None:
    path = tmp_path / "telegram.lock"
    lock = PollingLock(Platform.TELEGRAM, path=path, owner="attach-handshake")
    assert lock.acquire()[0] is True
    try:
        from unboundcode.service import worker_lock

        assert (worker_lock.current_owner(path) or {}).get("owner") == "attach-handshake"
        lock.mark_owner("attachment")
        assert (worker_lock.current_owner(path) or {}).get("owner") == "attachment"
        other = PollingLock(Platform.TELEGRAM, path=path)
        acquired, reason = other.acquire()
        assert acquired is False
        assert "/detach" in reason and "close that terminal" in reason
    finally:
        lock.release()


def test_n16_await_attachment_marks_shared_lock_as_attachment(home: Path) -> None:
    from unboundcode.service import worker_lock

    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    adapter = _HandshakeAdapter([[_tg_update(30, f"/attach {code}")]])

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}

        async def process_and_reply(self, msg: IncomingMessage) -> None:
            pass

    async def scenario() -> dict[str, Any]:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "agent:main:s1",
            code,
            store=store,
            messenger=_Messenger(),  # type: ignore[arg-type]
            ttl=30,
        )
        assert host is not None
        path = home / ".unboundcode" / "messaging_poll_telegram.lock"
        owner = worker_lock.current_owner(path) or {}
        assert owner.get("owner") == "attachment"
        host._stop.set()
        for task in host._tasks:
            task.cancel()
        await asyncio.gather(*host._tasks, return_exceptions=True)
        host._lock.release()
        store.detach(Platform.TELEGRAM, "42")
        return owner

    owner = asyncio.run(scenario())
    assert owner.get("owner") == "attachment"


def test_n21_turn_finishing_during_detach_wait_replies_before_notice(
    home: Path,
) -> None:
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

    class _Agent:
        def __init__(self) -> None:
            self.started = asyncio.Event()

        async def run_remote_turn(self, *args: Any, **kwargs: Any) -> str:
            self.started.set()
            await asyncio.sleep(0.05)
            return "answer"

    async def scenario() -> list[str]:
        adapter = _Adapter()
        agent = _Agent()
        host = AttachmentHost(
            agent, record, store=store, messenger=_Messenger(adapter)
        )
        turn = asyncio.create_task(host._turn_loop())
        host._turn_task = turn
        host._tasks.append(turn)
        host._queue.put_nowait("hi")
        await agent.started.wait()
        store.detach_wait_seconds = 5
        await host.detach("requested")
        return adapter.sent

    sent = asyncio.run(scenario())
    assert sent[0] == "answer"
    assert "Detached" in sent[1]


def test_n17_old_host_stops_when_record_replaced_elsewhere(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None

    class _Adapter:
        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            return True

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _Adapter()}

    class _Lock:
        def __init__(self) -> None:
            self.released = False

        def release(self) -> None:
            self.released = True

    real_sleep = asyncio.sleep

    async def fast_sleep(_: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr("unboundcode.messaging_attach.asyncio.sleep", fast_sleep)

    async def scenario() -> bool:
        lock = _Lock()
        host = AttachmentHost(
            object(),
            record,
            store=store,
            messenger=_Messenger(),
            lock=lock,  # type: ignore[arg-type]
        )
        # A new attach for the same session on another platform removes the
        # old Telegram record. The old host must notice on its expiry tick.
        other_code = store.create_code(
            Platform.WHATSAPP, "developer", "agent:main:s1"
        )
        assert store.consume_code(
            other_code, Platform.WHATSAPP, "123@c.us", "123@c.us"
        )
        await host._expiry_loop()
        return lock.released

    assert asyncio.run(scenario()) is True


def test_n18_old_poller_cannot_overwrite_new_credential_watermark(
    home: Path,
) -> None:
    save_poll_watermark(Platform.TELEGRAM, 100, identity="old-token")
    assert load_poll_watermark(Platform.TELEGRAM, identity="old-token") == 100
    reset_poll_watermark(Platform.TELEGRAM)
    assert load_poll_watermark(Platform.TELEGRAM, identity="new-token") == 0
    # Old poller writes its stale offset after the reset.
    save_poll_watermark(Platform.TELEGRAM, 50, identity="old-token")
    assert load_poll_watermark(Platform.TELEGRAM, identity="new-token") == 0
    save_poll_watermark(Platform.TELEGRAM, 5, identity="new-token")
    save_poll_watermark(Platform.TELEGRAM, 60, identity="old-token")
    assert load_poll_watermark(Platform.TELEGRAM, identity="new-token") == 5
    assert load_poll_watermark(Platform.TELEGRAM, identity="old-token") == 60


def test_n19_handshake_failure_removes_attachment_record(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    adapter = _HandshakeAdapter([[_tg_update(20, f"/attach {code}")]])

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}

        async def process_and_reply(self, msg: IncomingMessage) -> None:
            pass

    async def broken_start(self: AttachmentHost, *, lock_held: bool = False) -> None:
        raise RuntimeError("start failed")

    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)
    monkeypatch.setattr(AttachmentHost, "start", broken_start)

    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="start failed"):
            await await_attachment(
                object(),
                Platform.TELEGRAM,
                "agent:main:s1",
                code,
                store=store,
                messenger=_Messenger(),  # type: ignore[arg-type]
                ttl=30,
            )

    asyncio.run(scenario())
    assert store.get(Platform.TELEGRAM, "42") is None


def test_n20_task_alone_is_a_command_not_llm_chat(home: Path) -> None:
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.register_chat(Platform.TELEGRAM, "42")
    seen: list[str] = []

    async def handler(msg: IncomingMessage) -> str:
        seen.append(msg.text)
        return "llm"

    messenger.set_handler(handler)
    message = IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="/task",
    )
    response = asyncio.run(messenger.handle_incoming(message))
    assert seen == []
    assert response is not None and "task" in response.lower()


def test_n22_telegram_first_run_drain_advances_offset(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    offsets: list[int] = []

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        offsets.append(offset)
        if offset == 0:
            return [{"update_id": 10}, {"update_id": 11}]
        stop.set()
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
    asyncio.run(
        adapter.start_polling(_FakeMessenger(), interval=0.01, shutdown_event=stop)  # type: ignore[arg-type]
    )
    assert offsets[:2] == [0, 12]
    assert load_poll_watermark(Platform.TELEGRAM) >= 12


def test_n23_whatsapp_adapters_split_long_messages() -> None:
    class _Response:
        status_code = 201
        text = ""

    class _Client:
        is_closed = False

        def __init__(self) -> None:
            self.bodies: list[str] = []

        async def post(
            self, url: str, data: dict, auth: tuple[str, str]
        ) -> _Response:
            self.bodies.append(data["Body"])
            return _Response()

    twilio = WhatsAppAdapter("sid", "token", "whatsapp:+1")
    twilio_client = _Client()
    twilio._http = twilio_client  # type: ignore[assignment]
    assert asyncio.run(
        twilio.send(
            OutgoingMessage(
                platform=Platform.WHATSAPP,
                chat_id="whatsapp:+2",
                text="word " * 700,
            )
        )
    )
    assert len(twilio_client.bodies) >= 3
    assert all(len(body) <= 1500 for body in twilio_client.bodies)

    green = WhatsAppGreenAPIAdapter("1", "token")
    sent: list[str] = []

    async def fake_api(method: str, data: dict | None = None) -> dict:
        assert data is not None
        sent.append(data["message"])
        return {"idMessage": "m"}

    green._api_call = fake_api  # type: ignore[method-assign]
    assert asyncio.run(
        green.send(
            OutgoingMessage(
                platform=Platform.WHATSAPP,
                chat_id="123@c.us",
                text="a" * 5000,
            )
        )
    )
    assert len(sent) == 2
    assert all(len(chunk) <= 4000 for chunk in sent)


def test_n24_generic_webhook_pair_accepts_sender_not_equal_chat(home: Path) -> None:
    messenger = Messenger(config_path=home / "messaging.json")
    messenger.configure_webhook("https://example.test/hook", "secret")
    code = messaging.create_pair_code()
    assert messenger.pair(
        Platform.WEBHOOK, "channel", code, sender_id="user"
    ) is True
    assert messenger.is_registered(Platform.WEBHOOK, "channel")


def test_n20_callback_keeps_group_chat_type() -> None:
    adapter = TelegramAdapter("token")
    messenger = _FakeMessenger()

    async def fake_api(method: str, data: dict | None = None) -> dict:
        return {"ok": True}

    adapter._api_call = fake_api  # type: ignore[method-assign]
    callback = {
        "id": "cb1",
        "data": "/status",
        "from": {"id": 42, "first_name": "owner"},
        "message": {"chat": {"id": -100, "type": "supergroup"}},
    }
    asyncio.run(adapter._handle_callback(callback, messenger))
    assert len(messenger.seen) == 1
    assert messenger.seen[0].chat_type == "supergroup"

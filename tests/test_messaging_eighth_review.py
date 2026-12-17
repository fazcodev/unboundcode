"""Regression tests for the eighth messaging review (layers 4-6).

Covers concurrency/lifecycle (N62-N63), storage/config consistency (N65),
and CLI/terminal UX (N66), plus attachment handshake/store races (N64).
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import unboundcode.messaging as messaging
from unboundcode.config import Settings
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    Platform,
    TelegramAdapter,
    WhatsAppGreenAPIAdapter,
    create_pair_code,
    load_poll_watermark,
    save_poll_watermark,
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


class _FakeMessenger:
    def __init__(self) -> None:
        self.seen: list[IncomingMessage] = []
        self.adapters: dict[Platform, Any] = {}
        self._registered_chats: dict[Platform, set[str]] = {}

    async def process_and_reply(self, message: IncomingMessage) -> None:
        self.seen.append(message)

    async def notify_alive(self) -> None:
        pass

    async def notify_shutdown(self) -> None:
        pass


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


# ── Layer 4 + 5: daemon lifecycle and task state (N62) ────────────────


def test_n62_task_queue_terminal_states_and_daemon_cleanup(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Terminal tasks never get requeued; a failed daemon loop stops siblings."""

    from unboundcode.autonomous import daemon as daemon_module
    from unboundcode.autonomous.daemon import (
        AgentDaemon,
        DaemonTask,
        TaskQueue,
        TaskStatus,
    )

    queue = TaskQueue(home / "daemon")
    task = DaemonTask(description="done", source="manual")
    queue.push(task)
    popped = queue.pop()
    assert popped is not None and popped.task_id == task.task_id
    queue.complete(task.task_id, "ok")
    assert queue.fail(task.task_id, "late") is False
    done = queue.get(task.task_id)
    assert done is not None and done.status == TaskStatus.COMPLETED

    queued = DaemonTask(description="still queued", source="manual")
    queue.push(queued)
    queue.complete(queued.task_id, "not running")
    assert queue.fail(queued.task_id, "not running") is False
    still = queue.get(queued.task_id)
    assert still is not None and still.status == TaskStatus.QUEUED

    async def scenario() -> tuple[bool, int]:
        daemon = AgentDaemon(
            project_path=home,
            owns_worker=False,
            write_state=False,
            foreground=False,
        )
        cancelled = asyncio.Event()

        async def failing_main_loop() -> None:
            raise RuntimeError("loop boom")

        async def waiting_loop() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        daemon._main_loop = failing_main_loop  # type: ignore[method-assign]
        daemon._proactive_loop = waiting_loop  # type: ignore[method-assign]
        daemon._watch_stop_file = waiting_loop  # type: ignore[method-assign]
        monkeypatch.setattr(
            daemon_module, "console", daemon_module.Console(quiet=True)
        )
        with pytest.raises(RuntimeError, match="loop boom"):
            await daemon.run()
        remaining = [
            t
            for t in asyncio.all_tasks()
            if t is not asyncio.current_task() and not t.done()
        ]
        return cancelled.is_set(), len(remaining)

    was_cancelled, remaining = asyncio.run(scenario())
    assert was_cancelled is True
    assert remaining == 0


# ── Layer 4: first-run drain retry (N63) ──────────────────────────────


def test_n63_telegram_first_run_drain_retries_before_live(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed first-run drain is retried, so stale updates are not replayed."""

    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    calls = {"n": 0}

    async def fake_get_updates(
        offset: int = 0, timeout: int = 30
    ) -> list[dict[str, Any]]:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("network down during drain")
        if calls["n"] == 2:
            return [_tg_update(10, "stale")]
        if calls["n"] == 3:
            return []
        if calls["n"] == 4:
            stop.set()
            return [_tg_update(11, "new")]
        return []

    async def fake_delete_webhook() -> dict[str, Any]:
        return {"ok": True}

    async def fake_get_me() -> dict[str, Any]:
        return {"username": "bot"}

    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)

    messenger = _FakeMessenger()
    asyncio.run(
        adapter.start_polling(  # type: ignore[arg-type]
            messenger, interval=0.01, shutdown_event=stop
        )
    )
    assert [m.text for m in messenger.seen] == ["new"]
    assert calls["n"] >= 4


def test_n63_whatsapp_first_run_drain_retries_before_live(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Green API drain retries API errors; stale receipts are deleted, not run."""

    adapter = WhatsAppGreenAPIAdapter("1", "token")
    stop = asyncio.Event()
    calls = {"n": 0}
    deleted: list[int] = []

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
            adapter._last_api_error = "green down"
            return None
        adapter._last_api_error = ""
        if calls["n"] == 2:
            return payload(5, "stale", "m5")
        if calls["n"] == 3:
            return None
        if calls["n"] == 4:
            stop.set()
            return payload(6, "new", "m6")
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
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)

    messenger = _FakeMessenger()
    asyncio.run(
        adapter.start_polling(  # type: ignore[arg-type]
            messenger, interval=0.01, shutdown_event=stop
        )
    )
    assert [m.text for m in messenger.seen] == ["new"]
    assert deleted == [5, 6]


# ── Layer 4 + 5: attachment races and handshake resilience (N64) ──────


def test_n64_attachment_touch_is_conditional_and_for_session_reports_errors(
    home: Path,
) -> None:
    store = AttachmentStore(home / "attach.json")
    first_code = store.create_code(
        Platform.TELEGRAM, "developer", "s1", now=1000
    )
    first = store.consume_code(
        first_code, Platform.TELEGRAM, "42", "42", now=1000
    )
    second_code = store.create_code(
        Platform.TELEGRAM, "developer", "s1", now=2000
    )
    second = store.consume_code(
        second_code, Platform.TELEGRAM, "42", "42", now=2000
    )
    assert first is not None and second is not None

    store.touch(
        Platform.TELEGRAM,
        "42",
        expected_created_at=first.get("created_at"),
    )
    current = store.get(Platform.TELEGRAM, "42")
    assert current is not None
    assert float(current.get("last_active") or 0) == 2000

    store.touch(
        Platform.TELEGRAM,
        "42",
        expected_created_at=second.get("created_at"),
    )
    current = store.get(Platform.TELEGRAM, "42")
    assert current is not None
    assert float(current.get("last_active") or 0) > 2000

    corrupt = AttachmentStore(home / "corrupt_attach.json")
    corrupt.path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        corrupt.for_session("s1")


def test_n64_handshake_survives_a_failed_skipped_message_handler(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "s1")

    class _Adapter:
        def __init__(self) -> None:
            self.batches = [[_tg_update(12, "hello"), _tg_update(13, f"/attach {code}")]]

        def is_configured(self) -> bool:
            return True

        def poll_identity(self) -> str:
            return "identity"

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            await asyncio.sleep(0.01)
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

    class _FailingMessenger:
        def __init__(self, adapter: Any) -> None:
            self.adapters = {Platform.TELEGRAM: adapter}

        async def process_and_reply(self, message: IncomingMessage) -> None:
            raise RuntimeError("default chat handler failed")

    adapter = _Adapter()
    messenger = _FailingMessenger(adapter)
    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)

    async def scenario() -> AttachmentHost:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "s1",
            code,
            store=store,
            messenger=messenger,
            ttl=30,
        )
        assert host is not None
        host._stop.set()
        for task in host._tasks:
            task.cancel()
        await asyncio.gather(*host._tasks, return_exceptions=True)
        return host

    host = asyncio.run(scenario())
    assert host.chat_id == "42"
    assert store.get(Platform.TELEGRAM, "42") is not None


# ── Layer 5: storage and config consistency (N65) ─────────────────────


def test_n65_configure_compares_fresh_disk_and_remove_clears_grants(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = home / "messaging.json"
    stale = Messenger(config_path=config_path)
    stale.configure_telegram("111:token-a")

    fresh = Messenger(config_path=config_path)
    fresh.configure_telegram("222:token-b")
    identity_b = TelegramAdapter("222:token-b").poll_identity()
    save_poll_watermark(Platform.TELEGRAM, 500, identity=identity_b)

    # The stale process saves the same token that is already on disk.
    stale.configure_telegram("222:token-b")
    assert load_poll_watermark(Platform.TELEGRAM, identity=identity_b) == 500

    paired = Messenger(config_path=home / "paired.json")
    pair_code = create_pair_code()
    assert paired.pair(
        Platform.TELEGRAM,
        "-1001",
        pair_code,
        sender_id="7",
        chat_type="supergroup",
    )
    paired.add_allowed_sender(Platform.TELEGRAM, "-1001", "8")
    paired.remove_platform(Platform.TELEGRAM)
    raw = json.loads((home / "paired.json").read_text(encoding="utf-8"))
    assert raw["registered_chats"]["telegram"] == []
    assert not any(
        key.startswith("telegram:") for key in raw["allowed_senders"]
    )
    assert not any(key.startswith("telegram:") for key in raw["pairers"])

    unknown_path = home / "unknown.json"
    unknown_path.write_text(
        json.dumps({"registered_chats": {}, "future_key": {"x": 1}}),
        encoding="utf-8",
    )
    keeper = Messenger(config_path=unknown_path)
    keeper.register_chat(Platform.TELEGRAM, "42")
    saved = json.loads(unknown_path.read_text(encoding="utf-8"))
    assert saved["future_key"] == {"x": 1}
    assert saved["registered_chats"]["telegram"] == ["42"]


# ── Layer 6: CLI and terminal UX (N66) ────────────────────────────────


def test_n66_cli_messaging_status_setup_test_and_listen(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unboundcode.cli import _messaging_status_text, app

    assert "Connected" in _messaging_status_text(
        {"configured": True, "transport": "polling"}
    )
    assert "Needs setup" in _messaging_status_text(
        {"configured": True, "transport": "unconfigured"}
    )
    assert "Not configured" in _messaging_status_text(
        {"configured": False, "transport": "unconfigured"}
    )

    runner = CliRunner()
    config_path = home / "cli-messaging.json"
    messenger = Messenger(config_path=config_path)
    messenger.configure_telegram("111:old-token")

    async def bad_get_me(self: Any) -> dict[str, Any]:
        return {}

    monkeypatch.setattr(messaging, "get_messenger", lambda: messenger)
    monkeypatch.setattr(TelegramAdapter, "get_me", bad_get_me)
    failed = runner.invoke(
        app, ["messaging", "setup", "telegram"], input="222:bad-token\n"
    )
    assert failed.exit_code == 1
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["adapters"]["telegram"]["bot_token"] == "111:old-token"

    async def good_get_me(self: Any) -> dict[str, Any]:
        return {"username": "bot"}

    monkeypatch.setattr(TelegramAdapter, "get_me", good_get_me)
    ok = runner.invoke(
        app, ["messaging", "setup", "TELEGRAM"], input="222:new-token\n"
    )
    assert ok.exit_code == 0, ok.output
    saved = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved["adapters"]["telegram"]["bot_token"] == "222:new-token"
    assert "messaging pair" in ok.output
    assert "/start" not in ok.output
    assert "restart" in ok.output.lower()

    sent_calls: list[tuple[str, Platform, str]] = []

    class _Adapter:
        _last_error = ""
        _last_api_error = ""

        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            raise AssertionError("CLI test must use Messenger.send")

    class _TestMessenger:
        adapters = {Platform.TELEGRAM: _Adapter()}

        async def send(
            self, text: str, platform: Platform, chat_id: str
        ) -> bool:
            sent_calls.append((text, platform, chat_id))
            return True

        def get_status(self) -> dict[str, Any]:
            return {"last_error": None}

        def _redact_secrets(self, value: Any) -> str:
            return str(value)

    monkeypatch.setattr(messaging, "get_messenger", lambda: _TestMessenger())
    tested = runner.invoke(app, ["messaging", "test", "telegram", "42"])
    assert tested.exit_code == 0, tested.output
    assert sent_calls and sent_calls[0][1] is Platform.TELEGRAM

    messenger.set_transport(Platform.TELEGRAM, "webhook")
    monkeypatch.setattr(messaging, "get_messenger", lambda: messenger)
    listening = runner.invoke(app, ["messaging", "listen"])
    assert listening.exit_code == 1
    assert "webhook" in listening.output.lower()

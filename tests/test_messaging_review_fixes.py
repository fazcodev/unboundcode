"""Regression tests for the third messaging review (N25–N32)."""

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
    load_poll_watermark,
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
    return tmp_path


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


class _Messenger:
    def __init__(self, adapter: Any) -> None:
        self.adapters = {Platform.TELEGRAM: adapter}
        self.seen: list[IncomingMessage] = []

    async def process_and_reply(self, msg: IncomingMessage) -> None:
        self.seen.append(msg)


def test_n25_handshake_rejects_another_sessions_attach_code(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code_one = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    code_two = store.create_code(Platform.TELEGRAM, "full", "agent:main:s2")
    adapter = _HandshakeAdapter(
        [
            [_tg_update(20, f"/attach {code_two}")],
            [_tg_update(21, f"/attach {code_one}")],
        ]
    )
    messenger = _Messenger(adapter)
    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)

    async def scenario() -> AttachmentHost:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "agent:main:s1",
            code_one,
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
    assert host.session_key == "agent:main:s1"
    assert host.profile == "developer"
    assert messenger.seen == []
    # The other session's code was not consumed by this handshake.
    other = store.consume_code(code_two, Platform.TELEGRAM, "99", "99")
    assert other is not None
    assert other["session_key"] == "agent:main:s2"


def test_n26_attach_refuses_webhook_transport(home: Path) -> None:
    path = home / "messaging.json"
    messenger = Messenger(config_path=path)
    messenger.configure_telegram("token")
    messenger.set_transport(Platform.TELEGRAM, "webhook")

    with pytest.raises(RuntimeError, match="webhook transport"):
        asyncio.run(
            await_attachment(
                object(),
                Platform.TELEGRAM,
                "agent:main:s1",
                "CODE1234",
                messenger=messenger,
                ttl=30,
            )
        )


def test_n27_detach_stops_poller_before_releasing_lock(home: Path) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None
    events: list[str] = []

    class _Lock:
        def release(self) -> None:
            events.append("released")

    class _Adapter:
        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            return True

    class _AdapterMessenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _Adapter()}

    async def scenario() -> list[str]:
        host = AttachmentHost(
            object(),
            record,
            store=store,
            messenger=_AdapterMessenger(),
            lock=_Lock(),  # type: ignore[arg-type]
        )
        started = asyncio.Event()

        async def poller() -> None:
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                events.append("poll_cancelled")
                raise

        poll = asyncio.create_task(poller())
        host._poll_task = poll
        host._tasks.append(poll)
        await started.wait()
        await host.detach("requested")
        return events

    order = asyncio.run(scenario())
    assert order.index("poll_cancelled") < order.index("released")


def test_n28_removed_adapter_is_not_resurrected(home: Path) -> None:
    path = home / "messaging.json"
    first = Messenger(config_path=path)
    first.configure_telegram("token")
    second = Messenger(config_path=path)
    second.configure_webhook("https://example.test/hook", "secret")
    second.remove_platform(Platform.TELEGRAM)

    # The stale process saves a registry change after the removal.
    first.register_chat(Platform.TELEGRAM, "111")
    reloaded = Messenger(config_path=path)
    assert Platform.TELEGRAM not in reloaded.adapters
    assert Platform.WEBHOOK in reloaded.adapters


def test_n29_cross_process_daemon_approval(home: Path) -> None:
    daemon = Messenger(config_path=home / "daemon.json")
    web = Messenger(config_path=home / "web.json")
    code, event, state = daemon.register_daemon_approval(
        "telegram", "42", timeout=5
    )
    # Wrong chat cannot decide or consume the shared prompt.
    assert web.resolve_daemon_approval("telegram", "99", True, code) is None
    assert web.resolve_daemon_approval("telegram", "42", True, code) is True
    assert daemon.wait_daemon_approval(code, event, state, 2.0) is True
    assert state["approved"] is True
    assert event.is_set()
    # A second reply is already answered.
    assert web.resolve_daemon_approval("telegram", "42", False, code) is None

    denied, denied_event, denied_state = daemon.register_daemon_approval(
        "telegram", "42", timeout=5
    )
    assert daemon.resolve_daemon_approval(
        "telegram", "42", False, denied
    ) is False
    assert daemon.wait_daemon_approval(
        denied, denied_event, denied_state, 1.0
    ) is False
    assert denied_state["approved"] is False

    expired, expired_event, expired_state = daemon.register_daemon_approval(
        "telegram", "42", timeout=0.01
    )
    assert daemon.wait_daemon_approval(
        expired, expired_event, expired_state, 0.01
    ) is None


def test_n30_attached_poller_backs_off_on_api_error(home: Path) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    record = store.consume_code(code, Platform.TELEGRAM, "42", "42")
    assert record is not None
    calls = 0

    class _ErrorAdapter:
        _last_api_error = "telegram down"

        def is_configured(self) -> bool:
            return True

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            nonlocal calls
            calls += 1
            return []

        async def send(self, message: Any) -> bool:
            return True

    class _ErrorMessenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _ErrorAdapter()}

    async def scenario() -> int:
        adapter = _ErrorAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_ErrorMessenger()
        )
        poll = asyncio.create_task(host._poll(adapter))
        await asyncio.sleep(0.08)
        host._stop.set()
        poll.cancel()
        await asyncio.gather(poll, return_exceptions=True)
        return calls

    assert asyncio.run(scenario()) == 1


def test_n31_handshake_handles_callback_before_attach(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")

    class _CallbackAdapter(_HandshakeAdapter):
        def __init__(self) -> None:
            super().__init__(
                [
                    [
                        {
                            "update_id": 10,
                            "callback_query": {
                                "id": "cb1",
                                "data": "/status",
                                "from": {"id": 42, "first_name": "owner"},
                                "message": {
                                    "chat": {"id": 42, "type": "private"}
                                },
                            },
                        },
                        _tg_update(11, f"/attach {code}"),
                    ]
                ]
            )
            self.answers: list[str] = []

        async def _api_call(self, method: str, data: dict | None = None) -> dict:
            self.answers.append(method)
            return {"ok": True}

    adapter = _CallbackAdapter()
    messenger = _Messenger(adapter)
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
    assert adapter.answers == ["answerCallbackQuery"]
    assert [message.text for message in messenger.seen] == ["/status"]
    assert messenger.seen[0].chat_type == "private"
    assert load_poll_watermark(Platform.TELEGRAM) >= 12


def test_n32_generic_webhook_stringifies_numeric_ids() -> None:
    adapter = messaging.WebhookAdapter("https://example.test/hook", "secret")
    message = asyncio.run(
        adapter.handle_webhook(
            {"text": "hello", "chat_id": 123, "sender": 456}
        )
    )
    assert message is not None
    assert message.chat_id == "123"
    assert message.sender_id == "456"
    assert message.sender_name == "456"

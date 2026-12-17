"""Regression tests for the fifth messaging review (N39-N44)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

import unboundcode.messaging as messaging
from unboundcode.messaging import (
    IncomingMessage,
    Platform,
    WhatsAppGreenAPIAdapter,
)
from unboundcode.messaging_attach import (
    AttachmentHost,
    AttachmentStore,
    _callback_incoming,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def test_n39_green_api_delete_uses_delete_and_correct_url() -> None:
    """N39: deleteNotification must use DELETE with token before receipt."""

    class _Response:
        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict[str, Any]:
            return {"result": True}

    class _Client:
        is_closed = False

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        async def delete(self, url: str) -> _Response:
            self.calls.append(("DELETE", url))
            return _Response()

        async def get(self, url: str) -> _Response:
            self.calls.append(("GET", url))
            return _Response()

        async def post(self, url: str, json: dict[str, Any]) -> _Response:
            self.calls.append(("POST", url))
            return _Response()

    adapter = WhatsAppGreenAPIAdapter("1234", "tok")
    client = _Client()
    adapter._http = client  # type: ignore[assignment]

    assert asyncio.run(adapter.delete_notification(77)) is True
    assert client.calls == [
        (
            "DELETE",
            "https://api.green-api.com/waInstance1234/deleteNotification/tok/77",
        )
    ]


def test_n40_callback_uses_button_message_date_for_pre_attach_guard(
    home: Path,
) -> None:
    old_callback = _callback_incoming(
        Platform.TELEGRAM,
        {
            "id": "cb1",
            "data": "/help",
            "from": {"id": 42, "first_name": "owner"},
            "message": {
                "message_id": 5,
                "date": 999_999,
                "chat": {"id": 42, "type": "private"},
            },
        },
    )
    assert old_callback is not None
    assert old_callback.timestamp == 999_999.0

    undated = _callback_incoming(
        Platform.TELEGRAM,
        {
            "id": "cb2",
            "data": "/help",
            "from": {"id": 42, "first_name": "owner"},
            "message": {"chat": {"id": 42, "type": "private"}},
        },
    )
    assert undated is not None
    assert float(undated.timestamp or 0) == 0.0

    store = AttachmentStore(home / "attach.json")
    code = store.create_code(
        Platform.TELEGRAM, "developer", "agent:main:s1", now=1_000_000
    )
    record = store.consume_code(
        code, Platform.TELEGRAM, "42", "42", now=1_000_000
    )
    assert record is not None
    sent: list[str] = []

    class _Adapter:
        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            sent.append(message.text)
            return True

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _Adapter()}

    async def scenario() -> bool:
        host = AttachmentHost(
            object(), record, store=store, messenger=_Messenger()
        )
        await host.route(old_callback)
        return host._queue.empty()

    assert asyncio.run(scenario()) is True
    assert sent == []


def test_n41_provider_and_models_wait_for_local_turn(home: Path) -> None:
    """N41: commands must not change models while a local turn runs."""
    store = AttachmentStore(home / "attach.json")
    now = time.time()
    code = store.create_code(
        Platform.TELEGRAM, "developer", "agent:main:s1", now=now
    )
    record = store.consume_code(
        code, Platform.TELEGRAM, "42", "42", now=now
    )
    assert record is not None
    sent: list[str] = []

    class _Adapter:
        def is_configured(self) -> bool:
            return True

        async def send(self, message: Any) -> bool:
            sent.append(message.text)
            return True

    class _Messenger:
        def __init__(self) -> None:
            self.adapters = {Platform.TELEGRAM: _Adapter()}

    class _Agent:
        def __init__(self) -> None:
            self._turn_lock = asyncio.Lock()

    async def scenario() -> None:
        agent = _Agent()
        host = AttachmentHost(
            agent, record, store=store, messenger=_Messenger()
        )
        async with agent._turn_lock:
            for text in ("/provider", "/models"):
                await host.route(
                    IncomingMessage(
                        platform=Platform.TELEGRAM,
                        chat_id="42",
                        sender_id="42",
                        sender_name="owner",
                        text=text,
                        timestamp=now,
                    )
                )

    asyncio.run(scenario())
    assert any("current turn" in text for text in sent)
    assert any("provider" in text for text in sent)
    assert any("models" in text for text in sent)


def test_n42_conditional_detach_preserves_newer_attachment(home: Path) -> None:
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

    assert (
        store.detach(
            Platform.TELEGRAM,
            "42",
            expected_created_at=first.get("created_at"),
        )
        is False
    )
    assert store.get(Platform.TELEGRAM, "42") == second
    assert (
        store.detach(
            Platform.TELEGRAM,
            "42",
            expected_created_at=second.get("created_at"),
        )
        is True
    )
    assert store.get(Platform.TELEGRAM, "42") is None


def test_n43_unsupported_signal_handlers_do_not_crash_listen() -> None:
    from unboundcode.cli import _install_stop_handlers

    class _UnsupportedLoop:
        def __init__(self) -> None:
            self.calls = 0

        def add_signal_handler(self, sig: Any, callback: Any) -> None:
            self.calls += 1
            raise NotImplementedError

    class _SupportedLoop:
        def __init__(self) -> None:
            self.callbacks: list[Any] = []

        def add_signal_handler(self, sig: Any, callback: Any) -> None:
            self.callbacks.append(callback)

    stop = asyncio.Event()
    loop = _UnsupportedLoop()
    _install_stop_handlers(loop, stop)
    assert loop.calls == 2
    assert not stop.is_set()

    supported = _SupportedLoop()
    _install_stop_handlers(supported, stop)
    assert len(supported.callbacks) == 2
    supported.callbacks[0]()
    assert stop.is_set()


def test_n44_stopped_hosts_do_not_block_session_switch() -> None:
    from unboundcode.cli import _live_attachment_hosts

    class _Host:
        def __init__(self, stopped: bool) -> None:
            self._stop = asyncio.Event()
            if stopped:
                self._stop.set()

    live = _Host(False)
    dead = _Host(True)
    hosts = [dead]
    assert _live_attachment_hosts(hosts) == []
    assert hosts == []
    hosts.append(live)
    assert _live_attachment_hosts(hosts) == [live]
    assert hosts == [live]

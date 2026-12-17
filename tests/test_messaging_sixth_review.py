"""Regression tests for the sixth messaging review (N45-N53): network failures."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

import unboundcode.messaging as messaging
import unboundcode.messaging_attach as messaging_attach
from unboundcode.messaging import (
    Messenger,
    OutgoingMessage,
    Platform,
    TelegramAdapter,
    WebhookAdapter,
    WhatsAppAdapter,
    WhatsAppGreenAPIAdapter,
    load_poll_watermark,
    save_poll_watermark,
)
from unboundcode.messaging_attach import (
    AttachmentHost,
    AttachmentStore,
    _next_message,
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(messaging.Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


class _FakeMessenger:
    def __init__(self) -> None:
        self.seen: list[Any] = []

    async def process_and_reply(self, message: Any) -> None:
        self.seen.append(message)


class _FakeLock:
    def release(self) -> None:
        pass


def _http_response(
    status: int = 200,
    payload: Any = None,
    content: bytes | None = None,
) -> httpx.Response:
    request = httpx.Request("GET", "https://example.test")
    if content is not None:
        return httpx.Response(status, request=request, content=content)
    if payload is not None:
        return httpx.Response(status, request=request, json=payload)
    return httpx.Response(status, request=request)


class _SequenceClient:
    """Fake httpx client that returns queued responses or raises queued errors."""

    is_closed = False

    def __init__(self, outcomes: list[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def _next(self, method: str, url: str, kwargs: dict[str, Any]) -> Any:
        self.calls.append({"method": method, "url": url, **kwargs})
        item = (
            self.outcomes.pop(0)
            if self.outcomes
            else httpx.ConnectError("no queued response")
        )
        if isinstance(item, BaseException):
            raise item
        return item

    async def post(self, url: str, **kwargs: Any) -> Any:
        return self._next("POST", url, kwargs)

    async def get(self, url: str, **kwargs: Any) -> Any:
        return self._next("GET", url, kwargs)

    async def delete(self, url: str, **kwargs: Any) -> Any:
        return self._next("DELETE", url, kwargs)


def test_n45_green_api_empty_poll_is_not_an_error() -> None:
    """N45: an empty receiveNotification response is an idle queue."""

    for status, content in ((200, b""), (200, b"null"), (204, None)):
        if content is None:
            response = _http_response(status)
        else:
            response = _http_response(status, content=content)
        client = _SequenceClient([response])
        adapter = WhatsAppGreenAPIAdapter("1234", "tok")
        adapter._http = client  # type: ignore[assignment]

        assert asyncio.run(adapter.receive_notification()) is None
        assert adapter._last_api_error == ""
        assert len(client.calls) == 1


def test_n46_telegram_parse_mode_fallback_only_for_parse_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N46: network/5xx errors retry unchanged, never as a plain-text send."""

    monkeypatch.setattr(messaging, "SEND_RETRY_DELAY_SECONDS", 0.001)

    parse_adapter = TelegramAdapter("token")
    parse_client = _SequenceClient(
        [
            _http_response(
                400,
                {
                    "ok": False,
                    "error_code": 400,
                    "description": "Bad Request: can't parse entities: bad",
                },
            ),
            _http_response(200, {"ok": True, "result": {"message_id": 1}}),
        ]
    )
    parse_adapter._http = parse_client  # type: ignore[assignment]
    assert asyncio.run(
        parse_adapter.send(
            OutgoingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                text="*broken",
                parse_mode="Markdown",
            )
        )
    )
    assert len(parse_client.calls) == 2
    assert "parse_mode" in parse_client.calls[0]["json"]
    assert "parse_mode" not in parse_client.calls[1]["json"]

    transient_adapter = TelegramAdapter("token")
    transient_client = _SequenceClient(
        [
            _http_response(502),
            _http_response(200, {"ok": True, "result": {"message_id": 2}}),
        ]
    )
    transient_adapter._http = transient_client  # type: ignore[assignment]
    assert asyncio.run(
        transient_adapter.send(
            OutgoingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                text="hello",
                parse_mode="Markdown",
            )
        )
    )
    assert len(transient_client.calls) == 2
    assert all("parse_mode" in call["json"] for call in transient_client.calls)

    down_adapter = TelegramAdapter("token")
    down_client = _SequenceClient(
        [httpx.ConnectError("down"), httpx.ConnectError("down")]
    )
    down_adapter._http = down_client  # type: ignore[assignment]
    assert not asyncio.run(
        down_adapter.send(
            OutgoingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                text="hello",
                parse_mode="Markdown",
            )
        )
    )
    assert len(down_client.calls) == 2
    assert all("parse_mode" in call["json"] for call in down_client.calls)


def test_n47_telegram_drain_failure_keeps_progress(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N47: a failed first-run drain must not replay already drained updates."""

    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    offsets: list[int] = []

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        offsets.append(offset)
        if len(offsets) == 1:
            return [{"update_id": 10}]
        if len(offsets) == 2:
            raise RuntimeError("network lost during drain")
        stop.set()
        return []

    async def fake_delete_webhook() -> dict:
        return {"ok": True}

    async def fake_get_me() -> dict:
        return {"username": "bot"}

    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)

    asyncio.run(
        adapter.start_polling(  # type: ignore[arg-type]
            _FakeMessenger(), interval=0.01, shutdown_event=stop
        )
    )
    assert offsets[:3] == [0, 11, 11]
    assert load_poll_watermark(Platform.TELEGRAM) >= 11


def test_n48_telegram_poller_retries_delete_webhook_on_conflict(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N48: a stale webhook after a network failure is cleared on retry."""

    save_poll_watermark(Platform.TELEGRAM, 5)
    adapter = TelegramAdapter("token")
    stop = asyncio.Event()
    deletes = {"n": 0}
    gets = {"n": 0}

    async def fake_get_updates(offset: int = 0, timeout: int = 30) -> list[dict]:
        gets["n"] += 1
        if gets["n"] == 1:
            adapter._last_api_error = (
                "Conflict: can't use getUpdates method while webhook is "
                "active; use deleteWebhook to delete the webhook first"
            )
            return []
        adapter._last_api_error = ""
        stop.set()
        return []

    async def fake_delete_webhook() -> dict:
        deletes["n"] += 1
        return {"ok": True}

    async def fake_get_me() -> dict:
        return {"username": "bot"}

    monkeypatch.setattr(adapter, "get_updates", fake_get_updates)
    monkeypatch.setattr(adapter, "delete_webhook", fake_delete_webhook)
    monkeypatch.setattr(adapter, "get_me", fake_get_me)
    monkeypatch.setattr(
        "unboundcode.messaging_attach.acquire_polling_lock",
        lambda platform, owner="daemon": _FakeLock(),
    )
    monkeypatch.setattr(messaging, "POLL_BACKOFF_BASE_SECONDS", 0.001)

    asyncio.run(
        adapter.start_polling(  # type: ignore[arg-type]
            _FakeMessenger(), interval=0.01, shutdown_event=stop
        )
    )
    assert gets["n"] == 2
    assert deletes["n"] == 2


def test_n49_attached_green_poll_error_uses_backoff(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """N49: attached polling treats a Green API error as an error, not idle."""

    store = AttachmentStore(home / "attach.json")
    code = store.create_code(Platform.WHATSAPP, "developer", "agent:main:s1")
    record = store.consume_code(
        code, Platform.WHATSAPP, "123@c.us", "123@c.us"
    )
    assert record is not None
    calls = {"n": 0}

    class _Adapter:
        _last_api_error = ""

        def is_configured(self) -> bool:
            return True

        async def receive_notification(self) -> None:
            calls["n"] += 1
            self._last_api_error = "green down"
            return None

        async def send(self, message: Any) -> bool:
            return True

    class _Messenger:
        def __init__(self, adapter: Any) -> None:
            self.adapters = {Platform.WHATSAPP: adapter}

    adapter = _Adapter()
    monkeypatch.setattr(
        messaging_attach, "HOST_POLL_BACKOFF_MAX_SECONDS", 0.01
    )

    async def scenario() -> int:
        host = AttachmentHost(
            object(),
            record,
            store=store,
            messenger=_Messenger(adapter),
        )
        poll = asyncio.create_task(host._poll(adapter))
        for _ in range(50):
            if calls["n"] >= 3:
                break
            await asyncio.sleep(0.01)
        host._stop.set()
        poll.cancel()
        await asyncio.gather(poll, return_exceptions=True)
        return calls["n"]

    assert asyncio.run(scenario()) >= 3


def test_n50_handshake_does_not_double_sleep_on_green_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N50: an API error lets the handshake's own 2-second sleep run once."""

    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr(messaging_attach.asyncio, "sleep", fake_sleep)

    class _ErrorAdapter:
        _last_api_error = "green down"

        async def receive_notification(self) -> None:
            return None

    assert asyncio.run(_next_message(_ErrorAdapter(), 0)) == (None, 0)
    assert sleeps == []

    class _IdleAdapter:
        _last_api_error = ""

        async def receive_notification(self) -> None:
            return None

    assert asyncio.run(_next_message(_IdleAdapter(), 0)) == (None, 0)
    assert sleeps == [2.0]


def test_n51_webhook_redirect_is_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """N51: a 3xx webhook response must not count as delivered."""

    monkeypatch.setattr(messaging, "SEND_RETRY_DELAY_SECONDS", 0.001)
    adapter = WebhookAdapter("https://example.test/hook", "secret")
    client = _SequenceClient([_http_response(302)])
    adapter._http = client  # type: ignore[assignment]

    assert not asyncio.run(
        adapter.send(
            OutgoingMessage(
                platform=Platform.WEBHOOK, chat_id="chat", text="hello"
            )
        )
    )
    assert len(client.calls) == 1
    assert "302" in adapter._last_error


def test_n52_transient_send_failures_retry_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N52: transient network/5xx send failures get one bounded retry."""

    monkeypatch.setattr(messaging, "SEND_RETRY_DELAY_SECONDS", 0.001)

    twilio = WhatsAppAdapter("sid", "token", "whatsapp:+1")
    twilio_client = _SequenceClient(
        [httpx.ConnectError("down"), _http_response(201)]
    )
    twilio._http = twilio_client  # type: ignore[assignment]
    assert asyncio.run(
        twilio.send(
            OutgoingMessage(
                platform=Platform.WHATSAPP, chat_id="whatsapp:+2", text="hi"
            )
        )
    )
    assert len(twilio_client.calls) == 2
    assert twilio._last_error == ""

    green = WhatsAppGreenAPIAdapter("1", "token")
    green_client = _SequenceClient(
        [
            _http_response(503),
            _http_response(200, {"idMessage": "m1"}),
        ]
    )
    green._http = green_client  # type: ignore[assignment]
    assert asyncio.run(
        green.send(
            OutgoingMessage(
                platform=Platform.WHATSAPP, chat_id="123@c.us", text="hi"
            )
        )
    )
    assert len(green_client.calls) == 2

    hook = WebhookAdapter("https://example.test/hook", "secret")
    hook_client = _SequenceClient([_http_response(503), _http_response(204)])
    hook._http = hook_client  # type: ignore[assignment]
    assert asyncio.run(
        hook.send(
            OutgoingMessage(
                platform=Platform.WEBHOOK, chat_id="chat", text="hi"
            )
        )
    )
    assert len(hook_client.calls) == 2

    failed = WhatsAppAdapter("sid", "token", "whatsapp:+1")
    failed_client = _SequenceClient([_http_response(400, content=b"bad")])
    failed._http = failed_client  # type: ignore[assignment]
    assert not asyncio.run(
        failed.send(
            OutgoingMessage(
                platform=Platform.WHATSAPP, chat_id="whatsapp:+2", text="hi"
            )
        )
    )
    assert len(failed_client.calls) == 1
    assert "400" in failed._last_error


def test_n53_status_reports_adapter_api_error(home: Path) -> None:
    """N53: status includes the adapter's last API failure."""

    messenger = Messenger(config_path=home / "messaging.json")
    messenger.configure_telegram("token")
    adapter = messenger.adapters[Platform.TELEGRAM]
    assert isinstance(adapter, TelegramAdapter)
    adapter._last_api_error = "network down"

    status = messenger.get_status()
    assert status["last_error"] == "network down"

"""Attached-session tests (plan D1)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest

from unboundcode.auth.capabilities import Capability, CapabilitySet
from unboundcode.auth.gate import ApprovalContext, PermissionGate, attachment_scope
from unboundcode.messaging import IncomingMessage, Messenger, Platform
from unboundcode.messaging_attach import (
    ApprovalBroker,
    AttachmentHost,
    AttachmentStore,
    PollingLock,
    await_attachment,
)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AttachmentStore:
    path = tmp_path / "messaging_attach.json"
    monkeypatch.setattr(
        "unboundcode.messaging_attach._attach_path", lambda: path
    )
    # Keep liveness checks off the real home lock files; the M16 tests point
    # this at the lock they actually hold.
    monkeypatch.setattr(
        "unboundcode.messaging_attach._polling_lock_path",
        lambda platform: tmp_path / f"poll_{platform}.lock",
    )
    return AttachmentStore(
        path, idle_minutes=60, max_hours=3, approval_seconds=1
    )


def _record(store: AttachmentStore, now: float | None = None) -> dict:
    code = store.create_code(
        Platform.TELEGRAM, "developer", "agent:main:s1", now=now
    )
    record = store.consume_code(
        code, Platform.TELEGRAM, "42", "42", now=now
    )
    assert record is not None
    return record


def test_attach_code_is_single_use_and_expires(store: AttachmentStore) -> None:
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")
    assert store.consume_code(code, Platform.TELEGRAM, "42", "42") is not None
    assert store.consume_code(code, Platform.TELEGRAM, "42", "42") is None

    expired = store.create_code(
        Platform.TELEGRAM, "developer", "agent:main:s1", now=time.time() - 1_000
    )
    assert store.consume_code(expired, Platform.TELEGRAM, "42", "42") is None


def test_group_chats_and_other_senders_are_refused(store: AttachmentStore) -> None:
    code = store.create_code(Platform.TELEGRAM, "full", "agent:main:s1")
    assert store.consume_code(code, Platform.TELEGRAM, "-100", "-100") is None
    group = store.create_code(Platform.TELEGRAM, "full", "agent:main:s1")
    assert store.consume_code(group, Platform.TELEGRAM, "42", "77") is None


def test_idle_and_max_age_expiry(store: AttachmentStore) -> None:
    record = _record(store, now=time.time() - 4 * 3600)
    assert store.expiry_reason(record) == "max_age"

    record = _record(store, now=time.time() - 2 * 3600)
    assert store.expiry_reason(record) == "idle"

    record = _record(store)
    assert store.expiry_reason(record) is None
    record["host_pid"] = 0
    assert store.expiry_reason(record) == "host_gone"


def test_messenger_drops_a_chat_owned_by_an_attachment(
    store: AttachmentStore, tmp_path: Path
) -> None:
    _record(store)
    messenger = Messenger(config_path=tmp_path / "messaging.json")
    message = IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="42",
        sender_id="42",
        sender_name="owner",
        text="hello",
    )
    assert asyncio.run(messenger.handle_incoming(message)) is None


class _FakeAdapter:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def is_configured(self) -> bool:
        return True

    async def send(self, message) -> bool:
        self.sent.append(message.text)
        return True


class _FakeMessenger:
    def __init__(self, adapter: _FakeAdapter) -> None:
        self.adapters = {Platform.TELEGRAM: adapter}


def test_messages_dated_before_attach_are_ignored(store: AttachmentStore) -> None:
    record = _record(store, now=time.time() - 100)

    async def scenario() -> tuple[AttachmentHost, _FakeAdapter]:
        adapter = _FakeAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_FakeMessenger(adapter)
        )
        old = IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id="42",
            sender_id="42",
            sender_name="owner",
            text="delete the build folder",
            timestamp=float(record["created_at"]) - 50,
        )
        await host.route(old)
        return host, adapter

    host, adapter = asyncio.run(scenario())
    assert adapter.sent == []
    assert host._queue.empty()


def test_attached_chat_cannot_submit_tasks(store: AttachmentStore) -> None:
    record = _record(store)

    async def scenario() -> _FakeAdapter:
        adapter = _FakeAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_FakeMessenger(adapter)
        )
        message = IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id="42",
            sender_id="42",
            sender_name="owner",
            text="/task wipe the disk",
            timestamp=time.time(),
        )
        await host.route(message)
        return adapter

    adapter = asyncio.run(scenario())
    assert adapter.sent and "not available" in adapter.sent[0]
    assert adapter.sent[0] != ""


def test_expired_attachment_detaches_on_the_next_message(
    store: AttachmentStore,
) -> None:
    _record(store)
    data = store._read()
    data["attachments"][store._key(Platform.TELEGRAM, "42")]["last_active"] = (
        time.time() - 3_700
    )
    store._write(data)
    record = store.get(Platform.TELEGRAM, "42")
    assert record is not None

    async def scenario() -> tuple[AttachmentHost, _FakeAdapter]:
        adapter = _FakeAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_FakeMessenger(adapter)
        )
        await host.route(
            IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                sender_id="42",
                sender_name="owner",
                text="hello",
                timestamp=time.time(),
            )
        )
        return host, adapter

    host, adapter = asyncio.run(scenario())
    assert host._stop.is_set()
    assert store.get(Platform.TELEGRAM, "42") is None
    assert any("Detached" in text for text in adapter.sent)


def test_max_age_attachment_detaches(store: AttachmentStore) -> None:
    record = _record(store, now=time.time() - 4 * 3600)

    async def scenario() -> _FakeAdapter:
        adapter = _FakeAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_FakeMessenger(adapter)
        )
        await host.route(
            IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id="42",
                sender_id="42",
                sender_name="owner",
                text="hello",
                timestamp=time.time(),
            )
        )
        return adapter

    adapter = asyncio.run(scenario())
    assert store.get(Platform.TELEGRAM, "42") is None
    assert any("max age" in text for text in adapter.sent)


def test_local_resume_sees_remote_turns(tmp_path: Path) -> None:
    from unboundcode.sessions.manager import SessionMessage, SessionStore

    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    session = sessions.create(
        agent_id="unboundcode", session_id="s9", project_path="project"
    )
    sessions.append(
        session.key, SessionMessage(role="user", content="remote turn")
    )

    resumed = sessions.load_or_create(agent_id="unboundcode", session_id="s9")
    assert any(message.content == "remote turn" for message in resumed.messages)


class _Tool:
    name = "checkpoint_restore"
    capabilities = [Capability.CHECKPOINT_RESTORE]
    requires_permission = True


def test_developer_profile_denies_never_auto_approve_actions() -> None:
    developer = frozenset(CapabilitySet.PROFILES["developer"])
    gate = PermissionGate(CapabilitySet("developer"))

    with attachment_scope("developer", developer, prompter=lambda *a: "y"):
        denied = gate.authorize(_Tool(), {}, ApprovalContext(), prompter=lambda *a: "y")
    assert not denied.allowed
    assert "cannot be approved" in denied.reason

    with attachment_scope("full", developer, prompter=lambda *a: "y"):
        asked = gate.authorize(_Tool(), {}, ApprovalContext(), prompter=lambda *a: "y")
    assert asked.allowed and asked.method == "user"


def test_approval_reply_yes_no_and_timeout(store: AttachmentStore) -> None:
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
        return await asyncio.to_thread(
            broker.request, "bash_execute", {"command": "ls"}, "ask"
        )

    assert asyncio.run(scenario()) == "n"

    broker = ApprovalBroker(_Host())  # type: ignore[arg-type]
    future = __import__("concurrent.futures").futures.Future()
    broker._pending["ab12"] = future
    assert broker.resolve("YES ab12") is True
    assert future.result() is True
    assert broker.resolve("NO ab12") is True


def test_terminal_polls_for_the_attach_code(
    store: AttachmentStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = store.create_code(Platform.TELEGRAM, "developer", "agent:main:s1")

    class _Adapter(_FakeAdapter):
        def __init__(self) -> None:
            super().__init__()
            self.polls = 0

        async def get_updates(self, offset: int = 0, timeout: int = 30):
            self.polls += 1
            if self.polls <= 1:  # the drain call
                return []
            if self.polls == 2:
                return [
                    {
                        "update_id": 7,
                        "message": {
                            "message_id": 1,
                            "date": int(time.time()),
                            "text": f"/attach {code}",
                            "chat": {"id": 42},
                            "from": {"id": 42, "first_name": "owner"},
                        },
                    }
                ]
            return []

        async def handle_webhook(self, update):
            message = update["message"]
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
    monkeypatch.setattr(PollingLock, "acquire", lambda self: (True, ""))
    monkeypatch.setattr(PollingLock, "release", lambda self: None)

    async def scenario() -> AttachmentHost:
        host = await await_attachment(
            object(),
            Platform.TELEGRAM,
            "agent:main:s1",
            code,
            store=store,
            messenger=_FakeMessenger(adapter),
            ttl=30,
        )
        assert host is not None
        for task in host._tasks:
            task.cancel()
        await asyncio.gather(*host._tasks, return_exceptions=True)
        return host

    host = asyncio.run(scenario())
    assert host.chat_id == "42"
    assert store.get(Platform.TELEGRAM, "42") is not None


def test_polling_lock_refuses_a_second_poller(tmp_path: Path) -> None:
    path = tmp_path / "telegram.lock"
    first = PollingLock(Platform.TELEGRAM, path=path)
    assert first.acquire()[0] is True
    second = PollingLock(Platform.TELEGRAM, path=path)
    acquired, reason = second.acquire()
    assert acquired is False and "already polling" in reason
    # Plan M13: the refusal says how to free the lock.
    assert "/detach" in reason and "close that terminal" in reason
    first.release()
    assert second.acquire()[0] is True
    second.release()


def test_approval_text_over_the_bound_is_refused_in_chat(
    store: AttachmentStore,
) -> None:
    class _Host:
        def __init__(self) -> None:
            self.store = store
            self.loop = None
            self.sent: list[str] = []

        async def send(self, text: str) -> None:
            self.sent.append(text)

    async def scenario() -> tuple[str, list[str], dict[str, object]]:
        host = _Host()
        host.loop = asyncio.get_running_loop()
        broker = ApprovalBroker(host)  # type: ignore[arg-type]
        answer = await asyncio.to_thread(
            broker.request, "bash_execute", {"command": "x" * 3_001}, "ask"
        )
        await asyncio.sleep(0.05)
        return answer, host.sent, dict(broker._pending)

    answer, sent, pending = asyncio.run(scenario())
    assert answer == "n"
    assert pending == {}
    assert any("Approve it in the terminal." in text for text in sent)


def test_detach_reports_a_turn_stopped_at_the_cap(
    store: AttachmentStore,
) -> None:
    record = _record(store)

    async def scenario() -> _FakeAdapter:
        adapter = _FakeAdapter()
        host = AttachmentHost(
            object(), record, store=store, messenger=_FakeMessenger(adapter)
        )

        async def slow_turn() -> None:
            await asyncio.sleep(60)

        task = asyncio.create_task(slow_turn())
        host._turn_task = task
        host._tasks.append(task)
        host._running = True
        store.detach_wait_seconds = 0
        await host.detach("requested")
        return adapter

    adapter = asyncio.run(scenario())
    assert any("A running turn was stopped." in text for text in adapter.sent)


_HOLDER = """
import sys, time
from pathlib import Path
from unboundcode.service import worker_lock
worker_lock.acquire_worker("attachment", path=Path(sys.argv[1]))
print("locked", flush=True)
time.sleep(60)
"""


def test_attachment_liveness_uses_the_os_lock(
    store: AttachmentStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "telegram.lock"
    monkeypatch.setattr(
        "unboundcode.messaging_attach._polling_lock_path",
        lambda platform: lock_path,
    )
    record = _record(store)
    lock = PollingLock(Platform.TELEGRAM, path=lock_path)
    assert lock.acquire()[0] is True
    try:
        # The record belongs to this process (same pid + start time the lock
        # owner reports), so the held OS lock proves liveness.
        assert store.expiry_reason(record) is None
        # Audit finding 5: a *different* process holding the lock must not
        # keep this record alive. A bogus start time is a different host.
        foreign = dict(record)
        foreign["host_started_at"] = float(record.get("host_started_at") or 0) + 3600
        assert store.expiry_reason(foreign) == "host_gone"
    finally:
        lock.release()
    assert store.expiry_reason(record) == "host_gone"
    assert store.prune_stale() == 1
    assert store.get(Platform.TELEGRAM, "42") is None


def test_a_crashed_host_is_swept_without_trusting_the_pid(
    store: AttachmentStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock_path = tmp_path / "telegram.lock"
    monkeypatch.setattr(
        "unboundcode.messaging_attach._polling_lock_path",
        lambda platform: lock_path,
    )
    record = _record(store)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(lock_path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        # Audit finding 5: liveness is the *recorded* host's identity, so
        # point the record at the actual lock owner (its pid and start time
        # as written in the lock file), not at the launcher's pid.
        from unboundcode.service import worker_lock

        owner = worker_lock.current_owner(lock_path) or {}
        record["host_pid"] = owner.get("pid")
        record["host_started_at"] = owner.get("process_started_at")
        assert store.expiry_reason(record) is None
    finally:
        holder.kill()
        holder.wait()

    # The OS drops the lock with the process, so the record becomes prunable.
    deadline = time.monotonic() + 5
    while store.expiry_reason(record) != "host_gone" and time.monotonic() < deadline:
        time.sleep(0.1)
    assert store.expiry_reason(record) == "host_gone"
    assert store.prune_stale() == 1

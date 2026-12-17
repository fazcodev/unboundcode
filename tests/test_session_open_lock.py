"""One live writer per session: open-lock refusal at both entry points."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from unboundcode.sessions.manager import SessionKey, SessionStore
from unboundcode.sessions.open_lock import (
    SessionBusy,
    acquire_session_open,
    lock_path_for,
    open_holder,
    release_session_open,
)


def _key() -> SessionKey:
    # Unique per test: the in-process registry is global, and a leaked
    # handle from one test must not poison the next.
    import uuid

    return SessionKey(agent_id="unboundcode", session_id=uuid.uuid4().hex[:8])


def test_acquire_release_roundtrip(tmp_path: Path) -> None:
    key = _key()
    handle = acquire_session_open(tmp_path, key)
    try:
        path = lock_path_for(tmp_path, key)
        assert path.exists()
        body = json.loads(path.read_text(encoding="utf-8"))
        assert body["pid"] == os.getpid()
        assert body["key"] == str(key)
        holder = open_holder(tmp_path, key)
        assert holder is not None and holder["pid"] == os.getpid()
    finally:
        handle.release()
    assert not lock_path_for(tmp_path, key).exists()
    assert open_holder(tmp_path, key) is None


def test_same_process_reentry_returns_same_handle(tmp_path: Path) -> None:
    key = _key()
    first = acquire_session_open(tmp_path, key)
    try:
        second = acquire_session_open(tmp_path, key)
        assert second is first
    finally:
        first.release()


def test_live_foreign_holder_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock held by a live pid with a foreign token refuses the open."""
    from unboundcode.sessions import open_lock

    key = _key()
    foreign_pid = 424242
    path = lock_path_for(tmp_path, key)
    path.write_text(
        json.dumps(
            {
                "pid": foreign_pid,
                "host": __import__("socket").gethostname(),
                "created_at": time.time(),
                "started_at": 1700000000.0,
                "token": "foreign-token",
                "key": str(key),
            }
        ),
        encoding="utf-8",
    )
    # Simulate that foreign pid being a live, unrelated process.
    monkeypatch.setattr(open_lock, "pid_alive", lambda pid: pid == foreign_pid)
    monkeypatch.setattr(
        open_lock, "process_start_time", lambda pid: 1700000000.0
    )
    with pytest.raises(SessionBusy) as caught:
        acquire_session_open(tmp_path, key)
    assert caught.value.key == key
    assert str(foreign_pid) in str(caught.value)


def test_dead_holder_is_taken_over(tmp_path: Path) -> None:
    key = _key()
    path = lock_path_for(tmp_path, key)
    path.write_text(
        json.dumps(
            {
                "pid": 999_999_937,  # implausible pid: not alive
                "host": __import__("socket").gethostname(),
                "created_at": time.time() - 10,
                "started_at": None,
                "token": "dead-token",
                "key": str(key),
            }
        ),
        encoding="utf-8",
    )
    handle = acquire_session_open(tmp_path, key)
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
        assert body["token"] == handle.token
    finally:
        handle.release()


def test_release_never_removes_foreign_lock(tmp_path: Path) -> None:
    key = _key()
    handle = acquire_session_open(tmp_path, key)
    path = lock_path_for(tmp_path, key)
    # Someone else took over (our release failed to unlink in time).
    path.write_text(json.dumps({"token": "theirs", "pid": 1}), encoding="utf-8")
    handle.release()
    assert path.exists()


def test_switch_session_refuses_busy_and_keeps_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """switch_session raises SessionBusy before touching the agent."""
    from unboundcode.sessions import open_lock
    from unboundcode.sessions.resume import switch_session

    store = SessionStore(tmp_path)
    mine = store.create(agent_id="unboundcode", session_id="mine0001")
    theirs = store.create(agent_id="unboundcode", session_id="theirs02")
    # Foreign live holder on the target (simulated live pid).
    foreign_pid = 424243
    path = lock_path_for(tmp_path, theirs.key)
    path.write_text(
        json.dumps(
            {
                "pid": foreign_pid,
                "host": __import__("socket").gethostname(),
                "created_at": time.time(),
                "started_at": 1700000000.0,
                "token": "foreign-token",
                "key": str(theirs.key),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(open_lock, "pid_alive", lambda pid: pid == foreign_pid)
    monkeypatch.setattr(open_lock, "process_start_time", lambda pid: 1700000000.0)
    agent = SimpleNamespace(
        session_store=store,
        conv_session=mine,
        session_key=mine.key,
        conversation_id=mine.key.session_id,
        reset=lambda: None,
    )
    with pytest.raises(SessionBusy):
        switch_session(agent, str(theirs.key))
    assert agent.conv_session is mine
    assert agent.session_key == mine.key


def test_switch_history_never_shows_previous_session(tmp_path: Path) -> None:
    """After a switch, history_messages returns only the target's turns.

    Regression guard for the reported "chats merged across sessions":
    stored transcripts are per-file, and the live-list preference in
    history_messages must not resurrect the previous session after reset.
    """
    from unboundcode.sessions.manager import SessionMessage
    from unboundcode.sessions.resume import history_messages, switch_session

    store = SessionStore(tmp_path)
    a = store.create(agent_id="unboundcode", session_id="aaaa1111")
    b = store.create(agent_id="unboundcode", session_id="bbbb2222")
    for i in range(3):
        store.append(a.key, SessionMessage(role="user", content=f"A-user-{i}"))
        store.append(a.key, SessionMessage(role="assistant", content=f"A-asst-{i}"))
    for i in range(2):
        store.append(b.key, SessionMessage(role="user", content=f"B-user-{i}"))
        store.append(b.key, SessionMessage(role="assistant", content=f"B-asst-{i}"))

    class FakeAgent:
        def __init__(self) -> None:
            self.session_store = store
            self.conv_session = a
            self.session_key = a.key
            self.conversation_id = a.key.session_id
            self.messages = list(a.messages)
            self._restored_messages: list = []
            self.approval_context = SimpleNamespace(auto_approve_ask=False)
            self.provider = SimpleNamespace(
                config=SimpleNamespace(model="m1"),
                provider_name="openai",
                reasoning_effort="",
            )
            self.router = None

        def reset(self) -> None:
            self.messages = []
            self._restored_messages = []

    agent = FakeAgent()
    try:
        assert switch_session(agent, str(b.key)) == b.key.session_id
        contents = [getattr(m, "content", "") for m in history_messages(agent)]
        assert contents and all(c.startswith("B-") for c in contents if c)
        # First-turn merge (as _run_turn does) must not resurrect A either.
        agent.messages.extend(agent._restored_messages)
        agent._restored_messages = []
        contents = [getattr(m, "content", "") for m in history_messages(agent)]
        assert not any(str(c).startswith("A-") for c in contents)
    finally:
        release_session_open(b.key)


def test_bare_id_normalizes_to_unboundcode_agent(tmp_path: Path) -> None:
    """A bare session id must lock the real file, not a phantom 'main' one.

    Regression: SessionKey.parse("73239c28") defaults agent_id to "main",
    so --session 73239c28 claimed main_73239c28.open.lock while the real
    unboundcode_73239c28 lock stayed free for a second terminal.
    """
    store = SessionStore(tmp_path)
    real = store.create(agent_id="unboundcode", session_id="bare1234")
    bare = SessionKey.parse("bare1234")
    assert bare.agent_id == "main"

    handle = acquire_session_open(tmp_path, bare)
    try:
        assert handle.key == real.key
        assert lock_path_for(tmp_path, real.key).exists()
        assert not lock_path_for(tmp_path, bare).exists()
        assert open_holder(tmp_path, bare) is not None
    finally:
        handle.release()


def test_cli_claims_a_fresh_chat_session(tmp_path: Path) -> None:
    """A fresh interactive chat must hold its open lock from the start."""
    from unboundcode import cli

    store = SessionStore(tmp_path)
    session = store.create(agent_id="unboundcode", session_id="fresh001")
    agent = SimpleNamespace(session_store=store, session_key=session.key)
    cli._claim_open_session(agent)
    try:
        assert open_holder(tmp_path, session.key) is not None
        assert getattr(agent, "_open_session_lock", None) is not None
    finally:
        release_session_open(session.key, tmp_path)


def test_switch_session_releases_previous(tmp_path: Path) -> None:
    """A successful switch claims the target and frees the previous session."""
    from unboundcode.sessions.resume import switch_session

    store = SessionStore(tmp_path)
    mine = store.create(agent_id="unboundcode", session_id="mine0001")
    other = store.create(agent_id="unboundcode", session_id="other002")
    acquire_session_open(tmp_path, mine.key)
    try:
        agent = SimpleNamespace(
            session_store=store,
            conv_session=mine,
            session_key=mine.key,
            conversation_id=mine.key.session_id,
            reset=lambda: None,
            approval_context=SimpleNamespace(auto_approve_ask=False),
            provider=SimpleNamespace(
                config=SimpleNamespace(model="m1"), provider_name="openai",
                reasoning_effort="",
            ),
            router=None,
        )
        switched = switch_session(agent, str(other.key))
        assert switched == other.key.session_id
        assert agent.session_key == other.key
        # Previous session's lock is gone; target is now held by us.
        assert open_holder(tmp_path, mine.key) is None
        assert open_holder(tmp_path, other.key) is not None
    finally:
        release_session_open(other.key)
        release_session_open(mine.key)

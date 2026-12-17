"""Session browser: grouping, notes, and delete safety; no real terminal."""

from __future__ import annotations

import time
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console

from unboundcode.sessions import browser
from unboundcode.sessions.browser import (
    collect_rows,
    group_rows,
    print_session_table,
    relative_time,
    run_session_browser,
    session_items,
    session_note,
    session_preview,
)
from unboundcode.sessions.manager import (
    AUTO_APPROVE_STATE,
    SessionMessage,
    SessionStore,
)
from unboundcode.sessions.resume import (
    history_messages,
    show_resumed_session,
    switch_session,
)


class _NoAttachments:
    def prune_stale(self) -> None:
        return None

    def for_session(self, key: str) -> list[dict[str, str]]:
        return []


@pytest.fixture
def store(tmp_path, monkeypatch) -> SessionStore:
    monkeypatch.setattr(
        "unboundcode.messaging_attach.AttachmentStore", _NoAttachments
    )
    sessions = SessionStore(sessions_dir=tmp_path / "sessions")
    one = sessions.create(
        agent_id="main", session_id="aaa", project_path=str(tmp_path / "one")
    )
    sessions.append(
        one.key, SessionMessage(role="user", content="fix the parser")
    )
    sessions.append(
        one.key, SessionMessage(role="assistant", content="Done.")
    )
    time.sleep(0.01)
    two = sessions.create(
        agent_id="main", session_id="bbb", project_path=str(tmp_path / "two")
    )
    sessions.append(two.key, SessionMessage(role="user", content="run the tests"))
    return sessions


def _console() -> Console:
    return Console(file=StringIO(), width=100, no_color=True)


def test_sessions_are_grouped_by_project_newest_first(store, tmp_path) -> None:
    rows = collect_rows(store=store)
    groups = group_rows(rows)
    labels = list(groups)
    assert labels[0].endswith("two")
    assert labels[1].endswith("one")
    # Labels fold home to "~" on Windows and stay absolute elsewhere
    # ("/private/..." on macOS, "C:\\..." on Windows) — either way every
    # group is keyed by its project path.
    assert all(
        label.startswith("~") or label.startswith("/") or ":" in label
        for label in labels
    )
    one = groups[labels[1]][0]
    assert one["message_count"] == 2


def test_headings_are_not_selectable_rows(store) -> None:
    items = session_items(collect_rows(store=store), now=time.time())
    assert [item.selectable for item in items] == [False, True, False, True]
    assert items[0].label.startswith("── ")
    assert items[0].value == ""


def test_rows_carry_a_preview_of_the_opening_prompt(store) -> None:
    rows = {row["session_id"]: row for row in collect_rows(store=store)}
    assert rows["aaa"]["preview"] == "fix the parser"
    assert rows["bbb"]["preview"] == "run the tests"


def test_preview_is_collapsed_and_capped(store, tmp_path) -> None:
    session = store.create(
        agent_id="main", session_id="ccc", project_path=str(tmp_path / "three")
    )
    store.append(
        session.key,
        SessionMessage(role="system", content="You are helpful."),
    )
    store.append(
        session.key,
        SessionMessage(
            role="user", content="first line\nsecond   line " + "x" * 200
        ),
    )
    row = next(
        row
        for row in collect_rows(store=store)
        if row["session_id"] == "ccc"
    )
    assert "\n" not in row["preview"]
    assert "  " not in row["preview"]
    assert len(row["preview"]) <= 120
    assert row["preview"].endswith("…")
    assert "You are helpful" not in row["preview"]


def test_preview_reads_content_blocks(store, tmp_path) -> None:
    session = store.create(
        agent_id="main", session_id="ddd", project_path=str(tmp_path / "four")
    )
    store.append(
        session.key,
        SessionMessage(
            role="user",
            content=[{"type": "text", "text": "block prompt"}],
        ),
    )
    row = next(
        row
        for row in collect_rows(store=store)
        if row["session_id"] == "ddd"
    )
    assert row["preview"] == "block prompt"


def test_session_items_put_the_preview_after_the_id(store) -> None:
    items = session_items(collect_rows(store=store), now=time.time())
    selectable = [item for item in items if item.selectable]
    by_label = {item.label: item for item in selectable}
    assert by_label["aaa"].detail == "fix the parser"
    assert by_label["bbb"].detail == "run the tests"
    # The facts stay in the trailing note, not in the new column.
    assert "msgs" in by_label["aaa"].note
    assert session_preview({"preview": "  a\n b  "}) == "a b"
    assert session_preview({}) == ""


def test_plain_table_shows_context_after_the_session_id(store) -> None:
    stream = StringIO()
    console = Console(file=stream, width=160, no_color=True)
    print_session_table(console, collect_rows(store=store))
    text = stream.getvalue()
    assert "Context" in text
    assert "fix the parser" in text
    assert text.index("aaa") < text.index("fix the parser")


def test_note_carries_messages_activity_and_attachment() -> None:
    now = time.time()
    row = {
        "message_count": 4,
        "updated_at": now - 600,
        "attachment_profile": "developer",
    }
    note = session_note(row, now=now)
    assert "4 msgs" in note
    assert "10m ago" in note
    assert "attached: developer" in note


def test_relative_time_reads_like_a_session_list() -> None:
    now = time.time()
    assert relative_time(None) == "-"
    assert relative_time(now - 30, now=now) == "just now"
    assert relative_time(now - 600, now=now) == "10m ago"
    assert relative_time(now - 7_200, now=now) == "2h ago"
    assert relative_time(now - 3 * 86_400, now=now) == "3d ago"


def test_enter_returns_the_highlighted_session(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    monkeypatch.setattr(browser, "pick", lambda *args, **kwargs: target)

    assert run_session_browser(_console(), store=store) == target


def test_delete_key_removes_the_highlighted_session(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    seen: dict[str, object] = {}

    def fake_pick(console, title, items, **kwargs):
        seen["hint"] = kwargs["hint"]
        seen["remaining"] = kwargs["on_delete"](target)
        return None

    monkeypatch.setattr(browser, "pick", fake_pick)
    assert run_session_browser(_console(), store=store) is None

    assert not store.path_for(target).exists()
    assert "Del delete" in str(seen["hint"])
    remaining, notice = seen["remaining"]
    assert all(item.value != target for item in remaining)
    assert "Deleted session" in notice
    assert "1 saved session left" in notice


def test_the_running_session_cannot_be_deleted(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    seen: dict[str, object] = {}

    def fake_pick(console, title, items, **kwargs):
        seen["outcome"] = kwargs["on_delete"](target)
        return None

    monkeypatch.setattr(browser, "pick", fake_pick)
    assert run_session_browser(_console(), store=store, current_key=target) is None
    assert store.path_for(target).exists()
    remaining, notice = seen["outcome"]
    assert "cannot be deleted" in notice
    assert any(item.value == target for item in remaining)


def test_bare_current_session_id_is_still_protected(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    row = rows[0]
    target = str(row["key"])
    seen: dict[str, object] = {}

    def fake_pick(console, title, items, **kwargs):
        seen["outcome"] = kwargs["on_delete"](target)
        return None

    monkeypatch.setattr(browser, "pick", fake_pick)
    assert (
        run_session_browser(
            _console(), store=store, current_key=str(row["session_id"])
        )
        is None
    )
    assert store.path_for(target).exists()
    _, notice = seen["outcome"]
    assert "cannot be deleted" in notice


def test_delete_refills_the_page_with_the_next_session(store, monkeypatch) -> None:
    all_rows = collect_rows(store=store)
    target = str(all_rows[0]["key"])
    other = str(all_rows[1]["key"])
    seen: dict[str, object] = {}

    def fake_pick(console, title, items, **kwargs):
        seen["title"] = title
        seen["outcome"] = kwargs["on_delete"](target)
        return None

    monkeypatch.setattr(browser, "pick", fake_pick)
    assert run_session_browser(_console(), store=store, limit=1) is None
    assert "1 of 2" in str(seen["title"])
    assert not store.path_for(target).exists()
    remaining, notice = seen["outcome"]
    values = [item.value for item in remaining if item.selectable]
    assert values == [other]
    assert "Deleted session" in notice
    assert "1 saved session left" in notice


def test_session_open_in_another_terminal_cannot_be_deleted(
    store, monkeypatch
) -> None:
    from unboundcode.sessions.manager import SessionKey
    from unboundcode.sessions.open_lock import (
        acquire_session_open,
        release_session_open,
    )

    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    seen: dict[str, object] = {}
    handle = acquire_session_open(store.sessions_dir, SessionKey.parse(target))
    try:
        def fake_pick(console, title, items, **kwargs):
            seen["outcome"] = kwargs["on_delete"](target)
            return None

        monkeypatch.setattr(browser, "pick", fake_pick)
        assert run_session_browser(_console(), store=store) is None
        assert store.path_for(target).exists()
        remaining, notice = seen["outcome"]
        assert "open in another terminal" in notice
        assert any(item.value == target for item in remaining)
    finally:
        handle.release()
        release_session_open(SessionKey.parse(target), store.sessions_dir)


def test_failed_delete_keeps_the_row_and_shows_a_notice(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    seen: dict[str, object] = {}

    def broken(value: str) -> bool:
        raise PermissionError("file is in use")

    monkeypatch.setattr(store, "delete", broken)

    def fake_pick(console, title, items, **kwargs):
        seen["outcome"] = kwargs["on_delete"](target)
        return None

    monkeypatch.setattr(browser, "pick", fake_pick)
    assert run_session_browser(_console(), store=store) is None
    assert store.path_for(target).exists()
    remaining, notice = seen["outcome"]
    assert "Could not delete session" in notice
    assert any(item.value == target for item in remaining)


def test_append_after_delete_does_not_recreate_the_file(store) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    path = store.path_for(target)
    assert store.delete(target) is True
    assert not path.exists()

    assert store.append(target, SessionMessage(role="user", content="late")) == 0
    assert not path.exists()

    checkpoint = SimpleNamespace(to_dict=lambda: {"id": "late"})
    store.append_checkpoint(target, checkpoint)
    assert not path.exists()
    assert all(str(row["key"]) != target for row in collect_rows(store=store))


class _Router:
    """Records the session pin a switch must install."""

    def __init__(self) -> None:
        self.pins: dict[str, str] = {}

    def pin_session(self, conversation_id: str, model_id: str) -> None:
        self.pins[conversation_id] = model_id


class _Agent:
    """Just enough agent state for the switch to move."""

    def __init__(self, store: SessionStore) -> None:
        self.session_store = store
        self.conversation_id = "live"
        self.session_key = None
        self.approval_context = SimpleNamespace(auto_approve_ask=False)
        self.messages = ["stale"]
        self._restored_messages = []
        self._checkpoint = None
        self._system_persisted = False
        self._session_files = {"old.py"}
        self._extract_pending_tokens = 12
        self.reset_calls = 0
        self.provider = SimpleNamespace(
            provider_name="openrouter",
            config=SimpleNamespace(model="meta/muse-ember-1.1:free"),
        )
        self.router = _Router()

    def reset(self) -> None:
        self.reset_calls += 1
        self.messages = []
        self._restored_messages = []


def test_switch_session_rebuilds_the_transcript(store) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    agent = _Agent(store)

    switched = switch_session(agent, target)

    assert switched == rows[0]["session_id"]
    assert agent.reset_calls == 1
    assert agent.session_key is not None
    assert agent.session_key.session_id == rows[0]["session_id"]
    assert agent.conversation_id == rows[0]["session_id"]
    assert [message.content for message in agent._restored_messages] == [
        "run the tests"
    ]
    assert agent._session_files == set()
    assert agent._extract_pending_tokens == 0
    # A resumed conversation keeps the model it was using.
    assert agent.router.pins == {
        rows[0]["session_id"]: "meta/muse-ember-1.1:free"
    }


def test_switch_session_does_not_restore_auto_approve(store) -> None:
    rows = collect_rows(store=store)
    target = str(rows[0]["key"])
    assert store.append_state(target, {AUTO_APPROVE_STATE: True})
    agent = _Agent(store)

    assert switch_session(agent, target) is not None
    # H4: auto-approve is never restored silently on resume.
    assert agent.approval_context.auto_approve_ask is False


def test_history_messages_keeps_the_answer_being_written() -> None:
    stored = [SimpleNamespace(role="user", content="old turn")]
    live = [
        *stored,
        SimpleNamespace(role="assistant", content="answer in progress"),
    ]

    messages = history_messages(
        SimpleNamespace(
            conv_session=SimpleNamespace(messages=stored), messages=live
        )
    )

    # The session file lags during a turn; the view must not cut the newest
    # answer off the bottom.
    assert list(messages) == live
    # A resumed session has no live list yet, so its stored turns are used.
    resumed = history_messages(
        SimpleNamespace(
            conv_session=SimpleNamespace(messages=stored), messages=[]
        )
    )
    assert list(resumed) == stored


def test_switch_session_rejects_a_missing_key(store) -> None:
    agent = _Agent(store)
    assert switch_session(agent, "agent:main:missing") is None
    assert agent.reset_calls == 0
    assert agent.conversation_id == "live"


def test_resumed_session_can_keep_the_banner(store, monkeypatch) -> None:
    rows = collect_rows(store=store)
    target = next(row for row in rows if row["session_id"] == "aaa")
    session = store.reload(target["key"])
    assert session is not None
    cleared: list[bool] = []
    monkeypatch.setattr(
        Console, "clear", lambda self: cleared.append(True)
    )
    stream = StringIO()
    console = Console(
        file=stream, width=100, no_color=True, force_terminal=True
    )

    show_resumed_session(console, session, clear=False)

    assert cleared == []
    assert "Resumed session" in stream.getvalue()
    assert "fix the parser" in stream.getvalue()


def test_clear_screen_drops_the_scrollback(monkeypatch) -> None:
    from unboundcode.sessions import resume

    monkeypatch.setattr(resume, "_clear_windows_buffer", lambda: True)
    stream = StringIO()
    console = Console(
        file=stream, width=100, force_terminal=True, legacy_windows=False
    )

    resume.clear_screen(console)

    # ED 3 asks the terminal to drop the saved lines, so the previous
    # conversation cannot be scrolled back into.
    assert "\x1b[3J" in stream.getvalue()


def test_resumed_session_clears_before_it_draws(store, monkeypatch) -> None:
    from unboundcode.sessions import resume

    rows = collect_rows(store=store)
    target = next(row for row in rows if row["session_id"] == "aaa")
    session = store.reload(target["key"])
    assert session is not None
    cleared: list[bool] = []
    monkeypatch.setattr(
        resume, "clear_screen", lambda console: cleared.append(True)
    )
    console = Console(file=StringIO(), width=100, no_color=True)

    show_resumed_session(console, session)

    assert cleared == [True]


def test_resumed_session_draws_only_the_tail_of_a_long_session(monkeypatch) -> None:
    from unboundcode.sessions import resume

    monkeypatch.setattr(resume, "clear_screen", lambda console: None)
    turns = resume.RESUME_TURN_LIMIT
    prompts = turns + 5
    messages = [
        SessionMessage(role="user", content=f"question {index}")
        for index in range(prompts)
    ]
    session = SimpleNamespace(
        key=SimpleNamespace(session_id="long"),
        project_path="",
        messages=messages,
    )
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)

    shown = show_resumed_session(console, session)

    text = stream.getvalue()
    assert shown == turns
    assert "question 0" not in text
    assert f"question {prompts - 1}" in text
    # The rest load lazily in the scroll view as the reader scrolls up.
    assert "load as you scroll up" in text
    assert resume.hidden_message_count(session) == prompts - turns


def test_resumed_session_keeps_each_prompt_with_its_answers(monkeypatch) -> None:
    """Long agent turns must not push the prompts out of the redraw."""

    from unboundcode.sessions import resume

    monkeypatch.setattr(resume, "clear_screen", lambda console: None)
    messages: list[SessionMessage] = []
    for index in range(6):
        messages.append(SessionMessage(role="user", content=f"prompt {index}"))
        for step in range(40):
            messages.append(
                SessionMessage(
                    role="assistant", content=f"answer {index}.{step}"
                )
            )
    session = SimpleNamespace(
        key=SimpleNamespace(session_id="busy"),
        project_path="",
        messages=messages,
    )
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)

    show_resumed_session(console, session)

    text = stream.getvalue()
    for index in range(6 - resume.RESUME_TURN_LIMIT, 6):
        assert f"prompt {index}" in text
    # The drawn turns stay in stored order.
    assert text.index("prompt 4") < text.index("prompt 5")


def test_outer_sessions_opens_the_picked_session(monkeypatch) -> None:
    from unboundcode import cli

    opened: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "_run_chat", lambda **kwargs: opened.append(kwargs))
    rows = [
        {
            "key": "agent:unboundcode:abc",
            "session_id": "abc",
            "agent_id": "unboundcode",
        }
    ]

    cli._open_selected_session(rows, "agent:unboundcode:abc")

    assert opened == [{"session_id": "abc"}]


def test_outer_sessions_leaves_other_agents_alone(monkeypatch) -> None:
    from unboundcode import cli

    opened: list[dict[str, object]] = []
    monkeypatch.setattr(cli, "_run_chat", lambda **kwargs: opened.append(kwargs))
    rows = [
        {
            "key": "agent:subagent:abc",
            "session_id": "abc",
            "agent_id": "subagent",
        }
    ]

    cli._open_selected_session(rows, "agent:subagent:abc")

    assert opened == []


def test_resumed_session_redraws_only_its_conversation(store) -> None:
    rows = collect_rows(store=store)
    target = next(row for row in rows if row["session_id"] == "aaa")
    session = store.reload(target["key"])
    assert session is not None
    session.messages.insert(
        0, SessionMessage(role="system", content="SYSTEM PROMPT")
    )
    session.messages.extend(
        [
            SessionMessage(
                role="assistant",
                content=None,
                tool_calls=[{"id": "call_1"}],
            ),
            SessionMessage(
                role="tool", content="TOOL OUTPUT", tool_call_id="call_1"
            ),
        ]
    )
    stream = StringIO()
    console = Console(file=stream, width=100, no_color=True)

    shown = show_resumed_session(console, session)

    text = stream.getvalue()
    assert shown == 2
    assert "Resumed session" in text
    assert "fix the parser" in text
    assert "Done." in text
    assert "SYSTEM PROMPT" not in text
    assert "TOOL OUTPUT" not in text

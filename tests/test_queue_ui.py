"""Queue UI reducer and renderer tests; no terminal I/O."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from io import StringIO
from types import SimpleNamespace

from rich.console import Console
from rich.text import Text

from unboundcode.agent import prompt_attachment, queue_dock
from unboundcode.agent.chat_prompt import suggestions_for
from unboundcode.agent.prompt_history import PromptHistory
from unboundcode.agent.prompt_queue import PromptQueue
from unboundcode.agent.queue_dock import (
    CLEAR_ROW,
    DRAFT_MAX_ROWS,
    QueueInputSession,
    QueueUIState,
    draft_layout,
    quiescence_remaining,
    reasoning_height,
    reasoning_window,
    reduce_queue_key,
    reference_height,
    reference_scroll,
    reference_window,
    render_dock,
)
from unboundcode.agent.terminal_keys import MouseEvent, PasteEvent


def _queue(*texts: str) -> PromptQueue:
    queue = PromptQueue()
    for text in texts:
        assert queue.add(text) is not None
    return queue


def test_alt_q_expands_and_collapses() -> None:
    queue = _queue("a", "b")
    state = QueueUIState()
    state = reduce_queue_key(state, queue, "alt_q")
    assert state.expanded
    assert state.selected_id == queue.snapshot()[0].id

    state = reduce_queue_key(state, queue, "alt_q")
    assert not state.expanded
    state = reduce_queue_key(state, queue, "alt_q")
    state = reduce_queue_key(state, queue, "esc")
    assert not state.expanded


def test_up_recalls_and_down_restores_the_queue_draft() -> None:
    queue = _queue()
    history = PromptHistory()
    history.remember("first prompt")
    history.remember("second prompt")
    state = QueueUIState()
    for char in "draft":
        state = reduce_queue_key(state, queue, char, history=history)

    state = reduce_queue_key(state, queue, "up", history=history)
    assert state.draft == "second prompt"
    assert state.caret == len("second prompt")
    state = reduce_queue_key(state, queue, "up", history=history)
    assert state.draft == "first prompt"
    state = reduce_queue_key(state, queue, "down", history=history)
    assert state.draft == "second prompt"
    state = reduce_queue_key(state, queue, "down", history=history)
    assert state.draft == "draft"


def test_up_keeps_walking_history_after_recalling_a_slash_command() -> None:
    queue = _queue()
    history = PromptHistory()
    history.remember("older prompt")
    history.remember("/models")
    state = QueueUIState()
    for char in "draft":
        state = reduce_queue_key(state, queue, char, history=history)

    state = reduce_queue_key(state, queue, "up", history=history)
    assert state.draft == "/models"
    state = reduce_queue_key(state, queue, "up", history=history)
    assert state.draft == "older prompt"
    state = reduce_queue_key(state, queue, "down", history=history)
    assert state.draft == "/models"
    state = reduce_queue_key(state, queue, "down", history=history)
    assert state.draft == "draft"


def test_queue_enter_records_the_prompt_in_history() -> None:
    queue = _queue()
    history = PromptHistory()
    state = QueueUIState()
    for char in "hello":
        state = reduce_queue_key(state, queue, char, history=history)

    state = reduce_queue_key(state, queue, "enter", history=history)
    assert queue.count() == 1
    assert history.entries == ("hello",)


def test_arrow_navigation_includes_clear_row() -> None:
    queue = _queue("a", "b")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    first, second = queue.snapshot()

    state = reduce_queue_key(state, queue, "down")
    assert state.selected_id == second.id
    state = reduce_queue_key(state, queue, "down")
    assert state.selected_id == CLEAR_ROW
    state = reduce_queue_key(state, queue, "down")
    assert state.selected_id == CLEAR_ROW
    state = reduce_queue_key(state, queue, "up")
    assert state.selected_id == second.id


def test_delete_selects_neighbour_and_last_item_selects_clear() -> None:
    queue = _queue("a", "b", "c")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    first, second, third = queue.snapshot()

    state = reduce_queue_key(state, queue, "delete")
    assert [item.text for item in queue.snapshot()] == ["b", "c"]
    assert state.selected_id == second.id
    assert "Removed queued prompt" in state.notice

    state.selected_id = third.id
    state = reduce_queue_key(state, queue, "delete")
    assert [item.text for item in queue.snapshot()] == ["b"]
    assert state.selected_id == second.id

    state = reduce_queue_key(state, queue, "delete")
    assert queue.count() == 0
    assert state.selected_id == CLEAR_ROW
    assert first.id not in {item.id for item in queue.snapshot()}


def test_reorder_keeps_selection_and_reports_position() -> None:
    queue = _queue("a", "b", "c")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    second = queue.snapshot()[1]

    state.selected_id = second.id
    state = reduce_queue_key(state, queue, "[")
    assert [item.text for item in queue.snapshot()] == ["b", "a", "c"]
    assert state.selected_id == second.id
    assert "Moved up (position 1 of 3)" in state.notice

    state = reduce_queue_key(state, queue, "[")
    assert "Already at the top" in state.notice
    state = reduce_queue_key(state, queue, "]")
    state = reduce_queue_key(state, queue, "]")
    state = reduce_queue_key(state, queue, "]")
    assert "Already at the bottom" in state.notice


def test_clear_from_clear_row_and_shortcut() -> None:
    queue = _queue("a", "b")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    state.selected_id = CLEAR_ROW
    state = reduce_queue_key(state, queue, "enter")
    assert queue.count() == 0
    assert "Cleared 2" in state.notice

    queue = _queue("a")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    state = reduce_queue_key(state, queue, "c")
    assert queue.count() == 0
    assert state.selected_id == CLEAR_ROW

    empty = PromptQueue()
    state = reduce_queue_key(QueueUIState(), empty, "alt_q")
    state.selected_id = CLEAR_ROW
    state = reduce_queue_key(state, empty, "enter")
    assert empty.count() == 0
    assert state.selected_id == CLEAR_ROW


def test_draft_editing_and_enter_queues() -> None:
    queue = PromptQueue()
    state = QueueUIState()
    for key in "hello":
        state = reduce_queue_key(state, queue, key)
    assert state.draft == "hello"
    assert state.caret == 5

    state = reduce_queue_key(state, queue, "left")
    state = reduce_queue_key(state, queue, "backspace")
    assert state.draft == "helo"
    state = reduce_queue_key(state, queue, "end")
    state = reduce_queue_key(state, queue, "home")
    state = reduce_queue_key(state, queue, "delete")
    assert state.draft == "elo"

    state = reduce_queue_key(state, queue, "enter")
    assert queue.count() == 1
    assert state.draft == ""
    assert state.caret == 0
    assert "Queued (1 in queue)" in state.notice

    state = reduce_queue_key(state, queue, "enter")
    assert queue.count() == 1

    state = QueueUIState(draft="abc", caret=1)
    state = reduce_queue_key(state, queue, "right")
    assert state.caret == 2
    state = reduce_queue_key(state, queue, "ctrl_u")
    assert state.draft == ""
    assert state.caret == 0


def test_commands_become_requests_instead_of_queue_items() -> None:
    queue = PromptQueue()
    for text in ("/help", "exit", "quit"):
        state = QueueUIState(draft=text, caret=len(text))
        state = reduce_queue_key(state, queue, "enter")
        assert queue.count() == 0
        assert state.draft == text
        assert state.command_request == text


def test_enter_on_a_partial_command_selects_the_match() -> None:
    queue = PromptQueue()
    state = QueueUIState(draft="/sta", caret=4)
    state = reduce_queue_key(state, queue, "enter")
    assert state.command_request == "/status"
    assert state.draft == "/status"


def test_arrow_selection_works_from_a_bare_slash() -> None:
    queue = PromptQueue()
    target = [spec.name for spec in suggestions_for("/")].index("/status")
    state = QueueUIState(draft="/", caret=1)
    for _ in range(target):
        state = reduce_queue_key(state, queue, "down")

    assert state.command_navigated
    state = reduce_queue_key(state, queue, "enter")
    assert state.command_request == "/status"
    assert state.draft == "/status"
    assert queue.count() == 0


def test_enter_alone_on_a_bare_slash_keeps_the_list_open() -> None:
    queue = PromptQueue()
    state = QueueUIState(draft="/", caret=1)
    state = reduce_queue_key(state, queue, "enter")
    assert state.command_request == ""
    assert state.draft == "/"


def test_command_suggestions_navigate_and_complete() -> None:
    queue = PromptQueue()
    target = [spec.name for spec in suggestions_for("/")].index("/attachments")
    state = QueueUIState(draft="/", caret=1)
    for _ in range(target):
        state = reduce_queue_key(state, queue, "down")
    assert state.command_navigated
    assert state.command_index == target

    state = reduce_queue_key(state, queue, "tab")
    assert state.draft == "/attachments"
    assert state.caret == len("/attachments")
    assert not state.command_navigated

    state = QueueUIState(draft="/swa", caret=4)
    state = reduce_queue_key(state, queue, "tab")
    assert state.draft == "/swarm "


def test_busy_command_runs_through_the_callback() -> None:
    calls: list[str] = []
    queue = PromptQueue()
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=queue,
        on_command=lambda text: calls.append(text) or "",
    )
    session._running = True
    try:
        session.state.draft = "/status"
        session.state.caret = len(session.state.draft)
        session.handle_key("enter")
    finally:
        session._running = False
    assert calls == ["/status"]
    assert session.state.draft == ""
    assert queue.count() == 0


def test_blocked_busy_command_keeps_the_draft_and_shows_the_reason() -> None:
    queue = PromptQueue()
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=queue,
        on_command=lambda text: "Can't run /models while the model is working.",
    )
    session._running = True
    try:
        session.state.draft = "/models"
        session.state.caret = len(session.state.draft)
        session.handle_key("enter")
    finally:
        session._running = False
    assert session.state.draft == "/models"
    assert "Can't run /models" in session.state.notice
    assert queue.count() == 0


def test_stale_target_reports_already_sent() -> None:
    queue = _queue("a", "b")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    first, second = queue.snapshot()
    state.selected_id = first.id
    queue.remove(first.id)

    state = reduce_queue_key(state, queue, "delete")
    assert state.selected_id == second.id
    assert "already sent" in state.notice
    assert queue.count() == 1

    state.selected_id = first.id
    state = reduce_queue_key(state, queue, "]")
    assert state.selected_id == second.id
    assert "already sent" in state.notice
    assert queue.snapshot() == (second,)


def test_quiescence_window_is_pure_and_bounded() -> None:
    assert quiescence_remaining(False, 100.0, now=100.0) == 0.0
    assert abs(quiescence_remaining(True, 100.0, now=100.1) - 0.3) < 1e-9
    assert quiescence_remaining(True, 100.0, now=100.4) == 0.0
    assert quiescence_remaining(True, 0.0, now=100.0) == 0.0


def _render(
    state: QueueUIState, queue: PromptQueue, height: int | None = None
) -> str:
    stream = StringIO()
    console = Console(file=stream, width=80, no_color=True)
    console.print(render_dock(state, queue, height=height))
    return stream.getvalue()


def test_thinking_status_renders_above_the_queue_line() -> None:
    queue = _queue("fix the parser")
    text = _render(QueueUIState(status="⠋ reasoning"), queue)
    assert "⠋ reasoning" in text
    assert "Esc cancels" in text
    assert text.index("⠋ reasoning") < text.index("Queue 1")


def test_set_status_updates_the_dock_state() -> None:
    console = Console(file=StringIO(), width=80, no_color=True)
    session = QueueInputSession(console=console, queue=PromptQueue())
    session.set_status("⠹ reasoning")
    assert session.state.status == "⠹ reasoning"
    session.set_status("")
    assert session.state.status == ""


def test_collapsed_and_expanded_rendering() -> None:
    queue = _queue("fix the parser", "run ruff")
    collapsed = _render(QueueUIState(), queue)
    assert "Queue 2" in collapsed
    assert "Alt+Q" in collapsed

    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    expanded = _render(state, queue)
    assert "Prompt queue (2)" in expanded
    assert "▶ 1" in expanded
    assert "fix the parser" in expanded
    assert "Clear queue" in expanded
    assert "Del remove" in expanded


def test_render_does_not_interpret_prompt_markup() -> None:
    queue = _queue("[bold]not markup[/bold]")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    output = _render(state, queue)
    assert "[bold]not markup[/bold]" in output


def test_prompt_newlines_render_as_return_markers() -> None:
    queue = _queue("first\rsecond\nthird")
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    output = _render(state, queue)
    assert "first ⏎ second ⏎ third" in output


def test_paste_stays_one_multiline_draft_instead_of_queuing_lines() -> None:
    queue = PromptQueue()
    state = QueueUIState()
    state = reduce_queue_key(state, queue, PasteEvent("first\nsecond\n"))
    assert queue.count() == 0
    assert state.draft == "first\nsecond\n"
    assert state.caret == len(state.draft)
    state = reduce_queue_key(state, queue, "enter")
    assert [item.text for item in queue.snapshot()] == ["first\nsecond\n"]


def test_multiline_draft_renders_one_row_per_line() -> None:
    state = QueueUIState(draft="first\nsecond", caret=12)
    rows, _top, current = queue_dock.draft_layout(state, 80)
    assert [text for _start, text in rows] == ["first", "second"]
    assert current == 1
    output = _render(state, PromptQueue())
    assert "first" in output
    assert "second" in output
    assert "▌" in output


def test_expanded_dock_flattens_a_multiline_draft() -> None:
    queue = PromptQueue()
    state = reduce_queue_key(
        QueueUIState(draft="first\nsecond"), queue, "alt_q"
    )
    output = _render(state, queue)
    assert "first ⏎ second" in output


def test_long_prompt_is_truncated() -> None:
    queue = _queue("x" * 200)
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    output = _render(state, queue)
    assert "…" in output
    assert "x" * 200 not in output


def test_short_terminal_limits_visible_rows() -> None:
    queue = _queue(*[f"prompt {index}" for index in range(12)])
    state = reduce_queue_key(QueueUIState(), queue, "alt_q")
    output = _render(state, queue, height=10)
    assert "prompt 0" in output
    assert "prompt 3" in output
    assert "prompt 9" not in output


def test_long_draft_wraps_and_keeps_the_end_visible() -> None:
    draft = " ".join(f"word{index}" for index in range(30))
    state = QueueUIState(draft=draft, caret=len(draft))
    output = _render(state, PromptQueue())
    assert "word29" in output
    assert "▌" in output
    lines = [line for line in output.splitlines() if line.strip()]
    assert len(lines) >= 3


def test_wrapped_draft_window_follows_the_caret() -> None:
    draft = " ".join(f"word{index}" for index in range(200))
    state = QueueUIState(draft=draft, caret=len(draft))
    output = _render(state, PromptQueue())
    assert "word199" in output
    assert "word0 " not in output
    assert "earlier lines" in output


def test_up_and_down_scroll_a_wrapped_queue_draft() -> None:
    draft = " ".join(f"word{index}" for index in range(200))
    state = QueueUIState(draft=draft, caret=len(draft))
    state = reduce_queue_key(state, PromptQueue(), "up", width=80)
    assert state.caret < len(draft)
    output = _render(state, PromptQueue())
    assert "earlier lines" in output
    # Back down returns to the end of the draft.
    state = reduce_queue_key(state, PromptQueue(), "down", width=80)
    assert state.caret == len(draft)


def test_up_down_scroll_a_wrapped_queue_draft_before_recalling_history() -> None:
    """Regression (mirrors the idle prompt): history used to win over caret
    rows in the dock too, so a long queued draft was unscrollable whenever
    any history existed. Caret rows must come first; history is recalled
    only at the first/last row."""
    history = PromptHistory()
    history.remember("an earlier prompt")
    draft = " ".join(f"word{index}" for index in range(200))
    state = QueueUIState(draft=draft, caret=len(draft))

    state = reduce_queue_key(
        state, PromptQueue(), "up", width=80, history=history
    )
    assert state.draft == draft  # scrolled, not recalled
    assert state.caret < len(draft)
    state = reduce_queue_key(
        state, PromptQueue(), "down", width=80, history=history
    )
    assert state.draft == draft
    assert state.caret == len(draft)

    # At the first row, Up recalls the earlier prompt.
    state = QueueUIState(draft=draft, caret=0)
    state = reduce_queue_key(
        state, PromptQueue(), "up", width=80, history=history
    )
    assert state.draft == "an earlier prompt"


def test_pgup_pgdn_page_a_wrapped_queue_draft() -> None:
    draft = " ".join(f"word{index}" for index in range(200))
    state = QueueUIState(draft=draft, caret=len(draft))
    # The reducer measures inside the bordered box (width - 4).
    inner = queue_dock._draft_inner_width(80)
    rows, _top, current = draft_layout(state, inner)
    assert current > DRAFT_MAX_ROWS

    state = reduce_queue_key(state, PromptQueue(), "pgup", width=80)
    _rows, _top, after = draft_layout(state, inner)
    assert after == current - DRAFT_MAX_ROWS
    state = reduce_queue_key(state, PromptQueue(), "pgdn", width=80)
    _rows, _top, back = draft_layout(state, inner)
    assert back == current


def test_queue_pgup_pages_a_long_draft_instead_of_the_chat(monkeypatch) -> None:
    """Session routing: PgUp must page a wrapped draft before the frame or
    the history view claim it; a short draft still leaves PgUp alone."""
    session = QueueInputSession(
        console=Console(file=StringIO(), width=80, height=24, force_terminal=True),
        queue=PromptQueue(),
    )
    session._running = True
    session._refresh = lambda: None  # type: ignore[method-assign]
    draft = " ".join(f"word{index}" for index in range(200))
    session.state.draft = draft
    session.state.caret = len(draft)

    requested: list[bool] = []
    session._request_history = lambda: requested.append(True)  # type: ignore[method-assign]
    session.handle_key("pgup")
    assert session.state.caret < len(draft)
    assert requested == []

    session.state.draft = "short"
    session.state.caret = len("short")
    session.handle_key("pgup")
    assert requested == [True]


def test_queue_draft_shows_a_later_lines_hint_at_the_top() -> None:
    draft = " ".join(f"word{index}" for index in range(200))
    output = _render(QueueUIState(draft=draft, caret=0), PromptQueue())
    assert "word0" in output
    assert "later lines" in output
    # Up from the first row keeps the caret at the start.
    state = reduce_queue_key(
        QueueUIState(draft=draft, caret=0), PromptQueue(), "up", width=80
    )
    assert state.caret == 0


def test_clicking_a_wrapped_draft_row_places_the_caret() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    session.state.draft = "x" * 50
    session.state.caret = 50
    session.dock.live = SimpleNamespace(
        _live_render=SimpleNamespace(_shape=(60, 7)),
        update=lambda *_args, **_kwargs: None,
    )
    rows, _top, _current = draft_layout(
        session.state, queue_dock._draft_inner_width(60)
    )
    assert len(rows) >= 2
    try:
        # The block ends at row 7; screen row 4 is the second draft row.
        session._handle_mouse(MouseEvent("press", 1, 4, 0, 0, cursor_row=7))
        assert session.state.caret == rows[1][0]
    finally:
        session._running = False


def test_collapsed_dock_always_shows_the_input_box() -> None:
    output = _render(QueueUIState(), PromptQueue())
    assert "You (queued):" in output
    assert "▌" in output
    assert "type a prompt, or / for commands" in output
    assert "Queue 0" in output


def test_command_suggestions_render_above_the_input() -> None:
    output = _render(QueueUIState(draft="/auto", caret=5), PromptQueue())
    assert "Commands (1)" in output
    assert "/auto-approve" in output
    assert output.index("/auto-approve") < output.index("You (queued):")


def test_draft_and_notice_render_in_collapsed_mode() -> None:
    queue = PromptQueue()
    state = QueueUIState(draft="half a prompt", caret=13, notice="Queued (1 in queue): x")
    output = _render(state, queue)
    assert "You (queued): half a prompt" in output
    assert "Queue 0" in output
    assert "Queued (1 in queue)" in output


def test_hold_rejects_commands_and_empty_enter() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.state.draft = "/help"
            waiter = asyncio.create_task(session.wait_for_draft_hold())
            await asyncio.sleep(0)
            session._handle_hold_key("enter")
            await asyncio.sleep(0)
            assert not waiter.done()
            assert "Commands run at the idle prompt" in session.state.notice

            session.state.draft = ""
            session._handle_hold_key("enter")
            assert await waiter == "discard"
        finally:
            session.stop()

    asyncio.run(scenario())


def test_hold_mode_expanded_keys_reset_the_quiescence_clock(monkeypatch) -> None:
    import unboundcode.agent.queue_dock as queue_dock

    class _Clock:
        value = 100.0

        def monotonic(self) -> float:
            return self.value

    clock = _Clock()
    monkeypatch.setattr(queue_dock, "time", clock)

    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.state.draft = "send me"
            waiter = asyncio.create_task(session.wait_for_draft_hold())
            await asyncio.sleep(0)
            session.handle_key("alt_q")
            assert session.state.expanded
            assert session.state.last_view_key_at == 100.0

            clock.value = 100.1
            session.handle_key("up")
            assert session.state.last_view_key_at == 100.1
            assert session.queue_quiescence_remaining(now=100.1) > 0

            session.handle_key("esc")
            session.handle_key("esc")
            assert await waiter == "discard"
        finally:
            session.stop()

    asyncio.run(scenario())


def test_hold_discard_clears_the_draft() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.state.draft = "throw away"
            waiter = asyncio.create_task(session.wait_for_draft_hold())
            await asyncio.sleep(0)
            session._handle_hold_key("esc")
            assert await waiter == "discard"
            assert session.state.draft == ""
        finally:
            session.stop()

    asyncio.run(scenario())


def test_ctrl_c_without_a_running_turn_requests_an_exit() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    try:
        session.handle_key("interrupt")
        assert session.exit_requested
        assert not session.cancel_requested
    finally:
        session.stop()


def test_a_second_ctrl_c_exits_after_cancelling_the_turn() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        blocker = asyncio.create_task(asyncio.sleep(60))
        session.begin_turn(blocker)
        try:
            session.handle_key("interrupt")
            assert session.cancel_requested
            assert not session.exit_requested
            assert blocker.cancelling()

            session.handle_key("interrupt")
            assert session.exit_requested
        finally:
            blocker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await blocker
            session.stop()

    asyncio.run(scenario())


def test_escape_cancels_the_running_turn_without_exiting() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        blocker = asyncio.create_task(asyncio.sleep(60))
        session.begin_turn(blocker)
        try:
            session.handle_key("esc")
            assert session.cancel_requested
            assert not session.exit_requested
            assert blocker.cancelling()
            with contextlib.suppress(asyncio.CancelledError):
                await blocker

            # Once the turn is gone, Esc is the quiet draft-clear key again
            # and still never closes the chat.
            session.handle_key("esc")
            assert not session.exit_requested
        finally:
            session.stop()

    asyncio.run(scenario())


def test_escape_cancels_a_turn_with_the_queue_panel_open() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        blocker = asyncio.create_task(asyncio.sleep(60))
        session.begin_turn(blocker)
        try:
            session.handle_key("alt_q")
            assert session.state.expanded
            session.handle_key("esc")
            assert session.cancel_requested
            assert not session.exit_requested
            assert blocker.cancelling()
        finally:
            blocker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await blocker
            session.stop()

    asyncio.run(scenario())


def test_escape_at_idle_clears_the_draft_without_exiting() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    try:
        session.state.draft = "draft"
        session.state.caret = 5
        session.handle_key("esc")
        assert session.state.draft == ""
        assert not session.cancel_requested
        assert not session.exit_requested
    finally:
        session.stop()


def test_an_exit_request_never_waits_for_a_leftover_draft() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.state.draft = "left over"
            session._exit_requested = True
            assert await session.wait_for_draft_hold() == "exit"
        finally:
            session.stop()

    asyncio.run(scenario())


def test_ctrl_c_at_hold_requests_a_clean_exit() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.state.draft = "discard me"
            waiter = asyncio.create_task(session.wait_for_draft_hold())
            await asyncio.sleep(0)
            session._request_cancel()
            assert await waiter == "discard"
            assert session.exit_requested
            assert session.state.draft == ""
        finally:
            session.stop()

    asyncio.run(scenario())


def test_stop_resets_transient_input_modes() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=PromptQueue(),
    )
    session._suspended = True
    session._hold_mode = True
    session.stop()
    assert session._suspended is False
    assert session._hold_mode is False
    assert session._hold_event is None


def test_stop_reader_tolerates_an_unstarted_thread() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=PromptQueue(),
    )
    session._thread = threading.Thread(target=lambda: None)
    session._stop_reader()
    assert session._thread is None


def test_reader_enter_failure_closes_the_partial_reader(monkeypatch) -> None:
    import unboundcode.agent.queue_dock as queue_dock

    class _BadReader:
        closed = False

        def __enter__(self):
            raise RuntimeError("no tty")

        def close(self) -> None:
            type(self).closed = True

    monkeypatch.setattr(queue_dock, "KeyReader", _BadReader)
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=PromptQueue(),
    )
    session._loop = asyncio.new_event_loop()
    session._keys = asyncio.Queue()
    try:
        assert not session._start_reader()
        assert _BadReader.closed
    finally:
        session._loop.close()


def test_disable_releases_a_waiting_hold() -> None:
    async def scenario() -> None:
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        session.state.draft = "discard me"
        waiter = asyncio.create_task(session.wait_for_draft_hold())
        await asyncio.sleep(0)
        session._disable(RuntimeError("render failed"))
        assert await asyncio.wait_for(waiter, timeout=1.0) == "discard"
        assert not session.enabled
        assert session.state.draft == ""

    asyncio.run(scenario())


def test_listener_keeps_selection_when_a_row_is_injected() -> None:
    queue = PromptQueue()
    first = queue.add("a")
    second = queue.add("b")
    assert first is not None and second is not None
    session = QueueInputSession(
        console=Console(file=StringIO(), width=90, no_color=True),
        queue=queue,
    )
    session._running = True
    try:
        session.state = reduce_queue_key(session.state, queue, "alt_q")
        assert session.state.selected_id == first.id
        session._last_snapshot = queue.snapshot()
        queue.remove(first.id)
        session._on_queue_changed()
        assert session.state.selected_id == second.id
    finally:
        session.stop()


def test_enqueue_transcript_line_is_not_repeated() -> None:
    async def scenario() -> None:
        stream = StringIO()
        session = QueueInputSession(
            console=Console(file=stream, width=80, no_color=True),
            queue=PromptQueue(),
        )
        session._running = True
        try:
            session.handle_key("a")
            session.handle_key("enter")
            session.handle_key("b")
            assert session.queue.count() == 1
            assert stream.getvalue().count("Queued (1 in queue)") == 1
        finally:
            session.stop()

    asyncio.run(scenario())


def test_session_starts_reader_thread_and_stops(monkeypatch) -> None:
    class FakeReader:
        def __init__(self) -> None:
            self.keys = ["h", "i", "enter"]

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> None:
            return None

        def close(self) -> None:
            return None

        def read(self, timeout: float = 0.05):
            if self.keys:
                return self.keys.pop(0)
            time.sleep(0.005)
            return None

    async def scenario() -> None:
        monkeypatch.setattr(
            "unboundcode.agent.queue_dock.KeyReader", FakeReader
        )
        queue = PromptQueue()
        session = QueueInputSession(
            console=Console(file=StringIO(), width=90, no_color=True),
            queue=queue,
        )
        session.start()
        try:
            for _ in range(100):
                if queue.count() == 1:
                    break
                await asyncio.sleep(0.01)
            assert [item.text for item in queue.snapshot()] == ["hi"]
        finally:
            session.stop()
        assert not session._running

    asyncio.run(scenario())


def test_session_routes_keys_and_holds_the_draft() -> None:
    async def scenario() -> None:
        stream = StringIO()
        console = Console(file=stream, width=90, no_color=True)
        queue = PromptQueue()
        session = QueueInputSession(console=console, queue=queue)
        session._running = True
        try:
            session.handle_key("alt_q")
            assert session.state.expanded
            assert session.queue_quiescence_remaining(now=session.state.last_view_key_at) > 0
            session.handle_key("x")
            assert session.state.draft == ""
            session.handle_key("alt_q")
            assert not session.state.expanded

            for key in "hello":
                session.handle_key(key)
            session.handle_key("enter")
            assert [item.text for item in queue.snapshot()] == ["hello"]

            session.state.draft = "send me"
            waiter = asyncio.create_task(session.wait_for_draft_hold())
            await asyncio.sleep(0)
            assert session.state.notice
            session._finish_hold("send")
            assert await waiter == "send"
        finally:
            session.stop()

    asyncio.run(scenario())


def test_draft_supports_caret_and_word_editing() -> None:
    queue = PromptQueue()
    state = QueueUIState(draft="hello world", caret=11)
    state = reduce_queue_key(state, queue, "ctrl_a")
    assert state.caret == 0
    state = reduce_queue_key(state, queue, "ctrl_e")
    assert state.caret == 11
    state = reduce_queue_key(state, queue, "ctrl_left")
    assert state.caret == 6
    state = reduce_queue_key(state, queue, "ctrl_backspace")
    assert state.draft == "world"
    assert state.caret == 0
    state = reduce_queue_key(state, queue, "ctrl_w")
    assert state.draft == "world"


def test_reasoning_preview_shows_the_tail_and_counts_its_rows() -> None:
    state = QueueUIState(thinking="one\ntwo\nthree\nfour")
    stream = StringIO()
    console = Console(file=stream, width=60, no_color=True)
    console.print(render_dock(state, PromptQueue(), width=60))
    output = stream.getvalue()
    assert "click or Alt+T to expand" in output
    assert "four" in output
    assert "one" not in output
    # The trimmed top is marked so the cut is visible while the tail grows.
    assert "…" in output
    assert reasoning_height(state, 60) == 5  # header, marker, three tail rows
    assert reasoning_height(QueueUIState(), 60) == 0


def test_a_long_trace_keeps_the_live_box_at_its_short_tail() -> None:
    body = "\n".join(f"step {index}" for index in range(200))
    state = QueueUIState(thinking=body)
    # The box never grows with the trace: a screen-tall box would lose the
    # start and leave blank rows behind when it collapses.
    lines, trimmed = reasoning_window(state, 80)
    assert len(lines) == 3
    assert trimmed
    assert reasoning_height(state, 80) == 5
    stream = StringIO()
    Console(file=stream, width=80, no_color=True).print(
        render_dock(state, PromptQueue(), width=80, height=40)
    )
    output = stream.getvalue()
    assert "step 199" in output
    assert "step 0" not in output
    assert "click or Alt+T to expand" in output


def _dock_text(state: QueueUIState, width: int = 60) -> str:
    stream = StringIO()
    Console(file=stream, width=width, no_color=True).print(
        render_dock(state, PromptQueue(), width=width)
    )
    return stream.getvalue()


def test_help_box_opens_in_the_dock_and_stays_until_esc() -> None:
    console = Console(file=StringIO(), width=80, no_color=True)
    session = QueueInputSession(console=console, queue=PromptQueue())
    session._running = True
    session.show_help("Session help", Text("first line\nsecond line"))

    assert session.state.reference_title == "Session help"
    text = _dock_text(session.state, width=80)
    assert "Session help" in text
    assert "first line" in text
    assert "Esc closes" in text

    # Typing must not dismiss or scroll the page away.
    session.handle_key("x")
    assert session.state.reference
    assert "first line" in _dock_text(session.state, width=80)

    session.handle_key("esc")
    assert not session.state.reference
    assert "Session help" not in _dock_text(session.state, width=80)


def test_help_box_scrolls_without_losing_its_border() -> None:
    rows = [Text(f"row {index}") for index in range(30)]
    state = QueueUIState(reference_title="Help", reference=rows)

    assert len(reference_window(state, 25)) == 12
    assert reference_height(state, 25) == 14
    assert reference_scroll(state, "pgdn", 25)
    assert state.reference_offset == 12
    assert "row 12" in _dock_text(state, width=80)
    assert reference_scroll(state, "end", 25)
    assert reference_window(state, 25)[-1].plain == "row 29"
    assert not reference_scroll(state, "x", 25)


def test_clicking_the_reasoning_box_toggles_the_live_window() -> None:
    stream = StringIO()
    session = QueueInputSession(
        console=Console(file=stream, width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    session.state.thinking = "\n".join(f"thought {index}" for index in range(12))
    session.dock.live = SimpleNamespace(
        _live_render=SimpleNamespace(_shape=(60, 5)),
        update=lambda *_args, **_kwargs: None,
    )
    click = MouseEvent("press", 3, 7, 0, 0, cursor_row=10)
    try:
        # Five painted rows ending at row 10 means the block starts at row 7.
        session._handle_mouse(click)
        assert session.state.thinking_expanded
        assert reasoning_height(session.state, 60) == 13
        expanded = _dock_text(session.state)
        assert "click or Alt+T to collapse" in expanded
        # The whole trace shows from its first line.
        assert "thought 0" in expanded
        # The full trace is not copied into the transcript.
        assert "Thinking (full)" not in stream.getvalue()

        # A second click closes the same box instead of printing a new one.
        session._handle_mouse(click)
        assert not session.state.thinking_expanded
        assert reasoning_height(session.state, 60) == 5
        assert "click or Alt+T to expand" in _dock_text(session.state)
        assert "Thinking (full)" not in stream.getvalue()
        assert "already shown above" not in stream.getvalue()
    finally:
        session._running = False


def test_collapsed_reasoning_rolls_only_its_tail_as_text_streams() -> None:
    state = QueueUIState(thinking="first")
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["first"]
    assert not trimmed

    body = "first"
    for index in range(5):
        body += f"\nline {index}"
    state = QueueUIState(thinking=body)
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["line 2", "line 3", "line 4"]
    assert trimmed

    # One new row enters at the bottom; the oldest visible row leaves the top.
    state = QueueUIState(thinking=body + "\nline 5")
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["line 3", "line 4", "line 5"]
    assert trimmed

    stream = StringIO()
    Console(file=stream, width=60, no_color=True).print(
        render_dock(state, PromptQueue(), width=60)
    )
    output = stream.getvalue()
    assert "line 5" in output
    assert "line 2" not in output
    assert "…" in output


def test_expanded_window_skips_blank_gaps() -> None:
    body = "first line\n\n\nsecond line\n\nsecond line two\n\nthird line"
    state = QueueUIState(thinking=body, thinking_expanded=True)
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["first line", "second line", "second line two", "third line"]
    assert not trimmed

    # The collapsed view keeps only the newest rows.
    state = QueueUIState(thinking=body)
    lines, _ = reasoning_window(state, 60)
    assert lines == ["second line", "second line two", "third line"]


def test_expanded_window_shows_the_whole_trace_from_the_start() -> None:
    long = "\n".join(f"thought {index}" for index in range(30))
    expanded = QueueUIState(thinking=long, thinking_expanded=True)

    # Expanded means every line from the first, regardless of terminal
    # height; the frame/Live crops to the screen, newest rows at the
    # bottom, so streaming text stays visible there.
    for height in (40, 12, None):
        lines, trimmed = reasoning_window(expanded, 60, height)
        assert len(lines) == 30
        assert lines[0] == "thought 0"
        assert lines[-1] == "thought 29"
        assert not trimmed
    assert reasoning_height(expanded, 60, 40) == 31


def test_expanded_window_ignores_the_tail_character_budget() -> None:
    # A trace far longer than the collapsed budget must still start at
    # line 0 when expanded (no budget shortcut discarding the beginning).
    long = "\n".join(f"thought {index} " + "x" * 40 for index in range(300))
    expanded = QueueUIState(thinking=long, thinking_expanded=True)
    lines, trimmed = reasoning_window(expanded, 60, 12)
    assert lines[0].startswith("thought 0 ")
    assert lines[-1].startswith("thought 299 ")
    assert not trimmed


def test_alt_t_toggles_the_thinking_box() -> None:
    queue = PromptQueue()
    state = QueueUIState(thinking="one\ntwo\nthree\nfour")
    assert not state.thinking_expanded

    state = reduce_queue_key(state, queue, "alt_t")
    assert state.thinking_expanded
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["one", "two", "three", "four"]
    assert not trimmed

    state = reduce_queue_key(state, queue, "alt_t")
    assert not state.thinking_expanded
    lines, trimmed = reasoning_window(state, 60)
    assert lines == ["two", "three", "four"]
    assert trimmed

    # No thinking text: Alt+T is a no-op (falls through to editing keys).
    idle = reduce_queue_key(QueueUIState(), queue, "alt_t")
    assert not idle.thinking_expanded


def test_pgup_browses_history_and_buffers_turn_output(monkeypatch) -> None:
    stream = StringIO()
    console = Console(file=stream, width=60, no_color=True)
    session = QueueInputSession(console=console, queue=PromptQueue())
    session._running = True
    session._start_reader = lambda: True  # type: ignore[method-assign]
    session._stop_reader = lambda: None  # type: ignore[method-assign]
    seen: list[tuple[object, ...]] = []

    class FakeViewer:
        def __init__(self, viewer_console, messages, reader, stop=None) -> None:
            seen.append(tuple(messages))

        def run(self) -> None:
            # The agent keeps running while the view owns the screen: its
            # output is held and must not reach the alternate screen.
            session.console.print("during browse")
            assert "during browse" not in stream.getvalue()

    monkeypatch.setattr(queue_dock, "HistoryViewer", FakeViewer)
    monkeypatch.setattr(
        queue_dock, "KeyReader", lambda: contextlib.nullcontext(None)
    )
    message = SimpleNamespace(role="user", content="hello")
    session.history = lambda: [message]

    async def scenario() -> None:
        session.handle_key("pgup")
        assert session._browse_task is not None
        await session._browse_task

    try:
        asyncio.run(scenario())
        assert seen == [(message,)]
        assert "during browse" in stream.getvalue()
        assert session.console.file is stream
    finally:
        session._running = False
        session.dock.stop()


def test_long_draft_shows_a_scrollbar_on_the_right() -> None:
    draft = " ".join(f"word{index}" for index in range(80))
    output = _render(
        QueueUIState(draft=draft, caret=len(draft), view_top=3),
        PromptQueue(),
    )
    assert "█" in output
    assert "│" in output


def test_large_queue_paste_becomes_attachment_and_expands_on_enter(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(prompt_attachment, "paste_directory", lambda: tmp_path)
    queue = PromptQueue()
    big = "y" * prompt_attachment.PASTE_ATTACHMENT_CHARS
    state = reduce_queue_key(QueueUIState(), queue, PasteEvent(big), width=80)
    assert state.attachments
    item = state.attachments[0]
    assert state.draft == item.token
    assert (tmp_path / item.name).read_text(encoding="utf-8") == big
    rendered = _render(state, queue)
    assert item.name in rendered
    assert "📎" in rendered
    state = reduce_queue_key(state, queue, "enter", width=80)
    assert [prompt.text for prompt in queue.snapshot()] == [big]
    assert state.draft == ""


def test_pgup_opens_history_during_a_turn() -> None:
    # Terminals that never deliver wheel reports still need a way in.
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    started: list[bool] = []

    async def fake_browse() -> None:
        started.append(True)

    session._browse_history = fake_browse  # type: ignore[method-assign]
    session.history = lambda: [SimpleNamespace(role="user", content="hello")]

    async def scenario() -> None:
        session.handle_key("pgup")
        assert session._browse_task is not None
        await session._browse_task

    try:
        asyncio.run(scenario())
        assert started == [True]
    finally:
        session._running = False


def test_wheel_down_does_not_open_history() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    session.history = lambda: [SimpleNamespace(role="user", content="hello")]

    async def scenario() -> None:
        session._handle_mouse(MouseEvent("wheel", 5, 5, wheel=-1))

    try:
        asyncio.run(scenario())
        assert session._browse_task is None
    finally:
        session._running = False


def test_wheel_hands_scrolling_to_the_terminal_and_a_key_retakes_it() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    released: list[bool] = []
    grabbed: list[bool] = []
    session._reader = SimpleNamespace(  # type: ignore[assignment]
        release_mouse=lambda: released.append(True) or True,
        grab_mouse=lambda: grabbed.append(True),
    )
    session.history = lambda: [SimpleNamespace(role="user", content="hello")]

    async def scenario() -> None:
        session._handle_mouse(MouseEvent("wheel", 5, 5, wheel=1))
        # The terminal scrolls its own saved lines: the chat is untouched and
        # no second view is opened.
        assert session._browse_task is None
        assert session._mouse_released
        session.handle_key("a")
        assert not session._mouse_released

    try:
        asyncio.run(scenario())
        assert released == [True]
        assert grabbed == [True]
    finally:
        session._running = False


def test_esc_clears_a_queued_draft_before_cancelling_the_turn() -> None:
    """During a running turn, Esc used to cancel the turn immediately, so a
    queued draft could never be cleared with Esc. Now Esc clears the draft
    first (mirroring the idle prompt); a second Esc on the empty draft
    stops the turn."""
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True

    class _LiveTask:
        def done(self) -> bool:
            return False

    session._turn_task = _LiveTask()  # type: ignore[assignment]
    assert session.turn_running
    cancelled: list[bool] = []
    session._cancel_turn = lambda: cancelled.append(True)  # type: ignore[method-assign]
    session._refresh = lambda: None  # type: ignore[method-assign]
    session.state.draft = "a queued draft to discard"
    session.state.caret = len(session.state.draft)

    session.handle_key("esc")
    assert session.state.draft == ""
    assert session.state.caret == 0
    assert cancelled == []

    session.handle_key("esc")
    assert cancelled == [True]
    session._running = False


def test_queue_dock_height_is_stable_under_scrolling() -> None:
    """Regression (mirrors the idle prompt): the dock's earlier/later hint
    rows toggled with scroll position, resizing the block and shifting rows
    under a stationary mouse. Rendered height must not depend on caret."""
    draft = " ".join(f"word{index}" for index in range(200))

    def height(state: QueueUIState) -> int:
        return len(_render(state, PromptQueue()).splitlines())

    heights = {
        height(QueueUIState(draft=draft, caret=caret))
        for caret in (0, len(draft) // 3, len(draft) // 2, len(draft))
    }
    assert len(heights) == 1


def test_framed_wheel_scrolls_even_when_the_dock_never_started(monkeypatch) -> None:
    """Regression: QueueDock.height returned 0 when the dock held no frame
    reference (started before the frame existed, or never started), so the
    framed wheel claim range was empty and every wheel event fell through
    to the frame — which swallowed it. Wheel-up in queue mode appeared
    completely stuck. Geometry must come from the live frame."""

    class _Frame:
        active = True
        bottom_top = 10
        bottom_rows = 13

        def handle_mouse(self, event):
            raise AssertionError("frame must not see wheel over the dock")

        def take_exit_request(self):
            return False

        def clear_selection(self):
            pass

        def set_selection(self, *args):
            pass

    monkeypatch.setattr(queue_dock, "get_frame", lambda: _Frame())
    session = QueueInputSession(
        console=Console(file=StringIO(), width=80, height=24, force_terminal=True),
        queue=PromptQueue(),
    )
    session._running = True
    session._refresh = lambda: None  # type: ignore[method-assign]
    draft = " ".join(f"word{index}" for index in range(200))
    session.state.draft = draft
    session.state.caret = len(draft)
    assert session.dock._frame is None  # the trap: dock never adopted a frame

    session.handle_key(MouseEvent("wheel", 5, 15, wheel=1))
    assert session.state.caret == len(draft)
    assert session.state.view_top is not None
    assert session.state.view_top < len(draft)
    session._running = False


def test_wheel_over_the_draft_never_releases_to_the_terminal() -> None:
    """Wheel over the dock block belongs to the dock: over a short draft it
    must not hand the wheel to the terminal's scrollback (which scrolls the
    chat behind the prompt), and over a wrapped draft it scrolls the draft."""
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    released: list[bool] = []
    session._reader = SimpleNamespace(  # type: ignore[assignment]
        release_mouse=lambda: released.append(True) or True,
        grab_mouse=lambda: None,
    )
    session.dock.live = SimpleNamespace(  # type: ignore[assignment]
        _live_render=SimpleNamespace(_shape=(60, 4)),
        update=lambda *_args, **_kwargs: None,
    )

    async def scenario() -> None:
        # Short draft: wheel over the dock is swallowed, nothing released.
        session.state.draft = "short"
        session.state.caret = len("short")
        session._handle_mouse(MouseEvent("wheel", 5, 3, wheel=1, cursor_row=4))
        assert not session._mouse_released
        assert released == []
        # Wrapped draft: wheel-up scrolls the view and keeps the caret.
        draft = " ".join(f"word{index}" for index in range(200))
        session.state.draft = draft
        session.state.caret = len(draft)
        session._handle_mouse(MouseEvent("wheel", 5, 3, wheel=1, cursor_row=4))
        assert session.state.caret == len(draft)
        assert session.state.view_top is not None
        assert not session._mouse_released
        assert released == []

    try:
        asyncio.run(scenario())
    finally:
        session._running = False


def test_wheel_up_without_a_releasable_reader_does_not_open_a_view() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    released: list[bool] = []
    session._reader = SimpleNamespace(  # type: ignore[assignment]
        release_mouse=lambda: released.append(True) or False,
    )
    session.history = lambda: [SimpleNamespace(role="user", content="hello")]

    async def scenario() -> None:
        session._handle_mouse(MouseEvent("wheel", 5, 5, wheel=1))
        # A wheel must never open the in-app view; PgUp is the key for that.
        assert session._browse_task is None
        assert not session._mouse_released

    try:
        asyncio.run(scenario())
        assert released == [True]
    finally:
        session._running = False


def test_wheel_up_on_a_resumed_window_opens_the_history_view() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    session.history_partial = True
    released: list[bool] = []
    session._reader = SimpleNamespace(  # type: ignore[assignment]
        release_mouse=lambda: released.append(True) or True,
    )
    session.history = lambda: [SimpleNamespace(role="user", content="hello")]

    async def scenario() -> None:
        session._handle_mouse(MouseEvent("wheel", 5, 5, wheel=1))
        # The terminal never printed the older turns, so the lazy view loads
        # them instead of handing the wheel back.
        assert session._browse_task is not None
        session._browse_task.cancel()

    try:
        asyncio.run(scenario())
        assert released == []
    finally:
        session._running = False


def test_clicking_the_draft_places_the_caret() -> None:
    session = QueueInputSession(
        console=Console(file=StringIO(), width=60, no_color=True),
        queue=PromptQueue(),
    )
    session._running = True
    session.state.draft = "hello world"
    session.state.caret = 11
    session.dock.live = SimpleNamespace(
        _live_render=SimpleNamespace(_shape=(60, 5)),
        update=lambda *_args, **_kwargs: None,
    )
    try:
        # Bordered fixed-height block (5 painted rows: top border, earlier
        # hint, input row, later hint, bottom border) ending at row 5
        # starts at row 1; screen row 3 is the input row, and column 22
        # (minus border+padding) lands the caret after "hel".
        session._handle_mouse(MouseEvent("press", 22, 3, 0, 0, cursor_row=5))
        assert session.state.caret == 3
    finally:
        session._running = False

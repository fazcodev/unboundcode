"""Regression tests for the always-on terminal frame audit fixes."""

from __future__ import annotations

import io

from rich.console import Console
from rich.text import Text

from unboundcode.agent import terminal_frame
from unboundcode.agent.terminal_frame import (
    CaptureOutput,
    TerminalFrame,
    ansi_to_text,
    bottom_button_span,
    captured_lines,
    drag_scroll_step,
    ensure_frame,
    exit_button_visible,
    hits_bottom_button,
    hits_exit,
)
from unboundcode.agent.terminal_keys import MouseEvent


def _frame(console: Console) -> TerminalFrame:
    return TerminalFrame(console, bottom=lambda: Text("PROMPT"))


def test_short_terminal_never_crops_the_bottom_block() -> None:
    """Regression: on a short terminal the painted rows were cropped to the
    terminal height, cutting the bottom of the prompt box off-screen while
    bottom_top/bottom_rows still described the full block — prompt clicks
    then mapped to wrong rows (or nowhere) at maximum box size. The chat
    must shrink instead; the whole bottom block always fits on screen."""
    stream = io.StringIO()
    console = Console(file=stream, width=40, height=8, force_terminal=True)
    from rich.console import Group

    frame = TerminalFrame(
        console,
        bottom=lambda: Group(*[Text(f"prompt {i}") for i in range(6)]),
    )
    frame._stream = stream
    frame._active = True
    frame._lines = [Text(f"line {index:03d}") for index in range(60)]
    frame.repaint()

    # Header + chat + bottom(6) + hint must fit the 8-row terminal.
    assert frame.bottom_top + frame.bottom_rows + 1 <= 8
    painted = stream.getvalue()
    assert "prompt 5" in painted  # last prompt row is on screen


def test_wheel_over_the_bottom_block_never_scrolls_the_chat() -> None:
    """Regression: frame.handle_mouse scrolled the chat for wheel events at
    any row, so events routed here from the prompt/dock area (expanded
    queue, hold mode, hint rows) moved the transcript behind the prompt.
    Wheel over the bottom block must be swallowed; over the chat it scrolls."""
    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = _frame(console)
    frame._stream = stream
    frame._active = True
    frame._lines = [Text(f"line {index:03d}") for index in range(60)]
    frame._pinned = False
    frame._top = 10
    frame.repaint()
    bottom_top = frame.bottom_top  # 0-based first bottom-block row
    assert bottom_top > 0

    # Wheel-up over the bottom block: consumed, chat does not move.
    assert frame.handle_mouse(MouseEvent("wheel", 5, bottom_top + 1, wheel=1)) is True
    assert frame.top == 10
    # Wheel-down over the very last screen row: same.
    assert frame.handle_mouse(MouseEvent("wheel", 5, 10, wheel=-1)) is True
    assert frame.top == 10
    # Wheel over the chat itself still scrolls.
    assert frame.handle_mouse(MouseEvent("wheel", 5, 3, wheel=1)) is True
    assert frame.top == 9


def test_ansi_to_text_preserves_styles() -> None:
    row = ansi_to_text("\x1b[1;31mRED\x1b[0m plain")
    assert row.plain == "RED plain"
    styles = [str(span.style) for span in row._spans]
    assert "bold red" in styles


def test_ansi_to_text_truecolor_and_background() -> None:
    row = ansi_to_text("\x1b[38;2;10;20;30mRGB\x1b[48;5;99mBG")
    styles = [str(span.style) for span in row._spans]
    assert "rgb(10,20,30)" in styles
    assert "rgb(10,20,30) on color(99)" in styles


def test_ansi_to_text_drops_non_sgr_sequences() -> None:
    row = ansi_to_text("\x1b[2J\x1b[H\x1b[?25lhi\x1b[1;1H!")
    assert row.plain == "hi!"


def test_captured_lines_cr_overwrite_keeps_last() -> None:
    rows = captured_lines("old progress\rnew value\nsecond\r\nthird")
    assert [row.plain for row in rows] == ["new value", "second", "third"]


def test_capture_output_holds_partial_line_and_split_escape() -> None:
    got: list[Text] = []
    capture = CaptureOutput(io.StringIO(), got.extend)
    capture.write("\x1b[3")
    capture.write("2mGreen\n")
    capture.write("partial")
    capture.flush()
    assert [row.plain for row in got] == ["Green", "partial"]
    assert str(got[0]._spans[0].style) == "green"


def test_exit_button_hidden_on_narrow_terminal() -> None:
    assert not exit_button_visible(12)
    assert not hits_exit(12, 1, width=12, height=10)
    assert exit_button_visible(80)
    assert hits_exit(80, 1, width=80, height=10)


def test_take_exit_request_is_one_shot() -> None:
    console = Console(file=io.StringIO(), width=40, height=10)
    frame = _frame(console)
    assert not frame.take_exit_request()
    frame.exit_requested = True
    assert frame.take_exit_request()
    assert not frame.take_exit_request()


def test_ensure_frame_resumes_suspended_instead_of_replacing(
    monkeypatch,
) -> None:
    console = Console(file=io.StringIO(), width=40, height=10)
    existing = _frame(console)
    existing._suspended = True
    resumed: list[bool] = []
    monkeypatch.setattr(
        existing, "resume", lambda: resumed.append(True) or setattr(existing, "_active", True)
    )
    monkeypatch.setattr(terminal_frame, "_frame", existing)
    try:
        result = ensure_frame(console)
    finally:
        monkeypatch.setattr(terminal_frame, "_frame", None)
    assert result is existing
    assert resumed == [True]


def test_repaint_truncates_body_so_scrollbar_survives() -> None:
    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = _frame(console)
    frame._stream = stream
    frame._active = True
    frame._lines = [Text("x" * 40, style="bold red")]
    frame.repaint()
    out = stream.getvalue()
    assert "█" in out or "│" in out
    # height 10 - header - hint - one bottom row = 7 chat rows.
    assert frame.bottom_top == 8
    assert frame.bottom_rows == 1


def test_repaint_draws_header_hint_and_keeps_the_body_column() -> None:
    """The bar is an extra cell: it must not cut the panel's right border."""

    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = TerminalFrame(console, bottom=lambda: Text("PROMPT"))
    frame._stream = stream
    frame._active = True
    frame._lines = [Text("A" * 39)]
    frame.repaint()

    out = stream.getvalue()
    assert "UnboundCode" in out
    assert "✕ Exit" in out
    assert "Wheel/PgUp" in out
    # All 39 body cells survive; the scrollbar is the 40th.
    assert "A" * 39 in out


def test_frame_selection_highlights_cells_and_copies_them() -> None:
    """Selection is drawn in the row model, not as a console attribute."""

    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = _frame(console)
    frame._stream = stream
    frame._active = True
    frame._lines = [Text("hello world")]
    frame.repaint()

    frame.set_selection((1, 2), (5, 2))
    row = frame._visible_rows[1]
    assert row.plain.startswith("hello world")
    assert any(str(span.style) == "reverse" for span in row._spans)
    assert frame.selection_text((1, 2), (5, 2)) == "hello"

    frame.clear_selection()
    assert not any(
        str(span.style) == "reverse" for span in frame._visible_rows[1]._spans
    )


def test_drag_scroll_step_grows_past_the_edges() -> None:
    # Chat body: screen rows 2..8 (7 rows).
    assert drag_scroll_step(5, chat_top_row=2, chat_bottom_row=8, rows=7) == 0
    assert drag_scroll_step(2, chat_top_row=2, chat_bottom_row=8, rows=7) == 0
    assert drag_scroll_step(8, chat_top_row=2, chat_bottom_row=8, rows=7) == 0
    assert drag_scroll_step(1, chat_top_row=2, chat_bottom_row=8, rows=7) == -1
    assert drag_scroll_step(9, chat_top_row=2, chat_bottom_row=8, rows=7) == 1
    # Far past the edge the step grows, capped at a page.
    assert drag_scroll_step(20, chat_top_row=2, chat_bottom_row=8, rows=7) == 6
    assert drag_scroll_step(0, chat_top_row=2, chat_bottom_row=8, rows=0) == 0


def _long_frame(lines: int = 60) -> tuple[TerminalFrame, io.StringIO]:
    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = _frame(console)
    frame._stream = stream
    frame._active = True
    frame._lines = [Text(f"line {index:03d}") for index in range(lines)]
    frame._pinned = False
    frame._top = 0
    frame.repaint()
    return frame, stream


def test_drag_past_the_bottom_edge_scrolls_the_chat() -> None:
    """Holding the drag below the chat scrolls down; the selection's
    current point follows the viewport so the highlight keeps growing."""
    frame, _stream = _long_frame()
    rows = frame._chat_rows_locked()
    assert frame.top == 0

    # Drag from the first chat row down past the bottom edge (row rows+1).
    frame.set_selection((1, 2), (5, rows + 3))
    assert frame.top > 0
    anchor, current = frame._selection or ((0, 0), (0, 0))
    # Content coordinates: anchor is line 0; the endpoint extended into
    # the newly revealed lines as the viewport scrolled.
    assert anchor == (1, 0)
    assert current[1] >= frame.top
    frame.clear_selection()
    assert frame._drag_scroll_timer is None


def test_drag_past_the_top_edge_scrolls_the_chat_up() -> None:
    frame, _stream = _long_frame()
    frame._top = 30
    frame.repaint()
    rows = frame._chat_rows_locked()

    frame.set_selection((1, rows + 1), (5, 1))
    assert frame.top < 30
    anchor, _current = frame._selection or ((0, 0), (0, 0))
    # Anchor converted against the pre-scroll viewport: content line 30+rows-1.
    assert anchor == (1, 30 + rows - 1)
    frame.clear_selection()


def test_held_drag_keeps_scrolling_without_new_motion() -> None:
    """The timer re-applies the step while the pointer is held at the edge,
    so the selection extends even when no further drag events arrive."""
    import time

    frame, _stream = _long_frame()
    rows = frame._chat_rows_locked()
    frame.set_selection((1, 2), (5, rows + 2))
    first_top = frame.top
    assert first_top > 0

    deadline = time.monotonic() + 2.0
    while frame.top == first_top and time.monotonic() < deadline:
        time.sleep(0.01)
    assert frame.top > first_top
    frame.clear_selection()
    stopped_top = frame.top
    time.sleep(0.15)
    assert frame.top == stopped_top


def test_start_paints_and_does_not_deadlock(monkeypatch) -> None:
    """The first frame paints on the same thread start() holds the lock on."""

    import threading

    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = TerminalFrame(console, bottom=lambda: Text("PROMPT"))
    monkeypatch.setattr(terminal_frame, "_isatty", lambda _stream: True)
    # A real VT terminal reports legacy_windows False; the test console is
    # built on Windows and would otherwise refuse to start the frame.
    monkeypatch.setattr(console, "legacy_windows", False)
    monkeypatch.setattr(
        console, "set_alt_screen", lambda _flag: True, raising=False
    )
    monkeypatch.setattr(console, "clear", lambda: None, raising=False)
    monkeypatch.setattr(console, "show_cursor", lambda _flag: None, raising=False)

    result: list[bool] = []
    worker = threading.Thread(target=lambda: result.append(frame.start()))
    worker.start()
    worker.join(5)
    try:
        assert not worker.is_alive(), "start() deadlocked on its own lock"
        assert result == [True]
        assert frame.active
        assert "UnboundCode" in stream.getvalue()
    finally:
        frame.close()


def test_resize_reseeds_from_the_seed_snapshot_only() -> None:
    """A resize must not draw turns twice: captures hold the later turns."""

    old = __import__("types").SimpleNamespace(role="user", content="old turn")
    new = __import__("types").SimpleNamespace(role="user", content="new turn")
    console = Console(file=io.StringIO(), width=40, height=12)
    frame = TerminalFrame(
        console, bottom=lambda: Text("PROMPT"), history=lambda: [old]
    )
    frame._seed_history()
    assert frame._seed_messages == [old]
    # The live history now has a turn that was printed into the capture.
    frame._history = lambda: [old, new]
    frame._lines.append(Text("You: new turn"))
    frame._reseed_locked(40, 12)

    text = "\n".join(row.plain for row in frame._lines)
    assert text.count("new turn") == 1
    assert "old turn" in text


def test_bottom_button_appears_when_scrolled_up_and_returns_to_newest() -> None:
    """The floating ↓ Bottom button is a click target while scrolled up."""

    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    frame = _frame(console)
    frame._stream = stream
    frame._active = True
    frame._lines = [Text(f"line {index}") for index in range(40)]
    frame._top = 0
    frame._pinned = False
    frame.repaint()
    out = stream.getvalue()
    assert "↓ Bottom" in out

    real_width, _ = frame._real_size()
    first, last = bottom_button_span(real_width)
    assert 0 < first < last == real_width - 1  # the bar keeps the last column
    rows = frame._chat_rows_locked()
    total = len(frame._lines)
    assert hits_bottom_button(
        first, rows + 1, width=real_width, rows=rows, top=0, total=total
    )
    assert not hits_bottom_button(
        first, rows + 1, width=real_width, rows=rows, top=total - rows, total=total
    )

    press = MouseEvent("press", first, rows + 1, button=0)
    assert frame.handle_mouse(press)
    assert frame.pinned

    stream.seek(0)
    stream.truncate(0)
    frame.repaint()
    assert "↓ Bottom" not in stream.getvalue()


def test_suspend_keeps_alt_screen_and_resume_clears_transient(monkeypatch) -> None:
    """Transient prompts draw on the frame screen and leave no residue."""

    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    monkeypatch.setattr(terminal_frame, "_isatty", lambda _stream: True)
    monkeypatch.setattr(console, "legacy_windows", False)
    alt: list[bool] = []
    monkeypatch.setattr(
        console,
        "set_alt_screen",
        lambda flag: alt.append(flag) or True,
        raising=False,
    )
    monkeypatch.setattr(console, "show_cursor", lambda _flag: None, raising=False)
    monkeypatch.setattr(
        console,
        "clear",
        lambda: stream.write("<CLEAR>"),
        raising=False,
    )
    frame = TerminalFrame(console, bottom=lambda: Text("PROMPT"))
    assert frame.start()
    try:
        assert alt == [True]
        stream.seek(0)
        stream.truncate(0)
        frame.suspend()
        assert frame.suspended and not frame.active
        # A prompt must not leave the alternate screen: the normal screen
        # (and the terminal history behind it) must stay untouched.
        assert alt == [True]
        assert console.file is stream
        assert "<CLEAR>" in stream.getvalue()
        console.print("Permission Request")
        assert "Permission Request" in stream.getvalue()
        assert all("Permission Request" not in row.plain for row in frame._lines)

        stream.seek(0)
        stream.truncate(0)
        frame.resume()
        assert frame.active and not frame.suspended
        assert alt == [True]
        assert console.file is not stream
        assert "<CLEAR>" in stream.getvalue()
        assert "PROMPT" in stream.getvalue()
    finally:
        frame.close()
    assert alt == [True, False]


def test_close_while_suspended_leaves_the_alt_screen(monkeypatch) -> None:
    stream = io.StringIO()
    console = Console(file=stream, width=40, height=10, force_terminal=True)
    monkeypatch.setattr(terminal_frame, "_isatty", lambda _stream: True)
    monkeypatch.setattr(console, "legacy_windows", False)
    alt: list[bool] = []
    monkeypatch.setattr(
        console,
        "set_alt_screen",
        lambda flag: alt.append(flag) or True,
        raising=False,
    )
    monkeypatch.setattr(console, "show_cursor", lambda _flag: None, raising=False)
    monkeypatch.setattr(console, "clear", lambda: None, raising=False)
    frame = TerminalFrame(console, bottom=lambda: Text("PROMPT"))
    assert frame.start()
    frame.suspend()
    assert alt == [True]
    frame.close()
    assert alt == [True, False]
    assert not frame.active and not frame.suspended


def test_resize_key_reported_once(monkeypatch) -> None:
    import shutil

    from unboundcode.agent.terminal_keys import KeyReader

    reader = KeyReader()
    sizes = iter([(80, 24), (80, 24), (100, 30), (100, 30)])

    def fake(_fallback=None):  # noqa: ANN001 - test double
        cols, lines = next(sizes)
        return type("Size", (), {"columns": cols, "lines": lines})()

    monkeypatch.setattr(shutil, "get_terminal_size", fake)
    assert reader._poll_resize() is False  # baseline
    assert reader._poll_resize() is False  # unchanged
    assert reader._poll_resize() is True  # changed
    assert reader._poll_resize() is False  # reported once

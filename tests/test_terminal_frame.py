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
    ensure_frame,
    exit_button_visible,
    hits_bottom_button,
    hits_exit,
)
from unboundcode.agent.terminal_keys import MouseEvent


def _frame(console: Console) -> TerminalFrame:
    return TerminalFrame(console, bottom=lambda: Text("PROMPT"))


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

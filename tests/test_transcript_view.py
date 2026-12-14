"""The history scroll view: rich rows, scrolling math, and jump-to-bottom."""

from __future__ import annotations

import time
from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from unboundcode.agent.terminal_keys import MouseEvent
from unboundcode.agent.transcript_view import (
    BUTTON,
    BUTTON_WIDTH,
    HistoryViewer,
    Transcript,
    clamp_top,
    has_conversation,
    hits_button,
    initial_top,
    max_top,
    next_top,
    reaches_bottom,
    render_pager,
    selected_text,
    transcript_lines,
)


def _message(role: str, content: str | None) -> SimpleNamespace:
    return SimpleNamespace(role=role, content=content)


def test_transcript_lines_keeps_only_conversation_turns() -> None:
    rows = transcript_lines(
        [
            _message("system", "SYSTEM PROMPT"),
            _message("user", "run the tests"),
            _message("tool", "TOOL OUTPUT"),
            _message("assistant", None),
            _message("assistant", "Done."),
        ],
        80,
    )

    text = "\n".join(row.plain for row in rows)
    assert "SYSTEM PROMPT" not in text
    assert "TOOL OUTPUT" not in text
    assert "You" in text
    assert "run the tests" in text
    assert "Done." in text


def test_transcript_lines_wraps_to_the_terminal_width() -> None:
    rows = transcript_lines([_message("assistant", "word " * 40)], 30)

    assert all(len(row.plain) <= 30 for row in rows)


def test_transcript_lines_keeps_the_tail_when_capped() -> None:
    rows = transcript_lines(
        [_message("user", f"line {index}") for index in range(50)],
        80,
        limit=6,
    )

    text = "\n".join(row.plain for row in rows)
    assert len(rows) <= 6
    assert "line 49" in text
    assert "line 0" not in text


def test_transcript_lines_keeps_the_chat_rendering() -> None:
    rows = transcript_lines(
        [_message("user", "run the tests"), _message("assistant", "**Done.**")],
        60,
    )
    text = "\n".join(row.plain for row in rows)

    # The assistant turn keeps its markdown panel instead of being flattened to
    # plain text, which is what made the pager look like a bare dump.
    assert "UnboundCode" in text
    assert "╭" in text and "╰" in text
    assert "You: run the tests" in text
    # Markdown emphasis survives as styles on the rendered row.
    assert any(row.spans for row in rows)


def test_transcript_lines_reuses_the_wrapped_rows_for_the_same_width() -> None:
    messages = [_message("user", "hello")]

    assert transcript_lines(messages, 80) is transcript_lines(messages, 80)
    # A different width must re-wrap rather than reuse the narrow rows.
    assert transcript_lines(messages, 40) is not transcript_lines(messages, 80)


def test_has_conversation_ignores_system_and_empty_turns() -> None:
    assert not has_conversation([])
    assert not has_conversation([_message("system", "prompt")])
    assert not has_conversation([_message("assistant", "   ")])
    assert has_conversation([_message("user", "hi")])


def test_scroll_math_clamps_to_the_first_and_last_screen() -> None:
    assert max_top(100, 20) == 81
    assert max_top(3, 20) == 0
    assert clamp_top(-5, 100, 20) == 0
    assert clamp_top(500, 100, 20) == 81


def test_view_opens_at_the_newest_line() -> None:
    # The view continues exactly where the live chat stopped: no jump away
    # from the message the reader was looking at.
    assert max_top(100, 20) == 81
    assert initial_top(100, 20) == 81
    assert initial_top(5, 20) == 0


def test_next_top_pages_and_follows_to_the_newest_line() -> None:
    assert next_top("pgup", 50, total=100, height=20)[0] < 50
    # Paging down to the last screen closes the view: the chat itself is the
    # bottom of the history.
    top, close = next_top("pgdn", max_top(100, 20) - 1, total=100, height=20)
    assert top == max_top(100, 20)
    assert close
    # There is no quit key: q is just a character, and the status row offers
    # the ↓ Bottom button instead.
    assert next_top("q", 10, total=100, height=20) == (10, False)
    assert reaches_bottom(max_top(100, 20), total=100, height=20)


def test_pager_shows_the_jump_button_only_when_scrolled_up() -> None:
    lines = transcript_lines([_message("assistant", "hello " * 100)], 60)

    scrolled = StringIO()
    Console(file=scrolled, width=60, height=10, no_color=True).print(
        render_pager(lines, 0, width=60, height=10)
    )
    assert BUTTON in scrolled.getvalue()
    assert "lines above" in scrolled.getvalue()

    bottom = StringIO()
    Console(file=bottom, width=60, height=10, no_color=True).print(
        render_pager(lines, max_top(len(lines), 10), width=60, height=10)
    )
    assert BUTTON not in bottom.getvalue()


def test_viewer_browses_the_alternate_screen_and_exits_on_escape() -> None:
    class FakeReader:
        def __init__(self) -> None:
            self.keys = ["up", "esc"]

        def read(self, timeout: float = 0.05) -> str | None:
            return self.keys.pop(0) if self.keys else None

    stream = StringIO()
    console = Console(
        file=stream,
        width=60,
        height=10,
        force_terminal=True,
        no_color=True,
        legacy_windows=False,
    )

    HistoryViewer(
        console, [_message("assistant", "hello " * 100)], FakeReader()
    ).run()

    out = stream.getvalue()
    # The alt screen is entered and restored, so the chat's scrollback is not
    # touched and the rich chat comes back untouched.
    assert "\x1b[?1049h" in out
    assert "\x1b[?1049l" in out


def test_wheel_down_at_the_newest_line_returns_to_the_chat() -> None:
    """The view opens at the tail; a wheel down there closes it at once."""

    class FakeReader:
        def __init__(self) -> None:
            self.reads = 0

        def read(self, timeout: float = 0.05) -> object:
            self.reads += 1
            if self.reads > 5:
                raise AssertionError("the wheel down did not close the view")
            return (
                MouseEvent("wheel", 10, 5, wheel=-1) if self.reads == 1 else None
            )

    stream = StringIO()
    console = Console(
        file=stream,
        width=60,
        height=10,
        force_terminal=True,
        no_color=True,
        legacy_windows=False,
    )

    HistoryViewer(
        console, [_message("assistant", "hello " * 100)], FakeReader()
    ).run()

    out = stream.getvalue()
    assert "\x1b[?1049l" in out
    # The first frame shows the newest line, and says how to leave.
    assert "Newest message" in out
    assert "Esc to return" in out


def test_clicking_the_bottom_button_returns_to_the_chat() -> None:
    """Scrolling up then clicking ↓ Bottom ends the view without a key press."""

    class FakeReader:
        def __init__(self) -> None:
            self.keys = [
                # Scroll up so the button appears.
                MouseEvent("wheel", 10, 5, wheel=1),
                MouseEvent("press", 60, 10, 0, 0, cursor_row=10),
            ]
            self.reads = 0

        def read(self, timeout: float = 0.05) -> object:
            self.reads += 1
            if self.reads > 10:
                raise AssertionError("the button click was not handled")
            # Give the coalesced painter time to show the scrolled frame.
            time.sleep(0.04)
            return self.keys.pop(0) if self.keys else None

    stream = StringIO()
    console = Console(
        file=stream,
        width=60,
        height=10,
        force_terminal=True,
        no_color=True,
        legacy_windows=False,
    )

    HistoryViewer(
        console, [_message("assistant", "hello " * 100)], FakeReader()
    ).run()

    # It scrolled up (so the button is painted), then returned to the chat
    # from the click instead of waiting for another key.
    assert BUTTON in stream.getvalue()
    assert "\x1b[?1049l" in stream.getvalue()


def test_a_one_line_scroll_rewrites_one_row() -> None:
    """The wheel frame scrolls the body and writes only the new row."""

    class FakeReader:
        def __init__(self) -> None:
            self.keys: list[object] = [
                MouseEvent("wheel", 10, 5, wheel=1),
                None,
                "esc",
            ]

        def read(self, timeout: float = 0.05) -> object:
            if not self.keys:
                return None
            key = self.keys.pop(0)
            if key is None:
                time.sleep(0.03)
            return key

    stream = StringIO()
    console = Console(
        file=stream,
        width=60,
        height=10,
        force_terminal=True,
        no_color=True,
        legacy_windows=False,
    )

    HistoryViewer(
        console, [_message("assistant", "hello " * 100)], FakeReader()
    ).run()

    out = stream.getvalue()
    # The body scrolled inside a scroll region, so the status row stayed put.
    assert "\x1b[1;9r" in out
    # Row 2 was painted once, with the first screen; the scroll wrote only
    # the row that entered the view instead of all nine body rows.
    assert out.count("\x1b[2;1H") == 1


def test_transcript_extends_upward_only_when_needed() -> None:
    messages = [_message("user", f"line {index}") for index in range(30)]
    console = Console(file=StringIO(), width=80, no_color=True)
    transcript = Transcript(messages, 80, console, target=6, chunk=6)

    assert transcript.has_older
    assert "line 29" in "\n".join(row.plain for row in transcript.rows)
    before = len(transcript.rows)

    assert transcript.extend() > 0
    text = "\n".join(row.plain for row in transcript.rows)
    assert len(transcript.rows) > before
    assert "line 24" in text

    while transcript.has_older:
        transcript.extend()
    # Older rows are prepended, so the oldest turn is the first row.
    assert transcript.rows[0].plain.startswith("You: line 0")
    assert not transcript.has_older


def test_selected_text_spans_rows_and_trims_padding() -> None:
    rows = transcript_lines(
        [_message("user", "alpha beta\ngamma delta")], 40
    )

    assert selected_text(rows, (0, 5), (1, 5)) == "alpha beta\ngamma"
    # Reversed drags read in the same direction.
    assert selected_text(rows, (1, 5), (0, 5)) == "alpha beta\ngamma"


def test_selected_text_returns_nothing_for_a_click() -> None:
    rows = transcript_lines([_message("user", "hello")], 40)
    assert selected_text(rows, (0, 2), (0, 2)) == ""


def test_hits_button_matches_only_the_status_row_button() -> None:
    kwargs = {"width": 80, "height": 20, "top": 0, "total": 100}

    assert hits_button(80, 20, **kwargs)
    assert hits_button(80 - BUTTON_WIDTH + 1, 20, **kwargs)
    assert not hits_button(80 - BUTTON_WIDTH, 20, **kwargs)
    assert not hits_button(80, 19, **kwargs)
    # At the bottom there is no button to hit.
    assert not hits_button(80, 20, width=80, height=20, top=81, total=100)

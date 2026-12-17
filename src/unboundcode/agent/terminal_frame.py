"""Always-on full-screen frame for the interactive chat.

The chat takes the alternate screen once, at the first prompt, and keeps it
until the app exits. Everything printed while the frame owns the terminal --
answers, tool lines, command output, notices -- is captured line by line into
the chat area instead of scrolling into the terminal's own scrollback, so
the terminal never shows a scrollbar of its own. The chat area is the
terminal height minus the prompt box and the status rows; it has its own
scrollbar column on the right. The wheel, PgUp/PgDn and Home/End move it;
older turns render only when scrolling near the top. While the reader is
scrolled up, a floating ``↓ Bottom`` button sits at the end of the chat area
and jumps back to the newest line. The prompt box and the status rows
(context gauge, model, queue) stay fixed at the bottom, resize recomputes the
frame, and an exit button plus Ctrl+C terminate the view and the app,
restoring the terminal cleanly on the way out.

The frame is deliberately small: it owns the alternate screen, a bounded
capture buffer fed by a file proxy, the scroll position, and the painter. The
idle prompt and the busy queue dock keep their reducers and renderers; they
hand their renderables to the frame through :meth:`TerminalFrame.set_bottom`
instead of painting with Rich ``Live``.
"""

from __future__ import annotations

import atexit
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import IO, Any

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from unboundcode.agent.terminal_keys import MouseEvent
from unboundcode.agent.terminal_screen import normalize, selection_text
from unboundcode.agent.transcript_view import (
    BUTTON,
    BUTTON_WIDTH,
    Transcript,
    clamp_top,
    max_top,
)

EXIT_LABEL = "✕ Exit"
EXIT_WIDTH = len(EXIT_LABEL) + 2
SCROLLBAR_TRACK = "│"
SCROLLBAR_THUMB = "█"
# The fixed status line under the prompt, like a full-screen chat app's hint
# bar. It never scrolls and it never takes a row from the transcript unless
# the terminal is too short to hold the frame.
HINT_TEXT = " Wheel/PgUp scroll  ·  Enter send  ·  Ctrl+C cancel "
_hint_provider: Callable[[], str] | None = None


def set_hint_provider(provider: Callable[[], str] | None) -> None:
    """Set the persistent status-bar badge source (H4/H6)."""

    global _hint_provider
    _hint_provider = provider


def _hint_with_status() -> str:
    if _hint_provider is None:
        return HINT_TEXT
    try:
        suffix = str(_hint_provider() or "")
    except Exception:  # noqa: BLE001 - a badge must not break the frame
        suffix = ""
    return HINT_TEXT + suffix
# Older turns are laid out in chunks once the reader scrolls near the top.
EXTEND_NEAR_TOP = 40
MAX_CAPTURE_LINES = 20000
MIN_CHAT_ROWS = 1
# Capture writes arrive line by line (one panel is dozens of writes); repaint
# at most this often and trail one final repaint for the last burst.
REPAINT_SECONDS = 0.03
# An animated notice keeps a long command visibly alive instead of looking
# frozen. Rich's dots spinner frames: one cell wide and common in terminals.
NOTICE_SPIN_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
NOTICE_SPIN_SECONDS = 0.12
# Drag-select auto-scroll: while the pointer is held past a chat edge the
# viewport keeps scrolling on this cadence, so a selection can be extended
# past what fits on screen without new motion reports arriving.
DRAG_SCROLL_SECONDS = 0.05
DRAG_SCROLL_EDGE_ROWS = 2

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-]")


def strip_ansi(text: str) -> str:
    """Drop escape sequences so captured lines carry plain text only."""

    return _ANSI.sub("", text)


def plain_lines(text: str) -> list[str]:
    """Split captured output into display lines (no escapes, no CR)."""

    text = strip_ansi(text).replace("\r\n", "\n").replace("\r", "\n")
    return text.split("\n")


# ── ANSI SGR -> styled Text ─────────────────────────────────────────────────
#
# Rich writes styled output to ``console.file`` as ANSI. Capturing that stream
# faithfully means turning the SGR codes back into spans, so answers keep
# their markdown colours and tool cards keep their panels. Non-SGR sequences
# (cursor moves, clears, mode switches) are dropped: the frame paints rows
# itself and never forwards them.

_ESCAPE = re.compile(
    r"\x1b\[(?P<params>[0-9;?]*)(?P<final>[ -/]*[@-~])"
    r"|\x1b\](?P<osc>[^\x07\x1b]*)(?:\x07|\x1b\\)"
    r"|\x1b(?P<single>[@-Z\\-])"
)

_SGR_NAMES = (
    "black", "red", "green", "yellow", "blue", "magenta", "cyan", "white",
)


def _sgr_style(params: list[int], state: dict[str, Any]) -> None:
    """Fold one SGR parameter list into the running style state."""

    index = 0
    while index < len(params):
        code = params[index]
        index += 1
        if code == 0:
            state.clear()
        elif code == 1:
            state["bold"] = True
        elif code == 2:
            state["dim"] = True
        elif code == 3:
            state["italic"] = True
        elif code == 4:
            state["underline"] = True
        elif code == 7:
            state["reverse"] = True
        elif code == 9:
            state["strike"] = True
        elif 30 <= code <= 37:
            state["color"] = _SGR_NAMES[code - 30]
        elif code == 39:
            state.pop("color", None)
        elif 40 <= code <= 47:
            state["bgcolor"] = _SGR_NAMES[code - 40]
        elif code == 49:
            state.pop("bgcolor", None)
        elif 90 <= code <= 97:
            state["color"] = f"bright_{_SGR_NAMES[code - 90]}"
        elif 100 <= code <= 107:
            state["bgcolor"] = f"bright_{_SGR_NAMES[code - 100]}"
        elif code in (38, 48):
            key = "color" if code == 38 else "bgcolor"
            if index < len(params) and params[index] == 5 and index + 1 < len(params):
                state[key] = f"color({params[index + 1]})"
                index += 2
            elif (
                index < len(params)
                and params[index] == 2
                and index + 3 < len(params)
            ):
                red, green, blue = params[index + 1 : index + 4]
                state[key] = f"rgb({red},{green},{blue})"
                index += 4
        elif code == 22:
            state.pop("bold", None)
            state.pop("dim", None)
        elif code == 23:
            state.pop("italic", None)
        elif code == 24:
            state.pop("underline", None)
        elif code == 27:
            state.pop("reverse", None)
        elif code == 29:
            state.pop("strike", None)


def _style_string(state: dict[str, Any]) -> str:
    parts = [
        name
        for name in ("bold", "dim", "italic", "underline", "reverse", "strike")
        if state.get(name)
    ]
    if state.get("color"):
        parts.append(str(state["color"]))
    if state.get("bgcolor"):
        parts.append(f"on {state['bgcolor']}")
    return " ".join(parts)


def ansi_to_text(text: str) -> Text:
    """Turn one captured line (with ANSI) into a styled :class:`Text`."""

    row = Text()
    state: dict[str, Any] = {}
    style = ""
    position = 0
    for match in _ESCAPE.finditer(text):
        if match.start() > position:
            row.append(text[position : match.start()], style=style or None)
        final = match.group("final") or ""
        if final == "m":
            raw = match.group("params") or "0"
            try:
                params = [int(part) if part else 0 for part in raw.split(";")]
            except ValueError:
                params = [0]
            _sgr_style(params, state)
            style = _style_string(state)
        position = match.end()
    if position < len(text):
        row.append(text[position:], style=style or None)
    return row


def captured_lines(text: str) -> list[Text]:
    """Split one captured chunk into styled display lines.

    A bare CR is a progress overwrite: only what follows the last CR on a
    physical line survives, matching what the terminal would have shown.
    """

    text = text.replace("\r\n", "\n")
    rows: list[Text] = []
    for physical in text.split("\n"):
        if "\r" in physical:
            physical = physical.rsplit("\r", 1)[-1]
        rows.append(ansi_to_text(physical))
    return rows


THINKING_COLLAPSED_TAIL = 3


def _thinking_rows(text: str, width: int) -> list[Text]:
    """Wrap reasoning text into styled display rows (blank rows skipped)."""
    import textwrap

    rows: list[Text] = []
    for raw in text.strip("\n").splitlines() or [""]:
        for row in (
            textwrap.wrap(
                raw,
                width=max(20, width - 2),
                break_long_words=True,
                break_on_hyphens=False,
                replace_whitespace=False,
                drop_whitespace=True,
            )
            or [""]
        ):
            if row.strip():
                rows.append(Text(f"  {row}", style="dim italic"))
    return rows


def _thinking_header(count: int, expanded: bool) -> Text:
    header = Text("🧠 thinking", style="bold cyan", no_wrap=True, overflow="ellipsis")
    action = (
        "click or Alt+T to collapse" if expanded else "click or Alt+T to expand"
    )
    header.append(f" · {count:,} chars · {action}", style="dim")
    return header


def scrollbar_cells(
    total: int, visible: int, top: int, rows: int
) -> list[bool]:
    """One boolean per chat row: True where the thumb cell goes."""

    cells = [False] * rows
    if rows <= 0:
        return cells
    if total <= visible or visible <= 0:
        return [True] * rows
    thumb = max(1, round(rows * visible / total))
    span = max(0, total - visible)
    start = round((rows - thumb) * top / span) if span else 0
    start = max(0, min(rows - thumb, start))
    for index in range(start, start + thumb):
        cells[index] = True
    return cells


def chat_height(term_height: int, bottom_rows: int) -> int:
    """Rows left for the chat: header and hint row are fixed too.

    The chat shrinks to fit, but never below ``MIN_CHAT_ROWS`` — and the
    caller must still guarantee header + chat + bottom + hint fit the
    terminal (see ``TerminalFrame.repaint``): cropping the painted rows to
    the terminal height would cut the bottom of the prompt box off-screen
    while ``bottom_top``/``bottom_rows`` still described the full block,
    so clicks on the prompt mapped to the wrong rows (or nowhere).
    """

    return max(MIN_CHAT_ROWS, term_height - max(0, bottom_rows) - 2)


def exit_button_visible(width: int) -> bool:
    """True when the exit button is drawn (narrow terminals have no room)."""

    return width > EXIT_WIDTH + 4


def hits_exit(x: int, y: int, *, width: int, height: int) -> bool:
    """True when a press landed on the exit button in the top-right corner."""

    if width <= 0 or height <= 0 or not exit_button_visible(width):
        return False
    return y == 1 and width - EXIT_WIDTH < x <= width


def hits_scrollbar(x: int, y: int, *, width: int, chat_rows: int) -> bool:
    """True when a press landed in the scrollbar column of the chat area."""

    if width <= 0 or chat_rows <= 0:
        return False
    # The header takes row 1; the chat area starts on row 2.
    return x == width and 2 <= y <= chat_rows + 1


def bottom_button_span(width: int) -> tuple[int, int]:
    """First and last screen column of the floating ``↓ Bottom`` button.

    ``(0, 0)`` means the terminal is too narrow to draw it. The last column
    stays with the scrollbar, so the button sits inside the chat body.
    """

    body = max(0, width - 1)
    if body < BUTTON_WIDTH + 2:
        return 0, 0
    return body - BUTTON_WIDTH + 1, body


def hits_bottom_button(
    x: int, y: int, *, width: int, rows: int, top: int, total: int
) -> bool:
    """True when a press landed on the floating ``↓ Bottom`` button."""

    if rows <= 0 or top >= max_top(total, rows + 1):
        return False
    first, last = bottom_button_span(width)
    if first == 0:
        return False
    # The button sits on the last chat row, below the header.
    return y == rows + 1 and first <= x <= last


def with_bottom_button(row: Text, width: int) -> Text:
    """Draw the floating ``↓ Bottom`` button over the tail of one chat row."""

    first, _last = bottom_button_span(width + 1)
    start = max(0, first - 1)
    pill = Text(f" {BUTTON} ", style="reverse cyan")
    left = row.copy()
    left.truncate(start, overflow="crop")
    left.pad_right(max(0, start - cell_len(left.plain)))
    painted = Text.assemble(left, pill)
    painted.pad_right(max(0, width - cell_len(painted.plain)))
    painted.truncate(width, overflow="crop")
    return painted


def drag_scroll_step(
    y: int, *, chat_top_row: int, chat_bottom_row: int, rows: int
) -> int:
    """Lines to scroll for a drag point at screen row ``y`` (1-based).

    Positive scrolls the chat down (toward newer lines), negative up.
    Inside the chat area the step is 0; past either edge it grows with the
    distance past the edge, capped at a page, so holding the pointer far
    beyond the frame moves faster. ``chat_top_row``/``chat_bottom_row`` are
    the 1-based screen rows bounding the chat body.
    """

    if rows <= 0:
        return 0
    if y < chat_top_row:
        overshoot = chat_top_row - y
    elif y > chat_bottom_row:
        overshoot = y - chat_bottom_row
    else:
        return 0
    magnitude = min(max(1, overshoot), max(1, rows - 1))
    return magnitude if y > chat_bottom_row else -magnitude


def scroll_target(
    key: str, top: int, *, total: int, rows: int
) -> int:
    """New scroll top for a navigation key (wheel handled separately)."""

    page = max(1, rows - 1)
    if key == "home":
        return 0
    if key == "end":
        return max_top(total, rows + 1)
    if key == "pgup":
        return clamp_top(top - page, total, rows + 1)
    if key == "pgdn":
        return clamp_top(top + page, total, rows + 1)
    if key == "up":
        return clamp_top(top - 1, total, rows + 1)
    if key == "down":
        return clamp_top(top + 1, total, rows + 1)
    return top


class CaptureOutput:
    """File proxy that feeds the frame's chat lines instead of the terminal.

    Rich writes through ``console.file``; swapping it for this proxy routes
    every print -- answers, tool cards, notices -- into the capture buffer as
    styled rows (see :func:`ansi_to_text`). A partial line (no trailing
    newline yet) is held raw until the rest arrives, so streamed text still
    lands as whole lines and an escape split across writes parses whole. The
    proxy forwards the rest of the stream protocol (``isatty``,
    ``encoding`` ...) to the real stream.
    """

    def __init__(
        self, stream: IO[str], sink: Callable[[list[Text]], None]
    ) -> None:
        self._stream = stream
        self._sink = sink
        self._pending = ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        if not text:
            return 0
        with self._lock:
            data = self._pending + text
            parts = data.split("\n")
            self._pending = parts.pop()
            lines = captured_lines("\n".join(parts)) if parts else []
        if lines:
            self._sink(lines)
        return len(text)

    def flush(self) -> None:
        with self._lock:
            pending, self._pending = self._pending, ""
        if pending:
            self._sink(captured_lines(pending))

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:  # noqa: BLE001 - optional on non-file streams
            return False

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")

    @property
    def errors(self) -> str:
        return getattr(self._stream, "errors", "replace")

    def __getattr__(self, name: str) -> object:
        return getattr(self._stream, name)


class TerminalFrame:
    """Own the alternate screen, the captured chat, and the fixed bottom.

    ``bottom`` is a callable returning the renderable for the prompt box plus
    status rows (the idle prompt or the busy dock). It is re-asked on every
    repaint, so the bottom always shows current state. ``history`` supplies
    conversation messages for lazy older-turn rendering; ``on_exit`` runs when
    the exit button is clicked (the app then terminates and restores).
    """

    def __init__(
        self,
        console: Console,
        *,
        bottom: Callable[[], Any] | None = None,
        history: Callable[[], Sequence[Any]] | None = None,
        on_exit: Callable[[], None] | None = None,
    ) -> None:
        self.console = console
        self._bottom = bottom
        self._history = history
        self._on_exit = on_exit
        # Reentrant: start() holds it while it seeds and paints the first
        # frame, and repaint()/bottom renderables take it again. A plain Lock
        # here deadlocked the app on the first frame (blank screen, no cursor).
        self._lock = threading.RLock()
        self._active = False
        self._suspended = False
        self._closed = False
        self._stream: IO[str] | None = None
        self._capture: CaptureOutput | None = None
        self._saved_width: int | None = None
        self._width_shrunk = False
        self._pinned_real_width = 0
        self._lines: list[Text] = []
        self._top = 0
        self._pinned = True
        self._transcript: Transcript | None = None
        self._transcript_width = 0
        # Messages the frame seeded from when it started. A resize re-renders
        # this snapshot, never the live history: captured output after the
        # seed already holds the later turns, so re-seeding from the live
        # history would draw every new turn twice.
        self._seed_messages: list[Any] = []
        self._painted: list[str | None] = []
        self._painted_size = (0, 0)
        self._paint_lock = threading.Lock()
        self._bottom_rows = 1
        self._bottom_top = 0
        self._seeded_rows = 0
        self._atexit_registered = False
        self.exit_requested = False
        self._last_paint = 0.0
        self._trailing: threading.Timer | None = None
        # Drag selection in content coordinates ((column, line index) into
        # _lines), drawn into the frame rows itself so it survives a repaint
        # (the console-attribute overlay did not) and can extend past the
        # viewport while edge auto-scroll moves the view under the pointer.
        self._selection: tuple[tuple[int, int], tuple[int, int]] | None = None
        # Edge auto-scroll while a drag is held past the chat: the timer
        # re-applies the step from the last physical pointer row so scrolling
        # continues without motion reports.
        self._drag_scroll_timer: threading.Timer | None = None
        self._drag_scroll_stop: threading.Event | None = None
        self._drag_pointer_y: int | None = None
        self._visible_rows: list[Text] = []
        # Inline thinking segments: id -> [start, end, expanded]. Ranges
        # index into _lines and are adjusted on every mutation (append,
        # trim, reseed) so each continuous reasoning run stays collapsible
        # at its own transcript position.
        self._segments: dict[str, list[Any]] = {}
        self._segment_seq = 0
        # Ephemeral notice rows (command feedback that is not a chat
        # message): painted above the bottom block, cleared on the next
        # keypress instead of becoming permanent transcript lines.
        self._notice_rows: list[Text] = []
        # Rows an animated notice repeats with a leading spinner, and the
        # stop event of the thread that redraws it.
        self._notice_base: list[Text] = []
        self._notice_spin_stop: threading.Event | None = None

    # ── Lifecycle ───────────────────────────────────────────────────────────

    @property
    def active(self) -> bool:
        return self._active

    @property
    def suspended(self) -> bool:
        return self._suspended

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def available(self) -> bool:
        """True while the frame owns (or can resume) the terminal."""

        return not self._closed and (self._active or self._suspended)

    @property
    def output_stream(self) -> IO[str] | None:
        """The real terminal stream, for writes that must bypass capture."""

        return self._stream

    def take_exit_request(self) -> bool:
        """Return and clear the exit-button flag (one-shot per click)."""

        requested = self.exit_requested
        self.exit_requested = False
        return requested

    def start(self) -> bool:
        """Take the alternate screen and start capturing. Idempotent."""

        with self._lock:
            if self._active or self._closed:
                return self._active
            stream = self.console.file
            if not getattr(self.console, "is_terminal", False) or not _isatty(stream):
                return False
            # A forced-terminal console over a StringIO (tests, capture) is
            # not a real screen: the frame must only take a genuine TTY.
            if not _isatty(sys.stdout) and not _isatty(sys.stderr):
                return False
            if self.console.legacy_windows:
                # No VT alternate screen: the normal chat keeps working.
                return False
            self._stream = stream
            self._capture = CaptureOutput(stream, self._append_lines)
            entered = False
            try:
                if not self.console.set_alt_screen(True):
                    self._stream = None
                    self._capture = None
                    return False
                entered = True
                # Cursor and clear must reach the real screen, before the
                # console starts writing into the capture proxy.
                self.console.show_cursor(False)
                self.console.clear()
                self._saved_width = self.console._width
                # Reserve the last column for the frame's own scrollbar.
                # Every print then wraps at the body width, so a panel's
                # right border is never cut by the bar.
                self._pin_width(self._real_size()[0])
                self.console.file = self._capture  # type: ignore[assignment]
            except Exception:  # noqa: BLE001 - a frame must never break chat
                # Undo a partial start: leaving the capture proxy or the
                # alternate screen behind would swallow later chat output.
                try:
                    self.console.file = stream  # type: ignore[assignment]
                    self._unpin_width()
                except Exception:  # noqa: BLE001 - restoring is best-effort
                    pass
                if entered:
                    try:
                        self.console.show_cursor(True)
                        self.console.set_alt_screen(False)
                    except Exception:  # noqa: BLE001 - restoring is best-effort
                        pass
                self._stream = None
                self._capture = None
                return False
            self._active = True
            if not self._atexit_registered:
                atexit.register(self.close)
                self._atexit_registered = True
            self._seed_history()
            self.repaint()
            return True

    def close(self) -> None:
        """Restore the terminal: capture off, cursor back, alt screen left."""

        self._stop_drag_scroll()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.stop_notice_spin()
            was_active = self._active
            was_suspended = self._suspended
            self._active = False
            self._suspended = False
            stream = self._stream
            capture = self._capture
            self._stream = None
            self._capture = None
            trailing, self._trailing = self._trailing, None
        if trailing is not None:
            trailing.cancel()
        if self._atexit_registered:
            try:
                atexit.unregister(self.close)
            except Exception:  # noqa: BLE001 - restoring is best-effort
                pass
            self._atexit_registered = False
        if stream is None:
            return
        try:
            if capture is not None:
                capture.flush()
            self.console.file = stream  # type: ignore[assignment]
            self._unpin_width()
            self.console.show_cursor(True)
            if was_active or was_suspended:
                # Leaving the alternate screen brings the normal screen back
                # as it was, banner included. Do not clear it: the goodbye
                # line goes there.
                self.console.set_alt_screen(False)
        except Exception:  # noqa: BLE001 - restoring is best-effort
            pass
        if was_active or was_suspended:
            try:
                self.console.print("\n[dim]Goodbye![/dim]")
            except Exception:  # noqa: BLE001 - the goodbye is best-effort
                pass

    def __enter__(self) -> TerminalFrame:
        self.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ── Suspension (permission prompts, pickers, browsers) ─────────────────

    def suspend(self) -> None:
        """Clear the frame screen and let a blocking prompt use the stream.

        The alternate screen stays active so the normal screen (with the
        terminal history and banner) is never written to. The prompt draws on
        the frame's own screen; :meth:`resume` clears it and repaints the chat,
        so answered prompts and menus leave no residue behind later pickers.
        """

        with self._lock:
            if not self._active or self._suspended or self._closed:
                return
            self._suspended = True
            self._active = False
            stream = self._stream
            capture = self._capture
        if stream is None:
            return
        try:
            with self._paint_lock:
                if capture is not None:
                    capture.flush()
                self.console.file = stream  # type: ignore[assignment]
                self._unpin_width()
                self.console.show_cursor(True)
                self.console.clear()
                self._painted = []
                self._painted_size = (0, 0)
        except Exception:  # noqa: BLE001 - suspending is best-effort
            pass

    def resume(self) -> None:
        """Clear the suspended prompt or menu and repaint the frame in place."""

        with self._lock:
            if self._closed or not self._suspended or self._active:
                return
            stream = self._stream
            capture = self._capture
        if stream is None or capture is None:
            return
        try:
            with self._paint_lock:
                self.console.file = stream  # type: ignore[assignment]
                self._unpin_width()
                self.console.show_cursor(False)
                self.console.clear()
                self._pin_width(self._real_size()[0])
                self.console.file = capture  # type: ignore[assignment]
                self._painted = []
                self._painted_size = (0, 0)
        except Exception:  # noqa: BLE001 - resuming is best-effort
            # Stay suspended so the next resume() retries from a known state
            # instead of stranding a dead frame that still looks available.
            try:
                self.console.file = stream  # type: ignore[assignment]
                self._unpin_width()
            except Exception:  # noqa: BLE001 - restoring is best-effort
                pass
            return
        with self._lock:
            self._suspended = False
            self._active = True
        self.repaint()

    # ── Bottom block ────────────────────────────────────────────────────────

    def set_bottom(self, bottom: Callable[[], Any] | None) -> None:
        """Swap the bottom renderable source (idle prompt <-> busy dock)."""

        self._bottom = bottom
        self.repaint()

    def reset(self) -> None:
        """Drop the framed turns and seed the session's current history.

        Called after /clear and after a /sessions switch. The seed snapshot
        is rebuilt too, so a later resize draws the new session, not the old
        one.
        """

        with self._lock:
            self._lines = []
            self._top = 0
            self._pinned = True
            self._transcript = None
            self._transcript_width = 0
            self._seed_messages = []
            self._seeded_rows = 0
            self._segments.clear()
        self._seed_history()
        self.repaint()

    # ── Capture ─────────────────────────────────────────────────────────────

    def _append_lines(self, lines: list[Text]) -> None:
        if not lines:
            return
        with self._lock:
            self._lines.extend(lines)
            overflow = len(self._lines) - MAX_CAPTURE_LINES
            if overflow > 0:
                del self._lines[:overflow]
                self._top = max(0, self._top - overflow)
                # The seeded prefix shrinks with the trim; reseed slicing
                # must not resurrect rows the trim already dropped.
                self._seeded_rows = max(0, self._seeded_rows - overflow)
                self._shift_segments_locked(-overflow)
            if self._pinned:
                self._top = self._max_top_locked()
        self._schedule_repaint()

    # ── Inline thinking segments ────────────────────────────────────────────

    def _shift_segments_locked(self, delta: int) -> None:
        """Shift every segment range by delta; drop fully-trimmed ones."""
        dead = []
        for seg_id, seg in self._segments.items():
            seg[0] += delta
            seg[1] += delta
            if seg[1] <= 0:
                dead.append(seg_id)
            elif seg[0] < 0:
                seg[0] = 0
        for seg_id in dead:
            del self._segments[seg_id]

    def _segment_rows_locked(self, seg: list[Any]) -> list[Text]:
        """Display rows for one segment: header + tail (collapsed) or all."""
        text: str = seg[3]
        expanded: bool = bool(seg[2])
        width = max(20, self.console.width - 1)
        body = _thinking_rows(text, width)
        header = _thinking_header(len(text), expanded)
        if expanded:
            return [header, *body]
        if len(body) > THINKING_COLLAPSED_TAIL:
            return [
                header,
                Text("  … earlier lines", style="dim", no_wrap=True),
                *body[-THINKING_COLLAPSED_TAIL:],
            ]
        return [header, *body]

    def _splice_segment_locked(self, seg: list[Any]) -> None:
        """Rewrite a segment's display rows in _lines, shifting later ones."""
        start, end = int(seg[0]), int(seg[1])
        rows = self._segment_rows_locked(seg)
        delta = len(rows) - (end - start)
        self._lines[start:end] = rows
        seg[1] = start + len(rows)
        if delta:
            for other in self._segments.values():
                if other is seg:
                    continue
                if int(other[0]) >= end:
                    other[0] += delta
                    other[1] += delta
            if self._pinned:
                self._top = self._max_top_locked()

    def begin_thinking_segment(self) -> str:
        """Start a collapsible reasoning segment at the current tail.

        Returns its stable id. The segment starts collapsed; the renderer
        streams text into it via :meth:`update_thinking_segment`.
        """
        with self._lock:
            self._segment_seq += 1
            seg_id = f"think-{self._segment_seq}"
            end = len(self._lines)
            self._segments[seg_id] = [end, end, False, ""]
            return seg_id

    def update_thinking_segment(self, seg_id: str, text: str) -> None:
        """Set a segment's full reasoning text and re-render its rows.

        Only the live (newest) segment is updated while streaming; older
        segments keep their frozen text and expanded state.
        """
        if not text.strip():
            return
        with self._lock:
            seg = self._segments.get(seg_id)
            if seg is None:
                return
            seg[3] = text
            self._splice_segment_locked(seg)
        self._schedule_repaint()

    def end_thinking_segment(self, seg_id: str) -> None:
        """Freeze a segment: later appends no longer extend it."""
        with self._lock:
            seg = self._segments.get(seg_id)
            if seg is not None:
                seg[1] = min(int(seg[1]), len(self._lines))

    def toggle_thinking_segment(self, seg_id: str) -> bool:
        """Flip one segment's expanded state. False when unknown."""
        with self._lock:
            seg = self._segments.get(seg_id)
            if seg is None:
                return False
            seg[2] = not bool(seg[2])
            self._splice_segment_locked(seg)
        self._schedule_repaint()
        return True

    def toggle_thinking_at(self, row: int) -> bool:
        """Toggle the segment containing screen row `row` (0-based chat row)."""
        with self._lock:
            source = self._top + row
            for seg in self._segments.values():
                if int(seg[0]) <= source < int(seg[1]):
                    seg[2] = not bool(seg[2])
                    self._splice_segment_locked(seg)
                    break
            else:
                return False
        self._schedule_repaint()
        return True

    def toggle_latest_thinking(self) -> bool:
        """Toggle the newest segment (Alt+T when no segment is clicked)."""
        with self._lock:
            if not self._segments:
                return False
            seg = self._segments[next(reversed(self._segments))]
            seg[2] = not bool(seg[2])
            self._splice_segment_locked(seg)
        self._schedule_repaint()
        return True

    def segment_at_row(self, row: int) -> str | None:
        """Segment id containing chat row `row` (source index), or None."""
        with self._lock:
            for seg_id, seg in self._segments.items():
                if int(seg[0]) <= row < int(seg[1]):
                    return seg_id
            return None

    def append_text(self, text: str) -> None:
        """Append plain text lines directly (used for seeded history)."""

        self._append_lines(captured_lines(text))

    def _seed_history(self) -> None:
        if self._history is None:
            return
        try:
            messages = list(self._history() or ())
        except Exception:  # noqa: BLE001 - history is optional
            return
        self._seed_messages = list(messages)
        if not messages:
            return
        self._transcript = Transcript(
            messages,
            max(20, self.console.width),
            self.console,
            target=max(120, self.console.height * 3),
        )
        self._transcript_width = self.console.width
        self._lines = list(self._transcript.rows)
        self._seeded_rows = len(self._lines)
        self._top = self._max_top_locked()
        self._pinned = True

    # ── Scrolling ───────────────────────────────────────────────────────────

    def _max_top_locked(self) -> int:
        return max_top(len(self._lines), self._chat_rows_locked() + 1)

    def _chat_rows_locked(self) -> int:
        return chat_height(self.console.height, self._bottom_rows)

    @property
    def top(self) -> int:
        with self._lock:
            return self._top

    @property
    def pinned(self) -> bool:
        with self._lock:
            return self._pinned

    @property
    def bottom_rows(self) -> int:
        with self._lock:
            return self._bottom_rows

    @property
    def bottom_top(self) -> int:
        """0-based first row of the bottom block as last painted."""

        with self._lock:
            return self._bottom_top

    def scroll_by(self, delta: int) -> None:
        """Move the chat by ``delta`` lines (wheel: +1 up, -1 down)."""

        with self._lock:
            rows = self._chat_rows_locked()
            new_top = clamp_top(self._top - delta, len(self._lines), rows + 1)
            self._top = new_top
            self._pinned = new_top >= max_top(len(self._lines), rows + 1)
            self._maybe_extend_locked(rows)
        self.repaint()

    def _to_content_locked(
        self, point: tuple[int, int]
    ) -> tuple[int, int]:
        """Screen cell (1-based) -> content cell ((column, line index))."""

        x, y = point
        # Screen row 1 is the header; chat row 0 (content index _top) is
        # screen row 2. Points past the edges clamp to the nearest line.
        row = self._top + (y - 2)
        row = max(0, min(row, max(0, len(self._lines) - 1)))
        return (max(1, x), row)

    def set_selection(
        self, anchor: tuple[int, int], current: tuple[int, int]
    ) -> None:
        """Show a reverse-video selection; points are 1-based screen cells.

        The selection is stored in content coordinates, so it survives the
        viewport moving. When ``current`` sits past the top or bottom chat
        row, the viewport auto-scrolls toward the pointer (and keeps
        scrolling on a timer while it is held there), extending the
        selection past what fits on screen.
        """

        with self._lock:
            self._drag_pointer_y = current[1]
            if self._selection is None:
                anchor_content = self._to_content_locked(anchor)
            else:
                # The anchor was converted when the drag began; converting
                # it again against a scrolled viewport would move it.
                anchor_content = self._selection[0]
            self._selection = (anchor_content, self._to_content_locked(current))
            step = self._drag_step_locked(current[1])
        self.repaint()
        if step:
            self._scroll_drag(step)
            self._start_drag_scroll()
        else:
            self._stop_drag_scroll()

    def clear_selection(self) -> None:
        """Remove the drag selection, if one is showing."""

        self._stop_drag_scroll()
        with self._lock:
            self._drag_pointer_y = None
            if self._selection is None:
                return
            self._selection = None
        self.repaint()

    def _drag_step_locked(self, y: int) -> int:
        """Scroll step for a physical pointer at screen row ``y`` (lock held)."""

        rows = self._chat_rows_locked()
        # Screen row 1 is the header; the chat body is rows 2..rows+1.
        return drag_scroll_step(
            y, chat_top_row=2, chat_bottom_row=rows + 1, rows=rows
        )

    def _scroll_drag(self, step: int) -> None:
        """Scroll by ``step``, extending the selection endpoint with it.

        ``step`` follows :func:`drag_scroll_step`: positive scrolls toward
        newer lines (the top index grows), negative toward older ones. The
        endpoint's content row moves by the same amount the viewport moved,
        clamped to the buffer, so holding the pointer past an edge keeps
        growing the selection into the newly revealed lines.
        """

        with self._lock:
            if self._selection is None:
                return
            rows = self._chat_rows_locked()
            new_top = clamp_top(self._top + step, len(self._lines), rows + 1)
            moved = new_top - self._top
            if moved == 0:
                return
            self._top = new_top
            self._pinned = new_top >= max_top(len(self._lines), rows + 1)
            self._maybe_extend_locked(rows)
            anchor, current = self._selection
            end = max(0, min(current[1] + moved, max(0, len(self._lines) - 1)))
            self._selection = (anchor, (current[0], end))
        self.repaint()

    def _start_drag_scroll(self) -> None:
        """Keep scrolling while the pointer stays past a chat edge."""

        self._stop_drag_scroll()
        stop = threading.Event()
        with self._lock:
            self._drag_scroll_stop = stop

        def run() -> None:
            while not stop.wait(DRAG_SCROLL_SECONDS):
                with self._lock:
                    if self._selection is None or self._drag_pointer_y is None:
                        return
                    step = self._drag_step_locked(self._drag_pointer_y)
                if not step:
                    return
                self._scroll_drag(step)

        timer = threading.Timer(DRAG_SCROLL_SECONDS, run)
        timer.daemon = True
        with self._lock:
            self._drag_scroll_timer = timer
        timer.start()

    def _stop_drag_scroll(self) -> None:
        """Stop the edge auto-scroll timer, if one is running."""

        with self._lock:
            timer, self._drag_scroll_timer = self._drag_scroll_timer, None
            stop, self._drag_scroll_stop = self._drag_scroll_stop, None
        if stop is not None:
            stop.set()
        if timer is not None:
            timer.cancel()

    def selection_text(
        self, anchor: tuple[int, int], current: tuple[int, int]
    ) -> str:
        """Text under a drag; points are 1-based screen cells.

        Reads from the capture buffer in content coordinates, so a drag
        that auto-scrolled past the viewport still copies every line it
        crossed, not just the ones on screen at release.
        """

        with self._lock:
            start = self._to_content_locked(anchor)
            end = self._to_content_locked(current)
            if self._selection is not None:
                # The stored selection already tracks the scrolled endpoint;
                # the release point's screen row converts against today's
                # viewport, which the timer may have moved since.
                end = self._selection[1]
            lines = list(self._lines)
        if not lines:
            return ""

        def read_row(row: int, col_start: int, col_end: int | None) -> str:
            if row < 0 or row >= len(lines):
                return ""
            return _row_cells(lines[row], col_start, col_end)

        return selection_text(start, end, lambda r, s, e: read_row(r, s, e))

    def scroll_to(self, key: str) -> None:
        """Apply a navigation key (pgup/pgdn/home/end/up/down)."""

        with self._lock:
            rows = self._chat_rows_locked()
            new_top = scroll_target(
                key, self._top, total=len(self._lines), rows=rows
            )
            self._top = new_top
            self._pinned = new_top >= max_top(len(self._lines), rows + 1)
            self._maybe_extend_locked(rows)
        self.repaint()

    def _maybe_extend_locked(self, rows: int) -> None:
        """Render older turns when the reader scrolls near the top."""

        transcript = self._transcript
        if transcript is None or not transcript.has_older:
            return
        if self._top > EXTEND_NEAR_TOP:
            return
        added = transcript.extend()
        if added:
            self._lines[0:0] = transcript.rows[:added]
            self._seeded_rows += added
            self._top += added
            if self._selection is not None:
                # Older rows were prepended: every content index moved.
                (ax, ay), (cx, cy) = self._selection
                self._selection = ((ax, ay + added), (cx, cy + added))

    def handle_mouse(self, event: MouseEvent) -> bool:
        """Route one mouse event. Returns True when the press was consumed."""

        with self._lock:
            width = self.console.width
            height = self.console.height
            rows = self._chat_rows_locked()
            top = self._top
            total = len(self._lines)
            bottom_top = self._bottom_top
        if event.action == "wheel":
            # Wheel over the bottom block (the prompt/dock area) never
            # scrolls the chat, whoever routed the event here: the prompt
            # owners claim it first, and anything that still arrives here
            # over those rows is swallowed rather than leaked to the
            # transcript behind the prompt. Screen rows are 1-based; the
            # bottom block starts at 0-based row ``bottom_top``.
            if event.y - 1 >= bottom_top:
                return True
            self.scroll_by(event.wheel)
            return True
        if event.action != "press" or event.button != 0:
            return False
        if hits_bottom_button(
            event.x, event.y, width=width, rows=rows, top=top, total=total
        ):
            self.scroll_to("end")
            return True
        if hits_exit(event.x, event.y, width=width, height=height):
            self.exit_requested = True
            if self._on_exit is not None:
                try:
                    self._on_exit()
                except Exception:  # noqa: BLE001 - exit is best-effort
                    pass
            return True
        if hits_scrollbar(event.x, event.y, width=width, chat_rows=rows):
            total = len(self._lines)
            if total > rows and rows > 0:
                # Row 1 is the header; the bar starts on row 2.
                fraction = max(
                    0.0, min(1.0, (event.y - 2) / max(1, rows - 1))
                )
                target = round(fraction * max_top(total, rows + 1))
                with self._lock:
                    self._top = target
                    self._pinned = target >= max_top(total, rows + 1)
                    self._maybe_extend_locked(rows)
                self.repaint()
            return True
        # Click on an inline thinking segment toggles just that segment.
        # Screen row 1 is the header, so chat row = y - 2 (0-based).
        chat_row = event.y - 2
        if 0 <= chat_row < rows and self.toggle_thinking_at(chat_row):
            return True
        return False

    def handle_key(self, key: str) -> bool:
        """Route one navigation key. Returns True when consumed.

        Home/End stay with the prompt (caret to start/end): stealing them
        would break the editing keys every terminal user expects.
        """

        if key in ("pgup", "pgdn"):
            self.scroll_to(key)
            return True
        return False

    # ── Painting ────────────────────────────────────────────────────────────

    def _real_size(self) -> tuple[int, int]:
        """The terminal's size, even while the console width is pinned."""

        file = self.console.file
        try:
            size = os.get_terminal_size(file.fileno())
            if size.columns > 0 and size.lines > 0:
                return size.columns, size.lines
        except Exception:  # noqa: BLE001 - StringIO and test doubles
            pass
        if self._width_shrunk:
            return self._pinned_real_width, self.console.height
        # Rich subtracts one cell on a legacy Windows console; the terminal
        # still has that cell, so add it back before reserving the bar.
        return (
            self.console.width + (1 if self.console.legacy_windows else 0),
            self.console.height,
        )

    def _pin_width(self, real_width: int) -> None:
        """Make the console one cell narrower than the terminal."""

        self._pinned_real_width = max(1, real_width)
        legacy = 1 if self.console.legacy_windows else 0
        self.console._width = max(20, real_width - 1) + legacy
        self._width_shrunk = True

    def _unpin_width(self) -> None:
        """Give the console its original width back."""

        self.console._width = self._saved_width
        self._width_shrunk = False
        self._pinned_real_width = 0

    def _header(self, width: int) -> Text:
        """Fixed top row: app name on the left, exit button on the right."""

        row = Text()
        row.append(" UnboundCode ", style="bold cyan")
        row.append("· terminal chat", style="dim")
        if exit_button_visible(width):
            available = max(0, width - EXIT_WIDTH)
            row.truncate(available, overflow="crop")
            row.pad_right(max(0, available - cell_len(row.plain)))
            row.append(f" {EXIT_LABEL} ", style="reverse red")
        else:
            row.truncate(width, overflow="crop")
            row.pad_right(max(0, width - cell_len(row.plain)))
        return row

    def _render_rows(self, renderable: Any, width: int) -> list[Text]:
        options = self.console.options.update(
            width=max(1, width), overflow="crop", no_wrap=True
        )
        try:
            rendered = self.console.render_lines(renderable, options, pad=False)
        except Exception:  # noqa: BLE001 - one bad renderable must not kill chat
            rendered = self.console.render_lines(
                Text(str(renderable)), options, pad=False
            )
        rows: list[Text] = []
        for segments in rendered:
            row = Text()
            for segment in segments:
                if getattr(segment, "control", None) or not segment.text:
                    continue
                row.append(segment.text, style=segment.style)
            rows.append(row)
        return rows

    def _bottom_rows_now(self, width: int) -> list[Text]:
        if self._bottom is None:
            return [Text("")]
        try:
            renderable = self._bottom()
        except Exception:  # noqa: BLE001 - the bottom block is optional
            return [Text("")]
        if renderable is None:
            return [Text("")]
        return self._render_rows(renderable, width)

    def _schedule_repaint(self) -> None:
        """Coalesce capture bursts: paint now, trail one paint per burst."""

        now = time.monotonic()
        with self._lock:
            if now - self._last_paint >= REPAINT_SECONDS:
                self._last_paint = now
                paint_now = True
            else:
                paint_now = False
                if self._trailing is None:
                    timer = threading.Timer(
                        REPAINT_SECONDS - (now - self._last_paint),
                        self._trailing_repaint,
                    )
                    timer.daemon = True
                    self._trailing = timer
                    timer.start()
        if paint_now:
            self.repaint()

    def _trailing_repaint(self) -> None:
        with self._lock:
            self._trailing = None
            self._last_paint = time.monotonic()
        self.repaint()

    def repaint(self) -> None:
        """Paint changed rows only: chat slice, scrollbar, exit, bottom."""

        if not self._active:
            return
        # Read the real terminal size first, then pin the console one cell
        # narrower so every print (and every panel) leaves room for the bar.
        real_width, real_height = self._real_size()
        if real_width <= 0 or real_height <= 0:
            return
        self._pin_width(real_width)
        body_width = max(20, real_width - 1)
        # Render the bottom block before taking the lock: it is Rich work
        # (prompt render, gauge lookup) and capture threads must not wait
        # behind it. Layout then uses the fresh bottom height.
        bottom = self._bottom_rows_now(body_width)
        with self._lock:
            if (
                self._transcript is not None
                and body_width != self._transcript_width
            ):
                self._reseed_locked(real_width, real_height)
            self._bottom_rows = max(1, len(bottom))
            # Ephemeral notice rows sit between chat and bottom block and
            # shrink the chat area while shown.
            notice_rows = list(self._notice_rows)
            rows = chat_height(
                real_height, self._bottom_rows + len(notice_rows)
            )
            # The painted rows are cropped to the terminal height below, so
            # the layout must fit: header + chat + notice + bottom + hint.
            # On a short terminal the chat (not the prompt box) gives way —
            # cropping the box's bottom rows off-screen while bottom_top
            # still pointed at the full block misplaced every prompt click.
            overflow = (
                1 + rows + len(notice_rows) + self._bottom_rows + 1 - real_height
            )
            if overflow > 0:
                rows = max(0, rows - overflow)
            # Row 0 is the header; the chat fills the rows after it.
            self._bottom_top = 1 + rows + len(notice_rows)
            total = len(self._lines)
            if self._pinned:
                self._top = max_top(total, rows + 1)
            self._top = clamp_top(self._top, total, rows + 1)
            top = self._top
            cells = scrollbar_cells(total, rows, top, rows)
            show_bottom_button = bool(
                top < max_top(total, rows + 1)
                and bottom_button_span(real_width)[0]
            )
            wanted: list[Text] = [self._header(real_width)]
            for index in range(rows):
                source = top + index
                row = (
                    self._lines[source].copy()
                    if source < total
                    else Text("")
                )
                # Captured and seeded rows are already body-width; the bar
                # is the only cell the frame adds on the right.
                row.truncate(body_width, overflow="crop")
                row.pad_right(max(0, body_width - cell_len(row.plain)))
                if show_bottom_button and index == rows - 1:
                    row = with_bottom_button(row, body_width)
                if index < len(cells) and cells[index]:
                    row.append(SCROLLBAR_THUMB, style="cyan")
                else:
                    row.append(SCROLLBAR_TRACK, style="dim")
                wanted.append(row)
            for notice_row in notice_rows:
                row = notice_row.copy()
                row.truncate(body_width, overflow="crop")
                row.pad_right(max(0, body_width - cell_len(row.plain)))
                wanted.append(row)
            wanted.extend(bottom)
            hint = Text(_hint_with_status(), style="dim")
            hint.truncate(real_width, overflow="crop")
            hint.pad_right(max(0, real_width - cell_len(hint.plain)))
            wanted.append(hint)
            while len(wanted) < real_height:
                wanted.append(Text(""))
            wanted = wanted[:real_height]
            if self._selection is not None:
                wanted = _paint_selection(wanted, self._selection, top)
            self._visible_rows = [row.copy() for row in wanted]
        with self._paint_lock:
            self._paint(wanted, real_width, real_height)

    def set_notice(self, rows: list[Text]) -> None:
        """Show ephemeral command-feedback rows above the bottom block.

        Cleared by :meth:`clear_notice` (the idle prompt calls it on the
        first keypress), so feedback never becomes transcript history.
        """
        self.stop_notice_spin()
        with self._lock:
            self._notice_base = []
            self._notice_rows = list(rows)
        self._schedule_repaint()

    def start_notice_spin(self, rows: list[Text]) -> None:
        """Show `rows` with a live spinner until the next notice change.

        A long command (workspace clone, merge-back) keeps the terminal
        visibly alive without a Rich Live spinner, whose captures would land
        in the chat. The thread only swaps the leading glyph and repaints
        that row.
        """

        self.stop_notice_spin()
        stop = threading.Event()
        with self._lock:
            self._notice_base = list(rows)
            self._notice_spin_stop = stop
            self._notice_rows = self._spinner_rows(0)
        self._schedule_repaint()

        def run() -> None:
            index = 0
            while not stop.wait(NOTICE_SPIN_SECONDS):
                index += 1
                with self._lock:
                    if self._notice_spin_stop is not stop:
                        return
                    self._notice_rows = self._spinner_rows(index)
                self._schedule_repaint()

        threading.Thread(
            target=run, name="unboundcode-notice-spin", daemon=True
        ).start()

    def stop_notice_spin(self) -> None:
        """Stop the notice spinner; the rows on screen stay as they are."""

        with self._lock:
            stop, self._notice_spin_stop = self._notice_spin_stop, None
        if stop is not None:
            stop.set()

    def _spinner_rows(self, index: int) -> list[Text]:
        """A copy of the notice rows with the next spinner glyph first."""

        base = self._notice_base
        if not base:
            return []
        glyph = NOTICE_SPIN_FRAMES[index % len(NOTICE_SPIN_FRAMES)]
        rows = [row.copy() for row in base]
        rows[0] = Text.assemble((f"{glyph} ", "bold cyan"), rows[0])
        return rows

    def clear_notice(self) -> None:
        """Drop ephemeral notice rows (no-op when already empty)."""
        self.stop_notice_spin()
        with self._lock:
            self._notice_base = []
            if not self._notice_rows:
                return
            self._notice_rows = []
        self._schedule_repaint()

    @property
    def has_notice(self) -> bool:
        with self._lock:
            return bool(self._notice_rows)

    def _reseed_locked(self, width: int, height: int) -> None:
        """Re-wrap history at a new width (resize)."""

        # Re-render the seed snapshot, never the live history: every turn
        # captured since the seed is already in _lines, and re-seeding from
        # the live history would append those turns a second time.
        messages = self._seed_messages
        if not messages:
            return
        body_width = max(20, width - 1)
        self._transcript = Transcript(
            messages,
            body_width,
            self.console,
            target=max(120, height * 3),
        )
        self._transcript_width = body_width
        # Keep captured lines that came after the seeded history. The seeded
        # prefix length is tracked (extend/trim move it), not re-derived
        # from the fresh transcript, whose row count differs at new widths.
        captured = self._lines[self._seeded_rows :]
        delta = len(self._transcript.rows) - self._seeded_rows
        self._lines = [*self._transcript.rows, *captured]
        self._seeded_rows = len(self._transcript.rows)
        if delta:
            self._shift_segments_locked(delta)
        self._top = clamp_top(self._top, len(self._lines), height + 1)

    def _paint(self, rows: list[Text], width: int, height: int) -> None:
        stream = self._stream
        if stream is None:
            return
        options = self.console.options.update(
            width=max(1, width), height=1, overflow="crop", no_wrap=True
        )
        painted: list[str | None] = (
            self._painted
            if self._painted_size == (width, height)
            else [None] * height
        )
        chunks: list[str] = []
        for index, row in enumerate(rows[:height]):
            try:
                # A short bottom row must overwrite the stale cells to its
                # right from the previous frame, or text leaks through.
                missing = width - cell_len(row.plain)
                if missing > 0:
                    row = row.copy()
                    row.append(" " * missing)
                lines = self.console.render_lines(row, options, pad=True)
                rendered = self.console._render_buffer(lines[0]) if lines else ""
            except Exception:  # noqa: BLE001 - one bad row must not blank the frame
                rendered = row.plain
            if painted[index] == rendered:
                continue
            chunks.append(f"\x1b[{index + 1};1H{rendered}")
            painted[index] = rendered
        if chunks:
            try:
                stream.write("".join(chunks))
                stream.flush()
            except Exception:  # noqa: BLE001 - a closed stream ends the frame
                return
        self._painted = painted
        self._painted_size = (width, height)


def _row_cells(row: Text, start: int, end: int | None) -> str:
    """Characters that overlap a 1-based cell range in one painted row."""

    limit = cell_len(row.plain) if end is None else end
    cells = 0
    kept: list[str] = []
    for char in row.plain:
        width = cell_len(char) or 1
        left = cells + 1
        right = cells + width
        if right >= start and left <= limit:
            kept.append(char)
        cells += width
        if cells >= limit:
            break
    return "".join(kept).rstrip()


def _reverse_cells(row: Text, start: int, end: int) -> Text:
    """Return the row with the selected cell range in reverse video."""

    cells = 0
    first: int | None = None
    last = 0
    for index, char in enumerate(row.plain):
        width = cell_len(char) or 1
        left = cells + 1
        right = cells + width
        if right >= start and left <= end:
            if first is None:
                first = index
            last = index + 1
        cells += width
        if cells >= end:
            break
    if first is None:
        return row
    styled = row.copy()
    styled.stylize("reverse", first, last)
    return styled


def _paint_selection(
    rows: list[Text],
    selection: tuple[tuple[int, int], tuple[int, int]],
    top: int,
) -> list[Text]:
    """Apply a content-coordinate selection to the frame's painted rows.

    ``selection`` points are (column, line index); ``top`` is the content
    index of the first chat row. Screen row 1 is the header, so content row
    ``top + i`` sits at screen index ``i + 2`` (1-based) in ``rows``.
    """

    (x1, y1), (x2, y2) = normalize(*selection)
    painted: list[Text] = []
    for index, row in enumerate(rows, start=1):
        content_row = top + (index - 2)
        if index >= 2 and y1 <= content_row <= y2:
            left = x1 if content_row == y1 else 1
            right = x2 if content_row == y2 else 10**9
            row = _reverse_cells(row, left, right)
        painted.append(row)
    return painted


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:  # noqa: BLE001 - optional on non-file streams
        return False


_frame: TerminalFrame | None = None
_frame_lock = threading.Lock()


def get_frame() -> TerminalFrame | None:
    """The process-wide frame, or None when the chat is not framed."""

    with _frame_lock:
        return _frame


def set_frame(frame: TerminalFrame | None) -> None:
    global _frame
    with _frame_lock:
        _frame = frame


def ensure_frame(
    console: Console,
    *,
    bottom: Callable[[], Any] | None = None,
    history: Callable[[], Sequence[Any]] | None = None,
    on_exit: Callable[[], None] | None = None,
) -> TerminalFrame | None:
    """Start the frame once (first prompt) and return it; None if unavailable."""

    global _frame
    with _frame_lock:
        existing = _frame
    if existing is not None and existing.available:
        if existing.suspended:
            # A suspended frame (permission prompt) is resumed, never
            # replaced: a second frame would fight over the alternate
            # screen and strand the first one's capture.
            existing.resume()
            if not existing.active:
                # The resume failed; keep the normal Live chat working
                # instead of stacking a second frame on top of it.
                return None
        if bottom is not None:
            existing.set_bottom(bottom)
        return existing
    frame = TerminalFrame(console, bottom=bottom, history=history, on_exit=on_exit)
    if not frame.start():
        return None
    with _frame_lock:
        _frame = frame
    return frame


def close_frame() -> None:
    """Close and forget the process-wide frame (exit path)."""

    global _frame
    with _frame_lock:
        frame = _frame
        _frame = None
    if frame is not None:
        frame.close()


@contextmanager
def suspended_frame() -> Iterator[TerminalFrame | None]:
    """Give a blocking picker or prompt the frame's screen, then repaint.

    Rich ``Live`` menus and ``Prompt.ask`` write through ``console.file``.
    While the frame owns that file, their output would be captured into the
    chat and the user would see nothing. Suspend detaches capture and clears
    the frame for the prompt without leaving the alternate screen; resume
    clears the prompt and repaints the chat.
    """

    frame = get_frame()
    if frame is None or not frame.active:
        yield frame
        return
    frame.suspend()
    try:
        yield frame
    finally:
        if frame.suspended:
            frame.resume()


__all__ = [
    "DRAG_SCROLL_EDGE_ROWS",
    "DRAG_SCROLL_SECONDS",
    "EXIT_LABEL",
    "EXIT_WIDTH",
    "CaptureOutput",
    "TerminalFrame",
    "ansi_to_text",
    "bottom_button_span",
    "captured_lines",
    "chat_height",
    "close_frame",
    "drag_scroll_step",
    "ensure_frame",
    "exit_button_visible",
    "get_frame",
    "hits_bottom_button",
    "hits_exit",
    "hits_scrollbar",
    "plain_lines",
    "scroll_target",
    "scrollbar_cells",
    "set_frame",
    "set_hint_provider",
    "strip_ansi",
    "suspended_frame",
    "with_bottom_button",
]

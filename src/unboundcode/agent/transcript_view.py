"""Scrollable view of the conversation, drawn on the terminal's alternate screen.

While the app holds mouse reporting, the wheel never reaches the terminal's own
scrollback. The chat hands the wheel back on the first scroll, so the terminal
scrolls its own saved lines; this view is the keyboard route (PgUp). It borrows
the alternate screen, leaving the chat and its scrollback untouched, and draws
only the rows that fit.

The rows are rendered by Rich, not flattened to plain text: an assistant answer
keeps its markdown panel and colours, so scrolling back looks like the chat it
came from instead of a bare dump. Rendering is incremental -- the newest turns
are laid out first and older ones are added only as the reader scrolls toward
them -- because laying out every markdown panel of a long session would freeze
the terminal on open. Only rows that changed are written, and painting follows
the fastest cadence the terminal can keep up with, so one wheel notch costs a
few lines instead of a whole screen.

The view opens at the newest line, so it continues exactly where the live chat
stopped instead of jumping a page up. There is no quit key. The status row
carries a ``↓ Bottom`` button, and scrolling down to the newest line (or
clicking that button) returns to the live chat, which is where the prompt and
the dock already are.
"""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Sequence
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from unboundcode.agent.terminal_clipboard import copy_text
from unboundcode.agent.terminal_keys import KeyReader, MouseEvent

BUTTON = "↓ Bottom"
# The button is drawn with one reverse-video cell of padding on each side.
BUTTON_WIDTH = len(BUTTON) + 2
MAX_TRANSCRIPT_LINES = 6_000
# One wheel report scrolls one line, like the terminal's own scrollback. A
# larger step made a flick land well above the message the reader aimed at.
WHEEL_STEP = 1
# Repaint cadence. The first frame after a quiet moment paints at once; a
# burst of reports is coalesced, and the gap widens when a console is slow so
# stale frames are never queued for it.
PAINT_SECONDS = 0.02
MIN_PAINT_SECONDS = 0.012
MAX_PAINT_SECONDS = 0.09
MIN_READ_SECONDS = 0.02
AT_BOTTOM_HINT = "Newest message · wheel down or Esc to return"
SCROLL_HINT = "wheel/PgUp · drag to copy"
NOTICE_SECONDS = 2.5
_CACHE_LIMIT = 2

_wrap_cache: dict[tuple[Any, ...], list[Text]] = {}
_wrap_lock = threading.Lock()


def _body_height(height: int) -> int:
    """Rows left for the transcript once the status row is taken."""

    return max(1, height - 1)


def max_top(total: int, height: int) -> int:
    """First row of the last full screen of ``total`` lines."""

    return max(0, total - _body_height(height))


def clamp_top(top: int, total: int, height: int) -> int:
    return max(0, min(max_top(total, height), top))


def initial_top(total: int, height: int) -> int:
    """Start where the live chat stopped: the newest line on screen.

    Opening a page earlier made the view jump away from the message the reader
    was looking at, and they had to scroll back down to find it. Starting at the
    tail keeps the view continuous; the wheel-up that follows scrolls older
    rows into view.
    """

    return max_top(total, height)


def has_conversation(messages: Sequence[Any]) -> bool:
    """True when ``messages`` has at least one user or assistant turn."""

    for message in messages:
        role = str(getattr(message, "role", "") or "")
        content = getattr(message, "content", None)
        if role in ("user", "assistant") and content and str(content).strip():
            return True
    return False


def _cache_key(
    messages: Sequence[Any], width: int, limit: int
) -> tuple[Any, ...]:
    # Re-rendering only matters when the width, the count, or the tail changes.
    # Hashing the whole transcript on every open would cost as much as
    # rendering it for normal sessions, so the key stays O(1).
    tail = tuple(
        len(str(getattr(message, "content", None) or ""))
        for message in list(messages)[-3:]
    )
    return (width, limit, len(messages), tail)


def _fallback_console(width: int) -> Console:
    """A quiet console used when the caller has none to render with."""

    return Console(
        file=io.StringIO(),
        width=max(20, width),
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
    )


def _segments_row(segments: Sequence[Any]) -> Text:
    """Turn one rendered line into styled text that can be sliced later."""

    row = Text()
    for segment in segments:
        if getattr(segment, "control", None) or not segment.text:
            continue
        row.append(segment.text, style=segment.style)
    return row


def _render_message(
    role: str, text: str, console: Console, width: int
) -> list[Text]:
    """Render one turn exactly as the chat shows it, then cut it into rows."""

    if role == "user":
        renderable: Any = Text.assemble(("You: ", "bold"), text)
    else:
        renderable = Panel(
            Markdown(text), title="UnboundCode", border_style="green"
        )
    options = console.options.update(width=max(20, width))
    try:
        lines = console.render_lines(renderable, options, pad=False)
    except Exception:  # noqa: BLE001 - one odd message must not hide history
        lines = console.render_lines(
            Text(text), options, pad=False
        )
    return [_segments_row(line) for line in lines]


def transcript_lines(
    messages: Sequence[Any],
    width: int,
    *,
    limit: int = MAX_TRANSCRIPT_LINES,
    console: Console | None = None,
) -> list[Text]:
    """Render the conversation into one styled row per visual line.

    Only user and assistant turns carry conversation; system prompts and tool
    traffic would bury the messages the reader is looking for. Rendering once
    here keeps scrolling O(rows on screen) instead of re-rendering on every key.
    """

    key = _cache_key(messages, width, limit)
    with _wrap_lock:
        cached = _wrap_cache.get(key)
    if cached is not None:
        return cached
    rows = _render_messages(
        messages, width, limit, console or _fallback_console(width)
    )
    with _wrap_lock:
        _wrap_cache[key] = rows
        while len(_wrap_cache) > _CACHE_LIMIT:
            _wrap_cache.pop(next(iter(_wrap_cache)))
    return rows


def _render_messages(
    messages: Sequence[Any],
    width: int,
    limit: int,
    console: Console,
) -> list[Text]:
    # Build backwards and stop as soon as the last ``limit`` rows are covered:
    # a long session then costs the tail it shows, not its whole history.
    blocks: list[list[Text]] = []
    total = 0
    for message in reversed(list(messages)):
        role = str(getattr(message, "role", "") or "")
        content = getattr(message, "content", None)
        if role not in ("user", "assistant") or not content:
            continue
        text = str(content).replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            continue
        block = _render_message(role, text, console, width)
        block.append(Text(""))
        blocks.append(block)
        total += len(block)
        if total >= limit:
            break
    rows = [row for block in reversed(blocks) for row in block]
    if rows and not rows[-1].plain.strip():
        rows.pop()
    return rows[-limit:]


def _conversation(messages: Sequence[Any]) -> list[tuple[str, str]]:
    """User and assistant turns, newest first, as ``(role, text)`` pairs."""

    turns: list[tuple[str, str]] = []
    for message in reversed(list(messages)):
        role = str(getattr(message, "role", "") or "")
        content = getattr(message, "content", None)
        if role not in ("user", "assistant") or not content:
            continue
        text = str(content).replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            continue
        turns.append((role, text))
    return turns


class Transcript:
    """Rendered conversation rows, extended upward as the view scrolls.

    Rendering every markdown panel of a long session takes close to a second,
    and the pager only ever shows a screenful. The newest turns are rendered
    first (enough for a few screens), and an older turn is rendered only when
    the reader scrolls close to the top. Rows are prepended so the transcript
    stays in reading order, and the caller shifts its ``top`` by the same
    number of lines to keep the visible content still.
    """

    def __init__(
        self,
        messages: Sequence[Any],
        width: int,
        console: Console,
        *,
        target: int = 120,
        chunk: int = 160,
    ) -> None:
        self.width = max(20, width)
        self.console = console
        self.rows: list[Text] = []
        self._turns = _conversation(messages)
        self._next = 0
        self._chunk = max(1, chunk)
        self.extend_to(target)

    @property
    def has_older(self) -> bool:
        """True when older turns are still waiting to be rendered."""

        # No cap: every older turn stays reachable however long the session,
        # and its cost is paid only when the reader scrolls that far.
        return self._next < len(self._turns)

    def _render_next(self) -> None:
        role, text = self._turns[self._next]
        block = _render_message(role, text, self.console, self.width)
        if self.rows:
            # Separate this older turn from the newer rows below it.
            block = [*block, Text("")]
        self.rows[0:0] = block
        self._next += 1

    def extend_to(self, lines: int) -> int:
        """Render older turns until at least ``lines`` rows exist."""

        while self.has_older and len(self.rows) < lines:
            self._render_next()
        return len(self.rows)

    def extend(self) -> int:
        """Render one more chunk of older turns; return the rows added."""

        before = len(self.rows)
        self.extend_to(before + self._chunk)
        return len(self.rows) - before


def selection_bounds(
    anchor: tuple[int, int], current: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Order two ``(line, column)`` cells in reading order."""

    return (anchor, current) if anchor <= current else (current, anchor)


def selected_text(
    lines: Sequence[Text],
    anchor: tuple[int, int],
    current: tuple[int, int],
) -> str:
    """Plain text covered by a drag inside the rendered rows."""

    if not lines:
        return ""
    (l1, c1), (l2, c2) = selection_bounds(anchor, current)
    l1 = max(0, min(len(lines) - 1, l1))
    l2 = max(l1, min(len(lines) - 1, l2))
    out: list[str] = []
    for line in range(l1, l2 + 1):
        text = lines[line].plain
        start = c1 if line == l1 else 0
        end = c2 if line == l2 else len(text)
        start = max(0, min(len(text), start))
        end = max(start, min(len(text), end))
        out.append(text[start:end].rstrip())
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


def _highlight(
    row: Text,
    *,
    line: int,
    start: tuple[int, int],
    end: tuple[int, int],
) -> Text:
    """Copy ``row`` with the selected cells drawn in reverse video."""

    first, last = start[0], end[0]
    if line < first or line > last:
        return row
    text = row.copy()
    left = start[1] if line == first else 0
    right = end[1] if line == last else len(text.plain)
    left = max(0, min(len(text.plain), left))
    right = max(left, min(len(text.plain), right))
    if right > left:
        text.stylize("reverse", left, right)
    return text


def pager_body(
    lines: Sequence[Text],
    top: int,
    *,
    height: int,
    selection: tuple[tuple[int, int], tuple[int, int]] | None = None,
) -> list[Text]:
    """The transcript rows one screen shows, with any selection applied."""

    body = list(lines[top : top + _body_height(height)])
    if not body:
        body.append(Text("No conversation messages in this session yet.", style="dim"))
    if selection is not None:
        start, end = selection_bounds(*selection)
        body = [
            _highlight(row, line=top + offset, start=start, end=end)
            for offset, row in enumerate(body)
        ]
    return body


def pager_status(
    top: int, *, height: int, total: int, notice: str = ""
) -> Table:
    """The one-row footer: position, hint, and the jump-to-bottom button."""

    status = Table.grid(expand=True)
    status.add_column(ratio=1, no_wrap=True, overflow="ellipsis")
    status.add_column(justify="right", no_wrap=True)
    if notice:
        left = Text(notice, style="dim cyan")
    elif top < max_top(total, height):
        left = Text(f"↑ {top} lines above · {SCROLL_HINT}", style="dim")
    else:
        left = Text(AT_BOTTOM_HINT, style="dim")
    right = (
        Text(f" {BUTTON} ", style="reverse cyan")
        if top < max_top(total, height)
        else Text("")
    )
    status.add_row(left, right)
    return status


def render_pager(
    lines: Sequence[Text],
    top: int,
    *,
    width: int,
    height: int,
    selection: tuple[tuple[int, int], tuple[int, int]] | None = None,
    notice: str = "",
) -> Group:
    """Draw the visible slice plus the status row, with the jump button."""

    body_rows = _body_height(height)
    body = pager_body(lines, top, height=height, selection=selection)
    parts: list[Any] = list(body)
    parts.extend(Text("") for _ in range(body_rows - len(body)))
    parts.append(pager_status(top, height=height, total=len(lines), notice=notice))
    return Group(*parts)


class _DiffScreen:
    """Alternate-screen painter that writes only the rows that changed.

    Rich's ``Live`` renders the whole screen on every refresh, so one wheel
    notch means a full-screen write and the view trails the wheel by however
    long the terminal takes to draw it. A one-line scroll here uses the
    terminal's insert/delete-line escapes on the body, then writes only the
    row or rows that entered the view.
    """

    def __init__(self, console: Console, width: int, height: int) -> None:
        self.console = console
        self.width = max(20, width)
        self.height = max(1, height)
        self.alt = False
        self._painted: list[str | None] = []
        self._top: int | None = None

    def _options(self) -> Any:
        return self.console.options.update(
            width=self.width, height=1, overflow="crop", no_wrap=True
        )

    def _render_row(self, row: Any) -> str:
        lines = self.console.render_lines(row, self._options(), pad=True)
        return self.console._render_buffer(lines[0]) if lines else ""

    def start(self) -> bool:
        self.alt = bool(self.console.set_alt_screen(True))
        if not self.alt:
            return False
        self.console.clear()
        self.console.show_cursor(False)
        self._painted = [None] * self.height
        self._top = None
        return True

    def resize(self, width: int, height: int) -> None:
        self.width = max(20, width)
        self.height = max(1, height)
        self._painted = [None] * self.height
        self._top = None
        self.console.clear()

    def invalidate(self) -> None:
        """Forget the current scroll position; compare rows by content.

        Prepending older turns shifts every absolute line number without
        changing the pixels, so the next paint must not use a line scroll.
        """

        self._top = None

    def _scroll(self, stream: Any, shift: int) -> None:
        """Move the body by ``shift`` lines; positive moves content down.

        Insert/delete-line escapes act inside a scroll region, so the status
        row below it never moves. Only the rows that entered the view then
        need to be written.
        """

        body_rows = self.height - 1
        if shift > 0:
            stream.write(
                f"\x1b[1;{body_rows}r\x1b[1;1H\x1b[{shift}L\x1b[r"
            )
            self._painted[shift:body_rows] = self._painted[: body_rows - shift]
            # The inserted rows are blank on screen, so they must be written.
            self._painted[:shift] = [None] * shift
        else:
            count = -shift
            stream.write(
                f"\x1b[1;{body_rows}r\x1b[1;1H\x1b[{count}M\x1b[r"
            )
            self._painted[: body_rows - count] = self._painted[count:body_rows]
            self._painted[body_rows - count : body_rows] = [None] * count

    def paint(
        self, body: Sequence[Text], status: Any, *, top: int | None = None
    ) -> None:
        rows: list[Any] = list(body[: self.height - 1])
        rows.extend(Text("") for _ in range(self.height - 1 - len(rows)))
        rows.append(status)
        wanted = [self._render_row(row) for row in rows]
        stream = self.console.file
        body_rows = self.height - 1
        shift = 0 if top is None or self._top is None else self._top - top
        if self._painted and 0 < abs(shift) < body_rows:
            self._scroll(stream, shift)
        elif self._painted and abs(shift) >= body_rows:
            # A jump this large is cheaper to repaint than to shift row by row.
            self._painted = [None] * self.height
        for index in range(self.height):
            if self._painted[index] == wanted[index]:
                continue
            stream.write(f"\x1b[{index + 1};1H{wanted[index]}")
            self._painted[index] = wanted[index]
        stream.flush()
        if top is not None:
            self._top = top

    def stop(self) -> None:
        if not self.alt:
            return
        self.alt = False
        try:
            self.console.show_cursor(True)
        finally:
            self.console.set_alt_screen(False)


class _LiveScreen:
    """Fallback painter for a console without an alternate screen."""

    def __init__(self, console: Console, width: int, height: int) -> None:
        self.console = console
        self.width = width
        self.height = height
        self.alt = False
        self._live: Live | None = None

    def start(self) -> bool:
        self._live = Live(
            Group(),
            console=self.console,
            screen=True,
            auto_refresh=False,
            vertical_overflow="crop",
        )
        self._live.start()
        self.alt = bool(getattr(self._live, "_alt_screen", False))
        return self.alt

    def resize(self, width: int, height: int) -> None:
        self.width = width
        self.height = height

    def invalidate(self) -> None:
        return None

    def paint(
        self, body: Sequence[Text], status: Any, *, top: int | None = None
    ) -> None:
        if self._live is None:
            return
        rows: list[Any] = list(body)
        rows.extend(Text("") for _ in range(_body_height(self.height) - len(rows)))
        self._live.update(Group(*rows, status), refresh=True)

    def stop(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None


def _open_screen(console: Console, width: int, height: int) -> Any:
    """Pick the row-diff painter, or Rich's Live where it cannot run."""

    if console.is_terminal and not console.legacy_windows:
        screen = _DiffScreen(console, width, height)
        if screen.start():
            return screen
        screen.stop()
    screen = _LiveScreen(console, width, height)
    screen.start()
    return screen


def hits_button(
    x: int, y: int, *, width: int, height: int, top: int, total: int
) -> bool:
    """True when a press landed on the status-row button."""

    if top >= max_top(total, height):
        return False
    if y != height:
        return False
    return width - BUTTON_WIDTH < x <= width


def reaches_bottom(top: int, *, total: int, height: int) -> bool:
    """True when ``top`` shows the newest line."""

    return top >= max_top(total, height)


def next_top(
    key: str, top: int, *, total: int, height: int
) -> tuple[int, bool]:
    """Return ``(top, close)`` for one key press.

    ``close`` is set only when the view has scrolled all the way to the newest
    line (or Escape was pressed): leaving the view means "show me the chat".
    """

    page = max(1, _body_height(height) - 1)
    if key == "esc":
        return max_top(total, height), True
    if key in ("home", "g"):
        return 0, False
    if key == "pgup":
        return clamp_top(top - page, total, height), False
    if key in ("pgdn", " "):
        new_top = clamp_top(top + page, total, height)
        return new_top, new_top > top and reaches_bottom(
            new_top, total=total, height=height
        )
    if key in ("up", "k"):
        return clamp_top(top - 1, total, height), False
    if key in ("down", "j"):
        new_top = clamp_top(top + 1, total, height)
        return new_top, new_top > top and reaches_bottom(
            new_top, total=total, height=height
        )
    return top, False


class HistoryViewer:
    """Scroll the conversation on the alternate screen, then return to chat."""

    def __init__(
        self,
        console: Console,
        messages: Sequence[Any],
        reader: KeyReader,
        stop: threading.Event | None = None,
    ) -> None:
        self.console = console
        self.messages = messages
        self.reader = reader
        # Set when the chat is closing: the pager must restore the screen
        # instead of waiting for a key that will never come.
        self.stop = stop
        # False on a console without VT processing: Live then paints in place
        # instead of taking over the alternate screen.
        self._alt_screen = False
        self._height = console.height

    def _screen_y(self, event: MouseEvent) -> int:
        """Map the event's console row onto the painted block.

        Inside the alternate screen the click is already in screen cells.
        Otherwise the block ends on the console cursor row.
        """

        if self._alt_screen or event.cursor_row is None:
            return event.y
        top = event.cursor_row - self._height + 1
        return event.y - top + 1

    def _line_at(self, y: int, top: int, total: int) -> int:
        """Content line under a body row, clamped to the transcript."""

        body_rows = _body_height(self._height)
        row = max(0, min(body_rows - 1, y - 1))
        return max(0, min(total - 1, top + row))

    def run(self) -> None:
        width = self.console.width
        height = self.console.height
        self._height = height
        target = max(120, _body_height(height) * 3)
        transcript = Transcript(
            self.messages, width, self.console, target=target
        )
        lines = transcript.rows
        if not lines or (
            max_top(len(lines), height) == 0 and not transcript.has_older
        ):
            # The whole conversation already fits on screen. Taking the
            # alternate screen would hide the prompt and the dock for no
            # scrolling at all, so the gesture simply keeps the chat as it is.
            # Older turns that are not rendered yet still need the view.
            return
        top = initial_top(len(lines), height)
        selection: tuple[tuple[int, int], tuple[int, int]] | None = None
        notice = ""
        notice_until = 0.0
        screen = _open_screen(self.console, width, height)
        self._alt_screen = screen.alt
        dirty = False
        frame_gap = PAINT_SECONDS
        last_paint = 0.0

        def paint() -> None:
            nonlocal last_paint, frame_gap
            started = time.monotonic()
            screen.paint(
                pager_body(lines, top, height=height, selection=selection),
                pager_status(
                    top, height=height, total=len(lines), notice=notice
                ),
                top=top,
            )
            # A slow console must not be asked for frames faster than it can
            # draw them: queued frames are what makes the view lag the wheel.
            frame_gap = max(
                MIN_PAINT_SECONDS,
                min(MAX_PAINT_SECONDS, (time.monotonic() - started) * 2),
            )
            last_paint = time.monotonic()

        try:
            paint()
            while True:
                if self.stop is not None and self.stop.is_set():
                    break
                key = self.reader.read(MIN_READ_SECONDS)
                now = time.monotonic()
                if notice and notice_until <= now:
                    notice = ""
                    dirty = True
                if key is None:
                    if dirty and now - last_paint >= frame_gap:
                        paint()
                        dirty = False
                    continue
                if self.console.width != width or self.console.height != height:
                    width = self.console.width
                    height = self.console.height
                    self._height = height
                    transcript = Transcript(
                        self.messages,
                        width,
                        self.console,
                        target=max(120, _body_height(height) * 3),
                    )
                    lines = transcript.rows
                    screen.resize(width, height)
                    dirty = True
                if (
                    selection is None
                    and transcript.has_older
                    and top < _body_height(height)
                ):
                    # The reader is near the top of what has been rendered: lay
                    # out one more chunk of older turns and keep the visible
                    # content still by shifting the window down by the rows
                    # that were prepended. The painter compares rows by content
                    # for this frame because absolute line numbers moved.
                    added = transcript.extend()
                    if added:
                        top += added
                        screen.invalidate()
                top = clamp_top(top, len(lines), height)
                close = False
                # A scroll gesture paints on its own report; the cadence gap
                # is only there to coalesce drag and capture bursts. Without
                # this, one wheel notch could wait behind the next key.
                immediate = False
                if isinstance(key, MouseEvent):
                    y = self._screen_y(key)
                    if key.action == "wheel":
                        new_top = clamp_top(
                            top - key.wheel * WHEEL_STEP, len(lines), height
                        )
                        if key.wheel < 0 and reaches_bottom(
                            new_top, total=len(lines), height=height
                        ):
                            # The wheel reached the newest line (or it was
                            # already there): that is the "scroll to bottom"
                            # gesture, so show the chat.
                            break
                        if new_top != top:
                            top = new_top
                            dirty = True
                            immediate = True
                    elif key.action == "press" and key.button == 0:
                        if hits_button(
                            key.x,
                            y,
                            width=width,
                            height=height,
                            top=top,
                            total=len(lines),
                        ):
                            break
                        if 1 <= y <= _body_height(height) and lines:
                            line = self._line_at(y, top, len(lines))
                            column = max(0, key.x - 1)
                            selection = ((line, column), (line, column))
                            notice = ""
                            dirty = True
                    elif key.action == "drag" and selection is not None:
                        line = self._line_at(y, top, len(lines))
                        new_selection = (
                            selection[0],
                            (line, max(0, key.x - 1)),
                        )
                        if new_selection != selection:
                            selection = new_selection
                            dirty = True
                    elif key.action == "release" and selection is not None:
                        text = selected_text(lines, selection[0], selection[1])
                        selection = None
                        if text:
                            copy_text(text, stream=self.console.file)
                            notice = f"Copied {len(text)} characters"
                            notice_until = time.monotonic() + NOTICE_SECONDS
                        dirty = True
                else:
                    new_top, close = next_top(
                        key, top, total=len(lines), height=height
                    )
                    immediate = new_top != top
                    top = new_top
                    notice = ""
                    dirty = True
                if close:
                    break
                if dirty and (
                    immediate or time.monotonic() - last_paint >= frame_gap
                ):
                    paint()
                    dirty = False
        finally:
            screen.stop()


__all__ = [
    "AT_BOTTOM_HINT",
    "BUTTON",
    "BUTTON_WIDTH",
    "HistoryViewer",
    "MAX_TRANSCRIPT_LINES",
    "MIN_READ_SECONDS",
    "NOTICE_SECONDS",
    "PAINT_SECONDS",
    "SCROLL_HINT",
    "Transcript",
    "WHEEL_STEP",
    "clamp_top",
    "has_conversation",
    "hits_button",
    "initial_top",
    "max_top",
    "next_top",
    "pager_body",
    "pager_status",
    "reaches_bottom",
    "render_pager",
    "selected_text",
    "selection_bounds",
    "transcript_lines",
]

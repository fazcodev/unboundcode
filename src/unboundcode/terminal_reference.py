"""Read-only help box that stays on screen until Esc.

The idle prompt returns a help command to the chat loop, which shows the page
here instead of printing it into the transcript. The box suspends the frame
the same way the ``/models`` picker does, so no chat row is captured behind it.
"""

from __future__ import annotations

import sys

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.panel import Panel
from rich.text import Text

# Rows the box keeps for its border, subtitle, and the prompt below it.
ROWS_RESERVED = 5
HINT = "Esc closes · ↑/↓ scroll"


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _body_rows(console: Console, body: RenderableType, width: int) -> list[Text]:
    """The body as flat rows, so a long page can scroll in a fixed box."""

    options = console.options.update(width=width, height=None)
    rows: list[Text] = []
    for line in console.render_lines(body, options, pad=False):
        row = Text(no_wrap=True, overflow="crop")
        for segment in line:
            if segment.control:
                continue
            row.append(segment.text, segment.style)
        rows.append(row)
    return rows


def _limit(console: Console) -> int:
    return max(4, console.height - ROWS_RESERVED)


def _scroll(key: str, offset: int, limit: int, total: int) -> int:
    page = max(1, limit)
    if key == "up":
        offset -= 1
    elif key == "down":
        offset += 1
    elif key == "pgup":
        offset -= page
    elif key == "pgdn":
        offset += page
    elif key == "home":
        offset = 0
    elif key == "end":
        offset = total - limit
    return max(0, min(offset, max(0, total - limit)))


def show_reference(
    console: Console,
    title: str,
    body: RenderableType,
    *,
    hint: str = HINT,
) -> None:
    """Show *body* in a bordered box and return when the reader presses Esc."""

    if not _interactive():
        console.print(Panel(body, title=title, border_style="cyan", padding=(0, 1)))
        return
    from unboundcode.agent.terminal_frame import get_frame

    frame = get_frame()
    suspended = frame is not None and frame.active
    if suspended:
        frame.suspend()
    try:
        _show(console, title, body, hint)
    finally:
        if suspended and frame is not None and frame.suspended:
            frame.resume()


def _show(
    console: Console, title: str, body: RenderableType, hint: str
) -> None:
    from unboundcode.agent.terminal_keys import KeyReader

    width = max(24, console.width - 6)
    rows = _body_rows(console, body, width)
    total = len(rows)
    offset = 0
    limit = _limit(console)

    def render() -> Panel:
        window = rows[offset : offset + limit]
        subtitle = hint
        if total > limit:
            subtitle = f"{hint} · {offset + 1}-{offset + len(window)}/{total}"
        return Panel(
            Group(*window) if window else Text(" "),
            title=title,
            subtitle=subtitle,
            subtitle_align="left",
            border_style="cyan",
            padding=(0, 1),
        )

    with KeyReader(mouse=False) as reader:
        live = Live(
            render(),
            console=console,
            auto_refresh=False,
            transient=True,
            vertical_overflow="crop",
        )
        live.start(refresh=True)
        try:
            while True:
                key = reader.read(0.05)
                if key is None:
                    continue
                if key in ("esc", "q", "interrupt"):
                    break
                if key == "resize":
                    limit = _limit(console)
                elif key in ("up", "down", "pgup", "pgdn", "home", "end"):
                    offset = _scroll(key, offset, limit, total)
                else:
                    continue
                if key != "resize":
                    offset = max(0, min(offset, max(0, total - limit)))
                live.update(render(), refresh=True)
        finally:
            live.stop()


__all__ = ["HINT", "show_reference"]

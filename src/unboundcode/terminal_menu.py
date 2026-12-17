"""Arrow-key terminal picker shared by setup, ``/provider``, and ``/models``.

The reducer and renderer are pure and tested without a TTY; ``pick`` owns the
raw key reader and the Rich Live instance. Non-interactive shells fall back to
the numbered prompt so scripts and tests keep working.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Sequence

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

MAX_ROWS = 10
HINT = "↑/↓ choose    Enter select    Esc cancel"
HINT_SEARCH = "Type to search    ↑/↓ choose    Enter select    Esc cancel"


@dataclass(frozen=True)
class MenuItem:
    """One selectable row."""

    value: str
    label: str
    note: str = ""
    # A heading groups the rows under it (sessions by project). Arrows step
    # over it and Enter can never select it.
    selectable: bool = True
    # Optional middle column between label and note (a session's opening
    # prompt). Empty for every other menu, which keeps the old 3-column grid.
    detail: str = ""


@dataclass(slots=True)
class MenuState:
    """Everything the picker draws and the reducer changes."""

    title: str
    items: tuple[MenuItem, ...]
    index: int = 0
    query: str = ""
    searchable: bool = False
    allow_custom: bool = False
    custom_note: str = "custom value"
    hint: str = ""
    # Shown after a mouse copy, then cleared by the next key.
    notice: str = ""
    done: bool = False
    cancelled: bool = False
    result: str | None = None


def _match_key(text: str) -> str:
    """Fold a row for matching: case, spaces, hyphens, and dots do not count.

    Model ids are written with separators (``flint-v1.1``) while people type
    the display name (``Flint 1.1``), so a plain substring test finds nothing.
    """

    return "".join(char for char in text.casefold() if char.isalnum())


def filtered_items(state: MenuState) -> list[MenuItem]:
    """Rows matching the query, plus the typed custom value when allowed."""

    query = state.query.strip()
    folded = query.casefold()
    compact = _match_key(query)
    rows = list(state.items)
    if folded:

        def matches(item: MenuItem) -> bool:
            if (
                folded in item.label.casefold()
                or folded in item.value.casefold()
                or folded in item.detail.casefold()
                or folded in item.note.casefold()
            ):
                return True
            # One letter would match almost every row once separators are
            # dropped, so the folded compare needs two characters.
            if len(compact) < 2:
                return False
            haystack = _match_key(
                f"{item.label} {item.value} {item.detail} {item.note}"
            )
            return compact in haystack

        # Keep a heading only when a row under it survives the filter, so a
        # search never shows an empty group.
        rows = []
        heading: MenuItem | None = None
        for item in state.items:
            if not item.selectable:
                heading = item
                continue
            if matches(item):
                if heading is not None:
                    rows.append(heading)
                    heading = None
                rows.append(item)
        # Offer the typed value as a custom entry when nothing matches, or
        # when it already looks like a full model id. A short search prefix
        # must not add a noisy "use this" row beside real matches.
        looks_like_id = "/" in query or ":" in query
        if state.allow_custom and not any(
            item.value.casefold() == folded for item in rows
        ) and (looks_like_id or not rows):
            rows.insert(
                0,
                MenuItem(
                    value=query,
                    label=f'Use "{query}"',
                    note=state.custom_note,
                ),
            )
    return rows


def _selectable_indices(rows: Sequence[MenuItem]) -> list[int]:
    return [index for index, item in enumerate(rows) if item.selectable]


def _snap(state: MenuState, rows: Sequence[MenuItem]) -> MenuState:
    """Keep the highlight on a selectable row, preferring the nearest forward."""

    positions = _selectable_indices(rows)
    if not positions:
        return replace(state, index=0)
    if state.index in positions:
        return state
    forward = next(
        (index for index in positions if index >= state.index), positions[0]
    )
    return replace(state, index=forward)


def _step(state: MenuState, rows: Sequence[MenuItem], delta: int) -> MenuState:
    """Move the highlight by one selectable row, wrapping at either end."""

    positions = _selectable_indices(rows)
    if not positions:
        return replace(state, index=0)
    # The first arrow from a heading lands on its first row; it does not skip
    # that row as well.
    if state.index not in positions:
        return _snap(state, rows)
    position = positions.index(state.index)
    return replace(state, index=positions[(position + delta) % len(positions)])


def _clamp(state: MenuState) -> MenuState:
    rows = filtered_items(state)
    if not rows:
        return replace(state, index=0)
    index = max(0, min(len(rows) - 1, state.index))
    return _snap(replace(state, index=index), rows)


def reduce_menu_key(state: MenuState, key: str) -> MenuState:
    """Apply one key. The returned state carries ``done``, ``result``, or ``cancelled``."""

    if state.done or state.cancelled:
        return state
    if not isinstance(key, str):
        return state
    state = replace(state, notice="")
    if key in ("interrupt", "ctrl_c", "esc"):
        return replace(state, cancelled=True)

    rows = filtered_items(state)
    if key == "up":
        return _step(state, rows, -1)
    if key == "down":
        return _step(state, rows, 1)
    if key == "pageup":
        return _snap(replace(state, index=max(0, state.index - MAX_ROWS)), rows)
    if key == "pagedown":
        target = min(max(0, len(rows) - 1), state.index + MAX_ROWS)
        return _snap(replace(state, index=target), rows)
    if key == "home":
        positions = _selectable_indices(rows)
        return replace(state, index=positions[0] if positions else 0)
    if key == "end":
        positions = _selectable_indices(rows)
        return replace(state, index=positions[-1] if positions else 0)
    if key == "enter":
        if not rows or state.index >= len(rows):
            return state
        row = rows[state.index]
        if not row.selectable:
            return state
        return replace(state, done=True, result=row.value)

    if not state.searchable:
        return state
    if key in ("backspace", "ctrl_u"):
        query = "" if key == "ctrl_u" else state.query[:-1]
        return _clamp(replace(state, query=query, index=0))
    if len(key) == 1 and key.isprintable():
        return _clamp(replace(state, query=state.query + key, index=0))
    return state


def _visible(
    state: MenuState, rows: Sequence[MenuItem], limit: int = MAX_ROWS
) -> tuple[int, Sequence[MenuItem]]:
    total = len(rows)
    if total <= limit:
        return 0, rows
    start = max(0, min(state.index - limit // 2, total - limit))
    return start, rows[start : start + limit]


def render_menu(state: MenuState) -> Group:
    """Draw the title, optional search line, scrolling rows, and hint."""

    rows = filtered_items(state)
    header: list[Text] = [Text(state.title, style="bold")]
    if state.notice:
        header.append(Text(state.notice, style="dim cyan"))
    if state.searchable:
        search = Text("Search: ", style="dim")
        search.append(state.query)
        search.append("▌", style="reverse")
        header.append(search)
    if rows:
        position = f"{state.index + 1}/{len(rows)}"
    else:
        position = "0/0"

    # The detail column appears only when some row carries one (sessions),
    # so every other picker keeps its familiar three columns.
    has_detail = any(item.detail for item in rows)
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True, overflow="ellipsis")
    if has_detail:
        table.add_column(overflow="ellipsis")
    table.add_column(style="dim", overflow="ellipsis")

    def _row(marker: Text, label: Text, detail: Text, note: Text) -> tuple[Text, ...]:
        if has_detail:
            return (marker, label, detail, note)
        return (marker, label, note)

    start, visible = _visible(state, rows)
    if start > 0:
        table.add_row(*_row(Text(" "), Text("↑ more", style="dim"), Text(""), Text("")))
    for offset, item in enumerate(visible):
        index = start + offset
        selected = index == state.index
        style = "reverse" if selected else ("dim" if not item.selectable else "")
        table.add_row(
            *_row(
                Text(">" if selected and item.selectable else " ", style=style),
                Text(item.label, style=style, no_wrap=True, overflow="ellipsis"),
                Text(item.detail, style=style),
                Text(item.note, style=style),
            )
        )
    if start + len(visible) < len(rows):
        table.add_row(*_row(Text(" "), Text("↓ more", style="dim"), Text(""), Text("")))
    if not rows:
        table.add_row(*_row(Text(" "), Text("No matches.", style="dim"), Text(""), Text("")))

    hint = state.hint or (HINT_SEARCH if state.searchable else HINT)
    return Group(
        *header,
        Panel(table, title=position, border_style="cyan"),
        Text(hint, style="dim"),
    )


DeleteResult = Sequence[MenuItem] | tuple[Sequence[MenuItem], str] | None


def _delete_row(
    state: MenuState,
    on_delete: Callable[[str], DeleteResult],
) -> MenuState:
    """Delete the highlighted row and redraw the rows the callback returns.

    The callback may also return a short notice shown under the title, so a
    refusal or a delete result is visible inside the open picker.
    """

    rows = filtered_items(state)
    if not rows or state.index >= len(rows):
        return state
    row = rows[state.index]
    if not row.selectable:
        return state
    outcome = on_delete(row.value)
    if outcome is None:
        return state
    notice = ""
    if (
        isinstance(outcome, tuple)
        and len(outcome) == 2
        and isinstance(outcome[1], str)
    ):
        updated, notice = outcome
    else:
        updated = outcome
    new_state = _clamp(replace(state, items=tuple(updated)))
    if notice:
        new_state = replace(new_state, notice=notice)
    return new_state


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _mouse_selection_available() -> bool:
    """Console-buffer selection is a Windows path; others keep native drag."""

    return os.name == "nt"


def _menu_lines(console: Console, state: MenuState) -> list[Text]:
    """Render one menu frame as rows a drag can restyle in place.

    The console-attribute overlay used for other surfaces is not reliable in
    terminals that keep their own buffer: the attributes change, the picture
    does not. Styling the rows the menu prints itself shows on every terminal.
    """

    options = console.options.update(height=None)
    rows: list[Text] = []
    for line in console.render_lines(render_menu(state), options, pad=True):
        row = Text(no_wrap=True, overflow="crop")
        for segment in line:
            if segment.control:
                continue
            row.append(segment.text, segment.style)
        rows.append(row)
    return rows


def _reverse_span(row: Text, start: int, end: int) -> Text:
    """Copy ``row`` with the characters from ``start`` to ``end`` reversed."""

    length = len(row.plain)
    start = max(0, min(length, start))
    end = max(start, min(length, end))
    if end <= start:
        return row
    styled = row.copy()
    styled.stylize("reverse", start, end)
    return styled


def _paint_drag(
    rows: Sequence[Text],
    span: tuple[tuple[int, int], tuple[int, int]] | None,
) -> list[Text]:
    """The menu rows with a drag shown in reverse video."""

    if span is None:
        return list(rows)
    (row1, col1), (row2, col2) = span
    if (row2, col2) < (row1, col1):
        (row1, col1), (row2, col2) = (row2, col2), (row1, col1)
    painted: list[Text] = []
    for index, row in enumerate(rows):
        if row1 <= index <= row2:
            left = col1 if index == row1 else 0
            right = col2 if index == row2 else len(row.plain)
            row = _reverse_span(row, left, right)
        painted.append(row)
    return painted


def _menu_cell(
    x: int, y: int, cursor_row: int | None, height: int
) -> tuple[int, int] | None:
    """The (row, column) a mouse event points at inside the painted menu."""

    from unboundcode.agent.terminal_text import block_row

    row = block_row(y, cursor_row, height)
    if row is None or not 0 <= row < height:
        return None
    return row, max(0, x - 1)


def _pick_numbered(
    console: Console,
    title: str,
    items: Sequence[MenuItem],
    default: int,
    *,
    allow_custom: bool,
) -> str | None:
    """Fallback for a non-interactive shell; keeps the old numbered contract."""

    rows = [item for item in items if item.selectable]
    default = max(1, min(default, len(rows))) if rows else 1
    console.print(f"[bold]{title}[/bold]")
    for index, item in enumerate(rows, 1):
        detail = f"  {item.detail}" if item.detail else ""
        note = f"  [dim]{item.note}[/dim]" if item.note else ""
        console.print(f"  {index}. {item.label}{detail}{note}")
    if allow_custom:
        console.print(f"  {len(rows) + 1}. [dim]Enter a custom value[/dim]")
    choices = [str(index) for index in range(1, len(rows) + 1)]
    if allow_custom:
        choices.append(str(len(rows) + 1))
    if not choices:
        picked = Prompt.ask("Custom value", default="")
        return picked or None
    choice = Prompt.ask("Select", choices=choices, default=str(default))
    index = int(choice)
    if allow_custom and index == len(rows) + 1:
        picked = Prompt.ask("Custom value", default="")
        return picked or None
    return rows[index - 1].value


def pick(
    console: Console,
    title: str,
    items: Sequence[MenuItem],
    *,
    default: str | None = None,
    searchable: bool = False,
    allow_custom: bool = False,
    custom_note: str = "custom value",
    hint: str = "",
    on_delete: Callable[[str], DeleteResult] | None = None,
    stop: threading.Event | None = None,
) -> str | None:
    """Let the user choose with arrow keys; return the value or ``None``.

    ``on_delete`` turns the Delete key into an action on the highlighted row;
    it returns the rows to show next (or ``None`` to leave the list alone).
    """

    rows = tuple(items)
    default_index = next(
        (index for index, item in enumerate(rows) if item.value == default), 0
    )
    if not rows and not allow_custom:
        return None
    if not _interactive():
        return _pick_numbered(
            console, title, rows, default_index + 1, allow_custom=allow_custom
        )

    state = _clamp(
        MenuState(
            title=title,
            items=rows,
            index=default_index,
            searchable=searchable,
            allow_custom=allow_custom,
            custom_note=custom_note,
            hint=hint,
        )
    )
    # A Live menu writes through console.file. With the always-on chat frame
    # that file is the capture proxy, so the menu would be drawn into the chat
    # and the user would see nothing. Leave the frame for the picker.
    from unboundcode.agent.terminal_frame import get_frame

    frame = get_frame()
    suspended = frame is not None and frame.active
    if suspended:
        frame.suspend()
    try:
        # Imported lazily: onboarding imports this module, and the agent
        # package imports onboarding transitively.
        from unboundcode.agent.terminal_clipboard import copy_text
        from unboundcode.agent.terminal_keys import KeyReader, MouseEvent
        from unboundcode.agent.terminal_screen import ScreenSelection

        # A menu is a short screen of plain text. On Windows, request mouse
        # reports and copy on release; elsewhere leave tracking off so the
        # terminal's own drag-to-select and clipboard keep working.
        custom_mouse = _mouse_selection_available()
        with KeyReader(mouse=custom_mouse) as reader:
            # The menu paints its own reverse-video drag, so the console
            # attribute overlay stays off: in a terminal that repaints from its
            # own buffer it changed nothing on screen.
            selection = (
                ScreenSelection(paint_highlight=False) if custom_mouse else None
            )
            # ``rows`` is the menu items; the drawn lines are ``lines`` so the
            # numbered fallback below still gets the items it expects.
            lines = _menu_lines(console, state)[: max(1, console.height)]
            highlight: tuple[tuple[int, int], tuple[int, int]] | None = None
            anchor_cell: tuple[int, int] | None = None
            live = Live(
                Group(*_paint_drag(lines, highlight)),
                console=console,
                auto_refresh=False,
                transient=True,
                vertical_overflow="crop",
            )

            def repaint() -> None:
                live.update(Group(*_paint_drag(lines, highlight)), refresh=True)

            def reload() -> None:
                nonlocal lines, highlight
                lines = _menu_lines(console, state)[: max(1, console.height)]
                highlight = None

            live.start(refresh=True)
            try:
                while not state.done and not state.cancelled:
                    if stop is not None and stop.is_set():
                        break
                    key = reader.read(0.05)
                    if key is None:
                        continue
                    if isinstance(key, MouseEvent):
                        if selection is None:
                            continue
                        if key.action == "press" and key.button == 0:
                            selection.press(key.x, key.y)
                            anchor_cell = _menu_cell(
                                key.x, key.y, key.cursor_row, len(lines)
                            )
                            highlight = None
                        elif key.action == "drag":
                            selection.drag(key.x, key.y)
                            cell = _menu_cell(
                                key.x, key.y, key.cursor_row, len(lines)
                            )
                            if anchor_cell is not None and cell is not None:
                                highlight = (anchor_cell, cell)
                                repaint()
                        elif key.action == "release":
                            copied = selection.release(key.x, key.y)
                            anchor_cell = None
                            highlight = None
                            if copied:
                                ok = copy_text(copied, stream=console.file)
                                state = replace(
                                    state,
                                    notice=(
                                        f"Copied {len(copied)} characters"
                                        if ok
                                        else "Clipboard unavailable"
                                    ),
                                )
                                reload()
                            repaint()
                        continue
                    if key == "delete" and on_delete is not None:
                        state = _delete_row(state, on_delete)
                        reload()
                        repaint()
                        continue
                    state = reduce_menu_key(state, key)
                    reload()
                    repaint()
            finally:
                live.stop()
    except Exception:  # noqa: BLE001 - fall back instead of breaking setup
        return _pick_numbered(
            console, title, rows, default_index + 1, allow_custom=allow_custom
        )
    finally:
        if suspended and frame is not None and frame.suspended:
            frame.resume()
    return state.result


__all__ = [
    "HINT",
    "MAX_ROWS",
    "MenuItem",
    "MenuState",
    "filtered_items",
    "pick",
    "reduce_menu_key",
    "render_menu",
]

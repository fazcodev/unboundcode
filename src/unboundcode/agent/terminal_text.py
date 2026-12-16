"""Map between text indices and terminal cells for the prompt line.

The layout is computed from raw characters so tabs, wide characters and
newlines keep exact source offsets. Rows stay contiguous slices of the draft:
styling, click-to-caret and row scrolling all share the same cached layout.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

CARET = "▌"
TAB_SIZE = 8
SCROLLBAR_TRACK = "│"
SCROLLBAR_THUMB = "█"


@dataclass(frozen=True, slots=True)
class LayoutRow:
    """One wrapped display row and the raw span it shows."""

    plain: str
    start: int
    end: int
    col: int


def _console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=max(1, width),
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
    )


def _char_width(char: str, column: int) -> int:
    if char == "\t":
        return TAB_SIZE - (column % TAB_SIZE)
    return cell_len(char) or 1


@lru_cache(maxsize=16)
def _layout_model(text: str, width: int) -> tuple[LayoutRow, ...]:
    width = max(1, width)
    rows: list[LayoutRow] = []
    line_start = 0
    length = len(text)
    while True:
        newline = text.find("\n", line_start)
        if newline == -1:
            line_end = length
            next_start: int | None = None
        else:
            line_end = newline
            next_start = newline + 1
        line = text[line_start:line_end]
        tokens: list[tuple[int, str, int, int, bool]] = []
        column = 0
        for offset, char in enumerate(line):
            raw = line_start + offset
            if char == "\t":
                span = TAB_SIZE - (column % TAB_SIZE)
                display = " " * span
            else:
                span = cell_len(char) or 1
                display = char
            tokens.append(
                (raw, display, span, column, char.isspace() and char != "\r")
            )
            column += span
        if not tokens:
            rows.append(LayoutRow("", line_start, line_start, 0))
        else:
            index = 0
            count = len(tokens)
            while index < count:
                used = 0
                end = index
                while end < count:
                    span = tokens[end][2]
                    if end > index and used + span > width:
                        break
                    used += span
                    end += 1
                if end < count:
                    first_text = next(
                        (
                            pos
                            for pos in range(index, end)
                            if not tokens[pos][4]
                        ),
                        None,
                    )
                    if first_text is not None:
                        for pos in range(end - 1, first_text, -1):
                            if tokens[pos][4]:
                                end = pos + 1
                                break
                plain = "".join(token[1] for token in tokens[index:end])
                rows.append(
                    LayoutRow(
                        plain,
                        tokens[index][0],
                        tokens[end - 1][0] + 1,
                        tokens[index][3],
                    )
                )
                index = end
        if next_start is None:
            break
        line_start = next_start
    if not rows:
        rows.append(LayoutRow("", 0, 0, 0))
    return tuple(rows)


def layout_text(text: str, width: int) -> tuple[LayoutRow, ...]:
    """Cached display rows for ``text`` (tabs expanded, newlines split)."""

    return _layout_model(text, max(1, width))


def layout_rows(
    text: str, prefix: str, width: int
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Wrapped display rows and raw start offsets for ``prefix + text``."""

    combined = prefix + text
    rows = layout_text(combined, width)
    return (
        tuple(row.plain for row in rows),
        tuple(row.start for row in rows),
    )


def locate_row(
    rows: tuple[LayoutRow, ...], index: int
) -> tuple[int, LayoutRow]:
    """The row a caret at raw ``index`` belongs to."""

    chosen_index = 0
    chosen = rows[0]
    for offset, row in enumerate(rows):
        if row.start <= index <= row.end:
            chosen_index = offset
            chosen = row
    return chosen_index, chosen


def display_column(text: str, row: LayoutRow, index: int) -> int:
    """Display cells from ``row.start`` to ``index`` inside ``row``."""

    index = max(row.start, min(row.end, index))
    column = row.col
    result = 0
    for char in text[row.start:index]:
        span = _char_width(char, column)
        column += span
        result += span
    return result


def caret_cell(
    text: str, index: int, *, prefix: str, width: int
) -> tuple[int, int]:
    """Visual ``(row, column)`` of the caret at ``index``."""

    index = max(0, min(len(text), index))
    combined = prefix + text
    rows = layout_text(combined, width)
    wanted = len(prefix) + index
    row_index, row = locate_row(rows, wanted)
    return row_index, display_column(combined, row, wanted)


def caret_row_count(
    text: str, index: int, *, prefix: str, width: int
) -> tuple[int, int]:
    """Painted row the caret sits on, and how many rows the text wraps to."""

    index = max(0, min(len(text), index))
    combined = prefix + text
    rows = layout_text(combined, width)
    row_index, _row = locate_row(rows, len(prefix) + index)
    return row_index, len(rows)


def index_at_cell(
    text: str,
    row: int,
    column: int,
    *,
    prefix: str,
    width: int,
) -> int:
    """Raw text index nearest to a clicked cell inside the prompt layout."""

    combined = prefix + text
    rows = layout_text(combined, width)
    row = max(0, min(row, len(rows) - 1))
    source = rows[row]
    best_raw = source.start
    best_distance = abs(column)
    cells = 0
    raw = source.start
    for char in combined[source.start : source.end]:
        distance = abs(cells - column)
        if distance < best_distance:
            best_distance = distance
            best_raw = raw
        span = _char_width(char, source.col + cells)
        cells += span
        raw += 1
    distance = abs(cells - column)
    if distance < best_distance:
        best_raw = raw
    return max(0, min(len(text), best_raw - len(prefix)))


def move_caret_row(
    text: str, index: int, delta: int, *, prefix: str, width: int
) -> int:
    """Index one painted row up or down, keeping the caret's column."""

    index = max(0, min(len(text), index))
    if delta == 0:
        return index
    combined = prefix + text
    rows = layout_text(combined, width)
    wanted = len(prefix) + index
    row_index, source = locate_row(rows, wanted)
    column = display_column(combined, source, wanted)
    target = row_index + delta
    if target < 0 or target >= len(rows):
        return index
    return index_at_cell(text, target, column, prefix=prefix, width=width)


def clamp_index(text: str, column: int, *, prefix_cells: int) -> int:
    """Index for a click on a single-line, unwrapped draft."""

    return max(0, min(len(text), column - prefix_cells))


def block_row(
    y: int, cursor_row: int | None, height: int
) -> int | None:
    """Row inside a live block whose painted bottom is at ``cursor_row``.

    ``y`` and ``cursor_row`` are in the same console coordinates. A host can
    leave the cursor on the last painted line or on the line just below it,
    depending on how the live render ends, so both anchors are tried and the
    first one that lands inside the block wins. Without a cursor position there
    is nothing to anchor to and the click cannot be placed.
    """

    if height <= 0 or cursor_row is None:
        return None
    rows = (y - (cursor_row - height + 1), y - (cursor_row - height))
    for row in rows:
        if 0 <= row < height:
            return row
    return rows[0]


def window_top(row: int, total: int, limit: int) -> int:
    """First visible row that keeps ``row`` inside a ``limit``-row window."""

    if limit <= 0:
        return 0
    start = max(0, row - limit + 1)
    return max(0, min(start, max(0, total - limit)))


def sticky_top(previous: int, row: int, total: int, limit: int) -> int:
    """Window top that moves only when ``row`` leaves the previous window."""

    if limit <= 0:
        return 0
    top = max(0, min(previous, max(0, total - limit)))
    if row < top:
        top = row
    elif row >= top + limit:
        top = row - limit + 1
    return max(0, min(top, max(0, total - limit)))


def scrollbar_marks(top: int, total: int, view: int) -> list[str]:
    """Track/thumb cells for a window of ``view`` rows over ``total`` rows."""

    if view <= 0:
        return []
    if total <= view:
        return [""] * view
    max_top = max(0, total - view)
    top = max(0, min(top, max_top))
    thumb = max(1, min(view, round(view * view / total)))
    travel = max(0, view - thumb)
    start = round(top / max_top * travel) if max_top else 0
    return [
        SCROLLBAR_THUMB if start <= offset < start + thumb else SCROLLBAR_TRACK
        for offset in range(view)
    ]


def scrollbar_top_for_row(offset: int, total: int, view: int) -> int:
    """Scroll top for a click at ``offset`` in the scrollbar column."""

    if view <= 0 or total <= view:
        return 0
    offset = max(0, min(view - 1, offset))
    fraction = offset / max(1, view - 1)
    return round(fraction * max(0, total - view))


def box_row(
    row: Text, content_width: int, bar: str = ""
) -> Text:
    """Fit one box row to the exact inner width and paint its bar cell."""

    area = max(0, content_width - 2)
    fitted = row.copy()
    fitted.truncate(area, overflow="crop")
    missing = max(0, area - cell_len(fitted.plain))
    if missing:
        fitted.append(" " * missing)
    fitted.append(" ")
    if bar == SCROLLBAR_THUMB:
        fitted.append(SCROLLBAR_THUMB, style="bold cyan")
    elif bar == SCROLLBAR_TRACK:
        fitted.append(SCROLLBAR_TRACK, style="dim")
    else:
        fitted.append(" ")
    return fitted


__all__ = [
    "CARET",
    "LayoutRow",
    "SCROLLBAR_THUMB",
    "SCROLLBAR_TRACK",
    "TAB_SIZE",
    "block_row",
    "box_row",
    "caret_cell",
    "caret_row_count",
    "clamp_index",
    "display_column",
    "index_at_cell",
    "layout_rows",
    "layout_text",
    "locate_row",
    "move_caret_row",
    "scrollbar_marks",
    "scrollbar_top_for_row",
    "sticky_top",
    "window_top",
]

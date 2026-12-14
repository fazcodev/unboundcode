"""Map between text indices and terminal cells for the prompt line.

The measurement uses Rich itself, so the caret the user sees and the cell a
mouse click lands on are computed with the same wrapping rules. ``prefix`` is
the visible prompt prefix (for example ``"You › "``); it is rendered before the
text and shifts every cell to the right.
"""

from __future__ import annotations

import io

from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

CARET = "▌"


def _console(width: int) -> Console:
    return Console(
        file=io.StringIO(),
        width=max(1, width),
        color_system=None,
        force_terminal=False,
        legacy_windows=False,
    )


def _caret_line(text: str, index: int, prefix: str) -> Text:
    """The prompt line with the caret glyph at ``index``."""

    index = max(0, min(len(text), index))
    line = Text(prefix)
    line.append(text[:index])
    line.append(CARET)
    line.append(text[index:])
    return line


def split_rows(line: Text, *, width: int) -> list[Text]:
    """Split a prompt line into the rows the console paints.

    Rich does the wrapping, so the rows match :func:`caret_cell` and
    :func:`index_at_cell` exactly.
    """

    width = max(1, width)
    console = _console(width)
    rendered = console.render_lines(
        line, console.options.update(width=width), pad=False
    )
    rows: list[Text] = []
    for segments in rendered:
        row = Text()
        for segment in segments:
            row.append(segment.text, style=segment.style or "")
        rows.append(row)
    return rows or [Text()]


def window_top(row: int, total: int, limit: int) -> int:
    """First visible row that keeps ``row`` inside a ``limit``-row window."""

    if limit <= 0:
        return 0
    start = max(0, row - limit + 1)
    return max(0, min(start, max(0, total - limit)))


def move_caret_row(
    text: str, index: int, delta: int, *, prefix: str, width: int
) -> int:
    """Index one painted row up or down, keeping the caret's column."""

    index = max(0, min(len(text), index))
    if delta == 0:
        return index
    row, column = _caret_cell(text, index, prefix, width)
    rows = split_rows(_caret_line(text, index, prefix), width=width)
    target = row + delta
    if target < 0 or target >= len(rows):
        return index
    return index_at_cell(text, target, column, prefix=prefix, width=width)


def _caret_cell(
    text: str, index: int, prefix: str, width: int
) -> tuple[int, int]:
    """Cell of the caret glyph in the exact rendered prompt."""

    width = max(1, width)
    index = max(0, min(len(text), index))
    line = _caret_line(text, index, prefix)
    console = _console(width)
    lines = console.render_lines(line, console.options.update(width=width), pad=False)
    for row, segments in enumerate(lines):
        column = 0
        for segment in segments:
            marker = segment.text.find(CARET)
            if marker >= 0:
                return row, column + cell_len(segment.text[:marker])
            column += segment.cell_length
    # An empty render cannot happen (the caret is always one cell), but a
    # defensive fallback keeps a click from crashing the prompt.
    return 0, len(prefix)


def caret_cell(text: str, index: int, *, prefix: str, width: int) -> tuple[int, int]:
    """Visual ``(row, column)`` of the caret at ``index``."""

    return _caret_cell(text, index, prefix, width)


def _after(
    position: tuple[int, int], target: tuple[int, int]
) -> bool:
    return position > target


def index_at_cell(
    text: str,
    row: int,
    column: int,
    *,
    prefix: str,
    width: int,
) -> int:
    """Index nearest to a clicked cell inside the prompt block.

    Caret positions are ordered, so a binary search finds the last index whose
    cell is at or before the click. The neighbouring index wins when the click
    is closer to it.
    """

    if not text:
        return 0
    target = (max(0, row), max(0, column))
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if _after(_caret_cell(text, middle, prefix, width), target):
            high = middle - 1
        else:
            low = middle
    best = low
    if best < len(text):
        current = _caret_cell(text, best, prefix, width)
        following = _caret_cell(text, best + 1, prefix, width)
        if _distance(following, target) < _distance(current, target):
            best += 1
    return best


def _distance(position: tuple[int, int], target: tuple[int, int]) -> tuple[int, int]:
    row, column = position
    target_row, target_column = target
    return (abs(row - target_row), abs(column - target_column))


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


__all__ = [
    "CARET",
    "block_row",
    "caret_cell",
    "clamp_index",
    "index_at_cell",
    "move_caret_row",
    "split_rows",
    "window_top",
]

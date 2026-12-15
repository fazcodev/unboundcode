"""Map between text indices and terminal cells for the prompt line.

The measurement uses Rich itself, so the caret the user sees and the cell a
mouse click lands on are computed with the same wrapping rules. ``prefix`` is
the visible prompt prefix (for example ``"You › "``); it is rendered before the
text and shifts every cell to the right.

Performance: a long paste used to cost a full Rich render per measurement —
dozens per scroll keypress (``index_at_cell`` binary-searched with a render
per probe), which made scrolling a large prompt feel hung. The layout is now
computed once per (text, width) with a single ``Text.wrap`` pass and cached;
caret cells and click indices are derived from the wrapped lines' offsets in
O(rows + line) instead of O(renders × text).
"""

from __future__ import annotations

import io
from functools import lru_cache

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


@lru_cache(maxsize=8)
def _layout(text: str, prefix: str, width: int) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Wrapped rows of ``prefix + text`` and each row's start offset.

    One ``Text.wrap`` pass (Rich's own word wrap, so rows match the render
    exactly). Rows are plain strings; offsets index into ``prefix + text``
    by character. Tabs expand to 8 inside wrap, exactly as the render does.
    """

    width = max(1, width)
    combined = prefix + text
    lines = Text(combined).wrap(_console(width), width)
    rows = tuple(line.plain for line in lines) or ("",)
    offsets: list[int] = []
    position = 0
    for row in rows:
        offsets.append(position)
        position += len(row)
    return rows, tuple(offsets)


def _rows_and_offsets(
    text: str, prefix: str, width: int
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    return _layout(text, prefix, width)


def layout_rows(
    text: str, prefix: str, width: int
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Wrapped rows and start offsets for ``prefix + text`` (cached)."""

    return _rows_and_offsets(text, prefix, width)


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


def _cell_of_offset(offset: int, rows: tuple[str, ...], offsets: tuple[int, ...]) -> tuple[int, int]:
    """(row, column) of character offset ``offset`` in the wrapped layout."""

    for index, start in enumerate(offsets):
        end = start + len(rows[index])
        if offset < end or index == len(rows) - 1:
            return index, cell_len(rows[index][: max(0, offset - start)])
    return 0, 0


def caret_cell(text: str, index: int, *, prefix: str, width: int) -> tuple[int, int]:
    """Visual ``(row, column)`` of the caret at ``index``."""

    index = max(0, min(len(text), index))
    rows, offsets = _rows_and_offsets(text, prefix, width)
    # The caret glyph sits at text offset `index`, i.e. combined offset
    # len(prefix) + index. A caret at a row boundary belongs to the row it
    # starts (Rich paints the glyph there), except at the very end.
    return _cell_of_offset(len(prefix) + index, rows, offsets)


def caret_row_count(text: str, index: int, *, prefix: str, width: int) -> tuple[int, int]:
    """Painted row the caret sits on, and how many rows the text wraps onto."""

    rows, _offsets = _rows_and_offsets(text, prefix, width)
    row, _column = caret_cell(text, index, prefix=prefix, width=width)
    return row, len(rows)


def move_caret_row(
    text: str, index: int, delta: int, *, prefix: str, width: int
) -> int:
    """Index one painted row up or down, keeping the caret's column."""

    index = max(0, min(len(text), index))
    if delta == 0:
        return index
    rows, offsets = _rows_and_offsets(text, prefix, width)
    row, column = _cell_of_offset(len(prefix) + index, rows, offsets)
    target = row + delta
    if target < 0 or target >= len(rows):
        return index
    return index_at_cell(text, target, column, prefix=prefix, width=width)


def index_at_cell(
    text: str,
    row: int,
    column: int,
    *,
    prefix: str,
    width: int,
) -> int:
    """Index nearest to a clicked cell inside the prompt block."""

    if not text:
        return 0
    rows, offsets = _rows_and_offsets(text, prefix, width)
    row = max(0, min(row, len(rows) - 1))
    line = rows[row]
    start = offsets[row]
    # Walk the row's characters once: find the index whose caret cell is at
    # or just past the click column, preferring the nearer neighbour (the
    # same tie-break the old binary search used).
    best_offset = start
    best_distance: tuple[int, int] | None = None
    cells = 0
    for position, char in enumerate(line):
        char_width = cell_len(char) or 1
        distance = (0, abs(cells - column))
        if best_distance is None or distance < best_distance:
            best_distance = distance
            best_offset = start + position
        cells += char_width
        if cells > column:
            # The next index's caret is at `cells`; it wins only if nearer.
            if abs(cells - column) < (best_distance[1] if best_distance else 0):
                best_offset = start + position + 1
            break
    else:
        # Clicked past the row's end: the row's last index (or the text end).
        if column >= cells:
            best_offset = start + len(line)
    # Convert combined offset -> text index (prefix occupies the head).
    return max(0, min(len(text), best_offset - len(prefix)))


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
    "caret_row_count",
    "clamp_index",
    "index_at_cell",
    "layout_rows",
    "move_caret_row",
    "split_rows",
    "window_top",
]

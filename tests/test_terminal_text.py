"""Click-to-caret mapping uses the same wrapping as the rendered prompt."""

from __future__ import annotations

from unboundcode.agent.terminal_text import (
    block_row,
    caret_cell,
    clamp_index,
    index_at_cell,
)

PREFIX = "You › "


def test_caret_starts_after_the_prompt_prefix() -> None:
    assert caret_cell("abc", 0, prefix=PREFIX, width=80) == (0, 6)
    assert caret_cell("abc", 3, prefix=PREFIX, width=80) == (0, 9)


def test_clicking_the_prefix_goes_to_the_start() -> None:
    assert index_at_cell("hello world", 0, 0, prefix=PREFIX, width=80) == 0
    assert index_at_cell("hello world", 0, 6, prefix=PREFIX, width=80) == 0


def test_clicking_inside_the_text_finds_the_character() -> None:
    text = "hello world"
    for index in range(len(text) + 1):
        row, column = caret_cell(text, index, prefix=PREFIX, width=80)
        assert index_at_cell(text, row, column, prefix=PREFIX, width=80) == index


def test_clicking_past_the_end_puts_the_caret_at_the_end() -> None:
    text = "short"
    assert index_at_cell(text, 0, 79, prefix=PREFIX, width=80) == len(text)


def test_wrapped_text_round_trips_a_caret() -> None:
    text = "alpha beta gamma delta epsilon zeta eta theta"
    for index in range(len(text) + 1):
        row, column = caret_cell(text, index, prefix=PREFIX, width=20)
        nearest = index_at_cell(text, row, column, prefix=PREFIX, width=20)
        # Wrapped cells can be shared by two indices; the mapping must stay
        # within one character of the caret the user aimed at.
        assert abs(nearest - index) <= 1


def test_single_line_click_clamps_to_the_draft() -> None:
    assert clamp_index("hello", 0, prefix_cells=16) == 0
    assert clamp_index("hello", 19, prefix_cells=16) == 3
    assert clamp_index("hello", 99, prefix_cells=16) == 5


def test_block_row_anchors_on_the_cursor_line() -> None:
    # A three-row block ends on row 10, so row 8 is its first row.
    assert block_row(10, 10, 3) == 2
    assert block_row(8, 10, 3) == 0


def test_block_row_tolerates_a_cursor_one_past_the_block() -> None:
    # Some hosts leave the cursor on the line after the live render, so a
    # click on the block's last row would fall one row above its top. The
    # shifted anchor still lands inside the block.
    assert block_row(8, 11, 3) == 0
    assert block_row(11, 11, 3) == 2


def test_block_row_needs_a_cursor_position() -> None:
    assert block_row(10, None, 3) is None
    assert block_row(10, 10, 0) is None


def test_layout_offsets_track_the_source_text() -> None:
    """Regression: Rich's wrap drops the breaking space at most wraps, so
    cumulative-length offsets drifted by one per wrap — caret rows, click
    mapping, and rendered row slices all shifted on long text (rows looked
    misaligned and the last row could fall out of the window). Every row
    must be the exact slice at its offset."""
    from unboundcode.agent.terminal_text import layout_rows

    text = " ".join(f"word{index}" for index in range(200))
    rows, offsets = layout_rows(text, "", 69)
    assert len(rows) > 10
    for row, offset in zip(rows, offsets):
        assert text[offset : offset + len(row)] == row


def test_large_text_measurement_stays_fast() -> None:
    """Regression: every measurement used to re-render the whole draft
    through Rich (dozens of renders per scroll keypress), so scrolling a
    large paste took ~400ms per key. The cached layout must keep the
    scroll/click path in the low milliseconds regardless of draft size."""

    import time

    from unboundcode.agent.terminal_text import (
        caret_row_count,
        move_caret_row,
    )

    text = " ".join(f"word{index}" for index in range(6000))
    assert len(text) > 50_000
    # Warm the layout cache, then time a full scroll step + click mapping.
    caret_row_count(text, len(text), prefix=PREFIX, width=80)
    start = time.perf_counter()
    for _ in range(20):
        caret_row_count(text, len(text), prefix=PREFIX, width=80)
        move_caret_row(text, len(text), -1, prefix=PREFIX, width=80)
        index_at_cell(text, 100, 40, prefix=PREFIX, width=80)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.5, f"scroll measurements took {elapsed:.2f}s for 20 rounds"


def test_tabs_and_blank_lines_keep_exact_source_mapping() -> None:
    from unboundcode.agent.terminal_text import layout_text

    text = "a\tb\n\nc"
    rows = layout_text(text, 20)
    assert [row.plain for row in rows] == ["a       b", "", "c"]
    assert [(row.start, row.end) for row in rows] == [(0, 3), (4, 4), (5, 6)]
    for index in range(len(text) + 1):
        row, column = caret_cell(text, index, prefix="", width=20)
        assert index_at_cell(text, row, column, prefix="", width=20) == index

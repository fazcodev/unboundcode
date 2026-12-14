"""Drag selection over terminal text."""

from __future__ import annotations

from unboundcode.agent import terminal_screen
from unboundcode.agent.terminal_screen import ScreenSelection, normalize, selection_text

GRID = [
    "hello world and more",
    "second line here",
    "third",
]


def _read(row: int, start: int, end: int | None) -> str:
    line = GRID[row - 1]
    stop = len(line) if end is None else min(len(line), end)
    return line[start - 1 : stop]


def test_normalize_orders_cells_in_reading_order() -> None:
    assert normalize((5, 3), (2, 1)) == ((2, 1), (5, 3))
    assert normalize((2, 1), (5, 3)) == ((2, 1), (5, 3))


def test_selection_text_uses_both_corners() -> None:
    assert selection_text((7, 1), (11, 1), _read) == "world"
    assert selection_text((8, 1), (6, 2), _read) == "orld and more\nsecond"
    assert selection_text((1, 1), (99, 3), _read) == "\n".join(GRID)


def test_selection_text_trims_padding_and_blank_edges() -> None:
    grid = ["     ", "  hi  ", "     "]

    def read(row: int, start: int, end: int | None) -> str:
        return grid[row - 1][start - 1 :]

    assert selection_text((1, 1), (8, 3), read) == "  hi"


def test_a_click_without_a_drag_does_not_copy(monkeypatch) -> None:
    selection = ScreenSelection()
    selection.press(4, 2)
    assert selection.release(4, 2) is None


def test_drag_selection_returns_text(monkeypatch) -> None:
    monkeypatch.setattr(terminal_screen, "_read_row", _read)
    selection = ScreenSelection()
    selection.press(7, 1)
    selection.drag(11, 1)
    assert selection.release(11, 1) == "world"
    # The selection is consumed, so a stray release copies nothing.
    assert selection.release(12, 1) is None


def test_a_surface_that_draws_its_own_highlight_skips_the_overlay(
    monkeypatch,
) -> None:
    """The framed chat paints reverse-video rows, so the overlay stays off."""

    monkeypatch.setattr(terminal_screen, "_read_row", _read)
    selection = ScreenSelection(paint_highlight=False)
    painted: list[tuple[int, int]] = []
    monkeypatch.setattr(
        selection._highlight, "paint", lambda x, y: painted.append((x, y))
    )
    cleared: list[bool] = []
    monkeypatch.setattr(
        selection._highlight, "clear", lambda: cleared.append(True)
    )

    selection.press(7, 1)
    selection.drag(11, 1)
    assert selection.release(11, 1) == "world"
    assert painted == []
    assert cleared == []

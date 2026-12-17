from __future__ import annotations

from collections import deque
from io import StringIO

from rich.console import Console

from unboundcode import terminal_menu
from unboundcode.terminal_menu import (
    MenuItem,
    MenuState,
    filtered_items,
    pick,
    reduce_menu_key,
)

ITEMS = (
    MenuItem("openai", "OpenAI", "key set"),
    MenuItem("anthropic", "Anthropic", "no key"),
    MenuItem("openrouter", "OpenRouter", "key set"),
)


def _state(**kwargs):
    return MenuState(title="Pick", items=ITEMS, **kwargs)


def test_arrow_keys_wrap_and_enter_selects() -> None:
    state = _state()
    state = reduce_menu_key(state, "down")
    assert state.index == 1
    assert not state.done
    state = reduce_menu_key(state, "up")
    state = reduce_menu_key(state, "up")
    assert state.index == 2
    state = reduce_menu_key(state, "enter")
    assert state.done
    assert state.result == "openrouter"


def test_escape_cancels_without_a_result() -> None:
    state = reduce_menu_key(_state(), "esc")
    assert state.cancelled
    assert state.result is None


def test_search_filters_rows_and_resets_the_index() -> None:
    state = _state(searchable=True, index=2)
    for char in "open":
        state = reduce_menu_key(state, char)
    rows = filtered_items(state)
    assert [item.value for item in rows] == ["openai", "openrouter"]
    assert state.index == 0
    state = reduce_menu_key(state, "enter")
    assert state.result == "openai"


def test_custom_value_is_offered_only_when_no_row_matches() -> None:
    state = _state(searchable=True, allow_custom=True)
    for char in "open":
        state = reduce_menu_key(state, char)
    assert not any(item.value == "open" for item in filtered_items(state))

    state = _state(searchable=True, allow_custom=True)
    for char in "openai/new-model":
        state = reduce_menu_key(state, char)
    rows = filtered_items(state)
    assert rows[0].value == "openai/new-model"
    assert rows[0].label.startswith('Use "openai/new-model"')
    state = reduce_menu_key(state, "enter")
    assert state.result == "openai/new-model"


def test_backspace_keeps_the_query_in_range() -> None:
    state = _state(searchable=True)
    state = reduce_menu_key(state, "z")
    assert filtered_items(state) == []
    state = reduce_menu_key(state, "backspace")
    assert state.query == ""
    assert len(filtered_items(state)) == 3
    assert state.index == 0


def test_non_searchable_menu_ignores_printable_keys() -> None:
    state = reduce_menu_key(_state(), "a")
    assert state.query == ""
    assert state.index == 0


HEADED = (
    MenuItem("", "── ~/one ──", selectable=False),
    MenuItem("agent:main:aaa", "aaa", "3 msgs"),
    MenuItem("", "── ~/two ──", selectable=False),
    MenuItem("agent:main:bbb", "bbb", "5 msgs"),
)


def test_arrows_step_over_group_headings_and_wrap() -> None:
    state = MenuState(title="Sessions", items=HEADED)
    # The first row is a heading, so the initial highlight must land below it.
    state = reduce_menu_key(state, "down")
    assert state.index == 1
    state = reduce_menu_key(state, "down")
    assert state.index == 3
    state = reduce_menu_key(state, "down")
    assert state.index == 1
    state = reduce_menu_key(state, "enter")
    assert state.done and state.result == "agent:main:aaa"


def test_a_heading_can_never_be_selected() -> None:
    state = reduce_menu_key(MenuState(title="Sessions", items=HEADED), "enter")
    assert not state.done
    assert state.result is None


def test_search_keeps_only_the_headings_with_matches() -> None:
    state = MenuState(title="Sessions", items=HEADED, searchable=True)
    state = reduce_menu_key(state, "b")
    rows = filtered_items(state)
    assert [item.value for item in rows] == ["", "agent:main:bbb"]
    assert state.index == 1
    state = reduce_menu_key(state, "enter")
    assert state.result == "agent:main:bbb"


DETAILED = (
    MenuItem("", "── ~/one ──", selectable=False),
    MenuItem(
        "agent:main:aaa", "aaa", "2 msgs", detail="fix the parser"
    ),
    MenuItem(
        "agent:main:bbb", "bbb", "1 msgs", detail="run the tests"
    ),
)


def test_search_matches_the_detail_column() -> None:
    state = MenuState(title="Sessions", items=DETAILED, searchable=True)
    for char in "parser":
        state = reduce_menu_key(state, char)
    rows = filtered_items(state)
    assert [item.value for item in rows] == ["", "agent:main:aaa"]


def test_render_puts_detail_between_label_and_note() -> None:
    from unboundcode.terminal_menu import render_menu

    console = Console(file=StringIO(), width=100, no_color=True)
    with console.capture() as capture:
        console.print(render_menu(MenuState(title="Sessions", items=DETAILED)))
    text = capture.get()
    assert "aaa" in text and "fix the parser" in text and "2 msgs" in text
    assert text.index("aaa") < text.index("fix the parser") < text.index("2 msgs")


def test_render_shows_a_copy_notice() -> None:
    from unboundcode.terminal_menu import render_menu

    console = Console(file=StringIO(), width=100, no_color=True)
    with console.capture() as capture:
        console.print(
            render_menu(
                MenuState(
                    title="Pick",
                    items=ITEMS,
                    notice="Copied 6 characters",
                )
            )
        )
    assert "Copied 6 characters" in capture.get()


def test_render_without_detail_keeps_the_old_layout() -> None:
    from unboundcode.terminal_menu import render_menu

    console = Console(file=StringIO(), width=100, no_color=True)
    with console.capture() as capture:
        console.print(render_menu(MenuState(title="Pick", items=ITEMS)))
    text = capture.get()
    assert "OpenAI" in text and "key set" in text


class FakeReader:
    def __init__(self, keys: list[str]) -> None:
        self._keys = deque(keys)

    def __enter__(self) -> FakeReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, timeout: float = 0.05) -> str | None:
        return self._keys.popleft() if self._keys else None


def test_pick_drives_arrow_keys_and_enter(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **_kwargs: FakeReader(["down", "enter"]),
    )
    monkeypatch.setattr(terminal_menu, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    result = pick(console, "Pick", ITEMS)

    assert result == "anthropic"


def test_pick_mouse_drag_copies_the_menu_text(monkeypatch) -> None:
    from unboundcode.agent.terminal_keys import MouseEvent

    copied: list[str] = []

    class FakeSelection:
        anchor = (1, 1)

        def press(self, x: int, y: int) -> None:
            return None

        def drag(self, x: int, y: int) -> None:
            return None

        def release(self, x: int, y: int) -> str | None:
            return "OpenAI"

    monkeypatch.setattr(
        terminal_menu, "_mouse_selection_available", lambda: True
    )
    monkeypatch.setattr(
        "unboundcode.agent.terminal_screen.ScreenSelection",
        lambda **_kwargs: FakeSelection(),
    )
    monkeypatch.setattr(
        "unboundcode.agent.terminal_clipboard.copy_text",
        lambda text, **_kwargs: copied.append(text) or True,
    )
    # The menu is seven rows and its last painted row is console row 20, so
    # the first row is 14: rows 16 and 17 are menu rows 2 and 3.
    keys: list[object] = [
        MouseEvent("press", 3, 16, cursor_row=20),
        MouseEvent("drag", 8, 17, cursor_row=20),
        MouseEvent("release", 8, 17, cursor_row=20),
        "esc",
    ]
    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **_kwargs: FakeReader(keys),
    )
    monkeypatch.setattr(terminal_menu, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    assert pick(console, "Pick", ITEMS) is None
    assert copied == ["OpenAI"]


def test_pick_delete_key_acts_on_the_highlighted_row(monkeypatch) -> None:
    removed: list[str] = []

    def on_delete(value: str):
        removed.append(value)
        return ITEMS[1:]

    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **_kwargs: FakeReader(["delete", "enter"]),
    )
    monkeypatch.setattr(terminal_menu, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    result = pick(console, "Pick", ITEMS, on_delete=on_delete)

    assert removed == ["openai"]
    assert result == "anthropic"


def test_pick_delete_notice_is_shown(monkeypatch) -> None:
    stream = StringIO()
    console = Console(file=stream, force_terminal=True, width=80, height=20)

    def on_delete(value: str):
        return ITEMS[1:], "Deleted one."

    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **_kwargs: FakeReader(["delete", "esc"]),
    )
    monkeypatch.setattr(terminal_menu, "_interactive", lambda: True)

    assert pick(console, "Pick", ITEMS, on_delete=on_delete) is None
    assert "Deleted one." in stream.getvalue()


def test_pick_search_then_enter_uses_a_custom_id(monkeypatch) -> None:
    keys = [*"my/provider:free", "enter"]
    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **_kwargs: FakeReader(keys),
    )
    monkeypatch.setattr(terminal_menu, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    result = pick(
        console,
        "Pick",
        ITEMS,
        searchable=True,
        allow_custom=True,
        custom_note="custom id",
    )

    assert result == "my/provider:free"


def test_search_ignores_separators_in_model_ids() -> None:
    items = (
        MenuItem(
            "recursive/flint-v1.1:free",
            "recursive/flint-v1.1:free",
            "Recursive: Flint 1.1 (free)",
        ),
        MenuItem("meta/muse-ember", "meta/muse-ember", "Meta: Muse Ember"),
    )
    state = MenuState(title="Models", items=items, searchable=True)
    for char in "Flint 1.1":
        state = reduce_menu_key(state, char)

    assert [item.value for item in filtered_items(state)] == [
        "recursive/flint-v1.1:free"
    ]


def _reversed_rows(rows) -> list[int]:
    return [
        index
        for index, row in enumerate(rows)
        if any("reverse" in str(span.style) for span in row.spans)
    ]


def test_a_drag_is_painted_inside_the_menu_rows() -> None:
    console = Console(force_terminal=True, width=40, file=StringIO())
    state = MenuState(
        title="Pick",
        items=tuple(MenuItem(f"m{index}", f"Model {index}") for index in range(4)),
    )
    rows = terminal_menu._menu_lines(console, state)

    painted = terminal_menu._paint_drag(rows, ((1, 0), (2, 5)))

    # Row 1 is the panel border, which no row style touches on its own.
    assert 1 not in _reversed_rows(rows)
    assert 1 in _reversed_rows(painted)
    assert 2 in _reversed_rows(painted)


def test_drag_cell_maps_screen_coordinates_to_menu_rows() -> None:
    # A five-row block whose last painted row is console row 20 starts at row
    # 16, so a click on row 18 is the block's third row and column index 6.
    assert terminal_menu._menu_cell(7, 18, 20, 5) == (2, 6)
    assert terminal_menu._menu_cell(7, 18, None, 5) is None

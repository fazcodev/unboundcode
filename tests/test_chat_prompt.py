from __future__ import annotations

import threading
from collections import deque
from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from unboundcode.agent import chat_prompt, prompt_attachment
from unboundcode.agent.chat_prompt import (
    Pointer,
    PromptState,
    reduce_prompt_key,
    reduce_prompt_mouse,
    suggestions_for,
)
from unboundcode.agent.prompt_history import PromptHistory
from unboundcode.agent.terminal_keys import MouseEvent, PasteEvent
from unboundcode.agent.terminal_text import caret_cell


def _type(text: str) -> PromptState:
    state = PromptState()
    for char in text:
        state = reduce_prompt_key(state, char)
    return state


def test_slash_lists_every_command_once_with_argument_badges() -> None:
    specs = suggestions_for("/")
    names = [spec.name for spec in specs]
    assert len(names) == len(set(names))
    assert "/models" in names
    assert "/provider" in names
    spec = next(spec for spec in specs if spec.name == "/swarm")
    assert spec.takes_arg
    assert spec.requires_arg
    assert not next(spec for spec in specs if spec.name == "/models").takes_arg
    auto = next(spec for spec in specs if spec.name == "/auto-approve")
    assert not auto.takes_arg
    assert not auto.requires_arg


def test_suggestions_refresh_with_the_typed_prefix() -> None:
    assert [spec.name for spec in suggestions_for("/mod")] == ["/models"]
    assert [spec.name for spec in suggestions_for("/pro")] == ["/provider"]
    assert suggestions_for("/models extra") == []


def test_enter_on_a_bare_slash_does_not_run_a_command() -> None:
    state = _type("/")
    state = reduce_prompt_key(state, "enter")
    assert not state.done
    assert state.text == "/"


def test_enter_runs_a_command_that_takes_no_argument() -> None:
    state = _type("/mod")
    state = reduce_prompt_key(state, "enter")
    assert state.done
    assert state.text == "/models"


def test_enter_completes_a_command_that_requires_an_argument() -> None:
    state = _type("/swa")
    state = reduce_prompt_key(state, "enter")
    assert not state.done
    assert state.text == "/swarm "
    assert state.dismissed


def test_arrow_selection_from_a_bare_slash_runs_the_command() -> None:
    state = PromptState(text="/")
    target = [spec.name for spec in suggestions_for("/")].index("/status")
    for _ in range(target):
        state = reduce_prompt_key(state, "down")
    state = reduce_prompt_key(state, "enter")
    assert state.done
    assert state.text == "/status"


def test_arrow_keys_move_the_highlight_and_tab_completes() -> None:
    state = PromptState(text="/")
    state = reduce_prompt_key(state, "down")
    assert state.selected == 1
    state = reduce_prompt_key(state, "up")
    assert state.selected == 0
    state = reduce_prompt_key(state, "tab")
    assert state.text.startswith("/")
    assert state.dismissed


def test_escape_hides_the_list_then_clears_the_input() -> None:
    state = _type("/he")
    state = reduce_prompt_key(state, "esc")
    assert state.dismissed
    assert state.text == "/he"
    state = reduce_prompt_key(state, "esc")
    assert state.text == ""
    assert not state.dismissed


class FakeReader:
    def __init__(self, keys: list[object]) -> None:
        self._keys = deque(keys)

    def __enter__(self) -> FakeReader:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def read(self, timeout: float = 0.05) -> object:
        return self._keys.popleft() if self._keys else None

    def release_mouse(self) -> bool:
        return False

    def grab_mouse(self) -> bool:
        return False


def test_paste_keeps_its_line_breaks_and_does_not_submit() -> None:
    pasted = "first\nsecond\n"
    state = reduce_prompt_key(PromptState(), PasteEvent(pasted))
    assert not state.done
    assert state.text == pasted
    assert state.caret == len(pasted)
    state = reduce_prompt_key(state, "enter")
    assert state.done
    assert state.text == pasted


def test_ctrl_a_and_ctrl_e_jump_to_the_ends() -> None:
    state = _type("hello world")
    state = reduce_prompt_key(state, "left")
    state = reduce_prompt_key(state, "left")
    state = reduce_prompt_key(state, "ctrl_a")
    assert state.caret == 0
    state = reduce_prompt_key(state, "ctrl_e")
    assert state.caret == 11


def test_ctrl_arrows_step_by_words() -> None:
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_key(state, "ctrl_left")
    assert state.caret == 6
    state = reduce_prompt_key(state, "ctrl_left")
    assert state.caret == 0
    state = reduce_prompt_key(state, "ctrl_right")
    assert state.caret == 5
    state = reduce_prompt_key(state, "alt_right")
    assert state.caret == 11


def test_ctrl_backspace_and_ctrl_w_delete_words() -> None:
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_key(state, "ctrl_backspace")
    assert state.text == "hello "
    assert state.caret == 6
    state = reduce_prompt_key(state, "ctrl_w")
    assert state.text == ""
    assert state.caret == 0


def test_ctrl_delete_removes_the_next_word() -> None:
    state = PromptState(text="hello world", caret=6)
    state = reduce_prompt_key(state, "ctrl_delete")
    assert state.text == "hello "
    assert state.caret == 6


def test_clicking_the_prompt_places_the_caret() -> None:
    # Bordered box: row 0 = top border, row 1 = always-reserved
    # earlier-lines hint, row 2 = the single input row of a short prompt.
    # Columns shift by 2 (border + padding).
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_mouse(
        state, Pointer("press", 2, 10, 0), width=80
    )
    assert state.caret == 2
    # A click below the one-line prompt is not a text position.
    unchanged = reduce_prompt_mouse(
        state, Pointer("press", 6, 10, 0), width=80
    )
    assert unchanged.caret == 2


def test_dragging_the_prompt_selects_and_copies_on_release() -> None:
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_mouse(state, Pointer("press", 2, 10, 0), width=80)
    state = reduce_prompt_mouse(state, Pointer("drag", 2, 13, 0), width=80)
    assert state.selection == (2, 5)
    # Dragging below the one-line prompt extends to the end of the text.
    below = reduce_prompt_mouse(state, Pointer("drag", 7, 79, 0), width=80)
    assert below.selection == (2, 11)
    state = reduce_prompt_mouse(state, Pointer("release", 2, 13, 0), width=80)
    assert state.copied == "llo"
    assert state.notice == "Copied 3 characters"


def test_typing_replaces_a_selection() -> None:
    state = PromptState(
        text="hello world", caret=5, selection=(2, 5), anchor=2
    )
    state = reduce_prompt_key(state, "X")
    assert state.text == "heX world"
    assert state.caret == 3
    assert state.selection is None


def test_read_line_selects_a_command_with_the_keyboard(monkeypatch) -> None:
    keys = [*"/prov", "down", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    assert chat_prompt.read_line(console) == "/provider"


def test_read_line_inserts_a_paste_instead_of_submitting_it(monkeypatch) -> None:
    keys: list[object] = [PasteEvent("first\nsecond"), "!", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    # The paste fills the prompt; only the later Enter submits it.
    assert chat_prompt.read_line(console) == "first\nsecond!"


def test_read_line_places_the_caret_from_a_mouse_click(monkeypatch) -> None:
    # Bordered fixed-height block (8 painted rows incl. reserved info/gauge
    # blanks): the input row is block row 2. Screen row 1 with the cursor
    # anchored at row 6 maps to block row 2; column 10 minus border+padding
    # (2) lands after "a".
    keys: list[object] = [
        "a",
        "b",
        "c",
        MouseEvent("press", 10, 1, 0, 0, cursor_row=6),
        "X",
        "enter",
    ]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    # The click lands after "a", so the typed X must split the word.
    assert chat_prompt.read_line(console) == "aXbc"


def test_read_line_hands_the_wheel_to_the_terminal(monkeypatch) -> None:
    events: list[str] = []

    class WheelReader(FakeReader):
        def release_mouse(self) -> bool:
            events.append("release")
            return True

        def grab_mouse(self) -> bool:
            events.append("grab")
            return True

    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the terminal scrolls itself; no second view")

    reader = WheelReader(
        [MouseEvent("wheel", 10, 5, wheel=1), "h", "i", "enter"]
    )
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: reader)
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "HistoryViewer", fail)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    message = SimpleNamespace(role="user", content="turn one")
    assert chat_prompt.read_line(console, history=lambda: [message]) == "hi"
    # The wheel turned mouse tracking off so the terminal's own scrollback and
    # native selection take over; the next keystroke takes the pointer back.
    assert events[0] == "release"
    assert "grab" in events[1:]


def test_read_line_never_takes_the_wheel_for_a_second_view(monkeypatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the terminal scrolls itself; no second view")

    keys: list[object] = [
        MouseEvent("wheel", 10, 5, wheel=1),
        "h",
        "i",
        "enter",
    ]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "HistoryViewer", fail)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    # Even when the reader cannot release the mouse, the wheel must not open
    # the in-app view. PgUp is the key for that.
    message = SimpleNamespace(role="user", content="turn one")
    assert chat_prompt.read_line(console, history=lambda: [message]) == "hi"


def test_read_line_opens_the_view_for_a_resumed_window(monkeypatch) -> None:
    """A resumed window holds only its newest turns; the wheel loads the rest."""

    opened: list[tuple[object, ...]] = []

    class FakeViewer:
        def __init__(self, console, messages, reader, stop=None) -> None:
            opened.append(tuple(messages))

        def run(self) -> None:
            return None

    class WheelReader(FakeReader):
        def release_mouse(self) -> bool:
            raise AssertionError(
                "the terminal scrollback cannot fetch older turns"
            )

    keys: list[object] = [
        MouseEvent("wheel", 10, 5, wheel=1),
        "h",
        "i",
        "enter",
    ]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: WheelReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "HistoryViewer", FakeViewer)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    message = SimpleNamespace(role="user", content="turn one")
    assert (
        chat_prompt.read_line(
            console, history=lambda: [message], history_partial=True
        )
        == "hi"
    )
    assert opened == [(message,)]


def test_read_line_opens_the_view_on_pgup(monkeypatch) -> None:
    opened: list[tuple[object, ...]] = []

    class FakeViewer:
        def __init__(self, console, messages, reader, stop=None) -> None:
            opened.append(tuple(messages))

        def run(self) -> None:
            return None

    keys: list[object] = ["pgup", "h", "i", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "HistoryViewer", FakeViewer)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    message = SimpleNamespace(role="user", content="turn one")
    assert chat_prompt.read_line(console, history=lambda: [message]) == "hi"
    assert opened == [(message,)]


def test_read_line_skips_the_history_view_with_nothing_to_show(monkeypatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("an empty history view must not take the screen")

    keys: list[object] = [MouseEvent("wheel", 10, 5, wheel=1), "h", "i", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "HistoryViewer", fail)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    assert chat_prompt.read_line(console, history=lambda: []) == "hi"


def test_up_recalls_and_down_restores_the_draft() -> None:
    history = PromptHistory()
    history.remember("first prompt")
    history.remember("second prompt")
    state = _type("draft")

    state = reduce_prompt_key(state, "up", input_history=history)
    assert state.text == "second prompt"
    assert state.caret == len("second prompt")
    state = reduce_prompt_key(state, "up", input_history=history)
    assert state.text == "first prompt"
    state = reduce_prompt_key(state, "down", input_history=history)
    assert state.text == "second prompt"
    state = reduce_prompt_key(state, "down", input_history=history)
    assert state.text == "draft"


def test_up_keeps_walking_history_after_recalling_a_slash_command() -> None:
    history = PromptHistory()
    history.remember("older prompt")
    history.remember("/models")
    state = _type("draft")

    state = reduce_prompt_key(state, "up", input_history=history)
    assert state.text == "/models"
    assert suggestions_for("/models")  # the command list is open

    state = reduce_prompt_key(state, "up", input_history=history)
    assert state.text == "older prompt"
    state = reduce_prompt_key(state, "down", input_history=history)
    assert state.text == "/models"
    state = reduce_prompt_key(state, "down", input_history=history)
    assert state.text == "draft"


def test_up_navigates_open_suggestions_before_history() -> None:
    history = PromptHistory()
    history.remember("old prompt")
    state = _type("/")

    state = reduce_prompt_key(state, "up", input_history=history)
    assert state.text == "/"
    assert state.selected == len(suggestions_for("/")) - 1


def test_read_line_records_the_submitted_prompt(monkeypatch) -> None:
    keys: list[object] = ["h", "i", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)
    history = PromptHistory()

    assert chat_prompt.read_line(console, input_history=history) == "hi"
    assert history.entries == ("hi",)


def test_read_line_does_not_echo_slash_commands(monkeypatch) -> None:
    """Slash commands are not chat messages: submitting one must not
    print a "You: /cmd" line into the transcript (it still records
    history so Up recalls it)."""
    stream = StringIO()
    keys: list[object] = ["/", "w", "o", "r", "k", "t", "r", "e", "e", "enter"]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kwargs: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=stream, force_terminal=True, width=80)
    history = PromptHistory()

    assert chat_prompt.read_line(console, input_history=history) == "/worktree"
    assert "You: /worktree" not in stream.getvalue()
    assert history.entries == ("/worktree",)


def _render(renderable: object) -> str:
    stream = StringIO()
    Console(file=stream, width=80, no_color=True).print(renderable)
    return stream.getvalue()


def _caret_row(state: PromptState) -> int:
    # Text-only layout (hanging indent): measure without the prefix fold.
    return caret_cell(
        state.text,
        state.caret,
        prefix="",
        width=chat_prompt._text_budget(80),
    )[0]


def test_up_and_down_scroll_a_long_prompt_by_rows() -> None:
    text = " ".join(f"word{index}" for index in range(80))
    state = PromptState(text=text, caret=len(text))
    bottom = _caret_row(state)
    assert bottom > chat_prompt.PROMPT_MAX_ROWS

    state = reduce_prompt_key(state, "up", width=80)
    assert _caret_row(state) == bottom - 1
    state = reduce_prompt_key(state, "down", width=80)
    assert _caret_row(state) == bottom


def test_long_prompt_shows_a_window_with_earlier_and_later_hints() -> None:
    text = " ".join(f"word{index}" for index in range(200))
    start = _render(
        chat_prompt.render_prompt(PromptState(text=text, caret=0), width=80)
    )
    assert "word0" in start
    assert "later lines" in start
    assert "word199" not in start

    end = _render(
        chat_prompt.render_prompt(
            PromptState(text=text, caret=len(text)), width=80
        )
    )
    assert "earlier lines" in end
    assert "word199" in end


def test_up_down_scroll_the_current_prompt_before_recalling_history() -> None:
    """A wrapped prompt scrolls with the caret first; history is recalled
    only once the caret reaches the first/last row (shell convention)."""
    history = PromptHistory()
    history.remember("an earlier prompt")
    text = " ".join(f"word{index}" for index in range(80))
    state = PromptState(text=text, caret=len(text))
    bottom = _caret_row(state)
    assert bottom > chat_prompt.PROMPT_MAX_ROWS

    # Up moves the caret up a row; the text is untouched and history is
    # not recalled while the caret can still move within it.
    state = reduce_prompt_key(state, "up", width=80, input_history=history)
    assert state.text == text
    assert _caret_row(state) == bottom - 1
    state = reduce_prompt_key(state, "down", width=80, input_history=history)
    assert state.text == text
    assert _caret_row(state) == bottom

    # At the last row, Down has nowhere to go in the text: it restores the
    # draft (here the text itself was the draft saved by the first recall).
    # Walk to the top row first, then Up recalls the earlier prompt.
    state = PromptState(text=text, caret=0)
    assert _caret_row(state) == 0
    state = reduce_prompt_key(state, "up", width=80, input_history=history)
    assert state.text == "an earlier prompt"


def test_pgup_pgdn_page_through_a_long_prompt() -> None:
    text = " ".join(f"word{index}" for index in range(200))
    state = PromptState(text=text, caret=len(text))
    bottom = _caret_row(state)
    assert bottom > 2 * chat_prompt.PROMPT_MAX_ROWS

    state = reduce_prompt_key(state, "pgup", width=80)
    assert _caret_row(state) == bottom - chat_prompt.PROMPT_MAX_ROWS
    state = reduce_prompt_key(state, "pgdn", width=80)
    assert _caret_row(state) == bottom


class _FakeFrame:
    """Minimal framed-mode double: records what the frame would consume."""

    active = True

    def __init__(self, bottom_top: int = 20, bottom_rows: int = 8) -> None:
        self.bottom_top = bottom_top
        self.bottom_rows = bottom_rows
        self.consumed_mouse: list[object] = []
        self.consumed_keys: list[str] = []

    def set_bottom(self, _bottom) -> None:
        pass

    def repaint(self) -> None:
        pass

    def clear_selection(self) -> None:
        pass

    def clear_notice(self) -> None:
        pass

    def handle_key(self, key: str) -> bool:
        self.consumed_keys.append(key)
        return key in ("pgup", "pgdn")

    def handle_mouse(self, event) -> bool:
        self.consumed_mouse.append(event)
        return event.action == "wheel"

    def take_exit_request(self) -> bool:
        return False


def _framed_read_line(monkeypatch, keys, frame: _FakeFrame, **kwargs) -> str:
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kw: FakeReader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    monkeypatch.setattr(chat_prompt, "get_frame", lambda: frame)
    console = Console(file=StringIO(), force_terminal=True, width=80, height=24)
    return chat_prompt.read_line(console, **kwargs)


def test_framed_wheel_over_a_long_prompt_scrolls_the_prompt(monkeypatch) -> None:
    """Regression: the frame ate every wheel event for chat scrolling, so
    wheel-over-prompt never reached the prompt. A wrapped prompt must now
    claim the wheel before the frame sees it and scroll the view while the
    caret stays put."""
    text = " ".join(f"word{index}" for index in range(80))
    frame = _FakeFrame(bottom_top=20, bottom_rows=8)
    calls: list[tuple[int, int | None]] = []
    original = chat_prompt._scroll_prompt

    def spy(state, delta, width):
        updated = original(state, delta, width)
        calls.append((delta, updated.view_top))
        return updated

    monkeypatch.setattr(chat_prompt, "_scroll_prompt", spy)
    keys: list[object] = [
        PasteEvent(text),
        MouseEvent("wheel", 5, 22, wheel=1),
        "Z",
        "enter",
    ]
    result = _framed_read_line(monkeypatch, keys, frame)
    assert result == text + "Z"
    assert calls and calls[0][0] == -chat_prompt.WHEEL_SCROLL_ROWS
    assert frame.consumed_mouse == []


def test_framed_wheel_over_a_short_prompt_never_scrolls_the_chat(monkeypatch) -> None:
    """Wheel over the prompt block belongs to the prompt even when there is
    nothing to scroll: the frame must never see it, or the chat behind the
    prompt scrolls while the reader is aiming at the prompt."""
    frame = _FakeFrame(bottom_top=20, bottom_rows=8)
    # Screen row 21 is block row 0: the single input row of a short prompt.
    keys: list[object] = [
        PasteEvent("short prompt"),
        MouseEvent("wheel", 5, 21, wheel=1),
        MouseEvent("wheel", 5, 21, wheel=-1),
        "enter",
    ]
    assert _framed_read_line(monkeypatch, keys, frame) == "short prompt"
    assert frame.consumed_mouse == []


def test_framed_wheel_at_the_prompt_edge_never_scrolls_the_chat(monkeypatch) -> None:
    """At the draft's edge the caret cannot move further; the wheel must be
    swallowed by the prompt, not leaked to chat scrolling."""
    text = " ".join(f"word{index}" for index in range(80))
    frame = _FakeFrame(bottom_top=20, bottom_rows=8)
    keys: list[object] = [
        PasteEvent(text),
        # Caret is at the very end: wheel-down has nowhere to go in the text.
        MouseEvent("wheel", 5, 22, wheel=-1),
        MouseEvent("wheel", 5, 22, wheel=-1),
        "enter",
    ]
    assert _framed_read_line(monkeypatch, keys, frame) == text
    assert frame.consumed_mouse == []


def test_framed_wheel_claims_the_last_visible_row_when_scrolled(monkeypatch) -> None:
    """Regression: with the window scrolled, block row 0 is the "… earlier
    lines" hint and input rows start at row 1. The wheel claim compared
    block rows against the visible count alone, so the last input row
    leaked to the frame — prompt scrolling worked only sometimes,
    depending on caret position. Wheel over every input row (including
    the last) must move the caret and never reach the frame."""
    text = " ".join(f"word{index}" for index in range(200))
    frame = _FakeFrame(bottom_top=20, bottom_rows=10)
    # Paste, then wheel-up twice so the window is scrolled (top > 0, hint
    # row present), then wheel over the LAST visible input row
    # (block row = 1 + visible - 1) and type a marker.
    keys: list[object] = [
        PasteEvent(text),
        MouseEvent("wheel", 5, 21, wheel=1),
        MouseEvent("wheel", 5, 21, wheel=1),
        MouseEvent("wheel", 5, 21 + 6, wheel=-1),  # last visible row (lead=1)
        "Z",
        "enter",
    ]
    result = _framed_read_line(monkeypatch, keys, frame)
    assert "Z" in result
    assert frame.consumed_mouse == []


def test_framed_pgup_pages_a_long_prompt_instead_of_the_chat(monkeypatch) -> None:
    """PgUp must page the prompt when it wraps, even with a frame and a
    history callback present (both used to swallow it first)."""
    text = " ".join(f"word{index}" for index in range(200))
    frame = _FakeFrame()
    keys: list[object] = [PasteEvent(text), "pgup", "Z", "enter"]
    result = _framed_read_line(
        monkeypatch, keys, frame, history=lambda: []
    )
    assert "Z" in result
    assert not result.endswith("Z")
    assert "pgup" not in frame.consumed_keys


def test_framed_pgup_still_scrolls_the_chat_for_a_short_prompt(monkeypatch) -> None:
    frame = _FakeFrame()
    keys: list[object] = [PasteEvent("short"), "pgup", "enter"]
    assert _framed_read_line(monkeypatch, keys, frame) == "short"
    assert frame.consumed_keys.count("pgup") == 1


def test_wheel_over_the_prompt_scrolls_a_long_prompt(monkeypatch) -> None:
    """Wheel-up over the prompt block scrolls the view instead of handing
    the wheel to the terminal; the caret stays at the end."""
    text = " ".join(f"word{index}" for index in range(80))

    class Reader:
        def __init__(self, keys) -> None:
            self.keys = deque(keys)
            self.released = False

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read(self, _timeout=0.05):
            return self.keys.popleft() if self.keys else "enter"

        def release_mouse(self):
            self.released = True
            return True

        def grab_mouse(self):
            return True

    # Type the long text first (via paste), then wheel up over the prompt,
    # then type a marker: the caret stays at the end and the view scrolled.
    calls: list[tuple[int, int | None]] = []
    original = chat_prompt._scroll_prompt

    def spy(state, delta, width):
        updated = original(state, delta, width)
        calls.append((delta, updated.view_top))
        return updated

    monkeypatch.setattr(chat_prompt, "_scroll_prompt", spy)
    keys: list[object] = [
        PasteEvent(text),
        MouseEvent("wheel", 5, 1, wheel=1, cursor_row=7),
        "Z",
        "enter",
    ]
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda **_kw: Reader(keys))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    result = chat_prompt.read_line(console)
    assert result == text + "Z"
    assert calls and calls[0][0] == -chat_prompt.WHEEL_SCROLL_ROWS


def test_esc_clears_the_whole_draft_in_one_press() -> None:
    text = " ".join(f"word{index}" for index in range(80))
    state = PromptState(text=text, caret=len(text))
    cleared = reduce_prompt_key(state, "esc")
    assert cleared.text == ""
    assert cleared.caret == 0


def test_esc_hides_the_palette_then_clears_on_the_second_press() -> None:
    state = _type("/mod")
    hidden = reduce_prompt_key(state, "esc")
    assert hidden.text == "/mod"  # first Esc only dismisses the palette
    assert hidden.dismissed
    cleared = reduce_prompt_key(hidden, "esc")
    assert cleared.text == ""
    assert cleared.caret == 0


def test_esc_clear_hint_shows_only_with_text_and_no_notice() -> None:
    def render(state: PromptState) -> str:
        return _render(chat_prompt.render_prompt(state, width=80))

    assert "esc clear" not in render(PromptState())
    assert "esc clear" in render(PromptState(text="draft", caret=5))
    noticed = PromptState(text="draft", caret=5, notice="Copied 3 characters")
    rendered = render(noticed)
    assert "Copied 3 characters" in rendered
    assert "esc clear" not in rendered


def test_prompt_block_height_is_stable_under_scrolling() -> None:
    """Regression: the earlier/later hint rows and the esc-clear row used to
    appear/disappear with scroll position, resizing the bottom block and
    shifting every row under a stationary mouse — wheel scrolling lost its
    target mid-gesture. The block height must be identical at every caret
    position."""
    text = " ".join(f"word{index}" for index in range(200))

    def height(state: PromptState) -> int:
        rendered = _render(chat_prompt.render_prompt(state, width=80))
        return len(rendered.splitlines())

    heights = {
        height(PromptState(text=text, caret=caret))
        for caret in (0, len(text) // 3, len(text) // 2, len(text))
    }
    assert len(heights) == 1
    # Empty vs short vs long drafts keep the same reserved rows too.
    assert height(PromptState()) == height(PromptState(text="hi", caret=2))


def test_clicking_every_visible_row_at_maximum_size_places_the_caret() -> None:
    """Regression: at maximum box size (full window, scrolled), clicking a
    visible input row must place the caret on that row's text — every row,
    not just the first ones. Rows are block-relative (border + hint lead)."""
    text = " ".join(f"word{index}" for index in range(200))
    state = PromptState(text=text, caret=len(text))
    lead, visible = chat_prompt._prompt_block_geometry(state, 80)
    assert visible == chat_prompt.PROMPT_MAX_ROWS
    carets = []
    for offset in range(visible):
        after = reduce_prompt_mouse(
            state, Pointer("press", lead + offset, 10, 0), width=80
        )
        carets.append(after.caret)
    # Each row lands further into the text than the previous one.
    assert carets == sorted(carets)
    assert len(set(carets)) == visible
    assert carets[0] < len(text)


def test_read_line_stops_when_an_interrupt_asks_it_to(monkeypatch) -> None:
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda: FakeReader([]))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    assert chat_prompt.read_line(console, stop=stop) == ""


def test_pasted_tabs_render_aligned_without_splicing_lines() -> None:
    text = "first\n\tsecond\n    third"
    rows, _top = chat_prompt._visible_prompt_rows(
        PromptState(text=text, caret=0), 60
    )
    assert rows[0].plain == "You › ▌first"
    assert rows[1].plain == " " * (6 + 8) + "second"
    assert rows[2].plain == " " * 6 + "    third"


def test_long_prompt_shows_scrollbar_and_scrolls_view_without_caret() -> None:
    text = " ".join(f"word{index}" for index in range(120))
    state = PromptState(text=text, caret=len(text), view_top=3)
    rendered = _render(chat_prompt.render_prompt(state, width=80))
    assert "█" in rendered
    assert "│" in rendered
    scrolled = chat_prompt._scroll_prompt(state, -30, 80)
    assert scrolled.view_top == 0
    assert scrolled.caret == state.caret
    earlier = _render(chat_prompt.render_prompt(scrolled, width=80))
    assert "word0" in earlier
    assert "word119" not in earlier


def test_dragging_past_the_box_scrolls_view_and_extends_selection() -> None:
    text = " ".join(f"word{index}" for index in range(120))
    state = PromptState(text=text, caret=len(text), view_top=6)
    state = reduce_prompt_mouse(state, Pointer("press", 7, 12, 0), width=80)
    assert state.anchor is not None
    before = state.view_top
    dragged = reduce_prompt_mouse(
        state, Pointer("drag", 0, 10, 0), width=80
    )
    assert before is not None
    assert dragged.view_top is not None
    assert dragged.view_top < before
    assert dragged.selection is not None
    assert dragged.caret == dragged.selection[0]


def test_large_paste_becomes_attached_text_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(prompt_attachment, "paste_directory", lambda: tmp_path)
    big = "z" * prompt_attachment.PASTE_ATTACHMENT_CHARS
    state = reduce_prompt_key(PromptState(), PasteEvent(big))
    assert len(state.attachments) == 1
    item = state.attachments[0]
    assert state.text == item.token
    assert (tmp_path / item.name).read_text(encoding="utf-8") == big
    rendered = _render(chat_prompt.render_prompt(state, width=80))
    assert item.name in rendered
    assert "📎" in rendered

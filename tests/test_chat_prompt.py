from __future__ import annotations

import threading
from collections import deque
from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from unboundcode.agent import chat_prompt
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
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_mouse(
        state, Pointer("press", 0, 8, 0), width=80
    )
    assert state.caret == 2
    # A click below the one-line prompt is not a text position.
    unchanged = reduce_prompt_mouse(
        state, Pointer("press", 4, 8, 0), width=80
    )
    assert unchanged.caret == 2


def test_dragging_the_prompt_selects_and_copies_on_release() -> None:
    state = PromptState(text="hello world", caret=11)
    state = reduce_prompt_mouse(state, Pointer("press", 0, 8, 0), width=80)
    state = reduce_prompt_mouse(state, Pointer("drag", 0, 11, 0), width=80)
    assert state.selection == (2, 5)
    # Dragging below the one-line prompt extends to the end of the text.
    below = reduce_prompt_mouse(state, Pointer("drag", 7, 79, 0), width=80)
    assert below.selection == (2, 11)
    state = reduce_prompt_mouse(state, Pointer("release", 0, 11, 0), width=80)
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
    keys: list[object] = [
        "a",
        "b",
        "c",
        MouseEvent("press", 8, 1, 0, 0, cursor_row=1),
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
    return caret_cell(
        state.text, state.caret, prefix=chat_prompt.PROMPT_PREFIX, width=80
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


def test_read_line_stops_when_an_interrupt_asks_it_to(monkeypatch) -> None:
    stop = threading.Event()
    stop.set()
    monkeypatch.setattr(chat_prompt, "KeyReader", lambda: FakeReader([]))
    monkeypatch.setattr(chat_prompt, "_interactive", lambda: True)
    console = Console(file=StringIO(), force_terminal=True, width=80)

    assert chat_prompt.read_line(console, stop=stop) == ""

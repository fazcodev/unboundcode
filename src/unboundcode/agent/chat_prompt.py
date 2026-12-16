"""Live slash-command suggestions for the interactive prompt.

The reducer is pure so the palette is testable without a terminal. ``read_line``
owns the raw key reader and the Rich Live view. Suggestions list each command
once; the ``⋯`` badge marks commands that accept arguments.

The prompt also supports the editing gestures users expect from a terminal:
Ctrl+A/E for the ends, Ctrl+arrow to step by words, Ctrl+Backspace to delete a
word, and a mouse click to place the caret. Dragging over the prompt selects
text, and releasing the drag copies it automatically.
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Sequence

from rich.cells import cell_len
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from unboundcode.agent.context_gauge import context_gauge
from unboundcode.agent.model_info import model_info
from unboundcode.agent.path_complete import (
    Mention,
    PathSuggestion,
    accept_mention,
    mention_at,
    mention_suggestions,
    render_mention_panel,
)
from unboundcode.agent.prompt_attachment import (
    PromptAttachment,
    attachment_summary,
    create_attachment,
    expand_attachments,
    prune_attachments,
    should_attach,
)
from unboundcode.agent.prompt_history import PromptHistory
from unboundcode.agent.terminal_clipboard import copy_text
from unboundcode.agent.terminal_edit import (
    delete_word_after,
    delete_word_before,
    next_word_end,
    previous_word_start,
)
from unboundcode.agent.terminal_frame import TerminalFrame, ensure_frame, get_frame
from unboundcode.agent.terminal_keys import KeyReader, MouseEvent, PasteEvent
from unboundcode.agent.terminal_screen import ScreenSelection
from unboundcode.agent.terminal_text import (
    TAB_SIZE,
    LayoutRow,
    block_row,
    box_row,
    caret_row_count,
    index_at_cell,
    layout_text,
    locate_row,
    move_caret_row,
    scrollbar_marks,
    scrollbar_top_for_row,
    sticky_top,
)
from unboundcode.agent.transcript_view import HistoryViewer, has_conversation
from unboundcode.cli_help import SESSION_COMMANDS

MAX_SUGGESTIONS = 8
PROMPT_PREFIX = "You › "
PROMPT_PREFIX_CELLS = len(PROMPT_PREFIX)
CARET_GLYPH = "▌"
# A long prompt scrolls inside this many rows; the window follows the caret.
PROMPT_MAX_ROWS = 6
# One wheel notch scrolls this many display rows.
WHEEL_SCROLL_ROWS = 3
# Hold a drag past the box this often to auto-scroll one row.
DRAG_SCROLL_SECONDS = 0.05
# Inner box width is console width minus border and horizontal padding.
BOX_CHROME = 4
# Right gutter inside the box: one margin cell plus the scrollbar cell.
SCROLLBAR_GUTTER = 2


@dataclass(frozen=True)
class CommandSpec:
    name: str
    usage: str
    description: str
    takes_arg: bool
    requires_arg: bool
    # Live session state shown beside the row ("ON"/"OFF"); filled by the
    # provider registered with :func:`set_command_state_provider`.
    state: str = ""


# The prompt renders on the turn's thread, and there is exactly one chat per
# process, so a module-level lookup keeps the reducer free of agent wiring.
_command_state_provider: Callable[[str], str] | None = None


def set_command_state_provider(
    provider: Callable[[str], str] | None,
) -> None:
    """Register the session-state lookup used by command suggestions.

    The provider receives a command name and returns a short badge such as
    ``"ON"``/``"OFF"``, or an empty string when nothing should be shown.
    ``None`` removes it (tests and non-interactive callers).
    """

    global _command_state_provider
    _command_state_provider = provider


def _command_state(name: str) -> str:
    if _command_state_provider is None:
        return ""
    try:
        return str(_command_state_provider(name) or "")
    except Exception:  # noqa: BLE001 - a badge must never break the prompt
        return ""


def command_specs() -> tuple[CommandSpec, ...]:
    """Build one spec per slash command from the shared help table."""

    specs: list[CommandSpec] = []
    for usage, description in SESSION_COMMANDS:
        name = usage.split()[0]
        if not name.startswith("/"):
            continue
        specs.append(
            CommandSpec(
                name=name,
                usage=usage,
                description=description,
                takes_arg="[" in usage or "<" in usage,
                requires_arg="<" in usage,
            )
        )
    return tuple(specs)


COMMANDS = command_specs()


def suggestions_for(text: str) -> list[CommandSpec]:
    """Commands matching what the user has typed; empty once arguments start."""

    if not text.startswith("/") or any(char.isspace() for char in text):
        return []
    prefix = text.casefold()
    matches = [spec for spec in COMMANDS if spec.name.casefold().startswith(prefix)]
    matches.sort(key=lambda spec: (spec.name.casefold() != prefix, spec.name))
    # Attach the live state at render time so a toggle is visible on the next
    # open, and selecting the row always runs against the current state.
    return [replace(spec, state=_command_state(spec.name)) for spec in matches]


@dataclass(slots=True)
class PromptState:
    text: str = ""
    caret: int = 0
    # First visible wrapped row. ``None`` follows the caret; wheel
    # scrolling sets an explicit top so the view can move on its own.
    view_top: int | None = None
    # Large pastes kept in a small text file and shown as chips below.
    attachments: tuple[PromptAttachment, ...] = ()
    selected: int = 0
    # True only after the user moved the highlight with an arrow key. Enter
    # on a bare "/" must not fire whichever command happens to be first.
    navigated: bool = False
    dismissed: bool = False
    # Highlighted row in the @path palette, plus the Esc-dismissed state.
    mention_index: int = 0
    mention_navigated: bool = False
    mention_dismissed: bool = False
    done: bool = False
    cancelled: bool = False
    # Inclusive start, exclusive end, in text offsets.
    selection: tuple[int, int] | None = None
    anchor: int | None = None
    # Set after a mouse selection and consumed by ``read_line``.
    copied: str = ""
    notice: str = ""


@dataclass(frozen=True)
class Pointer:
    """A mouse event translated into prompt-block coordinates."""

    action: str
    row: int
    column: int
    button: int = 0


def _clamp_selection(state: PromptState) -> PromptState:
    matches = suggestions_for(state.text)
    state.selected = max(0, min(len(matches) - 1, state.selected))
    return state


def _edited(
    state: PromptState,
    text: str,
    caret: int,
    *,
    attachments: tuple[PromptAttachment, ...] | None = None,
) -> PromptState:
    kept = state.attachments if attachments is None else attachments
    return replace(
        state,
        text=text,
        caret=max(0, min(len(text), caret)),
        attachments=prune_attachments(text, kept),
        selected=0,
        navigated=False,
        dismissed=False,
        mention_index=0,
        mention_navigated=False,
        mention_dismissed=False,
        selection=None,
        anchor=None,
        notice="",
    )


def _moved(state: PromptState, caret: int) -> PromptState:
    return replace(
        state,
        caret=max(0, min(len(state.text), caret)),
        mention_index=0,
        mention_navigated=False,
        mention_dismissed=False,
        selection=None,
        anchor=None,
        notice="",
    )


def _content_width(width: int) -> int:
    """Width available inside the bordered box (padding included)."""

    return max(16, width - BOX_CHROME)


def _inner_width(width: int) -> int:
    """Backward-compatible alias for the box content width."""

    return _content_width(width)


def _text_budget(width: int) -> int:
    """Text-only wrap budget: content width minus prefix and scrollbar."""

    return max(
        8,
        _content_width(width)
        - SCROLLBAR_GUTTER
        - PROMPT_PREFIX_CELLS
        - 1,
    )


def _caret_index(rows: tuple[LayoutRow, ...], caret: int) -> int:
    return locate_row(rows, caret)[0]


def _resolved_top(
    state: PromptState,
    rows: tuple[LayoutRow, ...],
    caret_row: int,
    width: int,
) -> int:
    """Window top: explicit when scrolled, otherwise follows the caret."""

    total = len(rows)
    max_top = max(0, total - PROMPT_MAX_ROWS)
    if state.view_top is None:
        return max(0, min(caret_row - PROMPT_MAX_ROWS + 1, max_top))
    return max(0, min(state.view_top, max_top))


def _visible_prompt_rows(
    state: PromptState, width: int
) -> tuple[list[Text], int]:
    """Styled visible rows (at most ``PROMPT_MAX_ROWS``) and window top."""

    budget = _text_budget(width)
    rows = layout_text(state.text, budget)
    caret = max(0, min(len(state.text), state.caret))
    caret_row = _caret_index(rows, caret)
    top = _resolved_top(state, rows, caret_row, width)
    last = min(len(rows), top + PROMPT_MAX_ROWS)
    visible = [
        _styled_row(
            state,
            rows[index],
            row_index=index,
            is_caret_row=(index == caret_row),
        )
        for index in range(top, last)
    ]
    return visible, top


def _styled_row(
    state: PromptState,
    source: LayoutRow,
    *,
    row_index: int,
    is_caret_row: bool,
) -> Text:
    """One wrapped row with prefix/caret/selection styling applied."""

    row = Text()
    text = state.text
    if row_index == 0:
        row.append(PROMPT_PREFIX[:3], style="bold")
        if len(PROMPT_PREFIX) > 3:
            row.append(PROMPT_PREFIX[3:], style="dim")
    else:
        row.append(" " * PROMPT_PREFIX_CELLS)
    caret = max(0, min(len(text), state.caret))
    selection = state.selection
    sel_start, sel_end = selection if selection is not None else (-1, -1)
    column = source.col
    caret_style = "reverse" if selection is None else "bold"
    caret_glyph = CARET_GLYPH if selection is None else "▏"
    inserted = False
    for raw in range(source.start, source.end):
        if is_caret_row and not inserted and caret == raw:
            row.append(caret_glyph, style=caret_style)
            inserted = True
        char = text[raw]
        if char == "\t":
            span = TAB_SIZE - (column % TAB_SIZE)
            display = " " * span
        else:
            span = cell_len(char) or 1
            display = char
        style = (
            "reverse"
            if selection is not None and sel_start <= raw < sel_end
            else ""
        )
        if display:
            row.append(display, style=style)
        column += span
    if is_caret_row and not inserted and caret == source.end:
        row.append(caret_glyph, style=caret_style)
    return row


def _prompt_rows(state: PromptState, width: int) -> int:
    rows, top = _prompt_layout(state, width)
    return len(rows)


def _prompt_layout(
    state: PromptState, width: int
) -> tuple[list[Text], int]:
    return _visible_prompt_rows(state, width)


def _prompt_block_geometry(
    state: PromptState, width: int
) -> tuple[int, int]:
    """(lead, visible) input-row span inside the painted prompt block."""

    rows = layout_text(state.text, _text_budget(width))
    return 2, max(1, min(len(rows), PROMPT_MAX_ROWS))


def _prompt_scrollable(state: PromptState, width: int) -> bool:
    """True when the prompt wraps beyond the visible window."""

    return len(layout_text(state.text, _text_budget(width))) > PROMPT_MAX_ROWS


def _scroll_prompt(state: PromptState, delta: int, width: int) -> PromptState:
    """Scroll the visible window without moving the caret."""

    rows = layout_text(state.text, _text_budget(width))
    total = len(rows)
    if total <= PROMPT_MAX_ROWS or delta == 0:
        return state
    caret = max(0, min(len(state.text), state.caret))
    caret_row = _caret_index(rows, caret)
    top = _resolved_top(state, rows, caret_row, width)
    max_top = total - PROMPT_MAX_ROWS
    new_top = max(0, min(top + delta, max_top))
    if new_top == top and state.view_top is not None:
        return state
    return replace(state, view_top=new_top)


def _prompt_pointer_outside(
    pointer: Pointer, state: PromptState, width: int
) -> bool:
    rows = layout_text(state.text, _text_budget(width))
    visible = max(1, min(len(rows), PROMPT_MAX_ROWS))
    offset = pointer.row - 2
    return offset < 0 or offset >= visible


def _edge_prompt_pointer(
    pointer: Pointer, state: PromptState, width: int
) -> Pointer:
    """Clamp a held drag pointer to one cell past the box edge."""

    rows = layout_text(state.text, _text_budget(width))
    visible = max(1, min(len(rows), PROMPT_MAX_ROWS))
    offset = pointer.row - 2
    if offset < 0:
        return replace(pointer, row=1, action="drag")
    if offset >= visible:
        return replace(pointer, row=2 + visible, action="drag")
    return replace(pointer, action="drag")


def reduce_prompt_mouse(
    state: PromptState, pointer: Pointer, *, width: int
) -> PromptState:
    """Apply one mouse event. Offsets are relative to the prompt block."""

    if state.done or state.cancelled or pointer.button != 0:
        return state
    budget = _text_budget(width)
    rows = layout_text(state.text, budget)
    total = len(rows)
    caret = max(0, min(len(state.text), state.caret))
    caret_row = _caret_index(rows, caret)
    top = _resolved_top(state, rows, caret_row, width)
    window_rows = min(total, PROMPT_MAX_ROWS)
    last = min(total, top + PROMPT_MAX_ROWS)
    visible = max(1, last - top)
    scrollable = total > PROMPT_MAX_ROWS
    bar_column = width - 3
    if (
        pointer.column >= bar_column
        and scrollable
        and pointer.action in ("press", "drag")
        and state.anchor is None
    ):
        offset = pointer.row - 2
        if 0 <= offset < visible:
            new_top = scrollbar_top_for_row(offset, total, window_rows)
            if pointer.action == "press":
                state = replace(
                    state, selection=None, anchor=None, notice=""
                )
            if new_top != top or state.view_top is None:
                return replace(state, view_top=new_top)
        return state
    if pointer.action == "press":
        offset = pointer.row - 2
        if offset < 0 or offset >= visible:
            return state
        index = index_at_cell(
            state.text,
            top + offset,
            max(0, pointer.column - 2 - PROMPT_PREFIX_CELLS),
            prefix="",
            width=budget,
        )
        return replace(
            state,
            caret=index,
            anchor=index,
            selection=None,
            notice="",
            view_top=top,
        )
    if pointer.action == "drag" and state.anchor is not None:
        offset = pointer.row - 2
        new_top = top
        if offset < 0:
            step = max(1, min(WHEEL_SCROLL_ROWS, -offset))
            new_top = max(0, top - step)
            target_row = new_top
        elif offset >= visible:
            overshoot = offset - visible + 1
            step = max(1, min(WHEEL_SCROLL_ROWS, overshoot))
            max_top = max(0, total - PROMPT_MAX_ROWS)
            new_top = min(max_top, top + step)
            shown = min(window_rows, total - new_top)
            target_row = new_top + max(1, shown) - 1
        else:
            target_row = top + offset
        index = index_at_cell(
            state.text,
            target_row,
            max(0, pointer.column - 2 - PROMPT_PREFIX_CELLS),
            prefix="",
            width=budget,
        )
        start, end = sorted((state.anchor, index))
        selection = (start, end) if start != end else None
        return replace(
            state, caret=index, selection=selection, notice="", view_top=new_top
        )
    if pointer.action == "release" and state.anchor is not None:
        if state.selection is not None:
            start, end = state.selection
            copied = state.text[start:end]
            if copied:
                return replace(
                    state,
                    anchor=None,
                    copied=copied,
                    notice=f"Copied {len(copied)} characters",
                )
        return replace(state, anchor=None)
    return state


def _insert_paste(state: PromptState, text: str) -> PromptState:
    """Insert pasted text at the caret, replacing any selection.

    Large pastes become a small text file plus a short placeholder token,
    so the draft never forces the terminal to redraw a huge block.
    """

    if not text:
        return state
    if state.selection is not None:
        start, end = state.selection
    else:
        start = end = max(0, min(len(state.text), state.caret))
    inserted = text
    attachments = state.attachments
    if should_attach(text, state.text):
        attachment = create_attachment(text, attachments)
        if attachment is not None:
            inserted = attachment.token
            attachments = (*attachments, attachment)
    combined = state.text[:start] + inserted + state.text[end:]
    return _edited(
        state, combined, start + len(inserted), attachments=attachments
    )


def _accept_mention(
    state: PromptState, mention: Mention, suggestion: PathSuggestion
) -> PromptState:
    """Embed the chosen path in place of the ``@`` token."""

    text, caret = accept_mention(state.text, mention, suggestion)
    return replace(
        _edited(state, text, caret),
        # A file is fully chosen; a directory leaves the palette open with a
        # trailing slash so the user can keep drilling into it.
        mention_dismissed=not suggestion.is_dir,
    )


def reduce_prompt_key(
    state: PromptState,
    key: str | PasteEvent,
    *,
    width: int | None = None,
    input_history: PromptHistory | None = None,
) -> PromptState:
    """Apply one key and keep the scroll window on the caret when needed."""

    next_state = _reduce_prompt_key_impl(
        state, key, width=width, input_history=input_history
    )
    if (
        width is not None
        and next_state is not state
        and (next_state.text != state.text or next_state.caret != state.caret)
    ):
        budget = _text_budget(width)
        old_rows = layout_text(state.text, budget)
        old_caret = max(0, min(len(state.text), state.caret))
        old_row = _caret_index(old_rows, old_caret)
        old_top = _resolved_top(state, old_rows, old_row, width)
        new_rows = layout_text(next_state.text, budget)
        new_caret = max(0, min(len(next_state.text), next_state.caret))
        new_row = _caret_index(new_rows, new_caret)
        new_top = sticky_top(
            old_top, new_row, len(new_rows), PROMPT_MAX_ROWS
        )
        next_state = replace(next_state, view_top=new_top)
    return next_state


def _reduce_prompt_key_impl(
    state: PromptState,
    key: str | PasteEvent,
    *,
    width: int | None = None,
    input_history: PromptHistory | None = None,
) -> PromptState:
    """Apply one key name and return the next prompt state.

    ``width`` lets Up/Down move the caret between the rows a long prompt
    wraps onto; without it the reducer cannot lay the prompt out.
    """

    if state.done or state.cancelled:
        return state
    if isinstance(key, PasteEvent):
        return _insert_paste(state, key.text)
    if key in ("interrupt", "ctrl_c"):
        return replace(state, cancelled=True)

    matches = [] if state.dismissed else suggestions_for(state.text)
    mention = None
    mentions: list[PathSuggestion] = []
    if not matches:
        mention = None if state.mention_dismissed else mention_at(
            state.text, state.caret
        )
        if mention is not None:
            mentions = mention_suggestions(
                state.text, state.caret, dismissed=state.mention_dismissed
            )
    if key == "esc":
        if matches:
            return replace(state, dismissed=True, selected=0, navigated=False)
        if mentions:
            return replace(
                state,
                mention_dismissed=True,
                mention_index=0,
                mention_navigated=False,
            )
        return _edited(state, "", 0)
    if key in ("up", "down"):
        delta = -1 if key == "up" else 1
        # A recalled slash command opens its own suggestion list. While the
        # text is still that history entry, the arrows must keep walking the
        # history; otherwise the list traps them on the same command.
        browsing = input_history is not None and input_history.showing(
            state.text
        )
        if matches and not browsing:
            return replace(
                state,
                selected=(state.selected + delta) % len(matches),
                navigated=True,
                dismissed=False,
            )
        if mentions and not browsing:
            return replace(
                state,
                mention_index=(state.mention_index + delta) % len(mentions),
                mention_navigated=True,
                mention_dismissed=False,
            )
        # A prompt that wraps onto several rows scrolls with the caret
        # first (the shell convention): Up/Down move between the rows of
        # the current text, and only at the first/last row do they recall
        # submitted prompts. History used to win unconditionally, which
        # left a long prompt unscrollable whenever any history existed.
        if width is not None:
            budget = _text_budget(width)
            row, total = caret_row_count(
                state.text, state.caret, prefix="", width=budget
            )
            at_edge = (delta < 0 and row == 0) or (delta > 0 and row >= total - 1)
            if not at_edge:
                caret = move_caret_row(
                    state.text,
                    state.caret,
                    delta,
                    prefix="",
                    width=budget,
                )
                if caret != state.caret:
                    return _moved(state, caret)
        if input_history is not None:
            recalled = (
                input_history.up(state.text)
                if key == "up"
                else input_history.down()
            )
            if recalled is not None:
                return _edited(state, recalled, len(recalled))
        return state
    if key in ("pgup", "pgdn") and width is not None:
        # Page through a long prompt a window at a time. PgUp is also the
        # history-view opener in read_line, which intercepts it before this
        # reducer when a conversation exists; with nothing to scroll back
        # to (or no history callback) the key lands here instead.
        step = -1 if key == "pgup" else 1
        caret = state.caret
        for _ in range(PROMPT_MAX_ROWS):
            moved = move_caret_row(
                state.text,
                caret,
                step,
                prefix="",
                width=_text_budget(width),
            )
            if moved == caret:
                break
            caret = moved
        if caret != state.caret:
            return _moved(state, caret)
        return state
    if key in ("tab", "enter") and mentions and mention is not None:
        suggestion = mentions[state.mention_index % len(mentions)]
        return _accept_mention(state, mention, suggestion)
    if key == "tab" and matches:
        spec = matches[state.selected]
        text = spec.name + (" " if spec.takes_arg else "")
        return replace(
            _edited(state, text, len(text)),
            dismissed=True,
        )
    if key == "enter":
        # A bare "/" is not a command; only an arrow move or a typed prefix
        # may turn Enter into a selection.
        if matches and (state.navigated or len(state.text) > 1):
            spec = matches[state.selected]
            if spec.requires_arg:
                text = spec.name + " "
                return replace(
                    _edited(state, text, len(text)),
                    dismissed=True,
                )
            return replace(state, text=spec.name, done=True)
        if state.text.strip() and state.text != "/":
            return replace(state, done=True)
        return state
    if key == "ctrl_u":
        return _edited(state, "", 0)
    if key == "ctrl_a":
        return _moved(state, 0)
    if key == "ctrl_e":
        return _moved(state, len(state.text))
    if key in ("ctrl_left", "alt_left"):
        return _moved(state, previous_word_start(state.text, state.caret))
    if key in ("ctrl_right", "alt_right"):
        return _moved(state, next_word_end(state.text, state.caret))
    if key in ("ctrl_backspace", "ctrl_w"):
        if state.selection is not None:
            start, end = state.selection
            text = state.text[:start] + state.text[end:]
            return _edited(state, text, start)
        text, caret = delete_word_before(state.text, state.caret)
        return _edited(state, text, caret)
    if key == "ctrl_delete":
        if state.selection is not None:
            start, end = state.selection
            text = state.text[:start] + state.text[end:]
            return _edited(state, text, start)
        text, caret = delete_word_after(state.text, state.caret)
        return _edited(state, text, caret)
    if key == "ctrl_k":
        return _edited(state, state.text[: state.caret], state.caret)
    if key == "backspace":
        if state.selection is not None:
            start, end = state.selection
            text = state.text[:start] + state.text[end:]
            return _edited(state, text, start)
        if state.caret > 0:
            text = state.text[: state.caret - 1] + state.text[state.caret :]
            return _edited(state, text, state.caret - 1)
        return _moved(state, state.caret)
    if key == "delete":
        if state.selection is not None:
            start, end = state.selection
            text = state.text[:start] + state.text[end:]
            return _edited(state, text, start)
        if state.caret < len(state.text):
            text = state.text[: state.caret] + state.text[state.caret + 1 :]
            return _edited(state, text, state.caret)
        return _moved(state, state.caret)
    if key == "left":
        return _moved(state, state.caret - 1)
    if key == "right":
        return _moved(state, state.caret + 1)
    if key == "home":
        return _moved(state, 0)
    if key == "end":
        return _moved(state, len(state.text))
    if len(key) == 1 and key.isprintable():
        if state.selection is not None:
            start, end = state.selection
            text = state.text[:start] + key + state.text[end:]
            return _edited(state, text, start + 1)
        text = state.text[: state.caret] + key + state.text[state.caret :]
        return _edited(state, text, state.caret + 1)
    return state


def visible_suggestions(
    matches: Sequence[CommandSpec], selected: int
) -> tuple[int, list[CommandSpec]]:
    """Keep the highlighted row on screen while the list scrolls."""

    total = len(matches)
    if total <= MAX_SUGGESTIONS:
        return 0, list(matches)
    start = max(0, min(selected - MAX_SUGGESTIONS // 2, total - MAX_SUGGESTIONS))
    return start, list(matches[start : start + MAX_SUGGESTIONS])


def _render_line(state: PromptState) -> Text:
    line = Text("You ", style="bold")
    line.append("› ", style="dim")
    text = state.text
    caret = max(0, min(len(text), state.caret))
    selection = state.selection
    if selection is None:
        line.append(text[:caret])
        line.append(CARET_GLYPH, style="reverse")
        line.append(text[caret:])
        return line
    start, end = selection
    # A reverse-video caret would vanish inside a reverse-video selection, so
    # the selected state uses a thin bar that keeps the glyph edge visible.
    caret_glyph = "▏"
    caret_style = "bold"
    ranges = ((0, start, ""), (start, end, "reverse"), (end, len(text), ""))
    inserted = False
    for left, right, style in ranges:
        if left > right:
            continue
        if not inserted and left <= caret <= right:
            line.append(text[left:caret], style=style)
            line.append(caret_glyph, style=caret_style)
            line.append(text[caret:right], style=style)
            inserted = True
        else:
            line.append(text[left:right], style=style)
    if not inserted:
        line.append(caret_glyph, style=caret_style)
    return line


def render_prompt(
    state: PromptState, *, width: int | None = None
) -> Group:
    """Draw the input rows and the suggestion panel when it applies.

    With a ``width`` the prompt shows at most :data:`PROMPT_MAX_ROWS` rows and
    prints how many lines wait above or below, so Up/Down can scroll a long
    prompt instead of it running off the screen.
    """

    parts: list[object] = []
    if width is None:
        parts.append(_render_line(state))
    else:
        content_width = _content_width(width)
        budget = _text_budget(width)
        all_rows = layout_text(state.text, budget)
        total = len(all_rows)
        caret = max(0, min(len(state.text), state.caret))
        caret_row = _caret_index(all_rows, caret)
        top = _resolved_top(state, all_rows, caret_row, width)
        last = min(total, top + PROMPT_MAX_ROWS)
        visible_count = max(1, last - top)
        styled = [
            _styled_row(
                state,
                all_rows[index],
                row_index=index,
                is_caret_row=(index == caret_row),
            )
            for index in range(top, last)
        ]
        marks = (
            scrollbar_marks(top, total, visible_count)
            if total > PROMPT_MAX_ROWS
            else []
        )
        box: list[Text] = []
        if top:
            noun = "line" if top == 1 else "lines"
            earlier = Text(f"  … {top} earlier {noun}", style="dim")
        else:
            earlier = Text("")
        box.append(box_row(earlier, content_width))
        for offset, row in enumerate(styled):
            bar = marks[offset] if offset < len(marks) else ""
            box.append(box_row(row, content_width, bar))
        hidden = total - last
        if hidden:
            noun = "line" if hidden == 1 else "lines"
            later = Text(f"  … {hidden} later {noun}", style="dim")
        else:
            later = Text("")
        box.append(box_row(later, content_width))
        if state.notice:
            footer_row = Text(state.notice, style="dim cyan")
        elif state.text:
            # Esc clears the whole draft in one press (after dismissing an
            # open palette). Shown only while there is something to clear,
            # and only when no notice is using the row.
            footer_row = Text("  esc clear", style="dim")
        else:
            footer_row = Text("")
        box.append(box_row(footer_row, content_width))
        for item in prune_attachments(state.text, state.attachments):
            label = Text(f"  {attachment_summary(item)}", style="dim cyan")
            box.append(box_row(label, content_width))
        parts.append(
            Panel(Group(*box), border_style="cyan", padding=(0, 1))
        )
    # Model info and context meter under the box, always reserved (blank
    # when unavailable) so they cannot resize the block either.
    info = model_info()
    parts.append(info if info is not None else Text(""))
    gauge = context_gauge()
    parts.append(gauge if gauge is not None else Text(""))
    if state.text.startswith("/") and not any(char.isspace() for char in state.text):
        matches = [] if state.dismissed else suggestions_for(state.text)
        table = Table.grid(padding=(0, 1))
        table.add_column(no_wrap=True)
        table.add_column(style="dim", overflow="ellipsis")
        start, rows = visible_suggestions(matches, state.selected)
        if start > 0:
            table.add_row(Text("↑ more", style="dim"), Text(""))
        for offset, spec in enumerate(rows):
            index = start + offset
            selected = index == state.selected
            style = "reverse" if selected else ""
            label = Text(no_wrap=True)
            label.append(spec.name, style=style)
            if spec.takes_arg:
                label.append("  ⋯", style=style or "cyan")
            if spec.state:
                label.append("   ")
                mark = "\u25cf" if spec.state == "ON" else "\u25cb"
                badge = (
                    "bold green"
                    if spec.state == "ON"
                    else (style or "dim")
                )
                label.append(f"{mark} {spec.state}", style=badge)
            table.add_row(label, Text(spec.description, style=style))
        if start + len(rows) < len(matches):
            table.add_row(Text("↓ more", style="dim"), Text(""))
        if not matches:
            table.add_row(Text("No matching command", style="dim"), Text(""))
        title = f"Commands ({len(matches)})" if matches else "Commands"
        parts.append(Panel(table, title=title, border_style="cyan"))
        parts.append(
            Text(
                "↑/↓ choose    Enter run    Tab complete    Esc hide · "
                "Esc clear    ⋯ takes arguments",
                style="dim",
            )
        )
    elif not state.mention_dismissed:
        mention = mention_at(state.text, state.caret)
        if mention is not None:
            matches = mention_suggestions(state.text, state.caret)
            parts.append(render_mention_panel(matches, state.mention_index))
            parts.append(
                Text(
                    "↑/↓ choose    Enter/Tab insert    Esc hide · Esc clear",
                    style="dim",
                )
            )
    return Group(*parts)


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _pointer_from(event: MouseEvent, height: int) -> Pointer | None:
    row = block_row(event.y, event.cursor_row, height)
    if row is None:
        return None
    return Pointer(
        action=event.action,
        row=row,
        column=event.x - 1,
        button=event.button,
    )


def _framed_pointer_any(
    event: MouseEvent, frame: TerminalFrame
) -> Pointer | None:
    """Map any pointer row past/before the bottom block for drag capture."""

    if frame.bottom_rows <= 0:
        return None
    row = event.y - 1 - frame.bottom_top
    if row >= frame.bottom_rows:
        row = frame.bottom_rows - 1
    return Pointer(
        action=event.action,
        row=row,
        column=event.x - 1,
        button=event.button,
    )


def _framed_pointer(
    event: MouseEvent, frame: TerminalFrame, state: PromptState
) -> Pointer | None:
    """Map a frame viewport press onto prompt-block coordinates.

    The prompt block is the frame's bottom block. Its first row is where the
    last repaint actually painted it (``bottom_top``): when the block is
    taller than the terminal the visible part is its top, so deriving the
    start from the full block height would misplace every click. Rows past
    the painted end clamp to the last block row instead of being dropped —
    on a very short terminal the block's tail is cropped, and a click on
    the last visible row should still land in the prompt, not nowhere.
    """

    bottom_rows = frame.bottom_rows
    row = event.y - 1 - frame.bottom_top
    if row < 0:
        return None
    if row >= bottom_rows:
        row = bottom_rows - 1
    if row < 0:
        return None
    return Pointer(
        action=event.action,
        row=row,
        column=event.x - 1,
        button=event.button,
    )


def _copy_stream(console: Console, frame: TerminalFrame | None) -> Any:
    """Stream for clipboard writes.

    In frame mode ``console.file`` is the capture proxy, which would swallow
    the OSC 52 sequence into the chat buffer; the frame's real stream is the
    only path to the terminal.
    """

    if frame is not None and frame.active:
        stream = frame.output_stream
        if stream is not None:
            return stream
    return console.file


def read_line(
    console: Console,
    *,
    stop: threading.Event | None = None,
    history: Callable[[], Sequence[Any]] | None = None,
    history_partial: bool = False,
    input_history: PromptHistory | None = None,
) -> str:
    """Read one chat line with live suggestions; fall back without a TTY.

    ``stop`` lets a caller interrupt the read from another thread (for example
    when Ctrl+C reaches the main thread while this loop runs in a worker). The
    loop polls it, so the worker never outlives the chat and the terminal is
    restored.

    ``history`` supplies the conversation for the scrollable history view. PgUp
    opens it. In a normal session the wheel is never taken by the app: the
    first wheel report hands mouse tracking back to the terminal, so it scrolls
    its own saved lines with its normal scrollbar.

    ``history_partial`` marks a resumed transcript that printed only its newest
    turns. There the wheel-up opens the view, because the terminal's scrollback
    has nothing older to show; the view loads older turns as the reader scrolls
    up. A key press takes the pointer back for clicks.
    """

    if not _interactive():
        return Prompt.ask("[bold]You[/bold]")
    if input_history is None:
        input_history = PromptHistory()
    state = PromptState()
    try:
        with KeyReader() as reader:
            frame = get_frame()
            if frame is None or not frame.active:
                frame = ensure_frame(
                    console,
                    bottom=lambda: render_prompt(state, width=console.width),
                    history=history,
                )
            framed = frame is not None and frame.active

            live: Live | None = None
            if not framed:
                live = Live(
                    render_prompt(state, width=console.width),
                    console=console,
                    auto_refresh=False,
                    transient=True,
                    vertical_overflow="crop",
                )
                live.start(refresh=True)
            else:
                assert frame is not None
                frame.set_bottom(
                    lambda: render_prompt(state, width=console.width)
                )

            def repaint() -> None:
                if live is not None:
                    live.update(
                        render_prompt(state, width=console.width), refresh=True
                    )
                elif frame is not None:
                    frame.repaint()

            def browse_history() -> None:
                if history is None:
                    return
                messages = history()
                if not has_conversation(messages):
                    # Opening an empty alt screen just flashes and returns; a
                    # notice explains why the wheel did nothing instead.
                    state.notice = "Nothing to scroll back to yet."
                    repaint()
                    return
                if framed:
                    # The frame is already the always-on view: PgUp scrolls
                    # the chat itself, older turns load near the top.
                    assert frame is not None
                    frame.scroll_to("pgup")
                    return
                assert live is not None
                live.stop()
                try:
                    HistoryViewer(console, messages, reader, stop=stop).run()
                except Exception as error:  # noqa: BLE001 - reading history is optional
                    # A pager that cannot open must not kill the prompt, but a
                    # silent wheel-up that does nothing would be confusing.
                    try:
                        console.print(
                            Text(f"History view unavailable: {error}", style="dim")
                        )
                    except Exception:  # noqa: BLE001 - the notice is best-effort
                        pass
                finally:
                    # The prompt block was transient; redraw it once the pager
                    # has restored the normal screen.
                    try:
                        live.start(refresh=True)
                    except Exception:  # noqa: BLE001 - the reader will error out
                        pass

            # The frame paints its own reverse-video selection; the console
            # attribute overlay is only for a chat without a frame.
            selection = ScreenSelection(paint_highlight=not framed)
            if framed:
                assert frame is not None
                frame.clear_selection()
            dragging_prompt = False
            drag_pointer: Pointer | None = None
            last_drag_scroll = 0.0
            # Set after the wheel hands control to the terminal. The prompt is
            # not repainted until a key takes the pointer back, so the viewport
            # cannot snap away from the lines the reader is looking at.
            mouse_released = False
            try:
                while not state.done and not state.cancelled:
                    if stop is not None and stop.is_set():
                        return ""
                    key = reader.read(0.05)
                    if key is None:
                        if dragging_prompt and drag_pointer is not None:
                            now = time.monotonic()
                            if (
                                now - last_drag_scroll >= DRAG_SCROLL_SECONDS
                                and _prompt_pointer_outside(
                                    drag_pointer, state, console.width
                                )
                            ):
                                before = state
                                state = reduce_prompt_mouse(
                                    state,
                                    _edge_prompt_pointer(
                                        drag_pointer, state, console.width
                                    ),
                                    width=console.width,
                                )
                                last_drag_scroll = now
                                if state != before:
                                    repaint()
                        continue
                    if key == "resize":
                        # The frame recomputes its layout (and re-wraps
                        # history) on the next repaint; the Live prompt
                        # repaints at the new size.
                        repaint()
                        continue
                    if isinstance(key, MouseEvent):
                        if framed and key.action == "wheel":
                            # Wheel anywhere over the prompt block (the
                            # bordered box plus its reserved rows) belongs
                            # to the prompt: it scrolls the draft, and at
                            # the draft's edges it simply does nothing. The
                            # frame must never see wheel events from over
                            # the prompt, or the chat behind it scrolls
                            # while the reader is aiming at the prompt.
                            # Claiming the whole block — not just the input
                            # rows — makes the target insensitive to exact
                            # row geometry while the block repaints.
                            assert frame is not None
                            wheel_pointer = _framed_pointer(key, frame, state)
                            if wheel_pointer is not None:
                                delta = (
                                    -WHEEL_SCROLL_ROWS
                                    if key.wheel > 0
                                    else WHEEL_SCROLL_ROWS
                                )
                                before = state
                                state = _scroll_prompt(
                                    state, delta, console.width
                                )
                                if state != before:
                                    repaint()
                                continue
                        if (
                            dragging_prompt
                            and key.action in ("drag", "release")
                        ):
                            width = console.width
                            if key.action == "drag":
                                if framed:
                                    assert frame is not None
                                    pointer = _framed_pointer_any(key, frame)
                                else:
                                    assert live is not None
                                    shape = live._live_render._shape
                                    pointer = _pointer_from(
                                        key, shape[1] if shape else 0
                                    )
                                if pointer is None:
                                    pointer = drag_pointer
                                if pointer is not None:
                                    pointer = replace(pointer, action="drag")
                                    state = reduce_prompt_mouse(
                                        state, pointer, width=width
                                    )
                                    drag_pointer = pointer
                                    last_drag_scroll = time.monotonic()
                            else:
                                if drag_pointer is None:
                                    drag_pointer = Pointer("release", 0, 0, 0)
                                state = reduce_prompt_mouse(
                                    state,
                                    replace(drag_pointer, action="release"),
                                    width=width,
                                )
                                dragging_prompt = False
                                drag_pointer = None
                            if state.copied:
                                ok = copy_text(
                                    state.copied,
                                    stream=_copy_stream(console, frame),
                                )
                                if not ok:
                                    state = replace(
                                        state, notice="Clipboard unavailable"
                                    )
                                state = replace(state, copied="")
                            repaint()
                            continue
                        if framed:
                            assert frame is not None
                            if frame.handle_mouse(key):
                                # One-shot: only this press may end the read,
                                # never a flag left over from an earlier click.
                                if frame.take_exit_request():
                                    return ""
                                continue
                            # A press outside the frame's controls falls
                            # through to prompt caret/selection handling.
                        if mouse_released:
                            # Reports in flight while the terminal scrolled.
                            continue
                        if key.action == "wheel":
                            # Locate the pointer inside the prompt block
                            # (input rows plus the hint/info rows below).
                            if framed:
                                assert frame is not None
                                wheel_pointer = _framed_pointer(key, frame, state)
                                block_rows = frame.bottom_rows
                            else:
                                assert live is not None
                                shape = live._live_render._shape
                                wheel_pointer = _pointer_from(
                                    key, shape[1] if shape else 0
                                )
                                block_rows = shape[1] if shape else 0
                            over_block = (
                                wheel_pointer is not None
                                and 0 <= wheel_pointer.row < block_rows
                            )
                            if over_block:
                                # Anywhere over the prompt block: the wheel
                                # belongs to the prompt (scroll the draft, or
                                # swallow at its edges) — never hand it to the
                                # terminal's scrollback or the frame's chat.
                                delta = (
                                    -WHEEL_SCROLL_ROWS
                                    if key.wheel > 0
                                    else WHEEL_SCROLL_ROWS
                                )
                                before = state
                                state = _scroll_prompt(
                                    state, delta, console.width
                                )
                                if state != before:
                                    repaint()
                                continue
                            if history_partial:
                                # A resumed transcript printed only its newest
                                # turns, so the terminal cannot scroll further;
                                # the view loads the rest as the reader goes up.
                                if key.wheel > 0:
                                    browse_history()
                                continue
                            # Native scrolling: give the terminal its
                            # scrollback (and scrollbar) back.
                            if reader.release_mouse():
                                mouse_released = True
                            continue
                        if framed:
                            # The prompt block sits at the bottom of the
                            # frame; convert the viewport press into block
                            # coordinates from the frame's bottom height.
                            assert frame is not None
                            pointer = _framed_pointer(key, frame, state)
                            block_rows = frame.bottom_rows
                        else:
                            assert live is not None
                            shape = live._live_render._shape
                            height = shape[1] if shape else 0
                            pointer = _pointer_from(key, height)
                            block_rows = height
                        width = console.width
                        lead, visible = _prompt_block_geometry(state, width)
                        inside = (
                            pointer is not None
                            and lead <= pointer.row < lead + visible
                        )
                        if key.action == "press":
                            dragging_prompt = inside
                            drag_pointer = pointer if inside else None
                            if inside and pointer is not None:
                                state = reduce_prompt_mouse(
                                    state, pointer, width=width
                                )
                            elif key.button == 0:
                                in_block = (
                                    pointer is not None
                                    and 0 <= pointer.row < block_rows
                                )
                                if in_block:
                                    # Hint/notice/attachment rows inside the
                                    # prompt box must not start a chat drag.
                                    state = replace(
                                        state, selection=None, anchor=None
                                    )
                                    if framed:
                                        assert frame is not None
                                        frame.clear_selection()
                                else:
                                    selection.press(key.x, key.y)
                                    state = replace(
                                        state, selection=None, anchor=None
                                    )
                                    if framed:
                                        assert frame is not None
                                        frame.set_selection(
                                            (key.x, key.y), (key.x, key.y)
                                        )
                        elif key.action == "drag":
                            selection.drag(key.x, key.y)
                            if framed:
                                assert frame is not None
                                frame.set_selection(
                                    selection.anchor or (key.x, key.y),
                                    (key.x, key.y),
                                )
                                # The frame already painted the highlight;
                                # a normal repaint would only add work.
                                continue
                        elif key.action == "release":
                            anchor = selection.anchor
                            frame_text = ""
                            if framed and anchor is not None and anchor != (
                                key.x,
                                key.y,
                            ):
                                assert frame is not None
                                frame_text = frame.selection_text(
                                    anchor, (key.x, key.y)
                                )
                            copied = selection.release(key.x, key.y)
                            if framed:
                                assert frame is not None
                                frame.clear_selection()
                                copied = frame_text or None
                            if copied:
                                ok = copy_text(
                                    copied, stream=_copy_stream(console, frame)
                                )
                                state = replace(
                                    state,
                                    notice=(
                                        f"Copied {len(copied)} characters"
                                        if ok
                                        else "Clipboard unavailable"
                                    ),
                                )
                            dragging_prompt = False
                            drag_pointer = None
                        if state.copied:
                            ok = copy_text(
                                state.copied, stream=_copy_stream(console, frame)
                            )
                            if not ok:
                                state = replace(
                                    state, notice="Clipboard unavailable"
                                )
                            state = replace(state, copied="")
                        repaint()
                        continue
                    if mouse_released:
                        # Typing means the reader is back at the prompt: take
                        # the pointer again for click-to-caret.
                        mouse_released = False
                        reader.grab_mouse()
                    if (
                        key in ("pgup", "pgdn")
                        and _prompt_scrollable(state, console.width)
                    ):
                        # Page the prompt itself. The frame would otherwise
                        # claim PgUp/PgDn for chat scrolling first, and the
                        # history view below would swallow PgUp entirely.
                        # A short prompt falls through to both, as before.
                        state = reduce_prompt_key(
                            state,
                            key,
                            width=console.width,
                            input_history=input_history,
                        )
                        repaint()
                        continue
                    if framed:
                        assert frame is not None
                        if frame.handle_key(key):
                            continue
                    if key == "pgup" and history is not None:
                        browse_history()
                        continue
                    # Typing dismisses ephemeral command feedback (worktree
                    # toggle/resolve notices) instead of leaving it pinned.
                    if framed:
                        assert frame is not None
                        frame.clear_notice()
                    state = reduce_prompt_key(
                        state,
                        key,
                        width=console.width,
                        input_history=input_history,
                    )
                    repaint()
            finally:
                if live is not None:
                    live.stop()
    except Exception:  # noqa: BLE001 - raw input is optional, never fatal
        return Prompt.ask("[bold]You[/bold]")
    if state.cancelled:
        raise KeyboardInterrupt
    compact = state.text
    text = expand_attachments(compact, state.attachments)
    if compact.strip():
        # Slash commands are not chat messages: echoing them as "You: ..."
        # leaves a transcript impression the user never sent. They still
        # go to history so Up recalls them. Attached pastes stay compact on
        # screen while the expanded text is what gets sent.
        if not compact.strip().startswith("/"):
            console.print(Text.assemble(("You: ", "bold"), compact))
            input_history.remember(text)
        else:
            input_history.remember(compact)
            text = compact
    return text


__all__ = [
    "COMMANDS",
    "CommandSpec",
    "PROMPT_PREFIX",
    "Pointer",
    "PromptState",
    "command_specs",
    "read_line",
    "reduce_prompt_key",
    "reduce_prompt_mouse",
    "render_prompt",
    "set_command_state_provider",
    "suggestions_for",
    "visible_suggestions",
]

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
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Sequence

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
    block_row,
    caret_cell,
    caret_row_count,
    index_at_cell,
    layout_rows,
    move_caret_row,
    window_top,
)
from unboundcode.agent.transcript_view import HistoryViewer, has_conversation
from unboundcode.cli_help import SESSION_COMMANDS

MAX_SUGGESTIONS = 8
PROMPT_PREFIX = "You › "
PROMPT_PREFIX_CELLS = len(PROMPT_PREFIX)
CARET_GLYPH = "▌"
# A long prompt scrolls inside this many rows; the window follows the caret.
PROMPT_MAX_ROWS = 6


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


def _edited(state: PromptState, text: str, caret: int) -> PromptState:
    return replace(
        state,
        text=text,
        caret=max(0, min(len(text), caret)),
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


def _inner_width(width: int) -> int:
    """Usable text width inside the bordered prompt box (border + padding).

    One spare cell beyond border+padding: the caret glyph is inserted into
    the rendered row, and without the spare a full row wraps an extra line
    whenever the caret lands at a wrap boundary — resizing the box by a row
    mid-scroll (the flakiness this fixed-height box exists to prevent).
    """

    return max(8, width - 5)


def _prompt_layout(
    state: PromptState, width: int
) -> tuple[list[Text], int]:
    """Painted prompt rows and the first one the window shows.

    Rows come from the cached arithmetic layout (one wrap pass per text),
    not a fresh Rich render of the whole draft: a large paste used to cost
    a full render per keypress. Only the visible window is styled here;
    callers slice ``rows[top:last]`` themselves.
    """

    rows, top = _visible_prompt_rows(state, width)
    return rows, top


def _visible_prompt_rows(
    state: PromptState, width: int
) -> tuple[list[Text], int]:
    """Styled visible rows (at most ``PROMPT_MAX_ROWS``) and window top."""

    inner = _inner_width(width)
    plain_rows, offsets = layout_rows(state.text, PROMPT_PREFIX, inner)
    caret = max(0, min(len(state.text), state.caret))
    row = caret_cell(state.text, caret, prefix=PROMPT_PREFIX, width=inner)[0]
    top = window_top(row, len(plain_rows), PROMPT_MAX_ROWS)
    last = min(len(plain_rows), top + PROMPT_MAX_ROWS)
    visible = [
        _styled_row(state, plain_rows[i], offsets[i], is_caret_row=(i == row))
        for i in range(top, last)
    ]
    return visible, top


def _styled_row(
    state: PromptState, plain: str, start: int, *, is_caret_row: bool
) -> Text:
    """One wrapped row with prefix/caret/selection styling applied.

    ``start`` is the row's offset into ``PROMPT_PREFIX + text``. Only the
    visible slice is built, so rendering stays O(window) for any draft size.
    """

    row = Text()
    text = state.text
    prefix_len = len(PROMPT_PREFIX)
    # Combined offsets -> text offsets (the prefix occupies the head).
    row_start = start - prefix_len
    row_end = row_start + len(plain)
    caret = max(0, min(len(text), state.caret))
    selection = state.selection
    # Prefix portion (first row only, when the window starts at the top).
    if start < prefix_len:
        head = plain[: prefix_len - start]
        row.append(head[:2], style="bold")
        if len(head) > 2:
            row.append(head[2:], style="dim")
    seg_start = max(row_start, 0)
    seg_end = min(row_end, len(text))
    if seg_end <= seg_start:
        if is_caret_row and selection is None:
            row.append(CARET_GLYPH, style="reverse")
        return row
    if selection is None:
        if is_caret_row and seg_start <= caret <= seg_end:
            if caret > seg_start:
                row.append(text[seg_start:caret])
            row.append(CARET_GLYPH, style="reverse")
            if caret < seg_end:
                row.append(text[caret:seg_end])
        else:
            row.append(text[seg_start:seg_end])
        return row
    sel_start, sel_end = selection
    caret_glyph = "▏"
    segments = (
        (seg_start, max(seg_start, sel_start), ""),
        (max(seg_start, sel_start), min(seg_end, sel_end), "reverse"),
        (min(seg_end, sel_end), seg_end, ""),
    )
    inserted = False
    for left, right, style in segments:
        if left > right:
            continue
        if not inserted and is_caret_row and left <= caret <= right:
            if caret > left:
                row.append(text[left:caret], style=style)
            row.append(caret_glyph, style="bold")
            if caret < right:
                row.append(text[caret:right], style=style)
            inserted = True
        else:
            row.append(text[left:right], style=style)
    if is_caret_row and not inserted:
        row.append(caret_glyph, style="bold")
    return row


def _prompt_rows(state: PromptState, width: int) -> int:
    rows, top = _prompt_layout(state, width)
    return len(rows)


def _prompt_block_geometry(
    state: PromptState, width: int
) -> tuple[int, int]:
    """(lead, visible) input-row span inside the painted prompt block.

    The bordered box reserves: row 0 = top border, row 1 = earlier-lines
    hint (always present, blank when nothing is hidden above), then the
    visible input rows. The span is stable under scrolling and typing, so
    a stationary mouse keeps pointing at the same text row.
    """

    rows, _top = _prompt_layout(state, width)
    return 2, len(rows)


def _prompt_scrollable(state: PromptState, width: int) -> bool:
    """True when the prompt wraps beyond the visible window."""

    plain_rows, _offsets = layout_rows(
        state.text, PROMPT_PREFIX, _inner_width(width)
    )
    return len(plain_rows) > PROMPT_MAX_ROWS


def reduce_prompt_mouse(
    state: PromptState, pointer: Pointer, *, width: int
) -> PromptState:
    """Apply one mouse event. Offsets are relative to the prompt block."""

    if state.done or state.cancelled or pointer.button != 0:
        return state
    rows, top = _prompt_layout(state, width)
    visible = max(1, len(rows))
    # Top border row + always-reserved "… N earlier lines" row.
    lead = 2
    if pointer.action == "press":
        offset = pointer.row - lead
        if offset < 0 or offset >= visible:
            return state
    else:
        # Dragging past the last line still extends the selection to the end.
        offset = max(0, min(visible - 1, pointer.row - lead))
    row = top + offset
    index = index_at_cell(
        state.text,
        row,
        max(0, pointer.column - 2),
        prefix=PROMPT_PREFIX,
        width=_inner_width(width),
    )
    if pointer.action == "press":
        return replace(
            state,
            caret=index,
            anchor=index,
            selection=None,
            notice="",
        )
    if pointer.action == "drag" and state.anchor is not None:
        start, end = sorted((state.anchor, index))
        selection = (start, end) if start != end else None
        return replace(state, caret=index, selection=selection, notice="")
    if pointer.action == "release" and state.anchor is not None:
        if state.selection is not None:
            start, end = state.selection
            copied = state.text[start:end]
            if copied:
                return replace(
                    state,
                    copied=copied,
                    notice=f"Copied {len(copied)} characters",
                )
        return state
    return state


def _insert_paste(state: PromptState, text: str) -> PromptState:
    """Insert pasted text at the caret, replacing any selection.

    Newlines inside the paste are kept: a copied block is one prompt, not one
    Enter press per line.
    """

    if not text:
        return state
    if state.selection is not None:
        start, end = state.selection
    else:
        start = end = max(0, min(len(state.text), state.caret))
    combined = state.text[:start] + text + state.text[end:]
    return _edited(state, combined, start + len(text))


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
            inner = _inner_width(width)
            row, total = caret_row_count(
                state.text, state.caret, prefix=PROMPT_PREFIX, width=inner
            )
            at_edge = (delta < 0 and row == 0) or (delta > 0 and row >= total - 1)
            if not at_edge:
                caret = move_caret_row(
                    state.text,
                    state.caret,
                    delta,
                    prefix=PROMPT_PREFIX,
                    width=inner,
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
                prefix=PROMPT_PREFIX,
                width=_inner_width(width),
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
        rows, top = _prompt_layout(state, width)
        total, _offsets = layout_rows(
            state.text, PROMPT_PREFIX, _inner_width(width)
        )
        # Bordered, fixed-height box: the earlier/later hint rows and the
        # esc-clear row are ALWAYS reserved (blank when not applicable), so
        # the box height — and every row's screen position — never changes
        # while typing or scrolling. Toggling rows used to shift the block
        # under a stationary mouse, making wheel scrolling lose its target.
        box: list[object] = []
        if top:
            noun = "line" if top == 1 else "lines"
            box.append(Text(f"  … {top} earlier {noun}", style="dim"))
        else:
            box.append(Text(""))
        box.extend(rows)
        hidden = len(total) - top - len(rows)
        if hidden:
            noun = "line" if hidden == 1 else "lines"
            box.append(Text(f"  … {hidden} later {noun}", style="dim"))
        else:
            box.append(Text(""))
        if state.notice:
            box.append(Text(state.notice, style="dim cyan"))
        elif state.text:
            # Esc clears the whole draft in one press (after dismissing an
            # open palette). Shown only while there is something to clear,
            # and only when no notice is using the row.
            box.append(Text("  esc clear", style="dim"))
        else:
            box.append(Text(""))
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
                "↑/↓ choose    Enter run    Tab complete    Esc hide · Esc clear    ⋯ takes arguments",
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


def _framed_pointer(
    event: MouseEvent, frame: TerminalFrame, state: PromptState
) -> Pointer | None:
    """Map a frame viewport press onto prompt-block coordinates.

    The prompt block is the frame's bottom block. Its first row is where the
    last repaint actually painted it (``bottom_top``): when the block is
    taller than the terminal the visible part is its top, so deriving the
    start from the full block height would misplace every click.
    """

    bottom_rows = frame.bottom_rows
    row = event.y - 1 - frame.bottom_top
    if row < 0 or row >= bottom_rows:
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
                                step = -1 if key.wheel > 0 else 1
                                caret = move_caret_row(
                                    state.text,
                                    state.caret,
                                    step,
                                    prefix=PROMPT_PREFIX,
                                    width=_inner_width(console.width),
                                )
                                if caret != state.caret:
                                    state = _moved(state, caret)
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
                                step = -1 if key.wheel > 0 else 1
                                caret = move_caret_row(
                                    state.text,
                                    state.caret,
                                    step,
                                    prefix=PROMPT_PREFIX,
                                    width=_inner_width(console.width),
                                )
                                if caret != state.caret:
                                    state = _moved(state, caret)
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
                        else:
                            assert live is not None
                            shape = live._live_render._shape
                            height = shape[1] if shape else 0
                            pointer = _pointer_from(key, height)
                        width = console.width
                        lead, visible = _prompt_block_geometry(state, width)
                        inside = (
                            pointer is not None
                            and lead <= pointer.row < lead + visible
                        )
                        if key.action == "press":
                            dragging_prompt = inside
                            if inside and pointer is not None:
                                state = reduce_prompt_mouse(
                                    state, pointer, width=width
                                )
                            elif key.button == 0:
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
                            if dragging_prompt and pointer is not None:
                                state = reduce_prompt_mouse(
                                    state, pointer, width=width
                                )
                            else:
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
                            if dragging_prompt and pointer is not None:
                                state = reduce_prompt_mouse(
                                    state, pointer, width=width
                                )
                            else:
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
    text = state.text
    if text.strip():
        # Slash commands are not chat messages: echoing them as "You: ..."
        # leaves a transcript impression the user never sent. They still
        # go to history so Up recalls them.
        if not text.strip().startswith("/"):
            console.print(Text.assemble(("You: ", "bold"), text))
        input_history.remember(text)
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

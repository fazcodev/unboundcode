"""Terminal queue dock, pure key reducer, and interactive input session.

The reducer is the unit-test seam: it takes a state and one key name and returns
the next state, mutating the queue only through its public API. ``QueueDock``
renders that state with Rich, and ``QueueInputSession`` connects a raw key
reader to the reducer on the event loop.
"""

from __future__ import annotations

import asyncio
import textwrap
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from unboundcode.agent.chat_prompt import (
    CommandSpec,
    suggestions_for,
    visible_suggestions,
)
from unboundcode.agent.context_gauge import context_gauge
from unboundcode.agent.model_info import model_info
from unboundcode.agent.path_complete import (
    PathSuggestion,
    accept_mention,
    mention_at,
    mention_panel_height,
    mention_suggestions,
    refresh_path_index,
    render_mention_panel,
)
from unboundcode.agent.prompt_history import PromptHistory
from unboundcode.agent.prompt_queue import PromptQueue, QueuedPrompt
from unboundcode.agent.terminal_clipboard import copy_text
from unboundcode.agent.terminal_edit import (
    delete_word_after,
    delete_word_before,
    next_word_end,
    previous_word_start,
)
from unboundcode.agent.terminal_frame import TerminalFrame, get_frame
from unboundcode.agent.terminal_keys import Key, KeyReader, MouseEvent, PasteEvent
from unboundcode.agent.terminal_output import BufferedOutput
from unboundcode.agent.terminal_screen import ScreenSelection
from unboundcode.agent.terminal_text import block_row, clamp_index
from unboundcode.agent.transcript_view import HistoryViewer, has_conversation


class InputGuard(Protocol):
    """Suspends terminal input and the dock around a permission prompt."""

    def suspend(self) -> None: ...

    def resume(self) -> None: ...

    def queue_quiescence_remaining(self) -> float: ...


CLEAR_ROW = "__clear__"
QUIET_WINDOW = 0.4
NOTICE_SECONDS = 2.5
HOLD_NOTICE = "Turn complete · Enter sends this draft · Esc discards"
FOOTER = "↑/↓ select · [ ] reorder · Del remove · Enter/clear · Alt+Q"
DRAFT_PREFIX = "▌ You (queued): "
DRAFT_PREFIX_CELLS = len(DRAFT_PREFIX)
REASONING_LINES = 3
# Rows the dock keeps for itself (status line, input row, margins) when the
# thinking box expands over the screen.
REASONING_DOCK_ROWS = 6
# A long draft wraps instead of being clipped; the window follows the caret.
DRAFT_MAX_ROWS = 6
# Columns reserved on the right for the "Queue N · Alt+Q" hint.
DRAFT_HINT_CELLS = 20
# A help page opens in its own small box above the input and stays until Esc.
REFERENCE_ROWS = 12
REFERENCE_MIN_ROWS = 4


def quiescence_remaining(
    expanded: bool,
    last_view_key_at: float,
    now: float | None = None,
    quiet: float = QUIET_WINDOW,
) -> float:
    """Seconds until the queue view has been quiet long enough to drain."""

    if not expanded:
        return 0.0
    current = time.monotonic() if now is None else now
    return max(0.0, quiet - (current - last_view_key_at))


@dataclass
class QueueUIState:
    expanded: bool = False
    selected_id: str | None = None
    draft: str = ""
    caret: int = 0
    notice: str = ""
    notice_until: float = 0.0
    # Animated line the renderer owns while the model is thinking.
    status: str = ""
    # Full reasoning received so far; the dock shows a short tail, and a
    # click opens or closes a taller window over the same live box.
    thinking: str = ""
    thinking_expanded: bool = False
    last_view_key_at: float = 0.0
    # Highlighted row in the command suggestions while the draft is "/word".
    command_index: int = 0
    command_navigated: bool = False
    # Set by Enter on a slash command; QueueInputSession consumes and executes
    # it without queueing it or adding anything to the model's messages.
    command_request: str = ""
    # Highlighted row in the @path palette, plus the Esc-dismissed state.
    mention_index: int = 0
    mention_navigated: bool = False
    mention_dismissed: bool = False
    # A help page shown above the input mid-turn. It stays until Esc so it
    # does not scroll away with the chat or the dock's own repaints.
    reference_title: str = ""
    reference: list[Text] | None = None
    reference_offset: int = 0


def expanded_rows(terminal_height: int | None) -> int:
    """Rows the expanded thinking box may use on this terminal."""

    rows = 40 if terminal_height is None else terminal_height
    return max(REASONING_LINES, rows - REASONING_DOCK_ROWS)


def reference_window(
    state: QueueUIState, terminal_height: int | None = None
) -> list[Text]:
    """Visible rows of the help box, from the current scroll offset."""

    rows = state.reference or []
    if not rows:
        return []
    limit = REFERENCE_ROWS
    if terminal_height is not None:
        limit = max(
            REFERENCE_MIN_ROWS, min(REFERENCE_ROWS, terminal_height - 12)
        )
    offset = max(0, min(state.reference_offset, max(0, len(rows) - limit)))
    return rows[offset : offset + limit]


def reference_height(
    state: QueueUIState, terminal_height: int | None = None
) -> int:
    """Rows taken by the help box, borders included (0 when closed)."""

    rows = reference_window(state, terminal_height)
    return len(rows) + 2 if rows else 0


def reference_scroll(
    state: QueueUIState, key: str, terminal_height: int | None = None
) -> bool:
    """Scroll the help box; False when the key is not a scroll key."""

    rows = state.reference or []
    if not rows:
        return False
    limit = len(reference_window(state, terminal_height))
    page = max(1, limit)
    offset = state.reference_offset
    if key == "up":
        offset -= 1
    elif key == "down":
        offset += 1
    elif key == "pgup":
        offset -= page
    elif key == "pgdn":
        offset += page
    elif key == "home":
        offset = 0
    elif key == "end":
        offset = len(rows) - limit
    else:
        return False
    state.reference_offset = max(0, min(offset, max(0, len(rows) - limit)))
    return True


def reasoning_window(
    state: QueueUIState,
    width: int,
    terminal_height: int | None = None,
) -> tuple[list[str], bool]:
    """Wrapped reasoning rows plus whether earlier rows were trimmed.

    Collapsed keeps the newest few rows. Expanded fills the screen, so the
    whole trace shows from the start whenever it fits, and the newest rows
    stay visible while new text streams past the screen height.
    """

    body = state.thinking.strip("\n")
    if not body:
        return [], False
    if state.thinking_expanded:
        # Expanded means the whole trace from the first line, with no
        # character-budget shortcut discarding the start. The caller
        # (frame/Live) crops to the screen, so correctness here is
        # "all lines, in order" — height is intentionally unused.
        limit = None
        tail = body
    else:
        limit = REASONING_LINES
        # Wrap only enough of the tail to fill the window, so a long
        # trace never costs a full re-wrap on every repaint.
        budget = max(400, limit * max(20, width) * 2)
        tail = body[-budget:]
    wrapped: list[str] = []
    for raw in tail.splitlines() or [""]:
        for row in (
            textwrap.wrap(
                raw,
                width=max(20, width - 2),
                break_long_words=True,
                break_on_hyphens=False,
                replace_whitespace=False,
                drop_whitespace=True,
            )
            or [""]
        ):
            # Blank rows come from paragraph breaks and from the separator
            # between completions; they read as gaps, so the box skips them.
            if row.strip():
                wrapped.append(row)
    if limit is None:
        # Expanded: every wrapped row, from the first line; never trimmed.
        return wrapped, False
    trimmed = len(tail) < len(body) or len(wrapped) > limit
    return wrapped[-limit:], trimmed


def reasoning_height(
    state: QueueUIState,
    width: int,
    terminal_height: int | None = None,
) -> int:
    """Rows taken by the reasoning box (0 when idle)."""

    lines, trimmed = reasoning_window(state, width, terminal_height)
    if not lines:
        return 0
    return 1 + (1 if trimmed else 0) + len(lines)


def _draft_inner_width(width: int) -> int:
    """Usable width inside the bordered draft box (border + padding)."""

    return max(24, width - 4)


def _collapsed_draft_row(
    state: QueueUIState,
    width: int,
    terminal_height: int | None = None,
) -> int:
    row = reasoning_height(state, width, terminal_height)
    if state.status:
        row += 1
    row += reference_height(state, terminal_height)
    # +2 for the draft box's top border and always-reserved earlier-hint row.
    return row + suggestion_panel_height(state) + 2


def _wrap_draft(text: str, width: int, first_width: int) -> list[tuple[int, str]]:
    """Split the draft into display rows as ``(start, text)`` pairs.

    Rows concatenate back to ``text`` exactly, so a click can be mapped to an
    index without a second wrap implementation. A newline from a paste starts
    a new row instead of being rendered as a broken line inside one.
    """

    width = max(8, width)
    first_width = max(8, first_width)
    rows: list[tuple[int, str]] = []
    start = 0
    total = len(text)
    while start < total:
        limit = first_width if not rows else width
        newline = text.find("\n", start)
        if newline != -1 and newline - start <= limit:
            rows.append((start, text[start:newline]))
            start = newline + 1
            continue
        end = start + limit
        if end >= total:
            rows.append((start, text[start:]))
            break
        cut = text.rfind(" ", start, end)
        if cut > start:
            rows.append((start, text[start : cut + 1]))
            start = cut + 1
        else:
            rows.append((start, text[start:end]))
            start = end
    if not rows:
        rows.append((0, ""))
    return rows


def draft_layout(
    state: QueueUIState, width: int
) -> tuple[list[tuple[int, str]], int, int]:
    """Wrapped draft rows, the first visible row, and the caret's row."""

    # One spare cell keeps the caret from spilling onto a new line; the hint
    # reserve keeps the right column from squeezing the text. Every row also
    # carries the prefix indent, so both first and later rows share a budget.
    available = max(24, width - DRAFT_HINT_CELLS)
    budget = max(8, available - DRAFT_PREFIX_CELLS - 1)
    rows = _wrap_draft(state.draft, budget, budget)
    caret = max(0, min(len(state.draft), state.caret))
    current = len(rows) - 1
    for index, (start, text) in enumerate(rows):
        if caret <= start + len(text):
            current = index
            break
    top = max(0, current - DRAFT_MAX_ROWS + 1)
    return rows, top, current


def _move_draft_row(state: QueueUIState, delta: int, width: int) -> QueueUIState:
    """Move the caret one display row up or down, keeping its column."""

    rows, _top, current = draft_layout(state, width)
    target = current + delta
    if target < 0 or target >= len(rows):
        return state
    start, text = rows[current]
    column = max(0, min(len(text), state.caret - start))
    start, text = rows[target]
    state.caret = start + min(column, len(text))
    state.command_index = 0
    state.command_navigated = False
    state.mention_index = 0
    state.mention_navigated = False
    state.mention_dismissed = False
    return state


def _command_query(state: QueueUIState) -> str:
    """The draft text whose command suggestions are showing, or ""."""

    text = state.draft
    if state.expanded or not text.startswith("/"):
        return ""
    if any(char.isspace() for char in text):
        return ""
    return text


def _command_matches(state: QueueUIState) -> list[CommandSpec]:
    query = _command_query(state)
    return suggestions_for(query) if query else []


def command_panel_height(state: QueueUIState) -> int:
    """Rows the suggestions panel adds above the input (0 when hidden)."""

    if not _command_query(state):
        return 0
    matches = _command_matches(state)
    start, rows = visible_suggestions(matches, state.command_index)
    body = len(rows) if rows else 1
    if matches and start > 0:
        body += 1
    if matches and start + len(rows) < len(matches):
        body += 1
    return body + 2  # panel borders


def _active_mention(state: QueueUIState):
    if state.expanded or state.mention_dismissed:
        return None
    return mention_at(state.draft, state.caret)


def _mention_matches(state: QueueUIState) -> list[PathSuggestion]:
    if _active_mention(state) is None:
        return []
    return mention_suggestions(state.draft, state.caret)


def suggestion_panel_height(state: QueueUIState) -> int:
    """Rows the command or @path palette adds above the input."""

    if _command_query(state):
        return command_panel_height(state)
    if _active_mention(state) is not None:
        return mention_panel_height(_mention_matches(state), state.mention_index)
    return 0


def _mention_panel(state: QueueUIState) -> Panel | None:
    if _active_mention(state) is None:
        return None
    return render_mention_panel(_mention_matches(state), state.mention_index)


def _command_panel(state: QueueUIState) -> Panel | None:
    """The idle prompt's command search, reproduced above the dock input."""

    if not _command_query(state):
        return None
    matches = _command_matches(state)
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(style="dim", overflow="ellipsis")
    start, rows = visible_suggestions(matches, state.command_index)
    if start > 0:
        table.add_row(Text("↑ more", style="dim"), Text(""))
    for offset, spec in enumerate(rows):
        index = start + offset
        selected = index == state.command_index
        style = "reverse" if selected else ""
        label = Text(no_wrap=True)
        label.append(spec.name, style=style)
        if spec.takes_arg:
            label.append("  ⋯", style=style or "cyan")
        if spec.state:
            mark = "●" if spec.state == "ON" else "○"
            label.append("   ")
            label.append(
                f"{mark} {spec.state}",
                style=(
                    "bold green"
                    if spec.state == "ON"
                    else (style or "dim")
                ),
            )
        table.add_row(label, Text(spec.description, style=style))
    if matches and start + len(rows) < len(matches):
        table.add_row(Text("↓ more", style="dim"), Text(""))
    if not matches:
        table.add_row(Text("No matching command", style="dim"), Text(""))
    title = f"Commands ({len(matches)})" if matches else "Commands"
    return Panel(table, title=title, border_style="cyan", padding=(0, 1))


def _preview(text: str, limit: int = 52) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    one_line = " ".join(normalized.replace("\n", " ⏎ ").split())
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def _notify(state: QueueUIState, text: str, now: float) -> None:
    state.notice = text
    state.notice_until = now + NOTICE_SECONDS


def _rows(queue: PromptQueue) -> list[str]:
    return [item.id for item in queue.snapshot()] + [CLEAR_ROW]


def _select_default(state: QueueUIState, queue: PromptQueue) -> None:
    rows = _rows(queue)
    if state.selected_id not in rows:
        state.selected_id = rows[0]


def _selection_after_removal(
    state: QueueUIState, queue: PromptQueue, removed_index: int
) -> None:
    ids = [item.id for item in queue.snapshot()]
    state.selected_id = ids[min(removed_index, len(ids) - 1)] if ids else CLEAR_ROW


def _move_selection(state: QueueUIState, queue: PromptQueue, delta: int) -> None:
    rows = _rows(queue)
    if state.selected_id not in rows:
        state.selected_id = rows[0]
    index = rows.index(state.selected_id)
    state.selected_id = rows[max(0, min(len(rows) - 1, index + delta))]


def _is_printable(key: str) -> bool:
    return len(key) == 1 and key.isprintable()


def _paste_draft(state: QueueUIState, text: str) -> QueueUIState:
    """Insert pasted text at the caret; its newlines stay inside one draft."""

    if not text:
        return state
    caret = max(0, min(len(state.draft), state.caret))
    state.draft = state.draft[:caret] + text + state.draft[caret:]
    state.caret = caret + len(text)
    return state


def _run_scroll_view(
    console: Console, messages: Sequence[Any], halt: threading.Event
) -> None:
    """Own the terminal for a scrolling history view (runs off the loop)."""

    with KeyReader() as reader:
        HistoryViewer(console, messages, reader, stop=halt).run()


def reduce_queue_key(
    state: QueueUIState,
    queue: PromptQueue,
    key: str | PasteEvent,
    *,
    now: float | None = None,
    width: int | None = None,
    history: PromptHistory | None = None,
) -> QueueUIState:
    """Apply one key and return the next UI state.

    Queue actions call the queue directly; everything else is pure state. The
    caller is responsible for recording ``last_view_key_at`` while expanded.
    ``width`` lets Up/Down scroll a draft that wraps onto more rows than the
    box shows; without it the reducer cannot lay the draft out.
    """

    current = time.monotonic() if now is None else now
    if isinstance(key, PasteEvent):
        if state.expanded:
            return state
        state = replace(state)
        _paste_draft(state, key.text)
        state.command_index = 0
        state.command_navigated = False
        state.mention_index = 0
        state.mention_navigated = False
        state.mention_dismissed = False
        return state
    if not isinstance(key, str):
        return state
    state = replace(state)
    if key == "alt_q":
        state.expanded = not state.expanded
        state.notice = ""
        if state.expanded:
            _select_default(state, queue)
        return state
    if key == "alt_t" and state.thinking.strip():
        # Keyboard equivalent of clicking the thinking box.
        state.thinking_expanded = not state.thinking_expanded
        return state
    if state.expanded:
        return _reduce_expanded(state, queue, key, current)
    return _reduce_collapsed(state, queue, key, current, width, history)


def _reduce_collapsed(
    state: QueueUIState,
    queue: PromptQueue,
    key: str,
    now: float,
    width: int | None = None,
    history: PromptHistory | None = None,
) -> QueueUIState:
    if key == "esc":
        if not state.mention_dismissed and mention_at(state.draft, state.caret):
            state.mention_dismissed = True
            state.mention_index = 0
            state.mention_navigated = False
            return state
        state.draft = ""
        state.caret = 0
        state.command_index = 0
        state.command_navigated = False
        if history is not None:
            history.reset()
        return state
    if key == "enter":
        text = state.draft
        if not text.strip():
            return state
        stripped = text.strip()
        single_line = "\n" not in stripped
        if stripped.startswith("/") and single_line:
            # Enter on a partial "/auto" runs the highlighted command, exactly
            # like the idle prompt. A command that needs arguments completes
            # to "name " instead.
            matches = _command_matches(state)
            if matches and (state.command_navigated or len(stripped) > 1):
                spec = matches[min(state.command_index, len(matches) - 1)]
                if spec.requires_arg:
                    state.draft = spec.name + " "
                    state.caret = len(state.draft)
                    state.command_index = 0
                    state.command_navigated = False
                    return state
                stripped = spec.name
                state.draft = spec.name
                state.caret = len(state.draft)
            elif stripped == "/":
                # A bare slash only opens the list; Enter alone must not run
                # whichever command happens to be first. An arrow that moved
                # the highlight selects a row and runs it instead.
                return state
            if history is not None:
                history.remember(stripped)
            state.command_request = stripped
            return state
        if stripped.lower() in ("exit", "quit") and single_line:
            if history is not None:
                history.remember(stripped)
            state.command_request = stripped
            return state
        mention = (
            None
            if state.mention_dismissed
            else mention_at(state.draft, state.caret)
        )
        if mention is not None and single_line:
            mentions = mention_suggestions(state.draft, state.caret)
            if mentions:
                suggestion = mentions[state.mention_index % len(mentions)]
                state.draft, state.caret = accept_mention(
                    state.draft, mention, suggestion
                )
                state.mention_dismissed = not suggestion.is_dir
                state.mention_index = 0
                state.mention_navigated = False
                return state
        prompt = queue.add(text)
        if prompt is None:
            _notify(state, "Queue is full (100 prompts); send this one after the turn.", now)
            return state
        if history is not None:
            history.remember(text)
        state.draft = ""
        state.caret = 0
        _notify(state, f"Queued ({queue.count()} in queue): {_preview(text)}", now)
        return state
    matches = _command_matches(state)
    # A recalled slash command opens its own list. Keep the arrows on the
    # history while the draft is still that entry, or the list traps them.
    browsing = history is not None and history.showing(state.draft)
    if key in ("up", "down") and matches and not browsing:
        delta = -1 if key == "up" else 1
        state.command_index = (state.command_index + delta) % len(matches)
        state.command_navigated = True
        return state
    if key in ("tab", "\t") and matches:
        spec = matches[state.command_index % len(matches)]
        completed = spec.name + (" " if spec.takes_arg else "")
        state.draft = completed
        state.caret = len(completed)
        state.command_index = 0
        state.command_navigated = False
        return state
    mention = (
        None
        if state.mention_dismissed
        else mention_at(state.draft, state.caret)
    )
    mentions = mention_suggestions(state.draft, state.caret) if mention else []
    if key in ("up", "down") and mentions and not browsing:
        delta = -1 if key == "up" else 1
        state.mention_index = (state.mention_index + delta) % len(mentions)
        state.mention_navigated = True
        return state
    if key in ("tab", "\t") and mentions:
        suggestion = mentions[state.mention_index % len(mentions)]
        assert mention is not None
        state.draft, state.caret = accept_mention(
            state.draft, mention, suggestion
        )
        state.mention_dismissed = not suggestion.is_dir
        state.mention_index = 0
        state.mention_navigated = False
        return state
    inner = _draft_inner_width(width) if width is not None else None
    if key in ("pgup", "pgdn") and inner is not None:
        # Page the draft a window at a time (mirrors the idle prompt).
        # _move_draft_row mutates in place, so compare against the caret
        # captured before each step.
        step = -1 if key == "pgup" else 1
        for _ in range(DRAFT_MAX_ROWS):
            before = state.caret
            state = _move_draft_row(state, step, inner)
            if state.caret == before:
                break
        return state
    if key in ("up", "down") and inner is not None:
        # A wrapped draft scrolls with the caret first (shell convention,
        # same as the idle prompt): Up/Down move between the draft's rows,
        # and only at the first/last row do they recall submitted prompts.
        # History used to win unconditionally here too, which left a long
        # queued draft unscrollable whenever any history existed.
        rows, _top, current = draft_layout(state, inner)
        delta = -1 if key == "up" else 1
        at_edge = (delta < 0 and current == 0) or (
            delta > 0 and current >= len(rows) - 1
        )
        if not at_edge:
            return _move_draft_row(state, delta, inner)
    if key in ("up", "down") and history is not None:
        recalled = (
            history.up(state.draft) if key == "up" else history.down()
        )
        if recalled is not None:
            state.draft = recalled
            state.caret = len(recalled)
            state.command_index = 0
            state.command_navigated = False
            state.mention_index = 0
            state.mention_navigated = False
            state.mention_dismissed = False
            return state
    if key in ("up", "down") and inner is not None:
        return _move_draft_row(state, -1 if key == "up" else 1, inner)
    # Any edit invalidates the highlighted suggestion.
    state.command_index = 0
    state.command_navigated = False
    state.mention_index = 0
    state.mention_navigated = False
    state.mention_dismissed = False
    if key == "ctrl_u":
        state.draft = ""
        state.caret = 0
        return state
    if key == "ctrl_a":
        state.caret = 0
        return state
    if key == "ctrl_e":
        state.caret = len(state.draft)
        return state
    if key in ("ctrl_left", "alt_left"):
        state.caret = previous_word_start(state.draft, state.caret)
        return state
    if key in ("ctrl_right", "alt_right"):
        state.caret = next_word_end(state.draft, state.caret)
        return state
    if key in ("ctrl_backspace", "ctrl_w"):
        state.draft, state.caret = delete_word_before(state.draft, state.caret)
        return state
    if key == "ctrl_delete":
        state.draft, state.caret = delete_word_after(state.draft, state.caret)
        return state
    if key == "ctrl_k":
        state.draft = state.draft[: state.caret]
        return state
    if key == "backspace":
        if state.caret > 0:
            state.draft = state.draft[: state.caret - 1] + state.draft[state.caret :]
            state.caret -= 1
        return state
    if key == "delete":
        if state.caret < len(state.draft):
            state.draft = state.draft[: state.caret] + state.draft[state.caret + 1 :]
        return state
    if key == "left":
        state.caret = max(0, state.caret - 1)
        return state
    if key == "right":
        state.caret = min(len(state.draft), state.caret + 1)
        return state
    if key == "home":
        state.caret = 0
        return state
    if key == "end":
        state.caret = len(state.draft)
        return state
    if _is_printable(key):
        state.draft = state.draft[: state.caret] + key + state.draft[state.caret :]
        state.caret += len(key)
    return state


def _reduce_expanded(
    state: QueueUIState, queue: PromptQueue, key: str, now: float
) -> QueueUIState:
    if key in ("esc",):
        state.expanded = False
        state.notice = ""
        return state
    if key in ("up", "down"):
        _move_selection(state, queue, -1 if key == "up" else 1)
        state.notice = ""
        return state
    if key in ("[", "shift_up", "]", "shift_down"):
        delta = -1 if key in ("[", "shift_up") else 1
        target = state.selected_id
        if target in (None, CLEAR_ROW):
            return state
        if not queue.contains(target):
            _notify(state, "That prompt was already sent.", now)
            _select_default(state, queue)
            return state
        before = [item.id for item in queue.snapshot()]
        index = before.index(target)
        moved = queue.move(target, delta)
        position = before.index(target) + 1
        if moved:
            direction = "up" if delta < 0 else "down"
            new_index = [item.id for item in queue.snapshot()].index(target)
            _notify(state, f"Moved {direction} (position {new_index + 1} of {len(before)})", now)
        elif delta < 0 and index == 0:
            _notify(state, f"Already at the top (position 1 of {len(before)})", now)
        else:
            _notify(state, f"Already at the bottom (position {position} of {len(before)})", now)
        state.selected_id = target
        return state
    if key == "delete":
        target = state.selected_id
        if target in (None, CLEAR_ROW):
            return state
        if not queue.contains(target):
            _notify(state, "That prompt was already sent.", now)
            _select_default(state, queue)
            return state
        before = [item.id for item in queue.snapshot()]
        index = before.index(target)
        preview = _preview(queue.snapshot()[index].text)
        queue.remove(target)
        _selection_after_removal(state, queue, index)
        _notify(state, f"Removed queued prompt: {preview}", now)
        return state
    if key in ("c", "enter"):
        if key == "enter" and (
            state.selected_id != CLEAR_ROW or not queue.snapshot()
        ):
            return state
        removed = queue.clear()
        state.selected_id = CLEAR_ROW
        if removed:
            noun = "prompt" if removed == 1 else "prompts"
            _notify(state, f"Cleared {removed} queued {noun}.", now)
        elif key == "c":
            _notify(state, "Queue is already empty.", now)
        return state
    return state


def _visible_rows(
    state: QueueUIState, queue: PromptQueue, limit: int = 10
) -> tuple[int, list[QueuedPrompt]]:
    snap = queue.snapshot()
    rows = list(snap) + [None]  # type: ignore[list-item]
    if state.selected_id == CLEAR_ROW:
        selected = len(rows) - 1
    else:
        selected = next(
            (index for index, item in enumerate(snap) if item.id == state.selected_id),
            0,
        )
    visible = min(len(rows), limit)
    start = max(0, min(selected - visible // 2, len(rows) - visible))
    return start, snap


def render_dock(
    state: QueueUIState,
    queue: PromptQueue,
    *,
    now: float | None = None,
    height: int | None = None,
    width: int | None = None,
) -> Group:
    """Render the collapsed line or the expanded panel for a Rich Live."""

    current = time.monotonic() if now is None else now
    columns = width if width is not None else 80
    # The plan caps the expanded list at 10 body rows: prompts plus the
    # separator and Clear row. Leave room for the border and footer.
    max_prompts = 8
    if height is not None:
        max_prompts = max(1, min(8, height - 6))
    snap = queue.snapshot()
    count = len(snap)
    parts: list[Any] = []
    if state.thinking.strip():
        # One live box for the whole turn. Collapsed shows the newest few rows;
        # expanded fills the screen with the trace and keeps filling at the
        # end as text streams in. No transcript panel, so a click closes it.
        header = Text(
            "🧠 thinking", style="bold cyan", no_wrap=True, overflow="ellipsis"
        )
        action = (
            "click or Alt+T to collapse"
            if state.thinking_expanded
            else "click or Alt+T to expand"
        )
        header.append(
            f" · {len(state.thinking):,} chars · {action}",
            style="dim",
        )
        parts.append(header)
        lines, trimmed = reasoning_window(state, columns, height)
        if trimmed:
            parts.append(Text("  … earlier lines", style="dim", no_wrap=True))
        for line in lines:
            parts.append(Text(f"  {line}", style="dim italic"))
    if state.status:
        # Closest to the transcript: the animated thinking label reads as part
        # of the output above it, not as part of the queue controls. The hint
        # makes the cancel key discoverable while the model is working.
        status = Text(state.status, style="cyan")
        status.append("  · Esc cancels", style="dim")
        parts.append(status)

    window = reference_window(state, height)
    if window:
        total = len(state.reference or [])
        start = (
            0
            if total <= len(window)
            else max(0, min(state.reference_offset, total - len(window)))
        )
        subtitle = "Esc closes"
        if total > len(window):
            subtitle = (
                f"Esc closes · ↑/↓ scroll · "
                f"{start + 1}-{start + len(window)}/{total}"
            )
        parts.append(
            Panel(
                Group(*window),
                title=state.reference_title,
                subtitle=subtitle,
                subtitle_align="left",
                border_style="cyan",
                padding=(0, 1),
            )
        )

    if not state.expanded:
        suggestions = _command_panel(state)
        if suggestions is not None:
            parts.append(suggestions)
        else:
            mention_panel = _mention_panel(state)
            if mention_panel is not None:
                parts.append(mention_panel)
        # The input row stays on screen for the whole turn, even when nothing
        # has been typed yet: the box is where the user queues their next
        # prompt or runs a command, not a notice that appears on first keypress.
        # Bordered, fixed-height box (mirrors the idle prompt): border rows
        # plus both always-reserved hint rows, so scrolling/typing never
        # resizes it or shifts rows under a stationary mouse.
        line = Table.grid(expand=True)
        line.add_column(ratio=1)
        line.add_column(justify="right", no_wrap=True, vertical="top")
        left = Text(no_wrap=True)
        rows, top, current_row = draft_layout(state, _draft_inner_width(columns))
        last = min(len(rows), top + DRAFT_MAX_ROWS)
        # Fixed-height block (mirrors the idle prompt): both hint rows are
        # always reserved, blank when nothing is hidden on that side, so
        # scrolling never shifts the rows under a stationary mouse.
        if top:
            hidden = "line" if top == 1 else "lines"
            left.append(f"  … {top} earlier {hidden}\n", style="dim")
        else:
            left.append("\n")
        for index in range(top, last):
            start, text = rows[index]
            left.append(
                DRAFT_PREFIX if index == 0 else " " * DRAFT_PREFIX_CELLS,
                style="bold",
            )
            if index == current_row:
                offset = max(0, min(len(text), state.caret - start))
                left.append(text[:offset])
                left.append("▌", style="reverse")
                left.append(text[offset:])
            else:
                left.append(text)
            if index != last - 1:
                left.append("\n")
        hidden = len(rows) - last
        if hidden:
            noun = "line" if hidden == 1 else "lines"
            left.append(f"\n  … {hidden} later {noun}", style="dim")
        else:
            left.append("\n")
        if not state.draft:
            left.append(" type a prompt, or / for commands", style="dim")
        line.add_row(
            left, Text(f"Queue {count} · Alt+Q", style="dim", no_wrap=True)
        )
        parts.append(
            Panel(line, border_style="cyan", padding=(0, 1))
        )
    else:
        rows = Table.grid(padding=(0, 1))
        rows.add_column(no_wrap=True)
        rows.add_column(no_wrap=True, ratio=1, overflow="ellipsis")
        start, visible_snapshot = _visible_rows(
            state, queue, limit=max_prompts
        )
        visible_prompts = visible_snapshot[start : start + max_prompts]
        for offset, prompt in enumerate(visible_prompts):
            index = start + offset
            selected = prompt.id == state.selected_id
            style = "reverse" if selected else ""
            marker = "▶" if selected else " "
            rows.add_row(
                Text(f"{marker} {index + 1}", style=style),
                Text(
                    _preview(prompt.text, limit=88),
                    style=style,
                    no_wrap=True,
                    overflow="ellipsis",
                ),
            )
        if not snap:
            rows.add_row(Text(" "), Text("No queued prompts.", style="dim"))
        clear_selected = state.selected_id == CLEAR_ROW
        if snap:
            rows.add_row(Text(" "), Text("─" * 24, style="dim"))
        rows.add_row(
            Text(" "),
            Text(
                "Clear queue",
                style="dim" if not snap else ("reverse" if clear_selected else ""),
                no_wrap=True,
            ),
        )
        parts.append(
            Panel(
                rows,
                title=f"Prompt queue ({count})",
                subtitle=FOOTER,
                subtitle_align="left",
                border_style="cyan",
            )
        )
        if state.draft:
            draft = Text(
                "Draft (kept): ",
                style="dim",
                no_wrap=True,
                overflow="ellipsis",
            )
            draft.append(state.draft.replace("\n", " ⏎ "), style="dim")
            parts.append(draft)

    # Below the input so they never move the draft row the click mapping uses.
    info = model_info()
    if info is not None:
        parts.append(info)
    gauge = context_gauge()
    if gauge is not None:
        parts.append(gauge)

    if state.notice and (
        state.notice_until <= 0
        or state.notice_until == float("inf")
        or state.notice_until > current
    ):
        parts.append(Text(state.notice, style="dim cyan"))
    return Group(*parts)


class QueueDock:
    """Owns the Rich Live instance for the queue dock.

    When the always-on terminal frame is active, the dock is the frame's
    bottom block instead of a ``Live`` region: ``start`` hands the frame a
    renderable source and ``refresh`` repaints through it.
    """

    def __init__(self, console: Console, queue: PromptQueue) -> None:
        self.console = console
        self.queue = queue
        self.live: Live | None = None
        self._pending: asyncio.TimerHandle | None = None
        self._latest: QueueUIState | None = None
        self._frame: TerminalFrame | None = None
        self._state: QueueUIState | None = None

    def _render(self, state: QueueUIState) -> Any:
        return render_dock(
            state,
            self.queue,
            height=self.console.height,
            width=self.console.width,
        )

    def start(self, state: QueueUIState | None = None) -> None:
        if self.live is not None or self._frame is not None:
            return
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self._state = state or QueueUIState()
        frame = get_frame()
        if frame is not None and frame.available:
            # A suspended frame (permission prompt) still owns the bottom
            # block; registering here keeps the dock framed when it resumes
            # instead of falling back to a Live region over the prompt.
            self._frame = frame
            self._latest = self._state
            frame.set_bottom(lambda: self._render(self._latest or QueueUIState()))
            return
        self.live = Live(
            self._render(self._state),
            console=self.console,
            transient=True,
            auto_refresh=False,
            vertical_overflow="crop",
        )
        self.live.start(refresh=True)

    @property
    def height(self) -> int:
        """Rows in the last painted block; 0 before the first paint."""

        if self._frame is not None:
            return self._frame.bottom_rows
        live = self.live
        if live is None:
            return 0
        shape = live._live_render._shape
        return shape[1] if shape else 0

    def refresh(self, state: QueueUIState) -> None:
        """Coalesce rapid updates into one paint (~20 fps)."""

        self._latest = state
        if self._frame is not None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._flush()
                return
            if self._pending is not None:
                return
            self._pending = loop.call_later(0.05, self._flush)
            return
        if self.live is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._flush()
            return
        if self._pending is not None:
            return
        self._pending = loop.call_later(0.05, self._flush)

    def _flush(self) -> None:
        self._pending = None
        if self._latest is None:
            return
        if self._frame is not None:
            self._frame.repaint()
            return
        if self.live is None:
            return
        self.live.update(self._render(self._latest), refresh=True)

    def stop(self) -> None:
        frame = get_frame()
        if frame is not None:
            # A selection must not survive into the idle prompt.
            frame.clear_selection()
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        self._latest = None
        self._state = None
        if self._frame is not None:
            frame = self._frame
            self._frame = None
            # Leave the frame's bottom block to the next surface (the idle
            # prompt re-registers its own when it starts).
            frame.set_bottom(lambda: Text(""))
        if self.live is not None:
            try:
                self.live.stop()
            except Exception:  # noqa: BLE001 - never block terminal cleanup
                pass
            finally:
                self.live = None


class QueueInputSession:
    """Route terminal keys to the queue reducer while a turn is running."""

    def __init__(
        self,
        console: Console,
        queue: PromptQueue,
        agent: Any = None,
        on_command: Callable[[str], str] | None = None,
        input_history: PromptHistory | None = None,
    ) -> None:
        self.console = console
        self.queue = queue
        self.agent = agent
        # Runs a slash command mid-turn; returns "" when it ran or a notice
        # explaining why it could not. Supplied by the CLI.
        self.on_command = on_command
        self.state = QueueUIState()
        # Shared with the idle prompt, so Up recalls a prompt queued mid-turn.
        self.input_history = input_history or PromptHistory()
        self.dock = QueueDock(console, queue)
        self._running = False
        self._suspended = False
        self._disabled = False
        self._failure_reported = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._keys: asyncio.Queue[Key] | None = None
        self._consumer: asyncio.Task[None] | None = None
        self._reader: KeyReader | None = None
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._listener: Callable[[], None] = self._on_queue_changed
        self._subscribed = False
        self._last_snapshot = queue.snapshot()
        self._turn_task: asyncio.Task[Any] | None = None
        self._cancel_requested = False
        self._exit_requested = False
        self._hold_mode = False
        self._hold_event: asyncio.Event | None = None
        self._hold_result = ""
        # Drag-selection over the printed transcript; the terminal's own
        # selection is disabled while mouse reporting owns the pointer.
        self._screen_selection = ScreenSelection()
        # True after the wheel handed scrolling to the terminal: the dock is
        # not repainted until a key takes the pointer back, so the viewport
        # cannot snap away from the lines the reader is looking at.
        self._mouse_released = False
        # Conversation source for the PgUp history view, set by the CLI.
        self.history: Callable[[], Sequence[Any]] | None = None
        # True when the printed transcript is only a window (a resumed
        # session): the terminal never received the older turns, so the wheel
        # opens the in-app view instead of handing the pointer back.
        self.history_partial = False
        self._browse_task: asyncio.Task[None] | None = None
        self._browse_stop: threading.Event | None = None

    @property
    def enabled(self) -> bool:
        return not self._disabled

    @property
    def draft(self) -> str:
        return self.state.draft

    def _draft_scrollable(self) -> bool:
        """True when the draft wraps beyond the dock's visible rows."""

        rows, _top, _current = draft_layout(
            self.state, _draft_inner_width(self.console.width)
        )
        return len(rows) > DRAFT_MAX_ROWS

    def start(self) -> None:
        """Start the dock, key reader, and consumer task."""

        if self._running or self._disabled:
            return
        self._mouse_released = False
        try:

            self._loop = asyncio.get_running_loop()
            self._keys = asyncio.Queue()
            self.dock.start(self.state)
            self._running = True
            if not self._start_reader():
                raise RuntimeError("raw key input is unavailable")
            self._consumer = self._loop.create_task(self._consume())
            if not self._subscribed:
                self.queue.subscribe(self._listener)
                self._subscribed = True
            self._last_snapshot = self.queue.snapshot()
            self._refresh()
        except Exception as error:  # noqa: BLE001 - the UI must never break chat
            self._disable(error)

    def begin_turn(self, task: asyncio.Task[Any] | None = None) -> None:
        self._turn_task = task or asyncio.current_task()
        self._cancel_requested = False
        self._exit_requested = False

    def end_turn(self) -> None:
        self._turn_task = None

    @property
    def turn_running(self) -> bool:
        task = self._turn_task
        return task is not None and not task.done()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel_requested

    @property
    def exit_requested(self) -> bool:
        return self._exit_requested

    def _start_reader(self) -> bool:
        assert self._loop is not None and self._keys is not None
        reader = KeyReader()
        try:
            reader.__enter__()
        except Exception:  # noqa: BLE001 - no TTY or termios failure
            # A partial enter may already have changed the terminal mode.
            reader.close()
            return False
        self._reader = reader
        self._stop_event = threading.Event()
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="unboundcode-keys",
            daemon=True,
        )
        self._thread.start()
        return True

    def _stop_reader(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._thread is not None:
            thread = self._thread
            self._thread = None
            # A thread that failed to start has no ident and must not be joined.
            if thread.is_alive():
                thread.join(timeout=1.0)
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        self._stop_event = None

    def _reader_loop(self) -> None:
        assert self._loop is not None and self._keys is not None
        stop = self._stop_event
        reader = self._reader
        keys = self._keys
        if stop is None or reader is None:
            return
        while not stop.is_set():
            try:
                key = reader.read(0.05)
            except Exception:  # noqa: BLE001 - terminal closed under us
                return
            if not key:
                continue
            try:
                self._loop.call_soon_threadsafe(keys.put_nowait, key)
            except RuntimeError:
                return

    async def _consume(self) -> None:
        # Capture this session's queue: a restarted session must not let an
        # older consumer steal keys from the new one.
        keys = self._keys
        if keys is None:
            return
        while True:
            key = await keys.get()
            try:
                self.handle_key(key)
            except Exception as error:  # noqa: BLE001 - keep chat usable
                self._disable(error)
                return

    def _request_frame_exit(self) -> None:
        """Exit button: stop the turn (if any) and leave the chat after it.

        Unlike Ctrl+C's first press, the button is an explicit quit: it
        cancels a running turn, ends a draft hold, and flags the session so
        the CLI drains nothing further.
        """

        self._exit_requested = True
        if self._hold_mode:
            self._finish_hold("discard")
        elif self.turn_running:
            self._cancel_turn()

    def handle_key(self, key: str | MouseEvent | PasteEvent) -> None:
        if not self._running:
            return
        if isinstance(key, MouseEvent):
            self._handle_mouse(key)
            return
        if key == "resize":
            self._refresh()
            return
        if self.state.reference:
            # The help page is a box, not a transcript row: it stays until the
            # reader closes it, and typing must not scroll it away.
            if key in ("esc", "q"):
                self._close_reference()
                return
            if reference_scroll(self.state, key, self.console.height):
                self._refresh()
                return
            if key != "interrupt":
                return
        if self.state.expanded or key == "alt_q":
            # Navigation keys count as viewing even when the frame's chat
            # scroll consumes them, so the expanded queue does not collapse
            # under the reader mid-scroll.
            self.state.last_view_key_at = time.monotonic()
        if (
            key in ("pgup", "pgdn")
            and not self.state.expanded
            and not self._hold_mode
            and self._draft_scrollable()
        ):
            # Page a wrapped draft itself, before the frame claims the key
            # for chat scrolling or the history view below swallows PgUp
            # (mirrors the idle prompt's routing). A short draft falls
            # through to both, as before.
            self.state = reduce_queue_key(
                self.state,
                self.queue,
                key,
                width=self.console.width,
                history=self.input_history,
            )
            self._refresh()
            return
        frame = get_frame()
        if (
            frame is not None
            and frame.active
            and not self._suspended
            and not self.state.expanded
            and not self._hold_mode
        ):
            # PgUp/PgDn scroll the chat only when the queue list and the
            # discard prompt are not using the keys themselves.
            if frame.handle_key(key):
                return
            if frame.take_exit_request():
                self._request_frame_exit()
                return
        if self._mouse_released:
            # The terminal was scrolling itself; typing means the user is back
            # at the prompt, so take the pointer again for click-to-caret.
            self._mouse_released = False
            reader = self._reader
            grab = getattr(reader, "grab_mouse", None)
            if callable(grab):
                grab()
        if key == "pgup" and not self.state.expanded and not self._hold_mode:
            # Keyboard route into the same history view, for terminals that
            # never deliver wheel reports (the frame already consumed it
            # above when it owns the screen).
            self._request_history()
            return
        if key == "interrupt":
            self._request_cancel()
            return
        if key == "esc" and self.turn_running and not self.state.draft:
            # Escape stops the model but leaves the chat open: unlike Ctrl+C
            # there is no second press that closes the session. With a draft
            # present, Esc clears the draft instead (mirrors the idle
            # prompt); a second Esc on the now-empty draft stops the turn.
            self._cancel_turn()
            return
        if key == "alt_t":
            # Inline segments live in the frame; Alt+T toggles the newest
            # one there. Without a frame it falls through to the reducer's
            # dock-box toggle below.
            frame = get_frame()
            if frame is not None and frame.active and frame.toggle_latest_thinking():
                return
        if self._hold_mode:
            self._handle_hold_key(key)
            return
        before_count = self.queue.count()
        self.state = reduce_queue_key(
            self.state,
            self.queue,
            key,
            width=self.console.width,
            history=self.input_history,
        )
        if self.state.command_request:
            request = self.state.command_request
            self.state = replace(self.state, command_request="")
            self._run_command(request)
            return
        # The notice text survives later keys, so print the transcript line
        # only for the Enter that actually added one item.
        if (
            key == "enter"
            and self.queue.count() == before_count + 1
            and self.state.notice.startswith("Queued (")
        ):
            self.console.print(Text(f"➕ {self.state.notice}", style="dim"))
        self._refresh()

    def _run_command(self, text: str) -> None:
        """Run a command mid-turn without queueing it or touching messages."""

        handler = self.on_command
        notice = ""
        if handler is None:
            notice = "Commands can't run while a turn is working."
        else:
            try:
                notice = handler(text)
            except Exception as error:  # noqa: BLE001 - keep the dock alive
                notice = f"Command failed: {error}"
        if notice:
            _notify(self.state, notice, time.monotonic())
        else:
            # The command ran (its output was printed above the dock); drop
            # the draft so it cannot later be queued as a prompt.
            self.state.draft = ""
            self.state.caret = 0
            self.state.command_index = 0
            self.state.command_navigated = False
            self.state.notice = ""
            self.state.notice_until = 0.0
        self._refresh()

    def _handle_hold_key(self, key: str | PasteEvent) -> None:
        if self.state.expanded:
            self.state = reduce_queue_key(
                self.state,
                self.queue,
                key,
                width=self.console.width,
                history=self.input_history,
            )
            if not self.state.expanded:
                # Collapsing returns to the hold prompt, not to idle input.
                self.state.notice = HOLD_NOTICE
                self.state.notice_until = float("inf")
            self._refresh()
            return
        if key == "enter":
            draft = self.state.draft
            if not draft.strip():
                self._finish_hold("discard")
                return
            stripped = draft.strip()
            if stripped.startswith("/") or stripped.lower() in ("exit", "quit"):
                self.state.notice = (
                    "Commands run at the idle prompt; press Esc to drop this "
                    "draft, then retype it."
                )
                self.state.notice_until = time.monotonic() + NOTICE_SECONDS
                self._refresh()
                return
            self._finish_hold("send")
            return
        if key == "esc":
            self._finish_hold("discard")
            return
        if key == "alt_q":
            self.state = reduce_queue_key(
                self.state,
                self.queue,
                key,
                width=self.console.width,
                history=self.input_history,
            )
            self.state.notice = HOLD_NOTICE
            self.state.notice_until = float("inf")
            self._refresh()
            return
        self.state = reduce_queue_key(
            self.state,
            self.queue,
            key,
            width=self.console.width,
            history=self.input_history,
        )
        self._refresh()

    def _finish_hold(self, action: str) -> None:
        self._hold_result = action
        if self._hold_event is not None:
            self._hold_event.set()

    async def wait_for_draft_hold(self) -> str:
        """Wait at turn end when a draft exists: Enter sends, Esc discards."""

        if self._disabled or not self._running:
            return "idle"
        browsing = self._browse_task
        if browsing is not None and not browsing.done():
            # The user is reading history: let them finish instead of tearing
            # the dock down under the viewer.
            try:
                await asyncio.shield(browsing)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - browsing is optional
                pass
        if self._exit_requested:
            # Ctrl+C already asked to leave; never wait on a leftover draft.
            return "exit"
        if not self.state.draft.strip():
            self.state.draft = ""
            self.state.caret = 0
            return "idle"
        self._hold_mode = True
        self._hold_result = ""
        self._hold_event = asyncio.Event()
        self.state.notice = HOLD_NOTICE
        self.state.notice_until = float("inf")
        self._refresh()
        await self._hold_event.wait()
        self._hold_mode = False
        self.state.notice = ""
        self.state.notice_until = 0.0
        result = self._hold_result or "discard"
        if result == "discard":
            self.state.draft = ""
            self.state.caret = 0
            self.input_history.reset()
        return result

    def take_draft(self) -> str:
        text = self.state.draft
        self.state.draft = ""
        self.state.caret = 0
        # This draft was submitted with Enter from the hold prompt; the
        # normal reducer path records the others.
        if text.strip():
            self.input_history.remember(text)
        self._refresh()
        return text

    def _on_queue_changed(self) -> None:
        if not self._running or self._suspended:
            return
        loop = self._loop
        if loop is not None:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is not loop:
                # A queue mutation from a worker thread must not touch Live.
                try:
                    loop.call_soon_threadsafe(self._on_queue_changed)
                except RuntimeError:
                    pass
                return
        old_snapshot = self._last_snapshot
        new_snapshot = self.queue.snapshot()
        self._last_snapshot = new_snapshot
        if self.state.expanded:
            new_ids = [item.id for item in new_snapshot]
            if self.state.selected_id not in [*new_ids, CLEAR_ROW]:
                old_ids = [item.id for item in old_snapshot]
                try:
                    index = old_ids.index(self.state.selected_id or "")
                except ValueError:
                    index = 0
                self.state.selected_id = (
                    new_ids[min(index, len(new_ids) - 1)] if new_ids else CLEAR_ROW
                )
        self._refresh()

    def _refresh(self) -> None:
        """Repaint the dock, unless the terminal owns the wheel right now."""

        if self._mouse_released:
            return
        self.dock.refresh(self.state)

    def set_status(self, text: str) -> None:
        """Show an animated line above the queue; an empty string clears it."""

        if self.state.status == text:
            return
        self.state.status = text
        if self._running and not self._suspended:
            self._refresh()

    def show_help(self, title: str, body: Any) -> None:
        """Show a help page above the input; it stays until Esc."""

        rows = self._reference_rows(body)
        if not rows:
            rows = [Text("Nothing to show.", style="dim")]
        self.state.reference_title = str(title)
        self.state.reference = rows
        self.state.reference_offset = 0
        self._refresh()

    def _close_reference(self) -> None:
        self.state.reference_title = ""
        self.state.reference = None
        self.state.reference_offset = 0
        self._refresh()

    def _reference_rows(self, body: Any) -> list[Text]:
        """Flatten a help page to rows the dock box can scroll."""

        width = max(24, self.console.width - 6)
        options = self.console.options.update(width=width, height=None)
        try:
            lines = self.console.render_lines(body, options, pad=False)
        except Exception:  # noqa: BLE001 - a bad page must not kill the dock
            return [Text(str(body))]
        rows: list[Text] = []
        for line in lines:
            row = Text(no_wrap=True, overflow="crop")
            for segment in line:
                if segment.control:
                    continue
                row.append(segment.text, segment.style)
            rows.append(row)
        return rows

    def set_reasoning(self, text: str) -> None:
        """Show the model's reasoning in the dock box; "" clears it."""

        if not text:
            self.state.thinking_expanded = False
        if self.state.thinking == text:
            return
        self.state.thinking = text
        if self._running and not self._suspended:
            self._refresh()

    def _handle_mouse(self, event: MouseEvent) -> None:
        """Route a click inside the dock's painted block or select text."""

        frame = get_frame()
        framed = (
            frame is not None and frame.active and not self._suspended
        )
        # The frame paints the highlight from its row model; the console
        # attribute overlay is only needed when there is no frame.
        self._screen_selection.set_highlight(not framed)
        if framed and event.action == "wheel" and not self.state.expanded:
            # Wheel anywhere over the dock block belongs to the dock: it
            # scrolls the draft (caret follows), and at the draft's edges it
            # simply does nothing. The frame must never see wheel events
            # from over the dock, or the chat behind it scrolls while the
            # reader is aiming at the prompt. Claiming the whole block —
            # not just the draft rows — makes the target insensitive to
            # exact row geometry while the block repaints.
            assert frame is not None
            candidate = event.y - 1 - frame.bottom_top
            height = self.dock.height
            if 0 <= candidate < height:
                if self.state.draft:
                    self.state = reduce_queue_key(
                        self.state,
                        self.queue,
                        "up" if event.wheel > 0 else "down",
                        width=self.console.width,
                        history=self.input_history,
                    )
                    self._refresh()
                return
        if framed:
            assert frame is not None
            if frame.handle_mouse(event):
                if frame.take_exit_request():
                    self._request_frame_exit()
                return
        if event.action == "wheel":
            if self._mouse_released:
                # Reports from the terminal that were already in flight.
                return
            if not framed and not self.state.expanded:
                # Unframed: wheel anywhere over the dock block belongs to
                # the dock (scrolls the draft; a no-op at its edges and over
                # the dock's other rows), never to the terminal's scrollback
                # behind it.
                dock_height = self.dock.height
                candidate = block_row(event.y, event.cursor_row, dock_height)
                if candidate is not None and 0 <= candidate < dock_height:
                    if self.state.draft:
                        self.state = reduce_queue_key(
                            self.state,
                            self.queue,
                            "up" if event.wheel > 0 else "down",
                            width=self.console.width,
                            history=self.input_history,
                        )
                        self._refresh()
                    return
            if not framed and self.state.expanded:
                # Expanded queue: wheel over the dock block is the dock's,
                # not the terminal's scrollback behind it.
                dock_height = self.dock.height
                candidate = block_row(event.y, event.cursor_row, dock_height)
                if candidate is not None and 0 <= candidate < dock_height:
                    return
            if self.history_partial and event.wheel > 0:
                # A resumed transcript printed only its newest turns; the
                # terminal's scrollback has nothing more to show, so the
                # lazy view loads the older turns while the reader scrolls.
                self._request_history()
                return
            # Hand the wheel back to the terminal so it scrolls its own
            # scrollback: the chat keeps its exact look, scrollbar included.
            # While it is released, _refresh() leaves the dock untouched, so
            # the viewport cannot snap.
            reader = self._reader
            release = getattr(reader, "release_mouse", None)
            if callable(release) and release():
                self._mouse_released = True
            return
        height = self.dock.height
        if framed:
            # The dock is the frame's bottom block: its first row is where
            # the frame last painted it, not a Live cursor anchor (there is
            # no Live cursor in frame mode, so block_row cannot place it).
            assert frame is not None
            candidate = event.y - 1 - frame.bottom_top
        else:
            candidate = block_row(event.y, event.cursor_row, height)
        inside = candidate is not None and 0 <= candidate < height
        row = candidate if candidate is not None else -1
        width = self.console.width
        if inside:
            terminal_height = self.console.height
            block = reasoning_height(self.state, width, terminal_height)
            if block and 0 <= row < block:
                if event.action == "press":
                    # Toggle the live box in place. Printing a panel here made
                    # every click add a new box that could not be closed.
                    self.state.thinking_expanded = not self.state.thinking_expanded
                    self._refresh()
                return
            if self.state.expanded:
                # The expanded queue is keyboard-driven; a click inside it must
                # not also act as a transcript selection anchor.
                self.state.last_view_key_at = time.monotonic()
                return
            draft_row = _collapsed_draft_row(self.state, width, terminal_height)
            if self.state.draft and event.action in ("press", "drag"):
                rows, top, _ = draft_layout(
                    self.state, _draft_inner_width(width)
                )
                visible = min(len(rows) - top, DRAFT_MAX_ROWS)
                # _collapsed_draft_row already includes the top border and
                # earlier-hint rows above the first draft row.
                hit = row - draft_row
                if 0 <= hit < visible:
                    start, text = rows[top + hit]
                    self.state.caret = start + clamp_index(
                        text,
                        max(0, event.x - 1 - 2),
                        prefix_cells=DRAFT_PREFIX_CELLS,
                    )
                    self._refresh()
            return
        if event.cursor_row is not None and height > 0 and row >= 0:
            # Inside the terminal's viewport but below the dock: nothing to do.
            return
        if event.action == "press" and event.button == 0:
            self._screen_selection.press(event.x, event.y)
            if framed:
                assert frame is not None
                frame.set_selection((event.x, event.y), (event.x, event.y))
            return
        if event.action == "drag":
            self._screen_selection.drag(event.x, event.y)
            if framed:
                assert frame is not None
                frame.set_selection(
                    self._screen_selection.anchor or (event.x, event.y),
                    (event.x, event.y),
                )
            return
        if event.action == "release":
            anchor = self._screen_selection.anchor
            frame_text = ""
            if framed and anchor is not None and anchor != (event.x, event.y):
                assert frame is not None
                frame_text = frame.selection_text(anchor, (event.x, event.y))
            copied = self._screen_selection.release(event.x, event.y)
            if framed:
                assert frame is not None
                frame.clear_selection()
                copied = frame_text or None
            if copied:
                # In frame mode console.file is the capture proxy; the real
                # stream is the only path the OSC 52 sequence can take.
                stream = self.console.file
                if framed:
                    assert frame is not None
                    real = frame.output_stream
                    if real is not None:
                        stream = real
                copy_text(copied, stream=stream)
                _notify(
                    self.state,
                    f"Copied {len(copied)} characters",
                    time.monotonic(),
                )
                self._refresh()

    def _request_history(self) -> None:
        """Start the PgUp history view without blocking the turn."""

        if self.history is None or not self._running or self._suspended:
            return
        if self._browse_task is not None and not self._browse_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._browse_task = loop.create_task(self._browse_history())

    async def _browse_history(self) -> None:
        """Hand the terminal to the scroll view, buffering the turn's output.

        The agent keeps running on the event loop while the worker thread owns
        the screen. Output is held by a bounded buffer and appended when the
        view closes, so the alternate screen is never corrupted and nothing
        deadlocks waiting for the user to stop reading.
        """

        assert self.history is not None
        messages = list(self.history() or ())
        if not has_conversation(messages):
            _notify(self.state, "Nothing to scroll back to yet.", time.monotonic())
            self._refresh()
            return
        stream = self.console.file
        viewer = Console(
            file=stream,
            force_terminal=bool(getattr(self.console, "is_terminal", False)),
            legacy_windows=bool(
                getattr(self.console, "legacy_windows", False)
            ),
        )
        output = BufferedOutput(stream)
        halt = threading.Event()
        self._browse_stop = halt
        self.dock.stop()
        self._stop_reader()
        self.console.file = output
        failure: Exception | None = None
        try:
            await asyncio.to_thread(_run_scroll_view, viewer, messages, halt)
        except Exception as error:  # noqa: BLE001 - reading history is optional
            failure = error
        finally:
            self._browse_stop = None
            self.console.file = stream
            output.drain()
            if self._running and not self._disabled and not self._suspended:
                try:
                    self.dock.start(self.state)
                    if not self._start_reader():
                        raise RuntimeError("raw key input is unavailable")
                except Exception as error:  # noqa: BLE001
                    self._disable(error)
            if failure is not None and self._running:
                try:
                    self.console.print(
                        Text(f"History view unavailable: {failure}", style="dim")
                    )
                except Exception:  # noqa: BLE001 - the notice is best-effort
                    pass

    def queue_quiescence_remaining(self, now: float | None = None) -> float:
        return quiescence_remaining(
            self.state.expanded, self.state.last_view_key_at, now
        )

    def suspend(self) -> None:
        """Stop reading keys and hide the dock for a permission prompt."""

        if not self._running or self._suspended:
            return
        self._suspended = True
        self._mouse_released = False
        # A permission prompt needs the terminal back; close the history view
        # rather than letting two readers race for the same keys.
        if self._browse_stop is not None:
            self._browse_stop.set()
        self._stop_reader()
        self.dock.stop()

    def resume(self) -> None:
        if not self._running or not self._suspended:
            return
        self._suspended = False
        self._mouse_released = False
        try:
            if not self._start_reader():
                raise RuntimeError("raw key input is unavailable")
            self.dock.start(self.state)
            self._last_snapshot = self.queue.snapshot()
            self._on_queue_changed()
        except Exception as error:  # noqa: BLE001
            self._disable(error)

    def _request_cancel(self) -> None:
        if self._hold_mode:
            self._exit_requested = True
            self._finish_hold("discard")
            return
        if self._cancel_requested or not self.turn_running:
            # A second Ctrl+C, or one with no turn to stop, closes the session
            # instead of being swallowed by the dock.
            self._exit_requested = True
            return
        self._cancel_turn()

    def _cancel_turn(self) -> None:
        """Stop the running turn without closing the chat."""

        task = self._turn_task
        if task is None or task.done():
            return
        self._cancel_requested = True
        self.state.notice = "Cancelling the turn…"
        self.state.notice_until = time.monotonic() + NOTICE_SECONDS
        agent = self.agent
        cancel = getattr(agent, "cancel_approvals", None)
        if callable(cancel):
            cancel()
        task.cancel()
        self._refresh()

    def stop(self) -> None:
        """Stop the session and leave the terminal usable."""

        if self._hold_mode:
            self._finish_hold("discard")
        if self._browse_stop is not None:
            self._browse_stop.set()
        self._mouse_released = False
        # A stop is a full teardown: a later start() must not inherit a hold
        # or suspension, or permission prompts would bypass the guard.
        self._hold_mode = False
        self._hold_event = None
        self._suspended = False
        self._running = False
        self.state.expanded = False
        self.state.notice = ""
        self.state.notice_until = 0.0
        self.state.status = ""
        self.state.thinking = ""
        self.state.thinking_expanded = False
        self.state.reference_title = ""
        self.state.reference = None
        self.state.reference_offset = 0
        self.state.command_request = ""
        self.state.command_index = 0
        self.state.command_navigated = False
        self.state.mention_index = 0
        self.state.mention_navigated = False
        self.state.mention_dismissed = False
        self._cancel_requested = False
        self._exit_requested = False
        self._stop_reader()
        if self._consumer is not None:
            self._consumer.cancel()
            self._consumer = None
        self.dock.stop()
        if self._subscribed:
            self.queue.unsubscribe(self._listener)
            self._subscribed = False
        # The turn is over: the next @ palette must see files it created.
        refresh_path_index()

    def _disable(self, error: Exception) -> None:
        if self._hold_mode:
            self._finish_hold("discard")
        self._mouse_released = False
        self._disabled = True
        self._running = False
        self.state.expanded = False
        self._stop_reader()
        if self._consumer is not None:
            self._consumer.cancel()
            self._consumer = None
        self.dock.stop()
        if self._subscribed:
            self.queue.unsubscribe(self._listener)
            self._subscribed = False
        if not self._failure_reported:
            self._failure_reported = True
            try:
                self.console.print(
                    Text(f"Queue UI unavailable: {error}", style="dim")
                )
            except Exception:  # noqa: BLE001 - the notice is best-effort
                pass


__all__ = [
    "CLEAR_ROW",
    "HOLD_NOTICE",
    "InputGuard",
    "QueueDock",
    "QueueInputSession",
    "QueueUIState",
    "quiescence_remaining",
    "reasoning_height",
    "reasoning_window",
    "reduce_queue_key",
    "render_dock",
]

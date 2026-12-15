"""Move a live chat onto a saved session, keeping the same agent and provider.

The transcript is rebuilt from the checkpoint plus its retained suffix, exactly
as a fresh process resuming that session would see it. Provider and model stay
untouched: switching conversations is not switching models.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from unboundcode.sessions.manager import (
    AUTO_APPROVE_STATE,
    WORKSPACE_ISOLATED_STATE,
)

logger = logging.getLogger(__name__)

# A resumed window redraws only the tail of the conversation: laying out every
# old turn of a long session would block the terminal for seconds. Nothing is
# lost: the scroll view starts at the newest turns and loads older ones as the
# reader scrolls up. The tail is counted in turns and not messages: one agent
# turn persists many assistant messages, so a message limit could show answers
# with the prompts that caused them cut away.
RESUME_TURN_LIMIT = 4
RESUME_MESSAGE_LIMIT = 300
HISTORY_HINT = (
    "Scroll up to load older messages; "
    "the ↓ Bottom button returns to the newest message."
)


def _clear_windows_buffer() -> bool:
    """Blank every row of the Windows console buffer, scrollback included."""

    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class COORD(ctypes.Structure):
            _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

        class SMALL_RECT(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("Left", wintypes.SHORT),
                ("Top", wintypes.SHORT),
                ("Right", wintypes.SHORT),
                ("Bottom", wintypes.SHORT),
            ]

        class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("dwSize", COORD),
                ("dwCursorPosition", COORD),
                ("wAttributes", wintypes.WORD),
                ("srWindow", SMALL_RECT),
                ("dwMaximumWindowSize", COORD),
            ]

        kernel32 = ctypes.windll.kernel32
        # A HANDLE is pointer-sized; without an explicit restype ctypes would
        # truncate it to a C int and every call below would fail.
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleScreenBufferInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(CONSOLE_SCREEN_BUFFER_INFO),
        ]
        kernel32.GetConsoleScreenBufferInfo.restype = wintypes.BOOL
        kernel32.FillConsoleOutputCharacterW.argtypes = [
            wintypes.HANDLE,
            wintypes.WCHAR,
            wintypes.DWORD,
            COORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.FillConsoleOutputCharacterW.restype = wintypes.BOOL
        kernel32.FillConsoleOutputAttribute.argtypes = [
            wintypes.HANDLE,
            wintypes.WORD,
            wintypes.DWORD,
            COORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.FillConsoleOutputAttribute.restype = wintypes.BOOL
        kernel32.SetConsoleCursorPosition.argtypes = [wintypes.HANDLE, COORD]
        kernel32.SetConsoleCursorPosition.restype = wintypes.BOOL
        kernel32.SetConsoleWindowInfo.argtypes = [
            wintypes.HANDLE,
            wintypes.BOOL,
            ctypes.POINTER(SMALL_RECT),
        ]
        kernel32.SetConsoleWindowInfo.restype = wintypes.BOOL
        handle = kernel32.GetStdHandle(-11)
        info = CONSOLE_SCREEN_BUFFER_INFO()
        if not kernel32.GetConsoleScreenBufferInfo(handle, ctypes.byref(info)):
            return False
        width = max(1, int(info.dwSize.X))
        cells = width * max(1, int(info.dwSize.Y))
        written = wintypes.DWORD()
        origin = COORD(0, 0)
        if not kernel32.FillConsoleOutputCharacterW(
            handle, " ", cells, origin, ctypes.byref(written)
        ):
            return False
        kernel32.FillConsoleOutputAttribute(
            handle, info.wAttributes, cells, origin, ctypes.byref(written)
        )
        kernel32.SetConsoleCursorPosition(handle, origin)
        height = int(info.srWindow.Bottom - info.srWindow.Top) + 1
        top = min(max(0, int(info.dwSize.Y) - height), int(info.srWindow.Top))
        rect = SMALL_RECT(0, top, width - 1, top + height - 1)
        kernel32.SetConsoleWindowInfo(handle, True, ctypes.byref(rect))
        return True
    except Exception:  # noqa: BLE001 - clearing is best-effort
        return False


def clear_screen(console: Console) -> None:
    """Erase the visible screen and the saved lines behind it.

    ``Console.clear`` only repaints the viewport, so a switched or resumed
    session left the previous conversation one wheel-up away. ED 3 asks capable
    terminals to drop their saved lines; on Windows the console buffer is
    blanked directly because the console host does not reliably honor ED 3.
    """

    if not console.is_terminal:
        return
    console.clear()
    _clear_windows_buffer()
    if getattr(console, "legacy_windows", False):
        # A console without VT processing would print the sequence instead of
        # interpreting it; the buffer clear above is the whole job there.
        return
    try:
        console.file.write("\x1b[3J")
        console.file.flush()
    except (AttributeError, OSError, ValueError):
        pass


def _conversation(session: Any) -> list[Any]:
    """The user and assistant turns of a session, in order."""

    messages: list[Any] = []
    for message in getattr(session, "messages", ()) or ():
        role = str(getattr(message, "role", ""))
        if role in ("user", "assistant") and getattr(message, "content", None):
            messages.append(message)
    return messages


def _tail_start(conversation: list[Any]) -> int:
    """Index of the first turn the redraw shows.

    The cut always lands on a user message, so every answer keeps its prompt
    and the order stays the stored order.
    """

    if not conversation:
        return 0
    prompts = [
        index
        for index, message in enumerate(conversation)
        if str(getattr(message, "role", "")) == "user"
    ]
    if not prompts:
        # Nothing but answers: fall back to the newest messages.
        return max(0, len(conversation) - RESUME_MESSAGE_LIMIT)
    start = (
        prompts[-RESUME_TURN_LIMIT]
        if len(prompts) > RESUME_TURN_LIMIT
        else 0
    )
    # A turn with hundreds of messages would still take seconds to lay out.
    # Move to a later prompt to stay under the cap; never into the middle of
    # a turn, which is what hid the prompts in the first place.
    if len(conversation) - start > RESUME_MESSAGE_LIMIT:
        for index in prompts:
            if index >= start and len(conversation) - index <= RESUME_MESSAGE_LIMIT:
                start = index
                break
    return start


def hidden_message_count(session: Any) -> int:
    """Older messages the resumed window leaves for the scroll view."""

    return _tail_start(_conversation(session))


def _turn_count(messages: Sequence[Any]) -> int:
    """User and assistant turns that carry text."""

    return sum(
        1
        for message in messages
        if str(getattr(message, "role", "")) in ("user", "assistant")
        and str(getattr(message, "content", "") or "").strip()
    )


def history_messages(agent: Any) -> Sequence[Any]:
    """The turns the history pager should show, refreshed when it opens.

    During a turn the session file lags behind: the answer being written is
    only in the loop's live list. That list wins when it holds at least as
    many turns, so the view is not cut off above the newest answer. A resumed
    session has no live list until its first turn, so its stored history is
    used then.
    """

    session = getattr(agent, "conv_session", None)
    stored = tuple(getattr(session, "messages", None) or ())
    live = tuple(getattr(agent, "messages", None) or ())
    if live and _turn_count(live) >= _turn_count(stored):
        return live
    return stored or live


def show_resumed_session(
    console: Console, session: Any, *, clear: bool = True
) -> int:
    """Replace the screen with the resumed session's conversation.

    The previous session's transcript must not linger above the prompt, so the
    screen is cleared before the stored turns are redrawn. A fresh process
    resuming with ``--session`` passes ``clear=False`` because the CLI already
    cleared the window before printing its banner.
    System prompts and tool traffic are skipped: they are not conversation and
    would bury the messages the user wants to scroll through. Returns the
    number drawn.
    """

    if clear:
        clear_screen(console)
    session_id = str(getattr(getattr(session, "key", None), "session_id", ""))
    project = str(getattr(session, "project_path", "") or "")
    header = "[bold green]Resumed session[/bold green]"
    if session_id:
        header += f" [cyan]{session_id}[/cyan]"
    console.print(header)
    if project:
        console.print(f"[dim]{project}[/dim]")
    console.print()

    conversation = _conversation(session)
    start = _tail_start(conversation)
    hidden = start
    if hidden:
        console.print(
            f"[dim]{hidden} earlier message(s) load as you scroll up.[/dim]"
        )
    shown = 0
    for message in conversation[start:]:
        role = str(getattr(message, "role", ""))
        content = getattr(message, "content", None)
        if not content:
            continue
        if role == "user":
            console.print(Text.assemble(("You: ", "bold"), str(content)))
            shown += 1
        elif role == "assistant":
            console.print(
                Panel(
                    Markdown(str(content)),
                    title="UnboundCode",
                    border_style="green",
                )
            )
            shown += 1
    if not shown:
        console.print("[dim]No conversation messages in this session yet.[/dim]")
    console.print()
    console.print(f"[dim]{HISTORY_HINT}[/dim]")
    console.print("[dim]Continue typing; new turns append to this session.[/dim]")
    return shown


def switch_session(agent: Any, key: str) -> str | None:
    """Load ``key`` into ``agent`` and return the new session id, or None.

    ``None`` means the session no longer exists or the agent cannot persist
    history, so the caller keeps the current conversation. Raises
    ``SessionBusy`` when another live process already has the session open;
    the caller reports it and keeps the current conversation.
    """

    store = getattr(agent, "session_store", None)
    if store is None:
        return None
    from unboundcode.sessions.manager import SessionKey
    from unboundcode.sessions.open_lock import (
        SessionBusy,
        acquire_session_open,
        release_session_open,
    )

    target = SessionKey.parse(key)
    # Claim the target before touching the agent: a busy session must leave
    # the current conversation exactly as it was.
    handle = acquire_session_open(store.sessions_dir, target)
    previous_key = getattr(agent, "session_key", None)
    session = store.reload(key)
    if session is None:
        handle.release()
        return None

    from unboundcode.sessions.manager import restore_context

    restored = restore_context(session)
    # reset() clears the transcript, token meter, checkpoints, and approval
    # context; the restored history is merged when the next turn starts.
    reset = getattr(agent, "reset", None)
    if callable(reset):
        reset()
    # The workspace switch belongs to the session. Leave any active
    # workspace without discarding it, then mark whether the target
    # session must re-enter its own workspace.
    executor = getattr(agent, "tool_executor", None)
    detach = getattr(executor, "detach_isolated_workspace", None)
    if callable(detach):
        detach()
    agent.conv_session = session
    agent.session_key = session.key
    agent.conversation_id = session.key.session_id
    agent._workspace_restore_pending = bool(
        session.metadata.get(WORKSPACE_ISOLATED_STATE)
    )
    context = getattr(agent, "approval_context", None)
    if context is not None:
        # The switch belongs to the session, so a resumed session gets back
        # the state it was last left with.
        context.auto_approve_ask = bool(
            session.metadata.get(AUTO_APPROVE_STATE)
        )
    agent._system_persisted = any(
        message.role == "system" for message in session.messages
    )
    agent._restored_messages = restored
    # The model and effort belong to the session: resuming it continues with
    # the setup it was left with, not the current default.
    from unboundcode.session_models import (
        persist_choice,
        persist_session_choice,
        restore_session_choice,
    )

    restored_choice = restore_session_choice(agent, session)
    # A stored conversation keeps the model it was using. Per-prompt routing
    # would otherwise replace it on the next message.
    router = getattr(agent, "router", None)
    current_model = str(
        getattr(getattr(getattr(agent, "provider", None), "config", None), "model", "")
        or ""
    )
    if restored and current_model and router is not None:
        router.pin_session(session.key.session_id, current_model)
    if restored_choice and current_model:
        # This session is now the live one, so a new chat starts with the same
        # provider, model, and effort. A config write failure must not undo a
        # session switch that already happened.
        try:
            persist_choice(
                str(
                    getattr(getattr(agent, "provider", None), "provider_name", "")
                    or ""
                ),
                current_model,
                str(
                    getattr(
                        getattr(agent, "provider", None), "reasoning_effort", ""
                    )
                    or ""
                ),
            )
        except Exception:  # noqa: BLE001 - the live switch already succeeded
            logger.warning("Could not save the resumed choice", exc_info=True)
    # An older session may have no record yet; store the choice in use so the
    # next resume restores it even if the global default changes.
    persist_session_choice(agent)
    agent._checkpoint = (
        session.checkpoints[-1] if session.checkpoints else None
    )
    # Per-session accumulators must not carry the previous conversation over.
    if hasattr(agent, "_session_files"):
        agent._session_files = set()
    if hasattr(agent, "_extract_pending_tokens"):
        agent._extract_pending_tokens = 0
    # The switch is complete: this process now owns the target session and
    # no longer holds the previous one open.
    agent._open_session_lock = handle
    if previous_key is not None and str(previous_key) != str(target):
        release_session_open(previous_key, store.sessions_dir)
    logger.info("Switched to session %s", session.key)
    return session.key.session_id


__all__ = [
    "HISTORY_HINT",
    "RESUME_MESSAGE_LIMIT",
    "RESUME_TURN_LIMIT",
    "clear_screen",
    "hidden_message_count",
    "history_messages",
    "show_resumed_session",
    "switch_session",
]

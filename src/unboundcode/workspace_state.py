"""Per-session isolated-workspace switch state.

The switch is saved as a ``session_state`` record on the conversation session.
The live state is ON when the executor is inside the hidden workspace, or when
a resumed session is still waiting to re-enter it on its first turn. The
command badge and ``/worktree`` both read this helper, so the displayed state
and the toggle always match the session.
"""

from __future__ import annotations

from typing import Any

from unboundcode.sessions.manager import WORKSPACE_ISOLATED_STATE


def session_workspace_isolated(session: Any) -> bool:
    """The saved switch on *session* (absent means shared mode)."""
    metadata = getattr(session, "metadata", None) or {}
    return bool(metadata.get(WORKSPACE_ISOLATED_STATE))


def workspace_isolated_enabled(agent: Any) -> bool:
    """True when this agent's session is in isolated mode."""
    executor = getattr(agent, "tool_executor", None)
    if executor is not None and getattr(executor, "workspace", None) is not None:
        return True
    if getattr(agent, "_workspace_restore_pending", False):
        return True
    if executor is None:
        return session_workspace_isolated(getattr(agent, "conv_session", None))
    return False


def persist_workspace_isolated(agent: Any, isolated: bool) -> bool:
    """Save the switch on the agent's current session.

    Returns False when the agent has no session file yet. The live state is
    already changed when this is called, so a failed write never changes it.
    """
    store = getattr(agent, "session_store", None)
    key = getattr(agent, "session_key", None)
    if key is None:
        session = getattr(agent, "conv_session", None)
        key = getattr(session, "key", None)
    append_state = getattr(store, "append_state", None)
    if key is None or not callable(append_state):
        return False
    try:
        saved = bool(append_state(key, {WORKSPACE_ISOLATED_STATE: bool(isolated)}))
    except Exception:  # noqa: BLE001 - the live switch already changed
        return False
    if saved:
        session = getattr(agent, "conv_session", None)
        metadata = getattr(session, "metadata", None)
        if isinstance(metadata, dict):
            metadata[WORKSPACE_ISOLATED_STATE] = bool(isolated)
    return saved


def worktree_command_state(agent: Any, name: str) -> str:
    """The badge shown beside ``/worktree`` in the suggestions and ``/help``."""
    if name.casefold() != "/worktree":
        return ""
    if getattr(agent, "tool_executor", None) is None:
        return ""
    return "ON" if workspace_isolated_enabled(agent) else "OFF"

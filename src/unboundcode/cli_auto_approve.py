"""Per-session ``/auto-approve`` switch for tool permission prompts.

Flipping the switch sets ``ApprovalContext.auto_approve_ask``, the same state
the ``a`` (yes to all) answer at a permission prompt sets. It never grants a
capability or changes the sandbox policy, and the gate's human-only actions
still require their own confirmation by design. The switch belongs to the
conversation session: it is saved as a ``session_state`` record and restored
when that session is resumed. It is never written to the global config, so a
new session always starts with it off.
"""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from unboundcode.sessions.manager import AUTO_APPROVE_STATE

COMMAND = "/auto-approve"
ALIASES: tuple[str, ...] = (COMMAND, "/autoapprove")

_USAGE = "Usage: /auto-approve [on|off]"


def is_auto_approve_command(line: str) -> bool:
    """True when *line* is ``/auto-approve`` with optional on/off text."""

    text = line.strip().casefold()
    return any(text == alias or text.startswith(alias + " ") for alias in ALIASES)


def parse_auto_approve_command(line: str) -> bool | None:
    """Return the requested state, or ``None`` when the command should toggle.

    Raises ``ValueError`` for any word other than on/off.
    """

    parts = line.strip().split(maxsplit=1)
    if len(parts) == 1:
        return None
    value = parts[1].strip().casefold()
    if value in {"on", "enable", "enabled", "yes", "true"}:
        return True
    if value in {"off", "disable", "disabled", "no", "false"}:
        return False
    raise ValueError(value)


def auto_approve_enabled(agent: Any) -> bool | None:
    """Return the live switch state, or ``None`` when the agent has none."""

    context = getattr(agent, "approval_context", None)
    if context is None or not hasattr(context, "auto_approve_ask"):
        return None
    return bool(context.auto_approve_ask)


def persist_auto_approve(agent: Any, enabled: bool) -> bool:
    """Save the switch on the agent's current session.

    Returns False when the agent has no session file yet. The live switch is
    already set when this is called, so a failed write never changes it.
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
        return bool(append_state(key, {AUTO_APPROVE_STATE: bool(enabled)}))
    except Exception:  # noqa: BLE001 - the switch stays live in memory
        return False


def restore_auto_approve(agent: Any) -> bool:
    """Apply the switch stored on the agent's current session.

    Returns the restored state, or ``False`` when there is no session or no
    stored record. A new session has no record, so it starts off.
    """

    session = getattr(agent, "conv_session", None)
    context = getattr(agent, "approval_context", None)
    if session is None or context is None:
        return False
    metadata = getattr(session, "metadata", None) or {}
    enabled = bool(metadata.get(AUTO_APPROVE_STATE))
    context.auto_approve_ask = enabled
    return enabled


def _log_auto_approve_toggle(agent: Any, enabled: bool, source: str) -> None:
    """M1: write auto-approve toggles to the audit log immediately."""

    log = getattr(agent, "audit_log", None)
    if log is None:
        gate = getattr(agent, "permission_gate", None)
        log = getattr(gate, "audit_log", None)
    if log is None:
        return
    try:
        from unboundcode.auth.audit import AuditEvent, AuditEventType

        event = AuditEvent(
            event_type=AuditEventType.PERMISSION_GRANTED,
            session_id=str(getattr(agent, "conversation_id", "") or ""),
            tool_name="auto_approve",
            data={"enabled": bool(enabled), "source": str(source)},
            risk_level="high" if enabled else "low",
        )
        log_now = getattr(log, "log_now", None)
        if callable(log_now):
            log_now(event)
        else:
            log.log(event)
    except Exception:  # noqa: BLE001 - audit must not block the switch
        pass


def ask_resume_auto_approve(agent: Any, output: Console) -> bool:
    """H4: ask once (default No) when a resumed session had auto-approve on."""

    session = getattr(agent, "conv_session", None)
    context = getattr(agent, "approval_context", None)
    if session is None or context is None:
        return False
    metadata = getattr(session, "metadata", None) or {}
    if not bool(metadata.get(AUTO_APPROVE_STATE)):
        return False
    from unboundcode.agent.terminal_frame import suspended_frame

    try:
        with suspended_frame():
            answer = output.input(
                "[bold yellow]This session had auto-approve ON. "
                "Turn it on again? [y/N]: [/bold yellow]"
            )
    except (EOFError, KeyboardInterrupt, OSError):
        answer = ""
    enabled = str(answer).strip().casefold() in {"y", "yes"}
    context.auto_approve_ask = enabled
    persist_auto_approve(agent, enabled)
    _log_auto_approve_toggle(agent, enabled, "resume")
    if enabled:
        output.print(_warning_panel())
    else:
        output.print(
            "[green]Auto-approve stays off.[/green] "
            "[dim]Use /auto-approve on if you need it.[/dim]"
        )
    return enabled


def command_state(agent: Any, name: str) -> str:
    """The badge shown beside the command in the suggestions and ``/help``."""

    if name.casefold() != COMMAND:
        return ""
    enabled = auto_approve_enabled(agent)
    if enabled is None:
        return ""
    return "ON" if enabled else "OFF"


def _warning_panel() -> Panel:
    """The critical warning shown every time the switch is turned on."""

    body = Text()
    body.append("Auto-approve is ON for this session.\n\n", style="bold yellow")
    body.append(
        "Every tool call that would ask for permission now runs immediately: "
        "file writes and deletes, shell commands, git pushes, and every other "
        "tool the current security profile allows.\n\n"
    )
    body.append(
        "The agent can change or delete files in this project and run "
        "arbitrary commands without asking you again.\n\n",
        style="bold",
    )
    body.append(
        "Capability and sandbox denials still apply, and irreversible actions "
        "(checkpoint restore, memory export/import, hard forget, global memory "
        "save) still require a confirmation. This switch is saved with this "
        "session: resuming the session keeps it on until you turn it off.",
        style="dim",
    )
    return Panel(body, title="\u26a0 Auto-approve enabled", border_style="red")


def handle_auto_approve_command(
    line: str, *, agent: Any, output: Console
) -> bool:
    """Handle ``/auto-approve [on|off]``.

    Returns ``False`` when *line* is not this command, so the caller keeps
    treating it as chat input.
    """

    if not is_auto_approve_command(line):
        return False

    context = getattr(agent, "approval_context", None)
    if context is None or not hasattr(context, "auto_approve_ask"):
        output.print(
            "[yellow]Auto-approve is only available in an interactive "
            "session.[/yellow]"
        )
        return True

    try:
        requested = parse_auto_approve_command(line)
    except ValueError:
        # Plain Text: "[on|off]" would otherwise be read as Rich markup.
        output.print(Text(_USAGE, style="yellow"))
        return True

    enabled = not context.auto_approve_ask if requested is None else requested
    context.auto_approve_ask = enabled
    persist_auto_approve(agent, enabled)
    _log_auto_approve_toggle(agent, enabled, "command")
    if enabled:
        output.print(_warning_panel())
        output.print("[yellow]Turn it off with /auto-approve off.[/yellow]")
    else:
        output.print(
            "[green]Auto-approve is off.[/green] "
            "[dim]Tool calls ask for permission again.[/dim]"
        )
    return True

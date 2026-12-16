"""Session commands that may run while a model turn is already working.

The idle prompt owns the full slash-command list. While a turn runs, only
commands that neither touch the conversation nor swap the provider/model can
run safely; the rest are refused with the reason, so Enter never silently
disappears and nothing is injected into the model's memory or the prompt queue.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.panel import Panel

from unboundcode.cli_auto_approve import (
    auto_approve_enabled,
    handle_auto_approve_command,
    is_auto_approve_command,
)
from unboundcode.cli_help import (
    command_help_request,
    handle_command_help,
    print_session_help,
)

# Commands that only read state or flip a local switch. None of them touch the
# running conversation, the provider, or the model configuration.
ALLOWED: frozenset[str] = frozenset(
    {"/help", "/status", "/session", "/auto-approve", "/autoapprove", "/permissions"}
)

# Why a command has to wait for the current turn to finish.
REASONS: dict[str, str] = {
    "/clear": "it would erase the conversation the turn is using",
    "/sandbox": "sandbox path exceptions can't change mid-turn",
    "/compaction": "context compaction has to wait for the turn to finish",
    "/effort": "reasoning effort can't change mid-turn",
    "/provider": "the provider can't change mid-turn",
    "/models": "the model can't change mid-turn",
    "/key": "the API key can't change mid-turn",
    "/sessions": "switching sessions has to wait for the turn",
    "/swarm": "a swarm can't start mid-turn",
    "/swarm-models": "swarm models can't change mid-turn",
    "/attach": "chat attachments can't change mid-turn",
    "/attachments": "chat attachments can't change mid-turn",
    "/detach": "chat attachments can't change mid-turn",
    "/forget": "memory changes have to wait for the turn",
    "/worktree": "switching workspaces has to wait for the turn to finish",
    "exit": "press Esc to cancel the turn, then exit",
    "quit": "press Esc to cancel the turn, then exit",
}


def _refusal(name: str, reason: str) -> str:
    if not reason:
        return f"Unknown command {name}. Type /help for the command list."
    return f"Can't run {name} while the model is working: {reason}."


def busy_disposition(text: str) -> tuple[bool, str]:
    """Return whether *text* may run now, and why not when it may not."""

    stripped = text.strip()
    lowered = stripped.lower()
    if not stripped.startswith("/"):
        if lowered in ("exit", "quit"):
            return False, _refusal(lowered, REASONS[lowered])
        # Not a command: the dock queues it as a prompt instead.
        return True, ""
    name = stripped.split()[0].lower()
    if name in ALLOWED:
        return True, ""
    if command_help_request(stripped) is not None:
        # Detail pages only read state, like /help itself.
        return True, ""
    return False, _refusal(name, REASONS.get(name, ""))


def run_busy_command(
    text: str,
    *,
    agent: Any,
    console: Console,
    show: Callable[[str, Any], None] | None = None,
) -> str:
    """Run one command mid-turn and return a notice, or ``""`` when it ran.

    ``show`` places a help page in the dock box, where it stays until Esc.
    Without it the page prints, which is the non-interactive path. The command
    only reads state or flips a local switch. It never appends to the
    transcript, the queue, or the model's messages, so an executed command
    cannot leak into memory.
    """

    allowed, reason = busy_disposition(text)
    if not allowed:
        return reason
    if handle_command_help(
        text, console, auto_approve=auto_approve_enabled(agent), show=show
    ):
        return ""
    name = text.strip().split()[0].lower()
    if name == "/help":
        print_session_help(
            console, auto_approve=auto_approve_enabled(agent), show=show
        )
        return ""
    if name in ("/status", "/session"):
        summary = getattr(agent, "get_session_summary", None)
        if not callable(summary):
            return "Session status is only available in enhanced mode."
        console.print(
            Panel(
                json.dumps(summary(), indent=2, default=str),
                title="Session Status",
                border_style="blue",
            )
        )
        return ""
    if is_auto_approve_command(text):
        handle_auto_approve_command(text, agent=agent, output=console)
        return ""
    return f"{name} is not available while the model is working."


__all__ = ["ALLOWED", "REASONS", "busy_disposition", "run_busy_command"]

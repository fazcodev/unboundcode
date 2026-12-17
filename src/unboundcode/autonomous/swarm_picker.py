"""Terminal picker for the model of each swarm agent role (the /swarm-models command).

Keys are read straight from the terminal: msvcrt on Windows and termios on
POSIX. The screen is drawn with Rich. The choices and key handling live in
swarm_models.py.
"""

from __future__ import annotations

import os
import sys

from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from unboundcode.agent.terminal_keys import (
    decode_posix_key,
    decode_windows_key,
)
from unboundcode.autonomous.swarm_models import (
    ROLE_DESCRIPTIONS,
    ModelChoice,
    Option,
    PickerState,
    browse_rows,
    new_picker_state,
    options_for,
    reduce_key,
)
from unboundcode.config import get_settings
from unboundcode.reasoning import effort_choices, effort_label, effort_levels

_HINT_AGENTS = "Up/Down: choose agent    Enter or Right: pick model    Esc or q: done"
_HINT_MODELS = "Up/Down: choose    Enter: use it    Left or Esc: back"
_HINT_BROWSER = "Type: filter    Up/Down: choose    Enter: use it    Esc: back"
_HINT_EFFORT = "Up/Down: choose    Enter: use it    Left or Esc: keep current"


def read_key() -> str:
    """Block until one key is pressed and return its name."""
    if os.name == "nt":
        import msvcrt

        first = msvcrt.getwch()
        second = msvcrt.getwch() if first in ("\x00", "\xe0") else ""
        return decode_windows_key(first, second)

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    data = b""
    try:
        # cbreak delivers keys one at a time and keeps Ctrl+C working.
        tty.setcbreak(fd)
        data = os.read(fd, 1)
        if data == b"\x1b":
            # An arrow key arrives as several bytes. Read the rest if they are waiting.
            while len(data) < 8 and select.select([fd], [], [], 0.05)[0]:
                data += os.read(fd, 1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    if not data:
        return "interrupt"  # end of input
    return decode_posix_key(data.decode("utf-8", errors="replace"))


def _agent_model(state: PickerState, role: str) -> str:
    if role in state.disabled_roles:
        return "disabled"
    if role in state.auto_roles:
        return "best (T1)" if role in ("planner", "researcher") else "best"
    assigned = state.assignments.get(role)
    return assigned.model_id if assigned else "default"


def _agent_effort(state: PickerState, role: str) -> str:
    """The effort column: who chooses it, or the pinned level."""

    if role in state.disabled_roles:
        return ""
    if role in state.auto_roles:
        return "planner" if role not in ("planner", "researcher") else "T1 default"
    assigned = state.assignments.get(role)
    if assigned is None:
        return ""
    levels = effort_levels(assigned.model_id, assigned.provider_name)
    if not levels:
        return "not available"
    if assigned.effort and assigned.effort not in levels:
        return "not available"
    return effort_label(assigned.effort)


def render_picker(state: PickerState) -> Group:
    """Draw the agent list and the menu for the highlighted agent."""

    if state.effort_role is not None:
        return _render_effort(state)
    if state.browse_role is not None:
        return _render_browser(state)

    agents_focused = state.focus == "agents"
    agent_rows = Table.grid(padding=(0, 1))
    agent_rows.add_column(no_wrap=True)
    agent_rows.add_column(no_wrap=True)
    agent_rows.add_column()
    agent_rows.add_column(style="dim")
    agent_rows.add_row(
        Text(" "),
        Text("Agent", style="dim"),
        Text("Model", style="dim"),
        Text("Effort", style="dim"),
    )
    for index, role in enumerate(state.roles):
        selected = index == state.agent_index
        style = ("reverse" if agents_focused else "bold") if selected else ""
        label = _agent_model(state, role)
        if role in state.disabled_roles:
            model = Text(label, style=style or "red")
        elif role in state.auto_roles:
            model = Text(label, style=style or "cyan")
        else:
            assigned = state.assignments.get(role)
            model = Text(label, style=style or ("dim" if assigned is None else ""))
        agent_rows.add_row(
            Text(">" if selected else " ", style=style),
            Text(role, style=style),
            model,
            Text(_agent_effort(state, role)),
        )

    model_rows = Table.grid(padding=(0, 1))
    model_rows.add_column(no_wrap=True)
    model_rows.add_column()
    model_rows.add_column(style="dim")
    models_focused = state.focus == "models"
    for index, option in enumerate(options_for(state, state.role)):
        selected = index == state.model_index
        style = ("reverse" if models_focused else "bold") if selected else ""
        label, note = _option_text(state, option)
        model_rows.add_row(
            Text(">" if selected else " ", style=style),
            Text(label, style=style),
            Text(note),
        )

    agents_panel = Panel(agent_rows, title="Agents", border_style="cyan")
    models_panel = Panel(
        model_rows,
        title=f"Models for {state.role}",
        subtitle=ROLE_DESCRIPTIONS.get(state.role, ""),
        border_style="cyan",
    )
    columns = Table.grid(padding=(0, 2))
    columns.add_row(agents_panel, models_panel)

    hint = _HINT_AGENTS if agents_focused else _HINT_MODELS
    return Group(
        Text("Swarm agent models", style="bold"),
        columns,
        Text(hint, style="dim"),
        Text(state.message, style="green"),
    )


def _render_effort(state: PickerState) -> Group:
    """Draw the effort menu for the model that was just chosen."""

    role = state.effort_role or state.role
    choice = state.assignments.get(role)
    model = choice.model_id if choice is not None else ""
    current = choice.effort if choice is not None else ""
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(style="dim")
    provider = choice.provider_name if choice is not None else None
    for index, (level, label) in enumerate(effort_choices(model, provider)):
        selected = index == state.effort_index
        style = "reverse" if selected else ""
        note = "(current)" if level == current else ""
        detail = (
            "no effort parameter is sent"
            if level == ""
            else "more reasoning tokens"
        )
        table.add_row(
            Text(">" if selected else " ", style=style),
            Text(label, style=style),
            Text(f"{detail} {note}".strip()),
        )
    return Group(
        Text(f"Reasoning effort for {model}", style="bold"),
        Text(f"Agent: {role}", style="dim"),
        Panel(table, title="Effort", border_style="cyan"),
        Text(_HINT_EFFORT, style="dim"),
        Text(state.message, style="green"),
    )


def _render_browser(state: PickerState) -> Group:
    """Draw the searchable list of every model the user can call."""

    rows = browse_rows(state)
    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(no_wrap=True)
    table.add_column(style="dim")
    for index, row in enumerate(rows):
        selected = index == state.browse_index
        style = "reverse" if selected else ""
        marker = Text(">" if selected else " ", style=style)
        if row.model is not None:
            model = row.model
            badge = f"[T{model.tier}]" if model.tier is not None else "[--]"
            label = f"{badge} {model.choice.model_id}"
            table.add_row(marker, Text(label, style=style), Text(model.note))
        else:
            label = f'Use "{row.use_text}" as a model id'
            table.add_row(marker, Text(label, style=style), Text(""))
    if not rows:
        table.add_row(
            Text(" "),
            Text("No models available; type a model id to use one"),
            Text(""),
        )

    keys = ", ".join(state.available) or "none detected"
    return Group(
        Text(f"Choose a model for {state.browse_role}", style="bold"),
        Text(f"keys: {keys}", style="dim"),
        Panel(
            table,
            title=f"filter: {state.browse_filter or '-'}",
            border_style="cyan",
        ),
        Text(_HINT_BROWSER, style="dim"),
        Text(state.message, style="green"),
    )


def _option_text(state: PickerState, option: Option) -> tuple[str, str]:
    """The label and note for one menu row."""

    role = state.role
    assigned = None if role in state.disabled_roles else state.assignments.get(role)
    on_best = role in state.auto_roles and role not in state.disabled_roles
    if option.kind == "default":
        note = "(current)" if assigned is None and not on_best else ""
        return f"Default ({state.default_model})", note
    if option.kind == "best":
        if on_best:
            return "Best available for this role", "(current)"
        if role in ("planner", "researcher"):
            return "Best available for this role", "Tier 1 at run time"
        return "Best available for this role", "planner picks model + effort"
    if option.kind == "browse":
        available = sum(1 for row in state.models if row.available)
        if assigned:
            note = f"{assigned.model_id} · {effort_label(assigned.effort)}"
        else:
            note = f"{available} available"
        return "Choose a model...", note
    if option.kind == "effort":
        if assigned is None:
            return "Reasoning effort...", "choose a model first"
        levels = effort_levels(assigned.model_id, assigned.provider_name)
        if not levels:
            return "Reasoning effort...", "not available"
        if assigned.effort and assigned.effort not in levels:
            return "Reasoning effort...", "not available"
        return "Reasoning effort...", effort_label(assigned.effort)
    if option.kind == "disable":
        return "Disable this agent for swarm tasks", ""
    return "Enable this agent for swarm tasks", "(current)"


def _interactive() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _print_assignments(console: Console, state: PickerState) -> None:
    table = Table(title="Swarm agent models")
    table.add_column("Agent")
    table.add_column("Model")
    table.add_column("Effort", style="dim")
    for role in state.roles:
        model = _agent_model(state, role)
        if model == "default":
            model = f"default ({state.default_model})"
        table.add_row(Text(role), Text(model), Text(_agent_effort(state, role)))
    console.print(table)


def run_model_picker(
    console: Console,
    assignments: dict[str, ModelChoice],
    disabled_roles: set[str] | None = None,
    auto_roles: set[str] | None = None,
) -> None:
    """Let the user choose a model, use the best one, or disable a role.

    Updates ``assignments``, ``disabled_roles``, and ``auto_roles`` in place.
    """
    settings = get_settings()
    state = new_picker_state(settings, assignments, disabled_roles, auto_roles)
    if not _interactive():
        _print_assignments(console, state)
        console.print(
            "[dim]Run /swarm-models in an interactive terminal to change these.[/dim]"
        )
        return

    from unboundcode.agent.terminal_frame import suspended_frame

    try:
        with suspended_frame():
            while not state.done:
                with Live(
                    render_picker(state),
                    console=console,
                    auto_refresh=False,
                    transient=True,
                ) as live:
                    state = reduce_key(state, read_key())
                    live.update(render_picker(state), refresh=True)
    except KeyboardInterrupt:
        pass

    assignments.clear()
    assignments.update(state.assignments)
    if disabled_roles is not None:
        disabled_roles.clear()
        disabled_roles.update(state.disabled_roles)
    if auto_roles is not None:
        auto_roles.clear()
        auto_roles.update(state.auto_roles)
    _print_assignments(console, state)

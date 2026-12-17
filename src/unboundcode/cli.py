"""CLI interface for UnboundCode.

Simplified CLI — enhanced mode is the default. Settings come from
~/.unboundcode/config.yaml so you don't need CLI flags for every run.

Quick start:
    unboundcode setup                         # First-time setup (one command)
    unboundcode chat "fix the login bug"      # Start with a task
    unboundcode                               # Interactive chat
    unboundcode agent start                   # Start 24/7 daemon
    unboundcode agent task "refactor auth"    # Submit task to daemon
    unboundcode agent soul                    # View proactive behaviors
"""

import asyncio
import os
import signal
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from unboundcode import __version__
from unboundcode.agent import AgentLoop, EnhancedAgentLoop
from unboundcode.tools import limits as _tool_limits
from unboundcode.agent.prompt_queue import PromptQueue
from unboundcode.agent.steering import (
    run_turns_with_queue,
    wait_for_queue_quiescence,
)
from unboundcode.cli_auto_approve import (
    ask_resume_auto_approve,
    auto_approve_enabled,
    command_state,
    handle_auto_approve_command,
    restore_auto_approve,
)
from unboundcode.cli_permissions import (
    handle_permissions_command,
    handle_sandbox_command,
)
from unboundcode.cli_busy_commands import run_busy_command
from unboundcode.cli_checkpoint import checkpoint_app
from unboundcode.cli_help import (
    handle_command_help,
    print_cli_help,
    print_session_help,
)
from unboundcode.cli_memory import memory_app
from unboundcode.cli_models import models_app
from unboundcode.cli_worktree import worktree_app
from unboundcode.config import get_settings, save_config
from unboundcode.workspace_state import (
    persist_workspace_isolated,
    workspace_isolated_enabled,
    worktree_command_state,
)

# Suppress noisy warnings from LiteLLM
warnings.filterwarnings("ignore", message="Pydantic serializer warnings")
warnings.filterwarnings("ignore", message="coroutine.*was never awaited")
warnings.filterwarnings("ignore", category=RuntimeWarning, module="litellm")
warnings.filterwarnings("ignore", message="Enable tracemalloc")


app = typer.Typer(
    name="unboundcode",
    help="Open Source AI Coding Agent — autonomous, swarming, zero-config",
    no_args_is_help=False,
    invoke_without_command=True,
    # The curated --help replaces the generated command dump; subcommands keep
    # their own generated --help for flags and defaults.
    add_help_option=False,
)

# Sub-command groups
agent_app = typer.Typer(help="Manage the autonomous 24/7 agent daemon")
app.add_typer(agent_app, name="agent")

usage_app = typer.Typer(help="Token usage tracking and budget management")
app.add_typer(usage_app, name="usage")

messaging_app = typer.Typer(
    help="Messaging integrations (Telegram, WhatsApp, webhooks)")
app.add_typer(messaging_app, name="messaging")

app.add_typer(checkpoint_app, name="checkpoint")
app.add_typer(worktree_app, name="worktree")
app.add_typer(memory_app, name="memory")
app.add_typer(models_app, name="models")

console = Console()


def _setup_provider(headless: bool = False, provider_override: str | None = None, model_override: str | None = None):
    """Common provider setup — load config, API key, return provider.

    Reads defaults from ~/.unboundcode/config.yaml so users don't
    need to pass --provider and --model every time.
    """
    from unboundcode.onboarding import ensure_configured, get_provider_api_key

    if headless:
        settings = get_settings()
        config = {
            "default_provider": settings.default_provider,
            "providers": {k: {"model": v.model} for k, v in settings.providers.items()},
        }
    else:
        config = ensure_configured()

    use_provider = provider_override or config.get(
        "default_provider", "gemini")
    provider_config = config.get("providers", {}).get(use_provider, {})
    use_model = model_override or provider_config.get("model")

    # Load API key
    if headless:
        api_key = os.environ.get(f"{use_provider.upper()}_API_KEY")
    else:
        api_key = get_provider_api_key(use_provider)

    from unboundcode.providers.llm import Provider as LLMProvider
    llm_provider = LLMProvider(use_provider)
    # Keep the credential in the provider request config, not os.environ:
    # shell tools spawned by the agent must not inherit it.
    if api_key:
        llm_provider.config.api_key = api_key
    if use_model:
        llm_provider.config.model = use_model

    return llm_provider, use_provider, use_model, config


def print_banner() -> None:
    """Print the UnboundCode banner."""
    # Quick budget check
    budget_line = ""
    try:
        from unboundcode.usage import get_usage_tracker
        tracker = get_usage_tracker()
        status = tracker.check_budget()
        if status.get("budget_set"):
            pct = status["percentage"]
            color = "green" if pct < 50 else ("yellow" if pct < 80 else "red")
            budget_line = f"\n[{color}]Budget: ${status['current_spend']:.4f} / ${status['limit']:.2f} ({pct:.0f}%)[/{color}]"
    except Exception:
        pass

    console.print(
        Panel(
            "[bold cyan]UnboundCode[/bold cyan] - Autonomous AI Coding Agent\n"
            f"Version {__version__} | Swarming | Self-Discovering | Zero-Config"
            f"{budget_line}",
            title="🤖",
            border_style="cyan",
        )
    )


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    help_: bool = typer.Option(
        False, "--help", "-h", is_eager=True,
        help="Show the command reference and exit."),
    provider: str = typer.Option(
        None, "--provider", "-p", help="Override LLM provider"),
    model: str = typer.Option(None, "--model", "-m", help="Override model"),
    effort: str = typer.Option(
        "", "--effort", "-e", help="Reasoning effort level (model-dependent)"),
    classic: bool = typer.Option(
        False, "--classic", help="Use classic agent (no v2 modules)"),
    max_iterations: int = typer.Option(
        0, "--max-iterations", "-i",
        help="Cap tool-use iterations per request (default: unlimited; "
             "0 = unlimited)"),
    worktree: bool | None = typer.Option(
        None, "--worktree/--no-worktree",
        help="Run this session in a hidden isolated workspace (internal "
             "branch) instead of the shared checkout; default from config"),
    trust: bool = typer.Option(
        False, "--trust",
        help="Trust the current folder for this run (docs, skills, memory, hooks, LSP)"),
) -> None:
    """Open Source AI Coding Agent — autonomous, swarming, zero-config.

    Run with no arguments to start interactive chat.
    Use subcommands for specific features.

    Quick start:
        unboundcode setup                   # Full guided setup
        unboundcode                         # Interactive chat
        unboundcode chat "fix the bug" -H   # One-shot task (CI)
        unboundcode agent start             # 24/7 daemon
        unboundcode agent soul              # View proactive behaviors
    """
    from unboundcode.binaries import disable_current_directory_lookup

    disable_current_directory_lookup()
    # M2: the config dir holds credentials and sessions; restrict it once
    # at startup so every store created under it inherits owner-only access.
    try:
        from pathlib import Path as _Path

        from unboundcode.auth.file_security import restrict_dir_to_owner

        _config_dir = _Path.home() / ".unboundcode"
        _config_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(_config_dir)
    except Exception:  # noqa: BLE001 - never block startup on this
        pass
    # L4: purge trash entries older than 30 days at startup, not only on delete.
    try:
        from unboundcode.tools.pyops import purge_old_trash

        purge_old_trash()
    except Exception:  # noqa: BLE001 - cleanup must not block startup
        pass
    if trust:
        import os

        os.environ["UNBOUNDCODE_TRUST_FOLDER"] = "1"

    if help_:
        print_cli_help(console)
        raise typer.Exit()

    if ctx.invoked_subcommand is not None:
        return

    if max_iterations < 0:
        console.print("[red]--max-iterations must be 0 (unlimited) or positive.[/red]")
        raise typer.Exit(2)

    # No subcommand → start interactive chat
    _run_chat(
        message=None,
        provider_override=provider,
        model_override=model,
        effort=effort,
        headless=False,
        json_output=False,
        classic=classic,
        max_iterations=max_iterations or None,
        worktree=worktree,
    )


def _save_swarm_models(
    swarm_models: dict[str, Any],
    disabled_roles: set[str],
    auto_roles: set[str],
) -> None:
    """Persist /swarm-models picks so they survive across chat sessions."""

    try:
        from unboundcode.autonomous.swarm_models import ModelChoice
        from unboundcode.config import SwarmConfig, SwarmRoleModel, get_settings, save_config

        settings = get_settings()
        settings.swarm = SwarmConfig(
            role_models={
                str(role): SwarmRoleModel(
                    model=choice.model_id,
                    provider=choice.provider_name,
                    effort=choice.effort or "",
                )
                for role, choice in swarm_models.items()
                if isinstance(choice, ModelChoice) and choice.model_id
            },
            disabled_roles=sorted(str(r) for r in disabled_roles),
            auto_roles=sorted(str(r) for r in auto_roles),
        )
        save_config(settings)
    except Exception:  # noqa: BLE001 - persistence must never break the picker
        pass


def _swarm_report(result: Any) -> str:
    """Render a bounded swarm result for the terminal and session transcript."""

    lines = [
        f"Success: {'yes' if result.success else 'no'}",
        f"Merge: {result.merge_state or 'n/a'}",
        f"Files modified: {len(result.files_modified)}",
        f"Time: {result.total_time:.1f}s",
    ]
    if result.error:
        lines.append(f"Error: {result.error}")
    if result.integration_branch and result.merge_state != "clean":
        lines.append(f"Integration branch: {result.integration_branch}")
    if getattr(result, "merge_command", ""):
        lines.append(f"Merge command: {result.merge_command}")
    for note in getattr(result, "model_plan_notes", []) or []:
        if "MODEL_SELECTION_DEGRADED" in note or "NO_CATALOG_MODELS" in note:
            lines.append(f"Model selection: {note}")
    model_plan = getattr(result, "model_plan", [])
    if model_plan:
        from unboundcode.reasoning import effort_label

        lines.append("")
        lines.append("Models:")
        for row in model_plan:
            tier = f" T{row['tier']}" if row.get("tier") is not None else ""
            provider = row.get("provider")
            detail = f"{row.get('source')}{tier}"
            if provider:
                detail += f", {provider}"
            detail += f", effort {effort_label(row.get('effort'))}"
            if row.get("note"):
                detail += f"; {row['note']}"
            lines.append(f"- {row.get('role')}: {row.get('model')} ({detail})")
    if result.summary:
        lines.extend(["", result.summary])
    return "\n".join(lines)


def _current_model(agent: Any) -> tuple[str, str]:
    """The model and provider an agent is actually calling."""

    provider = getattr(agent, "provider", None)
    config = getattr(provider, "config", None)
    return (
        str(getattr(config, "model", "") or ""),
        str(getattr(provider, "provider_name", "") or ""),
    )


def _set_agent_effort(agent: Any, level: str) -> None:
    provider = getattr(agent, "provider", None)
    if provider is not None:
        provider.reasoning_effort = level or None


def _choose_provider_key(provider: str) -> tuple[bool, str | None]:
    """Use the stored key or enter a new one; never prints the key."""

    from unboundcode.onboarding import load_credential, provider_info, save_credential
    from unboundcode.session_models import provider_label
    from unboundcode.terminal_menu import MenuItem, pick

    info = provider_info(provider)
    if info.get("env_var") is None and not info.get("custom"):
        return True, None

    existing = load_credential(provider)
    if existing:
        choice = pick(
            console,
            f"API key for {provider_label(provider)}",
            [
                MenuItem("stored", "Use the available key", "stored key or environment"),
                MenuItem("new", "Enter a different key", "replaces the stored key"),
            ],
            default="stored",
        )
        if choice is None or choice == "stored":
            return choice == "stored", None

    if info.get("docs_url"):
        console.print(f"[dim]Get a key at {info['docs_url']}[/dim]")
    prompt_text = "API key"
    if info.get("custom"):
        prompt_text = "API key (blank for a local server)"
    from unboundcode.agent.terminal_frame import suspended_frame

    with suspended_frame():
        value = Prompt.ask(prompt_text, password=True).strip()
    if not value:
        if info.get("custom"):
            # A local OpenAI-compatible server commonly accepts no key.
            return True, None
        console.print("[yellow]No key entered; the provider was not changed.[/yellow]")
        return False, None
    save_credential(provider, value)
    return True, value


def _pick_model_for(provider: str, default: str) -> str | None:
    """Searchable, scrollable model list with a custom-id escape hatch."""

    from unboundcode.onboarding import get_models_for_provider, model_menu_items
    from unboundcode.session_models import provider_label
    from unboundcode.terminal_menu import pick

    console.print("[dim]Fetching models...[/dim]")
    models = get_models_for_provider(provider)
    items = model_menu_items(provider, current=default)
    return pick(
        console,
        f"Models for {provider_label(provider)}",
        items,
        default=default if default in models else (models[0] if models else None),
        searchable=True,
        allow_custom=True,
        custom_note="custom model id",
    )


def _run_provider_change(agent: Any, requested: str | None = None) -> str | None:
    """Pick a provider, choose its key, then choose a model for it."""

    from unboundcode.onboarding import CUSTOM_PROVIDER, prompt_custom_provider
    from unboundcode.session_models import (
        apply_model,
        current_choice,
        persist_choice,
        persist_session_choice,
        provider_items,
        provider_label,
        provider_names,
        switch_provider,
    )
    from unboundcode.terminal_menu import MenuItem, pick

    current, _ = current_choice(agent)
    name = (requested or "").strip().lower()
    if not name or name in ("add", "custom"):
        items = provider_items()
        items.append(
            MenuItem(
                CUSTOM_PROVIDER, "Custom provider", "any OpenAI-compatible API"
            )
        )
        name = pick(
            console,
            "Choose a provider",
            items,
            default=current or "openrouter",
            searchable=True,
        ) or ""
        if name == CUSTOM_PROVIDER:
            from unboundcode.agent.terminal_frame import suspended_frame

            with suspended_frame():
                created = prompt_custom_provider()
            if not created:
                console.print("[dim]Provider unchanged.[/dim]")
                return None
            name = created[0]
    if not name:
        console.print("[dim]Provider unchanged.[/dim]")
        return None
    if name not in provider_names():
        console.print(
            f"[red]Unknown provider: {name}. Choose from "
            f"{', '.join(provider_names())}.[/red]"
        )
        return None

    ok, key = _choose_provider_key(name)
    if not ok:
        return None
    try:
        provider, model = switch_provider(agent, name, api_key=key)
    except Exception as error:  # noqa: BLE001 - show the failure, keep chatting
        console.print(f"[red]Could not switch provider: {error}[/red]")
        return None
    console.print(f"[green]Provider: {provider_label(provider)}[/green]")

    picked = _pick_model_for(provider, model)
    if picked:
        model = apply_model(agent, picked, provider=provider)
    persist_choice(provider, model)
    # Switching the model clears the effort; the session records both so a
    # later resume does not bring the old level back.
    persist_session_choice(agent)
    console.print(
        f"[green]Model: {model}[/green] "
        f"[dim](saved as the default for new sessions)[/dim]"
    )
    return provider


async def _report_context_after_switch(agent: Any) -> None:
    """Say that history survived, and compact when it no longer fits."""

    from unboundcode.session_models import context_summary, format_context

    summary = context_summary(agent)
    console.print(f"[dim]{format_context(summary)}[/dim]")
    if not summary:
        return
    tokens = int(summary.get("tokens") or 0)
    hard = int(summary.get("hard_limit") or 0)
    compact = getattr(agent, "compact_context", None)
    if not hard or tokens < hard or not callable(compact):
        return
    from rich.prompt import Confirm

    console.print(
        "[yellow]This history is over the new model's hard limit; the next "
        "turn would be rejected.[/yellow]"
    )
    from unboundcode.agent.terminal_frame import suspended_frame

    with suspended_frame():
        compact_now = await asyncio.to_thread(
            Confirm.ask, "Compact now to fit?", True
        )
    if not compact_now:
        console.print("[dim]Run /compaction before the next turn.[/dim]")
        return
    _worktree_notice(
        console, agent, "[cyan]Compacting context…[/cyan]", spin=True
    )
    try:
        await compact()
    except Exception as error:  # noqa: BLE001 - a failed compaction is reported
        console.print(f"[red]Compaction failed: {error}[/red]")
    finally:
        _clear_frame_notice()


def _run_key_change(agent: Any) -> str | None:
    """Swap the current provider's key without touching model or history."""

    from unboundcode.session_models import current_choice

    provider, _ = current_choice(agent)
    if not provider:
        console.print("[red]No provider is active; run /provider first.[/red]")
        return None
    ok, key = _choose_provider_key(provider)
    if not ok:
        return None
    if key is None:
        console.print(f"[dim]Using the stored key for {provider}.[/dim]")
        return provider
    current = getattr(agent, "provider", None)
    config = getattr(current, "config", None)
    if current is None or config is None:
        console.print("[red]The active provider cannot take a key.[/red]")
        return None
    if hasattr(config, "model_copy"):
        current.config = config.model_copy(update={"api_key": key})
    else:
        config.api_key = key
    console.print(
        f"[green]Key updated for {provider} in this session.[/green] "
        "[dim](also saved for the next session)[/dim]"
    )
    return provider


def _run_model_change(agent: Any, requested: str | None = None) -> str | None:
    """Change the model while keeping the provider and transcript."""

    from unboundcode.session_models import (
        apply_model,
        current_choice,
        persist_choice,
        persist_session_choice,
    )

    provider, model = current_choice(agent)
    if not provider:
        console.print("[red]No provider is active; run /provider first.[/red]")
        return None
    picked = (requested or "").strip() or _pick_model_for(provider, model)
    if not picked:
        console.print("[dim]Model unchanged.[/dim]")
        return None
    try:
        model = apply_model(agent, picked, provider=provider)
    except Exception as error:  # noqa: BLE001 - show the failure, keep chatting
        console.print(f"[red]Could not change model: {error}[/red]")
        return None
    persist_choice(provider, model)
    # A different model clears the effort; the session keeps the new model and
    # the model default, not the level chosen for the old one.
    persist_session_choice(agent)
    console.print(
        f"[green]Model: {model}[/green] "
        f"[dim](auto-routing paused so this pick sticks)[/dim]"
    )
    return model


def _handle_effort_command(text: str, agent: Any) -> None:
    """Show or change the reasoning effort for the current terminal model."""

    from unboundcode.reasoning import (
        EFFORT_LADDER,
        effort_choices,
        effort_label,
        effort_levels,
        normalize_effort,
    )

    model, provider_name = _current_model(agent)
    levels = effort_levels(model, provider_name)
    if not levels:
        console.print(
            f"[yellow]Effort selection is not available for {model or 'this model'}.[/yellow]"
        )
        console.print(
            "[dim]Start with --model and an effort-capable model, "
            "then run /effort again.[/dim]"
        )
        return

    choices = effort_choices(model, provider_name)
    current = normalize_effort(
        getattr(getattr(agent, "provider", None), "reasoning_effort", "") or ""
    )
    if current not in levels:
        current = ""
    args = text.split()[1:]
    if not args:
        table = Table(title=f"Reasoning effort: {model}")
        table.add_column("#", style="dim")
        table.add_column("Effort")
        table.add_column("Effect", style="dim")
        table.add_column("", style="green")
        for index, (level, label) in enumerate(choices, 1):
            table.add_row(
                str(index),
                label,
                "no effort parameter is sent"
                if level == ""
                else "more reasoning tokens",
                "(current)" if level == current else "",
            )
        from unboundcode.terminal_menu import MenuItem, pick

        picked = pick(
            console,
            f"Reasoning effort for {model}",
            [
                MenuItem(
                    value,
                    label,
                    "current"
                    if value == current
                    else (
                        "no effort parameter"
                        if value == ""
                        else "more reasoning tokens"
                    ),
                )
                for value, label in choices
            ],
            default=current,
        )
        if picked is None:
            return
        level = picked
    else:
        level = normalize_effort(args[0])
        if level is None:
            options = ", ".join(("default", *EFFORT_LADDER))
            console.print(f"[yellow]Effort must be one of: {options}.[/yellow]")
            return
        if level and level not in levels:
            available = ", ".join(levels)
            console.print(
                f"[yellow]Effort '{level}' is not available for {model}. "
                f"Available: {available}.[/yellow]"
            )
            return
    _set_agent_effort(agent, level)
    if level and hasattr(agent, "auto_route_model"):
        # A routed model may not accept this level, and a silent fallback to
        # the model default would drop the pick. Pause routing, as /model does.
        agent.auto_route_model = False
    from unboundcode.session_models import persist_choice, persist_session_choice

    # The effort belongs to this session, and it is the default for the next
    # new session until the model or provider changes.
    on_session = persist_session_choice(agent, effort=level)
    persist_choice(provider_name, model, level)
    console.print(
        f"[green]Reasoning effort for {model}: {effort_label(level)}.[/green]"
        + (" [dim]Saved with this session.[/dim]" if on_session else "")
        + (
            " [dim](auto-routing paused so this pick sticks)[/dim]"
            if level
            else ""
        )
    )


def parse_compaction_command(text: str) -> tuple[str, str | None]:
    """Parse ``/compaction [focus|status|auto on|off|NN%]``.

    ``status`` and ``auto`` are reserved first words; any other text is a
    summarizer focus.
    """

    body = text.strip()[len("/compaction") :].strip()
    if not body:
        return "compact", None
    first, _, rest = body.partition(" ")
    word = first.strip().lower()
    rest = rest.strip()
    if word == "status" and not rest:
        return "status", None
    if word == "auto":
        value = rest.lower()
        if value == "on":
            return "auto_on", None
        if value == "off":
            return "auto_off", None
        if value.endswith("%") and value[:-1].isdigit():
            percent = int(value[:-1])
            if 1 <= percent <= 100:
                return "auto_pct", str(percent)
        return "auto_invalid", rest or None
    return "compact", body


def _persist_workspace_state(agent: Any, isolated: bool) -> None:
    """Save the isolated switch on the session (restored on resume)."""
    persist_workspace_isolated(agent, isolated)


def _worktree_notice(
    console: Console, agent: Any, markup: str, *, spin: bool = False
) -> None:
    """Transient command feedback: ephemeral frame notice when framed.

    ``spin`` animates a small spinner in front of the text. Use it for a
    command that does real work (clone, merge-back, compaction) so the frame
    never looks frozen. A final notice (or the next notice) stops it.

    Worktree toggle/merge/resolve confirmations and the compaction progress
    line are not chat messages —
    under the frame they render as notice rows above the prompt box and
    clear on the next keypress, instead of becoming permanent transcript
    lines that resurface later. Without a frame they print normally.
    Conflict/proposal panels deliberately do NOT use this (permanent).
    """
    from rich.text import Text

    frame = None
    try:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
    except Exception:  # noqa: BLE001 - notice is best-effort
        frame = None
    if frame is not None and frame.active:
        # Render markup to styled rows via the frame's own renderer.
        try:
            rows = frame._render_rows(
                Text.from_markup(markup), max(20, console.width - 1)
            )
            if spin:
                frame.start_notice_spin(rows)
            else:
                frame.set_notice(rows)
            return
        except Exception:  # noqa: BLE001 - fall through to print
            pass
    console.print(markup)


def _clear_frame_notice() -> None:
    """Drop the transient notice (and its spinner) above the prompt."""

    try:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
    except Exception:  # noqa: BLE001 - notices are best-effort
        return
    if frame is not None:
        frame.stop_notice_spin()
        frame.clear_notice()


async def _handle_worktree_command(
    user_input: str,
    agent: Any,
    console: Console,
) -> None:
    """Run one ``/worktree`` command (plan §6.4).

    Bare ``/worktree`` (or ``toggle``) flips isolated ↔ shared; ``on`` /
    ``off`` set explicitly. The state persists on the session, so a
    resumed session comes back in the mode it was left in. ``status``
    shows state, ``merge`` attempts merge-back now, ``abort`` discards.
    """

    executor = getattr(agent, "tool_executor", None)
    if executor is None:
        console.print("[red]No tool executor on this session.[/red]")
        return
    parts = user_input.strip().split()
    isolated = workspace_isolated_enabled(agent)
    # Bare /worktree toggles; explicit toggle word does the same.
    if len(parts) == 1 or (len(parts) > 1 and parts[1].lower() == "toggle"):
        action = "off" if isolated else "on"
    else:
        action = parts[1].lower()
    # Optional trailing session id targets an orphan workspace left by a
    # dead session (crash recovery, plan §12): /worktree merge <id>.
    target_id = parts[2] if len(parts) > 2 else None
    session_id = str(getattr(agent, "conversation_id", "") or "session")

    try:
        # A resumed session keeps its saved switch: re-enter the hidden
        # workspace before status/off/merge/etc. act on it.
        if action != "on" and getattr(agent, "_workspace_restore_pending", False):
            restore = getattr(agent, "_restore_isolated_workspace", None)
            if callable(restore):
                await restore()
            elif executor.workspace is None:
                try:
                    await executor.enter_isolated_workspace(session_id)
                    agent._workspace_restore_pending = False
                except Exception as error:  # noqa: BLE001
                    agent._workspace_restore_pending = False
                    _persist_workspace_state(agent, False)
                    _worktree_notice(
                        console,
                        agent,
                        f"[yellow]Could not restore isolated workspace "
                        f"({error}); continuing in shared mode.[/yellow]",
                    )
            else:
                agent._workspace_restore_pending = False
            if executor.workspace is None and action in (
                "off",
                "merge",
                "sync",
                "resolve",
            ):
                return
        if action == "on":
            # Provisioning (clone + overlay + shared-tree transfer) can take
            # seconds on large repos. The progress notice keeps the terminal
            # visibly alive; a Rich spinner would be captured by the frame
            # as permanent ghost lines, so the notice replaces it.
            _worktree_notice(
                console,
                agent,
                "[cyan]Provisioning isolated workspace…[/cyan] "
                "[dim](clone + overlay + transfer)[/dim]",
                spin=True,
            )
            workspace = await executor.enter_isolated_workspace(session_id)
            agent._workspace_restore_pending = False
            _persist_workspace_state(agent, True)
            _worktree_notice(
                console,
                agent,
                f"[green]Isolated workspace active[/green] — same session, "
                f"same conversation; only the working directory changed. "
                f"Edits now land in a hidden clone ({workspace.branch}); "
                f"your main checkout ({workspace.main_path}) is untouched "
                f"until you run [bold]/worktree off[/bold] to merge back.",
            )
        elif action == "off":
            _worktree_notice(
                console,
                agent,
                "[cyan]Merging back into main…[/cyan] "
                "[dim](commit, diff, apply, verify)[/dim]",
                spin=True,
            )
            result = await executor.merge_back_workspace()
            _print_merge_result(console, result, agent)
            if executor.workspace is None:
                _persist_workspace_state(agent, False)
        elif action == "merge":
            _worktree_notice(
                console, agent, "[cyan]Merging workspace into main…[/cyan]", spin=True
            )
            if target_id:
                result = await executor.merge_back_workspace_by_id(target_id)
            else:
                result = await executor.merge_back_workspace()
            _print_merge_result(console, result, agent)
            if not target_id and executor.workspace is None:
                _persist_workspace_state(agent, False)
        elif action == "sync":
            _worktree_notice(
                console, agent, "[cyan]Syncing workspace with main…[/cyan]", spin=True
            )
            result = await executor.sync_workspace()
            _print_merge_result(console, result, agent)
        elif action == "resolve":
            _worktree_notice(
                console, agent, "[cyan]Applying resolutions…[/cyan]", spin=True
            )
            result = await executor.apply_workspace_resolution()
            _print_merge_result(console, result, agent)
            if executor.workspace is None:
                _persist_workspace_state(agent, False)
        elif action in ("approve-all", "reject-all"):
            decision = "approve" if action == "approve-all" else "reject"
            paths = executor.decide_all_workspace_resolutions(decision)
            if paths:
                _worktree_notice(
                    console,
                    agent,
                    f"[green]{decision} recorded for {len(paths)} file(s).[/green] "
                    "Run /worktree resolve to apply.",
                )
            else:
                _worktree_notice(console, agent, "[yellow]No conflicts to decide.[/yellow]")
        elif action == "discard-all":
            _worktree_notice(
                console, agent, "[cyan]Discarding all workspace changes…[/cyan]", spin=True
            )
            discarded = await executor.discard_all_workspace_changes()
            if discarded:
                _worktree_notice(
                    console,
                    agent,
                    f"[yellow]Discarded {len(discarded)} changed file(s); "
                    "workspace reset to its base snapshot. Still isolated — "
                    "main was not touched.[/yellow]",
                )
            else:
                _worktree_notice(
                    console,
                    agent,
                    "[yellow]Workspace already matched its base; nothing to discard.[/yellow]",
                )
        elif action == "diff":
            if not target_id:
                console.print("[yellow]Usage: /worktree diff <path>[/yellow]")
            else:
                _diff_menu(console, executor, target_id, agent)
        elif action == "abort":
            _worktree_notice(
                console, agent, "[cyan]Discarding workspace…[/cyan]", spin=True
            )
            if target_id:
                await executor.abort_workspace_by_id(target_id)
            else:
                await executor.abort_workspace()
            if target_id:
                _worktree_notice(
                    console,
                    agent,
                    f"[yellow]Workspace {target_id} discarded.[/yellow]",
                )
            else:
                _persist_workspace_state(agent, False)
                _worktree_notice(
                    console,
                    agent,
                    "[yellow]Isolated workspace discarded; "
                    "back in the shared checkout.[/yellow]",
                )
        elif action == "status":
            status = executor.workspace_status()
            if not status.get("active"):
                console.print(
                    f"Mode: {status.get('mode')} (no isolated workspace active). "
                    "Run /worktree on to isolate this session."
                )
                orphans = executor.list_orphan_workspaces()
                if orphans:
                    lines = ["Orphaned workspaces (from other sessions):"]
                    for orphan in orphans:
                        changed = orphan.get("changed_files") or []
                        lines.append(
                            f"- {orphan.get('session_id')} "
                            f"[{orphan.get('state')}] main={orphan.get('main_path')} "
                            f"changed={len(changed)} file(s)"
                        )
                    lines.append(
                        "Recover with /worktree merge <session-id> "
                        "or /worktree abort <session-id>."
                    )
                    console.print(
                        Panel("\n".join(lines), title="Worktree", border_style="yellow")
                    )
            else:
                lines = [
                    f"Mode: isolated",
                    f"Branch (internal): {status.get('branch')}",
                    f"Main: {status.get('main_path')}",
                    f"State: {status.get('state')}",
                    f"Main moved since branching: "
                    f"{'yes' if status.get('main_moved') else 'no'}"
                    + (
                        f" ({status.get('main_shortstat')})"
                        if status.get("main_shortstat")
                        else ""
                    ),
                    "Changed files: "
                    + (", ".join(status.get("changed_files") or []) or "(none)"),
                    *(
                        [
                            "Main changed since branching: "
                            + ", ".join(status.get("main_changed_files") or [])
                        ]
                        if status.get("main_changed_files")
                        else []
                    ),
                    *(
                        [
                            "Submodules: "
                            + ", ".join(status.get("submodule_paths") or [])
                            + (
                                " (unprovisioned: "
                                + ", ".join(
                                    status.get("unprovisioned_submodules") or []
                                )
                                + ")"
                                if status.get("unprovisioned_submodules")
                                else ""
                            )
                        ]
                        if status.get("submodule_paths")
                        else []
                    ),
                ]
                console.print(
                    Panel("\n".join(lines), title="Worktree", border_style="blue")
                )
        else:
            console.print(
                "[yellow]Usage: /worktree on|off|status|sync|merge|resolve|"
                "diff|approve-all|reject-all|discard-all|abort[/yellow]"
            )
    except Exception as error:  # noqa: BLE001 - surface, never crash the REPL
        console.print(f"[red]{error}[/red]")
        _clear_frame_notice()
    finally:
        # A progress spinner must never outlive the command that started it.
        try:
            from unboundcode.agent.terminal_frame import get_frame

            frame = get_frame()
        except Exception:  # noqa: BLE001 - notices are best-effort
            frame = None
        if frame is not None:
            frame.stop_notice_spin()


def _diff_menu(console: Console, executor: Any, path: str, agent: Any = None) -> None:
    """Navigable diff view with approve/reject choices (plan §6.6 UX).

    TTY: arrow-key menu (View / Approve / Reject) rendered by the picker,
    which suspends the frame while it is open. View re-renders the diff
    into the chat and returns to the menu. Non-TTY: print the diff plus
    the approve-all/reject-all fallback instructions.
    """
    import sys

    raw = executor.workspace_conflict_diff(path)

    def _show() -> None:
        console.print(
            Panel(_colorize_diff(raw), title=f"Conflict diff: {path}", border_style="blue")
        )

    if not sys.stdin.isatty():
        _show()
        console.print(
            "Decide in the diff menu of an interactive terminal, or use "
            "/worktree approve-all | reject-all, then /worktree resolve."
        )
        return

    from unboundcode.terminal_menu import MenuItem, pick

    # The picker suspends the frame for its own screen. The diff is printed
    # after it returns, with the frame active, so it lands in the chat and
    # does not linger on the normal screen behind a later menu.
    guard = getattr(agent, "input_guard", None) if agent is not None else None
    if guard is not None:
        try:
            guard.suspend()
        except Exception:  # noqa: BLE001 - picker must still work unguarded
            guard = None
    decision_note = ""
    try:
        while True:
            choice = pick(
                console,
                f"{path} — choose",
                [
                    MenuItem(value="view", label="View diff"),
                    MenuItem(value="approve", label="Approve — keep session version"),
                    MenuItem(value="reject", label="Reject — keep main version"),
                ],
            )
            if choice == "view":
                _show()
                continue
            if choice in ("approve", "reject"):
                executor.decide_workspace_resolution(path, choice)
                decision_note = (
                    f"[green]{choice} recorded for {path}.[/green] "
                    "Run /worktree resolve when all files are decided."
                )
            return
    finally:
        if guard is not None:
            try:
                guard.resume()
            except Exception:  # noqa: BLE001
                pass
        if decision_note:
            _worktree_notice(console, agent, decision_note)


def _colorize_diff(text: str) -> str:
    """Rich-markup unified diff: additions green, removals red, hunks cyan.

    Lines are escaped first so file content cannot inject markup.
    """
    from rich.markup import escape

    out: list[str] = []
    for line in text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            out.append(f"[bold]{escape(line)}[/bold]")
        elif line.startswith("+"):
            out.append(f"[green]{escape(line)}[/green]")
        elif line.startswith("-"):
            out.append(f"[red]{escape(line)}[/red]")
        elif line.startswith("@@"):
            out.append(f"[cyan]{escape(line)}[/cyan]")
        elif line.startswith("##"):
            out.append(f"[bold blue]{escape(line)}[/bold blue]")
        else:
            out.append(escape(line))
    return "\n".join(out)


def _print_merge_result(console: Console, result: Any, agent: Any = None) -> None:
    """Render a merge-back outcome (plan §6.5/§6.7).

    Transient outcomes (merged / no_changes / plain refusal) go
    to the ephemeral notice; conflict and decisions-needed panels are
    proposals the user must act on, so they stay in the transcript.
    """

    # The work is over: stop the "merging…" spinner. A notice outcome
    # replaces it; a panel outcome clears it below.
    from unboundcode.agent.terminal_frame import get_frame

    frame = get_frame()
    if frame is not None:
        frame.stop_notice_spin()
    outcome = getattr(result, "outcome", "")
    message = getattr(result, "message", "") or ""
    if outcome == "merged":
        files = getattr(result, "changed_files", []) or []
        _worktree_notice(
            console,
            agent,
            f"[green]Back in shared mode — workspace merged into main "
            f"({len(files)} file(s)).[/green] Same session, unchanged "
            f"conversation; edits now land in your main checkout again. {message}",
        )
    elif outcome == "no_changes":
        _worktree_notice(
            console,
            agent,
            f"[green]Back in shared mode[/green] — no changes to merge. "
            f"Same session; edits now land in your main checkout. {message}",
        )
    elif outcome == "conflict":
        conflicts = getattr(result, "conflicts", []) or []
        lines = [
            "Session branch could not be merged automatically.",
            "Main moved since this session branched; overlapping changes in:",
        ]
        for conflict in conflicts:
            lines.append(f"- {conflict.path} ({conflict.kind})")
        lines.append(
            "Your work is preserved in the session workspace. "
            "Inspect and decide per file with /worktree diff <path> "
            "(View / Approve / Reject menu), or /worktree approve-all | "
            "reject-all for everything, then /worktree resolve. "
            "/worktree abort discards the workspace."
        )
        console.print(Panel("\n".join(lines), title="Merge conflict", border_style="red"))
        if frame is not None:
            frame.clear_notice()
    elif outcome == "refused":
        undecided = getattr(result, "changed_files", []) or []
        conflicts = getattr(result, "conflicts", []) or []
        if undecided and conflicts:
            # Undecided-resolution refusal: show the decision checklist.
            lines = [
                "Resolution not applied yet — these files still need a decision:",
            ]
            for conflict in conflicts:
                marker = (
                    "[green]approved[/green]"
                    if conflict.path not in undecided
                    else "[yellow]undecided[/yellow]"
                )
                lines.append(f"- {conflict.path} ({conflict.kind}) — {marker}")
            lines.append(
                "Decide each undecided file with /worktree diff <path> "
                "(View / Approve / Reject menu), or /worktree approve-all | "
                "reject-all for everything. "
                "Then run /worktree resolve again."
            )
            console.print(
                Panel("\n".join(lines), title="Decisions needed", border_style="yellow")
            )
            if frame is not None:
                frame.clear_notice()
        else:
            _worktree_notice(
                console, agent, f"[yellow]Merge refused.[/yellow] {message}"
            )
    else:
        _worktree_notice(console, agent, message or f"Merge outcome: {outcome}")


async def _handle_compaction_command(
    user_input: str,
    agent: Any,
    console: Console,
    *,
    classic: bool,
) -> None:
    """Run one ``/compaction`` command; compact-and-stop makes no model turn."""

    if classic:
        console.print(
            "[yellow]Context compaction is not available with --classic.[/yellow]"
        )
        return

    action, value = parse_compaction_command(user_input)
    if action == "status":
        status = agent.context_status()
        tokens = status.get("tokens", 0)
        window = status.get("window", 0)
        pct = (100.0 * tokens / window) if window else 0.0

        def num(key: str) -> str:
            value = status.get(key, 0)
            return format(value, ",") if isinstance(value, int) else str(value)

        lines = [
            f"Model: {status.get('model') or 'unknown'}"
            f" (window {num('window')} tokens, source: {status.get('window_source')})",
            f"Tokens: {num('tokens')} ({pct:.1f}% of window)",
            f"Trigger: {num('trigger')} tokens "
            f"({status.get('trigger_pct', 0):.0%})"
            f" | target {num('target')}"
            f" | hard limit {num('hard_limit')}",
            f"Auto-compaction: {'on' if status.get('auto') else 'off'}",
            f"Checkpoints: {status.get('checkpoints', 0)}"
            f" | pinned rules: {status.get('pinned_rules', 0)}",
        ]
        last = status.get("last_checkpoint")
        if last:
            before = last.get("tokens_before", 0)
            after = last.get("tokens_after", 0)
            if isinstance(before, int) and isinstance(after, int):
                detail = f"{format(before, ',')} -> {format(after, ',')} tokens"
            else:
                detail = f"{before} -> {after} tokens"
            lines.append(
                f"Last checkpoint #{last.get('n')} ({last.get('kind')}, "
                f"{last.get('trigger')}): {detail}"
            )
        console.print(Panel("\n".join(lines), title="Context", border_style="blue"))
        return
    if action in ("auto_on", "auto_off"):
        enabled = action == "auto_on"
        agent.set_compaction_auto(enabled=enabled)
        console.print(
            f"[green]Automatic compaction {'on' if enabled else 'off'} "
            "for this session.[/green]"
        )
        return
    if action == "auto_pct":
        percent = int(value or "0")
        agent.set_compaction_auto(trigger_pct=percent / 100)
        applied = percent / 100
        trigger_pct = getattr(agent, "_trigger_pct", None)
        if callable(trigger_pct):
            try:
                applied = float(trigger_pct())
            except Exception:  # noqa: BLE001 - the requested value stands
                applied = percent / 100
        if abs(applied * 100 - percent) > 0.5:
            console.print(
                f"[yellow]Compaction trigger clamped to {applied:.0%} of the "
                "effective window for this session (valid range 5%-95%).[/yellow]"
            )
        else:
            console.print(
                f"[green]Compaction trigger set to {percent}% of the effective "
                "window for this session.[/green]"
            )
        return
    if action == "auto_invalid":
        console.print("[yellow]Usage: /compaction auto on|off|NN%[/yellow]")
        return

    # The loop prints the result line and its warnings for the manual trigger,
    # so the command never duplicates them here. Summarizing takes a model
    # call; a notice row shows the work without a Live spinner, whose
    # repaints would be captured into the chat as endless lines.
    _worktree_notice(console, agent, "[cyan]Compacting context…[/cyan]", spin=True)
    try:
        await agent.compact_context(focus=value)
    finally:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
        if frame is not None and frame.active:
            frame.clear_notice()


async def _await_daemon_thread(func: Any, *args: Any, **kwargs: Any) -> Any:
    """Await a blocking prompt in a thread the CLI can abandon.

    ``asyncio.to_thread`` uses the loop's default executor, whose threads are
    joined when ``asyncio.run`` exits. A reader orphaned by Ctrl+C would keep
    that shutdown waiting while its live prompt still accepted keys. A daemon
    thread is abandoned instead; the caller stops it through its own event.
    """

    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def deliver(value: Any, error: BaseException | None = None) -> None:
        if future.done():
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value)

    def run() -> None:
        try:
            result = func(*args, **kwargs)
        except BaseException as error:  # noqa: BLE001 - forwarded to the waiter
            try:
                loop.call_soon_threadsafe(deliver, None, error)
            except RuntimeError:
                pass  # the loop closed while the prompt was winding down
        else:
            try:
                loop.call_soon_threadsafe(deliver, result)
            except RuntimeError:
                pass

    threading.Thread(
        target=run, name="unboundcode-prompt", daemon=True
    ).start()
    return await future


def _claim_open_session(agent: Any) -> None:
    """Hold this process's open lock for the chat session.

    A fresh chat starts without ``--session``, so it never passed the startup
    lock check. Claiming here keeps another terminal from deleting the active
    session while this process is still writing to it.
    """

    from unboundcode.sessions.open_lock import SessionBusy, acquire_session_open

    store = getattr(agent, "session_store", None)
    key = getattr(agent, "session_key", None)
    if store is None or key is None:
        return
    try:
        handle = acquire_session_open(store.sessions_dir, key)
    except SessionBusy as busy:
        console.print(f"[red]{busy}[/red]")
        raise typer.Exit(1) from busy
    agent._open_session_lock = handle


def _run_chat(
    message: str | None = None,
    provider_override: str | None = None,
    model_override: str | None = None,
    effort: str = "",
    headless: bool = False,
    json_output: bool = False,
    classic: bool = False,
    session_id: str | None = None,
    max_iterations: int | None = None,
    worktree: bool | None = None,
) -> None:
    """Core chat logic — used by both the default callback and the chat subcommand."""
    import json as json_lib

    try:
        llm_provider, use_provider, use_model, config = _setup_provider(
            headless=headless, provider_override=provider_override, model_override=model_override
        )
    except Exception as e:
        if json_output:
            print(json_lib.dumps({"error": str(e), "success": False}))
        else:
            console.print(f"[red]Error creating provider: {e}[/red]")
        raise typer.Exit(1)

    from unboundcode.reasoning import EFFORT_LADDER, effort_levels, normalize_effort

    requested_effort = normalize_effort(effort)
    if requested_effort is None:
        options = ", ".join(("default", *EFFORT_LADDER))
        console.print(f"[red]Effort must be one of: {options}.[/red]")
        raise typer.Exit(2)
    active_model = use_model or llm_provider.config.model
    if not effort.strip():
        # A new session starts with the model and effort the last one used.
        from unboundcode.session_models import default_effort_for

        requested_effort = default_effort_for(use_provider, active_model)
    if requested_effort:
        levels = effort_levels(active_model, use_provider)
        if not levels:
            console.print(
                f"[red]Effort selection is not available for {active_model}.[/red]"
            )
            raise typer.Exit(2)
        if requested_effort not in levels:
            available = ", ".join(levels)
            console.print(
                f"[red]Effort '{requested_effort}' is not available for "
                f"{active_model}. Available: {available}.[/red]"
            )
            raise typer.Exit(2)
    llm_provider.reasoning_effort = requested_effort or None

    if session_id:
        # One live writer per session: refuse to open a session another
        # terminal process already has open (two agents on one transcript
        # diverge their caches and interleave turns). The claim is held
        # until process exit (atexit in the lock module); /sessions
        # switches inside the chat re-claim/release as they go.
        from unboundcode.sessions.manager import SessionKey, SessionStore
        from unboundcode.sessions.open_lock import (
            SessionBusy,
            acquire_session_open,
        )

        try:
            acquire_session_open(
                SessionStore().sessions_dir, SessionKey.parse(session_id)
            )
        except SessionBusy as busy:
            console.print(f"[red]{busy}[/red]")
            raise typer.Exit(1) from busy

    if not headless:
        if session_id:
            # Resuming replaces the conversation. The window usually still holds
            # the previous run's transcript, so drop it before the banner instead
            # of leaving it one wheel-up away.
            from unboundcode.sessions.resume import clear_screen

            clear_screen(console)
        print_banner()

    # Read security/routing from config (no CLI flags needed)
    settings = get_settings()
    # C4: ask once per folder in interactive sessions; Enter means No.
    if not headless:
        try:
            import os
            from pathlib import Path

            from unboundcode.folder_trust import (
                is_folder_trusted,
                set_folder_trust,
            )

            if (
                os.environ.get("UNBOUNDCODE_TRUST_FOLDER") != "1"
                and not is_folder_trusted(Path.cwd())
            ):
                from rich.prompt import Confirm

                if Confirm.ask(
                    "Trust this folder? Loads its UNBOUNDCODE.md, skills, memory, hooks, and LSP.",
                    default=False,
                ):
                    set_folder_trust(Path.cwd(), True)
                else:
                    console.print(
                        "[dim]Folder not trusted. /trust enables docs, skills, memory, hooks, and LSP later.[/dim]"
                    )
        except Exception:  # noqa: BLE001 - trust prompt must not block startup
            pass
    security_profile = settings.security.profile
    routing_profile_str = settings.routing.profile
    queue = PromptQueue()

    # Role -> model picks made with /swarm-models. Seeded from the persisted
    # settings section and saved back when the picker exits, so picks
    # survive across sessions. The same dict objects are handed to the agent
    # (spawn_subagent pins) and to each swarm run; the picker mutates them
    # in place, so every holder sees later picks without rewiring.
    swarm_models: dict[str, Any] = {}
    swarm_disabled_roles: set[str] = set()
    swarm_auto_roles: set[str] = set()
    try:
        persisted = settings.swarm
        # Seed only roles that still exist, so a stale or hand-edited section
        # cannot round-trip unknown roles through _save_swarm_models forever.
        from unboundcode.autonomous.swarm_models import (
            AGENT_ROLES,
            DISABLEABLE_ROLES,
            load_persisted_role_models,
        )

        swarm_models.update(load_persisted_role_models(settings))
        swarm_disabled_roles.update(
            str(r)
            for r in persisted.disabled_roles or ()
            if str(r) in DISABLEABLE_ROLES
        )
        swarm_auto_roles.update(
            str(r) for r in persisted.auto_roles or () if str(r) in AGENT_ROLES
        )
    except Exception:  # noqa: BLE001 - a broken section must not block chat
        pass

    if not classic:
        from unboundcode.routing import RoutingProfile as RP
        rp = RP(routing_profile_str)
        agent = EnhancedAgentLoop(
            provider=llm_provider,
            security_profile=security_profile,
            routing_profile=rp,
            preferred_provider=use_provider,
            interactive=not headless,
            conversation_id=session_id,
            console=console,
            prompt_queue=queue,
            max_iterations=max_iterations,
            role_models=swarm_models,
        )
        if not headless:
            console.print(
                f"[dim]Security: {security_profile} | Routing: {routing_profile_str}[/dim]")
    else:
        agent = AgentLoop(
            provider=llm_provider,
            interactive=not headless,
            conversation_id=session_id,
            console=console,
            prompt_queue=queue,
            max_iterations=max_iterations,
            role_models=swarm_models,
        )
        if not headless:
            console.print("[dim]Mode: Classic[/dim]")

    _claim_open_session(agent)

    # A session keeps the model and effort it was left with. A fresh session
    # has no record, so it uses the saved defaults from provider setup.
    from unboundcode.session_models import (
        persist_choice,
        persist_session_choice,
        restore_session_choice,
    )

    restored_choice = restore_session_choice(
        agent, allow_model=not bool(model_override)
    )
    if effort.strip():
        # The command-line effort is an explicit override for this run.
        llm_provider.reasoning_effort = requested_effort or None
        if requested_effort and hasattr(agent, "auto_route_model"):
            # Routing must not swap in a model that rejects the chosen level.
            agent.auto_route_model = False
    elif restored_choice:
        # The session just resumed becomes the setup a new session starts with.
        live_model, live_provider = _current_model(agent)
        if live_model:
            persist_choice(
                live_provider,
                live_model,
                str(getattr(llm_provider, "reasoning_effort", "") or ""),
            )
    elif requested_effort and hasattr(agent, "auto_route_model"):
        # A new session inherited the last saved level. Keep the model that
        # accepts it instead of letting per-prompt routing drop the level.
        agent.auto_route_model = False
    if not headless:
        live_model, live_provider = _current_model(agent)
        live_effort = str(
            getattr(llm_provider, "reasoning_effort", "") or ""
        )
        effort_text = f" | Effort: {live_effort}" if live_effort else ""
        console.print(
            f"[dim]Provider: {live_provider} | Model: {live_model or 'default'}"
            f"{effort_text}[/dim]"
        )
        console.print(f"[dim]Working directory: {os.getcwd()}[/dim]")
    # Record the choice in use on the session itself, so a later resume keeps
    # it even when it came from the saved default rather than a command.
    persist_session_choice(agent)

    # Launch-time workspace mode (plan §6.4): --worktree forces isolated,
    # --no-worktree forces shared; otherwise a resumed session keeps the
    # mode saved on it, and a new session uses the config default. Applied
    # before the first prompt so the session starts in the right root.
    from unboundcode.sessions.manager import WORKSPACE_ISOLATED_STATE

    _resumed = getattr(agent, "conv_session", None)
    _metadata = getattr(_resumed, "metadata", None) or {}
    if worktree is not None:
        _want_isolated = worktree
    elif WORKSPACE_ISOLATED_STATE in _metadata:
        _want_isolated = bool(_metadata.get(WORKSPACE_ISOLATED_STATE))
    else:
        _want_isolated = (
            getattr(get_settings().workspace, "default_mode", "shared") == "isolated"
        )
    _executor = getattr(agent, "tool_executor", None)
    if _executor is not None:
        if _want_isolated:
            try:
                asyncio.run(
                    _executor.enter_isolated_workspace(
                        str(getattr(agent, "conversation_id", "") or session_id or "session")
                    )
                )
                agent._workspace_restore_pending = False
                if not _metadata.get(WORKSPACE_ISOLATED_STATE):
                    _persist_workspace_state(agent, True)
                if not headless:
                    console.print(
                        "[green]Isolated workspace active[/green] "
                        f"(internal branch; main: {_executor.workspace.main_path})"
                    )
            except Exception as error:  # noqa: BLE001 - fall back to shared
                agent._workspace_restore_pending = False
                _persist_workspace_state(agent, False)
                console.print(
                    f"[yellow]Could not enter isolated workspace ({error}); "
                    "continuing in shared mode.[/yellow]"
                )
        else:
            # The session's saved/forced shared mode wins over a stale
            # pending restore.
            agent._workspace_restore_pending = False

    # ``--session`` loads the stored transcript into the agent, but the turns
    # were never drawn: the terminal started empty. Show the same history
    # ``/sessions`` shows when switching, without clearing the banner.
    # The resumed window prints only its newest turns; the rest load in the
    # scroll view when the reader scrolls up.
    history_partial = False
    if session_id and not headless and not json_output:
        resumed = getattr(agent, "conv_session", None)
        history = getattr(resumed, "messages", ()) or ()
        if any(
            str(getattr(item, "role", "")) in ("user", "assistant")
            and getattr(item, "content", None)
            for item in history
        ):
            from unboundcode.sessions import resume as resume_view

            resume_view.show_resumed_session(console, resumed, clear=False)
            history_partial = resume_view.hidden_message_count(resumed) > 0

    if not headless and not json_output:
        # H4: a resumed session that had auto-approve on asks once, default No.
        ask_resume_auto_approve(agent, console)

    renderer: Any = None
    if not headless:
        # Show the model's reasoning and each command while the turn runs.
        from unboundcode.agent.terminal_events import TerminalEventRenderer

        renderer = TerminalEventRenderer(console)
        agent.set_event_handler(renderer)

    # One recall list for both input boxes: a prompt queued during a turn is
    # available with Up at the idle prompt too.
    from unboundcode.agent.prompt_history import PromptHistory

    prompt_history = PromptHistory()

    def _show_help_box(title: str, body: Any) -> None:
        """Show a help page in a box that stays until Esc, not in the chat."""

        from unboundcode.terminal_reference import show_reference

        show_reference(console, title, body)

    session: Any = None
    if not headless and not json_output and sys.stdin.isatty() and sys.stdout.isatty():
        from unboundcode.agent.queue_dock import QueueInputSession

        session = QueueInputSession(
            console=console,
            queue=queue,
            agent=agent,
            # /help, /status, and /auto-approve run immediately during a turn;
            # everything else is refused with the reason instead of queueing.
            on_command=lambda text: run_busy_command(
                text,
                agent=agent,
                console=console,
                show=session.show_help if session is not None else None,
            ),
            input_history=prompt_history,
        )
        agent.input_guard = session
        # PgUp while a turn runs opens the same history view as the prompt.
        from unboundcode.sessions.resume import history_messages

        session.history = lambda: history_messages(agent)
        session.history_partial = history_partial
        if renderer is not None:
            # The thinking animation lives in the dock's status row: one
            # repainted line instead of one scrollback line per frame. The
            # reasoning box shows the tail; clicking it prints the whole trace
            # above, where the user can scroll through all of it.
            renderer.set_status_sink(session.set_status)
            renderer.set_reasoning_sink(session.set_reasoning)

    if not headless:
        # The prompt and the busy dock show the live context gauge from the
        # same measurement `/status` reports: provider-reported prompt tokens
        # plus the estimate for messages added since the last response.
        from unboundcode.agent.context_gauge import set_context_provider
        from unboundcode.agent.model_info import set_model_info_provider

        context_status = getattr(agent, "context_status", None)
        set_context_provider(
            context_status if callable(context_status) else None
        )

        def _live_model_info() -> tuple[str, str, str]:
            model, provider_name = _current_model(agent)
            effort = str(
                getattr(getattr(agent, "provider", None), "reasoning_effort", "")
                or ""
            )
            return model, provider_name, effort

        # The prompt and the busy dock name the model and effort in use.
        set_model_info_provider(_live_model_info)

    if not headless:
        # Plan D1: attachment records whose host process died are stale by now.
        try:
            from unboundcode.messaging_attach import AttachmentStore

            AttachmentStore().prune_stale()
        except Exception:
            pass
        console.print(
            "[dim]Type 'exit' to end, '/help' for commands, "
            "PgUp to scroll back[/dim]\n"
        )

    # (swarm_models / swarm_disabled_roles / swarm_auto_roles are declared
    # above agent construction so the agent holds the same dict objects.)

    def _show_answer(response: str) -> None:
        if response:
            console.print(
                Panel(Markdown(response), title="UnboundCode", border_style="green")
            )

    async def _run_prompt(prompt: str, show: Any) -> None:
        active = session
        if active is not None:
            active.start()
        guard = active if active is not None and active.enabled else None
        task = asyncio.create_task(
            run_turns_with_queue(agent, prompt, queue, show, guard=guard)
        )
        if active is not None:
            active.begin_turn(task)
        if renderer is not None:
            # The spinner above the queue box belongs to the whole turn, so it
            # survives the gap between reasoning, tools, and the final answer.
            renderer.begin_turn()
        try:
            await task
        except asyncio.CancelledError:
            if active is None or not active.cancel_requested:
                raise
            console.print(
                "[yellow]Turn cancelled.[/yellow] "
                "[dim]Esc cancels a turn; Ctrl+C again exits.[/dim]"
            )
        finally:
            if active is not None:
                active.end_turn()
            if renderer is not None:
                await renderer.end_turn()

    async def _hold_and_drain(
        show: Any, frame_done: threading.Event | None = None
    ) -> bool:
        while session is not None and session.enabled:
            # Ctrl+C with no running turn asked to leave: do not start a
            # queued prompt on the way out. The frame's exit button asks the
            # same way, including clicks that landed mid-turn.
            if session.exit_requested or (
                frame_done is not None and frame_done.is_set()
            ):
                break
            # A prompt queued in the gap after the drain loop saw an empty
            # queue still runs now, before the session stops.
            if queue.count():
                await wait_for_queue_quiescence(session, queue)
                item = queue.pop()
                if item is not None:
                    await _run_prompt(item.text, show)
                    continue
            action = await session.wait_for_draft_hold()
            if action != "send":
                break
            draft = session.take_draft()
            if not draft.strip():
                break
            if queue.add(draft) is None:
                # The hold only opens on an empty queue; if a race filled it,
                # run the draft rather than dropping it.
                await _run_prompt(draft, show)
            continue
        exit_chat = bool(
            session is not None and session.exit_requested
        ) or (frame_done is not None and frame_done.is_set())
        if session is not None:
            session.stop()
        return exit_chat

    # After a turn raises, keep the queue but do not immediately replay it:
    # a persistent provider failure would otherwise burn every queued prompt.
    queue_paused = False

    async def run_chat_async() -> None:
        nonlocal history_partial, queue_paused
        if message:
            if not headless:
                console.print(f"[bold]You:[/bold] {message}\n")
            if session is not None:
                try:
                    await _run_prompt(message, _show_answer)
                    if await _hold_and_drain(_show_answer):
                        console.print("[dim]Goodbye![/dim]")
                        return
                except Exception as error:
                    console.print(f"[red]Error: {error}[/red]")
                    remaining = queue.count()
                    if remaining:
                        console.print(
                            f"[yellow]{remaining} prompt(s) still queued.[/yellow]"
                        )
                    session.stop()
                    queue_paused = True
            else:
                response = await agent.run(message)

                if json_output:
                    print(json_lib.dumps({"response": response, "success": True}))
                elif not headless:
                    console.print(Panel(Markdown(response),
                                  title="UnboundCode", border_style="green"))
                    console.print()
                else:
                    print(response)

        if headless and message:
            return
        if headless:
            return

        hosts: list[Any] = []
        attach_tasks: list[asyncio.Task[Any]] = []

        def _attached(host: Any) -> None:
            hosts.append(host)
            console.print(
                f"[green]Attached {host.platform.value} chat {host.chat_id} "
                f"as {host.profile}.[/green]"
            )

        async def _cancel_attaches() -> bool:
            """Cancel and await handshakes before taking the lock again."""

            nonlocal attach_tasks
            pending, attach_tasks = attach_tasks, []
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            return bool(pending)

        from unboundcode.agent.chat_prompt import read_line as read_chat_line
        from unboundcode.agent.chat_prompt import set_command_state_provider
        from unboundcode.sessions.resume import history_messages

        # The suggestion panel shows live toggle state next to the command,
        # so Enter always toggles against what the user can see.
        def _command_badge(name: str) -> str:
            badge = command_state(agent, name)
            if badge:
                return badge
            return worktree_command_state(agent, name)

        set_command_state_provider(_command_badge)

        from unboundcode.agent.terminal_frame import set_hint_provider
        from unboundcode.redaction import reveal_remaining

        def _status_badges() -> str:
            badges: list[str] = []
            if auto_approve_enabled(agent):
                badges.append("Auto-approve ON")
            remaining = reveal_remaining()
            if remaining > 0:
                badges.append(f"secrets visible {remaining}s")
            return ("  ·  " + "  ·  ".join(badges) + " ") if badges else ""

        set_hint_provider(_status_badges)

        # The always-on full-screen frame takes the terminal at the first
        # prompt and keeps it until exit. The idle prompt paints through it
        # (see chat_prompt.read_line); the busy dock swaps in as its bottom
        # block while a turn runs. The exit button terminates the chat the
        # same way Ctrl+C does.
        from unboundcode.agent.terminal_frame import ensure_frame

        frame_stop = threading.Event()

        def _frame_exit() -> None:
            frame_stop.set()

        frame = ensure_frame(
            console,
            history=lambda: history_messages(agent),
            on_exit=_frame_exit,
        )
        _ = frame

        while True:
            # An exit-button click (idle or mid-turn) ends the chat before
            # any queued prompt can start on the way out.
            if frame_stop.is_set():
                console.print("[dim]Goodbye![/dim]")
                break
            queued = None if queue_paused else queue.pop()
            if queued is not None:
                user_input = queued.text
                preview = queued.text.replace("\n", " ")[:80]
                console.print(
                    Text(f"Running queued prompt: {preview}", style="dim")
                )
            else:
                stop_reading = threading.Event()
                if frame_stop.is_set():
                    console.print("[dim]Goodbye![/dim]")
                    break
                try:
                    # Plan D1: keep the event loop free for an attachment host.
                    user_input = await _await_daemon_thread(
                        read_chat_line,
                        console,
                        stop=stop_reading,
                        history=lambda: history_messages(agent),
                        history_partial=history_partial,
                        input_history=prompt_history,
                    )
                except (KeyboardInterrupt, EOFError):
                    # The interrupt may have landed in the main thread while the
                    # reader loop kept polling; tell it to stop and close the
                    # terminal before the executor is shut down.
                    stop_reading.set()
                    console.print("\n[dim]Goodbye![/dim]")
                    break
                finally:
                    # A SIGINT that asyncio turns into CancelledError skips the
                    # except above. Stop the reader either way so its live
                    # prompt cannot outlive the chat and keep reading keys.
                    stop_reading.set()

            if not user_input.strip():
                continue

            # /<command> help and /help <command> are read-only reference
            # pages. Handle them before /compaction, /swarm, /allow, /forget,
            # and /auto-approve, which would otherwise read "help" as their
            # own argument (a focus text, a task, a path, or a toggle).
            if handle_command_help(
                user_input,
                console,
                auto_approve=auto_approve_enabled(agent),
                show=_show_help_box,
            ):
                continue

            if user_input.lower() in ("exit", "quit"):
                console.print("[dim]Goodbye![/dim]")
                break

            if user_input.lower() == "/clear":
                # A true clear: the stored transcript goes too, so a restart
                # or a session reload cannot bring the cleared context back.
                agent.reset(clear_session=True)
                # /auto-approve belongs to the session, not to the context:
                # clearing the context must not silently flip it off.
                restore_auto_approve(agent)
                if frame is not None and frame.active:
                    # Drop the framed turns too: the context is gone, so the
                    # chat area must not keep showing the old conversation.
                    frame.reset()
                console.print("[dim]Context cleared.[/dim]")
                continue

            # Session-only switch: skip permission prompts for every tool call.
            if handle_auto_approve_command(user_input, agent=agent, output=console):
                continue

            if handle_permissions_command(user_input, output=console):
                continue

            if handle_sandbox_command(
                user_input,
                output=console,
                project_path=getattr(agent, "project_path", None),
            ):
                continue

            if user_input.lower() == "/reveal-secrets" or user_input.lower().startswith(
                "/reveal-secrets "
            ):
                from unboundcode.redaction import reveal_secrets

                parts = user_input.split()
                seconds = 60
                if len(parts) > 1 and parts[1].isdigit():
                    seconds = int(parts[1])
                shown = reveal_secrets(seconds)
                console.print(
                    f"[yellow]Vendor secrets visible in model context for {shown} seconds.[/yellow] "
                    "Storage and outbound redaction stay on."
                )
                continue

            if user_input.lower() == "/trust" or user_input.lower().startswith("/trust "):
                from unboundcode.folder_trust import is_folder_trusted, set_folder_trust

                parts = user_input.split()
                want = None
                if len(parts) > 1:
                    want = parts[1].lower() in ("on", "true", "1", "yes")
                new_state = (not is_folder_trusted(Path.cwd())) if want is None else want
                set_folder_trust(Path.cwd(), new_state)
                refresh = getattr(agent, "refresh_system_prompt", None)
                if callable(refresh):
                    refresh()
                console.print(
                    f"[green]Folder trusted[/green]" if new_state else "[yellow]Folder untrusted[/yellow]"
                )
                continue

            if user_input.lower() == "/help":
                print_session_help(
                    console,
                    auto_approve=auto_approve_enabled(agent),
                    show=_show_help_box,
                )
                continue

            if user_input.lower() == "/key":
                await asyncio.to_thread(_run_key_change, agent)
                continue

            if user_input.lower() == "/provider" or user_input.lower().startswith(
                "/provider "
            ):
                requested = user_input.split(maxsplit=1)
                changed = await asyncio.to_thread(
                    _run_provider_change,
                    agent,
                    requested[1].strip() if len(requested) > 1 else None,
                )
                if changed:
                    await _report_context_after_switch(agent)
                continue

            if user_input.lower() == "/models" or user_input.lower().startswith(
                "/models "
            ):
                requested = user_input.split(maxsplit=1)
                changed = await asyncio.to_thread(
                    _run_model_change,
                    agent,
                    requested[1].strip() if len(requested) > 1 else None,
                )
                if changed:
                    await _report_context_after_switch(agent)
                continue

            if user_input.lower() == "/compaction" or user_input.lower().startswith(
                "/compaction "
            ):
                # Keep the frame active: the handler shows progress as a
                # notice row, and the compaction result must land in the
                # chat. Suspending hid the result on the normal screen.
                await _handle_compaction_command(
                    user_input, agent, console, classic=classic
                )
                continue

            if user_input.lower() == "/worktree" or user_input.lower().startswith(
                "/worktree "
            ):
                # Do not suspend the frame here. The handler prints its own
                # progress with _worktree_notice (a frame notice row) and
                # conflict/proposal panels through console.print. Suspending
                # sent both to the normal screen, which the frame hid again
                # on resume; they only reappeared when a later picker
                # suspended the frame. Keeping the frame active puts the
                # notices above the prompt and the panels in the chat.
                await _handle_worktree_command(user_input, agent, console)
                continue

            from unboundcode.cli_paths import is_paths_command

            if is_paths_command(user_input):
                from unboundcode.cli_paths import handle_paths_command

                if handle_paths_command(user_input, agent, console):
                    continue

            from unboundcode.cli_domains import is_domains_command

            if is_domains_command(user_input):
                from unboundcode.cli_domains import handle_domains_command

                if handle_domains_command(user_input, agent, console):
                    continue

            from unboundcode.cli_memory import is_memory_models_command

            if is_memory_models_command(user_input):
                # No suspended_frame here: pickers suspend the frame
                # themselves, and keeping the frame active lets short
                # feedback render as ephemeral notices above the prompt
                # (like /worktree) instead of permanent transcript lines.
                from unboundcode.cli_memory import handle_memory_models_command

                await handle_memory_models_command(
                    user_input, agent=agent, output=console
                )
                continue

            if user_input.lower() == "/sessions":
                from unboundcode.sessions.browser import run_session_browser
                from unboundcode.sessions.resume import (
                    clear_screen,
                    hidden_message_count,
                    show_resumed_session,
                    switch_session,
                )

                current_key = getattr(agent, "session_key", None)
                if current_key:
                    current = str(current_key)
                else:
                    current_id = str(getattr(agent, "conversation_id", "") or "")
                    current = f"agent:unboundcode:{current_id}" if current_id else ""
                session_store = getattr(agent, "session_store", None)
                stop_browsing = threading.Event()
                try:
                    selected = await asyncio.to_thread(
                        run_session_browser,
                        console,
                        limit=20,
                        current_key=current,
                        store=session_store,
                        stop=stop_browsing,
                    )
                except KeyboardInterrupt:
                    # Ctrl+C in the browser closes the chat, and stopping the
                    # reader keeps the executor shutdown from hanging.
                    stop_browsing.set()
                    console.print("\n[dim]Goodbye![/dim]")
                    break
                if not selected or selected == current:
                    continue
                if _live_attachment_hosts(hosts):
                    console.print(
                        "[yellow]Detach the chat attachment first (/detach), "
                        "then switch sessions.[/yellow]"
                    )
                    continue
                from unboundcode.sessions.open_lock import SessionBusy

                try:
                    switched = switch_session(agent, selected)
                except SessionBusy as busy:
                    console.print(f"[yellow]{busy}[/yellow]")
                    continue
                if switched:
                    resumed = getattr(agent, "conv_session", None)
                    if frame is not None and frame.active:
                        # The frame is the chat: reseed its transcript from the
                        # newly selected session instead of printing a window
                        # into the captured stream. Clear the real console
                        # scrollback first: frame.reset() only drops captured
                        # lines, so without this the previous session's last
                        # turns linger above the new session and look merged
                        # into it (the stored transcripts never actually mix).
                        clear_screen(console)
                        frame.reset()
                        console.print(
                            f"[green]Switched to session {switched}.[/green]"
                        )
                        history_partial = (
                            hidden_message_count(resumed) > 0
                            if resumed is not None
                            else False
                        )
                        if session is not None:
                            session.history_partial = history_partial
                    elif resumed is not None:
                        show_resumed_session(console, resumed)
                        history_partial = hidden_message_count(resumed) > 0
                        if session is not None:
                            session.history_partial = history_partial
                    else:
                        console.print(
                            f"[green]Switched to session {switched}.[/green]"
                        )
                    ask_resume_auto_approve(agent, console)
                    restore = getattr(agent, "_restore_isolated_workspace", None)
                    if callable(restore):
                        await restore()
                else:
                    console.print(
                        f"[red]Could not open session {selected}; it may have "
                        "been deleted.[/red]"
                    )
                continue

            if user_input.lower() == "/attach" or user_input.lower().startswith(
                "/attach "
            ):
                parts = user_input.split()
                platform_name = parts[1].lower() if len(parts) > 1 else ""
                if platform_name not in ("telegram", "whatsapp"):
                    console.print(
                        "[yellow]Usage: /attach telegram|whatsapp "
                        "[--profile full|developer][/yellow]"
                    )
                    continue
                profile = "developer"
                if "--profile" in parts:
                    index = parts.index("--profile")
                    if index + 1 < len(parts):
                        profile = parts[index + 1].lower()
                if profile not in ("developer", "full"):
                    console.print("[yellow]Profile must be full or developer.[/yellow]")
                    continue
                from unboundcode.messaging import Platform, get_messenger
                from unboundcode.messaging_attach import (
                    AttachmentStore,
                    await_attachment,
                    make_attach_code,
                )

                platform = Platform(platform_name)
                messenger = get_messenger()
                adapter = messenger.adapters.get(platform)
                if adapter is None or not adapter.is_configured():
                    console.print(
                        f"[red]{platform_name.title()} is not configured.[/red] "
                        f"Run [bold]unboundcode messaging setup {platform_name}[/bold] first."
                    )
                    continue
                if messenger.get_transport(platform) == "webhook":
                    console.print(
                        f"[red]{platform_name.title()} uses webhooks, but an "
                        "attachment needs polling.[/red]\n"
                        f"Run [bold]unboundcode messaging setup {platform_name}[/bold] "
                        "to use polling, or use the web server."
                    )
                    continue
                if not (
                    hasattr(adapter, "get_updates")
                    or hasattr(adapter, "receive_notification")
                ):
                    console.print(
                        f"[red]{platform_name.title()} does not support polling "
                        "attachments.[/red]"
                    )
                    continue
                key = str(
                    getattr(agent, "session_key", "") or agent.conversation_id
                )
                # Create the code before detaching an existing host, so a
                # store error (or missing config above) cannot drop the current
                # attachment.
                try:
                    store = AttachmentStore()
                    store.prune_stale()
                    code = make_attach_code(
                        platform, profile, key, store=store
                    )
                except Exception as error:
                    console.print(
                        f"[red]Could not create an attach code: {error}[/red]"
                    )
                    continue
                await _cancel_attaches()
                for host in _live_attachment_hosts(hosts):
                    await host.detach("replaced")
                hosts.clear()
                console.print(Panel(
                    f"Send [bold]/attach {code}[/bold] from {platform_name}.\n"
                    f"Profile: {profile}. The code expires in 10 minutes.\n"
                    f"This terminal must stay open for the attachment to work.",
                    title="Attach this session",
                ))
                task = asyncio.create_task(
                    await_attachment(
                        agent,
                        platform,
                        key,
                        code,
                        store=store,
                        on_attached=_attached,
                    )
                )

                def _attach_done(completed: asyncio.Task[Any]) -> None:
                    if completed.cancelled():
                        return
                    error = completed.exception()
                    if error is not None:
                        console.print(f"[red]Attach failed: {error}[/red]")
                    elif completed.result() is None:
                        console.print(
                            "[yellow]Attach code expired; run /attach again.[/yellow]"
                        )

                task.add_done_callback(_attach_done)
                attach_tasks.append(task)
                continue

            if user_input.lower() == "/detach":
                cancelled = await _cancel_attaches()
                live = _live_attachment_hosts(hosts)
                if live:
                    console.print("[dim]Detaching active chat...[/dim]")
                    for host in live:
                        await host.detach("requested")
                    hosts.clear()
                    console.print("[green]Detached.[/green]")
                elif cancelled:
                    console.print("[dim]Attach cancelled.[/dim]")
                else:
                    console.print("[dim]No attachment is active.[/dim]")
                continue

            if user_input.lower() == "/attachments":
                from unboundcode.messaging_attach import AttachmentStore

                key = str(
                    getattr(agent, "session_key", "") or agent.conversation_id
                )
                try:
                    store = AttachmentStore()
                    store.prune_stale()
                    records = store.for_session(key)
                except Exception as error:
                    console.print(
                        f"[red]Could not read attachments: {error}[/red]"
                    )
                    continue
                if not records:
                    console.print("[dim]No attachments for this session.[/dim]")
                for record in records:
                    console.print(
                        f"{record.get('platform', '?')} "
                        f"{record.get('chat_id', '?')} "
                        f"profile={record.get('profile', '?')}"
                    )
                continue

            from unboundcode.cli_memory import handle_forget_command

            forgotten = await handle_forget_command(
                user_input,
                service=getattr(agent, "memory_service", None),
                session_id=str(
                    getattr(agent, "conversation_id", "") or "cli"
                ),
            )
            if forgotten:
                continue

            if user_input.lower() == "/effort" or user_input.lower().startswith(
                "/effort "
            ):
                _handle_effort_command(user_input, agent)
                continue

            if user_input.lower() in ("/status", "/session") and not classic:
                import json as json_mod
                summary = agent.get_session_summary()
                console.print(Panel(
                    json_mod.dumps(summary, indent=2, default=str),
                    title="Session Status",
                    border_style="blue",
                ))
                continue

            if user_input.lower() == "/swarm-models":
                from unboundcode.autonomous.swarm_picker import run_model_picker

                await asyncio.to_thread(
                    run_model_picker,
                    console,
                    swarm_models,
                    swarm_disabled_roles,
                    swarm_auto_roles,
                )
                _save_swarm_models(
                    swarm_models, swarm_disabled_roles, swarm_auto_roles
                )
                continue

            if user_input.lower() == "/swarm" or user_input.lower().startswith(
                "/swarm "
            ):
                task_text = user_input[7:].strip()
                if not task_text:
                    console.print("[yellow]Usage: /swarm <task>[/yellow]")
                    continue
                from unboundcode.autonomous.swarm import SwarmOrchestrator

                try:
                    # Isolated parent session (plan §8): base the swarm on
                    # the session workspace so task merges land in the
                    # session branch, not directly in the user's checkout.
                    _swarm_root = getattr(
                        getattr(agent, "tool_executor", None), "working", None
                    )
                    orchestrator = SwarmOrchestrator(
                        project_path=_swarm_root or Path.cwd(),
                        role_models=swarm_models,
                        disabled_roles=swarm_disabled_roles,
                        auto_roles=swarm_auto_roles,
                        default_effort=getattr(agent.provider, "reasoning_effort", "") or "",
                        # Isolated sessions: keep workers on the canonical main
                        # project's memory/checkpoint namespace (plan §8).
                        canonical_project_path=getattr(
                            getattr(agent, "runtime", None),
                            "canonical_project_path",
                            None,
                        ),
                    )
                    result = await orchestrator.execute(task_text)
                except Exception as error:
                    console.print(f"[red]Swarm failed: {error}[/red]")
                    continue
                report = _swarm_report(result)
                console.print(
                    Panel(Markdown(report), title="Swarm", border_style="cyan")
                )
                recorder = getattr(agent, "record_command_turn", None)
                if callable(recorder):
                    try:
                        await recorder(
                            f"/swarm {task_text}",
                            report,
                            force_extract=result.merge_state == "clean",
                            source_paths=list(result.files_modified),
                        )
                    except Exception:
                        pass
                continue

            console.print()
            queue_paused = False
            if session is not None:
                try:
                    await _run_prompt(user_input, _show_answer)
                    if await _hold_and_drain(_show_answer, frame_stop):
                        console.print("[dim]Goodbye![/dim]")
                        break
                except Exception as e:
                    console.print(f"[red]Error: {e}[/red]")
                    remaining = queue.count()
                    if remaining:
                        console.print(
                            f"[yellow]{remaining} prompt(s) still queued.[/yellow]"
                        )
                    session.stop()
                    queue_paused = True
            else:
                try:
                    response = await agent.run(user_input)
                    if response:
                        console.print(Panel(Markdown(response),
                                      title="UnboundCode", border_style="green"))
                except Exception as e:
                    console.print(f"[red]Error: {e}[/red]")
            console.print()

        await _cancel_attaches()
        for host in hosts:
            try:
                await host.detach("exit")
            except Exception:
                pass

    try:
        asyncio.run(run_chat_async())
    except KeyboardInterrupt:
        # A signal that arrives while a turn is running (POSIX keeps ISIG) must
        # still leave the terminal clean and print one goodbye line.
        console.print("\n[dim]Goodbye![/dim]")
    finally:
        from unboundcode.agent.terminal_frame import close_frame

        close_frame()
        if session is not None:
            session.stop()
        close = getattr(agent, "close", None)
        if callable(close):
            close()


@app.command("trust")
def trust_command(
    path: str = typer.Argument(".", help="Folder to trust or untrust"),
    off: bool = typer.Option(False, "--off", help="Remove trust from the folder"),
) -> None:
    """Trust a folder for project docs, skills, memory, hooks, and LSP."""
    from pathlib import Path

    from unboundcode.folder_trust import set_folder_trust

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        console.print(f"[red]Not a folder:[/red] {root}")
        raise typer.Exit(1)
    if off:
        set_folder_trust(root, False)
        console.print(f"[yellow]Trust removed[/yellow] for {root}")
    else:
        set_folder_trust(root, True)
        console.print(f"[green]Folder trusted[/green] for {root}")


@app.command()
def chat(
    message: str = typer.Argument(None, help="Message to send"),
    provider: str = typer.Option(
        None, "--provider", "-p", help="Override LLM provider"),
    model: str = typer.Option(None, "--model", "-m", help="Override model"),
    effort: str = typer.Option(
        "", "--effort", "-e", help="Reasoning effort level (model-dependent)"),
    headless: bool = typer.Option(
        False, "--headless", "-H", help="Non-interactive mode (for CI/CD)"),
    json_output: bool = typer.Option(
        False, "--json", "-j", help="JSON output"),
        classic: bool = typer.Option(
        False, "--classic", help="Use classic agent (no v2 modules)"
    ),
    session: str = typer.Option(
        "", "--session", help="Resume this session id"
    ),
    max_iterations: int = typer.Option(
        0, "--max-iterations", "-i",
        help="Cap tool-use iterations per request (default: unlimited; "
             "0 = unlimited)"),
    worktree: bool | None = typer.Option(
        None, "--worktree/--no-worktree",
        help="Run this session in a hidden isolated workspace (internal "
             "branch) instead of the shared checkout; default from config"),
) -> None:
    """Chat with UnboundCode; -H runs a single task without prompting.

    Examples:
        unboundcode chat                      # Interactive
        unboundcode chat "what is 2+2"        # Start with that task
        unboundcode chat --session abc123     # Resume a session
        unboundcode chat "fix bug" -H         # One-shot / CI
    """
    if max_iterations < 0:
        console.print("[red]--max-iterations must be 0 (unlimited) or positive.[/red]")
        raise typer.Exit(2)
    _run_chat(
        message=message,
        provider_override=provider,
        model_override=model,
        effort=effort,
        headless=headless,
        json_output=json_output,
        classic=classic,
        session_id=session or None,
        max_iterations=max_iterations or None,
        worktree=worktree,
    )


def _open_selected_session(
    rows: list[dict[str, Any]], selected: str | None
) -> None:
    """Open the browser's pick in this process, as ``/sessions`` does."""

    chosen = next((row for row in rows if str(row["key"]) == selected), None)
    if chosen is None:
        return
    # chat --session resolves under the chat agent id, so only those sessions
    # can be opened. Enter starts the chat here, with the stored transcript
    # drawn, instead of printing a command to paste.
    if chosen.get("agent_id") == "unboundcode":
        _run_chat(session_id=str(chosen["session_id"]))
    else:
        console.print(
            f"[yellow]Session {chosen['session_id']} belongs to "
            f"agent {chosen.get('agent_id')}; open it from that agent.[/yellow]"
        )


@app.command()
def sessions(
    limit: int = typer.Option(20, "--limit", help="Maximum sessions"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Browse saved sessions grouped by project; Enter opens the session."""

    import json as json_mod

    from unboundcode.sessions.browser import (
        collect_rows,
        print_session_table,
        run_session_browser,
    )

    rows = collect_rows(max(1, limit))
    if json_output:
        print(json_mod.dumps(rows, indent=2, default=str))
        return
    # A terminal gets the same arrow-key browser as /sessions; pipes keep the
    # plain table so scripts and logs are unchanged.
    if sys.stdin.isatty() and sys.stdout.isatty():
        selected = run_session_browser(console, limit=max(1, limit))
        _open_selected_session(rows, selected)
        return
    print_session_table(console, rows)


def _parse_byte_size(value: str) -> int:
    """Parse a byte size: ``1048576``, ``512KB``, ``2MB``, ``1.5MiB``.

    KB/MB/GB are binary (1024-based), matching every other limit in the
    codebase. Raises ``typer.BadParameter`` on malformed input.
    """
    import re

    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGT]?I?B?)?", value.strip(), re.I)
    if not match:
        raise typer.BadParameter(
            f"Invalid size {value!r}. Use bytes (1048576) or a suffix "
            "(512KB, 2MB, 1.5MiB)."
        )
    number = float(match.group(1))
    suffix = (match.group(2) or "").upper()
    if suffix in ("", "B"):
        multiplier = 1
    elif suffix.startswith("K"):
        multiplier = 1024
    elif suffix.startswith("M"):
        multiplier = 1024**2
    elif suffix.startswith("G"):
        multiplier = 1024**3
    elif suffix.startswith("T"):
        multiplier = 1024**4
    else:  # pragma: no cover - regex restricts the suffix alphabet
        raise typer.BadParameter(f"Invalid size suffix in {value!r}.")
    return int(number * multiplier)


def _format_bytes(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n} bytes ({n / (1024 * 1024):.2f} MiB)"
    if n >= 1024:
        return f"{n} bytes ({n / 1024:.2f} KiB)"
    return f"{n} bytes"


@app.command()
def config(
    set_provider: str = typer.Option(
        None, "--set-provider", help="Set the default provider"),
    show: bool = typer.Option(
        False, "--show", help="Show current configuration"),
    show_limits: bool = typer.Option(
        False, "--show-limits",
        help="Show the configured tool output limits"),
    set_max_result_bytes: str = typer.Option(
        None, "--set-max-result-bytes",
        help="Per-result output cap, e.g. 512KB, 2MB, or raw bytes"),
    set_max_turn_output_bytes: str = typer.Option(
        None, "--set-max-turn-output-bytes",
        help="Per-turn tool output budget, e.g. 1MB or raw bytes"),
    set_max_turn_hard_bytes: str = typer.Option(
        None, "--set-max-turn-hard-bytes",
        help=(
            "Hard maximum for the per-turn budget "
            f"(max {_tool_limits.MAX_TURN_OUTPUT_BYTES_CEILING // (1024 * 1024)}MiB), "
            "e.g. 2MB"
        ),
    ),
) -> None:
    """Manage UnboundCode configuration."""
    settings = get_settings()

    if show:
        console.print(Panel(
            f"**Default Provider:** {settings.default_provider}\n"
            f"**Config Directory:** {settings.config_dir}\n"
            f"**Configured Providers:** {list(settings.providers.keys()) or 'None'}",
            title="Configuration",
        ))
        return

    if set_provider:
        settings.default_provider = set_provider
        save_config(settings)
        console.print(
            f"[green]Default provider set to: {set_provider}[/green]")
        return

    limit_updates: dict[str, int] = {}
    if set_max_result_bytes is not None:
        limit_updates["max_result_bytes"] = _parse_byte_size(set_max_result_bytes)
    if set_max_turn_output_bytes is not None:
        limit_updates["max_turn_output_bytes"] = _parse_byte_size(
            set_max_turn_output_bytes
        )
    if set_max_turn_hard_bytes is not None:
        limit_updates["max_turn_output_bytes_hard"] = _parse_byte_size(
            set_max_turn_hard_bytes
        )

    if limit_updates or show_limits:
        from unboundcode.tools import limits as _limits

        tools_cfg = settings.tools
        proposed = {
            "max_result_bytes": tools_cfg.max_result_bytes,
            "max_turn_output_bytes": tools_cfg.max_turn_output_bytes,
            "max_turn_output_bytes_hard": tools_cfg.max_turn_output_bytes_hard,
        }
        proposed.update(limit_updates)

        # Validate the *requested* combination before clamping: silently
        # clamping a user's explicit value would hide a mistake.
        ceiling = _limits.MAX_TURN_OUTPUT_BYTES_CEILING
        if proposed["max_turn_output_bytes_hard"] > ceiling:
            raise typer.BadParameter(
                f"--set-max-turn-hard-bytes must be <= {_format_bytes(ceiling)} "
                f"(absolute safety ceiling); got "
                f"{_format_bytes(proposed['max_turn_output_bytes_hard'])}."
            )
        if proposed["max_turn_output_bytes"] > proposed["max_turn_output_bytes_hard"]:
            raise typer.BadParameter(
                "Per-turn budget must be <= the hard maximum. "
                f"Got turn={_format_bytes(proposed['max_turn_output_bytes'])}, "
                f"hard={_format_bytes(proposed['max_turn_output_bytes_hard'])}. "
                "Raise --set-max-turn-hard-bytes or lower the turn budget."
            )
        if proposed["max_result_bytes"] > proposed["max_turn_output_bytes"]:
            raise typer.BadParameter(
                "Per-result cap must be <= the per-turn budget. "
                f"Got result={_format_bytes(proposed['max_result_bytes'])}, "
                f"turn={_format_bytes(proposed['max_turn_output_bytes'])}. "
                "Raise --set-max-turn-output-bytes or lower the result cap."
            )
        for name, value in limit_updates.items():
            if value < 1:
                raise typer.BadParameter(f"{name} must be at least 1 byte.")

        if limit_updates:
            for name, value in limit_updates.items():
                setattr(tools_cfg, name, value)
            save_config(settings)
            for name, value in limit_updates.items():
                console.print(
                    f"[green]{name} set to {_format_bytes(value)}[/green]"
                )
            console.print(
                "[dim]Takes effect on the next session.[/dim]"
            )

        if show_limits:
            resolved = _limits.resolve_limits(
                tools_cfg.max_result_bytes,
                tools_cfg.max_turn_output_bytes,
                tools_cfg.max_turn_output_bytes_hard,
            )
            console.print(Panel(
                f"**Per-result cap:** {_format_bytes(resolved[0])}\n"
                f"**Per-turn budget:** {_format_bytes(resolved[1])}\n"
                f"**Per-turn hard maximum:** {_format_bytes(resolved[2])}\n"
                f"**Absolute ceiling:** {_format_bytes(ceiling)}",
                title="Tool Output Limits",
            ))
        return

    # Interactive config
    console.print(
        "[yellow]Interactive configuration not yet implemented.[/yellow]")
    console.print(
        "Use environment variables or edit ~/.unboundcode/config.yaml directly.")


@app.command()
def tools(
    status: bool = typer.Option(False, "--status", help="Show tool runtime status"),
) -> None:
    """Inspect the Python tool runtime and its limits."""
    import json as json_mod

    from unboundcode.tools import limits

    settings = get_settings()
    resolved = limits.resolve_limits(
        settings.tools.max_result_bytes,
        settings.tools.max_turn_output_bytes,
        settings.tools.max_turn_output_bytes_hard,
    )
    info = {
        "runtime": "python",
        "max_result_bytes": resolved[0],
        "max_turn_output_bytes": resolved[1],
        "max_turn_output_bytes_hard": resolved[2],
        "shell_timeout_default": settings.tools.shell_timeout_default,
        "limits": {
            "read_bytes": limits.READ_BYTES,
            "read_lines": limits.READ_LINES,
            "grep_matches": limits.GREP_MATCHES,
            "glob_results": limits.GLOB_RESULTS,
            "shell_output_bytes": limits.SHELL_COMBINED,
        },
    }
    console.print(Panel(json_mod.dumps(info, indent=2), title="Tool Runtime"))
    if not status:
        console.print(
            "[green]Python tool runtime (read/grep/glob/write/edit/shell)[/green]"
        )


@app.command()
def init(
    path: Path = typer.Argument(Path("."), help="Directory to initialize"),
) -> None:
    """Initialize UnboundCode in a project directory.

    Creates an UNBOUNDCODE.md file that customizes behavior per-project.
    For global setup (provider, messaging, soul), use: unboundcode setup
    """
    unboundcode_md = path / "UNBOUNDCODE.md"

    if unboundcode_md.exists():
        console.print(f"[yellow]UNBOUNDCODE.md already exists in {path}[/yellow]")
        return

    template = """# Project Configuration for UnboundCode

## Commands
- `npm run dev` - Start development server
- `npm test` - Run tests
- `npm run build` - Build for production

## Code Style
- Follow the existing code style in the project
- Use meaningful variable and function names
- Add comments for complex logic

## Architecture
- Describe your project structure here
- List important directories and their purposes

## Skills
<!-- Define reusable workflows here -->
"""

    unboundcode_md.write_text(template)
    console.print(f"[green]Created UNBOUNDCODE.md in {path}[/green]")
    console.print(
        "Edit this file to customize UnboundCode's behavior for your project.")


@app.command()
def version() -> None:
    """Show the UnboundCode version."""
    console.print(f"UnboundCode version {__version__}")


@app.command()
def login() -> None:
    """Re-run provider setup (API key only; the model stays editable)."""
    from unboundcode.onboarding import _run_provider_setup
    _run_provider_setup()


@app.command()
def setup() -> None:
    """Full guided setup — provider, messaging, soul, daemon.

    Takes you from zero to fully autonomous agent. Run this once
    after installing, or anytime to reconfigure.

    Examples:
        unboundcode setup
    """
    from unboundcode.onboarding import run_full_setup
    run_full_setup()


@app.command()
def arcane(
    task: str = typer.Argument(..., help="The task to complete autonomously"),
    max_iterations: int = typer.Option(
        50, "--max-iterations", "-i", help="Maximum iterations"),
    max_cost: float = typer.Option(
        10.0, "--max-cost", "-c", help="Maximum cost in USD"),
    feedback: list[str] = typer.Option(
        ["npm test"], "--feedback", "-f", help="Feedback commands"),
) -> None:
    """Run Arcane mode for autonomous task completion.

    Arcane mode runs the agent in a loop, using test/lint feedback
    to iterate until the task is complete or limits are reached.
    """
    from unboundcode.agent import AgentLoop, ArcaneMode
    from unboundcode.onboarding import ensure_configured, get_provider_api_key

    # Ensure configured
    config = ensure_configured()

    print_banner()
    console.print(
        "[bold cyan]Arcane Mode[/bold cyan] - Autonomous Iteration\n")

    # Load settings from config
    use_provider = config.get("default_provider", "gemini")
    provider_config = config.get("providers", {}).get(use_provider, {})
    use_model = provider_config.get("model")

    # Load API key; keep it in the provider config, never os.environ.
    api_key = get_provider_api_key(use_provider)

    # Create provider
    from unboundcode.providers.llm import Provider as LLMProvider
    llm_provider = LLMProvider(use_provider)
    if api_key:
        llm_provider.config.api_key = api_key
    if use_model:
        llm_provider.config.model = use_model

    console.print(
        f"[dim]Provider: {use_provider} | Model: {use_model or 'default'}[/dim]")

    agent = AgentLoop(provider=llm_provider, interactive=True)

    arcane_mode = ArcaneMode(
        agent_loop=agent,
        feedback_commands=feedback,
        max_iterations=max_iterations,
        max_cost=max_cost,
    )

    async def run_arcane() -> None:
        # Check for plan and invoke planner if missing
        task_file = Path.cwd() / "TASK.md"
        if not task_file.exists():
            console.print(Panel(
                "[bold yellow]No TASK.md found. Invoking Planner Agent...[/bold yellow]", title="Orchestrator"))
            from unboundcode.agent.planner import PlannerAgent
            planner = PlannerAgent(provider=llm_provider)
            # Run planner
            await planner.run(f"Create a detailed execution plan for: {task}")
            console.print("[bold green]✓ Plan created![/bold green]")

        result = await arcane_mode.run(task)

        console.print("\n" + "=" * 50)
        if result.success:
            console.print(
                "[bold green]✓ Task completed successfully![/bold green]")
        else:
            console.print(
                f"[bold red]✗ Task did not complete: {result.error}[/bold red]")

        console.print(f"Iterations: {result.iterations}")
        console.print(f"Estimated cost: ${result.total_cost:.2f}")

    try:
        asyncio.run(run_arcane())
    finally:
        agent.close()


@app.command()
def plan(
    task: str = typer.Argument(..., help="The task to plan"),
) -> None:
    """Generate a detailed execution plan (TASK.md) for a task."""
    from unboundcode.agent.planner import PlannerAgent
    from unboundcode.onboarding import ensure_configured, get_provider_api_key

    # Ensure configured
    config = ensure_configured()

    # Load settings from config
    use_provider = config.get("default_provider", "gemini")
    provider_config = config.get("providers", {}).get(use_provider, {})
    use_model = provider_config.get("model")

    # Load API key; keep it in the provider config, never os.environ.
    api_key = get_provider_api_key(use_provider)

    try:
        from unboundcode.providers.llm import Provider as LLMProvider
        llm_provider = LLMProvider(use_provider)
        if api_key:
            llm_provider.config.api_key = api_key
        if use_model:
            llm_provider.config.model = use_model
    except Exception as e:
        console.print(f"[red]Error creating provider: {e}[/red]")
        raise typer.Exit(1)

    console.print(
        Panel(f"[bold cyan]Planning Task:[/bold cyan] {task}", title="Planner Agent"))

    planner = PlannerAgent(provider=llm_provider)

    async def run_plan():
        response = await planner.run(f"Create a plan for: {task}")
        console.print(Panel(Markdown(response),
                      title="Plan Generated", border_style="green"))

    asyncio.run(run_plan())


@app.command()
def plugins(
    list_plugins: bool = typer.Option(
        False, "--list", "-l", help="List installed plugins"),
    create: str = typer.Option(
        None, "--create", "-c", help="Create a new plugin template"),
) -> None:
    """Manage UnboundCode plugins."""
    from unboundcode.plugins import PluginManager, create_plugin_template

    plugin_manager = PluginManager()

    if list_plugins:
        plugins_loaded = plugin_manager.load_all_plugins()
        if not plugins_loaded:
            console.print("[yellow]No plugins installed.[/yellow]")
            console.print(f"Plugin directory: {plugin_manager.plugins_dir}")
            return

        console.print("[bold]Installed Plugins:[/bold]\n")
        for plugin in plugins_loaded:
            console.print(
                f"  📦 [cyan]{plugin.name}[/cyan] v{plugin.manifest.version}")
            console.print(f"     {plugin.manifest.description}")
            console.print(
                f"     Tools: {len(plugin.tools)}, Hooks: {len(plugin.hooks)}")
        return

    if create:
        plugin_path = plugin_manager.plugins_dir / create
        if plugin_path.exists():
            console.print(f"[red]Plugin '{create}' already exists.[/red]")
            return

        create_plugin_template(create, plugin_path)
        console.print(
            f"[green]Created plugin template at {plugin_path}[/green]")
        return

    console.print("Use --list to see plugins or --create to create a new one.")


@app.command()
def skills(
    list_skills: bool = typer.Option(
        False, "--list", "-l", help="List available skills"),
    run_skill: str = typer.Option(
        None, "--run", "-r", help="Run a skill by name"),
    create: str = typer.Option(
        None, "--create", "-c", help="Create a new skill template"),
) -> None:
    """Manage and run UnboundCode skills."""
    from unboundcode.skills import SkillsEngine, create_skill_template

    engine = SkillsEngine()

    if list_skills:
        skill_names = engine.list_skills()
        if not skill_names:
            console.print("[yellow]No skills found.[/yellow]")
            console.print("Add skills to UNBOUNDCODE.md or ~/.unboundcode/skills/")
            return

        console.print("[bold]Available Skills:[/bold]\n")
        for name in skill_names:
            skill = engine.get_skill(name)
            if skill:
                console.print(f"  🔧 [cyan]{name}[/cyan]")
                console.print(f"     {skill.description}")
                console.print(f"     Steps: {len(skill.steps)}")
        return

    if create:
        skill_path = Path.home() / ".unboundcode" / "skills" / f"{create}.yaml"
        if skill_path.exists():
            console.print(f"[red]Skill '{create}' already exists.[/red]")
            return

        create_skill_template(create, skill_path)
        console.print(f"[green]Created skill template at {skill_path}[/green]")
        return

    if run_skill:
        skill = engine.get_skill(run_skill)
        if not skill:
            console.print(f"[red]Skill '{run_skill}' not found.[/red]")
            return

        # Load configuration and API key
        from unboundcode.onboarding import ensure_configured, get_provider_api_key
        config = ensure_configured()
        use_provider = config.get("default_provider", "gemini")
        provider_config = config.get("providers", {}).get(use_provider, {})
        use_model = provider_config.get("model")

        # Load API key; keep it in the provider config, never os.environ.
        api_key = get_provider_api_key(use_provider)

        # Create provider
        from unboundcode.providers.llm import Provider as LLMProvider
        try:
            llm_provider = LLMProvider(use_provider)
            if api_key:
                llm_provider.config.api_key = api_key
            if use_model:
                llm_provider.config.model = use_model
        except Exception as e:
            console.print(f"[red]Error creating provider: {e}[/red]")
            return

        # Generate prompt and run with agent
        from unboundcode.agent import AgentLoop

        prompt = engine.generate_skill_prompt(skill)
        console.print(f"[dim]Running skill: {run_skill}[/dim]")
        console.print(
            f"[dim]Provider: {use_provider} | Model: {use_model or 'default'}[/dim]\n")

        agent = AgentLoop(provider=llm_provider, interactive=True)

        async def run_skill_async() -> None:
            response = await agent.run(prompt)
            console.print(
                Panel(response, title=f"Skill: {run_skill}", border_style="green"))

        try:
            asyncio.run(run_skill_async())
        finally:
            agent.close()
        return

    console.print(
        "Use --list to see skills, --run to execute one, or --create to make a new one.")


@app.command()
def mcp(
    list_servers: bool = typer.Option(
        False, "--list", "-l", help="List configured MCP servers"),
    init_config: bool = typer.Option(
        False, "--init", help="Create MCP config template"),
    confirm_name: str = typer.Option(
        "", "--confirm",
        help="Confirm an MCP server's exact command so it may start"),
    add_name: str = typer.Option(
        "", "--add",
        help="Add an MCP server to the config file. Confirm it afterwards."),
    command: str = typer.Option(
        "", "--command", help="Command to run, used with --add"),
    arg: list[str] = typer.Option(
        [], "--arg", help="Argument for --add. Repeat for each argument."),
    env: list[str] = typer.Option(
        [], "--env",
        help="KEY=VALUE for --add. Repeat for each. Write ${VAR} to read "
             "your shell variable instead of typing a secret."),
    remove_name: str = typer.Option(
        "", "--remove", help="Remove an MCP server from the config file"),
) -> None:
    """Manage MCP (Model Context Protocol) servers."""
    from unboundcode.mcp import (
        MCPClient,
        MCPServerConfig,
        add_server_entry,
        confirm_server,
        create_mcp_config_template,
        is_confirmed,
        remove_server_entry,
    )

    client = MCPClient()

    if add_name:
        env_values: dict[str, str] = {}
        for item in env:
            key, separator, value = item.partition("=")
            if not separator or not key:
                console.print(f"[red]--env expects KEY=VALUE, got '{item}'.[/red]")
                raise typer.Exit(2)
            env_values[key] = value
        if not client.config_path.exists():
            console.print(
                f"[red]No MCP config at {client.config_path}. "
                "Run 'unboundcode mcp --init' first.[/red]")
            raise typer.Exit(1)
        try:
            add_server_entry(
                add_name,
                MCPServerConfig(command=command, args=list(arg), env=env_values),
                client.config_path,
            )
        except ValueError as error:
            console.print(f"[red]{error}[/red]")
            raise typer.Exit(1) from error
        console.print(
            f"[green]Added '{add_name}'. It cannot start until you confirm it: "
            f"unboundcode mcp --confirm {add_name}[/green]")
        return

    if remove_name:
        if not remove_server_entry(remove_name, client.config_path):
            console.print(f"[red]No MCP server named '{remove_name}'.[/red]")
            raise typer.Exit(1)
        console.print(f"[green]Removed '{remove_name}'.[/green]")
        return

    if confirm_name:
        server = client._load_config().get(confirm_name)
        if server is None:
            console.print(
                f"[red]No MCP server named '{confirm_name}' in {client.config_path}[/red]")
            raise typer.Exit(1)
        # Show the exact argv and env names. Values stay out of the terminal.
        console.print(f"[bold]MCP server:[/bold] {confirm_name}")
        console.print(f"  command: {server.command}")
        console.print(f"  args: {server.args}")
        console.print(f"  env keys: {sorted(server.env)}")
        if not typer.confirm("Allow this exact command to start?", default=False):
            console.print("[yellow]Not confirmed.[/yellow]")
            raise typer.Exit(1)
        confirm_server(confirm_name, server)
        console.print(
            f"[green]Confirmed '{confirm_name}'. It may start for this exact command.[/green]")
        return

    if init_config:
        if client.config_path.exists():
            console.print(
                f"[yellow]MCP config already exists at {client.config_path}[/yellow]")
            return

        client.config_path.parent.mkdir(parents=True, exist_ok=True)
        client.config_path.write_text(create_mcp_config_template())
        console.print(
            f"[green]Created MCP config at {client.config_path}[/green]")
        return

    if list_servers:
        configs = client._load_config()
        if not configs:
            console.print("[yellow]No MCP servers configured.[/yellow]")
            console.print(f"Config file: {client.config_path}")
            console.print(
                "Run 'unboundcode mcp --init' to create a config template.")
            return

        console.print("[bold]Configured MCP Servers:[/bold]\n")
        for name, config in configs.items():
            console.print(f"  🔌 [cyan]{name}[/cyan]")
            console.print(
                f"     Command: {config.command} {' '.join(config.args)}")
            if is_confirmed(name, config):
                console.print("     Status: [green]confirmed[/green]")
            else:
                console.print(
                    "     Status: [yellow]not confirmed[/yellow] "
                    f"(run: unboundcode mcp --confirm {name})")
        return

    console.print("Use --list to see servers or --init to create config.")


@app.command()
def background(
    task: str = typer.Argument(..., help="Task to run in background"),
) -> None:
    """Run a task in the background without blocking."""
    from unboundcode.agent.background import BackgroundAgentManager

    manager = BackgroundAgentManager()
    job_id = manager.start_background_task(task)
    console.print(f"[green]Started background job:[/green] {job_id}")
    console.print(f"[dim]Check status with: unboundcode jobs {job_id}[/dim]")


@app.command()
def jobs(
    job_id: str = typer.Argument(None, help="Specific job ID to check"),
) -> None:
    """List or check status of background jobs."""
    from unboundcode.agent.background import BackgroundAgentManager

    manager = BackgroundAgentManager()

    if job_id:
        job = manager.get_job_status(job_id)
        if not job:
            console.print(f"[red]Job not found: {job_id}[/red]")
            return

        console.print(f"\n[bold]Job {job.job_id}[/bold]")
        console.print(f"Task: {job.task}")
        console.print(f"Status: {job.status}")
        console.print(f"Started: {job.started_at}")
        if job.completed_at:
            console.print(f"Completed: {job.completed_at}")
        if job.result:
            console.print(f"Result:\n{job.result[:500]}...")
        if job.error:
            console.print(f"[red]Error: {job.error}[/red]")
    else:
        jobs_list = manager.list_jobs()
        if not jobs_list:
            console.print("[yellow]No background jobs found.[/yellow]")
            return

        console.print("\n[bold]Recent Background Jobs:[/bold]\n")
        for job in jobs_list:
            status_color = "green" if job.status == "completed" else "yellow" if job.status == "running" else "red"
            console.print(
                f"  [{status_color}]{job.job_id}[/{status_color}] - {job.task[:50]}... ({job.status})")


@app.command()
def web(
    port: int = typer.Option(8765, "--port", "-p",
                             help="Port to run the dashboard on"),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Don't open browser automatically"),
    host: str = typer.Option(
        "", "--host", help="Loopback host to bind to (default: service.bind)"
    ),
    print_url: bool = typer.Option(
        False, "--print-url", help="Print a fresh single-use bootstrap URL"),
    dev: bool = typer.Option(
        False,
        "--dev",
        help="Use the Next.js dev UI on localhost:3000 (proxy first)",
    ),
) -> None:
    """Launch the UnboundCode web dashboard.

    Opens a beautiful local web interface for:
    - Chat with real-time streaming
    - Memory browser and management
    - Background job monitoring
    - Settings and configuration
    """
    try:
        import uvicorn
    except ImportError:
        console.print("[red]Error: uvicorn not installed.[/red]")
        console.print("Install with: pip install unboundcode[web]")
        console.print("Or: pip install uvicorn fastapi websockets")
        raise typer.Exit(1)

    from unboundcode.config import get_settings, is_loopback_host
    from unboundcode.web.server import create_app

    host = host or get_settings().service.bind
    if not is_loopback_host(host):
        console.print(
            "[red]The dashboard only binds to loopback "
            "(127.0.0.1, ::1, or localhost).[/red]"
        )
        raise typer.Exit(2)

    url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
    url = f"http://{url_host}:{port}"
    ui_url = "http://localhost:3000" if dev else url

    console.print(Panel(
        f"[bold cyan]UnboundCode Dashboard[/bold cyan]\n\n"
        f"🌐 URL: [link={ui_url}]{ui_url}[/link]\n"
        f"📡 API: {url}/api/\n\n"
        "[dim]Press Ctrl+C to stop[/dim]",
        title="🚀 Starting Web Server",
        border_style="cyan",
    ))

    from unboundcode.web.auth import mint_bootstrap_nonce

    bootstrap_url = f"{ui_url}/api/auth/bootstrap?nonce={mint_bootstrap_nonce()}"
    if print_url:
        console.print(bootstrap_url)
        return

    if not no_browser:
        import webbrowser
        webbrowser.open(bootstrap_url)

    # Create and run the app
    web_app = create_app(dev=dev)
    uvicorn.run(web_app, host=host, port=port, log_level="warning")


# ─── Agent Daemon Commands ─────────────────────────────────────────

@agent_app.command("start")
def agent_start(
    foreground: bool = typer.Option(
        False, "--foreground", "-f", help="Run in foreground (default: background daemon)"),
) -> None:
    """Start the autonomous agent daemon.

    The daemon runs 24/7, watching for tasks from:
    - .unboundcode/tasks/*.md files
    - TASKS.md checkboxes
    - Direct submission via `unboundcode agent task`
    """
    from unboundcode.autonomous.daemon import AgentDaemon
    from unboundcode.service.supervisor import DaemonAlreadyRunning, DaemonSupervisor

    daemon = AgentDaemon(project_path=Path.cwd())
    supervisor = DaemonSupervisor(Path.cwd())

    if supervisor.status()["running"]:
        console.print("[yellow]Agent daemon is already running.[/yellow]")
        console.print(
            "[dim]Use 'unboundcode agent status' to check, 'unboundcode agent stop' to halt.[/dim]")
        raise typer.Exit(1)

    from unboundcode.service.worker_lock import current_owner

    owner = current_owner()
    if owner:
        label = str(owner.get("owner") or "another process")
        console.print(
            f"[red]WORKER_ALREADY_RUNNING:[/red] {label} owns the memory worker."
        )
        console.print(
            "[dim]Stop the other dashboard or daemon first, or keep using its worker.[/dim]"
        )
        raise typer.Exit(1)

    if foreground:
        # Show soul status in the panel
        soul_line = ""
        try:
            soul = daemon._load_soul()
            if soul:
                behaviors = soul.get("behaviors", [])
                active = sum(1 for b in behaviors if isinstance(
                    b, dict) and b.get("enabled"))
                soul_line = f"\n  🧠 Soul: {active} proactive behaviors active\n"
            else:
                soul_line = "\n  [dim]No soul — run 'unboundcode setup' to add proactive behaviors[/dim]\n"
        except Exception:
            pass

        console.print(Panel(
            "[bold cyan]Agent Daemon[/bold cyan] — Foreground Mode\n\n"
            "Watching for tasks from:\n"
            f"  📁 .unboundcode/tasks/*.md\n"
            f"  📋 TASKS.md\n"
            f"  💬 unboundcode agent task \"...\"\n"
            f"{soul_line}\n"
            "[dim]Press Ctrl+C to stop[/dim]",
            title="🤖 Autonomous Agent",
            border_style="cyan",
        ))
        # A stop request left by an earlier run must not terminate a freshly
        # started foreground daemon.
        try:
            (Path.home() / ".unboundcode" / "daemon" / "stop").unlink()
        except OSError:
            pass
        try:
            asyncio.run(daemon.run())
        except SystemExit as error:
            raise typer.Exit(int(error.code or 0)) from error
    else:
        try:
            result = supervisor.start()
        except DaemonAlreadyRunning as error:
            console.print(f"[yellow]{error}[/yellow]")
            raise typer.Exit(1) from error
        console.print(
            f"[green]Agent daemon supervisor started[/green] "
            f"(pid {result.get('supervisor_pid')})."
        )
        console.print(
            "[dim]Submit tasks:  unboundcode agent task \"fix the bug\"[/dim]")
        console.print("[dim]Check status:  unboundcode agent status[/dim]")
        console.print("[dim]View soul:     unboundcode agent soul[/dim]")
        console.print("[dim]Stop daemon:   unboundcode agent stop[/dim]")


@agent_app.command("stop")
def agent_stop() -> None:
    """Stop the autonomous agent daemon gracefully."""
    from unboundcode.service.supervisor import DaemonSupervisor

    result = DaemonSupervisor(Path.cwd()).stop()
    if result.get("stopped"):
        console.print("[green]Agent daemon stopped.[/green]")
    else:
        console.print("[yellow]Stop requested; the daemon is still exiting.[/yellow]")


@agent_app.command("status")
def agent_status() -> None:
    """Show daemon status without signalling the process."""
    from unboundcode.service.supervisor import DaemonSupervisor

    status = DaemonSupervisor(Path.cwd()).status()
    if not status.get("running") and status.get("state") in ("stopped", "failed"):
        console.print(
            f"[dim]Agent daemon is {status.get('state', 'stopped')}.[/dim]"
        )
        if status.get("last_error"):
            console.print(f"[dim]{status['last_error']}[/dim]")
        console.print("[dim]Start with: unboundcode agent start[/dim]")
        return

    table = Table(title="Agent Daemon Status")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("State", str(status.get("state", "unknown")))
    table.add_row("PID", str(status.get("pid") or "?"))
    table.add_row("Restarts", str(status.get("restarts", 0)))
    table.add_row("Project", str(status.get("project_path", "")))
    table.add_row("Log", str(status.get("log_path", "")))
    if status.get("last_error"):
        table.add_row("Last error", str(status["last_error"]))
    console.print(table)


@agent_app.command("task")
def agent_task(
    description: str = typer.Argument(..., help="Task description"),
    priority: str = typer.Option("normal", "--priority", "-p",
                                 help="Priority: critical, high, normal, low, background"),
    wait: bool = typer.Option(False, "--wait", "-w",
                              help="Wait for task completion and show result"),
) -> None:
    """Submit a task to the running agent daemon.

    Examples:
        unboundcode agent task "fix the login bug"
        unboundcode agent task "add unit tests for auth" -p high
        unboundcode agent task "update README" -p background
        unboundcode agent task "explain the codebase" -w  # wait for result
    """
    from unboundcode.autonomous.daemon import AgentDaemon, TaskPriority

    daemon = AgentDaemon(project_path=Path.cwd())

    # Map string to priority
    priority_map = {
        "critical": TaskPriority.CRITICAL,
        "high": TaskPriority.HIGH,
        "normal": TaskPriority.NORMAL,
        "low": TaskPriority.LOW,
        "background": TaskPriority.BACKGROUND,
    }
    task_priority = priority_map.get(priority, TaskPriority.NORMAL)

    task_id = daemon.submit_task(description, priority=task_priority)
    console.print(f"[green]Task submitted:[/green] {task_id}")
    console.print(f"[dim]{description}[/dim]")

    if not daemon.is_running():
        console.print("\n[yellow]Note: Agent daemon is not running.[/yellow]")
        console.print("[dim]Start it with: unboundcode agent start[/dim]")
        return

    if wait:
        import time as time_mod
        console.print("[dim]Waiting for task to complete...[/dim]")
        with console.status("[cyan]Processing...", spinner="dots"):
            while True:
                time_mod.sleep(2)
                # Reload queue to check status
                from unboundcode.autonomous.daemon import TaskQueue
                queue = TaskQueue()
                task = queue.get(task_id)
                if task and task.status.value in ("completed", "failed"):
                    break
        if task and task.status.value == "completed":
            console.print(
                f"\n[bold green]Task {task_id} completed![/bold green]")
            if task.result:
                console.print(
                    Panel(task.result, title="Result", border_style="green"))
        elif task and task.status.value == "failed":
            console.print(f"\n[bold red]Task {task_id} failed![/bold red]")
            if task.error:
                console.print(
                    Panel(task.error, title="Error", border_style="red"))


@agent_app.command("soul")
def agent_soul() -> None:
    """Show the agent's soul — its proactive behaviors and identity.

    The soul is defined in ~/.unboundcode/proactive.yaml.
    Edit that file to change what the agent does on its own.

    Examples:
        unboundcode agent soul
    """
    from unboundcode.autonomous.daemon import AgentDaemon

    daemon = AgentDaemon(project_path=Path.cwd())
    soul = daemon._load_soul()

    if not soul:
        console.print("[yellow]No soul found.[/yellow]")
        console.print(
            "[dim]Create ~/.unboundcode/proactive.yaml to give the agent purpose.[/dim]")
        return

    identity = soul.get("identity", {})
    drives = soul.get("drives", [])
    boundaries = soul.get("boundaries", [])
    behaviors = soul.get("behaviors", [])

    # Identity
    console.print(
        f"\n[bold magenta]{identity.get('name', 'UnboundCode')}[/bold magenta]")
    console.print(f"[dim]{identity.get('tagline', '')}[/dim]")
    if identity.get("personality"):
        console.print(
            f"[dim]Personality: {', '.join(identity['personality'])}[/dim]")

    # Drives
    if drives:
        console.print(f"\n[bold]Drives:[/bold]")
        for d in drives:
            console.print(f"  [cyan]→[/cyan] {d}")

    # Behaviors
    if behaviors:
        from rich.table import Table
        table = Table(title="\nProactive Behaviors", show_lines=True)
        table.add_column("Name", style="white")
        table.add_column("Interval", style="cyan")
        table.add_column("Active Hours", style="dim")
        table.add_column("Enabled", style="green")
        table.add_column("Last Run", style="dim")

        # Load proactive state
        proactive_state = daemon._load_proactive_state()

        for b in behaviors:
            if not isinstance(b, dict):
                continue
            name = b.get("name", "?")
            interval = b.get("interval", "?")
            hours = b.get("active_hours", "always")
            enabled = "Yes" if b.get("enabled", True) else "[red]No[/red]"
            last_run = proactive_state.get(name, 0)
            if last_run:
                from datetime import datetime as dt
                last_str = dt.fromtimestamp(
                    last_run).strftime("%Y-%m-%d %H:%M")
            else:
                last_str = "Never"
            hours_str = f"{hours[0]:02d}:00-{hours[1]:02d}:00" if isinstance(
                hours, list) else str(hours)
            table.add_row(name, interval, hours_str, enabled, last_str)

        console.print(table)

    # Boundaries
    if boundaries:
        console.print(f"\n[bold red]Boundaries:[/bold red]")
        for b in boundaries:
            console.print(f"  [red]✗[/red] {b}")

    console.print(f"\n[dim]Edit: ~/.unboundcode/proactive.yaml[/dim]")


@agent_app.command("result")
def agent_result(
    task_id: str = typer.Argument(
        None, help="Task ID to show result for (default: latest)"),
) -> None:
    """Show the result of a completed task.

    Examples:
        unboundcode agent result          # Show latest task result
        unboundcode agent result abc123   # Show specific task result
    """
    from unboundcode.autonomous.daemon import TaskQueue

    queue = TaskQueue()
    tasks = queue.list_tasks(limit=100)

    if not tasks:
        console.print("[dim]No tasks found.[/dim]")
        return

    if task_id:
        # Find specific task
        task = queue.get(task_id)
        if not task:
            console.print(f"[red]Task {task_id} not found.[/red]")
            return
        _show_task_detail(task)
    else:
        # Show latest completed/failed task
        for t in tasks:
            if t.status.value in ("completed", "failed"):
                _show_task_detail(t)
                return
        console.print("[dim]No completed tasks yet.[/dim]")


@agent_app.command("list")
def agent_list() -> None:
    """List all tasks in the daemon queue."""
    from unboundcode.autonomous.daemon import TaskQueue

    queue = TaskQueue()
    tasks = queue.list_tasks(limit=20)

    if not tasks:
        console.print("[dim]No tasks in queue.[/dim]")
        return

    table = Table(title="Task Queue")
    table.add_column("ID", style="cyan", width=10)
    table.add_column("Status", width=12)
    table.add_column("Priority", width=10)
    table.add_column("Description", max_width=50)
    table.add_column("Duration", width=10)

    status_colors = {
        "completed": "green",
        "failed": "red",
        "running": "yellow",
        "queued": "blue",
    }

    for t in tasks:
        status = t.status.value
        color = status_colors.get(status, "white")
        duration = ""
        if t.completed_at and t.started_at:
            duration = f"{t.completed_at - t.started_at:.1f}s"
        elif t.started_at:
            import time as time_mod
            duration = f"{time_mod.time() - t.started_at:.0f}s..."

        table.add_row(
            t.task_id,
            f"[{color}]{status}[/{color}]",
            t.priority.value,
            t.description[:50] + ("..." if len(t.description) > 50 else ""),
            duration,
        )

    console.print(table)


def _show_task_detail(task) -> None:
    """Show detailed info about a single task."""
    from datetime import datetime as dt

    status_colors = {"completed": "green", "failed": "red",
                     "running": "yellow", "queued": "blue"}
    color = status_colors.get(task.status.value, "white")

    console.print(f"\n[bold]Task:[/bold] {task.task_id}")
    console.print(
        f"[bold]Status:[/bold] [{color}]{task.status.value}[/{color}]")
    console.print(f"[bold]Priority:[/bold] {task.priority.value}")
    console.print(f"[bold]Source:[/bold] {task.source}")
    console.print(f"[bold]Description:[/bold] {task.description}")

    if task.started_at:
        console.print(
            f"[bold]Started:[/bold] {dt.fromtimestamp(task.started_at).strftime('%Y-%m-%d %H:%M:%S')}")
    if task.completed_at and task.started_at:
        console.print(
            f"[bold]Duration:[/bold] {task.completed_at - task.started_at:.1f}s")

    if task.result:
        console.print()
        console.print(Panel(task.result, title="Result",
                      border_style="green", expand=False))
    if task.error:
        console.print()
        console.print(Panel(task.error, title="Error",
                      border_style="red", expand=False))


# ─── Usage Commands ─────────────────────────────────────────────

@usage_app.callback(invoke_without_command=True)
def usage_default(ctx: typer.Context) -> None:
    """Show today's usage summary (default when no subcommand given)."""
    if ctx.invoked_subcommand is None:
        usage_show(period="today")


@usage_app.command("show")
def usage_show(
    period: str = typer.Option("today", "--period", "-p",
                               help="Time period: today|yesterday|week|month|all"),
) -> None:
    """Show usage summary for a time period.

    Examples:
        unboundcode usage                    # Today's usage
        unboundcode usage show -p week       # This week
        unboundcode usage show -p month      # This month
        unboundcode usage show -p all        # All time
    """
    from unboundcode.usage import get_usage_tracker

    tracker = get_usage_tracker()
    summary = tracker.get_summary(period=period)

    # Budget check
    budget_status = tracker.check_budget()

    console.print()
    console.print(Panel(
        f"[bold]Token Usage — {period.upper()}[/bold]",
        border_style="cyan",
    ))

    # Main stats
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Requests", f"{summary.total_requests:,}")
    table.add_row("Prompt tokens", f"{summary.total_prompt_tokens:,}")
    table.add_row("Completion tokens", f"{summary.total_completion_tokens:,}")
    table.add_row("Total tokens", f"[cyan]{summary.total_tokens:,}[/cyan]")
    table.add_row(
        "Total cost", f"[{'green' if summary.total_cost_usd < 1 else 'yellow'}]${summary.total_cost_usd:.6f}[/]")
    table.add_row("Avg tokens/req", f"{summary.avg_tokens_per_request:,.0f}")
    table.add_row("Avg cost/req", f"${summary.avg_cost_per_request:.6f}")
    console.print(table)

    # Model breakdown
    if summary.models_used:
        console.print()
        model_table = Table(title="Models Used")
        model_table.add_column("Model", style="cyan")
        model_table.add_column("Requests", justify="right")
        for model, count in summary.models_used.items():
            model_table.add_row(model, str(count))
        console.print(model_table)

    # Budget status
    if budget_status.get("budget_set"):
        console.print()
        pct = budget_status["percentage"]
        color = "green" if pct < 50 else ("yellow" if pct < 80 else "red")
        bar_len = 30
        filled = int(bar_len * min(pct, 100) / 100)
        bar = f"[{color}]{'█' * filled}{'░' * (bar_len - filled)}[/{color}]"

        console.print(
            f"  Budget ({budget_status['period']}): {bar} {pct:.1f}%")
        console.print(
            f"  ${budget_status['current_spend']:.4f} / ${budget_status['limit']:.2f}  (${budget_status['remaining']:.4f} remaining)")

        if not budget_status["within_budget"]:
            console.print(
                f"  [bold red]⚠ BUDGET EXCEEDED — Action: {budget_status.get('action', 'warn')}[/bold red]")
        elif budget_status.get("soft_warning"):
            console.print(f"  [yellow]⚠ Approaching budget limit[/yellow]")


@usage_app.command("daily")
def usage_daily(
    days: int = typer.Option(7, "--days", "-d", help="Number of days to show"),
) -> None:
    """Show day-by-day usage breakdown.

    Example:
        unboundcode usage daily -d 14
    """
    from unboundcode.usage import get_usage_tracker

    tracker = get_usage_tracker()
    breakdown = tracker.get_daily_breakdown(days=days)

    table = Table(title=f"Daily Usage (last {days} days)")
    table.add_column("Date", style="cyan")
    table.add_column("Requests", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Cost", justify="right", style="green")
    table.add_column("Models")

    for day in breakdown:
        models = ", ".join(day["models"].keys()) if day["models"] else "-"
        table.add_row(
            day["date"],
            str(day["requests"]),
            f"{day['tokens']:,}",
            f"${day['cost_usd']:.6f}",
            models[:40],
        )

    console.print(table)


@usage_app.command("models")
def usage_models(
    period: str = typer.Option("all", "--period", "-p",
                               help="Time period: today|week|month|all"),
) -> None:
    """Show per-model usage breakdown.

    Example:
        unboundcode usage models -p week
    """
    from unboundcode.usage import get_usage_tracker

    tracker = get_usage_tracker()
    models = tracker.get_model_breakdown(period=period)

    table = Table(title=f"Model Usage ({period})")
    table.add_column("Model", style="cyan")
    table.add_column("Provider")
    table.add_column("Requests", justify="right")
    table.add_column("Prompt", justify="right")
    table.add_column("Completion", justify="right")
    table.add_column("Total", justify="right")
    table.add_column("Cost", justify="right", style="green")

    for m in models:
        table.add_row(
            m["model"],
            m["provider"],
            str(m["requests"]),
            f"{m['prompt_tokens']:,}",
            f"{m['completion_tokens']:,}",
            f"{m['total_tokens']:,}",
            f"${m['cost_usd']:.6f}",
        )

    console.print(table)


@usage_app.command("budget")
def usage_budget(
    limit: float = typer.Option(None, "--set", "-s",
                                help="Set budget limit in USD"),
    period: str = typer.Option("daily", "--period", "-p",
                               help="Budget period: daily|weekly|monthly|total"),
    action: str = typer.Option("warn", "--action", "-a",
                               help="Over-budget action: warn|downgrade|block"),
    clear: bool = typer.Option(False, "--clear", help="Remove budget"),
) -> None:
    """Manage usage budget.

    Examples:
        unboundcode usage budget --set 5.0            # $5/day budget
        unboundcode usage budget --set 20 -p weekly   # $20/week
        unboundcode usage budget --set 1 -a block     # Hard $1/day limit
        unboundcode usage budget --clear              # Remove budget
        unboundcode usage budget                      # Check budget status
    """
    from unboundcode.usage import get_usage_tracker, BudgetPeriod, BudgetAction

    tracker = get_usage_tracker()

    if clear:
        tracker.clear_budget()
        console.print("[green]Budget cleared.[/green]")
        return

    if limit is not None:
        try:
            bp = BudgetPeriod(period)
        except ValueError:
            console.print(f"[red]Invalid period: {period}[/red]")
            raise typer.Exit(1)
        try:
            ba = BudgetAction(action)
        except ValueError:
            console.print(f"[red]Invalid action: {action}[/red]")
            raise typer.Exit(1)

        tracker.set_budget(limit_usd=limit, period=bp, action=ba)
        console.print(
            f"[green]Budget set: ${limit:.2f}/{period} (action: {action})[/green]")

    # Always show current status
    status = tracker.check_budget()
    if not status.get("budget_set"):
        console.print(
            "[dim]No budget configured. Use --set to create one.[/dim]")
        return

    pct = status["percentage"]
    color = "green" if pct < 50 else ("yellow" if pct < 80 else "red")
    console.print(f"\n[bold]Budget Status ({status['period']}):[/bold]")
    console.print(f"  Limit:     ${status['limit']:.2f}")
    console.print(
        f"  Spent:     [{color}]${status['current_spend']:.6f}[/{color}]")
    console.print(f"  Remaining: ${status['remaining']:.6f}")
    console.print(f"  Used:      [{color}]{pct:.1f}%[/{color}]")


@usage_app.command("export")
def usage_export(
    output_format: str = typer.Option(
        "csv", "--format", "-f", help="Export format: csv or json"
    ),
    output: str = typer.Option(
        "", "--output", "-o", help="Write to this path instead of ~/.unboundcode"
    ),
) -> None:
    """Export all usage data to CSV or JSON."""
    from unboundcode.usage import get_usage_tracker

    tracker = get_usage_tracker()
    target = Path(output) if output else None
    chosen = output_format.lower()
    if chosen == "json":
        filepath = tracker.export_json(target)
    elif chosen == "csv":
        filepath = tracker.export_csv(target)
    else:
        raise typer.BadParameter("format must be csv or json")
    console.print(f"[green]Usage data exported to {filepath}[/green]")


# ─── Messaging Commands ─────────────────────────────────────────

def _messaging_status_text(info: dict[str, Any]) -> str:
    """Short Rich status label shared by the messaging CLI views."""

    if not info.get("configured"):
        return "[dim]Not configured[/dim]"
    transport = str(info.get("transport") or "")
    if transport == "unconfigured":
        return "[yellow]Needs setup[/yellow] (set service.public_base_url)"
    if transport:
        return f"[green]✓ Connected[/green] [dim]({transport})[/dim]"
    return "[green]✓ Connected[/green]"


@messaging_app.callback(invoke_without_command=True)
def messaging_default(ctx: typer.Context) -> None:
    """Show messaging integration status."""
    if ctx.invoked_subcommand is not None:
        return
    from unboundcode.messaging import get_messenger

    messenger = get_messenger()
    status = messenger.get_status()

    console.print(Panel(
        "[bold]Messaging Integrations[/bold]\n\n"
        "Connect UnboundCode to Telegram & WhatsApp to:\n"
        "• Submit tasks via chat messages\n"
        "• Get notified when tasks complete\n"
        "• Check daemon status on the go",
        title="💬 Messaging",
        border_style="blue",
    ))

    table = Table(show_header=True)
    table.add_column("Platform", style="cyan")
    table.add_column("Status")
    table.add_column("Chats", justify="right")
    table.add_column("Setup Command", style="dim")

    platforms = status.get("platforms", {})
    for name, info in platforms.items():
        chats = info.get("registered_chats", 0)
        table.add_row(
            name.title(),
            _messaging_status_text(info),
            str(chats),
            f"unboundcode messaging setup {name}",
        )

    console.print(table)
    if status.get("last_error"):
        console.print(f"[yellow]Last error:[/yellow] {status['last_error']}")
    if any(
        info.get("configured") and info.get("registered_chats", 0) == 0
        for info in platforms.values()
    ):
        console.print(
            "[dim]No paired chats. Run [bold]unboundcode messaging pair[/bold] "
            "and send [cyan]/pair <code>[/cyan] from your chat.[/dim]"
        )


@messaging_app.command("setup")
def messaging_setup(
    platform: str = typer.Argument(...,
                                   help="Platform: telegram, whatsapp, or webhook"),
) -> None:
    """Set up a messaging integration interactively."""
    from unboundcode.messaging import get_messenger, is_valid_webhook_url

    platform = platform.strip().lower()
    messenger = get_messenger()

    if platform == "telegram":
        console.print(Panel(
            "[bold]Telegram Bot Setup[/bold]\n\n"
            "1. Open Telegram and message [cyan]@BotFather[/cyan]\n"
            "2. Send [cyan]/newbot[/cyan] and follow the prompts\n"
            "3. Copy the bot token (looks like [dim]123456:ABC-DEF...[/dim])",
            title="🤖 Telegram",
            border_style="blue",
        ))
        token = typer.prompt("Bot token", hide_input=True).strip()
        if not token or ":" not in token:
            console.print(
                "[red]Invalid token format. It should contain a colon (:)[/red]")
            raise typer.Exit(1)

        # Verify before saving, so a bad token cannot replace a working setup.
        import asyncio as _asyncio

        from unboundcode.messaging import TelegramAdapter

        async def _probe_telegram() -> dict:
            tg = TelegramAdapter(bot_token=token)
            try:
                return await tg.get_me()
            finally:
                await tg.close()

        bot_info = _asyncio.run(_probe_telegram())
        if not bot_info:
            console.print(
                "[red]Could not verify bot token — "
                "configuration was not changed.[/red]"
            )
            raise typer.Exit(1)

        messenger.configure_telegram(token)
        console.print(
            f"\n[green]✓ Connected![/green] Bot: @{bot_info.get('username', '?')}")
        console.print(
            "\n[dim]Next steps:[/dim]\n"
            "  1. Run [cyan]unboundcode messaging pair[/cyan] for a pairing code\n"
            "  2. Send [cyan]/pair <code>[/cyan] to your bot on Telegram\n"
            "  3. Send /help or a message to chat, or /task <description>\n"
            "  4. Restart the daemon or dashboard if it is already running.\n"
            "[dim]Webhooks are configured from the dashboard when "
            "service.public_base_url is set.[/dim]"
        )

    elif platform == "whatsapp":
        # Choose backend
        console.print(Panel(
            "[bold]WhatsApp Setup[/bold]\n\n"
            "Choose your WhatsApp integration:\n\n"
            "  [cyan]1. Green API[/cyan] (recommended)\n"
            "     Free, scan a QR code, done in 2 minutes\n"
            "     Sign up: [cyan]https://green-api.com[/cyan]\n\n"
            "  [cyan]2. Twilio[/cyan]\n"
            "     Paid API, more complex setup\n"
            "     Sign up: [cyan]https://twilio.com[/cyan]",
            title="📱 WhatsApp",
            border_style="green",
        ))
        from unboundcode.terminal_menu import MenuItem, pick

        backend = pick(
            console,
            "Choose your WhatsApp integration",
            [
                MenuItem("green", "Green API", "free; scan a QR code"),
                MenuItem("twilio", "Twilio", "paid API"),
            ],
            default="green",
        ) or "green"

        if backend in ("green", "green_api"):
            console.print(Panel(
                "[bold]Green API Setup[/bold]\n\n"
                "1. Go to [cyan]https://green-api.com[/cyan] and sign up (free tier)\n"
                "2. Create an instance and scan the QR code with your phone\n"
                "3. Copy your Instance ID and API Token from the dashboard",
                title="📱 WhatsApp via Green API",
                border_style="green",
            ))
            instance_id = typer.prompt("Instance ID")
            api_token = typer.prompt("API Token", hide_input=True)
            owner_phone = typer.prompt(
                "Your phone number (with country code, e.g. +1234567890)",
                default="",
            )

            # Verify connection before saving, so bad credentials cannot
            # replace a working setup.
            import asyncio as _asyncio

            from unboundcode.messaging import WhatsAppGreenAPIAdapter

            async def _probe_green() -> dict:
                wa = WhatsAppGreenAPIAdapter(
                    instance_id=instance_id, api_token=api_token)
                try:
                    return await wa.get_state()
                finally:
                    await wa.close()

            state = _asyncio.run(_probe_green())
            if not state or "error" in state:
                console.print(
                    "[red]Could not verify Green API credentials — "
                    "configuration was not changed.[/red]"
                )
                raise typer.Exit(1)

            messenger.configure_whatsapp_green(
                instance_id, api_token, owner_phone)
            console.print(
                "\n[green]✓ WhatsApp (Green API) configured![/green]")

            status = state.get("stateInstance", "unknown")
            console.print(f"  Instance state: [cyan]{status}[/cyan]")
            if status == "authorized":
                console.print("  [green]✓ Phone is connected![/green]")
            else:
                console.print(
                    "  [yellow]⚠ Scan the QR code in your Green API dashboard[/yellow]")

            console.print(
                "\n[dim]Next steps:[/dim]\n"
                "  1. Make sure your phone is connected (QR scanned)\n"
                "  2. Run [cyan]unboundcode messaging pair[/cyan] for a pairing code\n"
                "  3. Send [cyan]/pair <code>[/cyan] from your WhatsApp\n"
                "  4. Start the daemon: [cyan]unboundcode agent start[/cyan]\n"
                "  5. Send a message to chat. Restart a running daemon to apply "
                "changes."
            )
        else:
            console.print(Panel(
                "[bold]WhatsApp (Twilio) Setup[/bold]\n\n"
                "1. Sign up at [cyan]https://twilio.com[/cyan]\n"
                "2. Go to Console → Messaging → WhatsApp Sandbox\n"
                "3. Get your Account SID and Auth Token from the dashboard",
                title="📱 WhatsApp (Twilio)",
                border_style="green",
            ))
            account_sid = typer.prompt("Account SID").strip()
            auth_token = typer.prompt("Auth Token", hide_input=True).strip()
            from_number = typer.prompt(
                "WhatsApp From number",
                default="whatsapp:+14155238886",
            ).strip()

            # Verify credentials before saving, so a bad token cannot replace
            # a working setup.
            import asyncio as _asyncio

            from unboundcode.messaging import WhatsAppAdapter

            async def _probe_twilio() -> dict:
                wa = WhatsAppAdapter(
                    account_sid=account_sid,
                    auth_token=auth_token,
                    from_number=from_number,
                )
                try:
                    return await wa.get_account()
                finally:
                    await wa.close()

            if not _asyncio.run(_probe_twilio()):
                console.print(
                    "[red]Could not verify Twilio credentials — "
                    "configuration was not changed.[/red]"
                )
                raise typer.Exit(1)

            messenger.configure_whatsapp(account_sid, auth_token, from_number)
            console.print("\n[green]✓ WhatsApp (Twilio) configured![/green]")
            console.print(
                "\n[dim]Next steps:[/dim]\n"
                "  1. Follow the Twilio sandbox instructions to link your phone\n"
                "  2. Set the Twilio webhook URL to your server's:\n"
                "     [cyan]/api/messaging/whatsapp/webhook[/cyan]\n"
                "  3. Run [cyan]unboundcode messaging pair[/cyan] and send "
                "[cyan]/pair <code>[/cyan] from WhatsApp\n"
                "  4. Send a message to test. Restart a running web server to apply changes."
            )

    elif platform == "webhook":
        console.print(Panel(
            "[bold]Webhook Setup[/bold]\n\n"
            "Send task completions to any webhook URL\n"
            "(Slack, Discord, custom endpoint, etc.)",
            title="🔗 Webhook",
            border_style="yellow",
        ))
        url = typer.prompt("Webhook URL").strip()
        if not is_valid_webhook_url(url):
            console.print(
                "[red]Webhook URL must be an absolute http:// or https:// URL.[/red]"
            )
            raise typer.Exit(1)
        secret = typer.prompt("Webhook secret (optional)", default="").strip()
        generated = not secret
        if generated:
            import secrets as _secrets

            secret = _secrets.token_urlsafe(32)

        messenger.configure_webhook(url, secret)
        console.print(f"\n[green]✓ Webhook configured![/green] → {url}")
        if generated:
            console.print(
                f"[yellow]Generated signing secret:[/yellow] [bold]{secret}[/bold]\n"
                "[dim]Save it now. It is stored locally and not shown again.[/dim]"
            )
        console.print(
            "[dim]Run unboundcode messaging pair and send /pair <code> from the "
            "chat; restart a running daemon or dashboard to apply changes.[/dim]"
        )

    else:
        console.print(f"[red]Unknown platform: {platform}[/red]")
        console.print("Available: telegram, whatsapp, webhook")
        raise typer.Exit(1)


@messaging_app.command("pair")
def messaging_pair() -> None:
    """Print a single-use pairing code for a new chat."""
    from unboundcode.messaging import create_pair_code

    code = create_pair_code()
    console.print(Panel(
        f"[bold]{code}[/bold]\n\n"
        "Send this code to the bot within 10 minutes:\n"
        f"  /pair {code}\n\n"
        "[dim]Single use. The first paired chat on a platform becomes its owner.[/dim]",
        title="Messaging pairing code",
        border_style="cyan",
    ))


@messaging_app.command("status")
def messaging_status() -> None:
    """Check the status of all messaging integrations."""
    from unboundcode.messaging import get_messenger

    messenger = get_messenger()
    status = messenger.get_status()

    for name, info in status.get("platforms", {}).items():
        configured = info.get("configured", False)
        chats = info.get("registered_chats", 0)
        if configured:
            transport = info.get("transport", "unknown")
            if transport == "unconfigured":
                console.print(
                    f"[yellow]![/yellow] {name.title()}: Needs setup — "
                    "webhook transport requires service.public_base_url"
                )
            else:
                console.print(
                    f"[green]✓[/green] {name.title()}: Connected "
                    f"({chats} chat{'s' if chats != 1 else ''}, {transport})"
                )
            if chats == 0:
                console.print(
                    "[dim]  No paired chats. Run 'unboundcode messaging pair'.[/dim]"
                )
        else:
            console.print(f"[dim]○[/dim] {name.title()}: Not configured")
    if status.get("last_error"):
        console.print(f"[yellow]Last error:[/yellow] {status['last_error']}")


@messaging_app.command("test")
def messaging_test(
    platform: str = typer.Argument(...,
                                   help="Platform to test: telegram, whatsapp, or webhook"),
    chat_id: str = typer.Argument(...,
                                  help="Chat ID / phone number to send test to"),
) -> None:
    """Send a test message to verify integration works."""
    import asyncio as _asyncio

    from unboundcode.messaging import Platform, get_messenger

    platform = platform.strip().lower()
    messenger = get_messenger()

    try:
        plat = Platform(platform)
    except ValueError:
        console.print(f"[red]Invalid platform: {platform}[/red]")
        raise typer.Exit(1)

    adapter = messenger.adapters.get(plat)
    if not adapter or not adapter.is_configured():
        console.print(
            f"[red]{platform} is not configured. Run: unboundcode messaging setup {platform}[/red]")
        raise typer.Exit(1)

    # Use Messenger.send so the test message passes the same redaction as
    # every other outbound message.
    success = _asyncio.run(messenger.send(
        "🤖 *UnboundCode Test*\n\nThis is a test message from "
        "UnboundCode. Your messaging integration is working!",
        plat,
        chat_id,
    ))

    if success:
        console.print(
            f"[green]✓ Test message sent to {chat_id} via {platform}![/green]")
    else:
        console.print(
            "[red]✗ Failed to send test message. Check your credentials.[/red]")
        detail = str(
            getattr(adapter, "_last_error", "")
            or getattr(adapter, "_last_api_error", "")
            or ""
        )
        if detail:
            console.print(f"[dim]{messenger._redact_secrets(detail)}[/dim]")


@messaging_app.command("remove")
def messaging_remove(
    platform: str = typer.Argument(...,
                                   help="Platform to remove: telegram, whatsapp, or webhook"),
) -> None:
    """Remove a messaging integration."""
    import asyncio as _asyncio

    from unboundcode.messaging import Platform, get_messenger

    platform = platform.strip().lower()
    messenger = get_messenger()

    try:
        plat = Platform(platform)
    except ValueError:
        console.print(f"[red]Invalid platform: {platform}[/red]")
        raise typer.Exit(1)

    adapter = messenger.remove_platform(plat)
    if adapter is not None:
        if hasattr(adapter, "close"):
            _asyncio.run(adapter.close())
        console.print(
            f"[green]✓ {platform.title()} integration removed.[/green]")
    else:
        console.print(f"[dim]{platform.title()} was not configured.[/dim]")


def _install_stop_handlers(loop: Any, stop: Any) -> None:
    """Install SIGINT/SIGTERM stop callbacks when the loop supports them.

    N43: Windows ProactorEventLoop raises NotImplementedError, which made
    `unboundcode messaging listen` exit before polling started. Ctrl+C still
    cancels the polling task and releases the lock.
    """

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError, ValueError):
            pass


def _live_attachment_hosts(hosts: list[Any]) -> list[Any]:
    """Drop hosts that already stopped and return the live ones (N44)."""

    live = [
        host
        for host in hosts
        if not getattr(
            getattr(host, "_stop", None), "is_set", lambda: False
        )()
    ]
    hosts[:] = live
    return live


@messaging_app.command("listen")
def messaging_listen() -> None:
    """Start listening for Telegram messages (long-polling, no public URL needed).

    This is the easiest way to use UnboundCode via Telegram:
      1. Create a bot with @BotFather
      2. Run: unboundcode messaging setup telegram
      3. Run: unboundcode messaging pair (send /pair <code> to the bot)
      4. Run: unboundcode messaging listen
      5. Message your bot on Telegram — it responds!

    Press Ctrl+C to stop.
    """
    import asyncio as _asyncio

    from unboundcode.messaging import Platform, TelegramAdapter, get_messenger

    messenger = get_messenger()
    tg = messenger.adapters.get(Platform.TELEGRAM)

    if not tg or not isinstance(tg, TelegramAdapter) or not tg.is_configured():
        console.print("[red]Telegram not configured.[/red]")
        console.print(
            "Run [bold]unboundcode messaging setup telegram[/bold] first.")
        raise typer.Exit(1)
    if messenger.get_transport(Platform.TELEGRAM) == "webhook":
        console.print(
            "[red]Telegram is configured for webhooks.[/red]\n"
            "Use the dashboard/web server, or run "
            "[bold]unboundcode messaging setup telegram[/bold] to return to polling."
        )
        raise typer.Exit(1)

    status = messenger.get_status()
    paired = int(
        status.get("platforms", {}).get("telegram", {}).get("registered_chats", 0)
    )

    async def _run() -> None:
        # Messenger.__init__ already installs the default chat handler with
        # persisted history (finding 2 + N10); no override is needed here.
        bot_info = await tg.get_me()
        bot_name = bot_info.get("username", "unknown")
        console.print(f"[bold green]🤖 Listening as @{bot_name}[/bold green]")
        if paired == 0:
            console.print(
                "[yellow]No paired Telegram chat yet.[/yellow] Run "
                "[bold]unboundcode messaging pair[/bold] in another terminal, "
                "then send [cyan]/pair <code>[/cyan] to the bot."
            )
        else:
            console.print(
                "[dim]AI chat enabled — send any message to talk to the LLM[/dim]")
        console.print(
            "[dim]Commands: /help /model /task /status /usage /jobs /clear[/dim]")
        console.print(
            "[dim]Press Ctrl+C to stop.[/dim]\n")

        stop = _asyncio.Event()
        loop = _asyncio.get_running_loop()
        _install_stop_handlers(loop, stop)

        await tg.start_polling(messenger, shutdown_event=stop)
        console.print("\n[dim]Stopped.[/dim]")

    try:
        _asyncio.run(_run())
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/dim]")


# ─── Scan / Discover Command ────────────────────────────────────

@app.command()
def scan() -> None:
    """Discover project capabilities, frameworks, and available commands.

    Scans your project for:
    - Languages and frameworks (package.json, pyproject.toml, etc.)
    - Available commands (Makefile, npm scripts, etc.)
    - Docker, CI/CD, tests, docs
    - Project structure and conventions

    The discovered profile is used by the autonomous agent to know
    what tools are available without being told.
    """
    from unboundcode.autonomous.discovery import SkillDiscovery

    discovery = SkillDiscovery(Path.cwd())
    profile = asyncio.run(discovery.scan())

    # Show results
    console.print(Panel(
        f"[bold]{profile.summary()}[/bold]",
        title="🔍 Project Profile",
        border_style="cyan",
    ))

    # Languages
    if profile.languages:
        table = Table(title="Languages")
        table.add_column("Language")
        table.add_column("Files", justify="right")
        lang_ext = {
            "Python": ".py", "JavaScript": ".js", "TypeScript": ".ts",
            "Rust": ".rs", "Go": ".go", "Java": ".java", "Ruby": ".rb",
        }
        for lang in profile.languages:
            ext = lang_ext.get(lang, "")
            count = profile.file_counts.get(ext, 0)
            table.add_row(lang, str(count))
        console.print(table)

    # Frameworks
    if profile.frameworks:
        table = Table(title="Frameworks & Libraries")
        table.add_column("Name", style="cyan")
        table.add_column("Version")
        table.add_column("Category")
        for fw in profile.frameworks:
            table.add_row(fw.name, fw.version or "-", fw.category)
        console.print(table)

    # Skills
    if profile.skills:
        table = Table(title="Available Commands")
        table.add_column("Name", style="green")
        table.add_column("Command")
        table.add_column("Category")
        table.add_column("Source", style="dim")
        for skill in profile.skills:
            table.add_row(skill.name, skill.command,
                          skill.category, skill.source)
        console.print(table)

    # Features
    features = []
    if profile.has_docker:
        features.append("🐳 Docker")
    if profile.has_ci:
        features.append("⚡ CI/CD")
    if profile.has_tests:
        features.append("🧪 Tests")
    if profile.has_docs:
        features.append("📖 Docs")
    if profile.has_monorepo:
        features.append("📦 Monorepo")
    if features:
        console.print(f"\n[bold]Features:[/bold] {' | '.join(features)}")


if __name__ == "__main__":
    app()

"""In-session slash commands for path allow/deny rules.

Commands (typed at the interactive prompt only — never CLI flags, never
model output):

    /allow <path> [--global|--project]    Allow a directory root.
    /unallow <path> [--global|--project]  Remove an allow entry.
    /deny <glob> [--global|--project]     Deny a path or glob.
    /undeny <glob> [--global|--project]   Remove a deny entry.
    /paths                                Show effective rules for this session.

Default scope is the current project (least surprise: widening applies
only where you asked). ``--global`` writes the global lists that every
session inherits. Every change is persisted to ``~/.unboundcode/config.yaml``
and applied to the running session immediately: the executor rebuilds its
sandbox policy from settings on each call, and the loop's PolicyEngine
policy object is refreshed in place here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console

from unboundcode.config import (
    ProjectPathsConfig,
    Settings,
    get_settings,
    project_key,
    save_config,
)

_COMMANDS = ("/allow", "/unallow", "/deny", "/undeny", "/paths")


def is_paths_command(text: str) -> bool:
    """True when ``text`` is one of the path-rule commands."""
    stripped = text.strip().lower()
    return any(
        stripped == cmd or stripped.startswith(cmd + " ") for cmd in _COMMANDS
    )


def _project_entry(settings: Settings, key: str) -> ProjectPathsConfig:
    return settings.whitelist.projects.setdefault(key, ProjectPathsConfig())


def _target_list(
    settings: Settings, *, kind: str, scope: str, key: str
) -> list[str]:
    """Return the live list a command mutates for (kind, scope)."""
    if scope == "global":
        if kind == "allow":
            return settings.whitelist.paths
        return settings.security.denied_paths
    entry = _project_entry(settings, key)
    return entry.paths if kind == "allow" else entry.denied_paths


def _refresh_policy(agent: Any, settings: Settings) -> None:
    """Rebuild the loop's cached SandboxPolicy from the updated settings.

    The executor rebuilds per call, so it sees changes immediately; the
    PolicyEngine holds a snapshot taken at loop construction and must be
    refreshed in place (same object identity, new list contents).
    """
    engine = getattr(agent, "policy_engine", None)
    policy = getattr(engine, "policy", None)
    if policy is None:
        return
    from unboundcode.auth.policy import SandboxPolicy

    project_path = getattr(agent, "project_path", None)
    fresh = SandboxPolicy.from_settings(
        settings, profile=getattr(policy, "_profile", None), project_path=project_path
    )
    policy.allowed_paths = fresh.allowed_paths
    policy.denied_paths = fresh.denied_paths


def _parse_args(text: str) -> tuple[str, str | None, str] | None:
    """Parse ``/cmd <value> [--global|--project]``.

    Returns ``(command, value, scope)``; ``value`` is None for bare ``/paths``.
    Returns None when the text is not a paths command at all.

    Deliberately avoids POSIX ``shlex``: on Windows it eats backslashes in
    absolute paths (``C:\\Users\\...`` → ``C:Users...``). Whitespace-split
    and re-join instead, so unquoted paths with spaces survive; one pair of
    surrounding quotes is stripped from the joined value.
    """
    parts = text.strip().split()
    if not parts:
        return None
    command = parts[0].lower()
    if command not in _COMMANDS:
        return None
    scope = "project"
    value_parts: list[str] = []
    for part in parts[1:]:
        if part == "--global":
            scope = "global"
        elif part == "--project":
            scope = "project"
        else:
            value_parts.append(part)
    value = " ".join(value_parts).strip() or None
    if value and len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip() or None
    return command, value, scope


def _find_entry(target: list[str], candidates: list[str]) -> str | None:
    """Find the stored entry matching any candidate, separator-tolerantly."""
    def _norm(s: str) -> str:
        return s.replace("\\", "/").rstrip("/").lower()

    wanted = {_norm(c) for c in candidates}
    for entry in target:
        if _norm(entry) in wanted:
            return entry
    return None


def _show_paths(console: Console, agent: Any, settings: Settings) -> None:
    project_path = getattr(agent, "project_path", None) or Path.cwd()
    key = project_key(project_path)
    entry = settings.whitelist.projects.get(key)

    def _rows(title: str, items: list[str]) -> None:
        console.print(f"[bold cyan]{title}[/bold cyan]")
        if items:
            for item in items:
                console.print(f"  {item}")
        else:
            console.print("  [dim](none)[/dim]")

    console.print(f"[bold]Path rules for {project_path}[/bold]")
    _rows("Allowed roots — global:", list(settings.whitelist.paths))
    _rows(
        "Allowed roots — this project:",
        list(entry.paths) if entry else [],
    )
    _rows("Denied — global:", list(settings.security.denied_paths))
    _rows(
        "Denied — this project:",
        list(entry.denied_paths) if entry else [],
    )
    console.print(
        "[dim]Built-in deny patterns (credentials, keys, .env) always apply "
        "on top of these. With no allow roots at all, only the launch "
        "directory is allowed.[/dim]"
    )


def handle_paths_command(text: str, agent: Any, console: Console) -> bool:
    """Handle a path-rule slash command. Returns True when consumed."""
    parsed = _parse_args(text)
    if parsed is None:
        return False
    command, value, scope = parsed
    settings = get_settings()
    project_path = getattr(agent, "project_path", None) or Path.cwd()
    key = project_key(project_path)

    if command == "/paths":
        _show_paths(console, agent, settings)
        return True

    if not value:
        console.print(
            f"[red]Usage: {command} <path> [--global|--project][/red] "
            f"[dim](default scope: this project)[/dim]"
        )
        return True

    kind = "allow" if command in ("/allow", "/unallow") else "deny"
    adding = command in ("/allow", "/deny")

    # Allow entries are directory roots: store the resolved absolute path.
    # Deny entries are globs/patterns: store exactly as typed.
    stored = (
        str(Path(value).expanduser().resolve()) if kind == "allow" else value
    )

    target = _target_list(settings, kind=kind, scope=scope, key=key)
    # Match tolerantly: the same entry may be stored resolved (backslashes)
    # while the user types it with forward slashes, or vice versa.
    existing = _find_entry(target, [stored, value])
    if adding:
        if existing is not None:
            console.print(
                f"[yellow]Already {kind}ed ({scope}): {existing}[/yellow]"
            )
            return True
        target.append(stored)
        verb = "Allowed" if kind == "allow" else "Denied"
    else:
        if existing is None:
            console.print(
                f"[yellow]Not present in {scope} {kind} list: {value}[/yellow]"
            )
            return True
        target.remove(existing)
        stored = existing
        verb = "Removed allow" if kind == "allow" else "Removed deny"

    save_config(settings)
    _refresh_policy(agent, settings)
    where = "globally (all sessions)" if scope == "global" else f"for {project_path}"
    console.print(f"[green]{verb} {where}: {stored}[/green]")
    console.print("[dim]Saved to ~/.unboundcode/config.yaml; active now.[/dim]")
    return True

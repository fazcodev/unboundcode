"""In-session slash commands for domain allow/deny rules.

Commands (typed at the interactive prompt only — never CLI flags, never
model output):

    /allow-domain <host> [--global|--project]    Allow a hostname or glob.
    /unallow-domain <host> [--global|--project]  Remove an allow entry.
    /deny-domain <host> [--global|--project]     Deny a hostname or glob.
    /undeny-domain <host> [--global|--project]   Remove a deny entry.
    /domains                                     Show effective domain rules.

These mirror the path commands in ``cli_paths.py`` (``/allow``, ``/deny``,
``/paths``) but govern which hosts ``web_fetch``/``web_search``/
``browser_tool`` may reach. The ``-domain`` suffix keeps the two rule sets
unambiguous in the chat prompt.

Semantics (enforced by ``SandboxPolicy._check_domain_boundaries``):
deny always wins; when the allow-list is non-empty, only matching hosts
are permitted; an empty allow-list means no restriction. Hosts are
matched with fnmatch globs (``*.example.com`` matches subdomains), so
entries are stored normalized: lowercase, no scheme, no port, no trailing
dot. Default scope is the current project; ``--global`` writes
``security.allowed_domains``/``security.denied_domains``. Every change is
persisted to ``~/.unboundcode/config.yaml`` and applied to the running
session immediately, exactly like the path commands.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rich.console import Console

from unboundcode.config import (
    ProjectPathsConfig,
    Settings,
    get_settings,
    project_key,
    save_config,
)

_COMMANDS = (
    "/allow-domain",
    "/unallow-domain",
    "/deny-domain",
    "/undeny-domain",
    "/domains",
)


def is_domains_command(text: str) -> bool:
    """True when ``text`` is one of the domain-rule commands."""
    stripped = text.strip().lower()
    return any(
        stripped == cmd or stripped.startswith(cmd + " ") for cmd in _COMMANDS
    )


def normalize_domain(value: str) -> str:
    """Normalize a user-typed host into the stored pattern form.

    Accepts a bare hostname (``docs.python.org``), a glob
    (``*.example.com``), or a full URL (``https://Docs.Python.org:8443/x``)
    and returns the lowercase hostname/glob with scheme, port, path, and
    trailing dot removed. Glob prefixes (``*.``) are preserved.
    """

    text = value.strip()
    if "://" in text:
        host = urlparse(text).hostname or ""
    else:
        # Bare host or glob: drop any path/port the user pasted along.
        host = text.split("/", 1)[0].split(":", 1)[0]
    return host.strip().lower().rstrip(".")


def _project_entry(settings: Settings, key: str) -> ProjectPathsConfig:
    return settings.whitelist.projects.setdefault(key, ProjectPathsConfig())


def _target_list(
    settings: Settings, *, kind: str, scope: str, key: str
) -> list[str]:
    """Return the live list a command mutates for (kind, scope)."""
    if scope == "global":
        if kind == "allow":
            return settings.security.allowed_domains
        return settings.security.denied_domains
    entry = _project_entry(settings, key)
    return entry.allowed_domains if kind == "allow" else entry.denied_domains


def _refresh_policy(agent: Any, settings: Settings) -> None:
    """Rebuild the loop's cached SandboxPolicy domain lists from settings.

    Same in-place refresh as the path commands: the loop's PolicyEngine
    holds a snapshot taken at construction, so list contents are replaced
    on the same policy object.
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
    policy.allowed_domains = fresh.allowed_domains
    policy.denied_domains = fresh.denied_domains


def _parse_args(text: str) -> tuple[str, str | None, str] | None:
    """Parse ``/cmd <value> [--global|--project]``.

    Returns ``(command, value, scope)``; ``value`` is None for bare
    ``/domains``. Returns None when the text is not a domains command.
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


def _find_entry(target: list[str], normalized: str) -> str | None:
    """Find the stored entry equal to *normalized* (already normalized)."""
    for entry in target:
        if normalize_domain(entry) == normalized:
            return entry
    return None


def _show_domains(console: Console, agent: Any, settings: Settings) -> None:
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

    console.print(f"[bold]Domain rules for {project_path}[/bold]")
    _rows("Allowed — global:", list(settings.security.allowed_domains))
    _rows(
        "Allowed — this project:",
        list(entry.allowed_domains) if entry else [],
    )
    _rows("Denied — global:", list(settings.security.denied_domains))
    _rows(
        "Denied — this project:",
        list(entry.denied_domains) if entry else [],
    )
    console.print(
        "[dim]Built-in deny patterns (*.internal, localhost, metadata "
        "addresses) always apply on top. With no allow entries at all, "
        "every domain not denied is permitted.[/dim]"
    )


def handle_domains_command(text: str, agent: Any, console: Console) -> bool:
    """Handle a domain-rule slash command. Returns True when consumed."""
    parsed = _parse_args(text)
    if parsed is None:
        return False
    command, value, scope = parsed
    settings = get_settings()
    project_path = getattr(agent, "project_path", None) or Path.cwd()
    key = project_key(project_path)

    if command == "/domains":
        _show_domains(console, agent, settings)
        return True

    if not value:
        console.print(
            f"[red]Usage: {command} <host> [--global|--project][/red] "
            f"[dim](default scope: this project; globs like *.example.com "
            f"are allowed)[/dim]"
        )
        return True

    kind = "allow" if command in ("/allow-domain", "/unallow-domain") else "deny"
    adding = command in ("/allow-domain", "/deny-domain")

    stored = normalize_domain(value)
    if not stored:
        console.print(f"[red]Could not parse a hostname from: {value}[/red]")
        return True

    target = _target_list(settings, kind=kind, scope=scope, key=key)
    existing = _find_entry(target, stored)
    if adding:
        if existing is not None:
            console.print(
                f"[yellow]Already {kind}ed ({scope}): {existing}[/yellow]"
            )
            return True
        target.append(stored)
        verb = "Allowed domain" if kind == "allow" else "Denied domain"
    else:
        if existing is None:
            console.print(
                f"[yellow]Not present in {scope} {kind} list: {stored}[/yellow]"
            )
            return True
        target.remove(existing)
        stored = existing
        verb = "Removed domain allow" if kind == "allow" else "Removed domain deny"

    save_config(settings)
    _refresh_policy(agent, settings)
    where = "globally (all sessions)" if scope == "global" else f"for {project_path}"
    console.print(f"[green]{verb} {where}: {stored}[/green]")
    console.print("[dim]Saved to ~/.unboundcode/config.yaml; active now.[/dim]")
    return True

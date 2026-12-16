"""Slash command for saved per-project command prefix rules (H4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unboundcode.auth.permissions_store import list_rules, remove_rule

COMMAND = "/permissions"
SANDBOX_COMMAND = "/sandbox"


def is_permissions_command(line: str) -> bool:
    text = (line or "").strip().lower()
    return text == COMMAND or text.startswith(COMMAND + " ")


def handle_permissions_command(line: str, *, output: Any) -> bool:
    if not is_permissions_command(line):
        return False
    parts = (line or "").strip().split()
    rules = list_rules()
    if len(parts) == 1 or (len(parts) == 2 and parts[1].lower() == "list"):
        if not rules:
            output.print("[dim]No saved command prefix rules for this project.[/dim]")
            return True
        output.print("[bold]Saved command prefix rules for this project:[/bold]")
        for index, rule in enumerate(rules, 1):
            prefix = rule.get("prefix", "")
            command = rule.get("command", "")
            extra = f"  (from: {command})" if command else ""
            output.print(f"  {index}. {prefix}{extra}")
        output.print("[dim]Remove one with /permissions remove <number|prefix>.[/dim]")
        return True
    if len(parts) >= 3 and parts[1].lower() in ("remove", "rm", "delete"):
        target = " ".join(parts[2:])
        if remove_rule(target):
            output.print(f"[green]Removed rule:[/green] {target}")
        else:
            output.print(f"[red]No rule matched:[/red] {target}")
        return True
    output.print("Usage: /permissions [list] | /permissions remove <number|prefix>")
    return True


def is_sandbox_command(line: str) -> bool:
    text = (line or "").strip().lower()
    return text == SANDBOX_COMMAND or text.startswith(SANDBOX_COMMAND + " ")


def handle_sandbox_command(
    line: str, *, output: Any, project_path: str | Path | None = None
) -> bool:
    """C1: manage per-project sandbox path exceptions from the CLI."""

    if not is_sandbox_command(line):
        return False
    from unboundcode.sandbox import allow_path_for_project, project_rules

    root = Path(project_path).resolve() if project_path else Path.cwd().resolve()
    parts = (line or "").strip().split(maxsplit=2)
    action = parts[1].lower() if len(parts) > 1 else "list"
    if action in ("list", "show"):
        rules = project_rules(root)
        if not rules["allow_read"] and not rules["allow_write"]:
            output.print("[dim]No sandbox path exceptions for this project.[/dim]")
            return True
        output.print("[bold]Sandbox path exceptions for this project:[/bold]")
        for path in rules["allow_read"]:
            output.print(f"  read-only: {path}")
        for path in rules["allow_write"]:
            output.print(f"  read-write: {path}")
        return True
    if action not in ("allow", "allow-write", "allow-read") or len(parts) < 3:
        output.print(
            "Usage: /sandbox [list] | /sandbox allow <path> | "
            "/sandbox allow-read <path>"
        )
        return True
    raw_target = parts[2].strip().strip('"').strip("'")
    target = Path(raw_target).expanduser()
    if not target.is_absolute():
        target = root / target
    try:
        target = target.resolve()
    except OSError:
        output.print("[red]Invalid path.[/red]")
        return True
    home = Path.home().resolve()
    if target == Path(target.anchor) or target == home:
        output.print(
            "[red]Refusing to allow the filesystem root or the whole home folder.[/red]"
        )
        return True
    if not target.exists():
        output.print(f"[red]Path does not exist:[/red] {target}")
        return True
    write = action != "allow-read"
    try:
        allow_path_for_project(root, target, write=write)
    except OSError as error:
        output.print(f"[red]Could not save sandbox rule:[/red] {error}")
        return True
    mode = "read-write" if write else "read-only"
    output.print(f"[green]Sandbox {mode} exception saved for this project:[/green] {target}")
    return True

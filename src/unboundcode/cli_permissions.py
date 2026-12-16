"""Slash command for saved per-project command prefix rules (H4)."""

from __future__ import annotations

from typing import Any

from unboundcode.auth.permissions_store import list_rules, remove_rule

COMMAND = "/permissions"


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

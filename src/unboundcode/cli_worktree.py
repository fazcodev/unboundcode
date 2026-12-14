"""Human-facing worktree management commands."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from unboundcode.config import get_settings
from unboundcode.worktrees.manager import WorktreeError, WorktreeManager
from unboundcode.worktrees.paths import path_key
from unboundcode.worktrees.registry import WorktreeRegistry

worktree_app = typer.Typer(
    help="Inspect and remove managed git worktrees",
    no_args_is_help=True,
)
console = Console()


def _manager(
    project: str | None = None, *, reconcile: bool = True
) -> WorktreeManager:
    settings = get_settings()
    return WorktreeManager(
        project or Path.cwd(),
        config=settings.worktree,
        settings=settings,
        reconcile=reconcile,
    )


def _json(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, default=str))


@worktree_app.command("list")
def list_worktrees(
    project: str = typer.Option("", "--project", help="Project path (default: cwd)"),
    all_projects: bool = typer.Option(
        False, "--all", help="List every project in the worktree registry"
    ),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """List managed and unmanaged checkouts."""
    if all_projects:
        settings = get_settings()
        root = settings.worktree.dir or (Path(settings.config_dir) / "worktrees")
        records = WorktreeRegistry.list_all(root=root)
        if json_output:
            _json([record.to_dict() for record in records])
            return
        table = Table(title="Registered Swarms")
        table.add_column("Project")
        table.add_column("Swarm")
        table.add_column("State")
        table.add_column("Worktrees", justify="right")
        for record in records:
            table.add_row(
                record.project_path,
                record.swarm_id,
                record.state,
                str(len(record.worktrees)),
            )
        console.print(table)
        return

    manager = _manager(project)
    checkouts = manager.list_checkouts()
    if json_output:
        _json([item.to_dict() for item in checkouts])
        return
    table = Table(title="Worktrees")
    table.add_column("Path", style="cyan")
    table.add_column("Branch")
    table.add_column("Managed")
    table.add_column("State")
    for item in checkouts:
        table.add_row(item.path, item.branch or "-", str(item.managed), item.state)
    console.print(table)


@worktree_app.command("remove")
def remove_worktree(
    path: str = typer.Argument(..., help="Registered worktree path"),
    force: bool = typer.Option(False, "--force", help="Remove even if unmerged/active"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Remove one registered worktree and its registry row."""
    manager = _manager()
    target = Path(path)
    key = path_key(target)
    for record in manager.registry.list():
        for task in list(record.worktrees):
            if path_key(task.path) == key:
                try:
                    manager.remove_task(
                        record.swarm_id, task.task_id, force=force
                    )
                except WorktreeError as error:
                    if json_output:
                        _json({"success": False, "code": error.code, "error": str(error)})
                    else:
                        console.print(f"[red]{error.code}: {error}[/red]")
                    raise typer.Exit(3)
                if json_output:
                    _json({"success": True, "removed": task.path, "task_id": task.task_id})
                else:
                    console.print(f"[green]Removed {task.path}[/green]")
                return
        if path_key(record.integration_worktree) == key:
            try:
                manager.remove_swarm(record.swarm_id, force=force)
            except WorktreeError as error:
                if json_output:
                    _json({"success": False, "code": error.code, "error": str(error)})
                else:
                    console.print(f"[red]{error.code}: {error}[/red]")
                raise typer.Exit(3)
            if json_output:
                _json(
                    {
                        "success": True,
                        "removed": record.integration_worktree,
                        "swarm_id": record.swarm_id,
                    }
                )
            else:
                console.print(f"[green]Removed swarm {record.swarm_id}[/green]")
            return
    if json_output:
        _json({"success": False, "code": "NOT_REGISTERED"})
    else:
        console.print("[red]Path is not registered as a managed worktree[/red]")
    raise typer.Exit(3)


@worktree_app.command("prune")
def prune_worktrees(
    dry_run: bool = typer.Option(False, "--dry-run", help="Report without changing"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Remove registry rows whose worktree path is gone."""
    manager = _manager(reconcile=False)
    removed = manager.prune(dry_run=dry_run)
    if json_output:
        _json({"success": True, "dry_run": dry_run, "removed": removed})
        return
    if not removed:
        console.print("No orphaned registry rows.")
        return
    for item in removed:
        console.print(("[dim]would remove[/dim] " if dry_run else "[green]removed[/green] ") + item)

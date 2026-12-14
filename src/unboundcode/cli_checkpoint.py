"""Human-facing checkpoint commands.

These commands are a direct user action, so they do not need a model
capability. They still apply the sandbox path policy, and every restore takes
the checkout lock. Exit code 3 means the restore was refused without changing
anything; exit code 1 is an operational failure.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from unboundcode.auth.policy import SandboxPolicy
from unboundcode.config import Settings, get_settings
from unboundcode.recovery.checkpoints import CheckpointError, CheckpointStore
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.paths import canonical_checkout_root, safe_rel_path

checkpoint_app = typer.Typer(
    help="Create, inspect, and restore file checkpoints",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)

# Exit 3 means "refused without changing anything"; everything else is an
# operational failure (exit 1). A rollback that could not complete changed the
# tree, so it is never a refusal.
_REFUSAL_CODES = frozenset(
    {
        "RESTORE_CONFLICT",
        "RESTORE_BLOCKED",
        "RESTORE_FAILED",
        "SYMLINK_TARGET",
        "BLOB_CORRUPT",
        "WORKTREE_MISMATCH",
        "WORKTREE_MISSING",
        "WORKTREE_BUSY",
    }
)


def _exit_code(code: str) -> int:
    return 3 if code in _REFUSAL_CODES else 1


def _store(settings: Settings) -> CheckpointStore:
    config = settings.checkpoint
    root = config.dir or (Path(settings.config_dir) / "checkpoints")
    from unboundcode.auth.audit import create_audit_log

    return CheckpointStore(
        root,
        config,
        audit_log=create_audit_log(settings),
        lock_dir=Path(settings.config_dir) / "locks",
    )


def _worktree() -> Path:
    return canonical_checkout_root(Path.cwd())


def _policy(settings: Settings, worktree: Path) -> dict[str, Any]:
    sandbox = SandboxPolicy.from_settings(settings)
    return {
        "allowed_roots": list(sandbox.allowed_paths or [str(worktree)]),
        "denied_globs": list(sandbox.denied_paths),
        "max_file_bytes": sandbox.max_file_size_bytes,
    }


def _json(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, default=str))


def _warn_pending_rollbacks(store: CheckpointStore) -> None:
    """Warn (on stderr) about a restore a later startup still must roll back."""
    for restore_id in store.rollback_failures():
        err_console.print(
            f"[yellow]Restore {restore_id} could not be rolled back; "
            "the next startup will retry it.[/yellow]"
        )


def _conflicts(manifest) -> list[str]:
    """Read-only approximation of the restore conflict check for display."""
    root = Path(manifest.worktree_path)
    conflicts: list[str] = []
    for entry in manifest.entries:
        try:
            rel = safe_rel_path(entry.rel_path)
        except ValueError:
            conflicts.append(entry.rel_path)
            continue
        full = root / rel
        if entry.after_sha256 is None:
            # Deleted entries expect an absent file; interrupted entries have no
            # reliable post-image, so restore only warns for those.
            if entry.kind == "deleted" and full.exists():
                conflicts.append(rel)
            continue
        try:
            if full.is_symlink() or not full.is_file():
                conflicts.append(rel)
            elif hashlib.sha256(full.read_bytes()).hexdigest() != entry.after_sha256:
                conflicts.append(rel)
        except OSError:
            conflicts.append(rel)
    return conflicts


@checkpoint_app.command("list")
def list_checkpoints(
    limit: int = typer.Option(20, "--limit", "-n", help="Maximum records"),
    session: str = typer.Option("", "--session", help="Only this session key"),
    all_sessions: bool = typer.Option(
        False, "--all", help="Include other sessions (default)"
    ),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """List checkpoints for the current worktree, newest first."""
    settings = get_settings()
    store = _store(settings)
    _warn_pending_rollbacks(store)
    records = store.list_manifests(
        worktree_path=_worktree(),
        session_key=session or None,
        limit=max(1, limit),
    )
    if json_output:
        _json([record.to_dict() for record in records])
        return
    if not records:
        console.print("No checkpoints recorded for this worktree.")
        return
    table = Table(title="Checkpoints")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Time")
    table.add_column("State")
    table.add_column("Files", justify="right")
    table.add_column("Changes")
    table.add_column("Label")
    for record in records:
        created = sum(1 for entry in record.entries if entry.kind == "created")
        modified = sum(1 for entry in record.entries if entry.kind == "modified")
        deleted = sum(1 for entry in record.entries if entry.kind == "deleted")
        table.add_row(
            record.id,
            time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(record.created_at)),
            record.state,
            str(len(record.entries)),
            f"+{created} ~{modified} -{deleted}",
            (record.label or "-")[:60],
        )
    console.print(table)


@checkpoint_app.command("show")
def show_checkpoint(
    checkpoint_id: str = typer.Argument(..., help="Checkpoint id"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Show one checkpoint's entries, exclusions, and conflicts."""
    settings = get_settings()
    store = _store(settings)
    _warn_pending_rollbacks(store)
    try:
        manifest = store.load_manifest(checkpoint_id)
    except CheckpointError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)
    if manifest is None:
        console.print(f"[red]Unknown checkpoint: {checkpoint_id}[/red]")
        raise typer.Exit(1)
    if json_output:
        _json(manifest.to_dict())
        return
    console.print(
        f"[bold]{manifest.id}[/bold]  {manifest.state}  "
        f"{manifest.label or '-'}"
    )
    console.print(
        f"Worktree: {manifest.worktree_path}\n"
        f"Created: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(manifest.created_at))}"
    )
    if manifest.entries:
        table = Table(title="Entries")
        table.add_column("Path", style="cyan")
        table.add_column("Kind")
        table.add_column("Source")
        table.add_column("Before")
        table.add_column("After")
        for entry in manifest.entries:
            before = entry.before.sha256[:12] if entry.before else "-"
            after = entry.after_sha256[:12] if entry.after_sha256 else "-"
            table.add_row(entry.rel_path, entry.kind, entry.source, before, after)
        console.print(table)
    if manifest.skipped:
        console.print(
            "[yellow]Skipped:[/yellow] "
            + ", ".join(f"{item.rel_path} ({item.reason})" for item in manifest.skipped)
        )
    if manifest.uncovered:
        console.print("[yellow]Uncovered:[/yellow] " + ", ".join(manifest.uncovered))
    conflicts = _conflicts(manifest)
    if conflicts:
        console.print("[red]Conflicts:[/red] " + ", ".join(conflicts))


@checkpoint_app.command("prune")
def prune_checkpoints(
    keep_per_session: int = typer.Option(
        None,
        "--keep",
        "--keep-per-session",
        help="Newest records to keep per session",
    ),
    keep_days: int = typer.Option(
        None,
        "--older-than",
        "--keep-days",
        help="Delete records older than this many days",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report without deleting"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Apply session, time, and quota retention, then reclaim blobs."""
    settings = get_settings()
    store = _store(settings)
    removed = store.prune(
        keep_per_session=keep_per_session,
        keep_days=keep_days,
        dry_run=dry_run,
    )
    if not dry_run:
        # §R5: an explicit prune always reclaims blobs; the 24-hour GC guard
        # would otherwise leave the store over quota after a manual prune.
        store.gc(force=True)
    payload = {"success": True, "dry_run": dry_run, "removed": removed}
    if json_output:
        _json(payload)
    elif not removed:
        console.print("Nothing to prune.")
    else:
        for checkpoint_id in removed:
            console.print(
                ("[dim]would remove[/dim] " if dry_run else "[green]removed[/green] ")
                + checkpoint_id
            )


@checkpoint_app.command("restore")
def restore_checkpoint(
    checkpoint_id: str = typer.Argument(None, help="Checkpoint id"),
    last: bool = typer.Option(False, "--last", help="Restore the newest checkpoint"),
    turn: str = typer.Option("", "--turn", help="Restore the union of one turn"),
    paths: list[str] = typer.Option(
        None, "--paths", help="Restrict to repo-relative paths (repeatable)"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report without writing"),
    force: bool = typer.Option(False, "--force", help="Override conflicts"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Rewind files covered by a checkpoint. Refusals exit with code 3."""
    settings = get_settings()
    store = _store(settings)
    worktree = _worktree()

    if turn:
        selected = [
            manifest
            for manifest in store.list_manifests(worktree_path=worktree)
            if manifest.turn_id == turn
        ]
        if not selected:
            console.print(f"[red]No checkpoints for turn {turn}[/red]")
            raise typer.Exit(1)
        ids = [manifest.id for manifest in selected]
    elif last:
        records = store.list_manifests(worktree_path=worktree, limit=1)
        if not records:
            console.print("[red]No checkpoints recorded for this worktree[/red]")
            raise typer.Exit(1)
        ids = [records[0].id]
    elif checkpoint_id:
        ids = [checkpoint_id]
    else:
        console.print("[red]Pass a checkpoint id, --last, or --turn[/red]")
        raise typer.Exit(1)

    lock = CheckoutLock(
        worktree,
        timeout=settings.worktree.lock_timeout_seconds,
        lock_dir=Path(settings.config_dir) / "locks",
        purpose="cli checkpoint restore",
    )

    async def run():
        await lock.acquire()
        try:
            return await asyncio.to_thread(
                store.restore,
                ids,
                worktree_path=worktree,
                paths=paths or None,
                dry_run=dry_run,
                force=force,
                policy=_policy(settings, worktree),
            )
        finally:
            await lock.release()

    try:
        result = asyncio.run(run())
    except CheckoutBusy as error:
        if json_output:
            _json({"success": False, "code": "WORKTREE_BUSY", "error": str(error)})
        else:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(3)
    except CheckpointError as error:
        if json_output:
            _json({"success": False, "code": error.code, "error": str(error)})
        else:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(_exit_code(error.code))
    except Exception as error:  # noqa: BLE001 - CLI reports, never traces
        if json_output:
            _json({"success": False, "code": "INTERNAL", "error": str(error)})
        else:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1)

    if result.success and not dry_run:
        try:
            from unboundcode.memstore.repo_sync import notify_restored

            notify_restored(worktree, result.restored + result.deleted)
        except Exception:
            # The restore already succeeded; memory repair is best-effort.
            pass

    payload = asdict(result)
    payload["ids"] = ids
    if json_output:
        _json(payload)
    elif result.success:
        verb = "Would restore" if dry_run else "Restored"
        console.print(
            f"[green]{verb} {len(result.restored)} files, "
            f"{'would delete' if dry_run else 'deleted'} "
            f"{len(result.deleted)} files.[/green]"
        )
        if result.warnings:
            console.print("[yellow]Warnings:[/yellow] " + ", ".join(result.warnings))
        if result.savepoint_id:
            console.print(f"[dim]Savepoint: {result.savepoint_id}[/dim]")
    else:
        console.print(f"[red]{result.error or result.code}[/red]")
        if result.conflicts:
            console.print("[red]Conflicts:[/red] " + ", ".join(result.conflicts))
    if not result.success:
        # §R8: a failed rollback means the tree changed, so it is exit 1.
        raise typer.Exit(_exit_code(result.code))

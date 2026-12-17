"""Model-facing checkpoint tools.

`checkpoint_restore` is a permission-gated tool and never auto-approves. The
`force` override is deliberately absent: a model may not overwrite a conflict.
The CLI exposes force for a human.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from unboundcode.auth.policy import SandboxPolicy
from unboundcode.config import CheckpointConfig, Settings, get_settings
from unboundcode.recovery.checkpoints import CheckpointError, CheckpointStore
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.paths import (
    canonical_checkout_root,
    canonical_project_root,
    rel_path,
)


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


def _policy(settings: Settings, worktree: Path) -> dict[str, Any]:
    sandbox = SandboxPolicy.from_settings(settings)
    roots = sandbox.allowed_paths or [str(worktree)]
    return {
        "allowed_roots": list(roots),
        "denied_globs": list(sandbox.denied_paths),
        "max_file_bytes": sandbox.max_file_size_bytes,
    }


def _worktree(cwd: str | Path | None) -> tuple[Path, Path]:
    base = Path(cwd or Path.cwd())
    return canonical_checkout_root(base), canonical_project_root(base)


def _format_size(value: int) -> str:
    if value < 1024:
        return f"{value} B"
    if value < 1024 * 1024:
        return f"{value / 1024:.1f} KiB"
    return f"{value / (1024 * 1024):.1f} MiB"


def _dirty_paths(worktree: Path, config: CheckpointConfig) -> list[str]:
    """Return changed paths for a manual checkpoint.

    Git projects use porcelain status. Non-git projects walk the tree with the
    standard build-directory excludes and the same file cap as a batch.
    """
    import subprocess

    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=worktree)
    completed = None
    try:
        if git is not None:
            completed = subprocess.run(
                [git, "-C", str(worktree), "status", "--porcelain=v1", "-z", "-uall"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
    except (OSError, subprocess.SubprocessError):
        completed = None
    if completed is not None and completed.returncode == 0:
        paths: list[str] = []
        items = completed.stdout.split("\0")
        index = 0
        while index < len(items):
            item = items[index]
            index += 1
            if len(item) < 4:
                continue
            status_code = item[:2]
            raw = item[3:]
            if "R" in status_code or "C" in status_code:
                # Rename/copy records carry the old path in the next field.
                if index < len(items) and items[index]:
                    raw_old = items[index]
                    index += 1
                    paths.append(raw_old)
            paths.append(raw)
        return _dedupe(paths)

    ignored = {".git", "node_modules", ".venv", "__pycache__", "dist", "build"}
    paths = []
    for path in worktree.rglob("*"):
        if len(paths) >= config.max_files_per_checkpoint:
            break
        if any(part in ignored for part in path.parts):
            continue
        if path.is_file() and not path.is_symlink():
            try:
                paths.append(rel_path(path, worktree))
            except ValueError:
                continue
    return _dedupe(paths)


def _dedupe(paths: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for path in paths:
        clean = path.replace("\\", "/")
        if clean and clean not in seen:
            seen.add(clean)
            result.append(clean)
    return result


def _normalize_paths(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    return None


class CheckpointCreateTool(Tool):
    @property
    def name(self) -> str:
        return "checkpoint_create"

    @property
    def description(self) -> str:
        return (
            "Create a checkpoint of the before-images of files that are about to change, "
            "or of the current dirty set. A later restore rewinds only those paths. "
            "Secret files are excluded from the snapshot."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "Short human-readable label (max 200 characters)",
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Files to snapshot. Omit to snapshot the current dirty set.",
                },
            },
        }

    async def execute(
        self,
        label: str = "",
        paths: Any = None,
        cwd: str | None = None,
        session_key: str = "",
        project_root: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        settings = get_settings()
        if not settings.checkpoint.enabled:
            return ToolResult(
                success=False,
                output="",
                error="Checkpoints are disabled",
                metadata={"code": "CHECKPOINT_DISABLED", "touched_paths": []},
            )
        worktree, default_project = _worktree(cwd)
        project = Path(project_root) if project_root else default_project
        config = settings.checkpoint
        selected = _normalize_paths(paths)
        from_dirty = selected is None
        if from_dirty:
            # _dirty_paths runs `git status` (up to its 30s timeout) plus a
            # tree walk; keep it off the event loop like the other
            # checkpoint operations below.
            selected = await asyncio.to_thread(_dirty_paths, worktree, config)
        if not selected:
            return ToolResult(
                success=True,
                output="No changed paths to checkpoint.",
                metadata={"touched_paths": []},
            )
        policy = _policy(settings, worktree)
        store = _store(settings)
        # Imported lazily: recorder imports unboundcode.tools, and this module
        # is loaded while that package is still initializing.
        from unboundcode.recovery.recorder import CheckpointRecorder

        session = session_key or "tool"
        recorder = CheckpointRecorder(
            store,
            worktree_path=worktree,
            project_path=project,
            config=config,
            session_key=session,
        )
        recorder.begin_turn(session)
        recorder.begin_batch()
        recorder.set_label(label)
        lock = CheckoutLock(
            worktree,
            timeout=settings.worktree.lock_timeout_seconds,
            lock_dir=Path(settings.config_dir) / "locks",
            purpose="checkpoint_create",
        )
        summary = None
        try:
            await lock.acquire()

            def _capture_all() -> None:
                for raw in selected:
                    recorder.capture_path(
                        raw,
                        # §R7: the dirty list is repo-root-relative even when
                        # the tool ran from a subdirectory.
                        cwd=worktree if from_dirty else (cwd or worktree),
                        policy=policy,
                    )

            # capture_path hashes/copies file contents; keep the loop off
            # the event loop. The checkout lock stays held across the await,
            # so no other writer can slip in mid-batch.
            try:
                await asyncio.to_thread(_capture_all)
            except CheckpointError as error:
                recorder.discard()
                return ToolResult(
                    success=False,
                    output="",
                    error=str(error),
                    metadata={"code": error.code, "touched_paths": []},
                )
            # Close under the same lock so the after-hashes reflect the point
            # in time the user asked to record.
            try:
                summary = await asyncio.to_thread(recorder.end_batch)
            except CheckpointError as error:
                return ToolResult(
                    success=False,
                    output="",
                    error=str(error),
                    metadata={"code": error.code, "touched_paths": []},
                )
        except CheckoutBusy as error:
            recorder.discard()
            return ToolResult(
                success=False,
                output="",
                error=str(error),
                metadata={"code": "WORKTREE_BUSY", "touched_paths": []},
            )
        finally:
            await lock.release()

        if summary is None:
            return ToolResult(
                success=True,
                output="No changes were captured; no checkpoint was written.",
                metadata={"touched_paths": []},
            )
        output = (
            f"Checkpoint {summary.checkpoint_id} created: "
            f"{summary.files} files, {_format_size(summary.bytes)}"
        )
        if summary.skipped:
            output += f" (skipped {len(summary.skipped)} excluded/oversized paths)"
        if summary.partial:
            output += " [partial]"
        return ToolResult(
            success=True,
            output=output,
            metadata={
                "checkpoint_id": summary.checkpoint_id,
                "touched_paths": [],
                "files": summary.files,
                "bytes": summary.bytes,
                "skipped": summary.skipped,
                "partial": summary.partial,
            },
        )


class CheckpointListTool(Tool):
    @property
    def name(self) -> str:
        return "checkpoint_list"

    @property
    def description(self) -> str:
        return "List checkpoints for the current worktree, newest first."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum records to return (default 20)",
                },
                "all_sessions": {
                    "type": "boolean",
                    "description": "Include checkpoints from other sessions",
                },
            },
        }

    async def execute(
        self,
        limit: int = 20,
        all_sessions: bool = False,
        cwd: str | None = None,
        session_key: str = "",
        **kwargs: Any,
    ) -> ToolResult:
        settings = get_settings()
        worktree, _ = _worktree(cwd)
        store = _store(settings)
        pending = store.rollback_failures()
        manifests = store.list_manifests(
            worktree_path=worktree,
            session_key=(None if all_sessions or not session_key else session_key),
            limit=max(1, int(limit)),
        )
        if not manifests:
            output = "No checkpoints recorded for this worktree."
            if pending:
                output += "\nPending rollbacks: " + ", ".join(pending)
            return ToolResult(
                success=True,
                output=output,
                metadata={"touched_paths": []},
            )
        lines = []
        for manifest in manifests:
            stamp = time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(manifest.created_at)
            )
            label = manifest.label or "-"
            lines.append(
                f"{manifest.id}  {stamp}  {manifest.state:11}  "
                f"{len(manifest.entries):4d} files  {manifest.bytes:>9d} B  "
                f"{manifest.turn_id[:16]:16}  {label[:80]}"
            )
        if pending:
            # §R4: a failed rollback leaves the tree half-restored; do not let
            # a successful list command hide it.
            lines.append("Pending rollbacks: " + ", ".join(pending))
        return ToolResult(
            success=True,
            output="\n".join(lines),
            metadata={"touched_paths": [], "count": len(manifests)},
        )


class CheckpointRestoreTool(Tool):
    @property
    def name(self) -> str:
        return "checkpoint_restore"

    @property
    def description(self) -> str:
        return (
            "Rewind files covered by a checkpoint to their before-image. Restore "
            "aborts on conflicts and is itself reversible through a savepoint. "
            "This action always requires human approval."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "id": {
                    "type": "string",
                    "description": "Checkpoint id to restore",
                },
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of repo-relative paths",
                },
                "dry_run": {
                    "type": "boolean",
                    "description": "Report the plan without touching files",
                },
            },
            "required": ["id"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        id: str,
        paths: Any = None,
        dry_run: bool = False,
        cwd: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        settings = get_settings()
        worktree, _ = _worktree(cwd)
        store = _store(settings)
        selected = _normalize_paths(paths)
        lock = CheckoutLock(
            worktree,
            timeout=settings.worktree.lock_timeout_seconds,
            lock_dir=Path(settings.config_dir) / "locks",
            purpose="checkpoint_restore",
        )
        try:
            await lock.acquire()
            result = await asyncio.to_thread(
                store.restore,
                id,
                worktree_path=worktree,
                paths=selected,
                dry_run=bool(dry_run),
                force=False,
                policy=_policy(settings, worktree),
            )
        except CheckoutBusy as error:
            return ToolResult(
                success=False,
                output="",
                error=str(error),
                metadata={"code": "WORKTREE_BUSY", "touched_paths": []},
            )
        except CheckpointError as error:
            return ToolResult(
                success=False,
                output="",
                error=str(error),
                metadata={
                    "code": error.code,
                    "touched_paths": [],
                    "checkpoint_id": id,
                },
            )
        finally:
            await lock.release()
        touched = result.restored + result.deleted
        if not result.success:
            return ToolResult(
                success=False,
                output="",
                error=result.error or "Restore refused",
                metadata={
                    "code": result.code,
                    "checkpoint_id": id,
                    "conflicts": result.conflicts,
                    "touched_paths": [],
                },
            )
        if dry_run:
            output = (
                f"Dry run: would restore {len(result.restored)} files and "
                f"delete {len(result.deleted)} files."
            )
        else:
            try:
                from unboundcode.memstore.repo_sync import notify_restored

                await asyncio.to_thread(notify_restored, worktree, touched)
            except Exception:
                # Memory repair must never turn a successful restore into an error.
                pass
            output = (
                f"Restored {len(result.restored)} files, deleted "
                f"{len(result.deleted)} files."
            )
        if result.warnings:
            output += f" Warnings: {', '.join(result.warnings[:10])}"
        return ToolResult(
            success=True,
            output=output,
            metadata={
                "checkpoint_id": id,
                "restored_paths": result.restored,
                "deleted": result.deleted,
                "skipped": result.skipped,
                "warnings": result.warnings,
                "dry_run": bool(dry_run),
                "bytes": result.bytes,
                "savepoint_id": result.savepoint_id,
                "touched_paths": touched,
            },
        )

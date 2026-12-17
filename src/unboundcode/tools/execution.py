"""Shared tool executor.

Both agent loops delegate execution here. Order: repair marker check ->
runtime execute -> per-result cap -> per-turn budget. Permission and hooks stay
in the loops, which call the shared `PermissionGate` first.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import os
import time
from pathlib import Path
from typing import Any

from unboundcode.config import Settings, get_settings
from unboundcode.tools import limits, pyops
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.repair import (
    RetryTracker,
    call_signature,
    validate_arguments,
)


def redact_arguments(arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Shape-only view of call arguments for audit logs.

    The TOOL_REPAIR audit event deliberately logs shapes, never values;
    the TOOL_REQUEST event must follow the same policy — argument values
    can carry secrets (tokens in URLs, keys in shell commands) and the
    audit log is a durable file. Small scalars (numbers, booleans) are
    kept: they are diagnostically useful and not secret-shaped.
    """
    if not isinstance(arguments, dict):
        return {"arguments_type": type(arguments).__name__}
    redacted: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, bool) or isinstance(value, (int, float)):
            redacted[str(key)] = value
        elif isinstance(value, str):
            redacted[str(key)] = {"type": "str", "len": len(value)}
        elif isinstance(value, list):
            redacted[str(key)] = {"type": "list", "len": len(value)}
        elif isinstance(value, dict):
            redacted[str(key)] = {"type": "dict", "keys": sorted(str(k) for k in value)}
        elif value is None:
            redacted[str(key)] = None
        else:
            redacted[str(key)] = {"type": type(value).__name__}
    return redacted


def _mutating_git(args: dict[str, Any]) -> bool:
    action = str(args.get("action", "") or "")
    # pull mutates the working tree; push mutates remote state. Both need the
    # checkout lock and a pre-mutation checkpoint snapshot like add/commit.
    if action in ("add", "commit", "checkout", "pull", "push"):
        return True
    return action == "branch" and bool(args.get("branch_name"))


# Native tools that cannot write the worktree, or that manage their own
# checkpoints, never raise a false `uncovered` warning.
_NATIVE_CHECKPOINT_EXEMPT = {
    "git",
    "memory_search",
    "memory_get",
    "memory_related",
    "memory_save",
    "memory_supersede",
    "memory_confirm",
    "memory_forget",
    "memory_export",
    "memory_import",
    "notify_owner",
    "spawn_subagent",
    "checkpoint_create",
    "checkpoint_list",
    "checkpoint_restore",
    "web_fetch",
    "web_search",
    "browser_tool",
}

TOOL_TO_OP: dict[str, str] = {
    "file_read": "read",
    "file_stat": "stat",
    "file_write": "write",
    "file_edit": "edit",
    "file_glob": "glob",
    "file_grep": "grep",
    "directory_list": "list",
    "file_delete": "delete",
    "file_move": "move",
    "batch_read": "batch",
    "bash_execute": "shell",
    "process_status": "process_status",
    "process_stop": "process_stop",
    "process_list": "process_list",
    "process_logs": "process_logs",
}

# File-tool checkpoint capture (which argument paths to snapshot) lives in
# the recorder's before_call, so the executor has one capture entry point.
# `git` is handled separately (dirty-set snapshot).

_executor: "ToolExecutor | None" = None


def _session_cache_key(path: str | Path, working: str | Path) -> str:
    candidate = Path(os.path.expanduser(str(path)))
    if not candidate.is_absolute():
        candidate = Path(working) / candidate
    return str(candidate.resolve())


def _pattern_root(value: str | Path) -> Path:
    """Return the non-glob prefix of an allowed-path pattern."""
    path = Path(os.path.expanduser(str(value))).resolve()
    parts: list[str] = []
    for part in path.parts:
        if any(char in part for char in "*?["):
            break
        parts.append(part)
    return Path(*parts) if parts else path


class ToolExecutor:
    """Execute tool calls through the shared Python runtime."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        roots: list[str | Path] | None = None,
        log_dir: str | Path | None = None,
    ):
        self.settings = settings or get_settings()
        self.roots = [str(Path(os.path.expanduser(str(root))).resolve()) for root in (roots or [])]
        # Relative shell paths and tool arguments belong to the session root,
        # not to whatever directory happened to start the process.
        self.working = Path(self.roots[0]) if self.roots else Path.cwd()
        self.log_dir = Path(log_dir or (Path(self.settings.config_dir) / "logs"))
        # Configured output limits, clamped into a consistent triple
        # (result <= turn <= hard <= absolute ceiling) so a bad config file
        # can never produce a nonsensical or unbounded budget.
        tools_cfg = self.settings.tools
        result_cap, turn_limit, hard_max = limits.resolve_limits(
            tools_cfg.max_result_bytes,
            tools_cfg.max_turn_output_bytes,
            tools_cfg.max_turn_output_bytes_hard,
        )
        self.result_cap = result_cap
        self.budget = limits.TurnBudget(turn_limit, hard_max=hard_max)
        self.retry = RetryTracker()
        # Hashes seen by this session. A write or edit must prove the model saw
        # the file in this session, not merely that some other session read it.
        self.read_hashes: dict[str, str] = {}
        self._checkpoint_recorder: Any | None = None
        self._checkpoint_store: Any | None = None
        self.checkpoint_ids: list[str] = []
        self.checkpoint_quota_exceeded = False
        self._turn_tool_calls = 0
        self._turn_session_key = ""
        # Failure-triggered memory hints (plan items 2-4). Injected by the
        # loop, which owns the memory service and the builder's shown-map.
        # None disables hints entirely (the default for tests/subagents).
        self.memory_hints: Any | None = None
        # Workspace mode (UNBOUNDCODE-SESSION-WORKTREE-PLAN §5/§6). "shared"
        # (default) skips the cross-session checkout lock for ordinary
        # mutating tools and relies on read-before-edit hash checks;
        # "isolated" runs in a hidden per-session workspace, where the lock
        # is keyed to that workspace and never contends with other sessions.
        # Loops may override after construction (e.g. /worktree toggle).
        self.workspace_mode: str = getattr(
            getattr(self.settings, "workspace", None), "default_mode", "shared"
        )
        # Canonical project root for checkpoint metadata when no Workspace
        # object is active (subagents and swarm workers working in a hidden
        # workspace root). Empty falls back to canonical_project_root(working).
        self.project_root: str = ""
        # Automatic main-branch monitoring state (isolated workspaces).
        self._workspace_main_seen: str = ""
        self._workspace_main_checked_at: float | None = None
        # Last unresolved error text, for turn-boundary carryover ranking.
        # One-shot: consumed (and cleared) by consume_last_error() at the
        # next build() call, so the ranking bias cannot outlive the failure
        # across quiet turns that make no tool calls.
        self.last_error_text = ""

    def consume_last_error(self) -> str:
        """Return the last unresolved error text and clear it (one-shot)."""

        text = self.last_error_text
        self.last_error_text = ""
        return text

    # ── Turn lifecycle ──────────────────────────────────────────────────────

    def begin_turn(self, session_key: str = "") -> None:
        self.budget.reset()
        self.retry.begin_turn()
        self._turn_tool_calls = 0
        # A loop may have been constructed before its event loop existed, so
        # warm here, on the first turn, where a loop is guaranteed. This runs
        # before the model call and never blocks it; diagnostics are optional.
        try:
            from unboundcode.lsp.manager import get_manager

            get_manager().start_warm(self.working)
        except Exception:  # noqa: BLE001 - diagnostics are optional
            pass
        self.checkpoint_quota_exceeded = False
        self._turn_session_key = session_key
        recorder = self._checkpoint_recorder
        if recorder is not None:
            recorder.begin_turn(session_key)

    def begin_batch(self) -> str | None:
        """Open one checkpoint batch for the next tool-call loop iteration."""
        recorder = self._checkpoint()
        if recorder is None:
            return None
        return recorder.begin_batch()

    async def end_batch(self) -> Any | None:
        """Close the current batch and write its manifest off the event loop."""
        recorder = self._checkpoint_recorder
        if recorder is None:
            return None
        lock = None
        if getattr(recorder, "batch_id", ""):
            # Reconciliation reads the working tree after the last mutating
            # call's per-call lock was released. Hold the checkout lock for
            # the close diff too so no external writer can slip in between.
            from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock

            candidate = CheckoutLock(
                self.working,
                timeout=self.settings.worktree.lock_timeout_seconds,
                lock_dir=Path(self.settings.config_dir) / "locks",
                purpose="checkpoint close",
            )
            try:
                await candidate.acquire()
                lock = candidate
            except CheckoutBusy:
                # Leaving the batch open would lose its before images; the
                # other writer is covered by its own checkpoint, so close
                # anyway and let the journal/manifest capture the state.
                lock = None
        try:
            summary = await asyncio.to_thread(recorder.end_batch)
        except Exception as error:
            from unboundcode.recovery.checkpoints import CheckpointError

            if not (
                isinstance(error, CheckpointError)
                and error.code == "CHECKPOINT_QUOTA"
            ):
                raise
            self.checkpoint_quota_exceeded = True
            # §C9: an over-quota keep still produced a manifest. Report its
            # summary/id instead of discarding them with the error.
            summary = getattr(error, "summary", None)
        finally:
            if lock is not None:
                await lock.release()
        if summary is not None:
            self.checkpoint_ids.append(summary.checkpoint_id)
        return summary

    def checkpoint_recorder(self) -> Any | None:
        """Public accessor for the recorder, used by writes outside a model loop."""
        return self._checkpoint()

    def _project_root_path(self) -> Path:
        """Canonical project root for memory and checkpoint identity.

        A hidden workspace repo canonicalizes to itself, so when an isolated
        Workspace is active use its recorded main project root. Child
        executors (subagents/swarm workers) have no Workspace object; their
        loop sets ``project_root`` from its runtime's canonical main root.
        """
        workspace = self.workspace
        if workspace is not None and workspace.project_root:
            return Path(workspace.project_root)
        if self.project_root:
            return Path(self.project_root)
        from unboundcode.worktrees.paths import canonical_project_root

        return canonical_project_root(self.working)

    def _checkpoint(self) -> Any | None:
        if not self.settings.checkpoint.enabled or self.settings.checkpoint.mode == "off":
            return None
        if self._checkpoint_recorder is not None:
            return self._checkpoint_recorder
        from unboundcode.recovery.checkpoints import CheckpointStore
        from unboundcode.recovery.recorder import CheckpointRecorder
        from unboundcode.worktrees.paths import canonical_checkout_root

        root = self.settings.checkpoint.dir or (
            Path(self.settings.config_dir) / "checkpoints"
        )
        from unboundcode.auth.audit import create_audit_log

        store = CheckpointStore(
            root,
            self.settings.checkpoint,
            audit_log=create_audit_log(self.settings),
            lock_dir=Path(self.settings.config_dir) / "locks",
        )
        worktree = canonical_checkout_root(self.working)
        project = self._project_root_path()
        self._checkpoint_store = store
        self._checkpoint_recorder = CheckpointRecorder(
            store,
            worktree_path=worktree,
            project_path=project,
            config=self.settings.checkpoint,
            session_key=self._turn_session_key,
        )
        if self._turn_session_key:
            self._checkpoint_recorder.begin_turn(self._turn_session_key)
        return self._checkpoint_recorder

    def resolve_path(self, raw: str, *, cwd: str | Path | None = None) -> Path:
        """Resolve a path through the same policy the runtime will use."""
        working = Path(cwd or self.working)
        return pyops.resolve_path(raw, working, self._policy(working))

    def switch_workspace(self, root: str | Path, *, mode: str) -> None:
        """Point this executor at a different working root (plan §6.4).

        Used by the /worktree toggle: entering isolated mode switches to
        the hidden workspace repo; leaving switches back to the main
        checkout. Read hashes are path-keyed, so they are dropped; the
        checkpoint recorder is recreated lazily against the new root.
        In isolated mode the sandbox whitelist is overridden with the
        workspace root so writes cannot bypass isolation via the main
        tree's allowed paths.
        """
        resolved = Path(os.path.expanduser(str(root))).resolve()
        self.roots = [str(resolved)]
        self.working = resolved
        self.workspace_mode = mode
        self.read_hashes.clear()
        self._checkpoint_recorder = None
        self._checkpoint_store = None
        self._workspace_main_seen = ""
        self._workspace_main_checked_at = None

    # ── Isolated workspace lifecycle (plan §6) ──────────────────────────────

    @property
    def workspace(self) -> Any | None:
        """The active isolated Workspace, or None in shared mode."""

        return getattr(self, "_workspace", None)

    def _workspace_manager(self) -> Any:
        from unboundcode.workspaces.manager import WorkspaceManager

        return WorkspaceManager(self.settings)

    async def enter_isolated_workspace(self, session_id: str) -> Any:
        """Provision (or reattach to) the hidden workspace and switch to it.

        Shared → isolated transfer (plan §6.4): changes this session made
        in the shared tree are committed into the hidden repo on top of
        base and verified before the switch; on any failure the session
        stays in shared mode and the error propagates.
        """
        manager = self._workspace_manager()
        main_path = Path(self.roots[0]) if self.roots else self.working
        workspace = manager.load(session_id)
        provisioned = False
        if workspace is None:
            workspace = await asyncio.to_thread(
                manager.provision, main_path, session_id
            )
            provisioned = True
        elif workspace.state == "merged":
            raise RuntimeError(
                "This session's workspace was already merged; start a new "
                "session or run /worktree abort to provision a fresh one."
            )
        if self.workspace_mode == "shared" and provisioned:
            # Transfer this session's shared-tree changes into the fresh
            # workspace. A loaded workspace already holds the session's own
            # work: copying main's dirty tree over it on resume/reattach
            # would import other sessions' edits as session-side changes and
            # could overwrite edits the session had not merged yet.
            await asyncio.to_thread(self._transfer_shared_changes, manager, workspace)
        self._workspace = workspace
        self.switch_workspace(workspace.repo, mode="isolated")
        return workspace

    def _transfer_shared_changes(self, manager: Any, workspace: Any) -> None:
        """Copy the main tree's current state over the hidden repo and
        commit it as a session-side transfer commit when it differs from
        base. The main tree is never modified here.

        Plan §6.4: verify the resulting tree matches before the switch;
        on mismatch raise, which aborts the switch (the session stays in
        shared mode — enter_isolated_workspace only switches after this
        returns).
        """
        import hashlib
        import shutil as _shutil

        from unboundcode.workspaces.manager import (
            dirty_paths_for_transfer,
            workspace_excluded,
        )

        main = workspace.main_path
        repo = workspace.repo
        dirty = dirty_paths_for_transfer(main, workspace.is_git_main)
        changed = False
        transferred: list[str] = []
        submodules = set(workspace.submodule_paths) | set(
            workspace.unprovisioned_submodules
        )
        for rel in dirty:
            if workspace_excluded(rel, manager.patterns) or rel in submodules:
                continue
            source = main / rel
            if source.is_dir() and not source.is_symlink():
                continue  # submodule/dir paths are never copied file-by-file
            transferred.append(rel)
            target = repo / rel
            if target.is_dir() and not target.is_symlink():
                _shutil.rmtree(target, ignore_errors=True)
                changed = True
            elif target.exists() or target.is_symlink():
                target.unlink(missing_ok=True)
                changed = True
            if source.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                import os as _os

                _os.symlink(_os.readlink(source), target)
                changed = True
            elif source.exists() and source.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                _shutil.copy2(source, target)
                changed = True
        if changed:
            manager.commit_turn(workspace, "unboundcode(session): shared-tree transfer")
            # Verify: every transferred path must now hash identically
            # (symlinks compare by target text).
            def _digest(p: Path) -> str | None:
                try:
                    if p.is_symlink():
                        import os as _os

                        return "link:" + _os.readlink(p)
                    return hashlib.sha256(p.read_bytes()).hexdigest()
                except OSError:
                    return None

            mismatched = [
                rel
                for rel in transferred
                if _digest(main / rel) != _digest(repo / rel)
            ]
            if mismatched:
                raise RuntimeError(
                    "Shared-tree transfer verification failed for: "
                    + ", ".join(mismatched[:8])
                    + ". Staying in shared mode; no changes were switched."
                )

    async def auto_merge_workspace_turn(self) -> Any | None:
        """End-of-turn auto-merge that stays isolated (plan §6.5).

        Commits the turn, attempts merge-back into main, and on a clean
        merge folds main in and advances base so the next prompt starts
        synchronized — the session remains isolated. On conflict the
        workspace stays in ``conflict`` state for per-file decisions.
        Returns the MergeResult (or None when not isolated). Never raises
        into the turn.
        """
        workspace = self.workspace
        if workspace is None or self.workspace_mode != "isolated":
            return None
        manager = self._workspace_manager()
        try:
            await asyncio.to_thread(
                manager.commit_turn, workspace, "unboundcode(session): turn"
            )
            return await asyncio.to_thread(
                manager.merge_back, workspace, keep_isolated=True
            )
        except Exception as error:  # noqa: BLE001 - auto-merge must never fail the turn
            from unboundcode.workspaces.manager import MergeResult

            return MergeResult(
                outcome="refused",
                message=f"Auto-merge failed: {error}",
            )

    def decide_workspace_resolution(self, path: str, decision: str) -> None:
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        self._workspace_manager().decide_resolution(workspace, path, decision)

    def decide_all_workspace_resolutions(self, decision: str) -> list[str]:
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        return self._workspace_manager().decide_all_resolutions(workspace, decision)

    async def discard_all_workspace_changes(self) -> list[str]:
        """Discard every change in the isolated workspace, staying isolated.

        Resets the hidden repo to its base snapshot: committed turn work,
        uncommitted edits, and untracked files all go. Unlike abort, the
        workspace (and this session's isolation) survives; unlike
        reject-all, nothing is left to resolve. Main is never touched.
        """
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        manager = self._workspace_manager()
        return await asyncio.to_thread(manager.discard_all_changes, workspace)

    async def commit_workspace_turn(self, label: str = "turn") -> bool:
        """Auto-commit isolated workspace changes at turn end (plan §6.3).

        No-op in shared mode. Runs off the event loop; failures are
        swallowed by the caller contract (never block the turn).
        """
        workspace = self.workspace
        if workspace is None or self.workspace_mode != "isolated":
            return False
        manager = self._workspace_manager()
        return await asyncio.to_thread(
            manager.commit_turn, workspace, f"unboundcode(session): {label}"
        )

    async def sync_workspace(self) -> Any:
        """Advance the workspace base to current main when non-overlapping."""
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        manager = self._workspace_manager()
        return await asyncio.to_thread(manager.sync, workspace)

    async def merge_back_workspace(self) -> Any:
        """Attempt merge-back into main; switch back to shared on success.

        Clean merges apply automatically. Conflicts return the conflict
        result and keep the session isolated for per-file decisions.
        """
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        manager = self._workspace_manager()
        result = await asyncio.to_thread(manager.merge_back, workspace)
        if result.outcome in ("merged", "no_changes"):
            main_path = workspace.main_path
            keep = bool(getattr(self.settings.workspace, "keep_after_merge", False))
            self._workspace = None
            self.switch_workspace(main_path, mode="shared")
            if not keep:
                await asyncio.to_thread(manager.discard, workspace)
        return result

    async def apply_workspace_resolution(self) -> Any:
        """Apply the agent's approved resolution for a conflicted merge-back."""
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        manager = self._workspace_manager()
        result = await asyncio.to_thread(manager.apply_resolution, workspace)
        if result.outcome in ("merged", "no_changes"):
            main_path = workspace.main_path
            keep = bool(getattr(self.settings.workspace, "keep_after_merge", False))
            self._workspace = None
            self.switch_workspace(main_path, mode="shared")
            if not keep:
                await asyncio.to_thread(manager.discard, workspace)
        return result

    def detach_isolated_workspace(self) -> None:
        """Leave the isolated workspace without discarding it.

        Used when the chat switches sessions: the workspace stays on disk
        for its own session to resume, while this executor returns to the
        shared main checkout.
        """
        workspace = self.workspace
        if workspace is None:
            return
        main_path = workspace.main_path
        self._workspace = None
        self.switch_workspace(main_path, mode="shared")

    async def abort_workspace(self) -> None:
        """Discard the isolated workspace and return to the shared tree."""
        workspace = self.workspace
        if workspace is None:
            return
        manager = self._workspace_manager()
        main_path = workspace.main_path
        self._workspace = None
        self.switch_workspace(main_path, mode="shared")
        await asyncio.to_thread(manager.discard, workspace)

    def workspace_main_changes(self) -> dict[str, Any]:
        """What changed in main since branching (read-only investigation)."""
        workspace = self.workspace
        if workspace is None:
            return {"moved": False, "files": [], "shortstat": "", "main_tree": ""}
        return self._workspace_manager().main_changes(workspace)

    async def workspace_main_update(self, *, force: bool = False) -> str | None:
        """Return a context notice when main changed since the last check.

        Runs off the event loop and never raises. Throttled by
        ``workspace.main_check_interval_seconds`` unless ``force`` is set.
        Each distinct main tree is reported once; ``None`` means no new
        information (shared mode, throttled, unchanged, or check failed).
        """
        workspace = self.workspace
        if workspace is None or self.workspace_mode != "isolated":
            return None
        interval = float(
            getattr(
                getattr(self.settings, "workspace", None),
                "main_check_interval_seconds",
                10.0,
            )
            or 0.0
        )
        now = time.monotonic()
        if (
            not force
            and self._workspace_main_checked_at is not None
            and now - self._workspace_main_checked_at < interval
        ):
            return None
        self._workspace_main_checked_at = now
        manager = self._workspace_manager()
        try:
            changes = await asyncio.to_thread(manager.main_changes, workspace)
        except Exception:  # noqa: BLE001 - monitoring never breaks a turn
            return None
        files = changes.get("files") or []
        tree = str(changes.get("main_tree") or "")
        # Include base_sha in the signature: after auto-merge advances base,
        # the same main tree relative to a new base is a distinct state and
        # must be reported again if main later changes to it.
        signature = f"{workspace.base_sha}:{tree}" if tree else "|".join(
            [workspace.base_sha, *(
                f"{item.get('status', '')}:{item.get('path', '')}" for item in files
            )]
        )
        if not changes.get("moved"):
            # Main agrees with base (for example after auto-merge advanced
            # base). Remember its tree so the next new change is reported.
            self._workspace_main_seen = signature
            return None
        if signature and signature == self._workspace_main_seen:
            return None
        self._workspace_main_seen = signature
        lines = [
            "[SYSTEM] Main checkout update (automatic workspace check): "
            "main changed since this isolated workspace's base.",
            "Changed in main:",
        ]
        limit = 50
        for item in files[:limit]:
            status = str(item.get("status") or "?")
            path = str(item.get("path") or "")
            if path:
                lines.append(f"- {status} {path}")
        if len(files) > limit:
            lines.append(f"- ... and {len(files) - limit} more file(s)")
        shortstat = str(changes.get("shortstat") or "").strip()
        if shortstat:
            lines.append(f"Summary: {shortstat}")
        lines.extend(
            [
                "You cannot read the main checkout directly from this isolated "
                "workspace. These changes are not in your working tree yet.",
                "Account for them in your work. A clean per-turn auto-merge "
                "applies your work and folds main into your base at turn end; "
                "overlapping changes become conflicts the user resolves per file.",
            ]
        )
        return "\n".join(lines)

    def workspace_conflict_diff(self, path: str) -> str:
        """Unified diffs for one conflicted path (on-demand paging)."""
        workspace = self.workspace
        if workspace is None:
            raise RuntimeError("No isolated workspace is active in this session.")
        return self._workspace_manager().conflict_diff(workspace, path)

    def workspace_status(self) -> dict[str, Any]:
        workspace = self.workspace
        if workspace is None:
            return {"mode": self.workspace_mode, "active": False}
        manager = self._workspace_manager()
        return {"mode": self.workspace_mode, "active": True, **manager.status(workspace)}

    def list_orphan_workspaces(self) -> list[dict[str, Any]]:
        """Workspaces left behind by other (possibly dead) sessions.

        Crash-recovery discovery (plan §12): a later session can list
        them here and merge/abort by session id without the original
        session being alive.
        """
        manager = self._workspace_manager()
        active_id = self.workspace.session_id if self.workspace else None
        out: list[dict[str, Any]] = []
        for ws in manager.list_workspaces():
            if ws.session_id == active_id:
                continue
            out.append({**ws.to_dict(), "changed_files": manager.changed_files(ws)})
        return out

    async def merge_back_workspace_by_id(self, session_id: str) -> Any:
        """Merge back an orphan workspace by session id (no root switch)."""
        manager = self._workspace_manager()
        workspace = manager.load(session_id)
        if workspace is None:
            raise RuntimeError(f"No workspace recorded for session {session_id!r}.")
        result = await asyncio.to_thread(manager.merge_back, workspace)
        if result.outcome in ("merged", "no_changes"):
            if not bool(getattr(self.settings.workspace, "keep_after_merge", False)):
                await asyncio.to_thread(manager.discard, workspace)
        return result

    async def abort_workspace_by_id(self, session_id: str) -> None:
        """Discard an orphan workspace by session id."""
        manager = self._workspace_manager()
        workspace = manager.load(session_id)
        if workspace is None:
            raise RuntimeError(f"No workspace recorded for session {session_id!r}.")
        await asyncio.to_thread(manager.discard, workspace)

    # ── Policy and limits ───────────────────────────────────────────────────

    def _policy(self, cwd: str | Path) -> dict[str, Any]:
        from unboundcode.auth.policy import SandboxPolicy

        sandbox = SandboxPolicy.from_settings(
            self.settings, project_path=self.working
        )
        # An explicit whitelist is the narrowest source of allowed roots. It
        # must win over the project root the loop passed in. Entries are
        # directory roots; _pattern_root keeps a static prefix for legacy
        # glob-shaped entries, which the gate still matches in full.
        # Isolated mode overrides the whitelist with the session workspace
        # root so writes cannot bypass isolation (plan §6.3).
        if self.workspace_mode == "isolated":
            configured_roots = self.roots
        else:
            configured_roots = sandbox.allowed_paths or self.roots
        roots = [str(_pattern_root(root)) for root in configured_roots]
        roots = roots or [str(Path(cwd).resolve())]
        return {
            "allowed_roots": roots,
            "denied_globs": list(sandbox.denied_paths),
            "max_file_bytes": int(sandbox.max_file_size_bytes),
        }

    def _limits(self) -> dict[str, Any]:
        from unboundcode.auth.policy import SandboxPolicy

        sandbox = SandboxPolicy.from_settings(self.settings, project_path=self.working)
        shell_timeout = min(
            int(self.settings.tools.shell_timeout_default),
            max(1, int(sandbox.exec_timeout_seconds)),
        )
        return {
            "max_bytes": limits.READ_BYTES,
            "max_lines": limits.READ_LINES,
            "max_matches": limits.GREP_MATCHES,
            "max_files": limits.GREP_FILES,
            "max_results": limits.GLOB_RESULTS,
            "max_entries": limits.LIST_ENTRIES,
            "max_calls": limits.BATCH_CALLS,
            "max_file_bytes": limits.MAX_FILE_BYTES,
            "error_bytes": limits.ERROR_BYTES,
            "shell_stdout_bytes": limits.SHELL_STDOUT,
            "shell_stderr_bytes": limits.SHELL_STDERR,
            "shell_combined_bytes": limits.SHELL_COMBINED,
            "shell_timeout": shell_timeout,
            "shell_timeout_limit": max(1, int(sandbox.exec_timeout_seconds)),
            "shell_log_bytes": limits.SHELL_LOG,
        }

    # ── Public API ──────────────────────────────────────────────────────────

    async def call_for_tool(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        cwd: str | Path | None = None,
        call_id: str | None = None,
        capture: bool = False,
        approved_denied_paths: list[str] | None = None,
    ) -> ToolResult:
        op = TOOL_TO_OP.get(tool_name)
        if not op:
            return self._error(
                "NO_CAPABILITY",
                f"No tool runtime operation is mapped for '{tool_name}'",
            )

        prepared = dict(args)
        working = Path(cwd or self.working)
        if call_id and op == "shell":
            # A unique id keeps parallel shell calls from sharing (and
            # truncating) the same log file.
            prepared.setdefault("id", str(call_id))
        if tool_name in ("file_write", "file_edit", "file_delete"):
            path = prepared.get("path")
            if isinstance(path, str) and not prepared.get("expected_hash"):
                digest = self.read_hashes.get(_session_cache_key(path, working))
                if digest:
                    prepared["expected_hash"] = digest
        elif tool_name == "file_move":
            # The hash guards the source: moving a file another agent has
            # since rewritten should fail loudly, not carry the new content
            # to the destination under this session's intent.
            source = prepared.get("source")
            if isinstance(source, str) and not prepared.get("expected_hash"):
                digest = self.read_hashes.get(_session_cache_key(source, working))
                if digest:
                    prepared["expected_hash"] = digest

        recorder = self._checkpoint() if capture else None
        mutating = tool_name in (
            "file_write",
            "file_edit",
            "file_delete",
            "file_move",
            "bash_execute",
        )
        lock = None
        capture_error = ""
        # Shared mode (plan §5.1): no cross-session checkout lock for
        # ordinary mutating tools — read-before-edit hash checks are the
        # safety net. Isolated mode keeps the lock, keyed to the session
        # workspace root, where it never contends with other sessions.
        if mutating and self.workspace_mode != "shared":
            from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock

            lock = CheckoutLock(
                self.working,
                timeout=self.settings.worktree.lock_timeout_seconds,
                lock_dir=Path(self.settings.config_dir) / "locks",
                purpose=f"tool {tool_name}",
            )
            try:
                await lock.acquire()
            except CheckoutBusy as error:
                return self._error("WORKTREE_BUSY", str(error))

        captured = False
        capture_future: asyncio.Future[Any] | None = None
        try:
            if recorder is not None and mutating:
                policy = self._policy(working)
                try:
                    if tool_name == "bash_execute":
                        # §C11: a shell pre-snapshot may hash and copy up to
                        # 2,000 files; keep it off the event loop while the
                        # checkout lock is still held. Shield the thread so a
                        # cancelled call cannot release the lock underneath a
                        # snapshot that is still writing the journal.
                        capture_future = asyncio.ensure_future(
                            asyncio.to_thread(
                                recorder.before_call,
                                tool_name,
                                prepared,
                                cwd=working,
                                policy=policy,
                                call_id=call_id,
                            )
                        )
                        captured = await asyncio.shield(capture_future)
                    else:
                        # File tools (write/edit/delete/move) capture their
                        # target path(s) inside before_call. It must NOT go
                        # through the public capture_path(): that marks the
                        # batch manual (empty batches then still write a
                        # manifest) and skips the required-mode quota check.
                        captured = recorder.before_call(
                            tool_name,
                            prepared,
                            cwd=working,
                            policy=policy,
                            call_id=call_id,
                        )
                except Exception as error:
                    from unboundcode.recovery.checkpoints import CheckpointError

                    if tool_name == "bash_execute":
                        # §C9: over quota in required mode refuses the command
                        # itself, not merely its checkpoint.
                        if (
                            isinstance(error, CheckpointError)
                            and error.code == "CHECKPOINT_QUOTA"
                        ):
                            return self._error("CHECKPOINT_QUOTA", str(error))
                        # Shell capture is best effort: enumeration can be
                        # partial, and the command itself is still useful.
                        capture_error = str(error)
                    else:
                        code = (
                            error.code
                            if isinstance(error, CheckpointError)
                            else "CHECKPOINT_FAILED"
                        )
                        return self._error(code, str(error))

            result = await self.call(
                op,
                prepared,
                cwd=working,
                call_id=call_id,
                approved_denied_paths=approved_denied_paths,
            )
            if recorder is not None and captured:
                result.metadata["checkpoint_id"] = recorder.checkpoint_id
            if recorder is not None and mutating:
                if recorder.partial:
                    result.metadata["checkpoint_degraded"] = True
                if recorder.uncovered:
                    result.metadata["checkpoint_uncovered"] = True
                skipped = getattr(recorder, "skipped", None)
                if skipped:
                    # §C8: a skipped-path-only batch writes no checkpoint, so
                    # the paths are reported on the call result instead.
                    result.metadata["checkpoint_skipped"] = list(skipped)[:100]
            if capture_error:
                result.metadata["checkpoint_degraded"] = True
                result.metadata["checkpoint_error"] = capture_error
        finally:
            if lock is not None:
                if capture_future is not None and not capture_future.done():
                    # §C11: the awaiting task was cancelled while the capture
                    # thread still runs. Hand the lock to its completion
                    # handler instead of releasing it early.
                    self._release_lock_after(lock, capture_future)
                else:
                    await lock.release()

        if result.success:
            path = prepared.get("path")
            digest = result.metadata.get("hash")
            if (
                tool_name in ("file_read", "file_write", "file_edit", "file_stat")
                and isinstance(path, str)
                and isinstance(digest, str)
            ):
                self.read_hashes[_session_cache_key(path, working)] = digest
            hashes = result.metadata.get("hashes")
            if isinstance(hashes, dict):
                for read_path, read_hash in hashes.items():
                    if isinstance(read_path, str) and isinstance(read_hash, str):
                        self.read_hashes[_session_cache_key(read_path, working)] = read_hash
        return result

    @staticmethod
    def _release_lock_after(lock: Any, future: asyncio.Future[Any]) -> None:
        """Release a checkout lock once a cancelled capture thread finishes.

        A ``to_thread`` call cannot be cancelled. Releasing the lock while its
        snapshot thread still writes the journal lets another writer take the
        checkout underneath it (§C11).

        The loop is captured here, where one is guaranteed running. The old
        code called ``get_running_loop()`` inside the done-callback, which
        fires on the thread-pool thread; with no loop running there it raised
        ``RuntimeError``, was swallowed, and the lock leaked forever (live
        token + live pid = the self-heal correctly refused to take over).
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        def done(task: asyncio.Future[Any]) -> None:
            try:
                task.exception()
            except BaseException:  # noqa: BLE001 - cancellation is expected
                pass
            if loop is not None and not loop.is_closed():
                asyncio.run_coroutine_threadsafe(lock.release(), loop)
            else:
                # Loop already gone (shutdown race): release synchronously so
                # the token unregisters and the file is removed regardless.
                try:
                    lock.release_sync()
                except Exception:  # noqa: BLE001 - best-effort cleanup
                    pass

        future.add_done_callback(done)

    async def write_memory_file(
        self,
        path: str | Path,
        data: bytes,
        *,
        cwd: str | Path | None = None,
        capture: bool = True,
        label: str = "memory:save",
    ) -> dict[str, Any]:
        """Write one repository memory file as a normal worktree write.

        Memory fact files take the same checkout lock and checkpoint capture as
        ``file_write``; a save inside a turn therefore joins that turn's batch,
        and a save outside one opens a labelled batch of its own.
        """

        from unboundcode.memstore import repo
        from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
        from unboundcode.worktrees.paths import safe_rel_path

        working = Path(cwd or self.working)
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = working / candidate
        try:
            relative = safe_rel_path(
                os.path.relpath(candidate.resolve(), working.resolve()).replace("\\", "/")
            )
        except ValueError as error:
            raise ValueError(f"memory file is outside the worktree: {path}") from error
        full = working / relative
        lock = CheckoutLock(
            self.working,
            timeout=self.settings.worktree.lock_timeout_seconds,
            lock_dir=Path(self.settings.config_dir) / "locks",
            purpose=f"memory file {relative}",
        )
        try:
            await lock.acquire()
        except CheckoutBusy:
            raise
        try:
            recorder = self._checkpoint() if capture else None
            if recorder is not None:
                recorder.set_label(label)
                recorder.capture_path(
                    str(full),
                    cwd=self.working,
                    policy=self._policy(self.working),
                    source="memory",
                )
            await asyncio.to_thread(repo.atomic_write, full, data)
            return {"path": relative, "bytes": len(data)}
        finally:
            await lock.release()

    async def call(
        self,
        op: str,
        args: dict[str, Any],
        *,
        cwd: str | Path | None = None,
        call_id: str | None = None,
        approved_denied_paths: list[str] | None = None,
    ) -> ToolResult:
        working = Path(cwd or self.working)
        caps = self._limits()
        policy = self._policy(working)
        if approved_denied_paths:
            policy = {**policy, "approved_denied_paths": list(approved_denied_paths)}

        try:
            output, meta = await pyops.run_python(
                op,
                args,
                cwd=working,
                caps=caps,
                policy=policy,
                log_dir=self.log_dir,
                call_id=call_id,
            )
        except pyops.ToolOpError as error:
            return self._error(
                error.code,
                error.message,
                retryable=error.retryable,
                details=error.details,
            )
        except Exception as error:  # noqa: BLE001 - never leak a traceback to the model
            return self._error("INTERNAL", f"{type(error).__name__}: {error}")

        result = ToolResult(success=True, output=output, metadata=dict(meta))
        return self._finish(result)

    async def execute(
        self,
        tool: Tool,
        call: Any,
        *,
        repairs: list[str] | None = None,
        approved_denied_paths: list[str] | None = None,
    ) -> ToolResult:
        """Execute a normalized tool call and apply the retry policy."""
        if not isinstance(call.arguments, dict):
            return self.invalid_arguments_result(
                "Tool arguments must be an object", tool.name, tool=tool
            )
        args = call.arguments

        if "__invalid_json__" in args:
            return self.invalid_json_result(
                str(args["__invalid_json__"]), tool.name, tool=tool
            )

        signature = call_signature(args)
        if self.retry.is_blocked(tool.name, signature):
            blocked = self._error(
                "INVALID_ARGUMENT",
                f"Tool '{tool.name}' already failed validation twice this turn; "
                "no further retries are allowed. Use another approach or ask "
                "the user to clarify.",
            )
            blocked.metadata["retry_exhausted"] = True
            return blocked

        if repairs:
            if not self.retry.note_repairs(len(repairs)):
                # The repair cap already rejected this call; do not also burn
                # a validation-failure slot for the same mistake.
                return self.invalid_arguments_result(
                    "The per-turn repair limit was reached; re-issue the call with "
                    "canonical argument names and types.",
                    tool.name,
                    tool=tool,
                    signature=signature,
                    count_failure=False,
                )

        # Validate against the tool's own schema after repair. A failure here
        # is a model error the loop can correct, not an internal crash; an
        # empty schema (MCP/plugin tools) skips the check entirely.
        problems = validate_arguments(args, tool.parameters or {})
        if problems:
            return self.invalid_arguments_result(
                "; ".join(problems), tool.name, tool=tool, signature=signature
            )

        # M7: enforce the policy's per-turn tool-call cap.
        from unboundcode.auth.policy import SandboxPolicy

        turn_policy = SandboxPolicy.from_settings(
            self.settings, project_path=self.working
        )
        self._turn_tool_calls += 1
        if self._turn_tool_calls > int(turn_policy.max_tool_calls_per_turn):
            return self._error(
                "RESOURCE_LIMIT",
                f"Tool call limit reached for this turn "
                f"({turn_policy.max_tool_calls_per_turn}). Finish and answer.",
            )

        if tool.name in TOOL_TO_OP:
            result = await self.call_for_tool(
                tool.name,
                args,
                call_id=getattr(call, "id", None),
                capture=True,
                approved_denied_paths=approved_denied_paths,
            )
        else:
            # Git, web, browser, memory, MCP, plugins, and subagents are not
            # part of the file/shell runtime; run their own execute() with the
            # same result cap and budget. Mutating git actions take a
            # checkpoint snapshot like a shell command; in shared mode they
            # skip the cross-session checkout lock (plan §5.1).
            if tool.name == "git" and _mutating_git(args):
                from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock

                lock = None
                if self.workspace_mode != "shared":
                    lock = CheckoutLock(
                        self.working,
                        timeout=self.settings.worktree.lock_timeout_seconds,
                        lock_dir=Path(self.settings.config_dir) / "locks",
                        purpose="git mutation",
                    )
                    try:
                        await lock.acquire()
                    except CheckoutBusy as error:
                        return self._error("WORKTREE_BUSY", str(error))
                git_capture: asyncio.Future[Any] | None = None
                try:
                    recorder = self._checkpoint()
                    if recorder is not None:
                        try:
                            # §C11: git mutation capture runs the same git
                            # status/hash walk as a shell snapshot; keep it off
                            # the event loop.
                            git_capture = asyncio.ensure_future(
                                asyncio.to_thread(
                                    recorder.before_git,
                                    cwd=self.working,
                                    policy=self._policy(self.working),
                                )
                            )
                            await asyncio.shield(git_capture)
                        except Exception as error:  # noqa: BLE001 - best effort
                            from unboundcode.recovery.checkpoints import (
                                CheckpointError,
                            )

                            if (
                                isinstance(error, CheckpointError)
                                and error.code == "CHECKPOINT_QUOTA"
                            ):
                                return self._error(
                                    "CHECKPOINT_QUOTA", str(error)
                                )
                            pass
                    result = await self._execute_native(tool, args)
                finally:
                    if lock is not None:
                        if git_capture is not None and not git_capture.done():
                            self._release_lock_after(lock, git_capture)
                        else:
                            await lock.release()
            else:
                result = await self._execute_native(tool, args)
                recorder = self._checkpoint_recorder
                if recorder is not None and tool.name not in _NATIVE_CHECKPOINT_EXEMPT:
                    if recorder.after_native(
                        tool.name,
                        result.metadata.get("touched_paths"),
                    ):
                        result.metadata["checkpoint_uncovered"] = True

        if repairs:
            result.metadata["repaired"] = True
            result.metadata["repairs"] = repairs
            # Tell the model what was fixed, in its own result, so it stops
            # repeating the same alias/type mistake and burning the per-turn
            # repair budget. Notes name shapes only, never argument values.
            if result.output:
                result.output += (
                    "\n[note: your call was auto-repaired: "
                    + "; ".join(repairs)
                    + ". Use the canonical names/types next time.]"
                )
                # _finish already capped and charged the turn budget before
                # this note existed; re-apply the per-result cap so the note
                # can never push output past MAX_RESULT_BYTES. (The budget
                # under-counts by the ~100-byte note — acceptable, and far
                # better than breaking the hard cap.)
                result.output, _ = limits.cap_text(result.output, self.result_cap)
                result.metadata["bytes"] = len(result.output.encode("utf-8"))

        if result.metadata.get("code") in ("INVALID_ARGUMENT", "INVALID_JSON"):
            allowed = self.retry.note_validation_failure(tool.name, signature)
            result.metadata["retry_allowed"] = allowed
            if not allowed:
                result.metadata["retry_exhausted"] = True
                if result.error:
                    result.error = "No further retries for this call. " + result.error
        else:
            self.retry.clear(tool.name, signature)

        return result

    def invalid_json_result(
        self,
        message: str,
        tool_name: str = "",
        *,
        tool: Tool | None = None,
        signature: str | None = None,
    ) -> ToolResult:
        allowed = self.retry.note_validation_failure(
            tool_name or "unknown", signature
        )
        error = (
            "The tool arguments were not valid JSON. Re-issue the call with a valid "
            f"JSON object. ({limits.cap_error(message)})"
        )
        hint = self._argument_hint(tool)
        if hint:
            error += f"\n{hint}"
        if not allowed:
            error += " No further retries for this call; fix the arguments or use another approach."
        return self._finish(
            ToolResult(
                success=False,
                output="",
                error=error,
                metadata={
                    "code": "INVALID_JSON",
                    "retryable": True,
                    "retry_allowed": allowed,
                    "retry_exhausted": not allowed,
                    "touched_paths": [],
                    "truncated": False,
                },
            )
        )

    def invalid_arguments_result(
        self,
        message: str,
        tool_name: str = "",
        *,
        tool: Tool | None = None,
        signature: str | None = None,
        count_failure: bool = True,
    ) -> ToolResult:
        # count_failure=False for rejections already accounted elsewhere
        # (the per-turn repair cap): one mistake must not burn two budgets.
        if count_failure:
            allowed = self.retry.note_validation_failure(
                tool_name or "unknown", signature
            )
        else:
            allowed = not self.retry.is_blocked(tool_name or "unknown", signature)
        error = f"Invalid tool arguments: {limits.cap_error(message)}"
        hint = self._argument_hint(tool)
        if hint:
            error += f"\n{hint}"
        if not allowed:
            error += " No further retries for this call; fix the arguments or use another approach."
        return self._finish(
            ToolResult(
                success=False,
                output="",
                error=error,
                metadata={
                    "code": "INVALID_ARGUMENT",
                    "retryable": True,
                    "retry_allowed": allowed,
                    "retry_exhausted": not allowed,
                    "touched_paths": [],
                    "truncated": False,
                },
            )
        )

    @staticmethod
    def _argument_hint(tool: Tool | None) -> str:
        """A compact schema plus one-line example for a retry."""
        if tool is None:
            return ""
        schema = tool.parameters or {}
        properties = schema.get("properties") or {}
        required = schema.get("required") or []

        def sample(subschema: Any) -> Any:
            if not isinstance(subschema, dict):
                return "..."
            if subschema.get("enum"):
                return subschema["enum"][0]
            kind = subschema.get("type")
            if kind == "string":
                return "string"
            if kind == "integer":
                return 1
            if kind == "number":
                return 1.0
            if kind == "boolean":
                return True
            if kind == "array":
                return []
            if kind == "object":
                return {}
            return "..."

        example = {
            key: sample(properties.get(key)) for key in required if key in properties
        }
        schema_text = json.dumps(schema, separators=(",", ":"))
        example_text = json.dumps(example, separators=(",", ":"))
        return f"Expected parameters: {schema_text}\nExample: {example_text}"

    async def _execute_native(self, tool: Tool, args: dict[str, Any]) -> ToolResult:
        """Run a tool that the file/shell runtime does not implement."""
        if tool.name in ("git", "checkpoint_create", "checkpoint_list", "checkpoint_restore"):
            # Native tools need the session root explicitly; otherwise a web or
            # embedded session would act on the process launch directory.
            args = {**args, "cwd": str(self.working)}
        if tool.name == "checkpoint_create":
            # Manual checkpoints record the canonical project root, not the
            # hidden workspace repo path (same rule as automatic ones).
            args = {**args, "project_root": str(self._project_root_path())}
        if tool.name.startswith("checkpoint_"):
            # The list tool filters to this session unless all_sessions is set.
            args = {**args, "session_key": self._turn_session_key}
        token = _active_recorder.set(self.checkpoint_recorder())
        timeout = tool.timeout_seconds
        if timeout is None:
            timeout = float(self.settings.tools.tool_timeout_seconds)
        try:
            # asyncio.timeout (not wait_for): on 3.11 wait_for can swallow an
            # external cancellation when the tool finishes at the same moment,
            # letting a cancelled turn keep running the tool.
            async with asyncio.timeout(timeout):
                result = await tool.execute(**args)
        except TimeoutError:
            return self._error(
                "TIMEOUT", f"{tool.name} timed out after {timeout:g} seconds"
            )
        except Exception as error:  # noqa: BLE001 - never leak a traceback to the model
            return self._error("INTERNAL", f"{type(error).__name__}: {error}")
        finally:
            _active_recorder.reset(token)
        if not isinstance(result, ToolResult):
            return self._error(
                "INTERNAL", f"{tool.name} returned an invalid result object"
            )
        return self._finish(result)

    # ── Result shaping ──────────────────────────────────────────────────────

    def _error(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        repaired: bool = False,
        repairs: list[str] | None = None,
    ) -> ToolResult:
        metadata: dict[str, Any] = {
            "code": code,
            "touched_paths": [],
            "truncated": False,
        }
        if retryable:
            metadata["retryable"] = True
        if details:
            metadata["details"] = details
            for key in (
                "status",
                "log_path",
                "truncated",
                "next_start_line",
                "next_cursor",
                "next_offset",
                "match",
                "diff",
                "pattern_mode",
            ):
                if key in details and key not in metadata:
                    metadata[key] = details[key]
        if repaired:
            metadata["repaired"] = True
        if repairs:
            metadata["repairs"] = repairs
        partial = ""
        if details and isinstance(details.get("output"), str):
            partial = details["output"]
        return self._finish(
            ToolResult(
                success=False,
                output=partial,
                error=limits.cap_error(message),
                metadata=metadata,
            )
        )

    def _lsp_worktree(self) -> str:
        return self.roots[0] if self.roots else str(self.working)

    def _lsp_drain(self) -> list[str]:
        try:
            from unboundcode.lsp.manager import get_manager

            return get_manager().drain_notes()
        except Exception:  # noqa: BLE001 - diagnostics are optional
            return []

    def _lsp_notify(self, touched: list[str]) -> None:
        if not touched:
            return
        try:
            from unboundcode.lsp.manager import get_manager

            manager = get_manager()
            worktree = self._lsp_worktree()
            for path in touched[:20]:
                manager.notify_changed(path, worktree)
        except Exception:  # noqa: BLE001 - diagnostics never affect a tool result
            pass

    def _finish(self, result: ToolResult) -> ToolResult:
        # Failure-triggered memory hint: resolve it before capping so the
        # per-result cap covers output + hint together (the hint rides the
        # tail and is the first thing truncated when output is already full).
        # Zero cost on healthy results; hints never block the result.
        hint_text = ""
        hint_fact_id: int | None = None
        if result.error:
            result.error = limits.cap_error(result.error)
            self.last_error_text = result.error
            if self.memory_hints is not None:
                hinted = self.memory_hints.hint_for(result.error)
                if hinted:
                    hint_text, hint_fact_id = hinted
                    result.output = (
                        f"{result.output}\n\n" if result.output else ""
                    ) + hint_text
        elif result.success:
            self.last_error_text = ""

        # Always re-cap. A native tool can set truncated=True and still return
        # more than the cap; trusting the flag let oversized output through.
        output, truncated = limits.cap_text(result.output, self.result_cap)
        if truncated:
            result.metadata["truncated"] = True
        result.output = output
        if hint_fact_id is not None and hint_text in result.output:
            result.metadata["memory_hint"] = hint_fact_id
        result.metadata.setdefault("bytes", len(result.output.encode("utf-8")))
        result.metadata.setdefault("lines", len(result.output.splitlines()))
        result.metadata.setdefault("truncated", False)

        if self.checkpoint_quota_exceeded:
            # §C9: the close path sets this; surface it so callers know the
            # store is over quota and no checkpoint was kept.
            result.metadata.setdefault("checkpoint_quota_exceeded", True)

        touched = result.metadata.get("touched_paths") or []
        budgeted, hit = self.budget.consume(result.output, touched)
        if hit:
            result.output = budgeted
            result.metadata["turn_budget_reached"] = True
            result.metadata["truncated"] = True

        # Diagnostics for earlier writes ride on the next tool result. The
        # check itself is debounced off the event loop and never blocks this
        # result; a write only schedules a check.
        notes = self._lsp_drain()
        if notes:
            result.output = (
                f"{result.output}\n\n" if result.output else ""
            ) + "\n".join(notes)
            result.metadata["lsp"] = notes
        if result.success:
            self._lsp_notify([str(path) for path in touched if path])
        return result


_active_recorder: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "unboundcode_active_checkpoint_recorder", default=None
)


def active_checkpoint_recorder() -> Any | None:
    """The recorder of the loop whose tool call is running, or None outside one.

    Memory writes made by a model tool call must land in that loop's batch,
    which is held by the loop's own executor, not by the process executor.
    """
    return _active_recorder.get()


def get_tool_executor(
    settings: Settings | None = None,
    *,
    roots: list[str | Path] | None = None,
) -> ToolExecutor:
    """Return the process-wide executor, creating it on first use."""
    global _executor
    if _executor is None:
        _executor = ToolExecutor(settings, roots=roots)
    return _executor


def set_tool_executor(executor: ToolExecutor | None) -> None:
    """Replace the process-wide executor (tests and embedding)."""
    global _executor
    _executor = executor


@contextlib.contextmanager
def executor_scope(executor: ToolExecutor):
    """Temporarily install an executor."""
    global _executor
    previous = _executor
    _executor = executor
    try:
        yield executor
    finally:
        _executor = previous

"""Workspace providers for swarm tasks.

Worktree mode gives every task its own checkout and branch and merges only in
the integration worktree. Serialized mode holds one checkout lock for the whole
swarm and uses checkpoints to undo a failed task.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from unboundcode.auth.audit import create_audit_log
from unboundcode.config import Settings
from unboundcode.recovery.checkpoints import CheckpointStore
from unboundcode.recovery.recorder import CheckpointRecorder
from unboundcode.worktrees.lock import (
    CheckoutLock,
    begin_checkout_bypass,
    end_checkout_bypass,
)
from unboundcode.worktrees.manager import (
    WorktreeError,
    WorktreeManager,
    refuse_unmerged_checkout,
)
from unboundcode.worktrees.paths import rel_path, safe_rel_path
from unboundcode.worktrees.registry import WorktreeRecord


@dataclass
class WorkerReport:
    text: str = ""
    touched_paths: list[str] = field(default_factory=list)
    error: str = ""
    turn_id: str = ""
    session_key: str = ""


@dataclass
class MergeOutcome:
    success: bool
    head: str | None = None
    conflicts: list[str] = field(default_factory=list)
    code: str = ""
    error: str = ""


def _git(
    cwd: str | Path,
    *args: str,
    timeout: float = 120.0,
) -> subprocess.CompletedProcess[str]:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=cwd)
    if git is None:
        return subprocess.CompletedProcess(
            ["git", *args], 1, "", "git was not found in PATH (or points inside the workspace)"
        )
    try:
        return subprocess.run(
            [git, "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return subprocess.CompletedProcess(
            ["git", *args], 1, "", f"{type(error).__name__}: {error}"
        )


def _identity_args(cwd: Path) -> list[str]:
    # Only synthesize an identity when the checkout has none; never override a
    # user's configured git name or email. Commits AND merges need a committer
    # identity — on a clean runner with no git config, `merge --no-commit`
    # still records the committer and fails without one.
    email = _git(cwd, "config", "user.email")
    if email.returncode != 0 or not email.stdout.strip():
        return [
            "-c",
            "user.name=UnboundCode",
            "-c",
            "user.email=unboundcode@localhost",
        ]
    return []


def _commit(cwd: Path, message: str) -> subprocess.CompletedProcess[str]:
    return _git(cwd, *_identity_args(cwd), "commit", "-m", message)


def _path_matches(
    path: str, patterns: list[str], root: Path | None = None
) -> bool:
    """Match denied globs the same way ``pyops._resolve`` does.

    pyops checks the absolute path and the path relative to each allowed root.
    The basename and ``**/`` shortcuts this function used made ``**/`` patterns
    behave differently in the commit guard than in the sandbox, which let a
    worker commit a file the sandbox denies.
    """
    from unboundcode.tools.pyops import matches_denied_globs

    normalized = path.replace("\\", "/")
    candidates = [normalized]
    if root is not None:
        try:
            candidates.append(
                str((root / normalized).resolve()).replace("\\", "/")
            )
        except OSError:
            pass
    return matches_denied_globs(candidates, patterns)


class WorktreeWorkspaces:
    mode = "worktree"

    def __init__(
        self,
        manager: WorktreeManager,
        *,
        merge_files: int = 5,
        merge_bytes: int = 256 * 1024,
    ) -> None:
        self.manager = manager
        self.merge_files = merge_files
        self.merge_bytes = merge_bytes
        self.record = None
        self.integration_path: Path | None = None
        self.integration_branch: str | None = None
        self.tasks: dict[str, WorktreeRecord] = {}
        self.swarm_id = ""

    async def setup(self, swarm_id: str, *, base: str | None = None) -> None:
        self.swarm_id = swarm_id
        # §W10: `git worktree add` and the submodule update can take minutes.
        self.record = await asyncio.to_thread(
            self.manager.create_swarm, swarm_id, base=base
        )
        self.integration_path = Path(self.record.integration_worktree)
        self.integration_branch = self.record.integration_branch

    def create_task(self, task_id: str) -> Path:
        record = self.manager.create_task(self.swarm_id, task_id)
        self.tasks[task_id] = record
        return Path(record.path)

    def task_path(self, task_id: str) -> Path:
        return Path(self.tasks[task_id].path)

    def commit_task(
        self,
        task_id: str,
        message: str,
        *,
        exclude: list[str] | None = None,
        denied: list[str] | None = None,
    ) -> str | None:
        path = self.task_path(task_id)
        status = _git(path, "status", "--porcelain")
        if status.returncode != 0 or not status.stdout.strip():
            head = _git(path, "rev-parse", "HEAD")
            return head.stdout.strip() if head.returncode == 0 else None
        _git(path, "add", "-A")
        staged = _git(path, "diff", "--cached", "--name-only", "-z")
        patterns = (exclude or []) + (denied or [])
        if staged.returncode == 0 and patterns:
            for raw in staged.stdout.split("\0"):
                if raw and _path_matches(raw, patterns, root=path):
                    _git(path, "reset", "-q", "HEAD", "--", raw)
        if _git(path, "diff", "--cached", "--quiet").returncode == 0:
            head = _git(path, "rev-parse", "HEAD")
            return head.stdout.strip() if head.returncode == 0 else None
        committed = _commit(path, message[:500])
        if committed.returncode != 0:
            raise RuntimeError((committed.stderr or committed.stdout).strip())
        head = _git(path, "rev-parse", "HEAD")
        if head.returncode != 0:
            raise RuntimeError(head.stderr.strip())
        return head.stdout.strip()

    def merge_task(
        self,
        task_id: str,
        head: str | None,
        message: str,
        *,
        merger: Callable[[Path, list[str]], bool] | None = None,
    ) -> MergeOutcome:
        if not head or self.integration_path is None or not self.integration_branch:
            return MergeOutcome(True)
        integration = self.integration_path
        contained = _git(integration, "merge-base", "--is-ancestor", head, self.integration_branch)
        if contained.returncode == 0:
            return MergeOutcome(True, head=head)
        merged = _git(
            integration,
            *_identity_args(integration),
            "merge",
            "--no-ff",
            "--no-commit",
            head,
        )
        conflicts = self._conflicts(integration)
        if merged.returncode != 0 and not conflicts:
            _git(integration, "merge", "--abort")
            return MergeOutcome(
                False,
                code="MERGE_FAILED",
                error=(merged.stderr or merged.stdout).strip(),
            )
        if conflicts:
            if merger is None:
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=conflicts,
                    code="MERGE_CONFLICT",
                    error="Conflicts require a merger agent or manual resolution",
                )
            if len(conflicts) > self.merge_files:
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=conflicts,
                    code="MERGE_TOO_MANY_FILES",
                    error="Conflict set exceeds max_merge_files",
                )
            size = 0
            for relative in conflicts:
                try:
                    size += (integration / relative).stat().st_size
                except OSError:
                    pass
            if size > self.merge_bytes:
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=conflicts,
                    code="MERGE_TOO_LARGE",
                    error="Conflict set exceeds max_merge_bytes",
                )
            if not merger(integration, conflicts):
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=conflicts,
                    code="MERGE_FAILED",
                    error="Merger did not resolve the conflicts",
                )
            if self._markers(integration, conflicts):
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=conflicts,
                    code="MERGE_MARKERS",
                    error="Conflict markers remain",
                )
            _git(integration, "add", "--", *conflicts)
            remaining = self._conflicts(integration)
            if remaining:
                _git(integration, "merge", "--abort")
                return MergeOutcome(
                    False,
                    conflicts=remaining,
                    code="MERGE_UNRESOLVED",
                    error="Conflicted paths remain after the merger",
                )
        merge_head = _git(integration, "rev-parse", "-q", "--verify", "MERGE_HEAD")
        if merge_head.returncode != 0:
            return MergeOutcome(True, head=head)
        committed = _commit(integration, message[:500])
        if committed.returncode != 0:
            _git(integration, "merge", "--abort")
            return MergeOutcome(
                False,
                code="MERGE_COMMIT_FAILED",
                error=(committed.stderr or committed.stdout).strip(),
            )
        head_result = _git(integration, "rev-parse", "HEAD")
        return MergeOutcome(
            True,
            head=head_result.stdout.strip() if head_result.returncode == 0 else None,
        )

    @staticmethod
    def _conflicts(integration: Path) -> list[str]:
        result = _git(integration, "diff", "--name-only", "--diff-filter=U")
        return [line for line in result.stdout.splitlines() if line.strip()]

    @staticmethod
    def _markers(integration: Path, paths: list[str]) -> bool:
        for relative in paths:
            try:
                text = (integration / relative).read_text(
                    encoding="utf-8", errors="replace"
                )
            except OSError:
                continue
            for line in text.splitlines():
                if line.startswith(("<<<<<<<", "=======", ">>>>>>>")):
                    return True
        return False

    async def cleanup(
        self,
        *,
        remove_integration: bool = False,
        keep_tasks: set[str] | None = None,
        force_integration: bool = False,
    ) -> None:
        # §W10: every removal shells out to git; keep cleanup off the loop.
        await asyncio.to_thread(
            self._cleanup_sync,
            remove_integration=remove_integration,
            keep_tasks=keep_tasks,
            force_integration=force_integration,
        )

    def _cleanup_sync(
        self,
        *,
        remove_integration: bool = False,
        keep_tasks: set[str] | None = None,
        force_integration: bool = False,
    ) -> None:
        keep_tasks = keep_tasks or set()
        for task_id in list(self.tasks):
            if task_id in keep_tasks:
                continue
            try:
                record = self.manager.registry.load(self.swarm_id)
                task_record = record.task(task_id) if record is not None else None
                # A task that never reached `merged` is discarded even though
                # the removal guard would otherwise require --force.
                force = task_record is None or task_record.state != "merged"
                if not force and task_record is not None:
                    # §W7: a merged task can still leave excluded files or
                    # submodule directories in its worktree, which git refuses
                    # to remove without --force. Its content is in the
                    # integration branch, so force is safe here.
                    force = self.manager.branch_merged(
                        task_record.branch, self.integration_branch or ""
                    )
                # §N4: if the registry row is already gone, remove from the
                # path and branch this workspace created instead of silently
                # leaking both.
                self.manager.remove_task(
                    self.swarm_id,
                    task_id,
                    force=force,
                    fallback=self.tasks.get(task_id),
                    integration_branch=self.integration_branch or "",
                )
            except Exception:
                continue
            self.tasks.pop(task_id, None)
        if remove_integration and self.record is not None:
            branch = self.integration_branch
            try:
                # The integration branch is intentionally unmerged when the
                # caller asked for `--no-merge`; the branch itself is kept.
                self.manager.remove_swarm(self.swarm_id, force=force_integration)
            except Exception:
                pass
            if branch:
                # §W17: the swarm may have started from a linked worktree.
                # Check the integration branch against that checkout's HEAD,
                # not the main checkout where the project root happens to be.
                checkout = self.manager.checkout_path
                merged = _git(checkout, "branch", "--merged", "HEAD")
                names = {
                    line.strip().lstrip("*+ ").strip()
                    for line in merged.stdout.splitlines()
                    if line.strip()
                }
                if branch in names:
                    # §W8: merged branches have no upstream, so `-D` after the
                    # explicit --merged check is the reliable delete.
                    _git(checkout, "branch", "-D", branch)


class SerializedWorkspaces:
    mode = "serialized"

    def __init__(self, project_path: Path, settings: Settings, *, keep_failed: bool = True):
        self.project_path = project_path
        self.settings = settings
        self.keep_failed = keep_failed
        self.swarm_id = ""
        self.lock: CheckoutLock | None = None
        self.store = CheckpointStore(
            settings.checkpoint.dir
            or (Path(settings.config_dir) / "checkpoints"),
            settings.checkpoint,
            audit_log=create_audit_log(settings),
            lock_dir=Path(settings.config_dir) / "locks",
        )
        self.baselines: dict[str, str | None] = {}
        self.turn_ids: dict[str, list[str]] = {}
        self._bypass_token = None

    async def setup(self, swarm_id: str, *, base: str | None = None) -> None:
        self.swarm_id = swarm_id
        # §W1: serialized mode writes into the user's checkout, so it must
        # apply the same refusals as worktree mode. It cannot honor a base
        # revision at all, and refusing beats silently ignoring it.
        if base:
            raise WorktreeError(
                "REV_PARSE_FAILED",
                "Serialized mode cannot honor a --base revision",
            )
        # §W10: both the unmerged check and the lock constructor shell out to
        # git; keep them off the event loop.
        await asyncio.to_thread(refuse_unmerged_checkout, self.project_path)
        self.lock = await asyncio.to_thread(
            CheckoutLock,
            self.project_path,
            timeout=self.settings.worktree.lock_timeout_seconds,
            lock_dir=Path(self.settings.config_dir) / "locks",
            purpose=f"swarm {swarm_id}",
        )
        await self.lock.acquire()
        # Worker tasks are children of this context. They inherit the bypass
        # and therefore do not deadlock on the lock this swarm already owns.
        self._bypass_token = begin_checkout_bypass(self.project_path)

    def create_task(self, task_id: str) -> Path:
        self.baselines[task_id] = self._baseline(task_id)
        self.turn_ids[task_id] = []
        return self.project_path

    def _baseline(self, task_id: str) -> str | None:
        recorder = CheckpointRecorder(
            self.store,
            worktree_path=self.project_path,
            project_path=self.project_path,
            config=self.settings.checkpoint,
        )
        recorder.begin_turn(f"swarm:{self.swarm_id}:{task_id}")
        recorder.begin_batch()
        # §4.7: the baseline is labeled with the swarm and task ids.
        recorder.set_label(f"swarm:{self.swarm_id}:{task_id}")
        policy = {
            "allowed_roots": [str(self.project_path)],
            "denied_globs": [],
            "max_file_bytes": self.settings.checkpoint.max_file_bytes,
        }
        for relative in self._dirty_paths():
            try:
                recorder.capture_path(
                    relative, cwd=self.project_path, policy=policy
                )
            except Exception:
                continue
        summary = recorder.end_batch()
        return summary.checkpoint_id if summary else None

    def _dirty_paths(self) -> list[str]:
        result: list[str] = []
        status = _git(self.project_path, "status", "--porcelain=v1", "-z", "-uall")
        if status.returncode == 0:
            for item in status.stdout.split("\0"):
                if len(item) >= 4:
                    result.append(item[3:])
            return result
        for path in self.project_path.rglob("*"):
            if path.is_file() and not path.is_symlink():
                try:
                    result.append(rel_path(path, self.project_path))
                except ValueError:
                    continue
        return result

    def commit_task(self, task_id: str, message: str, **kwargs: Any) -> str | None:
        return None

    def merge_task(self, task_id: str, head: str | None, message: str, **kwargs: Any) -> MergeOutcome:
        return MergeOutcome(True)

    def record_turn_checkpoints(self, task_id: str, session_key: str, since: float) -> None:
        records = self.store.list_manifests(
            worktree_path=self.project_path, session_key=session_key
        )
        self.turn_ids.setdefault(task_id, []).extend(
            item.id for item in records if item.created_at >= since
        )

    def restore_task(self, task_id: str) -> None:
        ids = []
        baseline = self.baselines.get(task_id)
        if baseline:
            ids.append(baseline)
        ids.extend(self.turn_ids.get(task_id, []))
        if not ids:
            return
        result = self.store.restore(
            ids,
            worktree_path=self.project_path,
            force=True,
            policy={
                "allowed_roots": [str(self.project_path)],
                "denied_globs": [],
                "max_file_bytes": self.settings.checkpoint.max_file_bytes,
            },
        )
        if result.success:
            try:
                from unboundcode.memstore.repo_sync import notify_restored

                notify_restored(
                    self.project_path, result.restored + result.deleted
                )
            except Exception:
                # The rewind already succeeded; memory repair is best-effort.
                pass

    async def cleanup(
        self,
        *,
        remove_integration: bool = False,
        keep_tasks: set[str] | None = None,
        force_integration: bool = False,
    ) -> None:
        if self._bypass_token is not None:
            end_checkout_bypass(self._bypass_token)
            self._bypass_token = None
        if self.lock is not None:
            await self.lock.release()
            self.lock = None

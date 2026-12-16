"""Worktree lifecycle for isolated swarm tasks.

The manager owns every ``git worktree`` invocation. The orchestrator talks to a
workspace provider, never to git directly. The user's checkout is only touched
by an explicit final merge.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner
from unboundcode.config import WorktreeConfig
from unboundcode.worktrees.paths import (
    canonical_checkout_root,
    canonical_project_root,
    integration_branch as make_integration_branch,
    is_within,
    path_key,
    project_id,
    safe_rel_path,
    task_branch as make_task_branch,
    task_worktree_path,
)
from unboundcode.worktrees.registry import (
    Checkout,
    SwarmRecord,
    WorktreeRecord,
    WorktreeRegistry,
)

_GIT_TIMEOUT = 60.0
_BRANCH_PREFIX = "unboundcode/swarm/"


class WorktreeError(RuntimeError):
    """A worktree operation failed with a stable code."""

    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass
class WorktreeAvailability:
    available: bool
    reason: str = ""
    git_version: str = ""


def _run_git(
    cwd: str | Path,
    *args: str,
    timeout: float = _GIT_TIMEOUT,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=cwd)
    if git is None:
        raise WorktreeError(
            "GIT_UNAVAILABLE",
            "git was not found in PATH (or points inside the workspace)",
        )
    try:
        completed = subprocess.run(
            [git, "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise WorktreeError("GIT_UNAVAILABLE", f"Git is unavailable: {error}") from error
    if check and completed.returncode != 0:
        raise WorktreeError(
            "GIT_FAILED",
            (completed.stderr or completed.stdout or "git command failed").strip(),
        )
    return completed


def _version_tuple(text: str) -> tuple[int, ...]:
    match = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", text)
    if not match:
        return (0,)
    return tuple(int(part) for part in match.groups() if part is not None)


def refuse_unmerged_checkout(checkout_path: str | Path) -> None:
    """Raise ``CHECKOUT_UNMERGED`` when a merge or rebase is in progress.

    Shared by worktree and serialized swarm setup: a serialized fallback that
    skipped this check wrote into a checkout that was mid-merge.
    """
    root = Path(checkout_path)
    status = _run_git(root, "status", "--porcelain")
    if status.returncode == 0 and any(
        line.startswith(("UU", "AA", "DD", "AU", "UA", "DU", "UD"))
        for line in status.stdout.splitlines()
    ):
        raise WorktreeError(
            "CHECKOUT_UNMERGED", "The checkout has unresolved merge paths"
        )
    git_dir = _run_git(root, "rev-parse", "--git-dir")
    if git_dir.returncode == 0:
        directory = root / git_dir.stdout.strip()
        in_progress = (
            "MERGE_HEAD",
            "rebase-merge",
            "rebase-apply",
            "CHERRY_PICK_HEAD",
            "REVERT_HEAD",
        )
        if any((directory / name).exists() for name in in_progress):
            raise WorktreeError(
                "CHECKOUT_UNMERGED", "A merge, rebase, or cherry-pick is in progress"
            )


class WorktreeManager:
    """Create, inspect, and remove worktrees for one project."""

    def __init__(
        self,
        project_path: str | Path | None = None,
        *,
        config: WorktreeConfig | None = None,
        settings: Any | None = None,
        reconcile: bool = True,
    ) -> None:
        self.config = config or (settings.worktree if settings is not None else WorktreeConfig())
        self._settings = settings
        base = Path(project_path or Path.cwd())
        self.project_path = canonical_project_root(base)
        self.checkout_path = canonical_checkout_root(base)
        self.project_id = project_id(self.project_path)
        if self.config.dir is not None:
            self.worktrees_dir = Path(self.config.dir)
        elif settings is not None:
            self.worktrees_dir = Path(settings.config_dir) / "worktrees"
        else:
            # Keep the default in the same place as `worktree list --all`.
            from unboundcode.config import get_settings

            self.worktrees_dir = Path(get_settings().config_dir) / "worktrees"
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.worktrees_dir)
        self.registry = WorktreeRegistry(self.project_id, root=self.worktrees_dir)
        # §4.8 startup reconciliation: git is authoritative, so a row whose
        # path vanished while no process was running is dropped on init. A
        # dry-run CLI must opt out so inspecting does not mutate the registry.
        if reconcile:
            try:
                self.prune()
            except Exception:
                pass

    # ── Availability ────────────────────────────────────────────────────────

    def probe(self) -> WorktreeAvailability:
        if not self.config.enabled:
            return WorktreeAvailability(False, "Worktree isolation is disabled by config")
        try:
            version = _run_git(self.checkout_path, "--version")
        except WorktreeError as error:
            return WorktreeAvailability(False, str(error))
        if version.returncode != 0:
            return WorktreeAvailability(False, "git --version failed")
        version_text = (version.stdout or "").strip()
        if _version_tuple(version_text) < (2, 17):
            return WorktreeAvailability(
                False, f"Git {version_text or 'unknown'} is older than 2.17"
            )
        inside = _run_git(self.checkout_path, "rev-parse", "--is-inside-work-tree")
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return WorktreeAvailability(False, "Not inside a git worktree")
        bare = _run_git(self.checkout_path, "rev-parse", "--is-bare-repository")
        if bare.returncode == 0 and bare.stdout.strip() == "true":
            return WorktreeAvailability(False, "Bare repositories cannot host worktrees")
        listed = _run_git(self.checkout_path, "worktree", "list", "--porcelain")
        if listed.returncode != 0:
            return WorktreeAvailability(False, "git worktree list failed")
        if is_within(self.worktrees_dir, self.project_path):
            return WorktreeAvailability(
                False, "Worktree directory is inside the main checkout"
            )
        try:
            probe_dir = Path(
                tempfile.mkdtemp(prefix=".probe-", dir=self.worktrees_dir)
            )
            restrict_dir_to_owner(probe_dir)
            (probe_dir / ".probe").write_text("ok", encoding="utf-8")
            shutil.rmtree(probe_dir)
        except OSError as error:
            return WorktreeAvailability(False, f"Worktree directory is not writable: {error}")
        return WorktreeAvailability(True, "", version_text)

    # ── Swarm lifecycle ─────────────────────────────────────────────────────

    def create_swarm(
        self,
        swarm_id: str,
        *,
        base: str | None = None,
        integration_branch: str | None = None,
    ) -> SwarmRecord:
        availability = self.probe()
        if not availability.available:
            raise WorktreeError("WORKTREES_UNAVAILABLE", availability.reason)
        self._refuse_unmerged()
        base_ref = base or "HEAD"
        base_sha = self._rev_parse(base_ref)
        branch = integration_branch or make_integration_branch(swarm_id)
        integration = self.worktrees_dir / self.project_id / swarm_id / "integration"
        if integration.exists():
            raise WorktreeError("WORKTREE_EXISTS", f"Integration path exists: {integration}")
        integration.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(integration.parent)
        created_branch = False
        try:
            _run_git(
                self.checkout_path,
                "worktree",
                "add",
                "-b",
                branch,
                str(integration),
                base_sha,
                check=True,
            )
            created_branch = True
            self._sync_submodules(integration)
        except WorktreeError as error:
            # Do not leave a half-created integration checkout behind; the
            # orchestrator will fall back to serialized mode. Only delete a
            # branch this attempt created: an existing branch (for example an
            # orphan from a previous swarm) must survive the failed add.
            _run_git(
                self.checkout_path, "worktree", "remove", "--force", str(integration)
            )
            if created_branch:
                _run_git(self.checkout_path, "branch", "-D", branch)
            _run_git(self.checkout_path, "worktree", "prune")
            raise WorktreeError("WORKTREE_CREATE_FAILED", str(error)) from error
        record = SwarmRecord(
            project_path=str(self.project_path),
            checkout_path=str(self.checkout_path),
            project_id=self.project_id,
            swarm_id=swarm_id,
            base_sha=base_sha,
            checkout_branch=self._current_branch(self.checkout_path),
            integration_branch=branch,
            integration_worktree=str(integration),
            created_at=time.time(),
            state="active",
            worktrees=[],
        )
        self.registry.register(record)
        return record

    def create_task(
        self,
        swarm_id: str,
        task_id: str,
        *,
        base: str | None = None,
    ) -> WorktreeRecord:
        record = self.registry.load(swarm_id)
        if record is None:
            raise WorktreeError("UNKNOWN_SWARM", f"Unknown swarm {swarm_id}")
        branch = make_task_branch(swarm_id, task_id)
        path = task_worktree_path(
            self.worktrees_dir, self.project_id, swarm_id, task_id
        )
        if path.exists():
            raise WorktreeError("WORKTREE_EXISTS", f"Task path exists: {path}")
        base_sha = base
        if base_sha is None:
            base_sha = self._rev_parse(record.integration_branch)
        path.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(path.parent)
        created_branch = False
        try:
            _run_git(
                self.checkout_path,
                "worktree",
                "add",
                "--no-track",
                "-b",
                branch,
                str(path),
                base_sha,
                check=True,
            )
            created_branch = True
            self._sync_submodules(path)
        except WorktreeError as error:
            _run_git(
                self.checkout_path, "worktree", "remove", "--force", str(path)
            )
            if created_branch:
                _run_git(self.checkout_path, "branch", "-D", branch)
            _run_git(self.checkout_path, "worktree", "prune")
            # §4.2/§4.9: the task fails with a stable code instead of writing
            # into the user checkout.
            raise WorktreeError("WORKTREE_CREATE_FAILED", str(error)) from error
        task = WorktreeRecord(
            task_id=str(task_id),
            path=str(path),
            branch=branch,
            base_sha=base_sha,
            created_at=time.time(),
        )
        self.registry.add_task(swarm_id, task)
        return task

    def remove_task(
        self,
        swarm_id: str,
        task_id: str,
        *,
        force: bool = False,
        remove_branch: bool = True,
        fallback: WorktreeRecord | None = None,
        integration_branch: str = "",
    ) -> WorktreeRecord | None:
        record = self.registry.load(swarm_id)
        if record is None:
            if fallback is None:
                return None
            # §N4: a missing registry row must not leave the worktree and
            # branch behind; the caller still holds the record it created.
            record = SwarmRecord(
                project_path=str(self.project_path),
                checkout_path=str(self.checkout_path),
                project_id=self.project_id,
                swarm_id=swarm_id,
                base_sha="",
                checkout_branch=None,
                integration_branch=integration_branch,
                integration_worktree="",
            )
        task = record.task(str(task_id)) or fallback
        if task is None:
            return None
        self._refuse_unsafe_removal(record, task, force=force, integration=False)
        self._remove_registered(record, task, force=force, remove_branch=remove_branch)
        return task

    def remove_swarm(self, swarm_id: str, *, force: bool = False) -> list[WorktreeRecord]:
        record = self.registry.load(swarm_id)
        if record is None:
            return []
        integration = WorktreeRecord(
            task_id="integration",
            path=record.integration_worktree,
            branch=record.integration_branch,
            base_sha=record.base_sha,
        )
        # Refuse before the first removal so a guard never leaves a partly
        # removed swarm behind.
        for task in list(record.worktrees):
            self._refuse_unsafe_removal(record, task, force=force, integration=False)
        self._refuse_unsafe_removal(record, integration, force=force, integration=True)
        removed: list[WorktreeRecord] = []
        for task in list(record.worktrees):
            self._remove_registered(record, task, force=force, remove_branch=True)
            removed.append(task)
        self._remove_registered(record, integration, force=force, remove_branch=False)
        self.registry.unregister_swarm(swarm_id)
        removed.append(integration)
        return removed

    def _refuse_unsafe_removal(
        self,
        record: SwarmRecord,
        task: WorktreeRecord,
        *,
        force: bool,
        integration: bool,
    ) -> None:
        """§4.8: an active task or an unmerged branch needs ``--force``."""
        path = Path(task.path)
        allowed = self.worktrees_dir / self.project_id / record.swarm_id
        if not is_within(path, allowed):
            raise WorktreeError(
                "WORKTREE_OUTSIDE", f"Refusing to remove unmanaged path: {path}"
            )
        if force:
            return
        if not integration and task.state == "active":
            raise WorktreeError(
                "WORKTREE_ACTIVE",
                f"Task {task.task_id} is still active; use --force to remove it",
            )
        if not task.branch:
            return
        base = record.checkout_branch if integration else record.integration_branch
        if not base:
            return
        merged = _run_git(
            self.checkout_path, "merge-base", "--is-ancestor", task.branch, base
        )
        if merged.returncode == 1:
            raise WorktreeError(
                "WORKTREE_UNMERGED",
                f"Branch {task.branch} has commits not merged into {base}; "
                "use --force to remove it",
            )
        # Any other nonzero status means the branch or base ref is gone; there
        # is nothing left to protect.

    def _remove_registered(
        self,
        record: SwarmRecord,
        task: WorktreeRecord,
        *,
        force: bool,
        remove_branch: bool,
    ) -> None:
        path = Path(task.path)
        allowed = self.worktrees_dir / self.project_id / record.swarm_id
        if not is_within(path, allowed):
            raise WorktreeError(
                "WORKTREE_OUTSIDE", f"Refusing to remove unmanaged path: {path}"
            )
        if path.exists():
            completed = _run_git(
                self.checkout_path,
                "worktree",
                "remove",
                *(["--force"] if force else []),
                str(path),
            )
            if completed.returncode != 0:
                raise WorktreeError(
                    "WORKTREE_REMOVE_FAILED",
                    (completed.stderr or completed.stdout or "git worktree remove failed").strip(),
                )
        _run_git(self.checkout_path, "worktree", "prune")
        if remove_branch and task.branch:
            self._delete_branch_if_merged(
                record.integration_branch, task.branch, force=force
            )
        self._prune_manifests(path)
        if task.task_id == "integration":
            return
        self.registry.unregister(record.swarm_id, task.task_id)

    def _prune_manifests(self, worktree_path: Path) -> None:
        """§4.8 step 7: drop old manifests for a removed checkout."""
        settings = self._settings
        if settings is None:
            return
        try:
            from unboundcode.auth.audit import create_audit_log
            from unboundcode.recovery.checkpoints import CheckpointStore

            store = CheckpointStore(
                settings.checkpoint.dir
                or (Path(settings.config_dir) / "checkpoints"),
                settings.checkpoint,
                audit_log=create_audit_log(settings),
                lock_dir=Path(settings.config_dir) / "locks",
            )
            store.prune_worktree(
                str(worktree_path), keep_days=settings.checkpoint.keep_days
            )
        except Exception:
            pass

    def branch_merged(self, branch: str, base: str) -> bool:
        """True when *branch* has no commits outside *base*."""
        if not branch or not base:
            return False
        completed = _run_git(
            self.checkout_path, "merge-base", "--is-ancestor", branch, base
        )
        return completed.returncode == 0

    def _delete_branch_if_merged(
        self, integration: str, branch: str, *, force: bool
    ) -> None:
        if force:
            _run_git(self.checkout_path, "branch", "-D", branch)
            return
        merged = _run_git(self.checkout_path, "branch", "--merged", integration)
        if merged.returncode != 0:
            return
        names = {
            # `git branch` prefixes the current (+) and linked-worktree (*)
            # branches; either marker would hide a merged branch.
            line.strip().lstrip("*+ ").strip()
            for line in merged.stdout.splitlines()
            if line.strip()
        }
        if branch in names:
            # §W8: task branches have no upstream, so `-d` compares against the
            # current HEAD and silently fails; the `--merged` check above is
            # the real guard, so delete with -D.
            _run_git(self.checkout_path, "branch", "-D", branch)

    # ── Reconciliation ──────────────────────────────────────────────────────

    def list_checkouts(self) -> list[Checkout]:
        return self.registry.checkouts(self.project_path)

    def orphans(self) -> list[Checkout]:
        managed = {
            path_key(item.path)
            for record in self.registry.list()
            for item in (*record.worktrees, WorktreeRecord(
                task_id="integration",
                path=record.integration_worktree,
                branch=record.integration_branch,
            ))
        }
        return [
            item
            for item in self.list_checkouts()
            if item.branch
            and item.branch.startswith(_BRANCH_PREFIX)
            and path_key(item.path) not in managed
        ]

    def prune(self, *, dry_run: bool = False) -> list[str]:
        """Remove registry rows whose path disappeared; list unmanaged checkouts."""
        removed: list[str] = []
        for record in self.registry.list():
            for task in list(record.worktrees):
                if Path(task.path).exists():
                    continue
                removed.append(f"{record.swarm_id}:{task.task_id}")
                if not dry_run:
                    self.registry.unregister(record.swarm_id, task.task_id)
            if not Path(record.integration_worktree).exists():
                removed.append(f"{record.swarm_id}:integration")
                if not dry_run:
                    # The integration branch is the base for every task; without
                    # its worktree the whole swarm row is stale. Git remains the
                    # source of truth and leftover task directories are reported
                    # as unmanaged by `orphans()` for inspection.
                    self.registry.unregister_swarm(record.swarm_id)
        if not dry_run:
            _run_git(self.checkout_path, "worktree", "prune")
        return removed

    # ── Helpers ─────────────────────────────────────────────────────────────

    def _sync_submodules(self, worktree: Path) -> None:
        """Materialize submodules once per worktree, bounded by a timeout."""
        if not (worktree / ".gitmodules").exists():
            return
        completed = _run_git(
            worktree,
            "submodule",
            "update",
            "--init",
            "--recursive",
            timeout=300.0,
        )
        if completed.returncode != 0:
            raise WorktreeError(
                "SUBMODULE_FAILED",
                (completed.stderr or completed.stdout or "git submodule update failed").strip(),
            )

    def _rev_parse(self, ref: str) -> str:
        completed = _run_git(self.checkout_path, "rev-parse", ref)
        if completed.returncode != 0:
            raise WorktreeError(
                "REV_PARSE_FAILED", f"Cannot resolve {ref}: {completed.stderr.strip()}"
            )
        return completed.stdout.strip()

    def _current_branch(self, cwd: Path) -> str | None:
        completed = _run_git(cwd, "symbolic-ref", "--short", "HEAD")
        if completed.returncode != 0:
            return None
        return completed.stdout.strip() or None

    def _refuse_unmerged(self) -> None:
        refuse_unmerged_checkout(self.checkout_path)

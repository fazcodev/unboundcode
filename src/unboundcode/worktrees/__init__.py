"""Worktree identity, registration, and single-writer locking."""

from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.paths import (
    WorktreeEntry,
    canonical_checkout_root,
    canonical_project_root,
    git_toplevel,
    integration_branch,
    is_within,
    path_key,
    project_id,
    rel_path,
    safe_rel_path,
    sanitize_task_id,
    task_branch,
    task_worktree_path,
    worktree_entries,
    worktree_id,
)
from unboundcode.worktrees.manager import (
    WorktreeAvailability,
    WorktreeError,
    WorktreeManager,
)
from unboundcode.worktrees.registry import (
    Checkout,
    SwarmRecord,
    WorktreeRecord,
    WorktreeRegistry,
)

__all__ = [
    "Checkout",
    "CheckoutBusy",
    "CheckoutLock",
    "SwarmRecord",
    "WorktreeAvailability",
    "WorktreeEntry",
    "WorktreeError",
    "WorktreeManager",
    "WorktreeRecord",
    "WorktreeRegistry",
    "canonical_checkout_root",
    "canonical_project_root",
    "git_toplevel",
    "integration_branch",
    "is_within",
    "path_key",
    "project_id",
    "rel_path",
    "safe_rel_path",
    "sanitize_task_id",
    "task_branch",
    "task_worktree_path",
    "worktree_entries",
    "worktree_id",
]

"""Isolated per-session workspaces (UNBOUNDCODE-SESSION-WORKTREE-PLAN §6).

A session in isolated mode works in a hidden git repo provisioned under
``<config_dir>/workspaces/<session-id>/repo``. The branch
(``unboundcode/session-<id>``) exists only inside that hidden repo — the
user's repo never sees it. Provisioning is uniform for git and non-git
projects: the hidden repo's ``base`` commit tree equals the main working
tree at activation time, dirty files included.
"""

from unboundcode.workspaces.manager import (
    ConflictFile,
    MergeOutcome,
    MergeResult,
    Workspace,
    WorkspaceError,
    WorkspaceManager,
)

__all__ = [
    "ConflictFile",
    "MergeOutcome",
    "MergeResult",
    "Workspace",
    "WorkspaceError",
    "WorkspaceManager",
]

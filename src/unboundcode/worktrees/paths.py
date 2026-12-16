"""Canonical worktree identity and naming.

This module is the single implementation of the memory §10.8 rule:

* the first ``worktree`` entry from ``git worktree list --porcelain`` is the
  canonical project root;
* every linked worktree of that clone shares the same project id;
* outside git, ``realpath(cwd)`` is the project root.

Step 3 imports these helpers; it must not re-implement the rule.
"""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_GIT_TIMEOUT = 15.0
_TASK_ID_RE = re.compile(r"[^A-Za-z0-9_-]+")
_DRIVE_RE = re.compile(r"^[A-Za-z]:")


@dataclass(frozen=True)
class WorktreeEntry:
    """One block from ``git worktree list --porcelain``."""

    path: Path
    head: str | None = None
    branch: str | None = None
    bare: bool = False
    detached: bool = False
    locked: bool = False
    prunable: bool = False


def _run_git(path: str | Path, *args: str) -> str | None:
    """Run one read-only git command, returning stdout or ``None``."""
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=path)
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _as_directory(path: str | Path) -> Path:
    """Return an absolute, real path, treating a file as its directory."""
    candidate = Path(os.path.expanduser(str(path)))
    if not candidate.is_absolute():
        candidate = Path.cwd() / candidate
    try:
        if candidate.is_file():
            candidate = candidate.parent
    except OSError:
        pass
    return Path(os.path.realpath(candidate))


def path_key(path: str | Path) -> str:
    """Normalize a path for comparison and hashing.

    ``normcase`` folds case on Windows and leaves it alone on POSIX. The key is
    used for identity and lock names, never for display.
    """
    return os.path.normcase(os.path.realpath(str(path)))


def git_toplevel(path: str | Path) -> Path | None:
    """Return the checkout root containing *path*, or ``None`` outside git."""
    candidate = _as_directory(path)
    output = _run_git(candidate, "rev-parse", "--show-toplevel")
    if not output:
        return None
    root = output.strip()
    if not root:
        return None
    return Path(os.path.realpath(root))


def worktree_entries(path: str | Path) -> list[WorktreeEntry]:
    """Return the parsed ``git worktree list --porcelain`` entries."""
    root = git_toplevel(path)
    if root is None:
        return []
    output = _run_git(root, "worktree", "list", "--porcelain")
    if not output:
        return []

    entries: list[WorktreeEntry] = []
    current: dict[str, object] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        raw_path = current.get("path")
        if isinstance(raw_path, str) and raw_path:
            entries.append(
                WorktreeEntry(
                    path=Path(os.path.realpath(raw_path)),
                    head=_optional_str(current.get("head")),
                    branch=_optional_str(current.get("branch")),
                    bare=bool(current.get("bare")),
                    detached=bool(current.get("detached")),
                    locked=bool(current.get("locked")),
                    prunable=bool(current.get("prunable")),
                )
            )
        current = None

    for line in output.splitlines():
        if line.startswith("worktree "):
            flush()
            current = {"path": line[len("worktree ") :]}
            continue
        if current is None or not line:
            continue
        key, _, value = line.partition(" ")
        if key in ("HEAD", "branch"):
            current["head" if key == "HEAD" else "branch"] = value
        elif key in ("bare", "detached", "locked", "prunable"):
            current[key] = True
    flush()
    return entries


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def canonical_checkout_root(path: str | Path) -> Path:
    """Return the invoked checkout root (a linked worktree or the main one)."""
    return git_toplevel(path) or _as_directory(path)


def canonical_project_root(path: str | Path) -> Path:
    """Return the main checkout root for the clone containing *path*."""
    candidate = _as_directory(path)
    root = git_toplevel(candidate)
    if root is None:
        return candidate
    entries = worktree_entries(root)
    if entries:
        return entries[0].path
    return root


def path_identifier(path: str | Path) -> str:
    """Stable id for an already-canonical path.

    This is the one hash used for registry directories, lock names, and the
    dashboard's ``p_``/``w_`` ids. Callers that have already resolved the
    canonical root use this directly instead of spawning git again.
    """

    return hashlib.sha256(path_key(path).encode("utf-8")).hexdigest()[:12]


def _identifier(path: str | Path) -> str:
    return path_identifier(path)


def project_id(path: str | Path) -> str:
    """Stable id shared by every worktree of one clone."""
    return _identifier(canonical_project_root(path))


def worktree_id(path: str | Path) -> str:
    """Stable id for one checkout, used to name its lock."""
    return _identifier(canonical_checkout_root(path))


def is_within(path: str | Path, root: str | Path) -> bool:
    """Return whether *path* is *root* or below it after resolving symlinks."""
    target = path_key(path)
    base = path_key(root)
    try:
        return os.path.commonpath([target, base]) == base
    except ValueError:
        # Different Windows drives have no common path.
        return False


def rel_path(path: str | Path, root: str | Path) -> str:
    """Return a repo-relative POSIX path, or raise ``ValueError``.

    Case is preserved for display and for the manifest; only comparisons use
    ``path_key``. Lowercasing the rel path would corrupt case-sensitive POSIX
    restores and make Windows audit output misleading.
    """
    target = Path(os.path.realpath(str(path)))
    base = Path(os.path.realpath(str(root)))
    if not is_within(target, base):
        raise ValueError(f"{path} is outside {root}")
    relative = os.path.relpath(target, base)
    if relative == ".":
        return ""
    return relative.replace("\\", "/")


def safe_rel_path(value: str) -> str:
    """Normalize a manifest path and reject absolute or traversal forms."""
    if not isinstance(value, str):
        raise ValueError("path must be a string")
    if not value or len(value) > 4096 or "\x00" in value:
        raise ValueError("path is empty, too long, or contains NUL")
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_RE.match(normalized):
        raise ValueError("path must be relative")
    parts = PurePosixPath(normalized).parts
    if any(part == ".." for part in parts):
        raise ValueError("path must not contain '..'")
    clean = [part for part in parts if part not in ("", ".")]
    if not clean:
        raise ValueError("path is empty after normalization")
    return "/".join(clean)


def sanitize_task_id(value: str) -> str:
    """Make a task id safe for a branch and directory component."""
    cleaned = _TASK_ID_RE.sub("_", str(value)).strip("_")
    if not cleaned:
        raise ValueError("task id has no usable characters")
    return cleaned[:32]


def new_swarm_id() -> str:
    return "sw_" + secrets.token_hex(4)


def integration_branch(swarm_id: str) -> str:
    return f"unboundcode/swarm/{swarm_id}/integration"


def task_branch(swarm_id: str, task_id: str) -> str:
    return f"unboundcode/swarm/{swarm_id}/t{sanitize_task_id(task_id)}"


def task_worktree_path(
    worktrees_dir: str | Path,
    project: str,
    swarm_id: str,
    task_id: str,
) -> Path:
    return Path(worktrees_dir) / project / swarm_id / f"t{sanitize_task_id(task_id)}"

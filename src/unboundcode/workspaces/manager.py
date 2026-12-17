"""Hidden per-session workspace provisioning and merge-back.

Plan: UNBOUNDCODE-SESSION-WORKTREE-PLAN.md §6.

One mechanism for git and non-git projects: a hidden git repo whose
``base`` commit tree equals the main working tree at activation (dirty
files included). The session works on an internal branch inside that
repo; merge-back is a three-way merge (``git merge-tree``) against a
temporary commit representing main's *current* state. Clean merges apply
to main; conflicts apply nothing and are reported structurally for the
resolution-proposal flow (§6.6).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.worktrees.manager import WorktreeError, _run_git

_GIT_TIMEOUT = 120.0
_IGNORED_DIRS = {
    ".git", "node_modules", ".venv", "__pycache__", "dist", "build", ".tox",
    ".mypy_cache", ".unboundcode",
}


class WorkspaceError(RuntimeError):
    """Provisioning/merge failure with a stable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Workspace:
    session_id: str
    main_path: Path
    root: Path  # <config_dir>/workspaces/<session-id>
    repo: Path  # root / "repo" — the hidden git working copy
    branch: str
    base_sha: str
    is_git_main: bool
    state: str = "active"  # active | merged | conflict | abandoned
    mode: str = "isolated"
    project_root: str = ""  # canonical project root (memory/checkpoint key)
    previous_base_sha: str = ""  # audit trail for sync() base advances
    # Symlink paths that could not be materialized as real links during
    # provisioning (e.g. Windows without symlink privilege: git checks
    # them out as plain text files). Merge-back skips these paths so a
    # degraded text file can never overwrite main's real link.
    degraded_symlinks: list[str] = field(default_factory=list)
    # Submodule (gitlink) paths in the base tree. Contents are provisioned
    # when reachable; unreachable ones land here and stay opaque — their
    # paths are skipped at apply time (plan §12).
    submodule_paths: list[str] = field(default_factory=list)
    unprovisioned_submodules: list[str] = field(default_factory=list)
    # Per-file resolution decisions for the current conflict round:
    # path -> "approve" (take session version) | "reject" (keep main).
    # Persisted so approvals survive across turns; cleared on apply.
    resolution_decisions: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def meta_path(self) -> Path:
        return self.root / "meta.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "main_path": str(self.main_path),
            "root": str(self.root),
            "repo": str(self.repo),
            "branch": self.branch,
            "base_sha": self.base_sha,
            "is_git_main": self.is_git_main,
            "state": self.state,
            "mode": self.mode,
            "project_root": self.project_root,
            "previous_base_sha": self.previous_base_sha,
            "degraded_symlinks": list(self.degraded_symlinks),
            "submodule_paths": list(self.submodule_paths),
            "unprovisioned_submodules": list(self.unprovisioned_submodules),
            "resolution_decisions": dict(self.resolution_decisions),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Workspace":
        return cls(
            session_id=str(data["session_id"]),
            main_path=Path(data["main_path"]),
            root=Path(data["root"]),
            repo=Path(data["repo"]),
            branch=str(data["branch"]),
            base_sha=str(data["base_sha"]),
            is_git_main=bool(data["is_git_main"]),
            state=str(data.get("state", "active")),
            mode=str(data.get("mode", "isolated")),
            project_root=str(data.get("project_root", "")),
            previous_base_sha=str(data.get("previous_base_sha", "")),
            degraded_symlinks=list(data.get("degraded_symlinks") or []),
            submodule_paths=list(data.get("submodule_paths") or []),
            unprovisioned_submodules=list(data.get("unprovisioned_submodules") or []),
            resolution_decisions=dict(data.get("resolution_decisions") or {}),
            created_at=float(data.get("created_at", 0.0)),
            updated_at=float(data.get("updated_at", 0.0)),
        )

    def save(self) -> None:
        self.updated_at = time.time()
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.meta_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
        os.replace(tmp, self.meta_path)
        restrict_to_owner(self.meta_path)


@dataclass
class ConflictFile:
    """One conflicted path from a merge-back attempt (plan §6.6)."""

    path: str
    kind: str  # content | modify/delete | delete/modify | binary | rename
    base: str | None = None
    main: str | None = None
    session: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "base": self.base,
            "main": self.main,
            "session": self.session,
        }


@dataclass
class MergeResult:
    outcome: str  # merged | conflict | refused | no_changes
    conflicts: list[ConflictFile] = field(default_factory=list)
    changed_files: list[str] = field(default_factory=list)
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "conflicts": [c.to_dict() for c in self.conflicts],
            "changed_files": list(self.changed_files),
            "message": self.message,
        }


# Backwards-friendly alias used in the plan text.
MergeOutcome = MergeResult


def _git_identity_args() -> list[str]:
    return [
        "-c", "user.name=UnboundCode Workspace",
        "-c", "user.email=workspace@unboundcode.invalid",
        "-c", "commit.gpgsign=false",
        "-c", "init.defaultBranch=main",
    ]


def _git_executable(cwd: Path) -> str:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=cwd)
    if git is None:
        raise WorkspaceError(
            "GIT_UNAVAILABLE",
            "git was not found in PATH (or points inside the workspace)",
        )
    return git


def _git(cwd: Path, *args: str, check: bool = True, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    command = [_git_executable(cwd), "-C", str(cwd), *_git_identity_args(), *args]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_GIT_TIMEOUT,
            env={**os.environ, **(env or {})},
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise WorkspaceError("GIT_UNAVAILABLE", f"Git is unavailable: {error}") from error
    if check and completed.returncode != 0:
        raise WorkspaceError(
            "GIT_FAILED",
            f"git {' '.join(args)} failed ({completed.returncode}): "
            f"{(completed.stderr or completed.stdout).strip()}",
        )
    return completed


def _excluded(rel: str, patterns: list[str]) -> bool:
    from unboundcode.recovery.recorder import _matches

    parts = Path(rel).parts
    if any(part in _IGNORED_DIRS for part in parts):
        return True
    return any(_matches(pattern, rel) for pattern in patterns)


def _is_git_repo(path: Path) -> bool:
    completed = _git(path, "rev-parse", "--git-dir", check=False)
    return completed.returncode == 0


def _dirty_paths(main: Path) -> list[str]:
    """Repo-relative paths with uncommitted state (modified/added/deleted/untracked)."""
    completed = _git(main, "status", "--porcelain=v1", "-z", "--untracked-files=all", check=False)
    if completed.returncode != 0:
        return []
    paths: list[str] = []
    items = completed.stdout.split("\0")
    index = 0
    while index < len(items):
        item = items[index]
        index += 1
        if len(item) < 4:
            continue
        status = item[:2]
        raw = item[3:]
        if "R" in status or "C" in status:
            source = items[index] if index < len(items) else ""
            index += 1
            if "R" in status and source:
                # A rename also removes the source path from main's tree;
                # include it so snapshots and overlays delete the old path
                # instead of keeping both old and new files.
                paths.append(source)
        paths.append(raw)
    return paths


def dirty_paths_for_transfer(main: Path, is_git_main: bool) -> list[str]:
    """Paths whose current main-tree state must overlay the hidden repo.

    Git mains: the dirty set vs HEAD. Non-git mains: every non-excluded
    file (the caller applies the exclude patterns).
    """
    if is_git_main:
        return _dirty_paths(main)
    paths: list[str] = []
    for current, dirs, files in os.walk(main):
        dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS]
        for name in files:
            full = Path(current) / name
            paths.append(full.relative_to(main).as_posix())
    return paths


def workspace_excluded(rel: str, patterns: list[str]) -> bool:
    return _excluded(rel, patterns)


def _copy_tree(source: Path, target: Path, patterns: list[str], *, limits: tuple[int, int]) -> tuple[int, int]:
    """Copy source -> target honoring excludes. Returns (files, bytes)."""
    max_files, max_bytes = limits
    count = 0
    total = 0
    for current, dirs, files in os.walk(source):
        current_path = Path(current)
        rel_dir = current_path.relative_to(source)
        dirs[:] = [
            d for d in dirs
            if d not in _IGNORED_DIRS and not (current_path / d).is_symlink()
        ]
        for name in files:
            full = current_path / name
            rel = str((rel_dir / name).as_posix()) if str(rel_dir) != "." else name
            if _excluded(rel, patterns):
                continue
            destination = target / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            if full.is_symlink():
                # Preserve the link itself (plan §12): git records it as a
                # 120000 blob; skipping it would silently drop the path.
                try:
                    os.symlink(os.readlink(full), destination)
                except OSError as error:
                    raise WorkspaceError(
                        "PROVISION_FAILED", f"Cannot copy {full} during provisioning: {error}"
                    ) from error
                count += 1
                continue
            try:
                size = full.stat().st_size
            except OSError as error:
                raise WorkspaceError(
                    "PROVISION_FAILED", f"Cannot read {full} during provisioning: {error}"
                ) from error
            count += 1
            total += size
            if count > max_files or total > max_bytes:
                raise WorkspaceError(
                    "SNAPSHOT_TOO_LARGE",
                    f"Snapshot exceeds workspace guardrails "
                    f"({count} files / {total} bytes; limits {max_files} files / {max_bytes} bytes)",
                )
            try:
                shutil.copy2(full, destination)
            except OSError as error:
                raise WorkspaceError(
                    "PROVISION_FAILED", f"Cannot copy {full} during provisioning: {error}"
                ) from error
    return count, total


class WorkspaceManager:
    """Provision, commit, and merge back hidden per-session workspaces."""

    def __init__(self, settings: Any):
        self.settings = settings
        cfg_dir = Path(settings.config_dir)
        self.root_dir = cfg_dir / "workspaces"
        self.patterns: list[str] = list(getattr(settings.checkpoint, "exclude", []) or [])
        ws_cfg = getattr(settings, "workspace", None)
        self.max_files = int(getattr(ws_cfg, "max_snapshot_files", 200_000))
        self.max_bytes = int(getattr(ws_cfg, "max_snapshot_bytes", 2 * 1024 * 1024 * 1024))

    # ── paths ───────────────────────────────────────────────────────────────

    @staticmethod
    def sanitize_session_id(session_id: str) -> str:
        """Map an arbitrary session id to a safe directory/branch component.

        Conversation ids can contain characters that are unsafe in paths
        or branch names (``:``, ``/``, spaces). Anything outside
        ``[A-Za-z0-9._-]`` becomes ``-``; the result is capped and never
        empty or a dot-segment.
        """
        import re

        cleaned = re.sub(r"[^A-Za-z0-9._-]", "-", str(session_id or "")).strip("-.")
        # Git branch names forbid ".." anywhere; collapse dot runs too.
        while ".." in cleaned:
            cleaned = cleaned.replace("..", "-")
        cleaned = cleaned[:64].strip("-.") or "session"
        if cleaned in (".", ".."):
            cleaned = "session"
        return cleaned

    def workspace_root(self, session_id: str) -> Path:
        return self.root_dir / self.sanitize_session_id(session_id)

    def load(self, session_id: str) -> Workspace | None:
        meta = self.workspace_root(session_id) / "meta.json"
        try:
            data = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return Workspace.from_dict(data)

    def list_workspaces(self) -> list[Workspace]:
        """Every recorded workspace under the workspaces root (crash
        recovery discovery, plan §12): sessions whose process died leave
        their workspace behind; this is how a later session finds them."""
        found: list[Workspace] = []
        if not self.root_dir.is_dir():
            return found
        for child in sorted(self.root_dir.iterdir()):
            meta = child / "meta.json"
            if not meta.is_file():
                continue
            try:
                found.append(Workspace.from_dict(json.loads(meta.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return found

    # ── provisioning ────────────────────────────────────────────────────────

    def provision(self, main_path: str | Path, session_id: str) -> Workspace:
        main = Path(main_path).expanduser().resolve()
        if not main.is_dir():
            raise WorkspaceError("NOT_A_DIRECTORY", f"Not a directory: {main}")
        root = self.workspace_root(session_id)
        repo = root / "repo"
        if root.exists():
            raise WorkspaceError(
                "WORKSPACE_EXISTS", f"Workspace already exists for session {session_id}"
            )
        root.mkdir(parents=True)
        restrict_dir_to_owner(root)
        branch = f"unboundcode/session-{self.sanitize_session_id(session_id)}"
        try:
            is_git = _is_git_repo(main)
            degraded: list[str] = []
            submodules: list[str] = []
            unprovisioned: list[str] = []
            if is_git:
                degraded, unprovisioned = self._provision_from_git(main, repo)
                submodules = self._detect_submodules(repo)
            else:
                self._provision_from_tree(main, repo)
            _git(repo, "checkout", "-q", "-b", branch)
            base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        from unboundcode.worktrees.paths import canonical_project_root

        workspace = Workspace(
            session_id=session_id,
            main_path=main,
            root=root,
            repo=repo,
            branch=branch,
            base_sha=base_sha,
            is_git_main=is_git,
            project_root=str(canonical_project_root(main)),
            degraded_symlinks=degraded,
            submodule_paths=submodules,
            unprovisioned_submodules=unprovisioned,
        )
        workspace.save()
        return workspace

    def _provision_from_git(self, main: Path, repo: Path) -> tuple[list[str], list[str]]:
        """Clone + dirty overlay. Returns (degraded_symlinks,
        unprovisioned_submodules): committed symlinks the platform
        checked out as plain text files because real link creation is
        not permitted, and submodule paths whose contents could not be
        fetched (unreachable remotes)."""
        repo.parent.mkdir(parents=True, exist_ok=True)
        _git(main.parent, "clone", "--local", "-q", str(main), str(repo))
        # Provision submodule contents so the agent can work inside them.
        # Local-path submodules need the file-protocol opt-in (git's SSRF
        # guard); remote failures degrade to recorded-but-empty rather
        # than failing provisioning (contents stay opaque, §12). Skipped
        # entirely when the repo declares no submodules (the common case).
        if (repo / ".gitmodules").is_file():
            _git(
                repo,
                "-c", "protocol.file.allow=always",
                "submodule", "update", "--init", "--recursive", "-q",
                check=False,
            )
        # Overlay the current dirty state so base == main's working tree.
        # Gitlink paths are skipped: an uninitialized submodule reports
        # dirty, and overlaying it would delete the clone's pointer.
        gitlinks = set(self._detect_submodules(main))
        dirty = _dirty_paths(main)
        for rel in dirty:
            if rel in gitlinks:
                continue
            if _excluded(rel, self.patterns):
                continue
            source = main / rel
            target = repo / rel
            if source.is_dir() and not source.is_symlink():
                continue  # untracked directories arrive file-by-file via --untracked-files=all
            if target.exists() or target.is_symlink():
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target, ignore_errors=True)
                else:
                    target.unlink(missing_ok=True)
            if source.is_symlink():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.symlink(os.readlink(source), target)
            elif source.exists() and not source.is_dir():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        _git(repo, "add", "-A")
        # A clean main clones with nothing to commit: base is then the
        # clone's HEAD itself. Only commit when the overlay changed files.
        status = _git(repo, "status", "--porcelain=v1", check=False)
        if status.returncode == 0 and status.stdout.strip():
            _git(repo, "commit", "-q", "-m", "unboundcode workspace base (main snapshot)")
        # Materialize committed symlinks the clone checked out as plain
        # text (Windows without symlink privilege). Where a real link
        # cannot be created, record the path as degraded so merge-back
        # never overwrites main's real link with the text placeholder.
        degraded: list[str] = []
        staged = _git(repo, "ls-files", "-s", "-z", check=False)
        if staged.returncode == 0:
            for entry in staged.stdout.split("\0"):
                if not entry:
                    continue
                meta, _, rel = entry.partition("\t")
                parts = meta.split()
                if not parts or parts[0] != "120000":
                    continue
                target = repo / rel
                if target.is_symlink():
                    continue
                link_target = target.read_text(encoding="utf-8", errors="replace") if target.exists() else ""
                try:
                    target.unlink(missing_ok=True)
                    os.symlink(link_target, target)
                except OSError:
                    degraded.append(rel)
        return degraded, self._unprovisioned_submodules(repo)

    @staticmethod
    def _unprovisioned_submodules(repo: Path) -> list[str]:
        """Recorded submodule paths whose contents are missing/empty in
        the workspace (unreachable remotes). Checked after provisioning:
        a provisioned submodule has files; an unprovisioned one is an
        empty (or absent) directory."""
        paths: list[str] = []
        for rel in WorkspaceManager._detect_submodules(repo):
            target = repo / rel
            try:
                has_content = target.is_dir() and any(target.iterdir())
            except OSError:
                has_content = False
            if not has_content:
                paths.append(rel)
        return paths

    @staticmethod
    def _detect_submodules(repo: Path) -> list[str]:
        """Gitlink (mode 160000) paths in the provisioned tree."""
        staged = _git(repo, "ls-files", "-s", "-z", check=False)
        if staged.returncode != 0:
            return []
        paths: list[str] = []
        for entry in staged.stdout.split("\0"):
            if not entry:
                continue
            meta, _, rel = entry.partition("\t")
            parts = meta.split()
            if parts and parts[0] == "160000":
                paths.append(rel)
        return paths

    def _provision_from_tree(self, main: Path, repo: Path) -> None:
        repo.mkdir(parents=True)
        _copy_tree(main, repo, self.patterns, limits=(self.max_files, self.max_bytes))
        _git(repo, "init", "-q")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", "unboundcode workspace base (main snapshot)")

    # ── per-turn commits ────────────────────────────────────────────────────

    def commit_turn(self, workspace: Workspace, message: str) -> bool:
        """Commit any workspace changes. Returns True when a commit was made.

        Provisioned submodules are committed first (inside the submodule
        repo) so the superproject's `git add -A` captures the new gitlink
        pointer — otherwise submodule edits would be invisible to
        merge-back, which only sees the pointer.
        """
        self._commit_submodules(workspace, message)
        status = _git(workspace.repo, "status", "--porcelain=v1", check=False)
        if status.returncode != 0 or not status.stdout.strip():
            return False
        _git(workspace.repo, "add", "-A")
        _git(workspace.repo, "commit", "-q", "-m", message)
        workspace.updated_at = time.time()
        workspace.save()
        return True

    def _commit_submodules(self, workspace: Workspace, message: str) -> None:
        """Commit dirty content inside each provisioned submodule."""
        for rel in workspace.submodule_paths:
            if rel in workspace.unprovisioned_submodules:
                continue
            sub = workspace.repo / rel
            # Uninitialized submodules have no .git here; git status in
            # the superproject would answer instead, so require a local
            # .git (dir or gitdir file) before treating it as a repo.
            if not (sub / ".git").exists():
                continue
            status = _git(sub, "status", "--porcelain=v1", check=False)
            if status.returncode != 0 or not status.stdout.strip():
                continue
            _git(sub, "add", "-A")
            _git(sub, "commit", "-q", "-m", message, check=False)

    def changed_files(self, workspace: Workspace) -> list[str]:
        """Files the session changed relative to base."""
        completed = _git(
            workspace.repo, "diff", "--name-only", "-z", workspace.base_sha, "HEAD", check=False
        )
        if completed.returncode != 0:
            return []
        return [p for p in completed.stdout.split("\0") if p]

    def discard_all_changes(self, workspace: Workspace) -> list[str]:
        """Discard every session change and reset the workspace to base.

        Stay-isolated counterpart of ``abort`` (which deletes the whole
        workspace): committed turn work, uncommitted edits, staged files,
        and untracked files all go, and the working tree returns to the
        base snapshot. Unlike ``reject-all`` (which only records decisions
        for conflicted paths and still needs ``resolve``), this applies
        immediately. Main is never touched.

        Returns the paths that were changed relative to base (committed
        or not), for reporting. Raises WorkspaceError when the reset
        cannot be verified clean afterwards.
        """
        # Report first: committed diff vs base plus uncommitted paths.
        changed = set(self.changed_files(workspace))
        status = _git(
            workspace.repo,
            "status",
            "--porcelain=v1",
            "-z",
            "--untracked-files=all",
            check=False,
        )
        if status.returncode == 0:
            for entry in status.stdout.split("\0"):
                if len(entry) > 3:
                    changed.add(entry[3:])
        # Hard reset to base: drops committed turn commits (branch pointer
        # moves back) plus staged and unstaged modifications. (git reset
        # has no -f; submodule contents are reset explicitly below.)
        _git(workspace.repo, "reset", "--hard", workspace.base_sha)
        # Remove untracked files/dirs (new files the session created).
        _git(workspace.repo, "clean", "-fdx")
        # Submodule contents: reset each provisioned submodule to the
        # gitlink recorded at base, then clean it, so submodule edits and
        # new files inside them are discarded too.
        for rel in workspace.submodule_paths:
            if rel in workspace.unprovisioned_submodules:
                continue
            sub = workspace.repo / rel
            if not (sub / ".git").exists():
                continue
            _git(sub, "reset", "--hard", check=False)
            _git(sub, "clean", "-fdx", check=False)
        # A conflict round's decisions are moot once everything is back at
        # base; clear them and return the workspace to active.
        workspace.resolution_decisions.clear()
        workspace.state = "active"
        workspace.updated_at = time.time()
        workspace.save()
        # Verify: the tree must now match base exactly.
        after = _git(
            workspace.repo,
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
            check=False,
        )
        if after.returncode != 0 or after.stdout.strip():
            raise WorkspaceError(
                "DISCARD_FAILED",
                "workspace reset to base but the tree is not clean afterwards; "
                "run git status in the workspace to inspect",
            )
        return sorted(changed)

    # ── merge-back ──────────────────────────────────────────────────────────

    def _main_now_commit(self, workspace: Workspace) -> str:
        """A commit in the hidden repo representing main's current tree."""
        repo = workspace.repo
        main = workspace.main_path
        index_env = {"GIT_INDEX_FILE": str(repo / ".git" / "uc-main-index")}
        index_path = Path(index_env["GIT_INDEX_FILE"])
        try:
            if workspace.is_git_main:
                _git(repo, "fetch", "-q", str(main), "HEAD", check=False)
                head = _git(main, "rev-parse", "HEAD", check=False)
                seed = head.stdout.strip() if head.returncode == 0 else None
                if seed:
                    _git(repo, "read-tree", seed, env=index_env)
                dirty = _dirty_paths(main)
                # A dirty submodule reports its directory path. Hashing or
                # removing it would drop the gitlink from main's snapshot;
                # skip it so the index keeps main HEAD's pointer.
                gitlinks = set(self._detect_submodules(main))
            else:
                index_path.unlink(missing_ok=True)
                dirty = None  # overlay everything below
                gitlinks = set()
            if workspace.is_git_main:
                for rel in dirty or []:
                    if rel in gitlinks:
                        continue
                    if _excluded(rel, self.patterns):
                        continue
                    source = main / rel
                    if source.is_symlink():
                        # Symlink blob: target text, mode 120000.
                        blob = subprocess.run(
                            [_git_executable(repo), "-C", str(repo), "hash-object", "-w", "--stdin"],
                            input=os.readlink(source).encode("utf-8"),
                            capture_output=True,
                            timeout=_GIT_TIMEOUT,
                        ).stdout.decode().strip()
                        _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{blob},{rel}", env=index_env)
                    elif source.exists() and source.is_file():
                        blob = _git(repo, "hash-object", "-w", "--", str(source)).stdout.strip()
                        mode = "100755" if os.access(source, os.X_OK) else "100644"
                        _git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{rel}", env=index_env)
                    else:
                        _git(repo, "update-index", "--force-remove", "--", rel, env=index_env, check=False)
            else:
                # Non-git main: full walk every time, but a manifest cache
                # (rel -> [size, mtime_ns, blob]) skips re-hashing files
                # whose stat is unchanged. Correctness never depends on
                # the cache: a stat mismatch always re-hashes.
                manifest_path = repo / ".git" / "uc-main-manifest.json"
                try:
                    manifest: dict[str, list[Any]] = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
                except (OSError, ValueError):
                    manifest = {}
                new_manifest: dict[str, list[Any]] = {}
                count = 0
                for current, dirs, files in os.walk(main):
                    dirs[:] = [d for d in dirs if d not in _IGNORED_DIRS]
                    for name in files:
                        full = Path(current) / name
                        rel = full.relative_to(main).as_posix()
                        if _excluded(rel, self.patterns):
                            continue
                        count += 1
                        if count > self.max_files:
                            raise WorkspaceError(
                                "SNAPSHOT_TOO_LARGE",
                                f"Main snapshot exceeds workspace guardrails ({self.max_files} files)",
                            )
                        try:
                            stat = full.lstat()
                        except OSError:
                            continue
                        cached = manifest.get(rel)
                        if (
                            cached is not None
                            and len(cached) == 3
                            and cached[0] == stat.st_size
                            and cached[1] == stat.st_mtime_ns
                        ):
                            new_manifest[rel] = cached
                            # cached[2] is the combined "mode,blob" string.
                            mode_blob = str(cached[2])
                            _git(repo, "update-index", "--add", "--cacheinfo", f"{mode_blob},{rel}", env=index_env)
                            continue
                        if full.is_symlink():
                            blob = subprocess.run(
                                [_git_executable(repo), "-C", str(repo), "hash-object", "-w", "--stdin"],
                                input=os.readlink(full).encode("utf-8"),
                                capture_output=True,
                                timeout=_GIT_TIMEOUT,
                            ).stdout.decode().strip()
                            mode = "120000"
                        else:
                            blob = _git(repo, "hash-object", "-w", "--", str(full)).stdout.strip()
                            mode = "100755" if os.access(full, os.X_OK) else "100644"
                        new_manifest[rel] = [stat.st_size, stat.st_mtime_ns, f"{mode},{blob}"]
                        _git(repo, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{rel}", env=index_env)
                try:
                    manifest_path.write_text(
                        json.dumps(new_manifest), encoding="utf-8"
                    )
                except OSError:
                    pass  # cache is best-effort
            tree = _git(repo, "write-tree", env=index_env).stdout.strip()
        finally:
            index_path.unlink(missing_ok=True)
        commit = _git(
            repo, "commit-tree", tree, "-m", "unboundcode: main snapshot for merge-back"
        ).stdout.strip()
        return commit

    def apply_resolution(self, workspace: Workspace) -> MergeResult:
        """Apply an approved resolution (plan §6.6 approval action).

        Valid only after a conflicted merge-back. Recomputes the
        three-way merge, then takes the **session branch version** for
        every still-conflicted path (the agent's resolution commit,
        approved by the user) and the cleanly merged version everywhere
        else. Applies under the main checkout lock with the usual
        dirty-overlap refusal. A plain re-merge cannot express this:
        the resolution commit still diverges from base on both sides.
        """
        if workspace.state != "conflict":
            return MergeResult(
                outcome="refused",
                message=(
                    "No approved resolution to apply: run merge-back first "
                    "and resolve conflicts before applying."
                ),
            )
        repo = workspace.repo
        self.commit_turn(workspace, "unboundcode(session): resolution commit")
        main_now = self._main_now_commit(workspace)
        completed = _git(
            repo,
            "merge-tree",
            "--write-tree",
            f"--merge-base={workspace.base_sha}",
            workspace.branch,
            main_now,
            check=False,
        )
        lines = completed.stdout.splitlines()
        if not lines or completed.returncode not in (0, 1):
            raise WorkspaceError(
                "MERGE_FAILED",
                f"git merge-tree failed ({completed.returncode}): "
                f"{(completed.stderr or completed.stdout).strip()}",
            )
        merged_tree = lines[0].strip()
        conflicts = (
            self._parse_merge_conflicts(repo, workspace, main_now, lines[1:])
            if completed.returncode == 1
            else []
        )
        if completed.returncode == 1 and not conflicts:
            raise WorkspaceError(
                "MERGE_FAILED",
                "git merge-tree reported conflicts that could not be parsed; "
                "refusing to apply anything to main.",
            )
        conflict_paths = {conflict.path for conflict in conflicts}
        if workspace.resolution_decisions:
            pruned = {
                path: decision
                for path, decision in workspace.resolution_decisions.items()
                if path in conflict_paths
            }
            if pruned != workspace.resolution_decisions:
                workspace.resolution_decisions = pruned
                workspace.save()
        # Per-file decisions gate the apply: every conflicted path needs
        # an explicit approve (session version) or reject (main version).
        # Undecided paths block with a listing — no silent defaults.
        undecided = [
            c.path for c in conflicts if c.path not in workspace.resolution_decisions
        ]
        if undecided:
            return MergeResult(
                outcome="refused",
                changed_files=undecided,
                conflicts=conflicts,
                message=(
                    "Undecided conflicted file(s): "
                    + ", ".join(undecided)
                    + ". Decide each with /worktree diff <path> "
                    "(View / Approve / Reject menu), or approve-all / "
                    "reject-all, then resolve again."
                ),
            )
        # Build the resolution tree: merged tree with conflicted paths
        # replaced by their decided versions (session for approve, main
        # for reject; removal when the decided side deleted the path).
        index_env = {"GIT_INDEX_FILE": str(repo / ".git" / "uc-res-index")}
        index_path = Path(index_env["GIT_INDEX_FILE"])
        try:
            _git(repo, "read-tree", merged_tree, env=index_env)
            for conflict in conflicts:
                rel = conflict.path
                decided_ref = (
                    workspace.branch
                    if workspace.resolution_decisions.get(rel) == "approve"
                    else main_now
                )
                entry = _git(repo, "ls-tree", decided_ref, "--", rel, check=False)
                parts = entry.stdout.split()
                if entry.returncode == 0 and len(parts) >= 3 and parts[1] in (
                    "blob", "commit"  # commit = submodule gitlink (mode 160000)
                ):
                    _git(
                        repo,
                        "update-index",
                        "--add",
                        "--cacheinfo",
                        f"{parts[0]},{parts[2]},{rel}",
                        env=index_env,
                    )
                else:
                    _git(
                        repo,
                        "update-index",
                        "--force-remove",
                        "--",
                        rel,
                        env=index_env,
                        check=False,
                    )
            resolution_tree = _git(repo, "write-tree", env=index_env).stdout.strip()
        finally:
            index_path.unlink(missing_ok=True)

        changed = self._tree_diff_paths(repo, main_now, resolution_tree)
        if not changed:
            workspace.state = "merged"
            workspace.resolution_decisions.clear()
            workspace.save()
            return MergeResult(outcome="no_changes", message="Resolution matches main.")
        from unboundcode.worktrees.lock import CheckoutLock

        lock = CheckoutLock(
            workspace.main_path,
            timeout=float(getattr(self.settings.worktree, "lock_timeout_seconds", 30)),
            lock_dir=Path(self.settings.config_dir) / "locks",
            purpose="workspace resolution apply",
        )
        if not lock.acquire_sync():
            return MergeResult(
                outcome="refused",
                changed_files=changed,
                message="Main checkout is busy; retry applying the resolution.",
            )
        try:
            refused = self._apply_tree_to_main(
                workspace, repo, resolution_tree, changed, main_now=main_now
            )
        finally:
            lock.release_sync()
        if refused is not None:
            return refused
        workspace.state = "merged"
        workspace.resolution_decisions.clear()
        workspace.save()
        return MergeResult(
            outcome="merged",
            changed_files=changed,
            message=f"Resolution applied ({len(changed)} file(s)).",
        )

    def decide_resolution(
        self, workspace: Workspace, path: str, decision: str
    ) -> None:
        """Record a per-file approve/reject decision for the conflict round."""
        if decision not in ("approve", "reject"):
            raise WorkspaceError(
                "INVALID_DECISION", f"decision must be approve or reject, got {decision!r}"
            )
        workspace.resolution_decisions[path] = decision
        workspace.save()

    def decide_all_resolutions(self, workspace: Workspace, decision: str) -> list[str]:
        """Approve/reject every currently conflicted path. Returns the paths."""
        if decision not in ("approve", "reject"):
            raise WorkspaceError(
                "INVALID_DECISION", f"decision must be approve or reject, got {decision!r}"
            )
        repo = workspace.repo
        self.commit_turn(workspace, "unboundcode(session): resolution commit")
        main_now = self._main_now_commit(workspace)
        completed = _git(
            repo,
            "merge-tree",
            "--write-tree",
            f"--merge-base={workspace.base_sha}",
            workspace.branch,
            main_now,
            check=False,
        )
        lines = completed.stdout.splitlines()
        conflicts = (
            self._parse_merge_conflicts(repo, workspace, main_now, lines[1:])
            if completed.returncode == 1 and lines
            else []
        )
        paths = [c.path for c in conflicts]
        for path in paths:
            workspace.resolution_decisions[path] = decision
        workspace.save()
        return paths

    def _blob_text(self, repo: Path, ref: str, rel: str) -> str | None:
        completed = _git(repo, "show", f"{ref}:{rel}", check=False)
        if completed.returncode != 0:
            return None
        return completed.stdout

    def merge_back(
        self,
        workspace: Workspace,
        *,
        keep_isolated: bool = False,
    ) -> MergeResult:
        """Three-way merge of the session branch into main (plan §6.5).

        Clean merges always apply to main's working tree without prompting.
        Conflicts apply nothing and are returned structurally. Refuses when
        main has dirty files overlapping the paths the merge would touch.

        With ``keep_isolated=True`` (per-turn auto-merge) a clean apply is
        followed by folding main-now into the session branch and advancing
        base, so the next turn starts synchronized and stays isolated
        instead of re-conflicting against the same base forever.
        """
        repo = workspace.repo
        self.commit_turn(workspace, "unboundcode(session): pre-merge commit")
        main_now = self._main_now_commit(workspace)

        completed = _git(
            repo,
            "merge-tree",
            "--write-tree",
            f"--merge-base={workspace.base_sha}",
            workspace.branch,
            main_now,
            check=False,
        )
        lines = completed.stdout.splitlines()
        if completed.returncode == 0 and lines:
            merged_tree = lines[0].strip()
            conflicts: list[ConflictFile] = []
        elif completed.returncode == 1 and lines:
            merged_tree = lines[0].strip()
            conflicts = self._parse_merge_conflicts(repo, workspace, main_now, lines[1:])
            if not conflicts:
                # Never apply a conflicted tree just because its output could
                # not be parsed (odd git version, SHA-256 hashes, unusual
                # path bytes): that would write conflict markers into main.
                raise WorkspaceError(
                    "MERGE_FAILED",
                    "git merge-tree reported conflicts that could not be "
                    "parsed; refusing to apply anything to main.",
                )
        else:
            raise WorkspaceError(
                "MERGE_FAILED",
                f"git merge-tree failed ({completed.returncode}): "
                f"{(completed.stderr or completed.stdout).strip()}",
            )

        if conflicts:
            # A conflict round only keeps decisions for paths still in
            # conflict. Stale decisions for paths that dropped out must not
            # auto-apply if they conflict again later.
            conflict_paths = {conflict.path for conflict in conflicts}
            workspace.resolution_decisions = {
                path: decision
                for path, decision in workspace.resolution_decisions.items()
                if path in conflict_paths
            }
            workspace.state = "conflict"
            workspace.save()
            return MergeResult(
                outcome="conflict",
                conflicts=conflicts,
                message=(
                    "Session changes conflict with main; nothing was applied. "
                    "Review the resolution proposal before merging."
                ),
            )

        changed = self._tree_diff_paths(repo, main_now, merged_tree)
        if not changed:
            workspace.resolution_decisions.clear()
            if keep_isolated:
                # Nothing to apply, but main may have moved: fold it in so
                # the next turn starts from a current base.
                self._fold_main_into_branch(workspace, main_now, merged_tree)
                workspace.state = "active"
            else:
                workspace.state = "merged"
            workspace.save()
            return MergeResult(outcome="no_changes", message="No session changes to merge.")

        # §6.5 step 1: hold the main checkout lock briefly while applying,
        # so two merge-backs (or a merge racing a checkpoint close) cannot
        # interleave writes to main. The merge computation above touches
        # only the hidden repo and needs no lock.
        from unboundcode.worktrees.lock import CheckoutLock

        lock = CheckoutLock(
            workspace.main_path,
            timeout=float(getattr(self.settings.worktree, "lock_timeout_seconds", 30)),
            lock_dir=Path(self.settings.config_dir) / "locks",
            purpose="workspace merge-back",
        )
        if not lock.acquire_sync():
            return MergeResult(
                outcome="refused",
                changed_files=changed,
                message=(
                    "Main checkout is busy (another writer holds the lock); "
                    "retry the merge in a moment."
                ),
            )
        try:
            refused = self._apply_tree_to_main(
                workspace, repo, merged_tree, changed, main_now=main_now
            )
        finally:
            lock.release_sync()
        if refused is not None:
            return refused

        workspace.resolution_decisions.clear()
        if keep_isolated:
            self._fold_main_into_branch(workspace, main_now, merged_tree)
            workspace.state = "active"
            workspace.save()
            return MergeResult(
                outcome="merged",
                changed_files=changed,
                message=f"Merged {len(changed)} file(s) into main; session stays isolated.",
            )

        workspace.state = "merged"
        workspace.save()
        return MergeResult(
            outcome="merged",
            changed_files=changed,
            message=f"Merged {len(changed)} file(s) into main.",
        )

    def _fold_main_into_branch(
        self, workspace: Workspace, main_now: str, merged_tree: str
    ) -> None:
        """After a clean apply: move the session branch to the merged tree
        (merge commit over branch head + main_now) and advance base to a
        commit of that same merged tree, so the next turn's three-way
        merge starts from the state both sides now agree on. (Base must
        be the merged tree, not main_now: main_now predates the apply, so
        the session's own just-merged change would look divergent.)
        The working tree is reset to the new branch head (turn work was
        already committed by merge_back's commit_turn)."""
        repo = workspace.repo
        branch_head = _git(repo, "rev-parse", workspace.branch).stdout.strip()
        merge_commit = _git(
            repo,
            "commit-tree",
            merged_tree,
            "-p",
            branch_head,
            "-p",
            main_now,
            "-m",
            "unboundcode(session): auto-merge sync",
        ).stdout.strip()
        _git(repo, "update-ref", f"refs/heads/{workspace.branch}", merge_commit)
        _git(repo, "reset", "-q", "--hard", workspace.branch)
        base_commit = _git(
            repo,
            "commit-tree",
            merged_tree,
            "-p",
            main_now,
            "-m",
            "unboundcode(session): base after auto-merge",
        ).stdout.strip()
        workspace.previous_base_sha = workspace.base_sha
        workspace.base_sha = base_commit

    def sync(self, workspace: Workspace) -> MergeResult:
        """Advance base to current main when the session side does not
        overlap main's movement (plan §6.5 rebase/sync).

        Commits pending turn work first. When session and main changed
        the same files differently, sync refuses (the eventual merge-back
        will surface the conflict). The old base sha is recorded in
        meta.json for audit.
        """
        repo = workspace.repo
        self.commit_turn(workspace, "unboundcode(session): pre-sync commit")
        main_now = self._main_now_commit(workspace)
        session_files = set(self.changed_files(workspace))
        main_files = set(self._tree_diff_paths(repo, workspace.base_sha, main_now))
        overlap = sorted(session_files & main_files)
        # Identical changes on both sides are not overlap.
        real_overlap = []
        for rel in overlap:
            if self._blob_text(repo, workspace.branch, rel) != self._blob_text(
                repo, main_now, rel
            ):
                real_overlap.append(rel)
        if real_overlap:
            return MergeResult(
                outcome="refused",
                changed_files=real_overlap,
                message=(
                    "Cannot sync: session and main both changed "
                    f"{', '.join(real_overlap)}. Resolve via merge-back."
                ),
            )
        # Advancing base alone would make main's changes look like session
        # deletions at merge-back (base=new, session=old, main=new → take
        # session). Fold main_now into the session branch first — via
        # merge-tree + commit-tree, since main_now is a parentless
        # snapshot commit and a working-tree merge would hit
        # unrelated-history add/add conflicts. Clean by the non-overlap
        # precondition above; a conflict here refuses the sync.
        branch_head = _git(repo, "rev-parse", workspace.branch).stdout.strip()
        completed = _git(
            repo,
            "merge-tree",
            "--write-tree",
            f"--merge-base={workspace.base_sha}",
            workspace.branch,
            main_now,
            check=False,
        )
        lines = completed.stdout.splitlines()
        if completed.returncode != 0 or not lines:
            return MergeResult(
                outcome="refused",
                message=(
                    "Cannot sync: merging current main into the session "
                    "branch conflicts. Resolve via merge-back instead."
                ),
            )
        merged_tree = lines[0].strip()
        merge_commit = _git(
            repo,
            "commit-tree",
            merged_tree,
            "-p",
            branch_head,
            "-p",
            main_now,
            "-m",
            "unboundcode(session): sync main",
        ).stdout.strip()
        _git(repo, "update-ref", f"refs/heads/{workspace.branch}", merge_commit)
        _git(repo, "reset", "-q", "--hard", workspace.branch)
        old_base = workspace.base_sha
        workspace.base_sha = main_now
        workspace.previous_base_sha = old_base
        # A successful sync settles any earlier conflict round: its decisions
        # and conflict state no longer apply.
        workspace.resolution_decisions.clear()
        workspace.state = "active"
        workspace.save()
        return MergeResult(
            outcome="merged",
            message=f"Base advanced ({old_base[:8]} -> {main_now[:8]}).",
        )

    def _parse_merge_conflicts(
        self, repo: Path, workspace: Workspace, main_now: str, lines: list[str]
    ) -> list[ConflictFile]:
        """Parse `git merge-tree --write-tree` conflict output.

        Format (git ≥ 2.38): line 1 is the tree OID; conflicted-file-info
        lines are ``<mode> <oid> <stage>\\t<path>`` (stage 1=base, 2=ours,
        3=theirs — ours is the session branch here); then a blank line and
        informational messages such as ``CONFLICT (content): ...``.
        """
        import re

        # Object ids are 40 hex chars for SHA-1 and 64 for SHA-256 repos.
        info_re = re.compile(r"^\d{6} [0-9a-f]{40,64} ([123])\t(.+)$")
        stages: dict[str, set[int]] = {}
        order: list[str] = []
        for line in lines:
            match = info_re.match(line)
            if not match:
                continue
            stage = int(match.group(1))
            path = match.group(2).strip()
            if path not in stages:
                stages[path] = set()
                order.append(path)
            stages[path].add(stage)
        conflicts: list[ConflictFile] = []
        for path in order:
            present = stages[path]
            # Stage presence is deterministic across git versions (message
            # wording is not): missing stage 2 = deleted in session,
            # missing stage 3 = deleted in main, all stages = content.
            if present == {1, 3} or present == {1, 2}:
                kind = "modify/delete"
            elif present == {2, 3}:
                kind = "add/add"
            else:
                kind = "content"
                # Binary both-changed: still a conflict (never guess), but
                # label it so the proposal can say so. NUL byte heuristic
                # matches git's own binary detection closely enough here.
                for ref in (workspace.base_sha, workspace.branch, main_now):
                    text = self._blob_text(repo, ref, path)
                    if text is not None and "\x00" in text:
                        kind = "binary"
                        break
            conflicts.append(
                ConflictFile(
                    path=path,
                    kind=kind,
                    base=self._blob_text(repo, workspace.base_sha, path),
                    main=self._blob_text(repo, main_now, path),
                    session=self._blob_text(repo, workspace.branch, path),
                )
            )
        return conflicts

    def _tree_diff_paths(self, repo: Path, from_ref: str, to_tree: str) -> list[str]:
        # --no-renames: a rename must surface as delete+add so BOTH paths
        # are applied to main (with rename detection, --name-only lists
        # only the destination and the source deletion would be lost).
        completed = _git(
            repo, "diff", "--name-only", "-z", "--no-renames", from_ref, to_tree, check=False
        )
        if completed.returncode != 0:
            return []
        return [p for p in completed.stdout.split("\0") if p]

    def _git_path_matches_snapshot(
        self,
        main: Path,
        repo: Path,
        main_now: str,
        rel: str,
        dirty: set[str],
    ) -> bool:
        """True when main's current working state for `rel` still equals
        the main snapshot tree entry. Uses main's own git filters so
        CRLF/attribute-normalized clean files compare equal (a raw byte
        check would misread every autocrlf working file as changed)."""
        entry = _git(repo, "ls-tree", main_now, "--", rel, check=False)
        parts = entry.stdout.split()
        snap_mode = parts[0] if len(parts) >= 3 else ""
        snap_oid = parts[2] if len(parts) >= 3 else None
        current = main / rel
        if snap_mode == "160000":
            # Gitlink: dirty submodule or a moved pointer is a change.
            if rel in dirty:
                return False
            if (current / ".git").exists():
                head = _git(current, "rev-parse", "HEAD", check=False)
                if head.returncode == 0 and head.stdout.strip() != snap_oid:
                    return False
            return True
        if snap_oid is None:
            return not (current.exists() or current.is_symlink())
        if current.is_symlink():
            if snap_mode != "120000":
                return False
            completed = subprocess.run(
                [_git_executable(main), "-C", str(main), "hash-object", "--stdin"],
                input=os.fsencode(os.readlink(current)),
                capture_output=True,
                timeout=_GIT_TIMEOUT,
            )
            return (
                completed.returncode == 0
                and completed.stdout.decode().strip() == snap_oid
            )
        if current.is_file():
            if snap_mode not in ("100644", "100755"):
                return False
            completed = subprocess.run(
                [
                    _git_executable(main),
                    "-C",
                    str(main),
                    "hash-object",
                    f"--path={rel}",
                    "--",
                    str(current),
                ],
                capture_output=True,
                timeout=_GIT_TIMEOUT,
            )
            return (
                completed.returncode == 0
                and completed.stdout.decode().strip() == snap_oid
            )
        # Snapshot had a file; current path is missing or is a directory.
        return False

    def _apply_tree_to_main(
        self,
        workspace: Workspace,
        repo: Path,
        merged_tree: str,
        changed: list[str],
        main_now: str | None = None,
    ) -> MergeResult | None:
        """Write merged-tree versions of `changed` paths into main.

        Returns a refusal MergeResult when main's state changed on a path
        this merge would touch; None on success. Overlap is content-aware
        when `main_now` is given: a path whose current content still equals
        the snapshot is safe (it was captured in the merge computation —
        e.g. our own previous per-turn apply, which leaves main dirty
        vs HEAD by design); only paths changed *after* the snapshot
        block the apply.
        """
        main = workspace.main_path
        # Compare every path this merge would write with the snapshot used
        # for the merge computation. For a git main this catches both dirty
        # worktree edits and commits made after the snapshot (a clean path
        # is absent from _dirty_paths, so filtering by dirty state would miss
        # a concurrent main commit and overwrite it); for a non-git main it
        # is the only overlap check available.
        candidates = sorted(set(changed))
        overlap: list[str] = []
        dirty = set(_dirty_paths(main)) if workspace.is_git_main else set()
        for rel in candidates:
            if main_now is None:
                overlap.append(rel)
                continue
            if workspace.is_git_main:
                if not self._git_path_matches_snapshot(
                    main, repo, main_now, rel, dirty
                ):
                    overlap.append(rel)
                continue
            snapshot = subprocess.run(
                [_git_executable(repo), "-C", str(repo), "cat-file", "-p", f"{main_now}:{rel}"],
                capture_output=True,
                timeout=_GIT_TIMEOUT,
            )
            current = main / rel
            if current.is_symlink():
                current_bytes = os.readlink(current).encode("utf-8")
            elif current.is_file():
                current_bytes = current.read_bytes()
            else:
                current_bytes = None
            snapshot_bytes = snapshot.stdout if snapshot.returncode == 0 else None
            if current_bytes != snapshot_bytes:
                overlap.append(rel)
        if overlap:
            return MergeResult(
                outcome="refused",
                changed_files=changed,
                message=(
                    "Main changed in files this merge would touch: "
                    f"{', '.join(overlap)}. Commit, stash, or revert them "
                    "in main first, then retry the merge."
                ),
            )
        degraded = set(workspace.degraded_symlinks) | set(
            workspace.unprovisioned_submodules
        )
        for rel in changed:
            if rel in degraded:
                # Degraded symlink (text placeholder) or unprovisioned
                # submodule (empty dir): applying would destroy main's
                # real link / contents. Skip; the pointer itself still
                # merges via the tree diff on the main side.
                continue
            # Provisioned submodule gitlink: fetch the merged pointer
            # commit from the workspace submodule into main's submodule
            # and check it out there (the superproject only stores the
            # pointer; the objects live in the submodule's own store).
            entry = _git(repo, "ls-tree", merged_tree, "--", rel, check=False)
            entry_parts = entry.stdout.split()
            if entry_parts and entry_parts[0] == "160000":
                self._apply_submodule_pointer(workspace, rel, entry_parts[2])
                continue
            target = main / rel
            # Binary-safe read: `git show` through the text-mode _git helper
            # would corrupt non-UTF-8 content (errors="replace" round-trip).
            blob = subprocess.run(
                [_git_executable(repo), "-C", str(repo), "cat-file", "-p", f"{merged_tree}:{rel}"],
                capture_output=True,
                timeout=_GIT_TIMEOUT,
            )
            if blob.returncode != 0:
                # Deleted in the merged tree.
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists() or target.is_symlink():
                    target.unlink(missing_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Symlink entries (mode 120000): recreate the link instead of
            # writing the target text as file content.
            entry = _git(repo, "ls-tree", merged_tree, "--", rel, check=False)
            mode = entry.stdout.split()[0] if entry.returncode == 0 and entry.stdout.split() else ""
            if mode == "120000":
                if target.is_dir() and not target.is_symlink():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists() or target.is_symlink():
                    target.unlink(missing_ok=True)
                os.symlink(blob.stdout.decode("utf-8", errors="replace"), target)
                continue
            if target.is_symlink():
                target.unlink(missing_ok=True)
            target.write_bytes(blob.stdout)
        return None

    def _apply_submodule_pointer(
        self, workspace: Workspace, rel: str, pointer_sha: str
    ) -> None:
        """Fetch the merged submodule commit into main's submodule and
        check it out. Best-effort per path: on any failure the pointer
        in main's index is left for `git submodule update` to resolve,
        and the path is recorded as unprovisioned for visibility."""
        main_sub = workspace.main_path / rel
        ws_sub = workspace.repo / rel
        if not (ws_sub / ".git").exists():
            return
        main_sub.parent.mkdir(parents=True, exist_ok=True)
        if not (main_sub / ".git").exists():
            # Initialize main's submodule checkout from the workspace copy.
            init = _git(
                workspace.main_path,
                "-c", "protocol.file.allow=always",
                "submodule", "update", "--init", "--", rel,
                check=False,
            )
            if init.returncode != 0 and not (main_sub / ".git").exists():
                return
        fetched = _git(
            main_sub, "fetch", "-q", str(ws_sub), pointer_sha, check=False
        )
        if fetched.returncode != 0:
            fetched = _git(
                main_sub, "fetch", "-q", str(ws_sub), "HEAD", check=False
            )
            if fetched.returncode != 0:
                return
        _git(main_sub, "checkout", "-q", pointer_sha, check=False)

    def conflict_report(self, workspace: Workspace) -> str:
        """Render the three versions of every conflicted file (plan §6.6).

        This is the material a resolution proposal is built from: base,
        main's current version, and the session's version, per file. The
        agent adds the proposed diff, per-hunk reasoning (including why
        discarding main's change is safe when it proposes to), and test
        evidence; nothing is applied without user approval.

        If the merge is clean instead of conflicted, it applies automatically
        (clean merges never prompt).
        """
        result = self.merge_back(workspace)
        if result.outcome != "conflict":
            return result.message or f"Merge outcome: {result.outcome}"
        blocks: list[str] = [
            "Merge-back conflicts — nothing was applied to main.",
            "For each file: base / main-now / session versions follow.",
            "Propose a resolution diff with per-hunk reasoning (justify any "
            "discarded main-side change) plus test evidence, and wait for "
            "user approval before applying.",
            "",
        ]
        for conflict in result.conflicts:
            decision = workspace.resolution_decisions.get(conflict.path, "undecided")
            blocks.append(
                f"## {conflict.path} ({conflict.kind}) [decision: {decision}]"
            )
            for label, text in (
                ("base", conflict.base),
                ("main", conflict.main),
                ("session", conflict.session),
            ):
                blocks.append(f"--- {label} ---")
                blocks.append(text if text is not None else "(absent)")
            # Unified diffs so the proposal can quote exact hunks instead
            # of re-deriving them (item 3: structured proposal material).
            import difflib

            def _diff(old: str | None, new: str | None, a: str, b: str) -> str:
                if old == new:
                    return "(no change)"
                return "\n".join(
                    difflib.unified_diff(
                        (old or "").splitlines(),
                        (new or "").splitlines(),
                        fromfile=f"{conflict.path} ({a})",
                        tofile=f"{conflict.path} ({b})",
                        lineterm="",
                    )
                ) or "(no change)"

            blocks.append(f"--- diff base->main ---")
            blocks.append(_diff(conflict.base, conflict.main, "base", "main"))
            blocks.append(f"--- diff base->session ---")
            blocks.append(_diff(conflict.base, conflict.session, "base", "session"))
            blocks.append("")
        return "\n".join(blocks)

    def conflict_diff(self, workspace: Workspace, path: str) -> str:
        """Unified diffs for one conflicted path (item 1: on-demand paging).

        Returns base->main and base->session diffs, or a message when the
        path is not currently conflicted.
        """
        import difflib

        repo = workspace.repo
        main_now = self._main_now_commit(workspace)
        base_text = self._blob_text(repo, workspace.base_sha, path)
        main_text = self._blob_text(repo, main_now, path)
        session_text = self._blob_text(repo, workspace.branch, path)
        if base_text is None and main_text is None and session_text is None:
            return f"No such path in base, main, or session: {path}"

        def _diff(old: str | None, new: str | None, a: str, b: str) -> str:
            if old == new:
                return "(no change)"
            return "\n".join(
                difflib.unified_diff(
                    (old or "").splitlines(),
                    (new or "").splitlines(),
                    fromfile=f"{path} ({a})",
                    tofile=f"{path} ({b})",
                    lineterm="",
                )
            ) or "(no change)"

        return "\n".join(
            [
                f"## {path}",
                "--- diff base->main ---",
                _diff(base_text, main_text, "base", "main"),
                "--- diff base->session ---",
                _diff(base_text, session_text, "base", "session"),
            ]
        )

    # ── status / discard ────────────────────────────────────────────────────

    def main_changes(self, workspace: Workspace) -> dict[str, Any]:
        """What changed in main since this workspace branched (item 4).

        The isolated agent cannot read main directly (strict root policy),
        so investigation goes through this diff-shaped report instead:
        changed paths, per-file status, and a shortstat. Read-only; never
        mutates main or the workspace.
        """
        repo = workspace.repo
        main_tree = ""
        try:
            main_now = self._main_now_commit(workspace)
            tree_result = _git(repo, "rev-parse", f"{main_now}^{{tree}}", check=False)
            if tree_result.returncode == 0:
                main_tree = tree_result.stdout.strip()
        except WorkspaceError:
            return {"moved": False, "files": [], "shortstat": "", "main_tree": ""}
        completed = _git(
            repo,
            "diff",
            "--name-status",
            "-z",
            "--no-renames",
            workspace.base_sha,
            main_now,
            check=False,
        )
        files: list[dict[str, str]] = []
        if completed.returncode == 0:
            tokens = [t for t in completed.stdout.split("\0") if t]
            index = 0
            while index + 1 < len(tokens) + 1 and index < len(tokens):
                status_char = tokens[index]
                path = tokens[index + 1] if index + 1 < len(tokens) else ""
                if path:
                    files.append({"status": status_char, "path": path})
                index += 2
        shortstat = ""
        stat = _git(
            repo, "diff", "--shortstat", workspace.base_sha, main_now, check=False
        )
        if stat.returncode == 0:
            shortstat = stat.stdout.strip()
        return {
            "moved": bool(files),
            "files": files,
            "shortstat": shortstat,
            "main_tree": main_tree,
        }

    def status(self, workspace: Workspace) -> dict[str, Any]:
        main_changes = self.main_changes(workspace)
        return {
            **workspace.to_dict(),
            "changed_files": self.changed_files(workspace),
            "main_moved": main_changes["moved"],
            "main_changed_files": [f["path"] for f in main_changes["files"]],
            "main_shortstat": main_changes["shortstat"],
        }

    def discard(self, workspace: Workspace) -> None:
        # No save(): the record is being deleted. Git object files are
        # read-only, and Windows refuses to unlink those — chmod on error
        # and retry (also covers brief handle lag on freshly-written files).
        import stat as _stat
        import time as _time

        def _onerror(func: Any, path: str, _exc: Any) -> None:
            try:
                os.chmod(path, _stat.S_IWRITE)
            except OSError:
                pass
            func(path)

        deadline = _time.monotonic() + 5.0
        while workspace.root.exists():
            try:
                shutil.rmtree(workspace.root, onerror=_onerror)
                break
            except OSError:
                if _time.monotonic() >= deadline:
                    break
                _time.sleep(0.05)

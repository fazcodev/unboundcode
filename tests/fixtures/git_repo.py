"""Deterministic local git repositories for tests."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

GIT = shutil.which("git")


def run_git(
    repo: str | Path,
    *args: str,
    check: bool = True,
    timeout: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    """Run git in *repo* with a stable identity and no global config."""
    command = [
        "git",
        "-C",
        str(repo),
        "-c",
        "user.name=UnboundCode Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "init.defaultBranch=main",
        *args,
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if check and completed.returncode != 0:
        raise AssertionError(
            f"git {' '.join(args)} failed ({completed.returncode}): "
            f"{completed.stderr or completed.stdout}"
        )
    return completed


def init_repo(path: str | Path, *, files: dict[str, str] | None = None) -> Path:
    """Initialize a repository with one commit and a deterministic identity."""
    if GIT is None:
        raise RuntimeError("git is required for this fixture")
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    run_git(root, "init", "-q")
    run_git(root, "config", "user.name", "UnboundCode Test")
    run_git(root, "config", "user.email", "test@example.invalid")
    run_git(root, "config", "commit.gpgsign", "false")
    run_git(root, "checkout", "-q", "-B", "main")
    (root / "README.md").write_text("# Test repository\n", encoding="utf-8")
    for name, text in (files or {}).items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")
    run_git(root, "add", "-A")
    run_git(root, "commit", "-q", "-m", "initial")
    return root


def add_worktree(
    repo: str | Path,
    path: str | Path,
    *,
    branch: str,
    base: str = "HEAD",
) -> Path:
    """Create a linked worktree on a new branch."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    run_git(
        repo,
        "worktree",
        "add",
        "--no-track",
        "-b",
        branch,
        str(target),
        base,
    )
    return target


def commit_file(repo: str | Path, relative: str, text: str, message: str = "update") -> str:
    """Write one file, commit it, and return the new HEAD."""
    root = Path(repo)
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="")
    run_git(root, "add", "--", relative)
    run_git(root, "commit", "-q", "-m", message)
    head = run_git(root, "rev-parse", "HEAD").stdout.strip()
    return head


def head_sha(repo: str | Path) -> str:
    return run_git(repo, "rev-parse", "HEAD").stdout.strip()


def current_branch(repo: str | Path) -> str:
    return run_git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip()


def remove_worktree(repo: str | Path, path: str | Path, *, force: bool = False) -> None:
    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(str(path))
    run_git(repo, *args)
    run_git(repo, "worktree", "prune")


def pythonpath_env() -> dict[str, str]:
    """Environment that lets a child process import the src tree."""
    env = dict(os.environ)
    source = Path(__file__).resolve().parents[2] / "src"
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(source) + (os.pathsep + existing if existing else "")
    return env

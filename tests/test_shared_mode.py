"""Shared workspace mode (UNBOUNDCODE-SESSION-WORKTREE-PLAN §5).

Two sessions on one checkout must not serialize on the cross-session
checkout lock for ordinary mutating tools. Safety instead comes from
read-before-edit hash checks: a stale edit fails loudly with
FILE_CHANGED_SINCE_READ.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from unboundcode.config import Settings, WorktreeConfig
from unboundcode.memstore.failure_hints import match_signature
from unboundcode.tools.execution import ToolExecutor
from unboundcode.worktrees.lock import CheckoutLock


def _settings(tmp_path: Path, *, mode: str = "shared") -> Settings:
    settings = Settings(
        config_dir=tmp_path / "config",
        worktree=WorktreeConfig(lock_timeout_seconds=1),
    )
    settings.workspace.default_mode = mode  # type: ignore[assignment]
    return settings


def _executor(repo: Path, tmp_path: Path, *, mode: str = "shared") -> ToolExecutor:
    return ToolExecutor(
        _settings(tmp_path, mode=mode),
        roots=[repo],
        log_dir=tmp_path / "logs",
    )


def _run(coro):
    return asyncio.run(coro)


async def _read(executor: ToolExecutor, path: Path):
    return await executor.call_for_tool("file_read", {"path": str(path)})


async def _write(executor: ToolExecutor, path: Path, content: str):
    return await executor.call_for_tool(
        "file_write", {"path": str(path), "content": content}
    )


def test_shared_mode_two_executors_edit_different_files(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")

    first = _executor(repo, tmp_path)
    second = _executor(repo, tmp_path)
    assert first.workspace_mode == "shared"

    async def scenario():
        assert (await _read(first, repo / "a.txt")).success
        assert (await _read(second, repo / "b.txt")).success
        # No lock contention: both writes proceed immediately.
        assert (await _write(first, repo / "a.txt", "a2\n")).success
        assert (await _write(second, repo / "b.txt", "b2\n")).success

    _run(scenario())
    assert (repo / "a.txt").read_text(encoding="utf-8") == "a2\n"
    assert (repo / "b.txt").read_text(encoding="utf-8") == "b2\n"


def test_shared_mode_stale_edit_fails_loudly(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "shared.txt"
    target.write_text("one\n", encoding="utf-8")

    first = _executor(repo, tmp_path)
    second = _executor(repo, tmp_path)

    async def scenario():
        read_first = await _read(first, target)
        read_second = await _read(second, target)
        assert read_first.success and read_second.success
        # First session writes; second session's read is now stale.
        assert (await _write(first, target, "first wins\n")).success
        stale = await second.call_for_tool(
            "file_write",
            {"path": str(target), "content": "second loses\n"},
        )
        return stale

    stale = _run(scenario())
    assert stale.success is False
    assert stale.metadata.get("code") == "FILE_CHANGED_SINCE_READ"
    assert "modified after you read it" in (stale.error or "")
    assert target.read_text(encoding="utf-8") == "first wins\n"


def test_shared_mode_stale_delete_is_refused(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "gone.txt"
    target.write_text("v1\n", encoding="utf-8")

    first = _executor(repo, tmp_path)
    second = _executor(repo, tmp_path)

    async def scenario():
        assert (await _read(second, target)).success
        # External writer (another session/user) changes the file.
        target.write_text("v2\n", encoding="utf-8")
        return await second.call_for_tool(
            "file_delete", {"path": str(target)}
        )

    result = _run(scenario())
    assert result.success is False
    assert result.metadata.get("code") == "FILE_CHANGED_SINCE_READ"
    assert target.exists()


def test_shared_mode_stale_move_is_refused(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    source = repo / "move-me.txt"
    source.write_text("v1\n", encoding="utf-8")

    first = _executor(repo, tmp_path)
    second = _executor(repo, tmp_path)

    async def scenario():
        assert (await _read(second, source)).success
        source.write_text("v2\n", encoding="utf-8")
        return await second.call_for_tool(
            "file_move",
            {"source": str(source), "destination": str(repo / "moved.txt")},
        )

    result = _run(scenario())
    assert result.success is False
    assert result.metadata.get("code") == "FILE_CHANGED_SINCE_READ"
    assert source.exists()
    assert not (repo / "moved.txt").exists()


def test_isolated_mode_still_takes_the_lock(tmp_path: Path):
    """Isolated mode keeps per-call locking (plan §5.1): a held checkout
    lock makes the mutating call fail with WORKTREE_BUSY.

    The holder runs in a thread: CheckoutLock is reentrant along the same
    task/context chain, so holding it in this task would (correctly) look
    like self-ownership to the executor.
    """
    import threading

    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "locked.txt"
    target.write_text("x\n", encoding="utf-8")

    executor = _executor(repo, tmp_path, mode="isolated")
    assert executor.workspace_mode == "isolated"
    lock_dir = tmp_path / "config" / "locks"
    holder = CheckoutLock(repo, timeout=1, lock_dir=lock_dir, purpose="test holder")

    acquired = threading.Event()
    release = threading.Event()

    def hold() -> None:
        if holder.acquire_sync(timeout=5):
            acquired.set()
            release.wait(timeout=30)
            holder.release_sync()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        assert acquired.wait(timeout=10), "holder thread did not acquire the lock"

        async def scenario():
            assert (await _read(executor, target)).success
            return await _write(executor, target, "y\n")

        result = _run(scenario())
    finally:
        release.set()
        thread.join(timeout=10)

    assert result.success is False
    assert "WORKTREE_BUSY" in (result.error or "") or (
        result.metadata.get("code") == "WORKTREE_BUSY"
    )
    assert target.read_text(encoding="utf-8") == "x\n"


def test_shared_mode_write_succeeds_while_lock_held(tmp_path: Path):
    """The headline behavior: in shared mode a held lock does not block
    ordinary edits (checkpoint close and swarm still lock). The holder runs
    in a thread for the same reentrancy reason as the isolated test."""
    import threading

    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "free.txt"
    target.write_text("x\n", encoding="utf-8")

    executor = _executor(repo, tmp_path, mode="shared")
    lock_dir = tmp_path / "config" / "locks"
    holder = CheckoutLock(repo, timeout=1, lock_dir=lock_dir, purpose="test holder")

    acquired = threading.Event()
    release = threading.Event()

    def hold() -> None:
        if holder.acquire_sync(timeout=5):
            acquired.set()
            release.wait(timeout=30)
            holder.release_sync()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        assert acquired.wait(timeout=10), "holder thread did not acquire the lock"

        async def scenario():
            assert (await _read(executor, target)).success
            return await _write(executor, target, "y\n")

        result = _run(scenario())
    finally:
        release.set()
        thread.join(timeout=10)

    assert result.success, result.error
    assert target.read_text(encoding="utf-8") == "y\n"


def test_stale_edit_error_has_failure_hint_signature():
    sig = match_signature(
        "FILE_CHANGED_SINCE_READ: /repo/x.txt was modified after you read it"
    )
    assert sig is not None
    assert sig.needle == "file_changed_since_read"

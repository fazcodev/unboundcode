"""Phase 2A: canonical identity, checkout locking, and the worktree registry."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from tests.fixtures.git_repo import (
    GIT,
    add_worktree,
    head_sha,
    init_repo,
    pythonpath_env,
)
from unboundcode.auth.file_security import dacl_summary
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.paths import (
    canonical_checkout_root,
    canonical_project_root,
    integration_branch,
    project_id,
    safe_rel_path,
    sanitize_task_id,
    task_branch,
    worktree_id,
)
from unboundcode.worktrees.registry import (
    SwarmRecord,
    WorktreeRecord,
    WorktreeRegistry,
)

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "repo", files={"src/app.py": "print('one')\n"})


def test_canonical_root_main_and_linked(repo: Path, tmp_path: Path) -> None:
    linked = add_worktree(repo, tmp_path / "linked", branch="feature")

    assert canonical_project_root(repo) == repo.resolve()
    assert canonical_project_root(linked) == repo.resolve()
    assert canonical_checkout_root(linked) == linked.resolve()
    assert project_id(repo) == project_id(linked)
    assert worktree_id(repo) != worktree_id(linked)


def test_two_clones_are_two_projects(tmp_path: Path) -> None:
    first = init_repo(tmp_path / "first")
    second = init_repo(tmp_path / "second")

    assert canonical_project_root(first) == first.resolve()
    assert canonical_project_root(second) == second.resolve()
    assert project_id(first) != project_id(second)


def test_safe_names() -> None:
    assert safe_rel_path("src\\app.py") == "src/app.py"
    assert sanitize_task_id("a/b c") == "a_b_c"
    assert task_branch("sw_12345678", "0") == "unboundcode/swarm/sw_12345678/t0"
    assert integration_branch("sw_12345678") == "unboundcode/swarm/sw_12345678/integration"
    for bad in ("../escape", "/absolute", "C:/drive", "a/../../b", ""):
        with pytest.raises(ValueError):
            safe_rel_path(bad)


def test_lock_reentrant_same_process(repo: Path, tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"

    async def scenario() -> None:
        outer = CheckoutLock(repo, lock_dir=lock_dir, timeout=2)
        async with outer:
            assert outer.path.exists()
            inner = CheckoutLock(repo, lock_dir=lock_dir, timeout=2)
            async with inner:
                assert inner.path.exists()
            assert outer.path.exists()
        assert not outer.path.exists()

    asyncio.run(scenario())


def test_lock_blocks_second_process(repo: Path, tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    script = """
import asyncio
import sys
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock

async def main():
    lock = CheckoutLock(sys.argv[1], lock_dir=sys.argv[2], timeout=0.4)
    try:
        await lock.acquire()
    except CheckoutBusy as error:
        print("BUSY", error.holder.get("pid"))
        return 3
    await lock.release()
    print("GOT")
    return 0

raise SystemExit(asyncio.run(main()))
"""

    async def scenario() -> subprocess.CompletedProcess[str]:
        async with CheckoutLock(repo, lock_dir=lock_dir, timeout=2):
            return await asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-c", script, str(repo), str(lock_dir)],
                capture_output=True,
                text=True,
                timeout=20,
                env=pythonpath_env(),
            )

    completed = asyncio.run(scenario())
    assert completed.returncode == 3, completed.stderr
    assert "BUSY" in completed.stdout


def test_stale_lock_taken_over(repo: Path, tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock = CheckoutLock(repo, lock_dir=lock_dir, timeout=2)
    lock.path.write_text(
        json.dumps(
            {
                "pid": 999_999,
                "host": socket.gethostname(),
                "created_at": time.time(),
                "purpose": "dead writer",
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        async with CheckoutLock(repo, lock_dir=lock_dir, timeout=2) as acquired:
            assert acquired.held is True
            body = json.loads(lock.path.read_text(encoding="utf-8"))
            assert body["pid"] == os.getpid()
        assert not lock.path.exists()

    asyncio.run(scenario())


def test_registry_round_trip_and_removal_hook(repo: Path, tmp_path: Path) -> None:
    registry = WorktreeRegistry(project_id(repo), root=tmp_path / "registry")
    worktree = WorktreeRecord(
        task_id="0",
        path=str(tmp_path / "task0"),
        branch="unboundcode/swarm/sw_test/t0",
        base_sha=head_sha(repo),
    )
    record = SwarmRecord(
        project_path=str(repo),
        checkout_path=str(repo),
        project_id=project_id(repo),
        swarm_id="sw_test",
        base_sha=head_sha(repo),
        checkout_branch="main",
        integration_branch=integration_branch("sw_test"),
        integration_worktree=str(tmp_path / "integration"),
        worktrees=[worktree],
    )

    events: list[tuple] = []
    WorktreeRegistry.clear_removal_hooks()
    WorktreeRegistry.on_worktree_removed(lambda *args: events.append(args))
    try:
        registry.register(record)
        loaded = registry.load("sw_test")
        assert loaded is not None
        assert loaded.project_id == project_id(repo)
        assert loaded.worktrees[0].branch == worktree.branch

        updated = registry.update_task("sw_test", "0", state="merged")
        assert updated.state == "merged"

        removed = registry.unregister("sw_test", "0")
        assert removed is not None
        assert removed.task_id == "0"
        assert events == [(str(repo), worktree.path, worktree.branch, "merged")]
        assert registry.load("sw_test").worktrees == []
    finally:
        WorktreeRegistry.clear_removal_hooks()


def test_registry_lists_unmanaged_checkout(repo: Path, tmp_path: Path) -> None:
    linked = add_worktree(repo, tmp_path / "linked", branch="feature")
    registry = WorktreeRegistry(project_id(repo), root=tmp_path / "registry")
    registry.register(
        SwarmRecord(
            project_path=str(repo),
            checkout_path=str(repo),
            project_id=project_id(repo),
            swarm_id="sw_managed",
            base_sha=head_sha(repo),
            checkout_branch="main",
            integration_branch=integration_branch("sw_managed"),
            integration_worktree=str(tmp_path / "integration"),
            worktrees=[
                WorktreeRecord(
                    task_id="0",
                    path=str(linked),
                    branch="feature",
                    base_sha=head_sha(repo),
                )
            ],
        )
    )

    checkouts = {Path(item.path).resolve(): item for item in registry.checkouts(repo)}
    assert checkouts[repo.resolve()].managed is False
    assert checkouts[linked.resolve()].managed is True
    assert checkouts[linked.resolve()].branch == "feature"
    assert registry.list_all(root=tmp_path / "registry")[0].swarm_id == "sw_managed"


def test_owner_only_storage(repo: Path, tmp_path: Path) -> None:
    registry = WorktreeRegistry(project_id(repo), root=tmp_path / "registry")
    registry.register(
        SwarmRecord(
            project_path=str(repo),
            checkout_path=str(repo),
            project_id=project_id(repo),
            swarm_id="sw_secure",
            base_sha=head_sha(repo),
            checkout_branch="main",
            integration_branch=integration_branch("sw_secure"),
            integration_worktree=str(tmp_path / "integration"),
        )
    )

    if sys.platform == "win32":
        try:
            protected, sids = dacl_summary(registry.directory)
        except OSError as error:
            pytest.skip(f"filesystem has no DACL: {error}")
        assert protected is True
        assert sids
    else:
        mode = stat.S_IMODE(registry.directory.stat().st_mode)
        assert mode == 0o700
        mode = stat.S_IMODE((registry.directory / "sw_secure.json").stat().st_mode)
        assert mode == 0o600


def test_registry_creates_project_directory(repo: Path, tmp_path: Path) -> None:
    registry = WorktreeRegistry(project_id(repo), root=tmp_path / "registry")
    assert registry.directory.is_dir()
    assert (registry.directory / ".lock").parent == registry.directory
    assert not (registry.directory / ".lock").exists()


def test_two_waiters_cannot_both_take_over_a_stale_lock(tmp_path: Path) -> None:
    """§W3: a takeover must re-check that the stale body is still there."""
    repo = tmp_path / "repo"
    repo.mkdir()
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    seed = CheckoutLock(repo, lock_dir=lock_dir, timeout=1)
    seed.path.write_text(
        json.dumps(
            {
                "pid": 999_999,
                "host": socket.gethostname(),
                "created_at": time.time(),
                "purpose": "dead",
                "root": str(repo),
                "token": "dead-token",
            }
        ),
        encoding="utf-8",
    )

    intervals: list[tuple[float, float]] = []
    errors: list[BaseException] = []

    def worker() -> None:
        async def run() -> None:
            held = CheckoutLock(repo, lock_dir=lock_dir, timeout=5)
            await held.acquire()
            start = time.monotonic()
            try:
                await asyncio.sleep(0.2)
            finally:
                intervals.append((start, time.monotonic()))
                await held.release()

        try:
            asyncio.run(run())
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(15)

    assert not errors
    assert len(intervals) == 2
    first, second = sorted(intervals)
    assert second[0] >= first[1] - 0.05


def test_registry_lock_reentry_is_per_thread(tmp_path: Path) -> None:
    """§W9: two threads sharing one registry object must not lose rows."""
    registry = WorktreeRegistry("proj", root=tmp_path / "worktrees")
    registry.register(
        SwarmRecord(
            project_path=str(tmp_path),
            checkout_path=str(tmp_path),
            project_id="proj",
            swarm_id="sw1",
            base_sha="0" * 40,
            checkout_branch="main",
            integration_branch="unboundcode/swarm/sw1/integration",
            integration_worktree=str(tmp_path / "integration"),
            created_at=time.time(),
            state="active",
            worktrees=[],
        )
    )
    errors: list[BaseException] = []

    def worker(start: int) -> None:
        try:
            for index in range(15):
                task_id = f"t{start}-{index}"
                registry.add_task(
                    "sw1",
                    WorktreeRecord(
                        task_id=task_id,
                        path=str(tmp_path / task_id),
                        branch=f"unboundcode/swarm/sw1/{task_id}",
                    ),
                )
                registry.update_task("sw1", task_id, state="merged")
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)

    assert not errors
    record = registry.load("sw1")
    assert record is not None
    assert len(record.worktrees) == 30
    assert all(item.state == "merged" for item in record.worktrees)


def test_registry_lock_nested_use_releases_for_other_threads(
    tmp_path: Path,
) -> None:
    """§W9: each nested entry must balance its own RLock acquisition."""
    registry = WorktreeRegistry("nested", root=tmp_path / "registry")

    with registry.lock:
        with registry.lock:
            pass

    acquired: list[bool] = []

    def worker() -> None:
        with registry.lock:
            acquired.append(True)

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join(5)

    assert not thread.is_alive()
    assert acquired == [True]

"""Phase 2D: worktree manager lifecycle and reconciliation."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, add_worktree, commit_file, init_repo, run_git
from unboundcode.config import WorktreeConfig
from unboundcode.worktrees.manager import WorktreeError, WorktreeManager
from unboundcode.worktrees.registry import WorktreeRecord, WorktreeRegistry

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "repo", files={"src/app.py": "print('one')\n"})


@pytest.fixture
def manager(repo: Path, tmp_path: Path) -> WorktreeManager:
    return WorktreeManager(
        repo,
        config=WorktreeConfig(dir=tmp_path / "worktrees", lock_timeout_seconds=2),
    )


def test_probe_available(repo: Path, manager: WorktreeManager) -> None:
    availability = manager.probe()
    assert availability.available is True, availability.reason
    assert availability.git_version


def test_non_git_is_unavailable(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    manager = WorktreeManager(
        plain, config=WorktreeConfig(dir=tmp_path / "worktrees")
    )
    availability = manager.probe()
    assert availability.available is False
    assert "git" in availability.reason.lower()


def test_create_and_remove_task(
    manager: WorktreeManager, tmp_path: Path
) -> None:
    record = manager.create_swarm("sw_abcd1234")
    assert Path(record.integration_worktree).is_dir()
    task = manager.create_task(record.swarm_id, "0")
    assert Path(task.path).is_dir()
    assert task.branch == "unboundcode/swarm/sw_abcd1234/t0"
    assert Path(task.path) != Path(record.integration_worktree)

    loaded = manager.registry.load(record.swarm_id)
    assert loaded is not None
    assert loaded.task("0") is not None
    checkouts = {Path(item.path).resolve(): item for item in manager.list_checkouts()}
    assert checkouts[Path(task.path).resolve()].managed is True

    with pytest.raises(WorktreeError) as active:
        manager.remove_task(record.swarm_id, "0")
    assert active.value.code == "WORKTREE_ACTIVE"
    assert Path(task.path).is_dir()

    manager.registry.update_task(record.swarm_id, "0", state="merged")
    events: list[tuple] = []
    WorktreeRegistry.clear_removal_hooks()
    WorktreeRegistry.on_worktree_removed(lambda *args: events.append(args))
    try:
        removed = manager.remove_task(record.swarm_id, "0")
        assert removed is not None
        assert not Path(task.path).exists()
        loaded = manager.registry.load(record.swarm_id)
        assert loaded is not None and loaded.task("0") is None
        assert events and events[0][1] == task.path
    finally:
        WorktreeRegistry.clear_removal_hooks()

    manager.remove_swarm(record.swarm_id)
    assert not Path(record.integration_worktree).exists()
    assert manager.registry.load(record.swarm_id) is None


def test_remove_refuses_unmerged_branch(
    manager: WorktreeManager,
) -> None:
    record = manager.create_swarm("sw_unmerge1")
    task = manager.create_task(record.swarm_id, "0")
    commit_file(task.path, "src/app.py", "print('two')\n")
    manager.registry.update_task(record.swarm_id, "0", state="merged")

    with pytest.raises(WorktreeError) as error:
        manager.remove_task(record.swarm_id, "0")
    assert error.value.code == "WORKTREE_UNMERGED"
    assert Path(task.path).is_dir()

    manager.remove_task(record.swarm_id, "0", force=True)
    assert not Path(task.path).exists()
    manager.remove_swarm(record.swarm_id, force=True)


def test_prune_removes_missing_registry_rows(
    manager: WorktreeManager,
) -> None:
    record = manager.create_swarm("sw_prune001")
    task = manager.create_task(record.swarm_id, "0")
    shutil.rmtree(task.path)

    removed = manager.prune()
    assert f"{record.swarm_id}:0" in removed
    loaded = manager.registry.load(record.swarm_id)
    assert loaded is not None
    assert loaded.task("0") is None


def test_manager_init_reconciles_missing_rows(
    manager: WorktreeManager, tmp_path: Path
) -> None:
    record = manager.create_swarm("sw_init0001")
    task = manager.create_task(record.swarm_id, "0")
    shutil.rmtree(task.path)

    restarted = WorktreeManager(
        tmp_path / "repo",
        config=WorktreeConfig(dir=tmp_path / "worktrees", lock_timeout_seconds=2),
    )

    loaded = restarted.registry.load(record.swarm_id)
    assert loaded is not None
    assert loaded.task("0") is None


def test_remove_refuses_unmanaged_path(
    manager: WorktreeManager, tmp_path: Path
) -> None:
    record = manager.create_swarm("sw_badpath1")
    outside = tmp_path / "outside"
    outside.mkdir()
    manager.registry.add_task(
        record.swarm_id,
        WorktreeRecord(
            task_id="0",
            path=str(outside),
            branch="unboundcode/swarm/sw_badpath1/t0",
        ),
    )

    with pytest.raises(WorktreeError) as error:
        manager.remove_task(record.swarm_id, "0")
    assert error.value.code == "WORKTREE_OUTSIDE"
    assert outside.exists()


def test_orphans_reports_unmanaged_swarm_worktree(
    manager: WorktreeManager, repo: Path, tmp_path: Path
) -> None:
    linked = add_worktree(
        repo,
        tmp_path / "manual",
        branch="unboundcode/swarm/manual/t9",
    )
    orphan_paths = {Path(item.path).resolve() for item in manager.orphans()}
    assert linked.resolve() in orphan_paths


def test_merged_task_branch_is_deleted_when_head_is_elsewhere(
    manager: WorktreeManager, repo: Path
) -> None:
    """§W8: `git branch -d` compares with HEAD, so a merged branch survived."""
    record = manager.create_swarm("sw_w8")
    task = manager.create_task("sw_w8", "0")
    target = Path(task.path) / "work.txt"
    target.write_text("work\n", encoding="utf-8")
    run_git(Path(task.path), "add", "-A")
    run_git(Path(task.path), "commit", "-q", "-m", "work")
    integration = Path(record.integration_worktree)
    run_git(integration, "merge", "--no-ff", "-q", task.branch)
    # A branch cannot be deleted while its task worktree still has it checked
    # out; production cleanup removes the worktree first.
    run_git(repo, "worktree", "remove", "--force", task.path)

    manager._delete_branch_if_merged(
        record.integration_branch, task.branch, force=False
    )

    assert run_git(repo, "branch", "--list", task.branch).stdout.strip() == ""

"""Checkpoint-restore and worktree-registry consistency tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, run_git
from tests.fixtures.git_repo import init_repo as init_git
from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService
from unboundcode.memstore.util import normalize_path

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="repo")


def _service(config: MemoryConfig, tmp_path: Path) -> tuple[MemoryService, Path]:
    project = init_git(tmp_path / "project", files={"src/a.py": "VALUE = 1\n"})
    service = MemoryService(config, project_path=project, worktree_path=project)
    service.init_repo()
    run_git(project, "add", "-A")
    run_git(project, "commit", "-q", "-m", "memory init")
    return service, project


def test_restore_rehashes_sources_and_queues_repo_sync(
    config: MemoryConfig, tmp_path: Path
) -> None:
    service, project = _service(config, tmp_path)
    try:
        saved = service.save(
            "The value lives in src/a.py",
            subject="value",
            sources=["src/a.py"],
        )
        (project / "src/a.py").write_text("VALUE = 2\n", encoding="utf-8")
        before = service.vectors.epoch()
        report = service.on_restored(project, ["src/a.py", "src/a.py"])
        assert report["job_id"]
        assert report["stale"]
        assert service.get(saved.fact.uid).status == "needs_review"
        assert service.vectors.epoch() > before
        job = service.store.fetchone(
            "SELECT kind, payload FROM job_queue WHERE id = ?", (report["job_id"],)
        )
        assert job is not None
        assert job["kind"] == "repo_sync"
    finally:
        service.close()


def test_reconcile_removes_a_vanished_checkout(
    config: MemoryConfig, tmp_path: Path
) -> None:
    service, project = _service(config, tmp_path)
    try:
        service.save("A repo fact", subject="repo", sources=["src/a.py"])
        bogus = normalize_path(tmp_path / "gone-worktree")
        service.store.execute(
            "INSERT INTO repo_worktree (project_path, worktree_path, is_main) "
            "VALUES (?, ?, 0)",
            (service.project_path, bogus),
        )
        report = service.reconcile_worktrees()
        assert report["removed"] == 1
        row = service.store.fetchone(
            "SELECT 1 FROM repo_worktree WHERE worktree_path = ?", (bogus,)
        )
        assert row is None
    finally:
        service.close()

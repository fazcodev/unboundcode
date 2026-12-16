"""Promotion batches are restorable through the normal checkpoint store (D7)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, run_git
from tests.fixtures.git_repo import init_repo as init_git
from unboundcode.config import (
    CheckpointConfig,
    MemoryConfig,
    Settings,
    WorktreeConfig,
)
from unboundcode.memstore import MemoryService
from unboundcode.tools.execution import ToolExecutor

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture(autouse=True)
def _trust_test_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNBOUNDCODE_TRUST_FOLDER", "1")


def test_promotion_batch_restores_the_fact_file(tmp_path: Path) -> None:
    project = init_git(tmp_path / "project", files={"src/a.py": "VALUE = 1\n"})
    config = MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="repo")
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        service.init_repo()
        run_git(project, "add", "-A")
        run_git(project, "commit", "-q", "-m", "memory init")

        saved = service.save(
            "Promote this sprocket fact",
            subject="sprocket",
            sources=["src/a.py"],
            storage="user",
            status="pending",
        )
        service.store.add_event(saved.fact.id, "promotable", actor="worker")

        settings = Settings(
            config_dir=tmp_path / "config",
            checkpoint=CheckpointConfig(
                dir=tmp_path / "checkpoints",
                mode="required",
                max_file_bytes=1024 * 1024,
            ),
            worktree=WorktreeConfig(lock_timeout_seconds=2),
        )
        executor = ToolExecutor(
            settings, roots=[project], log_dir=tmp_path / "logs"
        )
        promoted = asyncio.run(
            service.promote_ready_locked(
                recorder=executor.checkpoint_recorder(),
                own_batch=True,
                lock_dir=tmp_path / "locks",
            )
        )
        assert promoted
        path = (
            project
            / ".unboundcode/memory/facts"
            / f"{promoted[0]}.md"
        )
        assert path.exists()

        checkpoint_store = executor._checkpoint_store
        manifests = checkpoint_store.list_manifests(
            worktree_path=str(project), limit=5
        )
        manifest = next(
            item
            for item in manifests
            if any(entry.rel_path.endswith(f"{promoted[0]}.md") for entry in item.entries)
        )
        restore = asyncio.run(
            asyncio.to_thread(
                checkpoint_store.restore,
                [manifest.id],
                worktree_path=project,
                force=True,
            )
        )
        assert restore.success is True
        assert not path.exists()

        report = service.sync_repo()
        assert report["removed"] >= 1
        assert service.get(promoted[0]).status == "archived"
    finally:
        service.close()

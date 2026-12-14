"""The one shared agent runtime construction path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, add_worktree, init_repo
from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
from unboundcode.agent.loop import AgentLoop
from unboundcode.auth.capabilities import Capability
from unboundcode.config import MemoryConfig, Settings
from unboundcode.runtime import build_agent_runtime


class _NoopProvider:
    _session_id = None

    async def chat(self, **kwargs):  # pragma: no cover - construction only
        raise AssertionError("no model call expected")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        memory=MemoryConfig(
            db_path=tmp_path / "memory_v3.db",
            storage="hybrid",
            embedder="none",
        ),
        security={"profile": "developer"},
    )


def test_runtime_loads_one_session_and_memory_service(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    settings = _settings(tmp_path)
    first = build_agent_runtime(
        project,
        sessions_dir=tmp_path / "sessions",
        settings=settings,
    )
    try:
        assert first.project_path == project.resolve()
        assert first.session_store is not None
        assert first.session_key is not None
        assert first.memory_service is not None
        assert first.capability_set.has(Capability.MEMORY_WRITE)
    finally:
        first.close()

    second = build_agent_runtime(
        project,
        conversation_id=first.conversation_id,
        sessions_dir=tmp_path / "sessions",
        settings=settings,
    )
    try:
        assert second.conversation_id == first.conversation_id
        assert second.session_key == first.session_key
    finally:
        second.close()


def test_runtime_keeps_the_working_checkout_separate_from_project_key(
    tmp_path: Path,
) -> None:
    if GIT is None:
        pytest.skip("git is required for this fixture")
    main = init_repo(tmp_path / "main", files={"src/a.py": "VALUE = 1\n"})
    worktree = add_worktree(main, tmp_path / "linked", branch="feature")
    settings = _settings(tmp_path)
    runtime = build_agent_runtime(
        worktree,
        worktree_path=worktree,
        sessions_dir=tmp_path / "sessions",
        settings=settings,
    )
    try:
        assert runtime.project_path == worktree.resolve()
        assert runtime.worktree_path == worktree.resolve()
        assert runtime.canonical_project_path == main.resolve()
        assert runtime.memory_service is not None
        assert Path(runtime.memory_service.project_path) == main.resolve()
        assert Path(runtime.memory_service.worktree_path) == worktree.resolve()
        assert runtime.conv_session is not None
        assert Path(runtime.conv_session.project_path) == main.resolve()
    finally:
        runtime.close()


def test_loop_session_metadata_uses_the_canonical_paths_without_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if GIT is None:
        pytest.skip("git is required for this fixture")
    main = init_repo(tmp_path / "main", files={"src/a.py": "VALUE = 1\n"})
    worktree = add_worktree(main, tmp_path / "linked", branch="feature")
    settings = _settings(tmp_path)
    runtime = build_agent_runtime(
        worktree,
        worktree_path=worktree,
        sessions_dir=tmp_path / "sessions",
        settings=settings,
        persist_sessions=False,
    )
    from unboundcode.sessions.manager import SessionStore

    monkeypatch.setattr(
        "unboundcode.agent.enhanced_loop.SessionStore",
        lambda: SessionStore(sessions_dir=tmp_path / "sessions"),
    )
    try:
        loop = EnhancedAgentLoop(
            provider=_NoopProvider(),
            runtime=runtime,
            settings=settings,
            enable_audit=False,
            enable_heartbeat=False,
        )
        try:
            # Plan M20: the fallback records the main checkout as the project
            # and the linked worktree as the checkout, like a persisted run.
            assert loop.conv_session is not None
            assert Path(loop.conv_session.project_path) == main.resolve()
            meta = json.loads(
                loop.session_store.path_for(loop.session_key)
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            assert Path(meta["project_path"]) == main.resolve()
            assert Path(meta["worktree_path"]) == worktree.resolve()
        finally:
            loop.close()
    finally:
        runtime.close()


def test_loops_consume_the_runtime_instead_of_building_memory(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    settings = _settings(tmp_path)
    runtime = build_agent_runtime(
        project,
        sessions_dir=tmp_path / "sessions",
        settings=settings,
    )
    try:
        classic = AgentLoop(
            provider=_NoopProvider(),
            runtime=runtime,
            settings=settings,
        )
        try:
            assert classic.memory_service is runtime.memory_service
            assert classic.session_key == runtime.session_key
        finally:
            classic.close()

        enhanced = EnhancedAgentLoop(
            provider=_NoopProvider(),
            runtime=runtime,
            settings=settings,
            enable_audit=False,
            enable_heartbeat=False,
        )
        try:
            assert enhanced.memory_service is runtime.memory_service
            assert enhanced.session_key == runtime.session_key
        finally:
            enhanced.close()
    finally:
        runtime.close()

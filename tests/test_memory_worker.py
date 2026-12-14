"""Tests for the memory job worker and session extraction."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService, jobs
from unboundcode.memstore.extract import (
    compress_session,
    detect_candidates,
    extract_with_light_model,
)
from unboundcode.memstore.worker import JobWorker, enqueue_session_extraction
from unboundcode.sessions.manager import SessionMessage, SessionStore


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def service(tmp_path: Path, project: Path):
    config = MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="hybrid",
        extraction="local",
        light_model="",
    )
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


@pytest.fixture
def session_store(tmp_path: Path) -> SessionStore:
    return SessionStore(sessions_dir=tmp_path / "sessions")


def _session(session_store: SessionStore, project: Path, content: str):
    session = session_store.create(
        agent_id="unboundcode",
        session_id="s1",
        project_path=str(project),
    )
    session_store.append(
        session.key,
        SessionMessage(role="user", content=content),
    )
    session_store.append(
        session.key,
        SessionMessage(role="assistant", content="Understood."),
    )
    session_store.append(
        session.key,
        SessionMessage(role="tool", name="bash_execute", content="raw tool output"),
    )
    return session


def test_compress_session_drops_tool_output(
    session_store: SessionStore, project: Path
) -> None:
    session = _session(
        session_store,
        project,
        "Remember that the API uses JWT refresh tokens.",
    )
    digest = compress_session(session_store.load(session.key))
    assert "JWT refresh tokens" in digest.text
    assert "raw tool output" not in digest.text
    assert digest.tokens > 0


def test_instruction_text_is_not_a_convention() -> None:
    # A clipped list inside a task brief (the shape of the two junk rows in the
    # live store) must not become an importance-4 convention.
    brief = (
        "It must hold prompts until the boundary (never consume the queue); "
        "one prompt per boundary; the quiescence wait with 400 ms quiet; "
        "dock rendering with Text not markup; permission suspend and resume."
    )
    assert detect_candidates(brief) == []
    run_on = (
        "Never consume the queue one at a time; always wait 400 ms for quiet; "
        "cap the queue at 100; render the dock with Text."
    )
    assert detect_candidates(run_on) == []
    assert detect_candidates("Never edit files that you have not read.") == []
    kept = detect_candidates("Never commit directly to main.")
    assert [candidate.content for candidate in kept] == [
        "never commit directly to main"
    ]


def test_local_detection_is_conservative() -> None:
    text = (
        "Remember that the API uses JWT refresh tokens. "
        "Always run the unit tests before committing. "
        "We use ruff for linting. "
        "Decided to keep the service loopback-only. "
        "Running the tests now."
    )
    candidates = detect_candidates(text)
    contents = " ".join(candidate.content for candidate in candidates)
    assert "JWT refresh tokens" in contents
    assert "run the unit tests" in contents
    assert "ruff" in contents
    assert "loopback" in contents
    assert "Running the tests" not in contents
    assert 2 <= len(candidates) <= 6


def test_worker_extracts_pending_facts(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = _session(
        session_store,
        project,
        "Remember that the API uses JWT refresh tokens.",
    )
    job_id = enqueue_session_extraction(service, str(session.key))
    worker = JobWorker(service, session_store=session_store)
    result = worker.run_once()

    assert result is not None and result.ok is True
    assert result.job_id == job_id
    assert result.detail["saved"]
    pending = service.list_facts(status="pending")
    assert len(pending) == 1
    assert "JWT refresh tokens" in pending[0].content
    assert pending[0].created_by == "extractor"
    assert jobs.list_jobs(service.store, status="done")


def test_extraction_key_is_idempotent(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = _session(
        session_store,
        project,
        "Remember that the API uses JWT refresh tokens.",
    )
    first = enqueue_session_extraction(service, str(session.key))
    second = enqueue_session_extraction(service, str(session.key))
    assert first == second
    worker = JobWorker(service, session_store=session_store)
    assert worker.run_once() is not None
    assert worker.run_once() is None


def test_extraction_off_leaves_the_job_pending(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_off.db",
        storage="hybrid",
        extraction="off",
    )
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        session = _session(
            session_store,
            project,
            "Remember that the API uses JWT refresh tokens.",
        )
        enqueue_session_extraction(service, str(session.key))
        worker = JobWorker(service, session_store=session_store)
        assert worker.run_once() is None
        assert jobs.list_jobs(service.store, status="pending")
    finally:
        service.close()


def test_worker_reads_the_mode_at_claim_time(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = _session(
        session_store,
        project,
        "Remember that the API uses JWT refresh tokens.",
    )
    enqueue_session_extraction(service, str(session.key))
    worker = JobWorker(service, session_store=session_store)

    # The dashboard updates this same config object. An Off switch must leave
    # the queued job pending, and switching back must claim it (plan 4.3).
    service.config.extraction = "off"
    assert worker.run_once() is None
    assert jobs.list_jobs(service.store, status="pending")

    service.config.extraction = "local"
    result = worker.run_once()
    assert result is not None and result.ok is True


def test_light_model_candidates_are_validated(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_light.db",
        storage="hybrid",
        extraction="light-model",
        light_model="fake/model",
    )
    service = MemoryService(config, project_path=project, worktree_path=project)

    async def caller(model: str, prompt: str) -> str:
        assert model == "fake/model"
        if "CANDIDATES:" in prompt:
            return json.dumps(
                {
                    "decisions": [
                        {
                            "index": 0,
                            "action": "ADD",
                            "target_id": None,
                            "confidence": 0.9,
                        }
                    ]
                }
            )
        assert "SESSION:" in prompt
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "fact",
                        "scope": "project",
                        "subject": "auth",
                        "content": "The API uses JWT refresh tokens.",
                        "importance": 4,
                        "confidence": 0.6,
                        "source_paths": [],
                        "evidence": "Remember that the API uses JWT refresh tokens.",
                    },
                    {
                        "type": "bogus",
                        "scope": "project",
                        "content": "This should be discarded.",
                    },
                ]
            }
        )

    try:
        session = _session(
            session_store,
            project,
            "Remember that the API uses JWT refresh tokens.",
        )
        enqueue_session_extraction(service, str(session.key))
        worker = JobWorker(
            service,
            session_store=session_store,
            caller=caller,
        )
        result = worker.run_once()
        assert result is not None and result.ok is True
        assert result.detail["saved"]
        pending = service.list_facts(status="pending")
        assert len(pending) == 1
        assert "The API uses JWT refresh tokens" in pending[0].content
    finally:
        service.close()


def test_invalid_light_output_falls_back_to_local(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_invalid.db",
        storage="hybrid",
        extraction="light-model",
        light_model="fake/model",
    )
    service = MemoryService(config, project_path=project, worktree_path=project)

    async def caller(model: str, prompt: str) -> str:
        return "not json"

    try:
        session = _session(
            session_store,
            project,
            "Remember that the API uses JWT refresh tokens.",
        )
        enqueue_session_extraction(service, str(session.key))
        result = JobWorker(
            service, session_store=session_store, caller=caller
        ).run_once()
        assert result is not None and result.ok is True
        # Plan D12: unusable hosted output falls back to the deterministic
        # pass instead of losing the span.
        assert result.detail["model"] is None
        assert result.detail["fallback"]
        assert len(result.detail["saved"]) == 1
        pending = service.list_facts(status="pending")
        assert len(pending) == 1
        assert "JWT refresh tokens" in pending[0].content
    finally:
        service.close()


def test_fabricated_evidence_is_rejected(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_evidence.db",
        storage="hybrid",
        extraction="light-model",
        light_model="fake/model",
    )
    service = MemoryService(config, project_path=project, worktree_path=project)

    async def caller(model: str, prompt: str) -> str:
        if "CANDIDATES:" in prompt:
            return json.dumps({"decisions": []})
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "fact",
                        "scope": "project",
                        "content": "The API uses rotating RSA keys.",
                        "evidence": "a quote that never appears",
                    }
                ]
            }
        )

    try:
        session = _session(
            session_store,
            project,
            "Remember that the API uses JWT refresh tokens.",
        )
        enqueue_session_extraction(service, str(session.key))
        result = JobWorker(
            service, session_store=session_store, caller=caller
        ).run_once()
        assert result is not None and result.ok is True
        assert result.detail["saved"] == []
        assert service.list_facts(status="pending") == []
    finally:
        service.close()


def test_invalid_light_decisions_keep_hosted_candidates(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_decisions.db",
        storage="hybrid",
        extraction="light-model",
        light_model="fake/model",
    )
    service = MemoryService(config, project_path=project, worktree_path=project)

    async def caller(model: str, prompt: str) -> str:
        if "CANDIDATES:" in prompt:
            return "not json"
        return json.dumps(
            {
                "candidates": [
                    {
                        "type": "fact",
                        "scope": "project",
                        "subject": "auth",
                        "content": "The API uses rotating RSA keys.",
                        "importance": 4,
                        "confidence": 0.6,
                        "evidence": "Remember that the API uses rotating RSA keys.",
                    }
                ]
            }
        )

    try:
        session = _session(
            session_store,
            project,
            "Remember that the API uses rotating RSA keys.",
        )
        enqueue_session_extraction(service, str(session.key))
        result = JobWorker(
            service, session_store=session_store, caller=caller
        ).run_once()
        assert result is not None and result.ok is True
        # Plan 6.3, M10: the paid hosted candidates are saved as pending even
        # though the decision call was unusable.
        assert result.detail["model"] == "fake/model"
        assert result.detail["fallback"] == "hosted decisions were not valid"
        assert len(result.detail["saved"]) == 1
        pending = service.list_facts(status="pending")
        assert len(pending) == 1
        assert "rotating RSA keys" in pending[0].content
    finally:
        service.close()


def test_failed_job_is_recorded_and_retried(
    service: MemoryService,
) -> None:
    jobs.enqueue(service.store, "unknown_kind", {}, key="unknown:1")
    result = JobWorker(service).run_once()
    assert result is not None and result.ok is False
    stored = jobs.list_jobs(service.store, status="pending")
    assert stored and stored[0].last_error
    assert "unsupported job kind" in stored[0].last_error


def test_extract_with_light_model_retries_then_gives_up() -> None:
    async def caller(model: str, prompt: str) -> str:
        return "{broken"

    from unboundcode.memstore.extract import SessionDigest

    digest = SessionDigest(session_key="agent:test:s1", text="session text")
    candidates = asyncio.run(
        extract_with_light_model(digest, model="fake", caller=caller)
    )
    # None lets the caller fall back to the local path; a valid empty answer
    # returns [] and must not be retried or treated as a failure.
    assert candidates is None

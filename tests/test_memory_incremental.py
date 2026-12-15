"""Incremental extraction and extraction-accuracy tests (plan D11, D12)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService, jobs
from unboundcode.memstore.context import MemoryContextBuilder
from unboundcode.memstore.extract import (
    compress_session,
    detect_candidates,
    structured_digest,
)
from unboundcode.memstore.worker import (
    extract_incremental,
    finish_session_extraction,
    maybe_extract_incremental,
    sweep_unextracted,
)
from unboundcode.sessions.manager import SessionMessage, SessionStore


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


def _service(tmp_path: Path, project: Path, **overrides) -> MemoryService:
    values = {
        "db_path": tmp_path / "memory_v3.db",
        "storage": "hybrid",
        "extraction": "local",
        "light_model": "",
        "embedder": "none",
    }
    values.update(overrides)
    config = MemoryConfig(**values)
    return MemoryService(config, project_path=project, worktree_path=project)


@pytest.fixture
def service(tmp_path: Path, project: Path):
    instance = _service(tmp_path, project)
    yield instance
    instance.close()


@pytest.fixture
def session_store(tmp_path: Path) -> SessionStore:
    return SessionStore(sessions_dir=tmp_path / "sessions")


def _append(
    store: SessionStore, session: object, role: str, content: str, **kwargs
) -> None:
    store.append(
        session.key,
        SessionMessage(role=role, content=content, **kwargs),
    )


def test_cursor_never_re_extracts_a_message(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = session_store.create(
        agent_id="unboundcode", session_id="s1", project_path=str(project)
    )
    _append(session_store, session, "user", "Remember that alpha uses beta.")
    _append(session_store, session, "assistant", "Understood.")

    first = extract_incremental(service, str(session.key), session_store=session_store)
    assert first is not None and first["saved"]
    assert service.store.get_cursor(str(session.key)) == 2

    second = extract_incremental(service, str(session.key), session_store=session_store)
    assert second is not None and second["skipped"] == "up to date"
    assert len(service.list_facts(status="pending")) == 1


def test_pre_compaction_pass_keeps_the_fact(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = session_store.create(
        agent_id="unboundcode", session_id="s2", project_path=str(project)
    )
    _append(session_store, session, "user", "Decided to keep the queue in sqlite.")
    _append(session_store, session, "assistant", "Noted.")

    result = maybe_extract_incremental(
        service,
        str(session.key),
        user_turns=1,
        session_store=session_store,
        before_compaction=True,
    )
    assert result is not None and result["saved"]
    pending = service.list_facts(status="pending")
    assert any("sqlite" in fact.content for fact in pending)

    # Compaction rewrites the in-memory context, not the JSONL. A later pass
    # still starts at the cursor and never repeats the first span.
    for index in range(5):
        _append(session_store, session, "user", f"Turn {index}.")
    again = extract_incremental(service, str(session.key), session_store=session_store)
    assert again is not None and again["cursor"] == 7
    assert len(service.list_facts(status="pending")) >= 1


def test_pending_note_is_visible_only_to_its_session(
    service: MemoryService, project: Path
) -> None:
    saved = service.save(
        "The gamma subsystem stays disabled by default",
        subject="gamma",
        scope="project",
        storage="user",
        status="pending",
        session_id="agent:main:owner",
    )

    own = MemoryContextBuilder(service, session_id="agent:main:owner").build("gamma")
    assert own is not None
    assert any(fact.id == saved.fact.id for fact in own.facts)
    assert "Unconfirmed notes from this session:" in own.text

    other = MemoryContextBuilder(service, session_id="agent:main:other").build("gamma")
    assert other is None or all(fact.id != saved.fact.id for fact in other.facts)


def test_pending_notes_stay_inside_the_item_limit(
    service: MemoryService, project: Path
) -> None:
    for index in range(8):
        service.save(
            f"Active fact {index} about the widget subsystem",
            subject=f"widget {index}",
            scope="project",
            storage="user",
        )
    service.save(
        "Pending note about the widget subsystem",
        subject="widget pending",
        scope="project",
        storage="user",
        status="pending",
        session_id="agent:main:limit",
    )
    part = MemoryContextBuilder(service, session_id="agent:main:limit").build(
        "the widget subsystem"
    )
    assert part is not None
    assert len(part.facts) <= 8
    assert "Unconfirmed notes" not in part.text


def test_sweep_extracts_a_session_that_never_closed(
    service: MemoryService, session_store: SessionStore, project: Path
) -> None:
    session = session_store.create(
        agent_id="unboundcode", session_id="s3", project_path=str(project)
    )
    _append(session_store, session, "user", "Remember that the sweeper runs hourly.")
    path = session_store.path_for(session.key)
    old = time.time() - 7_200
    os.utime(path, (old, old))

    report = sweep_unextracted(service, session_store=session_store, idle_seconds=60)
    assert report["count"] == 1
    assert any(
        "sweeper" in fact.content for fact in service.list_facts(status="pending")
    )


def test_hosted_span_is_queued_once(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=1,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s4", project_path=str(project)
        )
        _append(session_store, session, "user", "We use alpha for retries.")
        _append(session_store, session, "user", "No, use beta instead.")
        first = extract_incremental(
            service, str(session.key), session_store=session_store
        )
        assert first is not None and first.get("hosted_job")
        key = "extract:agent:unboundcode:s4:0-2"
        row = service.store.fetchone(
            "SELECT key FROM job_queue WHERE status = 'pending'"
        )
        assert row is not None and row["key"] == key

        second = extract_incremental(
            service, str(session.key), session_store=session_store
        )
        assert second is not None and second["skipped"] == "up to date"
        assert len(jobs.list_jobs(service.store, status="pending")) == 1
    finally:
        service.close()


def test_pass_can_return_more_than_six_candidates() -> None:
    text = " ".join(
        f"Remember that component{i} needs the retry wrapper." for i in range(12)
    )
    candidates = detect_candidates(text)
    assert len(candidates) == 12


def test_command_that_passed_twice_is_not_a_fact(
    session_store: SessionStore, project: Path
) -> None:
    session = session_store.create(
        agent_id="unboundcode", session_id="s5", project_path=str(project)
    )
    for call_id in ("a", "b"):
        _append(
            session_store,
            session,
            "assistant",
            None,
            tool_calls=[
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "bash_execute",
                        "arguments": json.dumps({"command": "pytest -q"}),
                    },
                }
            ],
        )
        _append(
            session_store,
            session,
            "tool",
            "ok",
            name="bash_execute",
            tool_call_id=call_id,
        )
    digest = compress_session(session_store.load(session.key))
    # Commands are procedures, not facts: passing twice must not create one.
    assert not hasattr(digest, "passed_commands")
    candidates = detect_candidates(digest.user_text)
    assert candidates == []


def test_structured_digest_records_a_correction() -> None:
    from unboundcode.sessions.manager import SessionMessage as Message

    text, signals = structured_digest(
        [
            Message(role="user", content="No, use beta for retries."),
            Message(role="assistant", content="Switched to beta."),
        ]
    )
    assert "CORRECTIONS:" in text
    assert "-> Switched to beta" in text
    assert "correction" in signals


def test_structured_digest_records_a_later_correction_cue() -> None:
    from unboundcode.sessions.manager import SessionMessage as Message

    text, signals = structured_digest(
        [
            Message(
                role="user",
                content="The build is green but the tests are still failing.",
            ),
            Message(role="assistant", content="Rebuilt the fixture."),
        ]
    )
    assert "CORRECTIONS:" in text
    assert "-> Rebuilt the fixture" in text
    assert "correction" in signals


def test_a_signal_free_span_still_catches_up_a_skipped_one(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=2,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s9", project_path=str(project)
        )
        key = str(session.key)
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        _append(session_store, session, "user", "We use pnpm for installs.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and first.get("hosted_job")

        _append(
            session_store,
            session,
            "user",
            "Remember that gamma needs the retry wrapper.",
        )
        second = extract_incremental(service, key, session_store=session_store)
        assert second is not None and "hosted_job" not in second

        # No signal in this span: the remembered span must still be the reason
        # the cadence's next allowed pass runs (plan M11).
        _append(session_store, session, "user", "The queue uses sqlite.")
        third = extract_incremental(service, key, session_store=session_store)
        assert third is not None and third.get("hosted_job")
        row = service.store.fetchone(
            "SELECT key FROM job_queue WHERE status = 'pending' ORDER BY id DESC LIMIT 1"
        )
        assert row is not None and row["key"] == "extract:agent:unboundcode:s9:2-4"
    finally:
        service.close()


def test_span_without_a_signal_queues_no_hosted_job(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=1,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s6", project_path=str(project)
        )
        _append(session_store, session, "user", "The queue uses sqlite.")
        _append(session_store, session, "assistant", "Noted.")
        result = extract_incremental(
            service, str(session.key), session_store=session_store
        )
        assert result is not None and "hosted_job" not in result
        assert jobs.list_jobs(service.store, status="pending") == []
    finally:
        service.close()


def test_a_span_skipped_by_the_cadence_is_caught_up(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=2,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s7", project_path=str(project)
        )
        key = str(session.key)
        session_key = "hosted_from:" + key
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        _append(session_store, session, "user", "We use pnpm for installs.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and first.get("hosted_job")

        _append(
            session_store,
            session,
            "user",
            "Remember that gamma needs the retry wrapper.",
        )
        second = extract_incremental(service, key, session_store=session_store)
        assert second is not None and "hosted_job" not in second
        assert service.store.meta_get(session_key) == "2"

        _append(
            session_store,
            session,
            "user",
            "Remember that delta stays disabled by default.",
        )
        third = extract_incremental(service, key, session_store=session_store)
        assert third is not None and third.get("hosted_job")
        rows = service.store.fetchall(
            "SELECT key FROM job_queue WHERE status = 'pending' ORDER BY id"
        )
        keys = [row["key"] for row in rows]
        # The skipped second span and the third span arrive as one job.
        assert f"extract:{key}:2-4" in keys
        assert not service.store.meta_get(session_key)
    finally:
        service.close()


def test_close_hosts_a_span_the_cadence_skipped(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=2,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s10", project_path=str(project)
        )
        key = str(session.key)
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and "hosted_job" not in first
        assert service.store.meta_get("hosted_from:" + key) == "0"

        # Plan M12: the cadence would still block a turn pass, but close gets
        # one hosted look at the signal-bearing span.
        closed = finish_session_extraction(service, key, session_store=session_store)
        assert closed is not None and closed.get("hosted_job")
        row = service.store.fetchone(
            "SELECT key FROM job_queue WHERE status = 'pending' "
            "ORDER BY id DESC LIMIT 1"
        )
        assert row is not None and row["key"] == f"extract:{key}:0-1"
        assert not service.store.meta_get("hosted_from:" + key)
        assert service.store.meta_get("extract_hosted_closed:" + key)

        again = finish_session_extraction(service, key, session_store=session_store)
        assert again is not None and "hosted_job" not in again
        assert len(jobs.list_jobs(service.store, status="pending")) == 1
    finally:
        service.close()


def test_close_hosts_a_skipped_span_with_the_new_remainder(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=2,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s11", project_path=str(project)
        )
        key = str(session.key)
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and "hosted_job" not in first

        _append(
            session_store,
            session,
            "user",
            "Remember that gamma needs the retry wrapper.",
        )
        closed = finish_session_extraction(service, key, session_store=session_store)
        assert closed is not None and closed["cursor"] == 2
        row = service.store.fetchone(
            "SELECT key FROM job_queue WHERE status = 'pending' "
            "ORDER BY id DESC LIMIT 1"
        )
        # The skipped first span and the close-time remainder are one job.
        assert row is not None and row["key"] == f"extract:{key}:0-2"
    finally:
        service.close()


def test_close_hosts_the_final_remainder_after_a_hosted_pass(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=1,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s12", project_path=str(project)
        )
        key = str(session.key)
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and first.get("hosted_job")

        _append(
            session_store,
            session,
            "user",
            "Remember that gamma needs the retry wrapper.",
        )
        closed = finish_session_extraction(service, key, session_store=session_store)
        assert closed is not None and closed.get("hosted_job")
        rows = service.store.fetchall(
            "SELECT key FROM job_queue WHERE status = 'pending' ORDER BY id"
        )
        assert [row["key"] for row in rows] == [f"extract:{key}:0-1", f"extract:{key}:1-2"]

        again = finish_session_extraction(service, key, session_store=session_store)
        assert again is not None and "hosted_job" not in again
        assert len(jobs.list_jobs(service.store, status="pending")) == 2
    finally:
        service.close()


def test_close_runs_the_local_pass_without_a_light_model(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(tmp_path, project, extraction="auto", light_model="")
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s13", project_path=str(project)
        )
        key = str(session.key)
        _append(session_store, session, "user", "Remember that alpha uses beta.")
        first = extract_incremental(service, key, session_store=session_store)
        assert first is not None and first["saved"]
        assert len(service.list_facts(status="pending")) == 1

        # Plan M12: without a hosted model, the once-only close pass runs on
        # the local extractor over the last span.
        closed = finish_session_extraction(service, key, session_store=session_store)
        assert closed is not None and closed["candidates"] == 1
        # Re-extracting the same span merges the pending fact.
        assert len(service.list_facts(status="pending")) == 1
        assert service.store.meta_get("extract_local_closed:" + key)

        again = finish_session_extraction(service, key, session_store=session_store)
        assert again is not None and again.get("skipped") == "up to date"
    finally:
        service.close()


def test_a_long_hosted_span_is_split_and_capped(
    tmp_path: Path, session_store: SessionStore, project: Path
) -> None:
    service = _service(
        tmp_path,
        project,
        extraction="light-model",
        light_model="fake/model",
        hosted_extract_every_turns=1,
        max_extract_input_tokens=400,
        max_hosted_chunks_per_pass=2,
    )
    try:
        session = session_store.create(
            agent_id="unboundcode", session_id="s8", project_path=str(project)
        )
        for index in range(8):
            _append(
                session_store,
                session,
                "user",
                f"Remember that component{index} "
                + "needs the retry wrapper " * 20
                + ".",
            )
        result = extract_incremental(
            service, str(session.key), session_store=session_store
        )
        assert result is not None and result.get("hosted_job")
        rows = service.store.fetchall(
            "SELECT key FROM job_queue WHERE status = 'pending' ORDER BY id"
        )
        # Two chunks this pass; the rest are remembered for the next pass.
        assert len(rows) == 2
        marker = service.store.meta_get("hosted_from:" + str(session.key))
        assert marker is not None and int(marker) > 0
    finally:
        service.close()


def test_sweep_filters_by_project_before_its_limit(
    tmp_path: Path, project: Path
) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    service = _service(tmp_path, project)
    try:
        mine = store.create(
            agent_id="unboundcode", session_id="mine", project_path=str(project)
        )
        _append(
            store,
            mine,
            "user",
            "Remember that this project's session must survive the limit.",
        )
        old = time.time() - 7_200
        os.utime(store.path_for(mine.key), (old, old))

        other_project = tmp_path / "other"
        other_project.mkdir()
        for index in range(60):
            other = store.create(
                agent_id="unboundcode",
                session_id=f"other{index}",
                project_path=str(other_project),
            )
            _append(
                store,
                other,
                "user",
                "Remember that another project has newer work.",
            )

        report = sweep_unextracted(
            service, session_store=store, idle_seconds=60, limit=2
        )
        assert report["count"] == 1
        assert report["swept"][0]["session_key"] == str(mine.key)
    finally:
        service.close()


def test_sweep_with_zero_idle_accepts_a_fresh_file(
    tmp_path: Path, project: Path
) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    service = _service(tmp_path, project)
    try:
        session = store.create(
            agent_id="unboundcode", session_id="fresh", project_path=str(project)
        )
        _append(store, session, "user", "Remember that a fresh session is swept.")
        # A filesystem mtime can lead the process clock by a moment; idle=0
        # means no wait, so that file must still be extracted (plan M14).
        ahead = time.time() + 5
        os.utime(store.path_for(session.key), (ahead, ahead))

        report = sweep_unextracted(service, session_store=store, idle_seconds=0)
        assert report["count"] == 1
        assert report["swept"][0]["session_key"] == str(session.key)
    finally:
        service.close()


def test_sweep_floor_skips_old_files_but_keeps_new_ones(
    tmp_path: Path, project: Path
) -> None:
    store = SessionStore(sessions_dir=tmp_path / "sessions")
    service = _service(tmp_path, project)
    try:
        old = store.create(
            agent_id="unboundcode", session_id="old", project_path=str(project)
        )
        _append(store, old, "user", "Remember that the old session is swept.")
        ancient = time.time() - 7_200
        os.utime(store.path_for(old.key), (ancient, ancient))

        first = sweep_unextracted(service, session_store=store, idle_seconds=60)
        assert first["count"] == 1
        floors = service.store.fetchall(
            "SELECT value FROM meta WHERE key LIKE 'sweep_floor:%'"
        )
        assert floors and float(floors[0]["value"]) > 0

        # A session newer than the floor is still examined after the fast path.
        newer = store.create(
            agent_id="unboundcode", session_id="newer", project_path=str(project)
        )
        _append(store, newer, "user", "Remember that the newer session is swept too.")
        second = sweep_unextracted(service, session_store=store, idle_seconds=0)
        assert second["count"] == 1
        assert second["swept"][0]["session_key"] == str(newer.key)
    finally:
        service.close()

"""Phase 0 tests for the v3 memory engine."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import FactScope, MemoryError, MemoryService
from unboundcode.memstore.jobs import claim, complete, enqueue
from unboundcode.memstore.schema import missing_objects
from unboundcode.memstore.util import content_hash


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="hybrid",
        allow_hard_delete=False,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


def test_schema_has_every_object(service: MemoryService) -> None:
    missing = missing_objects(service.store.conn)
    assert missing == {"tables": [], "triggers": [], "indexes": []}
    assert service.store.conn.execute("PRAGMA user_version").fetchone()[0] == 3
    assert service.store.conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_fts_triggers_index_insert_and_update(service: MemoryService) -> None:
    result = service.save(
        "The database uses WAL mode for concurrent readers.",
        subject="sqlite WAL",
        importance=4,
    )
    rows = service.store.fetchall(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", ('"WAL"',)
    )
    assert [row["rowid"] for row in rows] == [result.fact.id]

    service.store.update(result.fact.id, content="The database uses WAL mode and a busy timeout.")
    rows = service.store.fetchall(
        "SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", ('"busy"',)
    )
    assert [row["rowid"] for row in rows] == [result.fact.id]


def test_scope_rules_reject_invalid_combinations(service: MemoryService, project: Path) -> None:
    with pytest.raises(MemoryError) as exc:
        service.save("global fact", scope="global", project_path=project)
    assert exc.value.code == "INVALID_SCOPE"

    with pytest.raises(MemoryError) as exc:
        service.save("file fact", scope="file")
    assert exc.value.code == "INVALID_SCOPE"


def test_content_hash_is_scope_sensitive_and_preserves_case() -> None:
    base = dict(
        scope="project",
        project_path="C:/a",
        file_path=None,
        type="fact",
        subject="Imports",
        predicate=None,
        content="Use useState here",
    )
    assert content_hash(**base) != content_hash(**{**base, "project_path": "C:/b"})
    assert content_hash(**base) != content_hash(**{**base, "content": "useState"})
    assert content_hash(**base) == content_hash(**{**base, "content": "Use useState here."})


def test_duplicate_save_merges_without_a_second_row(service: MemoryService) -> None:
    first = service.save(
        "Use absolute imports in this package.", subject="imports", tags=["python"]
    )
    second = service.save(
        "Use absolute imports in this package.", subject="imports", tags=["imports"]
    )

    assert first.created is True
    assert second.created is False
    assert second.merged is True
    assert second.fact.id == first.fact.id
    assert second.fact.tags == ["imports", "python"]
    assert service.stats()["total"] == 1


def test_different_content_under_same_key_supersedes(service: MemoryService) -> None:
    old = service.save(
        "Use absolute imports in this package.",
        type="convention",
        subject="imports",
        predicate="absolute",
    )
    new = service.save(
        "Use relative imports in this package.",
        type="convention",
        subject="imports",
        predicate="absolute",
    )

    stored_old = service.get(old.fact.uid)
    assert stored_old.status == "superseded"
    assert stored_old.superseded_by == new.fact.id
    assert new.fact.status == "active"
    link = service.store.fetchone(
        "SELECT rel FROM memory_link WHERE source_id = ? AND target_id = ?",
        (new.fact.id, old.fact.id),
    )
    assert link["rel"] == "supersedes"


def test_recall_never_leaks_between_projects(config: MemoryConfig, tmp_path: Path) -> None:
    a = MemoryService(config, project_path=tmp_path / "a", worktree_path=tmp_path / "a")
    b = MemoryService(config, project_path=tmp_path / "b", worktree_path=tmp_path / "b")
    try:
        a.save("The auth service uses JWT refresh tokens.", subject="auth")
        assert a.search("JWT refresh tokens")
        assert b.search("JWT refresh tokens") == []

        a.save("Prefer short commit subjects.", scope="global", type="preference")
        assert b.search("commit subjects")
    finally:
        a.close()
        b.close()


def test_file_scope_records_sources_and_detects_staleness(
    service: MemoryService, project: Path
) -> None:
    source = project / "src" / "a.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n", encoding="utf-8")

    result = service.save(
        "The a module must stay importable without side effects.",
        scope="file",
        file_path="src/a.py",
        sources=["src/a.py"],
    )
    assert result.fact.sources[0].path == "src/a.py"
    assert result.fact.sources[0].blob_hash

    source.write_text("VALUE = 2\n", encoding="utf-8")
    stale = service.staleness()
    assert stale == [{"uid": result.fact.uid, "paths": ["src/a.py"]}]
    assert service.get(result.fact.uid).status == "needs_review"


def test_confirm_folds_feedback_into_base_confidence(service: MemoryService) -> None:
    saved = service.save(
        "The tests run with pytest.",
        status="needs_review",
        confidence=0.6,
    )
    service.store.update(saved.fact.id, feedback_delta=0.1)

    confirmed = service.confirm(saved.fact.uid)
    assert confirmed.status == "active"
    # Confirmation adds +0.10 to the existing +0.10 delta, then folds it.
    assert confirmed.confidence == pytest.approx(0.8)
    assert confirmed.feedback_delta == 0.0


def test_archive_is_soft_and_hard_delete_is_gated(service: MemoryService) -> None:
    saved = service.save("This fact will be archived.")

    result = service.forget(saved.fact.uid)
    assert result["deleted"] is False
    assert service.get(saved.fact.uid).status == "archived"

    with pytest.raises(MemoryError) as exc:
        service.forget(saved.fact.uid, hard=True, allow_hard_delete=True)
    assert exc.value.code == "MEMORY_DELETE_FORBIDDEN"

    service.config.allow_hard_delete = True
    deleted = service.forget(saved.fact.uid, hard=True, allow_hard_delete=True)
    assert deleted["deleted"] is True
    with pytest.raises(MemoryError):
        service.get(saved.fact.uid)


def test_hard_delete_global_needs_the_lever_and_refuses_other_projects(
    service: MemoryService, config: MemoryConfig, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    other_service = MemoryService(config, project_path=other, worktree_path=other)
    try:
        foreign = other_service.save("A fact from another project.")
        shared = service.save("A shared preference.", scope="global")
        config.allow_hard_delete = True

        with pytest.raises(MemoryError) as exc:
            service.forget(shared.fact.uid, hard=True, allow_hard_delete=True)
        assert exc.value.code == "NOT_FOUND"

        with pytest.raises(MemoryError) as exc:
            service.forget(
                foreign.fact.uid,
                hard=True,
                allow_hard_delete=True,
                allow_global=True,
            )
        assert exc.value.code == "NOT_FOUND"

        deleted = service.forget(
            shared.fact.uid,
            hard=True,
            allow_hard_delete=True,
            allow_global=True,
        )
        assert deleted["deleted"] is True
        with pytest.raises(MemoryError):
            service.get(shared.fact.uid)
        assert other_service.get(foreign.fact.uid).uid == foreign.fact.uid
    finally:
        other_service.close()


def test_secret_is_rejected_before_save(service: MemoryService) -> None:
    with pytest.raises(MemoryError) as exc:
        service.save("Set api_key = sk-proj-abcdefghijklmnopqrstuvwxyz123456")
    assert exc.value.code == "SECRET_DETECTED"
    assert service.stats()["total"] == 0


def test_search_respects_the_row_cap(service: MemoryService) -> None:
    for index in range(25):
        service.save(f"Fact number {index} about retrieval.", subject=f"topic {index}")
    hits = service.search("retrieval", limit=100)
    assert len(hits) <= 20


def test_unmatched_query_returns_nothing(service: MemoryService) -> None:
    service.save("The auth service uses JWT refresh tokens.", subject="auth")
    assert service.search("kubernetes ingress") == []
    assert service.search("")  # empty query still returns a bounded recent list


def test_job_queue_is_idempotent_and_leases(service: MemoryService) -> None:
    first = enqueue(service.store, "embed", {"memory_id": 1}, key="embed:1")
    second = enqueue(service.store, "embed", {"memory_id": 1}, key="embed:1")
    assert first == second

    job = claim(service.store)
    assert job is not None and job.id == first
    assert complete(service.store, job) is True
    assert complete(service.store, job) is False

    second_job = enqueue(service.store, "digest", {}, key="digest:1")
    leased = claim(service.store)
    assert leased is not None and leased.id == second_job
    service.store.execute(
        "UPDATE job_queue SET locked_at = '2020-01-01T00:00:00.000Z' WHERE id = ?",
        (second_job,),
    )
    reclaimed = claim(service.store)
    assert reclaimed is not None and reclaimed.id == second_job
    assert reclaimed.tries == 2


def test_extraction_off_leaves_extract_jobs_unclaimed(service: MemoryService) -> None:
    enqueue(service.store, "extract_session", {}, key="extract:s1")
    assert claim(service.store, extraction_on=False) is None


def test_doctor_reports_a_healthy_schema(service: MemoryService) -> None:
    from unboundcode.memstore.doctor import doctor

    report = doctor(service)
    assert report["schema"]["ok"] is True
    assert report["health"]["ok"] is True
    assert report["health"]["schema_version"] == 3


def test_config_declares_v3_keys_and_privacy() -> None:
    settings = Settings(
        memory={"db_path": "~/custom/memory_v3.db", "engine": "v3", "storage": "global"},
        privacy={"redact_secrets": True, "send_code_for_summaries": False},
    )
    assert settings.memory.engine == "v3"
    assert settings.memory.storage == "global"
    assert settings.memory.max_items == 8
    assert settings.memory.db_path.is_absolute()
    assert settings.privacy.send_code_for_summaries is False


def test_project_and_file_scope_values_are_stable(service: MemoryService, project: Path) -> None:
    result = service.save(
        "Keep the CLI thin.",
        scope=FactScope.PROJECT.value,
        subject="architecture",
    )
    assert result.fact.project_path.replace("\\", "/") == service.project_path
    assert result.fact.file_path is None

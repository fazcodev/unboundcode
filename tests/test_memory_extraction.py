"""Extraction settings and job-service contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryError, MemoryService
from unboundcode.memstore.jobs import claim, complete, enqueue


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid")
    settings = Settings(memory=config)
    monkeypatch.setattr("unboundcode.config._settings", settings)
    config_path = tmp_path / "config.yaml"
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.config_path", lambda: config_path
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.provider_ready",
        lambda provider: provider == "gemini",
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.known_models", lambda provider: {"pro"}
    )
    project = tmp_path / "project"
    project.mkdir()
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance, config_path
    instance.close()


def test_local_mode_preserves_unrelated_config(service) -> None:
    instance, config_path = service
    config_path.write_text(
        yaml.safe_dump(
            {
                "default_provider": "gemini",
                "providers": {"gemini": {"api_key": "keep-me"}},
                "memory": {"engine": "v3", "storage": "hybrid"},
            }
        ),
        encoding="utf-8",
    )

    result = instance.set_extraction("local")
    assert result["mode"] == "local"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert data["providers"]["gemini"]["api_key"] == "keep-me"
    assert data["memory"]["engine"] == "v3"
    assert data["memory"]["extraction"] == "local"


def test_hosted_requires_confirmation_and_credentials(service) -> None:
    instance, _ = service
    with pytest.raises(MemoryError) as exc:
        instance.set_extraction("hosted", model="gemini/pro")
    assert exc.value.code == "CONFIRM_REQUIRED"

    result = instance.set_extraction(
        "hosted", model="gemini/pro", confirm_hosted=True
    )
    assert result["mode"] == "hosted"
    assert result["model"] == "gemini/pro"
    assert result["hosted_available"] is True
    assert result["last_hosted_job_at"] is None

    same = instance.set_extraction("hosted", model="gemini/pro")
    assert same["mode"] == "hosted"
    assert same["model"] == "gemini/pro"

    with pytest.raises(MemoryError) as unknown:
        instance.set_extraction(
            "hosted", model="gemini/not-a-real-model", confirm_hosted=True
        )
    assert unknown.value.code == "INVALID_MODEL"


def test_extraction_mode_matrix(service) -> None:
    instance, _ = service
    cases = [
        ("off", "", "off"),
        ("local", "", "local"),
        ("light-model", "gemini/pro", "hosted"),
        ("light-model", "", "local"),
        ("auto", "", "local"),
        ("auto", "gemini/pro", "hosted"),
    ]
    for extraction_value, model, expected in cases:
        instance.config.extraction = extraction_value
        instance.config.light_model = model
        payload = instance.get_extraction()
        assert payload["mode"] == expected, (extraction_value, model, payload)


def test_jobs_are_listed_and_only_failed_jobs_retry(service) -> None:
    instance, _ = service
    job_id = enqueue(instance.store, "digest", {}, key="digest:test")
    instance.store.execute(
        "UPDATE job_queue SET status = 'failed', last_error = 'boom' WHERE id = ?",
        (job_id,),
    )
    failed = instance.list_jobs(status="failed")
    assert [job.id for job in failed] == [job_id]
    assert instance.retry_job(job_id) is True

    done_id = enqueue(instance.store, "embed", {}, key="embed:test")
    instance.store.execute(
        "UPDATE job_queue SET status = 'done' WHERE id = ?", (done_id,)
    )
    with pytest.raises(MemoryError) as exc:
        instance.retry_job(done_id)
    assert exc.value.code == "CONFLICT"


def test_completed_fallback_clears_the_hosted_model(service) -> None:
    instance, _ = service
    job_id = enqueue(
        instance.store,
        "extract_session",
        {},
        key="extract:fallback",
        model="gemini/pro",
    )
    job = claim(instance.store, extraction_on=True)
    assert job is not None and job.id == job_id
    assert complete(instance.store, job, {"model": None, "fallback": "budget"})
    row = instance.store.fetchone(
        "SELECT status, model FROM job_queue WHERE id = ?", (job_id,)
    )
    assert row["status"] == "done"
    assert row["model"] is None
    assert instance.last_hosted_job_at() is None


def test_last_hosted_job_is_read_from_the_queue(service) -> None:
    instance, _ = service
    job_id = enqueue(instance.store, "extract_session", {}, key="extract:test")
    instance.store.execute(
        "UPDATE job_queue SET status = 'done', model = 'gemini/pro', "
        "created_at = '2026-01-02T03:04:05.000Z' WHERE id = ?",
        (job_id,),
    )
    assert instance.last_hosted_job_at() == "2026-01-02T03:04:05.000Z"
    assert instance.get_extraction()["last_hosted_job_at"] == "2026-01-02T03:04:05.000Z"

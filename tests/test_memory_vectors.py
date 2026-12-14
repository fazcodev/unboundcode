"""Vector encoding, hybrid RRF, and embedding lifecycle tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService, vectors
from unboundcode.memstore.jobs import enqueue
from unboundcode.memstore.worker import JobWorker


class FakeEmbedder:
    """Two-dimensional deterministic embedder for retrieval order tests."""

    model = "test-fake"
    dim = 2

    def embed(self, text: str) -> list[float]:
        lowered = text.lower()
        if "alpha" in lowered or "zeta" in lowered:
            return [1.0, 0.0]
        if "auth" in lowered:
            return [0.0, 1.0]
        return [0.0, 0.0]


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(
        config,
        project_path=project,
        worktree_path=project,
        embedder=FakeEmbedder(),
    )
    yield instance
    instance.close()


def test_float32_round_trip_normalizes() -> None:
    blob = vectors.encode([3.0, 4.0])
    decoded = vectors.decode(blob, 2)
    assert decoded == pytest.approx([0.6, 0.8], abs=1e-6)
    assert vectors.dot(decoded, decoded) == pytest.approx(1.0)
    assert vectors.encode([0.0, 0.0]) == vectors.encode([0.0, 0.0])


def test_save_embeds_and_a_vector_only_hit_surfaces(service: MemoryService) -> None:
    saved = service.save("A durable alpha fact", subject="alpha")
    assert service.vectors.has_embeddings(model="test-fake", dim=2)

    hits = service.search("zeta")
    assert [hit.fact.uid for hit in hits] == [saved.fact.uid]
    assert hits[0].matched_by == "vector"


def test_fts_and_vector_lists_fuse(service: MemoryService) -> None:
    saved = service.save("The alpha deployment fact", subject="alpha")
    hits = service.search("alpha")
    assert hits
    assert hits[0].fact.uid == saved.fact.uid
    assert hits[0].matched_by == "hybrid"


def test_unrelated_vector_does_not_surface(service: MemoryService) -> None:
    service.save("The auth service uses JWT refresh tokens", subject="auth")
    assert service.search("kubernetes ingress") == []


def test_archive_removes_the_vector(service: MemoryService) -> None:
    saved = service.save("A durable alpha fact", subject="alpha")
    before = service.vectors.epoch()
    service.forget(saved.fact.uid)
    assert service.vectors.epoch() > before
    assert service.search("zeta") == []
    row = service.store.fetchone(
        "SELECT 1 FROM memory_embedding WHERE memory_id = ?", (saved.fact.id,)
    )
    assert row is None


def test_embed_job_backfills_missing_vectors(service: MemoryService) -> None:
    saved = service.save("A durable alpha fact", subject="alpha")
    service.vectors.delete(saved.fact.id)
    job_id = enqueue(service.store, "embed", {"fact_id": saved.fact.id})
    worker = JobWorker(service)
    result = worker.run_once()
    assert result is not None
    assert result.ok is True
    assert result.job_id == job_id
    assert service.vectors.has_embeddings(model="test-fake", dim=2)

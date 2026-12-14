"""Real embedder inference: save one fact and recall it (plan M3).

The test is marked ``model`` so the normal suite stays fast. The packaging job
(M5) runs it after installing the wheel, where the bundled model must exist.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import vectors
from unboundcode.memstore.service import MemoryService

pytestmark = pytest.mark.model


def _bundled_model_available() -> bool:
    try:
        return (vectors.bundled_model_dir() / "model_int8.onnx").is_file()
    except Exception:  # noqa: BLE001 - a missing package data set means skip
        return False


def test_bundled_embedder_saves_and_recalls(tmp_path: Path) -> None:
    if not _bundled_model_available():
        pytest.skip("bundled embedder is not present")

    config = MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="user",
        embedder=vectors.BUNDLED_MODEL,
        min_free_mb_vectors=0,
    )
    service = MemoryService(config, project_path=tmp_path, worktree_path=tmp_path)
    try:
        assert service.embedder is not None
        saved = service.save(
            "Release wheels are published to the signed artifact channel",
            scope="project",
            storage="user",
            subject="release",
        )
        assert service.embed_fact(saved.fact.id) is True

        hits = service.search("signed artifact channel", limit=5)
        assert any(hit.fact.id == saved.fact.id for hit in hits)
    finally:
        service.close()

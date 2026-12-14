"""A read-only memory session fails closed at the store (plan M6)."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore.models import MemoryError
from unboundcode.memstore.service import MemoryService


def test_read_only_service_refuses_writes_and_still_reads(tmp_path: Path) -> None:
    config = MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="user",
        embedder="none",
    )
    writer = MemoryService(config, project_path=tmp_path, worktree_path=tmp_path)
    try:
        saved = writer.save(
            "The shared cache uses redis in production",
            scope="project",
            storage="user",
            subject="cache",
        )
    finally:
        writer.close()

    reader = MemoryService(
        config,
        project_path=tmp_path,
        worktree_path=tmp_path,
        read_only=True,
    )
    try:
        hits = reader.search("shared cache redis", limit=5)
        assert any(hit.fact.id == saved.fact.id for hit in hits)

        writes = (
            lambda: reader.save(
                "A new fact that must not be written",
                scope="project",
                storage="user",
            ),
            lambda: reader.note_session("agent:main:readonly"),
            lambda: reader.sync_repo(),
            lambda: reader.queue_embedding(),
            lambda: reader.confirm(saved.fact.id),
            lambda: reader.store.record_use(
                saved.fact.id, session_id=None, turn=1, rank=1
            ),
        )
        for write in writes:
            with pytest.raises(MemoryError) as error:
                write()
            assert error.value.code == "READ_ONLY"
    finally:
        reader.close()

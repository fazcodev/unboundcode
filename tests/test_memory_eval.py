"""Recall@k evaluation harness tests."""

from __future__ import annotations

from pathlib import Path

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService
from unboundcode.memstore.eval import DEFAULT_PAIRS, EvalPair, run_eval, seed_pairs


def test_default_pair_set_is_reproducible(tmp_path: Path) -> None:
    assert len(DEFAULT_PAIRS) == 30
    service = MemoryService(
        MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid"),
        project_path=tmp_path / "project",
        worktree_path=tmp_path / "project",
    )
    try:
        seed_pairs(service, DEFAULT_PAIRS)
        report = run_eval(service)
        assert report["cases"] == 30
        assert report["recall_at_k"] >= 0.80
        assert report["ok"] is True
    finally:
        service.close()


def test_eval_reports_a_miss(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    service = MemoryService(
        MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid"),
        project_path=project,
        worktree_path=project,
    )
    try:
        seed_pairs(service, [EvalPair("alpha query", "The alpha fact")])
        report = run_eval(service, [EvalPair("zzzz unmatched", "Never saved")])
        assert report["hits"] == 0
        assert report["recall_at_k"] == 0
        assert report["ok"] is False
    finally:
        service.close()

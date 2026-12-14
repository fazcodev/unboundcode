"""The bundled ONNX embedder is real, verified, and semantically useful."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService, vectors


def test_bundled_onnx_embedder_loads_and_normalizes() -> None:
    embedder = vectors.build_embedder(MemoryConfig(embedder="BAAI/bge-small-en-v1.5"))
    assert isinstance(embedder, vectors.OnnxEmbedder)
    assert embedder.model == vectors.BUNDLED_MODEL
    assert embedder.dim == vectors.DEFAULT_DIM == 384

    first = embedder.embed("The auth service uses JWT refresh tokens")
    second = embedder.embed("Login sessions refresh using JSON Web Tokens")
    unrelated = embedder.embed("Kubernetes ingress controller")
    assert len(first) == 384
    assert vectors.dot(first, first) == pytest.approx(1.0)
    assert vectors.dot(first, second) > vectors.dot(first, unrelated)


def test_embedder_none_is_explicit_fts_only() -> None:
    assert vectors.build_embedder(MemoryConfig(embedder="none")) is None


def test_hash_embedder_requires_an_explicit_choice() -> None:
    embedder = vectors.build_embedder(MemoryConfig(embedder="hash"))
    assert isinstance(embedder, vectors.HashingEmbedder)
    assert embedder.model == vectors.HASH_MODEL


def test_model_manifest_is_complete() -> None:
    directory = vectors.bundled_model_dir()
    manifest = vectors._verify_model_dir(directory)
    assert manifest["model"] == vectors.BUNDLED_MODEL
    assert manifest["dimension"] == vectors.DEFAULT_DIM
    assert set(manifest["files"]) >= {
        "model_int8.onnx",
        "tokenizer.json",
        "config.json",
    }


def test_switching_from_hash_to_bge_backfills_old_facts(tmp_path: Path) -> None:
    db = tmp_path / "memory_v3.db"
    project = tmp_path / "project"
    project.mkdir()
    fallback = MemoryService(
        MemoryConfig(db_path=db, storage="hybrid", embedder="hash"),
        project_path=project,
        worktree_path=project,
    )
    try:
        fallback.save("The auth service uses JWT refresh tokens", subject="auth")
        assert fallback.vectors.has_embeddings(
            model=vectors.HASH_MODEL, dim=vectors.HASH_DIM
        )
    finally:
        fallback.close()

    upgraded = MemoryService(
        MemoryConfig(
            db_path=db,
            storage="hybrid",
            embedder=vectors.BUNDLED_MODEL,
        ),
        project_path=project,
        worktree_path=project,
    )
    try:
        assert upgraded.embed_missing(limit=10) == 1
        assert upgraded.vectors.has_embeddings(
            model=vectors.BUNDLED_MODEL, dim=vectors.DEFAULT_DIM
        )
    finally:
        upgraded.close()

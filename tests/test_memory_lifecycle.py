"""Feedback, consolidation, retention, links, and digest tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService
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


def _insert(
    service: MemoryService,
    content: str,
    *,
    subject: str,
    predicate: str | None = None,
    importance: int = 1,
    created_by: str = "agent",
    created_at: str = "2020-01-01T00:00:00.000Z",
):
    digest = content_hash(
        scope="project",
        project_path=service.project_path,
        file_path=None,
        type="fact",
        subject=subject,
        predicate=predicate,
        content=content,
    )
    return service.store.insert_fact(
        uid=f"test-{content[:16]}-{subject}-{created_at[-5:]}",
        type="fact",
        scope="project",
        project_path=service.project_path,
        subject=subject,
        predicate=predicate,
        content=content,
        content_hash=digest,
        importance=importance,
        created_by=created_by,
        created_at=created_at,
        updated_at=created_at,
        valid_from=created_at,
    )


def test_feedback_is_bounded_and_confirm_folds_it(service: MemoryService) -> None:
    saved = service.save("The alpha convention", subject="alpha", confidence=0.5)
    service.record_feedback(saved.fact.uid, outcome="success")
    assert service.get(saved.fact.uid).feedback_delta == pytest.approx(0.02)
    service.record_feedback(saved.fact.uid, outcome="correction")
    assert service.get(saved.fact.uid).feedback_delta == pytest.approx(-0.03)
    # Production requires the checkout-locked path (plan 6.6); plain confirm
    # raises USE_CONFIRM_LOCKED because it can rewrite a fact file.
    confirmed = asyncio.run(service.confirm_locked(saved.fact.uid))
    assert confirmed.feedback_delta == 0
    # The explicit confirmation adds +0.10 to the accumulated -0.03 delta.
    assert confirmed.confidence == pytest.approx(0.57)


def test_consolidate_merges_same_key_and_is_idempotent(service: MemoryService) -> None:
    first = _insert(
        service, "First alpha note", subject="alpha", predicate="alpha"
    )
    second = _insert(
        service, "Second alpha note", subject="alpha", predicate="alpha"
    )
    report = service.consolidate()
    assert report["groups"] == 1
    active = [
        fact
        for fact in service.list_facts(limit=20)
        if fact.status == "active" and fact.subject == "alpha"
    ]
    # The newest member of the key survives; the older row is superseded.
    assert [fact.id for fact in active] == [second.id]
    assert service.store.get(first.id).status == "superseded"
    again = service.consolidate()
    assert again["groups"] == 0


def test_prune_archives_only_unused_unsourced_non_user_facts(
    service: MemoryService,
) -> None:
    old = _insert(service, "Old low-value note", subject="old")
    pinned = _insert(service, "Pinned note", subject="pinned")
    service.store.update(pinned.id, pinned=True)
    user = _insert(
        service, "User note", subject="user", created_by="user"
    )
    recent = _insert(
        service,
        "Recent note",
        subject="recent",
        created_at="2026-11-30T00:00:00.000Z",
    )
    report = service.prune(days=90)
    assert report["archived"] == [old.uid]
    assert service.store.get(old.id).status == "archived"
    assert service.store.get(pinned.id).status == "active"
    assert service.store.get(user.id).status == "active"
    assert service.store.get(recent.id).status == "active"


def test_links_traverse_and_unlink(service: MemoryService) -> None:
    left = service.save("Alpha source", subject="alpha")
    right = service.save("Beta target", subject="beta")
    service.link(left.fact.uid, right.fact.uid, rel="depends_on")
    related = service.related(left.fact.uid, depth=2)
    assert [(item["fact"].uid, item["rel"]) for item in related] == [
        (right.fact.uid, "depends_on")
    ]
    service.unlink(left.fact.uid, right.fact.uid, rel="depends_on")
    assert service.related(left.fact.uid) == []


def test_digest_is_deterministic_and_ignores_itself(
    service: MemoryService,
) -> None:
    service.save("Alpha fact", subject="alpha")
    service.save("Beta fact", subject="beta")
    first = service.digest()
    assert first is not None
    assert first.created_by == "digest"
    assert "2 active facts" in first.content
    second = service.digest()
    assert second is not None
    assert second.created_by == "digest"
    assert "2 active facts" in second.content
    assert service.digest().id == second.id

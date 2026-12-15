"""Deterministic relevance floor for per-turn memory injection.

When neither a decision model nor an ONNX reranker is configured, the
fused hit list previously filled all ``max_items`` slots regardless of
relevance. The floor drops weak hits (single common word, FTS-only) and
keeps strong ones (pinned, file-match, hybrid, subject match, or at
least two distinct query terms), always preserving the top hit.
"""

from __future__ import annotations

from unboundcode.memstore.models import Fact, SearchHit
from unboundcode.memstore.rerank import (
    apply_relevance_floor,
    rerank_with_fallback,
)
from unboundcode.memstore.retrieval import fuse_candidates


def _fact(fid: int, subject: str, content: str, *, pinned: bool = False) -> Fact:
    return Fact(
        id=fid,
        uid=f"u{fid}",
        origin="user",
        type="fact",
        scope="project",
        subject=subject,
        content=content,
        content_hash=f"h{fid}",
        status="active",
        pinned=pinned,
    )


def _hit(
    fid: int,
    *,
    matched_by: str = "fts",
    file_match: bool = False,
    matched_terms: int = 0,
    subject_match: bool = False,
    pinned: bool = False,
) -> SearchHit:
    return SearchHit(
        fact=_fact(fid, f"subject {fid}", "content", pinned=pinned),
        score=0.02,
        rank=fid,
        matched_by=matched_by,
        file_match=file_match,
        matched_terms=matched_terms,
        subject_match=subject_match,
    )


def test_floor_drops_weak_keeps_strong_and_top() -> None:
    hits = [
        _hit(1),  # weak, but top hit: always kept
        _hit(2, matched_terms=3),  # strong: multi-term
        _hit(3),  # weak single-word FTS-only: dropped
        _hit(4, matched_by="hybrid"),  # strong: both signals
        _hit(5, pinned=True),  # strong: pinned
        _hit(6, file_match=True),  # strong: touched file
        _hit(7, subject_match=True),  # strong: subject terms
        _hit(8, matched_terms=1),  # weak: one term only
    ]
    kept = apply_relevance_floor(hits)
    assert [h.fact.id for h in kept] == [1, 2, 4, 5, 6, 7]
    assert [h.rank for h in kept] == [1, 2, 3, 4, 5, 6]


def test_floor_min_strong_preserves_top_n() -> None:
    # A strong hit exists (so the floor is active), but the top two are
    # preserved regardless of their own strength.
    hits = [_hit(1), _hit(2), _hit(3, matched_terms=2), _hit(4)]
    kept = apply_relevance_floor(hits, min_strong=2)
    assert [h.fact.id for h in kept] == [1, 2, 3]


def test_floor_disabled_returns_hits_unchanged() -> None:
    hits = [_hit(1), _hit(2), _hit(3)]
    assert apply_relevance_floor(hits, enabled=False) is hits


def test_fallback_applies_floor_only_without_reranker() -> None:
    hits = [_hit(1), _hit(2), _hit(3, matched_terms=2)]
    # No rerankers configured: floor applies automatically (no toggle).
    out = rerank_with_fallback(None, None, "q", "", list(hits))
    assert [h.fact.id for h in out] == [1, 3]


def test_fuse_records_relevance_evidence() -> None:
    strong = _fact(1, "checkout lock wedge", "CheckoutLock self-heals wedged locks")
    weak = _fact(2, "swarm roles", "model resolution for workers")
    hits = fuse_candidates(
        [(strong, -1.0), (weak, -0.5)],
        query="checkout lock wedge fix",
    )
    by_id = {h.fact.id: h for h in hits}
    assert by_id[1].matched_terms >= 3
    assert by_id[1].subject_match is True
    assert by_id[2].matched_terms == 0  # shares no query term at all
    assert by_id[2].subject_match is False

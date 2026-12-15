"""FTS5 retrieval, reciprocal-rank fusion, and bounded scoring.

Vectors are not wired yet (Phase 3). This module already returns the exact
shape the hybrid path will use, so adding a vector list is a local change and
the scoring rules do not move.
"""

from __future__ import annotations

import math
import re
from typing import Iterable

from unboundcode.memstore.models import LIVE_STATUSES, Fact, FactStatus, SearchHit
from unboundcode.memstore.store import MemoryStoreV3
from unboundcode.memstore.util import age_days, subject_terms

STOPWORDS = frozenset(
    "a an and are as at be but by for from has have how i if in into is it its "
    "me my of on or our so that the their them then there these they this to "
    "was we were what when where which who why will with you your".split()
)
_TERM = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-/]*")
MAX_QUERY_TERMS = 20
# Recall never returns a pending candidate; a decision about one must see it
# (plan M21), so the status filter is a parameter rather than a literal.
# ``LIVE_STATUSES`` lives in models.py; importing it here keeps the two
# definitions from drifting apart.
RETRIEVABLE_STATUSES = (FactStatus.ACTIVE.value, FactStatus.NEEDS_REVIEW.value)


def _status_clause(statuses: Iterable[str]) -> str:
    """A safe ``m.status IN (...)`` clause, limited to known live statuses."""

    wanted = {str(status) for status in statuses} & set(LIVE_STATUSES)
    if not wanted:
        wanted = set(RETRIEVABLE_STATUSES)
    values = [status for status in LIVE_STATUSES if status in wanted]
    return "m.status IN (" + ", ".join(f"'{value}'" for value in values) + ")"


def build_query(text: str) -> str:
    """Translate natural text into a safe FTS5 OR query.

    Every term is quoted, so FTS operators in a memory's own text can never be
    injected. Terms shorter than two characters are dropped.
    """

    terms: list[str] = []
    seen: set[str] = set()
    for match in _TERM.finditer(text or ""):
        term = match.group(0)
        lowered = term.lower()
        if len(term) < 2 or lowered in STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        terms.append(term.replace('"', '""'))
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return " OR ".join(f'"{term}"' for term in terms)


def _scope_clause(include_global: bool) -> str:
    if include_global:
        return "AND (m.scope = 'global' OR m.project_path = :project)"
    return "AND m.scope <> 'global' AND m.project_path = :project"


def fts_candidates(
    store: MemoryStoreV3,
    query: str,
    *,
    project_path: str | None,
    worktree_path: str,
    include_global: bool = True,
    limit: int = 30,
    statuses: Iterable[str] = RETRIEVABLE_STATUSES,
) -> list[tuple[Fact, float]]:
    """Return FTS hits in BM25 order (more negative sorts better)."""

    match = build_query(query)
    if not match:
        return []
    return _fts_rows(
        store,
        match,
        project_path=project_path,
        worktree_path=worktree_path,
        include_global=include_global,
        limit=limit,
        statuses=statuses,
    )


def subject_candidates(
    store: MemoryStoreV3,
    subject: str,
    *,
    project_path: str | None,
    worktree_path: str,
    include_global: bool = True,
    limit: int = 20,
    statuses: Iterable[str] = RETRIEVABLE_STATUSES,
) -> list[tuple[Fact, float]]:
    """FTS hits whose subject holds every term of ``subject`` (plan M27).

    The write gate and decisions compare facts under one subject key. A content
    search cut to a fixed limit can drop that subject's own duplicate when many
    unrelated facts match the text better. Matching the subject column alone, with
    every term required, keeps the same-subject facts in a small pool. Callers
    still check the normalized key.
    """

    terms: list[str] = []
    seen: set[str] = set()
    for term in subject_terms(subject):
        lowered = term.lower()
        if len(term) < 2 or lowered in STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        terms.append(term.replace('"', '""'))
        if len(terms) >= MAX_QUERY_TERMS:
            break
    if not terms:
        return []
    match = "subject : (" + " AND ".join(f'"{term}"' for term in terms) + ")"
    return _fts_rows(
        store,
        match,
        project_path=project_path,
        worktree_path=worktree_path,
        include_global=include_global,
        limit=limit,
        statuses=statuses,
    )


def _fts_rows(
    store: MemoryStoreV3,
    match: str,
    *,
    project_path: str | None,
    worktree_path: str,
    include_global: bool = True,
    limit: int = 30,
    statuses: Iterable[str] = RETRIEVABLE_STATUSES,
) -> list[tuple[Fact, float]]:
    """Run one FTS5 match under the scope, status, and checkout rules."""

    sql = f"""
        SELECT m.*, bm25(memory_fts, 3.0, 4.0, 3.0, 1.0, 1.0, 2.0) AS bm25_score
        FROM memory_fts
        JOIN memory m ON m.id = memory_fts.rowid
        WHERE memory_fts MATCH :match
          AND {_status_clause(statuses)}
          {_scope_clause(include_global)}
          AND (m.origin = 'user'
               OR EXISTS (SELECT 1 FROM repo_file rf
                          WHERE rf.memory_id = m.id
                            AND rf.project_path = :project
                            AND rf.worktree_path = :worktree))
        ORDER BY bm25_score
        LIMIT :limit
    """
    rows = store.fetchall(
        sql,
        {
            "match": match,
            "project": project_path,
            "worktree": worktree_path,
            "limit": max(1, limit),
        },
    )
    from unboundcode.memstore.store import _row_to_fact

    return [(_row_to_fact(row), float(row["bm25_score"])) for row in rows]


def recent_candidates(
    store: MemoryStoreV3,
    *,
    project_path: str | None,
    worktree_path: str = "",
    include_global: bool = True,
    limit: int = 30,
    statuses: Iterable[str] = RETRIEVABLE_STATUSES,
) -> list[tuple[Fact, float]]:
    """Fallback ordering when a query is empty or has no FTS terms."""

    scope = (
        "AND (m.scope = 'global' OR m.project_path = :project) "
        if include_global
        else "AND m.scope <> 'global' AND m.project_path = :project "
    )
    sql = f"SELECT m.* FROM memory m WHERE {_status_clause(statuses)} {scope}"
    sql += (
        "AND (m.origin = 'user' OR EXISTS (SELECT 1 FROM repo_file rf "
        "WHERE rf.memory_id = m.id AND rf.project_path = :project "
        "AND rf.worktree_path = :worktree)) "
    )
    sql += "ORDER BY m.importance DESC, m.updated_at DESC LIMIT :limit"
    rows = store.fetchall(
        sql,
        {
            "project": project_path,
            "worktree": worktree_path,
            "limit": max(1, limit),
        },
    )
    from unboundcode.memstore.store import _row_to_fact

    return [(_row_to_fact(row), 0.0) for row in rows]


def visible_candidate_ids(
    store: MemoryStoreV3,
    *,
    project_path: str | None,
    worktree_path: str = "",
    include_global: bool = True,
    statuses: Iterable[str] = RETRIEVABLE_STATUSES,
) -> set[int]:
    """Resolve ids the caller may see before the vector stage scores them."""

    scope = (
        "AND (m.scope = 'global' OR m.project_path = :project) "
        if include_global
        else "AND m.scope <> 'global' AND m.project_path = :project "
    )
    sql = f"SELECT m.id FROM memory m WHERE {_status_clause(statuses)} {scope}"
    sql += (
        "AND (m.origin = 'user' OR EXISTS (SELECT 1 FROM repo_file rf "
        "WHERE rf.memory_id = m.id AND rf.project_path = :project "
        "AND rf.worktree_path = :worktree))"
    )
    rows = store.fetchall(
        sql, {"project": project_path, "worktree": worktree_path}
    )
    return {int(row["id"]) for row in rows}


def session_candidates(
    store: MemoryStoreV3,
    *,
    session_id: str,
    project_path: str | None,
    limit: int = 3,
    since: str | None = None,
) -> list[Fact]:
    """Pending candidates created in this session, for in-session visibility (plan D11).

    The creation event stores the session id, so no new column is needed. Only
    local user rows are returned: a repo fact is already shared, and a pending
    row from another session stays invisible. ``since`` (an ISO stamp) hides
    notes created before a /clear in the same session.
    """

    if not session_id or not project_path:
        return []
    floor = (
        "AND e.created_at >= :since"
        if since
        else ""
    )
    rows = store.fetchall(
        f"""
        SELECT m.* FROM memory m
        WHERE m.status = 'pending' AND m.origin = 'user'
          AND m.scope <> 'global' AND m.project_path = :project
          AND EXISTS (SELECT 1 FROM memory_event e
                      WHERE e.memory_id = m.id AND e.session_id = :session
                        {floor})
        ORDER BY m.importance DESC, m.updated_at DESC
        LIMIT :limit
        """,
        {
            "project": project_path,
            "session": str(session_id),
            "limit": max(1, int(limit)),
            **(({"since": since}) if since else {}),
        },
    )
    from unboundcode.memstore.store import _row_to_fact

    return [_row_to_fact(row) for row in rows]


def _boost(fact: Fact, session_files: Iterable[str]) -> tuple[float, bool, bool]:
    touched = {path.replace("\\", "/") for path in session_files}
    importance_norm = fact.importance / 5.0
    recency_norm = math.exp(-age_days(fact.updated_at) / 30.0)
    stale = fact.status == "needs_review"
    file_match = bool(fact.file_path and fact.file_path in touched)
    boost = (
        (1.0 + 0.15 * importance_norm)
        * (1.0 + 0.10 * (1.0 if fact.pinned else 0.0))
        * (1.0 + 0.05 * recency_norm)
        * (1.0 - 0.20 * (1.0 if stale else 0.0))
        * (1.0 + 0.10 * (1.0 if file_match else 0.0))
    )
    return boost, stale, file_match


def _query_terms(text: str) -> set[str]:
    """Distinct searchable terms of a query (same rules as build_query)."""

    terms: set[str] = set()
    for match in _TERM.finditer(text or ""):
        term = match.group(0).lower()
        if len(term) < 2 or term in STOPWORDS:
            continue
        terms.add(term)
    return terms


def _fact_terms(fact: Fact) -> set[str]:
    """Searchable terms a fact carries: subject, predicate, content, tags."""

    text = " ".join(
        part
        for part in (fact.subject, fact.predicate or "", fact.content, " ".join(fact.tags))
        if part
    )
    return _query_terms(text)


def fuse_candidates(
    fts_candidates: Iterable[tuple[Fact, float]],
    vector_candidates: Iterable[tuple[Fact, float]] = (),
    *,
    session_files: Iterable[str] = (),
    limit: int = 20,
    query: str = "",
) -> list[SearchHit]:
    """Reciprocal-rank fusion of the FTS and vector lists.

    RRF contributes 1/(60 + rank) per list. The plan's boosts are
    multiplicative because the fused score is only about 0.016-0.033.

    ``query`` (optional) records deterministic relevance evidence on each
    hit — how many distinct query terms the fact carries, and whether its
    subject holds at least two of them — for the no-reranker relevance
    floor in rerank.apply_relevance_floor. Empty query leaves the evidence
    at its weak defaults.
    """

    merged: dict[int, dict[str, object]] = {}

    def add(items: Iterable[tuple[Fact, float]], source: str) -> None:
        for rank, (fact, _score) in enumerate(items, start=1):
            entry = merged.setdefault(
                fact.id, {"fact": fact, "rrf": 0.0, "matched": set()}
            )
            entry["rrf"] = float(entry["rrf"]) + 1.0 / (60.0 + rank)
            matched = entry["matched"]
            if isinstance(matched, set):
                matched.add(source)

    add(fts_candidates, "fts")
    add(vector_candidates, "vector")
    if not merged:
        return []

    query_terms = _query_terms(query)
    hits: list[SearchHit] = []
    for entry in merged.values():
        fact = entry["fact"]
        if not isinstance(fact, Fact):
            continue
        boost, stale, file_match = _boost(fact, session_files)
        matched = entry["matched"]
        sources = matched if isinstance(matched, set) else set()
        matched_by = "hybrid" if len(sources) > 1 else next(iter(sources), "fts")
        matched_terms = 0
        subject_match = False
        if query_terms:
            matched_terms = len(query_terms & _fact_terms(fact))
            subject_match = len(query_terms & _query_terms(fact.subject)) >= 2
        hits.append(
            SearchHit(
                fact=fact,
                score=float(entry["rrf"]) * boost,
                rank=0,
                matched_by=matched_by,
                stale=stale,
                file_match=file_match,
                matched_terms=matched_terms,
                subject_match=subject_match,
            )
        )
    hits.sort(key=lambda hit: hit.score, reverse=True)
    limited = hits[: max(1, limit)]
    for rank, hit in enumerate(limited, start=1):
        hit.rank = rank
    return limited


def score_candidates(
    candidates: Iterable[tuple[Fact, float]],
    *,
    session_files: Iterable[str] = (),
    limit: int = 20,
) -> list[SearchHit]:
    """FTS-only compatibility wrapper around the shared fusion path."""

    return fuse_candidates(candidates, session_files=session_files, limit=limit)


def recall(
    store: MemoryStoreV3,
    query: str,
    *,
    project_path: str | None,
    worktree_path: str = "",
    include_global: bool = True,
    session_files: Iterable[str] = (),
    limit: int = 20,
    candidate_limit: int = 30,
    vector_candidates: Iterable[tuple[Fact, float]] = (),
) -> list[SearchHit]:
    candidates = fts_candidates(
        store,
        query,
        project_path=project_path,
        worktree_path=worktree_path,
        include_global=include_global,
        limit=candidate_limit,
    )
    vectors = list(vector_candidates)
    if not candidates and not vectors and not build_query(query):
        # Only an empty query falls back to recency. A real query with no hits
        # must stay empty rather than returning unrelated recent facts.
        candidates = recent_candidates(
            store,
            project_path=project_path,
            worktree_path=worktree_path,
            include_global=include_global,
            limit=candidate_limit,
        )
    return fuse_candidates(
        candidates,
        vectors,
        session_files=session_files,
        limit=limit,
        query=query,
    )

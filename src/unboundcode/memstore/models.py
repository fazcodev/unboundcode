"""Typed values shared by the v3 memory engine.

The database stores these as text; the enums keep the valid set in one place so
a typo fails in Python before it reaches a CHECK constraint.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FactType(str, Enum):
    """The five kinds of durable facts the engine accepts."""

    DECISION = "decision"
    CONVENTION = "convention"
    GOTCHA = "gotcha"
    FACT = "fact"
    PREFERENCE = "preference"


class FactScope(str, Enum):
    """Where a fact is allowed to travel."""

    GLOBAL = "global"
    PROJECT = "project"
    FILE = "file"


class FactStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    NEEDS_REVIEW = "needs_review"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


class Origin(str, Enum):
    REPO = "repo"
    USER = "user"


LIVE_STATUSES = (
    FactStatus.PENDING.value,
    FactStatus.ACTIVE.value,
    FactStatus.NEEDS_REVIEW.value,
)


class MemoryError(Exception):
    """A typed failure safe to return to a tool or an HTTP route.

    ``code`` is stable and machine-readable; ``message`` never contains a
    traceback or a SQL statement.
    """

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


@dataclass(slots=True)
class SourceRef:
    """A file a fact cites, relative to the repository root."""

    path: str
    worktree_path: str = ""
    blob_hash: str | None = None
    file_size: int | None = None
    file_mtime_ns: int | None = None
    line_start: int = 0
    line_end: int = 0
    last_seen_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "worktree_path": self.worktree_path,
            "blob_hash": self.blob_hash,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "last_seen_at": self.last_seen_at,
        }


@dataclass(slots=True)
class Fact:
    """One row of the ``memory`` table."""

    id: int
    uid: str
    origin: str
    type: str
    scope: str
    subject: str
    content: str
    content_hash: str
    status: str
    importance: int = 3
    confidence: float = 0.8
    feedback_delta: float = 0.0
    pinned: bool = False
    project_path: str | None = None
    file_path: str | None = None
    predicate: str | None = None
    rationale: str | None = None
    search_terms: str | None = None
    tags: list[str] = field(default_factory=list)
    repo_path: str | None = None
    version_hash: str | None = None
    superseded_by: int | None = None
    valid_from: str = ""
    valid_to: str | None = None
    created_by: str = "agent"
    created_at: str = ""
    updated_at: str = ""
    last_used_at: str | None = None
    use_count: int = 0
    sources: list[SourceRef] = field(default_factory=list)

    @property
    def effective_confidence(self) -> float:
        """Base confidence folded with background feedback, clamped to 0..1."""

        return max(0.0, min(1.0, self.confidence + self.feedback_delta))

    @property
    def is_live(self) -> bool:
        return self.status in LIVE_STATUSES

    def to_dict(self, *, include_sources: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "uid": self.uid,
            "origin": self.origin,
            "type": self.type,
            "scope": self.scope,
            "project_path": self.project_path,
            "file_path": self.file_path,
            "subject": self.subject,
            "predicate": self.predicate,
            "content": self.content,
            "rationale": self.rationale,
            "tags": list(self.tags),
            "importance": self.importance,
            "confidence": self.confidence,
            "feedback_delta": self.feedback_delta,
            "effective_confidence": self.effective_confidence,
            "pinned": self.pinned,
            "status": self.status,
            "superseded_by": self.superseded_by,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_used_at": self.last_used_at,
            "use_count": self.use_count,
            "repo_path": self.repo_path,
        }
        if include_sources:
            data["sources"] = [source.to_dict() for source in self.sources]
        return data


@dataclass(slots=True)
class SearchHit:
    """A ranked recall result. ``score`` includes the multiplicative boosts."""

    fact: Fact
    score: float
    rank: int
    matched_by: str = "fts"
    stale: bool = False
    file_match: bool = False
    # Deterministic relevance evidence for the no-reranker floor (see
    # rerank.apply_relevance_floor). Defaults keep every existing
    # construction site valid; the floor treats unset evidence as weak.
    matched_terms: int = 0
    subject_match: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.fact.to_dict(include_sources=True),
            "score": self.score,
            "rank": self.rank,
            "matched_by": self.matched_by,
            "matched_terms": self.matched_terms,
            "subject_match": self.subject_match,
        }


@dataclass(slots=True)
class SaveResult:
    """The outcome of a write-gated save."""

    fact: Fact
    created: bool
    merged: bool = False
    superseded_uid: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact": self.fact.to_dict(include_sources=True),
            "created": self.created,
            "merged": self.merged,
            "superseded_uid": self.superseded_uid,
        }


def tags_to_json(tags: list[str]) -> str:
    return json.dumps(sorted(set(tags)), ensure_ascii=False)


def tags_from_json(value: str | None) -> list[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(item) for item in parsed]

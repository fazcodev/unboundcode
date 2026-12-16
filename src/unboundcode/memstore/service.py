"""The write-gated memory service.

Phase 0 keeps project facts in the user database. Repository fact files and
their checkout-locked writes are the next chunk (Phase 2b); the service API is
already shaped so that only this module changes when they land.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterable

from unboundcode.memstore import (
    decision,
    repo,
    repo_sync,
    rerank,
    retrieval,
    schema,
    vectors,
)
from unboundcode.memstore.models import (
    Fact,
    FactScope,
    FactStatus,
    FactType,
    MemoryError,
    SaveResult,
    SearchHit,
    SourceRef,
)
from unboundcode.memstore.secrets import scan as scan_secrets
from unboundcode.memstore.store import MemoryStoreV3
from unboundcode.memstore.util import (
    age_days,
    clamp,
    content_hash,
    file_hash,
    normalize_key,
    normalize_path,
    normalize_text,
    repo_relative,
    search_terms_for,
    utcnow_iso,
)

MAX_CONTENT_CHARS = 8_000
MAX_TAGS = 20
# Plan M27: the near-duplicate gate scores a bounded pool from the FTS and
# vector heads instead of walking every live fact in the scope.
NEIGHBOUR_POOL = 20
# Section 8.5: one decay step per N unused sessions; archive at the floor.
DECAY_STEP = 0.05
DECAY_ARCHIVE_FLOOR = -0.20

logger = logging.getLogger(__name__)


def default_recorder() -> Any | None:
    """Return the recorder for a fact write, or None when checkpoints are off.

    Inside a model tool call this is the running loop's recorder, so the write
    joins that turn's batch. Outside one (dashboard, CLI) it is the process
    recorder. Fact-file writes capture their before-image through it (plan 6.6).
    """

    try:
        from unboundcode.tools.execution import (
            active_checkpoint_recorder,
            get_tool_executor,
        )

        active = active_checkpoint_recorder()
        if active is not None:
            return active
        return get_tool_executor().checkpoint_recorder()
    except Exception as error:  # noqa: BLE001 - the write itself must still run
        logger.warning("checkpoint recorder unavailable; fact write not captured: %s", error)
        return None


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", (text or "").casefold()))


def _jaccard(left: str, right: str) -> float:
    """Token overlap in [0, 1]; the FTS-only stand-in for cosine similarity."""

    a, b = _token_set(left), _token_set(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _unchanged_by_stat(path: Path, source: SourceRef) -> bool:
    """Section 8.1: compare size and mtime first; hash only when either differs."""

    if source.file_size is None or source.file_mtime_ns is None:
        return False
    try:
        info = path.stat()
    except OSError:
        return False
    return info.st_size == source.file_size and info.st_mtime_ns == source.file_mtime_ns


class MemoryService:
    """Save, recall, confirm, supersede, and archive typed facts."""

    def __init__(
        self,
        config: Any | None = None,
        *,
        db_path: str | Path | None = None,
        project_path: str | Path | None = None,
        worktree_path: str | Path | None = None,
        store: MemoryStoreV3 | None = None,
        embedder: Any | None = None,
        read_only: bool = False,
    ):
        if config is None:
            from unboundcode.config import get_settings

            config = get_settings().memory
        self.config = config

        resolved_db = db_path or getattr(config, "db_path", None)
        if resolved_db is None:
            resolved_db = Path.home() / ".unboundcode" / "memory_v3.db"
        self.db_path = Path(resolved_db).expanduser()
        # Plan M6: the service-level guard, independent of the capability
        # profile that normally hides memory write tools.
        self.read_only = bool(read_only)
        self.store = store or MemoryStoreV3(
            self.db_path, read_only=self.read_only
        )

        base = Path(project_path or Path.cwd())
        try:
            from unboundcode.worktrees.paths import (
                canonical_checkout_root,
                canonical_project_root,
            )

            self.project_path = normalize_path(canonical_project_root(base))
            worktree = worktree_path or Path.cwd()
            self.worktree_path = normalize_path(canonical_checkout_root(worktree))
        except Exception:
            self.project_path = normalize_path(base)
            self.worktree_path = normalize_path(worktree_path or base)
        self.repo = repo_sync.RepoStore(
            self.store,
            project_path=self.project_path,
            worktree_path=self.worktree_path,
            memory_dir=getattr(config, "repo_memory_dir", repo.DEFAULT_MEMORY_DIR),
            max_file_bytes=getattr(
                config, "repo_max_file_bytes", repo.DEFAULT_MAX_FILE_BYTES
            ),
        )
        self.embedder = (
            embedder if embedder is not None else vectors.build_embedder(config)
        )
        self.vectors = vectors.VectorIndex(self.store)
        if not self.read_only:
            # Rebuilding vectors is a write; a read-only service keeps whatever
            # vectors already exist instead of failing while it opens.
            self._reconcile_embedder()
        self._reranker = rerank.build_reranker(
            str(getattr(config, "reranker", "none") or "none"),
            min_free_mb=int(getattr(config, "min_free_mb_rerank", 0) or 0),
        )
        # Decision-model plan 3.1: one client per service (the process's
        # recall and worker share it). None means every stage keeps its old
        # behavior, including when the model is set but its key is missing.
        self.decision_client = decision.build_decision_client(config)
        self._decision_reranker = (
            rerank.DecisionReranker(
                self.decision_client,
                timeout_ms=int(
                    getattr(config, "decision_rerank_timeout_ms", 400) or 400
                ),
                candidates=int(
                    getattr(config, "decision_rerank_candidates", 15) or 15
                ),
            )
            if self.decision_client is not None
            and "rerank" in decision.configured_stages(config)
            else None
        )

    def _require_writable(self) -> None:
        """Plan M6: fail before any side effect, including a repo file write."""

        if self.read_only:
            raise MemoryError("READ_ONLY", "this memory session is read-only")

    # ── Save ───────────────────────────────────────────────────────────

    def save(self, *args: Any, **kwargs: Any) -> SaveResult:
        """Save through the write gate and refresh the optional embedding."""

        result = self._save(*args, **kwargs)
        self._embed_result(result.fact)
        return result

    def _save(
        self,
        content: str,
        *,
        type: str = FactType.FACT.value,
        scope: str = FactScope.PROJECT.value,
        project_path: str | Path | None = None,
        file_path: str | Path | None = None,
        subject: str | None = None,
        predicate: str | None = None,
        rationale: str | None = None,
        tags: Iterable[str] | None = None,
        importance: int = 3,
        confidence: float = 0.8,
        sources: Iterable[str | SourceRef] | None = None,
        created_by: str = "agent",
        storage: str | None = None,
        session_id: str | None = None,
        uid: str | None = None,
        status: str = FactStatus.ACTIVE.value,
        writer: Callable[[Path, bytes], None] | None = None,
    ) -> SaveResult:
        """Validate and save one fact, merging or superseding as required."""

        self._require_writable()
        validated = self._validate(
            content=content,
            type=type,
            scope=scope,
            project_path=project_path,
            file_path=file_path,
            subject=subject,
            predicate=predicate,
            rationale=rationale,
            tags=tags,
            importance=importance,
            confidence=confidence,
            sources=sources,
            storage=storage,
            status=status,
        )
        fact_uid = uid or str(uuid.uuid4())
        digest = validated.pop("content_hash")
        sources_ref = validated.pop("sources")
        tags_value = validated.pop("tags")
        subject_value = validated["subject"]

        effective_storage = storage or getattr(self.config, "storage", "hybrid")
        if effective_storage not in (None, "user", "repo", "hybrid", "global"):
            raise MemoryError(
                "INVALID_STORAGE", f"unknown storage mode: {effective_storage!r}"
            )
        target = self._storage_target(
            validated["scope"], effective_storage, validated["status"]
        )

        # Automatic supersession needs an explicit predicate. Without one, the
        # key is only a subject, and any two unrelated facts on that subject
        # would retire each other. Pending extraction candidates never retire
        # an active fact; that happens when the candidate is promoted.
        may_supersede = bool(validated.get("predicate")) and (
            validated["status"] != FactStatus.PENDING.value
        )
        # Plan M27: one presence query per save, passed to every lookup that
        # needs it, instead of one query per repo fact in the neighbour pool.
        presence = self._repo_presence_ids()
        same_key = [
            old
            for old in (
                self.store.find_same_key(
                    scope=validated["scope"],
                    project_path=validated["project_path"],
                    subject_key=normalize_key(subject_value),
                    predicate_key=normalize_key(validated.get("predicate")),
                )
                if may_supersede
                else []
            )
            if old.origin != "repo" or old.id in presence
        ]

        # Plan 6.2 order: identical content merges first; a same-key replacement
        # supersedes; only then is a near-duplicate merged or a neighbour linked.
        merge_data: dict[str, Any] = {"content_hash": digest}
        existing = self._find_visible_duplicate(digest, presence=presence)
        related: list[tuple[Fact, float, bool]] = []
        if existing is None and not same_key:
            neighbours = self._near_neighbours(
                validated, subject_value, presence=presence
            )
            merges = [item for item in neighbours if item[2]]
            if merges:
                existing, near_score, _ = merges[0]
                merge_data.update(
                    absorbed=validated["content"],
                    similarity=round(near_score, 4),
                )
            related = [item for item in neighbours if not item[2]]
        if existing is not None:
            merged_tags = sorted({*existing.tags, *tags_value})
            merged_confidence = max(existing.confidence, float(validated["confidence"]))
            merged_importance = max(existing.importance, int(validated["importance"]))
            if existing.origin == "repo" and existing.repo_path:
                loaded = self.repo.load_fact(existing)
                merged_sources = sorted(
                    {*loaded.sources, *(source.path for source in sources_ref)}
                )
                if (
                    set(merged_tags) != set(loaded.tags)
                    or set(merged_sources) != set(loaded.sources)
                    or merged_confidence > loaded.confidence + 1e-9
                    or merged_importance > loaded.importance
                ):
                    refreshed = self.repo.update_fact(
                        existing,
                        writer=writer,
                        tags=merged_tags,
                        sources=merged_sources,
                        confidence=merged_confidence,
                        importance=merged_importance,
                    )
                    self.store.add_event(
                        refreshed.id,
                        "merged",
                        actor=created_by,
                        session_id=session_id,
                        data={**merge_data, "path": existing.repo_path},
                    )
                    return SaveResult(
                        fact=self._with_sources(refreshed),
                        created=False,
                        merged=True,
                    )
            merged = self.store.update(
                existing.id,
                tags=merged_tags,
                confidence=merged_confidence,
                importance=merged_importance,
            )
            for source in sources_ref:
                self.store.add_source(existing.id, source)
            self.store.add_event(
                existing.id,
                "merged",
                actor=created_by,
                session_id=session_id,
                data=merge_data,
            )
            return SaveResult(
                fact=self._with_sources(merged),
                created=False,
                merged=True,
            )
        if (
            target == "user"
            and any(old.origin == "repo" for old in same_key)
            and self.repo.initialized
        ):
            # A repository fact is the source of truth; its replacement must
            # be reviewable in the same file set, not a DB-only row.
            target = "repo"

        if target == "repo":
            saved = self._save_repo(
                validated,
                fact_uid=fact_uid,
                sources_ref=sources_ref,
                tags_value=tags_value,
                same_key=same_key,
                created_by=created_by,
                session_id=session_id,
                writer=writer,
            )
            self._link_related(saved.fact, related)
            return saved

        now = utcnow_iso()
        try:
            with self.store.transaction():
                fact = self.store.insert_fact(
                    uid=fact_uid,
                    origin="user",
                    content_hash=digest,
                    tags=tags_value,
                    search_terms=search_terms_for(
                        validated["content"],
                        subject_value,
                        validated.get("predicate"),
                    ),
                    valid_from=now,
                    **validated,
                )
                for source in sources_ref:
                    self.store.add_source(fact.id, source)
                self.store.add_event(
                    fact.id,
                    "created",
                    actor=created_by,
                    session_id=session_id,
                    data={"scope": fact.scope, "type": fact.type},
                )
                for old in same_key:
                    self.store.update(
                        old.id,
                        status=FactStatus.SUPERSEDED.value,
                        valid_to=now,
                        superseded_by=fact.id,
                        confidence=clamp(old.confidence - 0.20, 0.0, 1.0),
                    )
                    self.store.add_link(fact.id, old.id, "supersedes")
                    self.store.add_event(
                        old.id,
                        "superseded",
                        actor=created_by,
                        session_id=session_id,
                        data={"superseded_by": fact.id},
                    )
                    self.vectors.delete(old.id)
        except sqlite3.IntegrityError:
            # Another process inserted the same live fact after the duplicate
            # check above. The whole transaction rolled back; return that row.
            winner = self.store.find_live_by_hash(digest, origin="user")
            if winner is None:
                raise
            merged = self.store.update(
                winner.id, tags=sorted({*winner.tags, *tags_value})
            )
            for source in sources_ref:
                self.store.add_source(merged.id, source)
            return SaveResult(
                fact=self._with_sources(merged), created=False, merged=True
            )

        self._link_related(fact, related)
        return SaveResult(
            fact=self._with_sources(fact),
            created=True,
            superseded_uid=same_key[0].uid if same_key else None,
        )

    def _storage_target(self, scope: str, storage: str | None, status: str) -> str:
        """Resolve where a new fact belongs: the repo files or the user DB."""

        if scope == FactScope.GLOBAL.value or storage in ("user", "global"):
            return "user"
        if status == FactStatus.PENDING.value:
            # Pending extraction candidates stay local until promotion.
            return "user"
        mode = storage or getattr(self.config, "storage", "hybrid")
        if mode not in ("repo", "hybrid"):
            raise MemoryError("INVALID_STORAGE", f"unknown storage mode: {mode!r}")
        if not self.repo.initialized:
            if mode == "repo":
                raise MemoryError(
                    "REPO_NOT_INITIALIZED",
                    "repo memory is not initialized; run `unboundcode memory init --repo`",
                )
            return "user"
        if mode == "repo":
            return "repo"
        problem = self.repo.ignore_problem(
            f"{self.repo.memory_dir}/{repo.FACTS_DIR}/probe.md"
        )
        return "user" if problem is not None else "repo"

    def _repo_presence_ids(self) -> set[int]:
        return {
            int(row["memory_id"])
            for row in self.store.fetchall(
                "SELECT memory_id FROM repo_file "
                "WHERE project_path = ? AND worktree_path = ?",
                (self.repo.project_path, self.repo.worktree_path),
            )
        }

    def _near_neighbours(
        self,
        validated: dict[str, Any],
        subject_value: str,
        *,
        presence: set[int] | None = None,
    ) -> list[tuple[Fact, float, bool]]:
        """Live facts with the same scope and subject and similar content (plan 6.2).

        Each item is (fact, score, merge). A vector cosine is used when both the
        candidate and the neighbour are embedded, with the vector thresholds.
        Otherwise token overlap is used, with the FTS thresholds. ``merge`` is
        True at or above the merge threshold; the rest at or above related are
        returned for ``related_to`` links.

        Plan M27: the pool is the fused FTS and vector head, so a save costs a
        bounded number of lookups and facts past the old 5,000-row cap are
        still found.
        """

        key = normalize_key(subject_value)
        text = " ".join(
            filter(
                None,
                [
                    subject_value,
                    validated.get("predicate") or "",
                    validated["content"],
                    " ".join(validated.get("tags") or []),
                ],
            )
        )
        if presence is None:
            presence = self._repo_presence_ids()
        # Global facts never match a project or file candidate and are filtered
        # out below, so excluding them keeps their hits from crowding the bounded
        # pool and hiding a real duplicate (M27).
        include_global = validated["scope"] == FactScope.GLOBAL.value
        try:
            hits = retrieval.fuse_candidates(
                retrieval.fts_candidates(
                    self.store,
                    text,
                    project_path=validated["project_path"],
                    worktree_path=self.worktree_path,
                    include_global=include_global,
                    statuses=retrieval.LIVE_STATUSES,
                    limit=NEIGHBOUR_POOL,
                ),
                self._vector_candidates(
                    text,
                    include_global=include_global,
                    limit=NEIGHBOUR_POOL,
                    statuses=retrieval.LIVE_STATUSES,
                    scope=validated["scope"],
                ),
                limit=NEIGHBOUR_POOL,
            )
            # Same-subject facts come from their own pool, so a content match
            # cut cannot hide them (M27).
            same_subject = retrieval.subject_candidates(
                self.store,
                subject_value,
                project_path=validated["project_path"],
                worktree_path=self.worktree_path,
                include_global=include_global,
                limit=NEIGHBOUR_POOL,
                statuses=retrieval.LIVE_STATUSES,
            )
        except Exception:  # noqa: BLE001 - a failed lookup only weakens the gate
            logger.info("near-duplicate lookup skipped")
            return []
        pool: list[Fact] = []
        seen_ids: set[int] = set()
        for fact in [
            *(item for item, _score in same_subject),
            *(hit.fact for hit in hits),
        ]:
            if fact.id in seen_ids:
                continue
            seen_ids.add(fact.id)
            if (
                normalize_key(fact.subject) == key
                and fact.scope == validated["scope"]
                and fact.project_path == validated["project_path"]
                and (fact.origin != "repo" or fact.id in presence)
            ):
                pool.append(fact)
        if not pool:
            return []

        query_vector: list[float] | None = None
        model = dim = None
        if self.embedder is not None:
            try:
                query_vector = self.embedder.embed(text)
                model = str(getattr(self.embedder, "model", vectors.DEFAULT_MODEL))
                dim = len(query_vector)
            except Exception:  # noqa: BLE001 - token overlap is the fallback
                query_vector = None

        merge_vector = float(getattr(self.config, "merge_threshold", 0.92))
        related_vector = float(getattr(self.config, "related_threshold", 0.75))
        merge_tokens = float(getattr(self.config, "merge_threshold_fts", 0.80))
        related_tokens = float(getattr(self.config, "related_threshold_fts", 0.50))

        scored: list[tuple[Fact, float, bool]] = []
        for fact in pool:
            stored = (
                self.vectors.vector_for(fact.id, model=model, dim=dim)
                if query_vector is not None
                else None
            )
            if stored is not None:
                score = float(vectors.dot(query_vector, stored))
                merge_at, related_at = merge_vector, related_vector
            else:
                score = _jaccard(validated["content"], fact.content)
                merge_at, related_at = merge_tokens, related_tokens
            if score >= related_at:
                scored.append((fact, score, score >= merge_at))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:5]

    def decision_neighbours(self, candidate: Any, *, k: int = 3) -> list[Fact]:
        """Live facts a decision about ``candidate`` may target (plan 4.2, M21).

        Recall hides ``pending`` facts, so a decision that used only recall would
        turn a reworded duplicate into a second pending row. The pool is the
        union of same-key facts, FTS hits, and vector KNN, under recall's
        checkout visibility rules. Exact-key facts come first; the rest follow
        fused order. At most ``k`` are returned.

        Only facts of the candidate's own scope are returned, as the write gate's
        near-duplicate check does. A project or file candidate never gets a global
        fact, so a decision cannot retire a fact that applies to every project.
        """

        subject = str(getattr(candidate, "subject", "") or "")
        predicate = str(getattr(candidate, "predicate", "") or "")
        content = str(getattr(candidate, "content", "") or "")
        scope = str(getattr(candidate, "scope", "") or FactScope.PROJECT.value)
        project_path = None if scope == FactScope.GLOBAL.value else self.project_path
        # Only a global candidate searches the global pool. Project and file
        # candidates exclude global facts, as the near-duplicate check does.
        pool_include_global = scope == FactScope.GLOBAL.value
        text = " ".join(filter(None, [subject, predicate, content]))
        limit = max(1, min(int(k), NEIGHBOUR_POOL))

        presence = self._repo_presence_ids()
        ordered: list[Fact] = []
        seen: set[int] = set()

        def add(fact: Fact | None) -> None:
            if fact is None or fact.id in seen:
                return
            if fact.scope != scope or fact.status not in retrieval.LIVE_STATUSES:
                return
            if fact.origin == "repo" and fact.id not in presence:
                return
            seen.add(fact.id)
            ordered.append(fact)

        if predicate and subject:
            try:
                for old in self.store.find_same_key(
                    scope=scope,
                    project_path=project_path,
                    subject_key=normalize_key(subject),
                    predicate_key=normalize_key(predicate),
                ):
                    add(old)
            except Exception:  # noqa: BLE001 - the fused pool still stands
                logger.info("same-key decision lookup skipped")
        try:
            for fact, _score in retrieval.subject_candidates(
                self.store,
                subject,
                project_path=project_path,
                worktree_path=self.worktree_path,
                include_global=pool_include_global,
                limit=NEIGHBOUR_POOL,
                statuses=retrieval.LIVE_STATUSES,
            ):
                add(fact)
        except Exception:  # noqa: BLE001 - the fused pool still stands
            logger.info("same-subject decision lookup skipped")
        try:
            hits = retrieval.fuse_candidates(
                retrieval.fts_candidates(
                    self.store,
                    text,
                    project_path=project_path,
                    worktree_path=self.worktree_path,
                    include_global=pool_include_global,
                    statuses=retrieval.LIVE_STATUSES,
                    limit=NEIGHBOUR_POOL,
                ),
                self._vector_candidates(
                    text,
                    include_global=pool_include_global,
                    limit=NEIGHBOUR_POOL,
                    statuses=retrieval.LIVE_STATUSES,
                    scope=scope,
                ),
                limit=NEIGHBOUR_POOL,
            )
        except Exception:  # noqa: BLE001 - missing neighbours only weaken a decision
            logger.info("decision neighbour lookup skipped")
            hits = []
        for hit in hits:
            add(hit.fact)
        return ordered[:limit]

    def _link_related(self, fact: Fact, related: list[tuple[Fact, float, bool]]) -> None:
        """Link a new fact to its related-band neighbours (plan 8.6)."""

        for other, score, _merge in related:
            if other.id != fact.id:
                self.store.add_link(
                    fact.id, other.id, "related_to", strength=clamp(score, 0.0, 1.0)
                )

    def _find_visible_duplicate(
        self, digest: str, *, presence: set[int] | None = None
    ):
        candidate = self.store.find_live_by_hash(digest)
        if candidate is not None and candidate.origin == "repo":
            if presence is None:
                presence = self._repo_presence_ids()
            if candidate.id not in presence:
                return self.store.find_live_by_hash(digest, origin="user")
        return candidate

    def _save_repo(
        self,
        validated: dict[str, Any],
        *,
        fact_uid: str,
        sources_ref: list[SourceRef],
        tags_value: list[str],
        same_key: list[Fact],
        created_by: str,
        session_id: str | None,
        writer: Callable[[Path, bytes], None] | None,
    ) -> SaveResult:
        now = utcnow_iso()
        status = validated["status"]
        if status not in (
            FactStatus.ACTIVE.value,
            FactStatus.SUPERSEDED.value,
            FactStatus.ARCHIVED.value,
        ):
            status = FactStatus.ACTIVE.value
        repo_fact = repo.RepoFact(
            uid=fact_uid,
            type=validated["type"],
            scope=validated["scope"],
            subject=validated["subject"],
            content=validated["content"],
            status=status,
            importance=validated["importance"],
            confidence=validated["confidence"],
            predicate=validated.get("predicate"),
            rationale=validated.get("rationale"),
            file_path=validated.get("file_path"),
            tags=tags_value,
            sources=[source.path for source in sources_ref],
            created_by=validated.get("created_by", "agent"),
            created_at=now,
            updated_at=now,
            valid_from=now,
        )
        fact, rel = self.repo.write_fact(repo_fact, writer=writer)
        self.store.add_event(
            fact.id,
            "created",
            actor=created_by,
            session_id=session_id,
            data={"scope": fact.scope, "type": fact.type, "path": rel},
        )
        for old in same_key:
            _retired, fact = self._supersede_repo_old(
                old,
                fact,
                now=now,
                created_by=created_by,
                session_id=session_id,
                writer=writer,
            )
        return SaveResult(
            fact=self._with_sources(fact),
            created=True,
            superseded_uid=same_key[0].uid if same_key else None,
        )

    def _supersede_repo_old(
        self,
        old: Fact,
        new: Fact,
        *,
        now: str,
        created_by: str,
        session_id: str | None,
        writer: Callable[[Path, bytes], None] | None,
        action: str = "SUPERSEDE",
        carry_sources: bool = True,
    ) -> tuple[Fact, Fact]:
        """Retire one replaced fact. An UPDATE keeps the target's sources (M23).

        Returns ``(retired, replacement)``. Rewriting a repo file changes its
        version hash, so ``repo.update_fact`` re-indexes it under a new row;
        callers must continue with the returned replacement, not the old row.
        ``carry_sources`` is False when the caller already applied every
        target's evidence in one rewrite, so no interim row is created.
        """

        if old.origin == "repo" and old.repo_path and (self.repo.root / old.repo_path).exists():
            updated_old = self.repo.update_fact(
                old,
                writer=writer,
                status=FactStatus.SUPERSEDED.value,
                valid_to=now,
            )
        else:
            updated_old = self.store.update(
                old.id,
                status=FactStatus.SUPERSEDED.value,
                valid_to=now,
                confidence=clamp(old.confidence - 0.20, 0.0, 1.0),
            )
        if carry_sources and action == "UPDATE":
            # Plan M23: UPDATE refines its target, so the replacement inherits
            # the target's evidence and history records "updated", not
            # "superseded", which keeps the two actions distinguishable.
            carried = self.store.sources(updated_old.id)
            if carried and new.origin == "repo" and new.repo_path:
                # Read the current file: an earlier target's carry may already
                # have moved the replacement to a newer row.
                loaded = self.repo.load_fact(new)
                merged = sorted(
                    {
                        *loaded.sources,
                        *(source.path for source in self.store.sources(new.id)),
                        *(source.path for source in carried),
                    }
                )
                if set(merged) != set(loaded.sources):
                    new = self.repo.update_fact(
                        new, writer=writer, sources=merged
                    )
            elif carried:
                for source in carried:
                    self.store.add_source(new.id, source)
        updated_old = self.store.update(updated_old.id, superseded_by=new.id)
        self.store.add_link(new.id, updated_old.id, "supersedes")
        self.store.add_event(
            updated_old.id,
            "updated" if action == "UPDATE" else "superseded",
            actor=created_by,
            session_id=session_id,
            data={"updated_by" if action == "UPDATE" else "superseded_by": new.id},
        )
        self.vectors.delete(updated_old.id)
        return updated_old, new

    def _apply_replacements(
        self,
        fact: Fact,
        new: Fact,
        *,
        now: str,
        created_by: str,
        session_id: str | None,
        writer: Callable[[Path, bytes], None] | None,
    ) -> tuple[list[Fact], Fact]:
        """Retire the facts an approved candidate replaces (plan 6.2, M25).

        One helper serves every activation path: an in-place confirmation and
        both repo promotions. It applies the links the extractor proposed, then
        the same-key replacement that a pending save deliberately skips. The
        replacement is returned because carrying sources can re-index it.
        """

        actions: dict[int, str] = {}
        for row in self.store.fetchall(
            "SELECT target_id FROM memory_link "
            "WHERE source_id = ? AND rel = 'supersedes'",
            (fact.id,),
        ):
            actions[int(row["target_id"])] = "SUPERSEDE"
        # Only a decision names a pending row. A same-key pending sibling was
        # never reviewed, so confirming one must not retire it (M21, M25).
        linked = set(actions)
        # The proposal event carries the decision, so UPDATE keeps its meaning.
        for row in self.store.fetchall(
            "SELECT data FROM memory_event "
            "WHERE memory_id = ? AND event = 'proposed' ORDER BY id",
            (fact.id,),
        ):
            try:
                data = json.loads(row["data"] or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if data.get("applied") is False:
                # M24 records a proposal on a merged or active fact as an event
                # only; it must not override a real proposal to the same target.
                continue
            target = data.get("target_id")
            try:
                target_id = int(target)
            except (TypeError, ValueError):
                continue
            if target_id not in actions:
                continue
            action = str(data.get("action") or "SUPERSEDE").upper()
            if action in ("UPDATE", "SUPERSEDE"):
                actions[target_id] = action
        if fact.predicate:
            for old in self.store.find_same_key(
                scope=fact.scope,
                project_path=fact.project_path,
                subject_key=normalize_key(fact.subject),
                predicate_key=normalize_key(fact.predicate),
            ):
                actions.setdefault(old.id, "SUPERSEDE")

        presence = self._repo_presence_ids()
        targets: list[tuple[Fact, str]] = []
        for target_id, action in actions.items():
            old = self.store.get(target_id)
            if old is None or old.id in (fact.id, new.id):
                continue
            # A pending neighbour is a valid target only when a decision named it (M21).
            # A pending row is always user-origin, so retiring it never touches a repo file.
            if old.status == FactStatus.PENDING.value and old.id not in linked:
                continue
            if old.status not in (
                FactStatus.PENDING.value,
                FactStatus.ACTIVE.value,
                FactStatus.NEEDS_REVIEW.value,
            ):
                continue
            # A replacement stays in its own scope, so a stored link cannot
            # retire a global fact from a project candidate (M21).
            if old.scope != fact.scope:
                continue
            if old.origin == "repo" and old.id not in presence:
                continue
            targets.append((old, action))

        # Collect every UPDATE target's evidence first and rewrite the
        # replacement once. A per-target rewrite would leave links and
        # superseded_by pointers on an interim row that the next rewrite prunes.
        carried: list[SourceRef] = []
        for old, action in targets:
            if action == "UPDATE":
                carried.extend(self.store.sources(old.id))
        if carried:
            if new.origin == "repo" and new.repo_path:
                loaded = self.repo.load_fact(new)
                merged = sorted(
                    {
                        *loaded.sources,
                        *(source.path for source in self.store.sources(new.id)),
                        *(source.path for source in carried),
                    }
                )
                if set(merged) != set(loaded.sources):
                    new = self.repo.update_fact(
                        new, writer=writer, sources=merged
                    )
            else:
                for source in carried:
                    self.store.add_source(new.id, source)

        retired: list[Fact] = []
        for old, action in targets:
            retired_old, new = self._supersede_repo_old(
                old,
                new,
                now=now,
                created_by=created_by,
                session_id=session_id,
                writer=writer,
                action=action,
                carry_sources=False,
            )
            retired.append(retired_old)
        return retired, new

    @asynccontextmanager
    async def checkout_write(
        self,
        *,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
        purpose: str = "memory write",
    ) -> AsyncIterator[tuple[Callable[[Path, bytes], None], Callable[[Path], None]]]:
        """Yield a (writer, deleter) pair; the checkout lock is taken at the first file write.

        Every fact-file change goes through the pair: the recorder captures the
        before-image, then the file changes (plan 6.6). Writes that touch no
        file never take the lock. ``own_batch`` opens a checkpoint batch for
        writes outside a model turn, such as the dashboard and CLI, so the
        change is restorable like any other edit.
        """

        from unboundcode.config import get_settings
        from unboundcode.worktrees.lock import CheckoutLock

        settings = get_settings()
        policy = {
            "allowed_roots": [self.repo.worktree_path],
            "denied_globs": [],
            "max_file_bytes": self.repo.max_file_bytes,
        }
        lock = CheckoutLock(
            self.repo.worktree_path,
            timeout=(
                lock_timeout
                if lock_timeout is not None
                else settings.worktree.lock_timeout_seconds
            ),
            lock_dir=lock_dir or (Path(settings.config_dir) / "locks"),
            purpose=purpose,
        )
        loop = asyncio.get_running_loop()
        held = False
        opened_batch = False

        def ensure_held() -> None:
            # Runs in the thread that performs the write. The lock is an async
            # object owned by this loop, so the thread schedules its acquire
            # here and waits. Index-only saves never reach this, so they never
            # wait on the checkout lock (plan 6.6).
            nonlocal held, opened_batch
            if held:
                return
            asyncio.run_coroutine_threadsafe(lock.acquire(), loop).result()
            held = True
            if recorder is not None and own_batch and not getattr(recorder, "batch_id", None):
                recorder.begin_batch()
                opened_batch = True

        def capture(path: Path) -> None:
            ensure_held()
            if recorder is not None:
                recorder.capture_path(
                    str(path),
                    cwd=self.repo.worktree_path,
                    policy=policy,
                    source="memory",
                )

        def writer(path: Path, data: bytes) -> None:
            capture(path)
            repo.atomic_write(path, data)

        def deleter(path: Path) -> None:
            capture(path)
            repo.delete_file(path)

        try:
            yield writer, deleter
        finally:
            try:
                if opened_batch:
                    # Close the batch even on failure so captured before-images
                    # are recorded and the next batch can open.
                    await asyncio.to_thread(recorder.end_batch)
            finally:
                if held:
                    await lock.release()

    async def save_locked(
        self,
        *args: Any,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
        purpose: str = "memory save",
        **kwargs: Any,
    ) -> SaveResult:
        """Save under the checkout lock; the recorder captures any file write."""

        self._require_writable()
        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose=purpose,
        ) as (writer, _deleter):
            return await asyncio.to_thread(self.save, *args, writer=writer, **kwargs)

    async def confirm_locked(
        self,
        identifier: int | str,
        *,
        session_id: str | None = None,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
    ) -> Fact:
        self._require_writable()
        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose="memory confirm",
        ) as (writer, _deleter):
            return await asyncio.to_thread(
                self.confirm, identifier, session_id=session_id, writer=writer
            )

    async def supersede_locked(
        self,
        identifier: int | str,
        content: str,
        *,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> SaveResult:
        self._require_writable()
        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose="memory supersede",
        ) as (writer, _deleter):
            return await asyncio.to_thread(
                self.supersede, identifier, content, writer=writer, **kwargs
            )

    async def forget_locked(
        self,
        identifier: int | str,
        *,
        hard: bool = False,
        allow_hard_delete: bool = False,
        allow_global: bool = False,
        session_id: str | None = None,
        actor: str = "user",
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        self._require_writable()
        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose="memory forget",
        ) as (writer, deleter):
            return await asyncio.to_thread(
                self.forget,
                identifier,
                hard=hard,
                allow_hard_delete=allow_hard_delete,
                allow_global=allow_global,
                session_id=session_id,
                actor=actor,
                writer=writer,
                deleter=deleter,
            )

    def _validate(
        self,
        *,
        content: str,
        type: str,
        scope: str,
        project_path: str | Path | None,
        file_path: str | Path | None,
        subject: str | None,
        predicate: str | None,
        rationale: str | None,
        tags: Iterable[str] | None,
        importance: int,
        confidence: float,
        sources: Iterable[str | SourceRef] | None,
        storage: str | None,
        status: str,
    ) -> dict[str, Any]:
        try:
            fact_type = FactType(type)
        except ValueError as exc:
            raise MemoryError("INVALID_TYPE", f"unknown fact type: {type!r}") from exc
        try:
            fact_scope = FactScope(scope)
        except ValueError as exc:
            raise MemoryError("INVALID_SCOPE", f"unknown scope: {scope!r}") from exc
        try:
            fact_status = FactStatus(status)
        except ValueError as exc:
            raise MemoryError("INVALID_STATUS", f"unknown status: {status!r}") from exc

        text = (content or "").strip()
        if not text:
            raise MemoryError("INVALID_CONTENT", "memory content cannot be empty")
        if len(text) > MAX_CONTENT_CHARS:
            raise MemoryError(
                "CONTENT_TOO_LARGE",
                f"memory content exceeds {MAX_CONTENT_CHARS} characters",
            )
        if storage not in (None, "user", "repo", "hybrid", "global"):
            raise MemoryError("INVALID_STORAGE", f"unknown storage mode: {storage!r}")

        resolved_project: str | None = None
        resolved_file: str | None = None
        if fact_scope is FactScope.GLOBAL:
            if project_path is not None or file_path is not None:
                raise MemoryError(
                    "INVALID_SCOPE",
                    "a global fact cannot carry a project or file path",
                )
        else:
            project = project_path or self.project_path
            if not project:
                raise MemoryError(
                    "INVALID_SCOPE",
                    f"scope={fact_scope.value} requires a project path",
                )
            resolved_project = normalize_path(project)
            if fact_scope is FactScope.FILE:
                if file_path is None:
                    raise MemoryError(
                        "INVALID_SCOPE", "scope=file requires a file path"
                    )
                resolved_file = self._relative_file(file_path, resolved_project)
                if not resolved_file:
                    raise MemoryError(
                        "INVALID_SOURCE",
                        f"file path is outside the project: {file_path!r}",
                    )

        tags_value = self._clean_tags(tags)
        subject_value = self._subject(subject, tags_value, text)
        predicate_value = (predicate or "").strip() or None

        findings = scan_secrets(" ".join(filter(None, [text, rationale or "", subject_value])))
        if findings:
            raise MemoryError(
                "SECRET_DETECTED",
                "memory content looks like it contains a secret; it was not saved",
            )

        source_refs = self._sources(sources, fact_scope, resolved_project)

        digest = content_hash(
            scope=fact_scope.value,
            project_path=resolved_project,
            file_path=resolved_file,
            type=fact_type.value,
            subject=subject_value,
            predicate=predicate_value,
            content=text,
        )

        return {
            "type": fact_type.value,
            "scope": fact_scope.value,
            "project_path": resolved_project,
            "file_path": resolved_file,
            "subject": subject_value,
            "predicate": predicate_value,
            "content": normalize_text(text),
            "rationale": (rationale or "").strip() or None,
            "tags": tags_value,
            "importance": int(clamp(int(importance), 1, 5)),
            "confidence": float(clamp(float(confidence), 0.0, 1.0)),
            "status": fact_status.value,
            "created_by": "user" if storage == "user" else "agent",
            "content_hash": digest,
            "sources": source_refs,
        }

    def _clean_tags(self, tags: Iterable[str] | None) -> list[str]:
        cleaned: list[str] = []
        for tag in tags or []:
            value = str(tag).strip().lower()
            if value and value not in cleaned:
                cleaned.append(value[:64])
        return cleaned[:MAX_TAGS]

    @staticmethod
    def _subject(subject: str | None, tags: list[str], content: str) -> str:
        if subject and subject.strip():
            return subject.strip()[:160]
        if tags:
            return tags[0][:160]
        words = [
            word.strip(".,;:!?()[]{}\"'")
            for word in content.split()
            if len(word.strip(".,;:!?()[]{}\"'")) > 2
        ]
        return (" ".join(words[:5]) or "note")[:160]

    def _relative_file(self, file_path: str | Path, project: str) -> str | None:
        raw = str(file_path).replace("\\", "/")
        if os.path.isabs(raw) or (len(raw) > 1 and raw[1] == ":"):
            try:
                relative = os.path.relpath(raw, project).replace("\\", "/")
            except ValueError:
                return None
            if relative.startswith("../") or relative == "..":
                return None
            raw = relative
        try:
            return repo_relative(raw)
        except ValueError:
            return None

    def _sources(
        self,
        sources: Iterable[str | SourceRef] | None,
        scope: FactScope,
        project: str | None,
    ) -> list[SourceRef]:
        if not sources:
            return []
        if scope is FactScope.GLOBAL:
            raise MemoryError(
                "INVALID_SOURCE", "global facts never get source rows"
            )
        refs: list[SourceRef] = []
        seen: set[str] = set()
        for source in sources:
            if isinstance(source, SourceRef):
                path = source.path
                worktree = source.worktree_path or self.worktree_path
            else:
                path = str(source)
                worktree = self.worktree_path
            try:
                relative = repo_relative(path)
            except ValueError as exc:
                raise MemoryError(
                    "INVALID_SOURCE", f"source is not repository-relative: {path!r}"
                ) from exc
            if relative in seen:
                continue
            seen.add(relative)
            ref = SourceRef(path=relative, worktree_path=worktree)
            absolute = Path(worktree) / relative
            try:
                stat = absolute.stat()
                ref.file_size = stat.st_size
                ref.file_mtime_ns = stat.st_mtime_ns
                ref.blob_hash = file_hash(absolute)
                ref.last_seen_at = utcnow_iso()
            except OSError:
                pass
            refs.append(ref)
        return refs

    # ── Read ───────────────────────────────────────────────────────────

    def get(self, identifier: int | str, *, include_sources: bool = True) -> Fact:
        fact = (
            self.store.get(identifier)
            if isinstance(identifier, int)
            else self.store.get_by_uid(str(identifier), self.project_path)
        )
        if fact is None:
            raise MemoryError("NOT_FOUND", f"memory not found: {identifier}")
        return self._with_sources(fact) if include_sources else fact

    def get_fact(self, identifier: int | str) -> Fact:
        """Dashboard-contract alias for :meth:`get`."""

        return self.get(identifier)

    def get_many(self, identifiers: Iterable[int | str]) -> list[Fact]:
        return [self.get(identifier) for identifier in list(identifiers)[:5]]

    def uids_for(self, identifiers: Iterable[int]) -> dict[int, str]:
        """Resolve numeric memory ids to uids in one query.

        The dashboard detail response embeds both ends of every link; a lookup
        per end would be an N+1 and can blow the detail latency target.
        """

        values = sorted({int(value) for value in identifiers if value})
        if not values:
            return {}
        placeholders = ", ".join("?" for _ in values)
        rows = self.store.fetchall(
            f"SELECT id, uid FROM memory WHERE id IN ({placeholders})",
            tuple(values),
        )
        return {int(row["id"]): str(row["uid"]) for row in rows}

    def links(self, identifier: int | str) -> list[dict[str, Any]]:
        fact = self.get(identifier, include_sources=False)
        rows = self.store.fetchall(
            "SELECT source_id, target_id, rel, strength FROM memory_link "
            "WHERE source_id = ? OR target_id = ?",
            (fact.id, fact.id),
        )
        return [dict(row) for row in rows]

    def events(self, identifier: int | str, *, limit: int = 20) -> list[dict[str, Any]]:
        fact = self.get(identifier, include_sources=False)
        return self.store.events(fact.id, limit=limit)

    def list_facts(
        self,
        *,
        project_path: str | Path | None = None,
        scope: str | None = None,
        scopes: tuple[str, ...] | None = None,
        status: str | None = None,
        type: str | None = None,
        query: str | None = None,
        limit: int = 50,
        offset: int = 0,
        before_updated_at: str | None = None,
        before_id: int | None = None,
        before_uid: str | None = None,
        worktree_path: str | Path | None = None,
        include_global: bool | None = None,
        with_sources: bool = False,
    ) -> list[Fact]:
        project = normalize_path(project_path) if project_path else self.project_path
        if include_global is None:
            include_global = bool(getattr(self.config, "include_global", True))
        facts = self.store.list_facts(
            project_path=project,
            scope=scope,
            scopes=scopes,
            status=status,
            type=type,
            query=query,
            limit=min(max(1, limit), 200),
            offset=offset,
            before_updated_at=before_updated_at,
            before_id=before_id,
            before_uid=before_uid,
            worktree_path=(
                normalize_path(worktree_path) if worktree_path is not None else None
            ),
            include_global=include_global,
        )
        if with_sources and facts:
            # The dashboard only needs source_count/presence on this page; load
            # all sources in one query instead of one query per row (plan 4.4).
            sources = self.store.sources_for([fact.id for fact in facts])
            for fact in facts:
                fact.sources = sources.get(fact.id, [])
        return facts

    def list_facts_scored(
        self,
        *,
        match: str,
        project_path: str | Path | None = None,
        scope: str | None = None,
        scopes: tuple[str, ...] | None = None,
        status: str | None = None,
        type: str | None = None,
        limit: int = 50,
        before_score: float | None = None,
        before_updated_at: str | None = None,
        before_uid: str | None = None,
        worktree_path: str | Path | None = None,
        include_global: bool | None = None,
        with_sources: bool = False,
    ) -> list[tuple[Fact, float]]:
        """Score-ordered fact search for the dashboard (plan 4.4).

        Same filters as :meth:`list_facts`; the caller supplies the FTS5
        MATCH string (built with ``retrieval.build_query``) and receives
        ``(fact, score)`` pairs in ``(score DESC, updated_at DESC, uid DESC)``
        order so the route cursor can carry the score.
        """

        project = normalize_path(project_path) if project_path else self.project_path
        if include_global is None:
            include_global = bool(getattr(self.config, "include_global", True))
        pairs = self.store.list_facts_scored(
            match=match,
            project_path=project,
            scope=scope,
            scopes=scopes,
            status=status,
            type=type,
            limit=min(max(1, limit), 200),
            before_score=before_score,
            before_updated_at=before_updated_at,
            before_uid=before_uid,
            worktree_path=(
                normalize_path(worktree_path) if worktree_path is not None else None
            ),
            include_global=include_global,
        )
        if with_sources and pairs:
            sources = self.store.sources_for([fact.id for fact, _ in pairs])
            for fact, _score in pairs:
                fact.sources = sources.get(fact.id, [])
        return pairs

    def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        include_global: bool | None = None,
        session_files: Iterable[str] = (),
        context: str = "",
        rerank_query: str | None = None,
    ) -> list[SearchHit]:
        """Recall fused and optionally reranked hits.

        ``context`` is the previous user messages and ``rerank_query`` is the
        current message alone, kept separate from the fused search text so a
        decision reranker can weigh the new topic more heavily (plan 6.2).
        Neither changes FTS or vector input, and the ONNX reranker keeps
        scoring the fused query as before (plan R1).
        """
        if include_global is None:
            include_global = bool(getattr(self.config, "include_global", True))
        capped = min(
            max(1, limit or getattr(self.config, "max_search_results", 20)),
            int(getattr(self.config, "max_search_results", 20)),
        )
        hits = retrieval.recall(
            self.store,
            query,
            project_path=self.project_path,
            worktree_path=self.worktree_path,
            include_global=include_global,
            session_files=session_files,
            limit=capped,
            vector_candidates=self._vector_candidates(
                query, include_global=include_global, limit=30
            ),
        )
        # C4: do not load repo facts into a session for an untrusted folder.
        if not self.repo_memory_trusted():
            hits = [hit for hit in hits if getattr(hit.fact, "origin", "user") != "repo"]
        return rerank.rerank_with_fallback(
            self._decision_reranker,
            self._reranker,
            query,
            context,
            hits,
            rerank_query=rerank_query,
        )

    def _with_sources(self, fact: Fact) -> Fact:
        fact.sources = self.store.sources(fact.id)
        return fact

    # ── Embeddings ─────────────────────────────────────────────────────

    def embed_fact(self, identifier: int | str) -> bool:
        """Embed one live fact, including a pending candidate, or drop its vector.

        Plan M21: a pending fact needs a vector so the write gate compares two
        pending candidates with the vector thresholds. Recall filters by status,
        so the stored vector never makes a pending fact retrievable.
        """

        fact = self.get(identifier, include_sources=False)
        if fact.status not in (
            FactStatus.PENDING.value,
            FactStatus.ACTIVE.value,
            FactStatus.NEEDS_REVIEW.value,
        ):
            return self.vectors.delete(fact.id)
        if self.embedder is None:
            return False
        self._reconcile_embedder()
        model = str(getattr(self.embedder, "model", vectors.DEFAULT_MODEL))
        dim = int(getattr(self.embedder, "dim", vectors.DEFAULT_DIM))
        text = " ".join(
            filter(
                None,
                [
                    fact.subject,
                    fact.predicate or "",
                    fact.content,
                    " ".join(fact.tags),
                ],
            )
        )
        self.vectors.upsert(
            fact.id,
            self.embedder.embed(text),
            model=model,
            dim=dim,
        )
        return True

    def embed_missing(self, *, limit: int = 100) -> int:
        """Backfill vectors for live facts, pending candidates included, that lack one."""

        model = str(getattr(self.embedder, "model", vectors.DEFAULT_MODEL))
        dim = int(getattr(self.embedder, "dim", vectors.DEFAULT_DIM))
        rows = self.store.fetchall(
            """
            SELECT m.id FROM memory m
            LEFT JOIN memory_embedding e
              ON e.memory_id = m.id AND e.model = ? AND e.dim = ?
            WHERE m.status IN ('pending','active','needs_review')
              AND e.memory_id IS NULL
            ORDER BY m.importance DESC, m.id DESC
            LIMIT ?
            """,
            (model, dim, max(1, min(int(limit), 1000))),
        )
        embedded = 0
        for row in rows:
            try:
                if self.embed_fact(int(row["id"])):
                    embedded += 1
            except Exception as error:  # noqa: BLE001 - optional stage
                logger.info("embedding skipped for %s: %s", row["id"], error)
        return embedded

    def _reconcile_embedder(self) -> None:
        """Drop vectors written by another embedder so the active one can refill.

        Vectors from different models are not comparable, and ``VectorIndex``
        refuses to mix them. Fact text is untouched; only vector rows are
        rebuilt by ``embed_missing``. A degraded install never reaches this
        point, because a failed load means no embedder, not a different one.
        """

        if self.embedder is None:
            # FTS-only mode: keep existing vectors so a later return to the
            # model does not have to re-embed the whole corpus.
            return
        model = str(getattr(self.embedder, "model", vectors.DEFAULT_MODEL))
        dim = int(getattr(self.embedder, "dim", vectors.DEFAULT_DIM))
        stored_model = self.store.meta_get("embed_model", "") or ""
        try:
            stored_dim = int(self.store.meta_get("embed_dim", "0") or "0")
        except ValueError:
            stored_dim = 0
        if stored_model == model and stored_dim == dim:
            return
        logger.info(
            "embedder changed from %s/%s to %s/%s; rebuilding memory vectors",
            stored_model or "none",
            stored_dim,
            model,
            dim,
        )
        with self.store.transaction():
            self.store.execute("DELETE FROM memory_embedding")
            self.store.meta_set("embed_model", model)
            self.store.meta_set("embed_dim", str(dim))
            self.store.bump_embed_epoch()
        self.vectors.invalidate()

    def _embed_result(self, fact: Fact) -> None:
        try:
            self.embed_fact(fact.id)
        except Exception as error:  # noqa: BLE001 - saving must not depend on vectors
            logger.info("embedding failed for %s: %s", fact.id, error)

    def _vector_candidates(
        self,
        query: str,
        *,
        include_global: bool,
        limit: int = 30,
        statuses: Iterable[str] = retrieval.RETRIEVABLE_STATUSES,
        scope: str | None = None,
    ) -> list[tuple[Fact, float]]:
        """Vector KNN over facts visible to this checkout (plan 6.3)."""

        if not query.strip() or self.embedder is None:
            return []
        global_only = scope == FactScope.GLOBAL.value
        if global_only:
            # ``project_path IS NULL`` is what limits the visibility query to
            # global facts; mixing in the current project here let a global
            # candidate target a project fact (M21).
            include_global = True
        project_path = None if global_only else self.project_path
        model = str(getattr(self.embedder, "model", vectors.DEFAULT_MODEL))
        dim = int(getattr(self.embedder, "dim", vectors.DEFAULT_DIM))
        if not self.vectors.has_embeddings(model=model, dim=dim):
            return []
        allowed = retrieval.visible_candidate_ids(
            self.store,
            project_path=project_path,
            worktree_path=self.worktree_path,
            include_global=include_global,
            statuses=statuses,
        )
        if not allowed:
            return []
        embed_query = getattr(self.embedder, "embed_query", self.embedder.embed)
        try:
            rows = self.vectors.knn(
                embed_query(query),
                model=model,
                dim=dim,
                allowed=allowed,
                limit=limit,
                min_score=float(
                    getattr(self.config, "related_threshold", 0.75)
                ),
            )
        except Exception as error:  # noqa: BLE001 - FTS remains the fallback
            logger.info("vector search skipped: %s", error)
            return []
        hits: list[tuple[Fact, float]] = []
        for memory_id, score in rows:
            fact = self.store.get(memory_id)
            if fact is not None:
                hits.append((fact, score))
        return hits

    # ── Feedback and lifecycle ─────────────────────────────────────────

    def _promote_pending(
        self,
        fact: Fact,
        *,
        confidence: float,
        session_id: str | None,
        writer: Callable[[Path, bytes], None] | None,
    ) -> Fact | None:
        """Write one approved candidate into its repo file.

        The pending row stays in the index as superseded history, matching the
        bulk promotion path. Returning ``None`` means the fact is not a
        repo-eligible pending candidate and the caller should activate it in
        place.
        """

        if (
            fact.status != FactStatus.PENDING.value
            or fact.origin != "user"
            or fact.scope not in (FactScope.PROJECT.value, FactScope.FILE.value)
            or not self.repo.initialized
            or self._storage_target(fact.scope, None, FactStatus.ACTIVE.value)
            != "repo"
        ):
            return None
        now = utcnow_iso()
        repo_fact = repo.RepoFact(
            uid=fact.uid,
            type=fact.type,
            scope=fact.scope,
            subject=fact.subject,
            content=fact.content,
            status=FactStatus.ACTIVE.value,
            importance=fact.importance,
            confidence=confidence,
            predicate=fact.predicate,
            rationale=fact.rationale,
            file_path=fact.file_path,
            tags=fact.tags,
            sources=[source.path for source in self.store.sources(fact.id)],
            created_by=fact.created_by,
            created_at=fact.created_at,
            updated_at=now,
            valid_from=now,
        )
        new, _rel = self.repo.write_fact(repo_fact, writer=writer)
        self.store.update(
            fact.id,
            status=FactStatus.SUPERSEDED.value,
            valid_to=now,
            superseded_by=new.id,
        )
        self.store.add_link(new.id, fact.id, "supersedes")
        # Plan M25: proposed and same-key replacements take effect on approval.
        _retired, new = self._apply_replacements(
            fact,
            new,
            now=now,
            created_by="system",
            session_id=session_id,
            writer=writer,
        )
        self.store.add_event(
            new.id,
            "promoted",
            actor="system",
            data={"from": fact.id},
        )
        self.store.add_event(
            new.id,
            "confirmed",
            actor="user",
            session_id=session_id,
            data={"confidence": confidence},
        )
        self.vectors.delete(fact.id)
        self._embed_result(new)
        return new

    def confirm(
        self,
        identifier: int | str,
        *,
        session_id: str | None = None,
        writer: Callable[[Path, bytes], None] | None = None,
    ) -> Fact:
        self._require_writable()
        fact = self.get(identifier)
        if fact.status in (FactStatus.SUPERSEDED.value, FactStatus.ARCHIVED.value):
            raise MemoryError(
                "NOT_CONFIRMABLE", f"cannot confirm a {fact.status} memory"
            )
        refreshed = self._sources(
            [source.path for source in fact.sources],
            FactScope(fact.scope),
            fact.project_path,
        )
        # Section 8.5: an explicit confirmation adds +0.10 to the delta, then the
        # delta is folded into the base confidence and reset.
        folded_delta = clamp(fact.feedback_delta + 0.10, -1.0, 1.0)
        confidence = clamp(fact.confidence + folded_delta, 0.0, 1.0)
        promoted = self._promote_pending(
            fact,
            confidence=confidence,
            session_id=session_id,
            writer=writer,
        )
        if promoted is not None:
            return self._with_sources(promoted)
        updated = self.store.update(
            fact.id,
            status=FactStatus.ACTIVE.value,
            confidence=confidence,
            feedback_delta=0.0,
        )
        if fact.origin == "repo" and fact.repo_path:
            loaded = self.repo.load_fact(fact)
            if loaded.status != FactStatus.ACTIVE.value or abs(
                loaded.confidence - confidence
            ) > 1e-9:
                # Base confidence and status are durable, so a confirmation
                # that changes them must also update the reviewable file.
                updated = self.repo.update_fact(
                    fact,
                    writer=writer,
                    status=FactStatus.ACTIVE.value,
                    confidence=confidence,
                    valid_to=None,
                )
                updated = self.store.update(updated.id, feedback_delta=0.0)
        for source in refreshed:
            self.store.add_source(updated.id, source)
        if fact.status == FactStatus.PENDING.value:
            # Plan M25: an in-place confirmation applies the same replacements
            # as a repo promotion, including the same-key one it skipped before.
            _retired, updated = self._apply_replacements(
                fact,
                updated,
                now=utcnow_iso(),
                created_by="user",
                session_id=session_id,
                writer=writer,
            )
        self.store.add_event(
            updated.id,
            "confirmed",
            actor="user",
            session_id=session_id,
            data={"confidence": confidence},
        )
        self._embed_result(updated)
        return self._with_sources(updated)

    def record_feedback(
        self,
        identifiers: int | str | Iterable[int | str],
        *,
        outcome: str,
        session_id: str | None = None,
    ) -> list[Fact]:
        """Apply the bounded feedback rules from section 8.5."""

        deltas = {"success": 0.02, "correction": -0.05, "confirm": 0.10}
        if outcome not in deltas:
            raise MemoryError(
                "INVALID_FEEDBACK",
                f"outcome must be success, correction, or confirm: {outcome!r}",
            )
        values = [identifiers] if isinstance(identifiers, (int, str)) else identifiers
        updated: list[Fact] = []
        for identifier in values:
            if outcome == "confirm":
                # confirm() can rewrite a repo file, which must hold the checkout
                # lock (plan 6.6). This synchronous path cannot take it.
                raise MemoryError(
                    "USE_CONFIRM_LOCKED",
                    "confirm changes fact files; call confirm_locked instead",
                )
            fact = self.get(identifier)
            if fact.status in (
                FactStatus.SUPERSEDED.value,
                FactStatus.ARCHIVED.value,
            ):
                continue
            delta = deltas[outcome]
            refreshed = self.store.update(
                fact.id,
                feedback_delta=clamp(fact.feedback_delta + delta, -1.0, 1.0),
            )
            self.store.add_event(
                refreshed.id,
                "feedback",
                actor="user",
                session_id=session_id,
                data={"outcome": outcome, "delta": delta},
            )
            if outcome == "correction":
                self.store.add_event(
                    refreshed.id,
                    "corrected",
                    actor="user",
                    session_id=session_id,
                    data={"feedback_delta": refreshed.feedback_delta},
                )
            updated.append(self._with_sources(refreshed))
        return updated

    def consolidate(self, *, limit: int = 200) -> dict[str, Any]:
        """Merge active user facts that share a normalized key.

        A duplicate key is the deterministic, persisted signal; vectors are an
        optional extension. Repo-origin rows are never merged here because the
        tracked file is the source of truth.
        """

        rows = self.store.fetchall(
            "SELECT * FROM memory WHERE origin = 'user' AND status = 'active' "
            "ORDER BY id LIMIT ?",
            (max(1, min(int(limit), 1000)),),
        )
        groups: dict[tuple[str, str | None, str, str], list[Fact]] = {}
        for row in rows:
            fact = self.store.get(int(row["id"]))
            if fact is None or not fact.predicate:
                # No predicate means no reliable key; never merge on subject alone.
                continue
            key = (
                fact.scope,
                fact.project_path,
                normalize_key(fact.subject),
                normalize_key(fact.predicate),
            )
            groups.setdefault(key, []).append(fact)
        merged: list[int] = []
        for facts in groups.values():
            if len(facts) < 2:
                continue
            # The newest fact survives: section 6.2 supersedes the old row with
            # the new one, so keeping the oldest would retire the newer decision.
            facts.sort(key=lambda item: (item.valid_from, item.id))
            target = facts[-1]
            tags = sorted({tag for item in facts for tag in item.tags})
            sources: dict[str, SourceRef] = {}
            for item in facts:
                for source in self.store.sources(item.id):
                    sources.setdefault(source.path, source)
            confidence = max(item.confidence for item in facts)
            updated = self.store.update(
                target.id,
                tags=tags,
                confidence=confidence,
            )
            for source in sources.values():
                self.store.add_source(updated.id, source)
            self._embed_result(updated)
            now = utcnow_iso()
            for other in facts:
                if other.id == target.id:
                    continue
                self.store.update(
                    other.id,
                    status=FactStatus.SUPERSEDED.value,
                    valid_to=now,
                    superseded_by=updated.id,
                )
                self.store.add_link(updated.id, other.id, "supersedes")
                self.store.add_event(
                    other.id,
                    "merged",
                    actor="consolidator",
                    data={"into": updated.id},
                )
                self.vectors.delete(other.id)
            merged.append(updated.id)
        return {"groups": len(merged), "merged": merged}

    def prune(
        self,
        *,
        days: int | None = None,
        hard: bool = False,
        limit: int = 500,
    ) -> dict[str, Any]:
        """Archive unused low-value facts and clean old usage rows.

        Pinned facts and anything the user authored are never auto-pruned.
        Repo facts are skipped: their file is the durable source of truth.
        """

        threshold = int(
            days
            if days is not None
            else getattr(self.config, "prune_after_days", 90)
        )
        rows = self.store.fetchall(
            "SELECT * FROM memory WHERE origin = 'user' "
            "AND status IN ('active','needs_review') ORDER BY id LIMIT ?",
            (max(1, min(int(limit), 5000)),),
        )
        archived: list[str] = []
        skipped_repo = 0
        now = utcnow_iso()
        for row in rows:
            fact = self.store.get(int(row["id"]))
            if fact is None or fact.pinned or fact.created_by == "user":
                continue
            if fact.origin == "repo":
                skipped_repo += 1
                continue
            if fact.importance > 2:
                continue
            # Section 8.4 says "unused for N days": measure the last use. Falls
            # back to creation for facts never injected. Edits do not count.
            if age_days(fact.last_used_at or fact.created_at) < threshold:
                continue
            if self.store.sources(fact.id):
                continue
            updated = self.store.update(
                fact.id,
                status=FactStatus.ARCHIVED.value,
                valid_to=now,
            )
            self.store.add_event(
                updated.id,
                "archived",
                actor="system",
                data={"reason": "prune: unused and unsourced"},
            )
            self.vectors.delete(updated.id)
            archived.append(updated.uid)

        use_cutoff = 180  # section 8.5: keep the aggregate, drop old use rows
        with self.store.transaction() as conn:
            removed_use = conn.execute(
                "DELETE FROM memory_use WHERE created_at < "
                "strftime('%Y-%m-%dT%H:%M:%fZ','now', ?)",
                (f"-{use_cutoff} days",),
            ).rowcount

        deleted: list[str] = []
        if hard and bool(getattr(self.config, "allow_hard_delete", False)):
            archive_days = int(getattr(self.config, "archive_after_days", 365))
            old = self.store.fetchall(
                "SELECT id, uid FROM memory WHERE origin = 'user' "
                "AND status = 'archived' AND updated_at < "
                "strftime('%Y-%m-%dT%H:%M:%fZ','now', ?) LIMIT ?",
                (f"-{archive_days} days", max(1, min(int(limit), 1000))),
            )
            with self.store.transaction() as conn:
                for row in old:
                    conn.execute("DELETE FROM memory WHERE id = ?", (int(row["id"]),))
                    deleted.append(str(row["uid"]))
            if deleted:
                self.vectors.invalidate()
                self.store.bump_embed_epoch()
        decay = self.decay_unused(limit=limit)
        return {
            "archived": archived,
            "deleted": deleted,
            "removed_use_rows": max(0, int(removed_use)),
            "skipped_repo": skipped_repo,
            "decayed": decay["decayed"],
            "decay_archived": decay["archived"],
        }

    def note_session(self, session_id: str) -> None:
        """Count one session start on the unused-fact clock (plan 8.5)."""

        self._require_writable()
        if session_id:
            self.store.record_session(str(session_id))

    def decay_unused(self, *, limit: int = 500) -> dict[str, list[str]]:
        """Decay facts that were never injected, and archive the ones that run out.

        Plan 8.5: a fact never retrieved is decayed by one step each time N
        sessions have started since it was created. At the archive floor a
        user-origin fact is archived; repo facts are archived only by presence
        rules, so their decay stays local. Each step is an event, so the
        schedule is exact and a repeated job does not decay twice.
        """

        window = max(1, int(getattr(self.config, "decay_after_sessions", 10)))
        rows = self.store.fetchall(
            """
            SELECT id FROM memory
            WHERE status IN ('active','needs_review')
              AND pinned = 0 AND use_count = 0 AND created_by <> 'user'
            ORDER BY id LIMIT ?
            """,
            (max(1, min(int(limit), 5000)),),
        )
        decayed: list[str] = []
        archived: list[str] = []
        now = utcnow_iso()
        for row in rows:
            fact = self.store.get(int(row["id"]))
            if fact is None:
                continue
            steps_taken = int(
                self.store.fetchone(
                    "SELECT COUNT(*) AS n FROM memory_event "
                    "WHERE memory_id = ? AND event = 'decayed'",
                    (fact.id,),
                )["n"]
            )
            steps_due = self.store.sessions_since(fact.created_at) // window
            if steps_due <= steps_taken:
                continue
            delta = clamp(fact.feedback_delta - DECAY_STEP, -1.0, 1.0)
            self.store.update(fact.id, feedback_delta=delta)
            self.store.add_event(
                fact.id,
                "decayed",
                actor="system",
                data={"step": steps_taken + 1, "feedback_delta": delta},
            )
            decayed.append(fact.uid)
            if delta <= DECAY_ARCHIVE_FLOOR and fact.origin == "user":
                self.store.update(
                    fact.id,
                    status=FactStatus.ARCHIVED.value,
                    valid_to=now,
                )
                self.store.add_event(
                    fact.id,
                    "archived",
                    actor="system",
                    data={"reason": "decayed: never retrieved"},
                )
                self.vectors.delete(fact.id)
                archived.append(fact.uid)
        return {"decayed": decayed, "archived": archived}

    def link(
        self,
        source: int | str,
        target: int | str,
        *,
        rel: str = "related_to",
        strength: float = 1.0,
    ) -> dict[str, Any]:
        """Create one typed link between two visible facts."""

        if rel not in repo.LINK_RELS:
            raise MemoryError("INVALID_LINK", f"unknown link relation: {rel!r}")
        left = self.get(source)
        right = self.get(target)
        self.store.add_link(
            left.id, right.id, rel, clamp(float(strength), 0.0, 1.0)
        )
        self.store.add_event(
            left.id,
            "linked",
            actor="agent",
            data={"target": right.uid, "rel": rel},
        )
        return {"source": left.uid, "target": right.uid, "rel": rel}

    def unlink(self, source: int | str, target: int | str, *, rel: str) -> dict[str, Any]:
        left = self.get(source)
        right = self.get(target)
        with self.store.transaction() as conn:
            removed = conn.execute(
                "DELETE FROM memory_link WHERE source_id = ? AND target_id = ? "
                "AND rel = ?",
                (left.id, right.id, rel),
            ).rowcount
        return {"removed": max(0, int(removed))}

    def related(
        self,
        identifier: int | str,
        *,
        rel: str | None = None,
        depth: int = 1,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        root = self.get(identifier)
        depth_cap = max(1, min(int(depth), 3))
        # The relation filter must apply at every hop. Filtering only the first
        # hop returned unrelated link types at depth 2 and 3.
        rel_anchor = " AND rel = ?" if rel else ""
        rel_step = " AND link.rel = ?" if rel else ""
        sql = (
            "WITH RECURSIVE walk(target_id, rel, depth) AS ("
            f" SELECT target_id, rel, 1 FROM memory_link WHERE source_id = ?{rel_anchor}"
            " UNION"
            " SELECT link.target_id, link.rel, walk.depth + 1"
            " FROM memory_link link JOIN walk ON link.source_id = walk.target_id"
            f" WHERE walk.depth < ?{rel_step})"
            " SELECT target_id, rel, depth FROM walk"
        )
        params: list[Any] = [root.id]
        if rel:
            params.append(rel)
        params.append(depth_cap)
        if rel:
            params.append(rel)
        rows = self.store.fetchall(sql, tuple(params))[: max(1, min(limit, 50))]
        linked: list[dict[str, Any]] = []
        for row in rows:
            fact = self.store.get(int(row["target_id"]))
            if fact is None:
                continue
            linked.append(
                {
                    "fact": fact,
                    "rel": row["rel"],
                    "depth": int(row["depth"]),
                }
            )
        return linked

    def digest(
        self,
        *,
        project_path: str | Path | None = None,
        limit: int = 50,
    ) -> Fact | None:
        """Build a deterministic project digest and store it as a fact."""

        project = normalize_path(project_path or self.project_path)
        facts = [
            fact
            for fact in self.store.list_facts(
                project_path=project,
                status=FactStatus.ACTIVE.value,
                limit=max(1, min(int(limit), 200)),
                include_global=False,
            )
            if fact.created_by != "digest"
        ]
        if not facts:
            return None
        subjects: dict[str, int] = {}
        for fact in facts:
            subjects[fact.subject] = subjects.get(fact.subject, 0) + 1
        top = sorted(subjects.items(), key=lambda item: (-item[1], item[0]))[:8]
        brief = "; ".join(f"{subject} ({count})" for subject, count in top)
        content = (
            f"Project digest: {len(facts)} active facts. "
            f"Top subjects: {brief}."
        )
        result = self._save(
            content,
            type=FactType.FACT.value,
            scope=FactScope.PROJECT.value,
            project_path=project,
            subject="digest",
            predicate="digest",
            importance=4,
            confidence=0.7,
            created_by="digest",
            storage="user",
            status=FactStatus.ACTIVE.value,
        )
        fact = self.store.update(result.fact.id, created_by="digest")
        self._embed_result(fact)
        return fact

    def supersede(
        self,
        identifier: int | str,
        content: str,
        *,
        reason: str = "",
        confidence: float | None = None,
        sources: Iterable[str | SourceRef] | None = None,
        session_id: str | None = None,
        writer: Callable[[Path, bytes], None] | None = None,
    ) -> SaveResult:
        old = self.get(identifier)
        if old.status in (FactStatus.SUPERSEDED.value, FactStatus.ARCHIVED.value):
            raise MemoryError(
                "NOT_SUPERSEDABLE", f"cannot supersede a {old.status} memory"
            )
        if old.origin == "repo" and old.id not in self._repo_presence_ids():
            raise MemoryError(
                "NOT_PRESENT",
                "this repository fact is not present in the current checkout",
            )
        result = self.save(
            content,
            type=old.type,
            scope=old.scope,
            project_path=old.project_path,
            file_path=old.file_path,
            subject=old.subject,
            predicate=old.predicate,
            tags=old.tags,
            importance=old.importance,
            confidence=(
                old.effective_confidence if confidence is None else confidence
            ),
            sources=(
                [source.path for source in old.sources]
                if sources is None
                else sources
            ),
            created_by="agent",
            storage="repo" if old.origin == "repo" else "user",
            session_id=session_id,
            writer=writer,
        )
        # ``save`` only auto-retires a same-key fact when the key has an
        # explicit predicate. An explicit supersede must always retire the old
        # row and write the link, or the dashboard shows two active facts and
        # the old one has no ``superseded_by`` pointer (plan 4.2/5.2).
        if result.fact.id != old.id:
            current = self.store.get(old.id)
            if current is not None and current.status not in (
                FactStatus.SUPERSEDED.value,
                FactStatus.ARCHIVED.value,
            ):
                self._supersede_repo_old(
                    current,
                    result.fact,
                    now=utcnow_iso(),
                    created_by="agent",
                    session_id=session_id,
                    writer=writer,
                )
        self.store.add_event(
            result.fact.id,
            "corrected",
            actor="agent",
            session_id=session_id,
            data={"superseded_uid": old.uid, "reason": reason[:500]},
        )
        return result

    def forget(
        self,
        identifier: int | str,
        *,
        hard: bool = False,
        allow_hard_delete: bool = False,
        allow_global: bool = False,
        session_id: str | None = None,
        actor: str = "user",
        writer: Callable[[Path, bytes], None] | None = None,
        deleter: Callable[[Path], None] | None = None,
    ) -> dict[str, Any]:
        fact = self.get(identifier)
        if hard:
            if not allow_hard_delete or not bool(
                getattr(self.config, "allow_hard_delete", False)
            ):
                raise MemoryError(
                    "MEMORY_DELETE_FORBIDDEN",
                    "hard delete requires MEMORY_DELETE and memory.allow_hard_delete=true",
                )
            # UID lookup can return a fact from any project. Global facts have
            # no owner, so they need the explicit allow_global lever; a fact
            # owned by another project is always refused.
            owning_project = (
                normalize_path(fact.project_path) if fact.project_path else None
            )
            current_project = normalize_path(self.project_path)
            if owning_project is None:
                if not allow_global:
                    raise MemoryError(
                        "NOT_FOUND",
                        f"memory not found in this project: {identifier}",
                    )
            elif owning_project != current_project:
                raise MemoryError(
                    "NOT_FOUND",
                    f"memory not found in this project: {identifier}",
                )
            if fact.origin == "repo" and fact.repo_path:
                # Through the locked deleter when present, so the checkpoint
                # recorder captures the file before it is removed (plan 6.6).
                (deleter or repo.delete_file)(self.repo.root / fact.repo_path)
            with self.store.transaction() as conn:
                conn.execute("DELETE FROM memory WHERE id = ?", (fact.id,))
                self.store.add_event(
                    None,
                    "forgotten",
                    actor=actor,
                    session_id=session_id,
                    data={"uid": fact.uid, "hard": True, "path": fact.repo_path},
                )
            self.vectors.invalidate()
            self.store.bump_embed_epoch()
            return {"uid": fact.uid, "deleted": True}
        now = utcnow_iso()
        if fact.origin == "repo" and fact.repo_path:
            updated = self.repo.update_fact(
                fact,
                writer=writer,
                status=FactStatus.ARCHIVED.value,
                valid_to=now,
            )
        else:
            updated = self.store.update(
                fact.id,
                status=FactStatus.ARCHIVED.value,
                valid_to=now,
            )
        self.store.add_event(
            updated.id,
            "archived",
            actor=actor,
            session_id=session_id,
            data={"uid": updated.uid},
        )
        self.vectors.delete(updated.id)
        return {"uid": updated.uid, "deleted": False, "status": updated.status}

    # ── Repository files ───────────────────────────────────────────────

    def repo_sync(self) -> dict[str, Any]:
        """Dashboard-contract alias for :meth:`sync_repo`."""

        return self.sync_repo()

    def repo_memory_trusted(self) -> bool:
        """C4: repo memory loads only after the folder is trusted."""
        if not self.repo.available:
            return False
        try:
            from unboundcode.folder_trust import is_folder_trusted

            return is_folder_trusted(self.repo.root)
        except Exception:  # noqa: BLE001 - fail closed for repo content
            return False

    def sync_repo(self) -> dict[str, Any]:
        """Index this checkout's fact files and record each source's hash."""

        self._require_writable()
        if not self.repo_memory_trusted():
            return {
                "available": False,
                "initialized": self.repo.initialized,
                "indexed": 0,
                "unchanged": 0,
                "removed": 0,
                "archived": 0,
                "reactivated": 0,
                "conflicts": [],
                "duplicates": [],
                "errors": [],
                "files": [],
                "ok": True,
                "skipped": "untrusted_folder",
            }
        try:
            self.repo.reconcile_worktrees()
        except Exception:  # noqa: BLE001 - a non-git checkout still syncs itself
            pass
        report = self.repo.sync()
        if report.available:
            self.staleness()
            self.queue_embedding()
        return report.to_dict()

    def queue_embedding(self) -> int:
        """Queue one vector backfill for the worker; a session never waits on the model."""

        self._require_writable()
        from unboundcode.memstore import jobs

        return jobs.enqueue_if_idle(
            self.store,
            "embed",
            {"project_path": self.project_path, "worktree_path": self.worktree_path},
        )

    def mark_promotable(self, fact_id: int) -> bool:
        """Record that a pending candidate has enough evidence (plan 6.3). Idempotent."""

        existing = self.store.fetchone(
            "SELECT 1 FROM memory_event WHERE memory_id = ? AND event = 'promotable' LIMIT 1",
            (fact_id,),
        )
        if existing is not None:
            return False
        self.store.add_event(fact_id, "promotable", actor="system")
        return True

    async def promote_ready_locked(
        self,
        *,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
    ) -> list[str]:
        """Write pending candidates the worker marked promotable into the repo (plan 6.3).

        Only project and file facts in repo mode are written. A repo file is
        created with the candidate's uid and sources, and the pending row is
        superseded by it, so the candidate's history stays in the index.
        """

        self._require_writable()
        rows = self.store.fetchall(
            """
            SELECT DISTINCT m.id FROM memory m
            JOIN memory_event e ON e.memory_id = m.id AND e.event = 'promotable'
            WHERE m.status = 'pending' AND m.origin = 'user'
              AND m.scope IN ('project','file') AND m.project_path = ?
            ORDER BY m.id
            """,
            (self.project_path,),
        )
        candidate_ids = [int(row["id"]) for row in rows]
        if not candidate_ids or not self.repo.initialized:
            return []
        if self._storage_target("project", None, FactStatus.ACTIVE.value) != "repo":
            return []

        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose="memory promote",
        ) as (writer, _deleter):

            def promote_all() -> list[str]:
                promoted: list[str] = []
                for fact_id in candidate_ids:
                    fact = self.store.get(fact_id)
                    if fact is None or fact.status != FactStatus.PENDING.value:
                        continue
                    now = utcnow_iso()
                    repo_fact = repo.RepoFact(
                        uid=fact.uid,
                        type=fact.type,
                        scope=fact.scope,
                        subject=fact.subject,
                        content=fact.content,
                        status=FactStatus.ACTIVE.value,
                        importance=fact.importance,
                        confidence=fact.confidence,
                        predicate=fact.predicate,
                        rationale=fact.rationale,
                        file_path=fact.file_path,
                        tags=fact.tags,
                        sources=[source.path for source in self.store.sources(fact.id)],
                        created_by=fact.created_by,
                        created_at=fact.created_at,
                        updated_at=now,
                        valid_from=now,
                    )
                    try:
                        new, _rel = self.repo.write_fact(repo_fact, writer=writer)
                    except MemoryError as error:
                        logger.info("promotion of %s deferred: %s", fact.uid, error.code)
                        continue
                    self.store.update(
                        fact.id,
                        status=FactStatus.SUPERSEDED.value,
                        valid_to=now,
                        superseded_by=new.id,
                    )
                    self.store.add_link(new.id, fact.id, "supersedes")
                    # Plan M25: proposed and same-key replacements take effect now.
                    _retired, new = self._apply_replacements(
                        fact,
                        new,
                        now=now,
                        created_by="system",
                        session_id=None,
                        writer=writer,
                    )
                    self.store.add_event(
                        new.id,
                        "promoted",
                        actor="system",
                        data={"from": fact.id},
                    )
                    self.vectors.delete(fact.id)
                    self._embed_result(new)
                    promoted.append(new.uid)
                return promoted

            return await asyncio.to_thread(promote_all)

    def init_repo(
        self,
        *,
        fix_ignore: bool = False,
        writer: Callable[[Path, bytes], None] | None = None,
    ) -> dict[str, Any]:
        return repo_sync.init_repo(
            self.project_path,
            worktree=self.worktree_path,
            memory_dir=self.repo.memory_dir,
            fix_ignore=fix_ignore,
            writer=writer,
        )

    async def init_repo_locked(
        self,
        *,
        fix_ignore: bool = False,
        recorder: Any | None = None,
        own_batch: bool = False,
        lock_timeout: float | None = None,
        lock_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        async with self.checkout_write(
            recorder=recorder,
            own_batch=own_batch,
            lock_timeout=lock_timeout,
            lock_dir=lock_dir,
            purpose="memory init",
        ) as (writer, _deleter):
            return await asyncio.to_thread(
                self.init_repo, fix_ignore=fix_ignore, writer=writer
            )

    def repo_report(self) -> dict[str, Any]:
        return self.repo.diagnostics()

    def reconcile_worktrees(self) -> dict[str, Any]:
        return self.repo.reconcile_worktrees()

    def on_restored(
        self,
        worktree_path: str | Path | None = None,
        rel_paths: Iterable[str] = (),
    ) -> dict[str, Any]:
        """Reindex restored fact files and rehash their sources."""

        return repo_sync.on_restored(self, worktree_path, rel_paths)

    # ── Queue and extraction settings ───────────────────────────────────

    def list_jobs(
        self,
        *,
        project_id: str | None = None,
        status: str | None = None,
        limit: int = 20,
    ) -> list[Any]:
        """List queue rows through the service so routes never query SQL."""

        from unboundcode.memstore import jobs

        return jobs.list_jobs(
            self.store,
            project_id=project_id,
            status=status or None,
            limit=limit,
        )

    def retry_job(self, job_id: int, *, project_id: str | None = None) -> bool:
        from unboundcode.memstore import jobs

        row = self.store.fetchone(
            "SELECT status, project_id FROM job_queue WHERE id = ?",
            (int(job_id),),
        )
        if row is None:
            raise MemoryError("NOT_FOUND", f"job not found: {job_id}")
        if project_id is not None and str(row["project_id"] or "") != str(project_id):
            # A NULL-project or other-project job must never be retried through
            # a project-scoped request (plan 4.2).
            raise MemoryError("NOT_FOUND", f"job not found: {job_id}")
        if row["status"] != "failed":
            raise MemoryError("CONFLICT", "only a failed job can be retried")
        return jobs.retry(self.store, int(job_id))

    def job_counts(self, *, project_id: str | None = None) -> dict[str, int]:
        from unboundcode.memstore import jobs

        return jobs.queue_counts(self.store, project_id=project_id)

    def last_hosted_job_at(self, *, project_id: str | None = None) -> str | None:
        from unboundcode.memstore import extraction

        return extraction.last_hosted_job_at(self.store, project_id=project_id)

    def get_extraction(self) -> dict[str, Any]:
        """Read the global extraction mode and whether Hosted is available."""

        from unboundcode.memstore import extraction

        return extraction.view(self.store)

    def set_extraction(
        self,
        mode: str,
        *,
        model: str | None = None,
        confirm_hosted: bool = False,
    ) -> dict[str, Any]:
        """Apply Off/Local/Hosted through the one config writer."""

        from unboundcode.memstore import extraction

        try:
            return extraction.update(
                mode,
                model=model,
                confirm_hosted=confirm_hosted,
                store=self.store,
            )
        except PermissionError as error:
            raise MemoryError("CONFIRM_REQUIRED", str(error)) from error
        except ValueError as error:
            code = (
                "HOSTED_UNAVAILABLE"
                if "credentials" in str(error).lower()
                else "INVALID_MODEL"
            )
            raise MemoryError(code, str(error)) from error

    # ── Counts ─────────────────────────────────────────────────────────

    def counts(
        self,
        *,
        project_path: str | Path | None = None,
        global_only: bool = False,
    ) -> dict[str, Any]:
        """Counts by type, status, and scope for one scope."""

        if global_only:
            where = "m.scope = 'global'"
            params: tuple[Any, ...] = ()
        else:
            project = normalize_path(project_path or self.project_path)
            # The dashboard's "This project" list includes global facts
            # (list_facts with include_global), so the counters must too or
            # the cards disagree with the rows below them (plan 4.2/5.1).
            where = (
                "(m.project_path = ? AND m.scope IN ('project','file')) "
                "OR (m.scope = 'global' AND m.project_path IS NULL)"
            )
            params = (project,)
        by_type: dict[str, int] = {}
        by_status: dict[str, int] = {}
        by_scope: dict[str, int] = {}
        rows = self.store.fetchall(
            f"SELECT m.type, m.status, m.scope, COUNT(*) AS n FROM memory m "
            f"WHERE {where} GROUP BY m.type, m.status, m.scope",
            params,
        )
        for row in rows:
            count = int(row["n"])
            for bucket, key in (
                (by_type, str(row["type"])),
                (by_status, str(row["status"])),
                (by_scope, str(row["scope"])),
            ):
                bucket[key] = bucket.get(key, 0) + count
        repo = self.store.fetchone(
            f"SELECT COUNT(*) AS n FROM memory m WHERE {where} AND m.origin = 'repo'",
            params,
        )
        stale = self.store.fetchone(
            f"SELECT COUNT(*) AS n FROM memory_source s "
            f"JOIN memory m ON m.id = s.memory_id "
            f"WHERE {where} AND m.status = 'needs_review'",
            params,
        )
        total = self.store.fetchone(
            f"SELECT COUNT(*) AS n FROM memory m WHERE {where}", params
        )
        return {
            "total": int(total["n"]) if total else 0,
            "by_type": by_type,
            "by_status": by_status,
            "by_scope": by_scope,
            "pending": by_status.get("pending", 0),
            "needs_review": by_status.get("needs_review", 0),
            "stale_sources": int(stale["n"]) if stale else 0,
            "repo_facts": int(repo["n"]) if repo else 0,
        }

    # ── Diagnostics ────────────────────────────────────────────────────

    def stats(self) -> dict[str, Any]:
        data = self.store.stats()
        data["db_path"] = str(self.db_path)
        data["db_bytes"] = (
            self.db_path.stat().st_size if self.db_path.exists() else 0
        )
        return data

    def health(self) -> dict[str, Any]:
        conn = self.store.conn
        missing = schema.missing_objects(conn)
        fts_ok = schema.fts5_available(conn)
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
        return {
            "ok": not any(missing.values()) and fts_ok and integrity == "ok",
            "db_path": str(self.db_path),
            "schema_version": conn.execute("PRAGMA user_version").fetchone()[0],
            "expected_schema_version": schema.SCHEMA_VERSION,
            "missing": missing,
            "fts5": fts_ok,
            "integrity": integrity,
            "counts": self.store.stats(),
        }

    def project_brief(self) -> dict[str, Any]:
        """Small, deterministic project summary for the first memory part."""

        facts = self.list_facts(limit=200)
        subjects: dict[str, int] = {}
        for fact in facts:
            subjects[fact.subject] = subjects.get(fact.subject, 0) + 1
        top = sorted(subjects.items(), key=lambda item: (-item[1], item[0]))[:8]
        return {
            "project_path": self.project_path,
            "facts": len(facts),
            "subjects": [{"subject": subject, "count": count} for subject, count in top],
            "stale": sum(
                1 for fact in facts if fact.status == FactStatus.NEEDS_REVIEW.value
            ),
        }

    def staleness(
        self, worktree_path: str | Path | None = None
    ) -> list[dict[str, Any]]:
        """Compare source hashes for a worktree and mark changed facts.

        Saves and repo sync record per-worktree hashes; this is the local
        half of section 8.1 and runs at session start once the loop adopts it.
        """

        worktree = normalize_path(worktree_path or self.worktree_path)
        rows = self.store.fetchall(
            """
            SELECT DISTINCT memory_id FROM memory_source
            WHERE worktree_path = ?
            """,
            (worktree,),
        )
        stale: list[dict[str, Any]] = []
        for row in rows:
            fact = self.store.get(int(row["memory_id"]))
            if fact is None or fact.status not in (
                FactStatus.ACTIVE.value,
                FactStatus.NEEDS_REVIEW.value,
            ):
                continue
            changed: list[str] = []
            for source in self.store.sources(fact.id):
                if source.worktree_path != worktree:
                    continue
                absolute = Path(worktree) / source.path
                if _unchanged_by_stat(absolute, source):
                    continue
                current = file_hash(absolute)
                if current is not None and source.blob_hash and current != source.blob_hash:
                    changed.append(source.path)
            if changed and fact.status == FactStatus.ACTIVE.value:
                self.store.update(fact.id, status=FactStatus.NEEDS_REVIEW.value)
                self.store.add_event(
                    fact.id,
                    "stale",
                    actor="system",
                    data={"paths": changed},
                )
                stale.append({"uid": fact.uid, "paths": changed})
        return stale

    def close(self) -> None:
        self.vectors.invalidate()
        if self.decision_client is not None:
            close = getattr(self.decision_client, "close", None)
            if callable(close):
                close()
        self.store.close()

    def __enter__(self) -> "MemoryService":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

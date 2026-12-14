"""The single SQLite writer for the v3 memory index.

Every method takes one process-wide re-entrant lock, so the async service can
call this from ``asyncio.to_thread`` without opening a connection per call.
Transactions are explicit because the service performs multi-row updates
(supersession, dedupe, job claims) that must be atomic.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from unboundcode.memstore import schema
from unboundcode.memstore.models import (
    Fact,
    MemoryError,
    SourceRef,
    tags_from_json,
    tags_to_json,
)
from unboundcode.memstore.util import subject_terms, utcnow_iso

_FACT_COLUMNS = (
    "id",
    "uid",
    "origin",
    "repo_path",
    "version_hash",
    "type",
    "scope",
    "project_path",
    "file_path",
    "subject",
    "predicate",
    "content",
    "rationale",
    "search_terms",
    "tags",
    "importance",
    "confidence",
    "feedback_delta",
    "pinned",
    "status",
    "superseded_by",
    "valid_from",
    "valid_to",
    "created_by",
    "content_hash",
    "created_at",
    "updated_at",
    "last_used_at",
    "use_count",
)

_UPDATABLE = frozenset(
    {
        "repo_path",
        "version_hash",
        "type",
        "scope",
        "project_path",
        "file_path",
        "subject",
        "predicate",
        "content",
        "rationale",
        "search_terms",
        "tags",
        "importance",
        "confidence",
        "feedback_delta",
        "pinned",
        "status",
        "superseded_by",
        "valid_from",
        "valid_to",
        "created_by",
        "content_hash",
        "last_used_at",
        "use_count",
    }
)


def _row_to_fact(row: sqlite3.Row) -> Fact:
    def get(name: str, default: Any = None) -> Any:
        try:
            return row[name]
        except (IndexError, KeyError):
            return default

    return Fact(
        id=int(row["id"]),
        uid=row["uid"],
        origin=row["origin"],
        type=row["type"],
        scope=row["scope"],
        subject=row["subject"],
        content=row["content"],
        content_hash=row["content_hash"],
        status=row["status"],
        importance=int(row["importance"]),
        confidence=float(row["confidence"]),
        feedback_delta=float(row["feedback_delta"]),
        pinned=bool(row["pinned"]),
        project_path=row["project_path"],
        file_path=row["file_path"],
        predicate=row["predicate"],
        rationale=row["rationale"],
        search_terms=row["search_terms"],
        tags=tags_from_json(row["tags"]),
        repo_path=get("repo_path"),
        version_hash=get("version_hash"),
        superseded_by=row["superseded_by"],
        valid_from=row["valid_from"],
        valid_to=row["valid_to"],
        created_by=row["created_by"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        last_used_at=row["last_used_at"],
        use_count=int(row["use_count"]),
    )


def _source_from_row(row: sqlite3.Row) -> SourceRef:
    return SourceRef(
        path=row["path"],
        worktree_path=row["worktree_path"],
        blob_hash=row["blob_hash"],
        file_size=row["file_size"],
        file_mtime_ns=row["file_mtime_ns"],
        line_start=int(row["line_start"]),
        line_end=int(row["line_end"]),
        last_seen_at=row["last_seen_at"],
    )


class MemoryStoreV3:
    """A thin, synchronous store over one SQLite connection."""

    def __init__(self, db_path: str | Path, *, read_only: bool = False):
        self.db_path = Path(db_path).expanduser()
        # Plan M6: a read-only session must fail on any write that reaches the
        # store, not only when a capability profile hides the write tools.
        self.read_only = bool(read_only)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._depth = 0

    @property
    def conn(self) -> sqlite3.Connection:
        with self._lock:
            if self._conn is None:
                self._conn = schema.connect(self.db_path)
                schema.initialize(self._conn)
            return self._conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def __enter__(self) -> "MemoryStoreV3":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @contextmanager
    def transaction(self, *, immediate: bool = True) -> Iterator[sqlite3.Connection]:
        """Run a block atomically, nesting without an inner ``BEGIN``."""

        if self.read_only:
            raise MemoryError(
                "READ_ONLY", "this memory session is read-only"
            )
        with self._lock:
            conn = self.conn
            nested = self._depth > 0 or conn.in_transaction
            if not nested:
                conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            self._depth += 1
            try:
                yield conn
            except BaseException:
                self._depth -= 1
                if not nested:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.OperationalError:
                        pass
                raise
            else:
                self._depth -= 1
                if not nested:
                    conn.execute("COMMIT")

    def execute(self, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, params)

    def fetchone(
        self, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()
    ) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, params).fetchone()

    def fetchall(
        self, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()
    ) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # ── Facts ──────────────────────────────────────────────────────────

    def insert_fact(
        self,
        *,
        uid: str,
        type: str,
        scope: str,
        subject: str,
        content: str,
        content_hash: str,
        origin: str = "user",
        project_path: str | None = None,
        file_path: str | None = None,
        predicate: str | None = None,
        rationale: str | None = None,
        search_terms: str | None = None,
        tags: list[str] | None = None,
        importance: int = 3,
        confidence: float = 0.8,
        status: str = "active",
        created_by: str = "agent",
        repo_path: str | None = None,
        version_hash: str | None = None,
        valid_from: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> Fact:
        now = utcnow_iso()
        with self.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO memory (
                  uid, origin, repo_path, version_hash, type, scope, project_path,
                  file_path, subject, predicate, content, rationale, search_terms,
                  tags, importance, confidence, status, created_by, content_hash,
                  valid_from, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    origin,
                    repo_path,
                    version_hash,
                    type,
                    scope,
                    project_path,
                    file_path,
                    subject,
                    predicate,
                    content,
                    rationale,
                    search_terms,
                    tags_to_json(tags or []),
                    importance,
                    confidence,
                    status,
                    created_by,
                    content_hash,
                    valid_from or now,
                    created_at or now,
                    updated_at or now,
                ),
            )
            fact_id = int(cursor.lastrowid)
        fact = self.get(fact_id)
        if fact is None:  # pragma: no cover - the insert above guarantees it
            raise RuntimeError("inserted fact could not be read back")
        return fact

    def get(self, fact_id: int | str) -> Fact | None:
        if isinstance(fact_id, str) and not fact_id.isdigit():
            return self.get_by_uid(fact_id)
        row = self.fetchone("SELECT * FROM memory WHERE id = ?", (int(fact_id),))
        return _row_to_fact(row) if row else None

    def get_by_uid(self, uid: str, project_path: str | None = None) -> Fact | None:
        row = self.fetchone(
            """
            SELECT * FROM memory
            WHERE uid = ?
            ORDER BY (project_path = ?) DESC, id DESC
            LIMIT 1
            """,
            (uid, project_path),
        )
        return _row_to_fact(row) if row else None

    def find_live_by_hash(
        self, content_hash: str, *, origin: str | None = None
    ) -> Fact | None:
        sql = """
            SELECT * FROM memory
            WHERE content_hash = ?
              AND status IN ('pending','active','needs_review')
        """
        params: list[Any] = [content_hash]
        if origin is not None:
            sql += " AND origin = ?"
            params.append(origin)
        # A repo file is the source of truth; prefer it over a user copy.
        sql += " ORDER BY (origin = 'repo') DESC, id DESC LIMIT 1"
        row = self.fetchone(sql, tuple(params))
        return _row_to_fact(row) if row else None

    def find_same_key(
        self,
        *,
        scope: str,
        project_path: str | None,
        subject_key: str,
        predicate_key: str,
        exclude_id: int | None = None,
    ) -> list[Fact]:
        """Return live facts with the same normalized subject and predicate."""

        placeholders = ("pending", "active", "needs_review")
        sql = (
            "SELECT * FROM memory WHERE scope = ? AND status IN (?, ?, ?) "
            "AND (project_path IS ? OR project_path = ?)"
        )
        params: list[Any] = [scope, *placeholders, project_path, project_path]
        if exclude_id is not None:
            sql += " AND id <> ?"
            params.append(exclude_id)
        # Plan M27: the subject column of the FTS index narrows the rows to those
        # whose subject holds every term of the key. The exact normalized key and
        # predicate are still checked below, so the narrowing never adds a match.
        terms = subject_terms(subject_key)
        rows: list[sqlite3.Row] | None = None
        if terms:
            match = "subject : (" + " AND ".join(f'"{term}"' for term in terms) + ")"
            try:
                rows = self.fetchall(
                    sql + " AND id IN (SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?)",
                    (*params, match),
                )
            except sqlite3.OperationalError:
                rows = None  # no FTS index; the full scan below is still correct
        if rows is None:
            rows = self.fetchall(sql, tuple(params))
        matches: list[Fact] = []
        for row in rows:
            fact = _row_to_fact(row)
            if (
                self._key(fact.subject) == subject_key
                and self._key(fact.predicate) == predicate_key
            ):
                matches.append(fact)
        return matches

    @staticmethod
    def _key(value: str | None) -> str:
        from unboundcode.memstore.util import normalize_key

        return normalize_key(value)

    def update(self, fact_id: int, **fields: Any) -> Fact:
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"cannot update memory columns: {sorted(unknown)}")
        if not fields:
            return self._require(fact_id)
        if "tags" in fields and isinstance(fields["tags"], list):
            fields["tags"] = tags_to_json(fields["tags"])
        fields["updated_at"] = utcnow_iso()
        assignments = ", ".join(f"{column} = ?" for column in fields)
        values = [*fields.values(), fact_id]
        with self.transaction() as conn:
            conn.execute(f"UPDATE memory SET {assignments} WHERE id = ?", values)
        return self._require(fact_id)

    def promote_to_repo(
        self, fact_id: int, *, repo_path: str, version_hash: str
    ) -> Fact:
        """Turn an existing user row into the indexed repo version in place.

        ``memory promote`` writes the file first, then promotes the
        row so the migration does not leave a duplicate DB-only project fact.
        """

        fact = self._require(fact_id)
        if fact.origin != "user":
            raise ValueError(f"memory {fact_id} is not user-originated")
        if fact.scope not in ("project", "file") or not fact.project_path:
            raise ValueError(f"memory {fact_id} is not project-scoped")
        with self.transaction() as conn:
            conn.execute(
                "UPDATE memory SET origin = 'repo', repo_path = ?, version_hash = ?, "
                "updated_at = ? WHERE id = ?",
                (repo_path, version_hash, utcnow_iso(), fact_id),
            )
        return self._require(fact_id)

    def set_status(
        self,
        fact_id: int,
        status: str,
        *,
        valid_to: str | None = None,
        superseded_by: int | None = None,
    ) -> Fact:
        fields: dict[str, Any] = {"status": status}
        if valid_to is not None:
            fields["valid_to"] = valid_to
        if superseded_by is not None:
            fields["superseded_by"] = superseded_by
        return self.update(fact_id, **fields)

    def _require(self, fact_id: int) -> Fact:
        fact = self.get(fact_id)
        if fact is None:
            raise KeyError(f"memory {fact_id} does not exist")
        return fact

    def list_facts(
        self,
        *,
        project_path: str | None = None,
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
        worktree_path: str | None = None,
        include_global: bool = True,
    ) -> list[Fact]:
        sql = "SELECT * FROM memory WHERE 1 = 1"
        params: list[Any] = []
        if project_path is not None:
            if include_global:
                sql += " AND (project_path = ? OR (scope = 'global' AND project_path IS NULL))"
            else:
                sql += " AND project_path = ?"
            params.append(project_path)
        elif not include_global:
            sql += " AND scope <> 'global'"
        if scope:
            sql += " AND scope = ?"
            params.append(scope)
        if scopes:
            # Dashboard "This project" means project + file scopes; filtering
            # in SQL keeps pages full (plan 4.4) instead of filtering after
            # LIMIT in Python and silently shortening the page.
            sql += " AND scope IN (" + ", ".join("?" for _ in scopes) + ")"
            params.extend(scopes)
        if status:
            sql += " AND status = ?"
            params.append(status)
        if type:
            sql += " AND type = ?"
            params.append(type)
        if query:
            sql += " AND (content LIKE ? OR subject LIKE ?)"
            params.extend([f"%{query}%", f"%{query}%"])
        if worktree_path is not None:
            # Facts with no source are visible everywhere; a sourced fact is
            # visible only in a checkout that recorded it. Filtering here, not
            # in Python after LIMIT, is what keeps cursor pages exact.
            sql += (
                " AND (NOT EXISTS ("
                "SELECT 1 FROM memory_source s WHERE s.memory_id = memory.id"
                ") OR EXISTS ("
                "SELECT 1 FROM memory_source s WHERE s.memory_id = memory.id"
                " AND s.worktree_path = ?))"
            )
            params.append(worktree_path)
        if before_updated_at is not None and before_uid is not None:
            sql += " AND (updated_at < ? OR (updated_at = ? AND uid < ?))"
            params.extend([before_updated_at, before_updated_at, before_uid])
        elif before_updated_at is not None and before_id is not None:
            sql += " AND (updated_at < ? OR (updated_at = ? AND id < ?))"
            params.extend([before_updated_at, before_updated_at, int(before_id)])
        sql += " ORDER BY updated_at DESC, uid DESC LIMIT ? OFFSET ?"
        params.extend([max(1, limit), max(0, offset)])
        return [_row_to_fact(row) for row in self.fetchall(sql, tuple(params))]

    def list_facts_scored(
        self,
        *,
        match: str,
        project_path: str | None = None,
        scope: str | None = None,
        scopes: tuple[str, ...] | None = None,
        status: str | None = None,
        type: str | None = None,
        limit: int = 50,
        before_score: float | None = None,
        before_updated_at: str | None = None,
        before_uid: str | None = None,
        worktree_path: str | None = None,
        include_global: bool = True,
    ) -> list[tuple[Fact, float]]:
        """FTS5 search rows in ``(bm25 DESC, updated_at DESC, uid DESC)`` order.

        Dashboard plan 4.4: a non-empty ``q`` paginates over score so search
        never skips or duplicates rows. ``bm25()`` returns more-negative-is-
        better scores; the score exposed to callers (and stored in the cursor)
        is its negation, so larger is better and the cursor predicate is a
        plain ``<`` chain. Filters mirror :meth:`list_facts` exactly, applied
        in SQL before LIMIT.
        """

        sql = (
            "SELECT memory.*, -bm25(memory_fts, 3.0, 4.0, 3.0, 1.0, 1.0, 2.0) "
            "AS search_score FROM memory_fts "
            "JOIN memory ON memory.id = memory_fts.rowid "
            "WHERE memory_fts MATCH ?"
        )
        params: list[Any] = [match]
        if project_path is not None:
            if include_global:
                sql += " AND (memory.project_path = ? OR (memory.scope = 'global' AND memory.project_path IS NULL))"
            else:
                sql += " AND memory.project_path = ?"
            params.append(project_path)
        elif not include_global:
            sql += " AND memory.scope <> 'global'"
        if scope:
            sql += " AND memory.scope = ?"
            params.append(scope)
        if scopes:
            sql += " AND memory.scope IN (" + ", ".join("?" for _ in scopes) + ")"
            params.extend(scopes)
        if status:
            sql += " AND memory.status = ?"
            params.append(status)
        if type:
            sql += " AND memory.type = ?"
            params.append(type)
        if worktree_path is not None:
            sql += (
                " AND (NOT EXISTS ("
                "SELECT 1 FROM memory_source s WHERE s.memory_id = memory.id"
                ") OR EXISTS ("
                "SELECT 1 FROM memory_source s WHERE s.memory_id = memory.id"
                " AND s.worktree_path = ?))"
            )
            params.append(worktree_path)
        if before_score is not None and before_updated_at is not None and before_uid is not None:
            sql += (
                " AND (-bm25(memory_fts, 3.0, 4.0, 3.0, 1.0, 1.0, 2.0) < ?"
                " OR (-bm25(memory_fts, 3.0, 4.0, 3.0, 1.0, 1.0, 2.0) = ?"
                " AND (memory.updated_at < ?"
                " OR (memory.updated_at = ? AND memory.uid < ?))))"
            )
            params.extend(
                [
                    before_score,
                    before_score,
                    before_updated_at,
                    before_updated_at,
                    before_uid,
                ]
            )
        sql += " ORDER BY search_score DESC, memory.updated_at DESC, memory.uid DESC LIMIT ?"
        params.append(max(1, limit))
        rows = self.fetchall(sql, tuple(params))
        return [(_row_to_fact(row), float(row["search_score"])) for row in rows]

    # ── Sources, links, events, usage ─────────────────────────────────

    def add_source(self, memory_id: int, source: SourceRef) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_source (
                  memory_id, worktree_path, path, blob_hash, file_size,
                  file_mtime_ns, line_start, line_end, last_seen_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id, worktree_path, path, line_start, line_end) DO UPDATE SET
                  blob_hash = coalesce(excluded.blob_hash, memory_source.blob_hash),
                  file_size = coalesce(excluded.file_size, memory_source.file_size),
                  file_mtime_ns = coalesce(excluded.file_mtime_ns, memory_source.file_mtime_ns),
                  last_seen_at = excluded.last_seen_at
                """,
                (
                    memory_id,
                    source.worktree_path,
                    source.path,
                    source.blob_hash,
                    source.file_size,
                    source.file_mtime_ns,
                    source.line_start,
                    source.line_end,
                    source.last_seen_at or utcnow_iso(),
                ),
            )

    def sources(self, memory_id: int) -> list[SourceRef]:
        rows = self.fetchall(
            "SELECT * FROM memory_source WHERE memory_id = ? ORDER BY path, line_start",
            (memory_id,),
        )
        return [_source_from_row(row) for row in rows]

    def sources_for(self, memory_ids: Iterable[int]) -> dict[int, list[SourceRef]]:
        """Load the sources for a page of facts in one query (no N+1)."""

        ids = sorted({int(memory_id) for memory_id in memory_ids})
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self.fetchall(
            f"SELECT * FROM memory_source WHERE memory_id IN ({placeholders}) "
            "ORDER BY memory_id, path, line_start",
            tuple(ids),
        )
        result: dict[int, list[SourceRef]] = {memory_id: [] for memory_id in ids}
        for row in rows:
            result.setdefault(int(row["memory_id"]), []).append(
                _source_from_row(row)
            )
        return result

    def add_link(self, source_id: int, target_id: int, rel: str, strength: float = 1.0) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_link (source_id, target_id, rel, strength)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(source_id, target_id, rel) DO UPDATE SET strength = excluded.strength
                """,
                (source_id, target_id, rel, strength),
            )

    def add_event(
        self,
        memory_id: int | None,
        event: str,
        *,
        actor: str = "agent",
        session_id: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO memory_event (memory_id, event, actor, session_id, data) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    memory_id,
                    event,
                    actor,
                    session_id,
                    json.dumps(data, sort_keys=True) if data else None,
                ),
            )

    def events(self, memory_id: int | None = None, *, limit: int = 50) -> list[dict[str, Any]]:
        if memory_id is None:
            rows = self.fetchall(
                "SELECT * FROM memory_event ORDER BY id DESC LIMIT ?", (max(1, limit),)
            )
        else:
            rows = self.fetchall(
                "SELECT * FROM memory_event WHERE memory_id = ? ORDER BY id DESC LIMIT ?",
                (memory_id, max(1, limit)),
            )
        return [
            {
                "id": row["id"],
                "memory_id": row["memory_id"],
                "event": row["event"],
                "actor": row["actor"],
                "session_id": row["session_id"],
                "data": json.loads(row["data"]) if row["data"] else None,
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ── Incremental extraction cursor (plan D11) ─────────────────────

    def get_cursor(self, session_key: str) -> int:
        """Messages already extracted for one session key."""

        row = self.fetchone(
            "SELECT message_count FROM memory_extract_cursor WHERE session_key = ?",
            (str(session_key),),
        )
        return int(row["message_count"]) if row else 0

    def set_cursor(self, session_key: str, message_count: int) -> None:
        """Record the extracted message count; it never moves backwards."""

        with self.transaction() as conn:
            conn.execute(
                """
                INSERT INTO memory_extract_cursor (session_key, message_count, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                  message_count = max(message_count, excluded.message_count),
                  updated_at = excluded.updated_at
                """,
                (str(session_key), max(0, int(message_count)), utcnow_iso()),
            )

    def record_session(self, session_id: str) -> None:
        """Count one session start on the unused-fact clock (plan 8.5). Idempotent."""

        with self.transaction() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO memory_session (session_id) VALUES (?)",
                (session_id,),
            )

    def sessions_since(self, timestamp: str) -> int:
        row = self.fetchone(
            "SELECT COUNT(*) AS n FROM memory_session WHERE started_at > ?",
            (timestamp,),
        )
        return int(row["n"]) if row else 0

    def record_use(
        self, memory_id: int, *, session_id: str | None, turn: int | None, rank: int
    ) -> None:
        now = utcnow_iso()
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO memory_use (memory_id, session_id, turn, rank) VALUES (?, ?, ?, ?)",
                (memory_id, session_id, turn, rank),
            )
            conn.execute(
                "UPDATE memory SET use_count = use_count + 1, last_used_at = ?, updated_at = ? "
                "WHERE id = ?",
                (now, now, memory_id),
            )

    # ── Metadata and stats ────────────────────────────────────────────

    def meta_get(self, key: str, default: str | None = None) -> str | None:
        row = self.fetchone("SELECT value FROM meta WHERE key = ?", (key,))
        return row["value"] if row else default

    def meta_set(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def embed_epoch(self) -> int:
        try:
            return int(self.meta_get("embed_epoch", "0") or "0")
        except ValueError:
            return 0

    def bump_embed_epoch(self) -> int:
        with self.transaction():
            epoch = self.embed_epoch() + 1
            self.meta_set("embed_epoch", str(epoch))
        return epoch

    def stats(self) -> dict[str, Any]:
        def groups(column: str) -> dict[str, int]:
            rows = self.fetchall(
                f"SELECT {column}, COUNT(*) AS n FROM memory GROUP BY {column} ORDER BY {column}"
            )
            return {str(row[column]): int(row["n"]) for row in rows}

        total = self.fetchone("SELECT COUNT(*) AS n FROM memory")
        sources = self.fetchone("SELECT COUNT(*) AS n FROM memory_source")
        jobs = self.fetchall("SELECT status, COUNT(*) AS n FROM job_queue GROUP BY status")
        return {
            "total": int(total["n"]) if total else 0,
            "by_type": groups("type"),
            "by_scope": groups("scope"),
            "by_status": groups("status"),
            "sources": int(sources["n"]) if sources else 0,
            "jobs": {str(row["status"]): int(row["n"]) for row in jobs},
            "embed_epoch": self.embed_epoch(),
        }

    def rebuild_fts(self) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT INTO memory_fts(memory_fts) VALUES('rebuild')")

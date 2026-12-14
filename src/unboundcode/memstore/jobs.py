"""Lease-based job queue for extraction, embeddings, digests, and sync.

A claim is a lease, not a lock: a ``running`` row whose lease expired is
claimable again, so a crashed process heals without ``memory doctor``. A
worker may only finish the job it still holds, which is why every completion
is conditional on its own ``locked_at`` value.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unboundcode.memstore.store import MemoryStoreV3
from unboundcode.memstore.util import utcnow_iso

LEASE_MINUTES = 30
_JOB_COLUMNS = (
    "id, key, kind, payload, project_id, model, status, tries, max_tries, "
    "run_after, locked_at, last_error, created_at"
)


@dataclass(slots=True)
class Job:
    id: int
    kind: str
    payload: dict[str, Any]
    project_id: str | None
    model: str | None
    status: str
    tries: int
    max_tries: int
    run_after: str
    locked_at: str | None
    last_error: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "payload": self.payload,
            "project_id": self.project_id,
            "model": self.model,
            "status": self.status,
            "tries": self.tries,
            "max_tries": self.max_tries,
            "run_after": self.run_after,
            "locked_at": self.locked_at,
            "last_error": self.last_error,
            "created_at": self.created_at,
        }


def _job(row) -> Job:
    return Job(
        id=int(row["id"]),
        kind=row["kind"],
        payload=json.loads(row["payload"]) if row["payload"] else {},
        project_id=row["project_id"],
        model=row["model"],
        status=str(row["status"]),
        tries=int(row["tries"]),
        max_tries=int(row["max_tries"]),
        run_after=row["run_after"],
        locked_at=row["locked_at"],
        last_error=row["last_error"],
        created_at=row["created_at"],
    )


def enqueue(
    store: MemoryStoreV3,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    key: str | None = None,
    project_id: str | None = None,
    model: str | None = None,
    run_after: str | None = None,
    max_tries: int = 3,
) -> int:
    """Insert one job, returning the existing id for a duplicate key.

    ``key`` is the idempotency guard, for example ``extract:{session_key}``.
    A resume or a retry cannot enqueue a second extraction.
    """

    now = run_after or utcnow_iso()
    with store.transaction() as conn:
        if key:
            existing = conn.execute("SELECT id FROM job_queue WHERE key = ?", (key,)).fetchone()
            if existing:
                return int(existing["id"])
        cursor = conn.execute(
            """
            INSERT INTO job_queue (key, kind, payload, project_id, model, run_after, max_tries)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key,
                kind,
                json.dumps(payload or {}, sort_keys=True),
                project_id,
                model,
                now,
                max_tries,
            ),
        )
        return int(cursor.lastrowid)


def enqueue_if_idle(
    store: MemoryStoreV3,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    project_id: str | None = None,
) -> int:
    """Insert one job unless an identical job is still pending.

    For work that should run once per pending batch, such as a vector backfill,
    not once per session start. Keyless rows never block a later run.
    """

    encoded = json.dumps(payload or {}, sort_keys=True)
    with store.transaction() as conn:
        existing = conn.execute(
            "SELECT id FROM job_queue WHERE kind = ? AND status = 'pending' AND payload = ? LIMIT 1",
            (kind, encoded),
        ).fetchone()
        if existing:
            return int(existing["id"])
        cursor = conn.execute(
            "INSERT INTO job_queue (kind, payload, project_id) VALUES (?, ?, ?)",
            (kind, encoded, project_id),
        )
        return int(cursor.lastrowid)


def claim(store: MemoryStoreV3, *, extraction_on: bool = True) -> Job | None:
    """Atomically lease the next ready job."""

    with store.transaction(immediate=True) as conn:
        conn.execute(
            """
            UPDATE job_queue
            SET status = 'failed', last_error = 'lease expired'
            WHERE status = 'running'
              AND tries >= max_tries
              AND locked_at < strftime('%Y-%m-%dT%H:%M:%fZ','now','-30 minutes')
            """
        )
        row = conn.execute(
            """
            UPDATE job_queue
            SET status = 'running',
                locked_at = strftime('%Y-%m-%dT%H:%M:%fZ','now'),
                tries = tries + 1
            WHERE id = (
              SELECT id FROM job_queue
              WHERE tries < max_tries
                AND (? OR kind NOT IN ('extract_session','extract_sweep'))
                AND ((status = 'pending'
                      AND run_after <= strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                  OR (status = 'running'
                      AND locked_at < strftime('%Y-%m-%dT%H:%M:%fZ','now','-30 minutes')))
              ORDER BY run_after, id LIMIT 1
            )
            RETURNING id, key, kind, payload, project_id, model, status, tries,
                      max_tries, run_after, locked_at, last_error, created_at
            """,
            (1 if extraction_on else 0,),
        ).fetchone()
    return _job(row) if row else None


def complete(
    store: MemoryStoreV3,
    job: Job,
    detail: dict[str, Any] | None = None,
) -> bool:
    """Mark a job done only while this worker still holds its lease.

    The result is merged into the JSON payload, so the jobs view can show a
    fallback reason without a schema change (plan 10.6.4).
    """

    payload = dict(job.payload or {})
    if detail:
        payload["result"] = detail
    # The audit signal is the model actually called, not the mode requested at
    # enqueue time. A hosted job that fell back to the local extractor records
    # None and must not advance last_hosted_job_at.
    updates_model = bool(detail and "model" in detail)
    actual_model = (detail or {}).get("model") if updates_model else None
    with store.transaction() as conn:
        if not updates_model:
            cursor = conn.execute(
                "UPDATE job_queue SET status = 'done', last_error = NULL, payload = ? "
                "WHERE id = ? AND status = 'running' AND locked_at = ?",
                (json.dumps(payload, sort_keys=True), job.id, job.locked_at),
            )
        else:
            cursor = conn.execute(
                "UPDATE job_queue SET status = 'done', last_error = NULL, "
                "payload = ?, model = ? "
                "WHERE id = ? AND status = 'running' AND locked_at = ?",
                (
                    json.dumps(payload, sort_keys=True),
                    actual_model or None,
                    job.id,
                    job.locked_at,
                ),
            )
        return cursor.rowcount == 1


def fail(store: MemoryStoreV3, job: Job, error: str) -> bool:
    """Record a failure, requeueing while tries remain."""

    message = (error or "job failed").splitlines()[0][:500]
    with store.transaction() as conn:
        current = conn.execute(
            "SELECT tries, max_tries FROM job_queue WHERE id = ? AND locked_at = ?",
            (job.id, job.locked_at),
        ).fetchone()
        if current is None:
            return False
        if int(current["tries"]) < int(current["max_tries"]):
            conn.execute(
                "UPDATE job_queue SET status = 'pending', locked_at = NULL, last_error = ?, "
                "run_after = strftime('%Y-%m-%dT%H:%M:%fZ','now','+60 seconds') WHERE id = ?",
                (message, job.id),
            )
        else:
            conn.execute(
                "UPDATE job_queue SET status = 'failed', locked_at = NULL, last_error = ? "
                "WHERE id = ?",
                (message, job.id),
            )
        return True


def retry(store: MemoryStoreV3, job_id: int) -> bool:
    """Requeue one failed job manually (the ``jobs/{id}/retry`` action)."""

    with store.transaction() as conn:
        cursor = conn.execute(
            "UPDATE job_queue SET status = 'pending', tries = 0, locked_at = NULL, "
            "last_error = NULL, run_after = strftime('%Y-%m-%dT%H:%M:%fZ','now') "
            "WHERE id = ? AND status IN ('failed','done')",
            (job_id,),
        )
        return cursor.rowcount == 1


def requeue_stale(store: MemoryStoreV3) -> int:
    """Reset every expired lease immediately (``doctor --requeue-stale``)."""

    with store.transaction() as conn:
        cursor = conn.execute(
            "UPDATE job_queue SET status = 'pending', locked_at = NULL, tries = 0 "
            "WHERE status = 'running' "
            "AND locked_at < strftime('%Y-%m-%dT%H:%M:%fZ','now','-30 minutes')"
        )
        return cursor.rowcount


def list_jobs(
    store: MemoryStoreV3,
    *,
    project_id: str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[Job]:
    sql = f"SELECT {_JOB_COLUMNS} FROM job_queue WHERE 1 = 1"
    params: list[Any] = []
    if project_id is not None:
        sql += " AND project_id = ?"
        params.append(project_id)
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, limit))
    return [_job(row) for row in store.fetchall(sql, tuple(params))]


def queue_counts(
    store: MemoryStoreV3, *, project_id: str | None = None
) -> dict[str, int]:
    sql = "SELECT status, COUNT(*) AS n FROM job_queue WHERE 1 = 1"
    params: list[Any] = []
    if project_id is not None:
        sql += " AND project_id = ?"
        params.append(project_id)
    sql += " GROUP BY status"
    rows = store.fetchall(sql, tuple(params))
    return {str(row["status"]): int(row["n"]) for row in rows}


def count_open_jobs(db_path: str | Path) -> int:
    """Count pending and running jobs straight from the shared database.

    The count uses a read-only connection, so the dashboard can report the
    queue even when another process owns the worker. A missing database, or
    one without the queue table, counts as empty.
    """

    import sqlite3

    path = Path(db_path).expanduser()
    if not path.is_file():
        return 0
    try:
        connection = sqlite3.connect(
            f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0
        )
        try:
            row = connection.execute(
                "SELECT COUNT(*) FROM job_queue WHERE status IN ('pending', 'running')"
            ).fetchone()
        finally:
            connection.close()
    except sqlite3.Error:
        return 0
    return int(row[0]) if row else 0
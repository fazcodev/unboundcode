"""Durable inbound inbox for webhook-delivered messages.

A webhook provider treats the 2xx response as proof of delivery: once Twilio
has it, the message is never sent again. The route therefore writes the raw
payload to disk *before* it replies, and delivery runs afterwards as a task
that moves the row ``pending -> processing -> done``. A crash leaves the row
behind, and the next service start replays it.

``MessageSid`` is the primary key, so a provider retry, a replayed row, and a
duplicate delivery all converge on one record instead of replying twice.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner

logger = logging.getLogger(__name__)

# A row that keeps failing is not retried forever: after this many claims it
# stays `failed` for inspection instead of burning attempts on every restart.
MAX_ATTEMPTS = 3
# Done rows are history, not work. A week is enough to explain what happened
# without letting the file grow without bound.
DONE_RETENTION_SECONDS = 7 * 24 * 60 * 60
MAX_ROWS = 10_000
# A message that waited longer than this for the service to come back is
# reported as failed rather than answered with a reply that no longer fits.
MAX_REPLAY_AGE_SECONDS = 24 * 60 * 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS inbound_message (
    message_sid TEXT PRIMARY KEY,
    platform    TEXT NOT NULL,
    payload     TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT NOT NULL DEFAULT '',
    received_at REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS inbound_message_status
    ON inbound_message(status, received_at);
"""


class InboundInbox:
    """SQLite queue of inbound messages that survived a webhook acknowledgement."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = (
            Path(path).expanduser()
            if path is not None
            else Path.home() / ".unboundcode" / "messaging_inbox.sqlite3"
        )
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    # ── Connection ─────────────────────────────────────

    def _connection(self) -> sqlite3.Connection:
        """Open the file, creating it and its schema on first use."""

        if self._conn is not None:
            return self._conn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            restrict_dir_to_owner(self.path.parent)
        except Exception:  # noqa: BLE001 - a DACL failure must not drop traffic
            logger.warning("Could not restrict permissions on %s", self.path.parent)
        conn = sqlite3.connect(
            str(self.path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA synchronous = NORMAL")
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.OperationalError:
            # A read-only file keeps its existing journal mode.
            pass
        conn.executescript(_SCHEMA)
        try:
            restrict_to_owner(self.path)
        except Exception:  # noqa: BLE001 - same reason as the directory
            logger.warning("Could not restrict permissions on %s", self.path)
        self._conn = conn
        return conn

    def _existing(self) -> sqlite3.Connection | None:
        """Open an existing inbox, but never create one just to read it."""

        if self._conn is not None:
            return self._conn
        if not self.path.exists():
            return None
        return self._connection()

    # ── Ingest ─────────────────────────────────────────

    def record(
        self, message_sid: str, *, platform: str, payload: dict[str, Any]
    ) -> tuple[bool, str]:
        """Store one inbound message; return ``(inserted, status)``.

        A duplicate returns the status already on disk, so the caller can tell
        "in flight" from "done" from "gave up" without a second query.
        """

        now = time.time()
        with self._lock:
            conn = self._connection()
            try:
                conn.execute(
                    "INSERT INTO inbound_message("
                    " message_sid, platform, payload, status, received_at, updated_at"
                    ") VALUES (?, ?, ?, 'pending', ?, ?)",
                    (
                        message_sid,
                        platform,
                        json.dumps(payload, ensure_ascii=False, default=str),
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                row = conn.execute(
                    "SELECT status FROM inbound_message WHERE message_sid = ?",
                    (message_sid,),
                ).fetchone()
                return False, str(row["status"]) if row is not None else "done"
            self._prune(conn, now)
            return True, "pending"

    def get(self, message_sid: str) -> sqlite3.Row | None:
        with self._lock:
            conn = self._existing()
            if conn is None:
                return None
            return conn.execute(
                "SELECT * FROM inbound_message WHERE message_sid = ?",
                (message_sid,),
            ).fetchone()

    def payload(self, message_sid: str) -> dict[str, Any] | None:
        """The stored provider payload, or ``None`` if it cannot be decoded."""

        row = self.get(message_sid)
        if row is None:
            return None
        try:
            decoded = json.loads(row["payload"])
        except (TypeError, ValueError):
            return None
        return decoded if isinstance(decoded, dict) else None

    # ── Delivery ───────────────────────────────────────

    def claim(self, message_sid: str) -> bool:
        """Move one row to ``processing``; only one caller can win."""

        with self._lock:
            conn = self._existing()
            if conn is None:
                return False
            cursor = conn.execute(
                "UPDATE inbound_message SET status = 'processing',"
                " attempts = attempts + 1, updated_at = ?"
                " WHERE message_sid = ? AND status IN ('pending', 'failed')"
                " AND attempts < ?",
                (time.time(), message_sid, MAX_ATTEMPTS),
            )
            return cursor.rowcount == 1

    def mark_done(self, message_sid: str) -> None:
        with self._lock:
            conn = self._existing()
            if conn is None:
                return
            conn.execute(
                "UPDATE inbound_message SET status = 'done', last_error = '',"
                " updated_at = ? WHERE message_sid = ?",
                (time.time(), message_sid),
            )

    def mark_failed(self, message_sid: str, error: str) -> None:
        with self._lock:
            conn = self._existing()
            if conn is None:
                return
            conn.execute(
                "UPDATE inbound_message SET status = 'failed', last_error = ?,"
                " updated_at = ? WHERE message_sid = ?",
                (str(error)[:500], time.time(), message_sid),
            )

    def reset_stale(
        self, *, max_age_seconds: float = MAX_REPLAY_AGE_SECONDS
    ) -> int:
        """Queue rows that were in flight at a crash; expire rows too old to answer.

        Called once at startup, when no delivery task can still be running, so
        every ``processing`` row is a leftover from the previous process.
        """

        with self._lock:
            conn = self._existing()
            if conn is None:
                return 0
            now = time.time()
            reset = conn.execute(
                "UPDATE inbound_message SET status = 'pending', updated_at = ?"
                " WHERE status = 'processing'",
                (now,),
            ).rowcount
            # Expire everything that is still eligible for another attempt:
            # an answer to a day-old message no longer fits the conversation.
            expired = conn.execute(
                "UPDATE inbound_message SET status = 'failed',"
                " last_error = 'expired before delivery', updated_at = ?"
                " WHERE received_at < ?"
                " AND (status = 'pending'"
                "      OR (status = 'failed' AND attempts < ?))",
                (now, now - max(0.0, float(max_age_seconds)), MAX_ATTEMPTS),
            ).rowcount
            if expired:
                logger.warning("Expired %d undelivered inbound message(s)", expired)
            return reset

    def pending_rows(self, limit: int = 50) -> list[sqlite3.Row]:
        """Rows still owed a delivery, oldest first."""

        now = time.time()
        with self._lock:
            conn = self._existing()
            if conn is None:
                return []
            return list(
                conn.execute(
                    "SELECT message_sid, platform, attempts FROM inbound_message"
                    " WHERE status IN ('pending', 'failed') AND attempts < ?"
                    " AND received_at >= ?"
                    " ORDER BY received_at LIMIT ?",
                    (MAX_ATTEMPTS, now - MAX_REPLAY_AGE_SECONDS, max(1, int(limit))),
                ).fetchall()
            )

    def pending_count(self) -> int:
        with self._lock:
            conn = self._existing()
            if conn is None:
                return 0
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM inbound_message"
                    " WHERE status IN ('pending', 'failed') AND attempts < ?"
                    " AND received_at >= ?",
                    (MAX_ATTEMPTS, time.time() - MAX_REPLAY_AGE_SECONDS),
                ).fetchone()[0]
            )

    # ── Maintenance ────────────────────────────────────

    def _prune(self, conn: sqlite3.Connection, now: float) -> None:
        conn.execute(
            "DELETE FROM inbound_message WHERE status = 'done' AND updated_at <= ?",
            (now - DONE_RETENTION_SECONDS,),
        )
        total = int(conn.execute("SELECT COUNT(*) FROM inbound_message").fetchone()[0])
        if total <= MAX_ROWS:
            return
        # Only delivered rows are expendable; a pending or failed row is the
        # only copy of a message the provider will not send again.
        conn.execute(
            "DELETE FROM inbound_message WHERE message_sid IN ("
            " SELECT message_sid FROM inbound_message WHERE status = 'done'"
            " ORDER BY received_at LIMIT ?)",
            (total - MAX_ROWS,),
        )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


_inbox: InboundInbox | None = None


def get_inbox() -> InboundInbox:
    """The process-wide inbox; the file is created on the first stored message."""

    global _inbox
    if _inbox is None:
        _inbox = InboundInbox()
    return _inbox

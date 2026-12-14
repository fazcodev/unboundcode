"""Schema and connection setup for ``memory_v3.db``.

The schema is the one executed in the architecture plan (section 5). It is a
new, disposable index: repository Markdown files stay the source of truth for
project facts, and the user database holds global facts.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 3

DDL = """
CREATE TABLE IF NOT EXISTS memory (
  id INTEGER PRIMARY KEY,
  uid TEXT NOT NULL,
  origin TEXT NOT NULL DEFAULT 'user' CHECK (origin IN ('repo','user')),
  repo_path TEXT,
  version_hash TEXT,
  type TEXT NOT NULL CHECK (type IN ('decision','convention','gotcha','fact','preference')),
  scope TEXT NOT NULL CHECK (scope IN ('global','project','file')),
  project_path TEXT,
  file_path TEXT,
  subject TEXT NOT NULL,
  predicate TEXT,
  content TEXT NOT NULL,
  rationale TEXT,
  search_terms TEXT,
  tags TEXT NOT NULL DEFAULT '[]',
  importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
  confidence REAL NOT NULL DEFAULT 0.8 CHECK (confidence BETWEEN 0 AND 1),
  feedback_delta REAL NOT NULL DEFAULT 0 CHECK (feedback_delta BETWEEN -1 AND 1),
  pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0,1)),
  status TEXT NOT NULL DEFAULT 'active'
    CHECK (status IN ('pending','active','needs_review','superseded','archived')),
  superseded_by INTEGER REFERENCES memory(id) ON DELETE SET NULL,
  valid_from TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  valid_to TEXT,
  created_by TEXT NOT NULL DEFAULT 'agent',
  content_hash TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  last_used_at TEXT,
  use_count INTEGER NOT NULL DEFAULT 0,
  CHECK ((scope = 'global' AND project_path IS NULL)
      OR (scope IN ('project','file') AND project_path IS NOT NULL)),
  CHECK (scope <> 'file' OR file_path IS NOT NULL),
  CHECK (origin <> 'repo' OR (repo_path IS NOT NULL AND version_hash IS NOT NULL)),
  CHECK (origin <> 'repo' OR scope IN ('project','file'))
);

CREATE UNIQUE INDEX IF NOT EXISTS memory_hash_live ON memory(content_hash)
  WHERE origin = 'user' AND status IN ('pending','active','needs_review');
CREATE INDEX IF NOT EXISTS memory_hash_idx ON memory(content_hash, status);
CREATE UNIQUE INDEX IF NOT EXISTS memory_repo_version ON memory(project_path, uid, version_hash)
  WHERE origin = 'repo';
CREATE UNIQUE INDEX IF NOT EXISTS memory_uid_user ON memory(uid)
  WHERE origin = 'user';
CREATE INDEX IF NOT EXISTS memory_scope_idx ON memory(scope, project_path, status);
CREATE INDEX IF NOT EXISTS memory_subject_idx ON memory(subject, predicate, status);
CREATE INDEX IF NOT EXISTS memory_status_idx ON memory(status, updated_at);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
  content, subject, predicate, rationale, tags, search_terms,
  content='memory', content_rowid='id',
  tokenize="unicode61 tokenchars '_'"
);

CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory BEGIN
  INSERT INTO memory_fts(rowid, content, subject, predicate, rationale, tags, search_terms)
  VALUES (new.id, new.content, new.subject, new.predicate, new.rationale, new.tags, new.search_terms);
END;

CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memory BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, content, subject, predicate, rationale, tags, search_terms)
  VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.rationale, old.tags, old.search_terms);
END;

CREATE TRIGGER IF NOT EXISTS memory_au
AFTER UPDATE OF content, subject, predicate, rationale, tags, search_terms ON memory BEGIN
  INSERT INTO memory_fts(memory_fts, rowid, content, subject, predicate, rationale, tags, search_terms)
  VALUES ('delete', old.id, old.content, old.subject, old.predicate, old.rationale, old.tags, old.search_terms);
  INSERT INTO memory_fts(rowid, content, subject, predicate, rationale, tags, search_terms)
  VALUES (new.id, new.content, new.subject, new.predicate, new.rationale, new.tags, new.search_terms);
END;

CREATE TABLE IF NOT EXISTS memory_embedding (
  memory_id INTEGER PRIMARY KEY REFERENCES memory(id) ON DELETE CASCADE,
  model TEXT NOT NULL,
  dim INTEGER NOT NULL,
  vec BLOB NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS memory_embedding_model ON memory_embedding(model, dim);

CREATE TABLE IF NOT EXISTS memory_source (
  memory_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  worktree_path TEXT NOT NULL DEFAULT '',
  path TEXT NOT NULL,
  blob_hash TEXT,
  file_size INTEGER,
  file_mtime_ns INTEGER,
  line_start INTEGER NOT NULL DEFAULT 0,
  line_end INTEGER NOT NULL DEFAULT 0,
  last_seen_at TEXT,
  PRIMARY KEY (memory_id, worktree_path, path, line_start, line_end)
);

CREATE TABLE IF NOT EXISTS memory_link (
  source_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  target_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  rel TEXT NOT NULL CHECK (rel IN ('supersedes','related_to','depends_on','caused_by','derived_from')),
  strength REAL NOT NULL DEFAULT 1.0,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  PRIMARY KEY (source_id, target_id, rel)
);

CREATE TABLE IF NOT EXISTS memory_event (
  id INTEGER PRIMARY KEY,
  memory_id INTEGER REFERENCES memory(id) ON DELETE SET NULL,
  event TEXT NOT NULL,
  actor TEXT,
  session_id TEXT,
  data TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS memory_use (
  id INTEGER PRIMARY KEY,
  memory_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  session_id TEXT,
  turn INTEGER,
  rank INTEGER,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS memory_use_idx ON memory_use(memory_id, created_at);

CREATE TABLE IF NOT EXISTS memory_session (
  session_id TEXT PRIMARY KEY,
  started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS memory_session_started ON memory_session(started_at);

CREATE TABLE IF NOT EXISTS memory_extract_cursor (
  session_key TEXT PRIMARY KEY,
  message_count INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS job_queue (
  id INTEGER PRIMARY KEY,
  key TEXT UNIQUE,
  kind TEXT NOT NULL,
  payload TEXT NOT NULL,
  project_id TEXT,
  model TEXT,
  status TEXT NOT NULL DEFAULT 'pending'
    CHECK (status IN ('pending','running','done','failed')),
  tries INTEGER NOT NULL DEFAULT 0,
  max_tries INTEGER NOT NULL DEFAULT 3,
  run_after TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  locked_at TEXT,
  last_error TEXT,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS job_ready_idx ON job_queue(status, run_after);
CREATE INDEX IF NOT EXISTS job_project_idx ON job_queue(project_id, status, created_at);

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS repo_worktree (
  id INTEGER PRIMARY KEY,
  project_path TEXT NOT NULL,
  worktree_path TEXT NOT NULL,
  branch TEXT,
  head TEXT,
  is_main INTEGER NOT NULL DEFAULT 0 CHECK (is_main IN (0,1)),
  last_sync_at TEXT,
  UNIQUE (project_path, worktree_path)
);

CREATE TABLE IF NOT EXISTS repo_file (
  project_path TEXT NOT NULL,
  worktree_path TEXT NOT NULL,
  uid TEXT NOT NULL,
  memory_id INTEGER NOT NULL REFERENCES memory(id) ON DELETE CASCADE,
  rel_path TEXT NOT NULL,
  file_hash TEXT NOT NULL,
  indexed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  PRIMARY KEY (project_path, worktree_path, rel_path),
  UNIQUE (project_path, worktree_path, uid),
  FOREIGN KEY (project_path, worktree_path)
    REFERENCES repo_worktree(project_path, worktree_path) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS repo_file_memory ON repo_file(memory_id);
"""

REQUIRED_TABLES = frozenset(
    {
        "memory",
        "memory_fts",
        "memory_embedding",
        "memory_source",
        "memory_link",
        "memory_event",
        "memory_use",
        "memory_session",
        "memory_extract_cursor",
        "job_queue",
        "meta",
        "repo_worktree",
        "repo_file",
    }
)

REQUIRED_TRIGGERS = frozenset({"memory_ai", "memory_ad", "memory_au"})

META_DEFAULTS = {
    "schema_version": str(SCHEMA_VERSION),
    "repo_format": "1",
    "embed_model": "",
    "embed_dim": "0",
}


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with the per-connection pragmas from section 5.1."""

    path = Path(db_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(path),
        timeout=5.0,
        isolation_level=None,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.OperationalError:
        # A read-only or in-memory database keeps its existing journal mode.
        pass
    return conn


def initialize(conn: sqlite3.Connection) -> None:
    """Create the schema and seed metadata; safe to call on every start."""

    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, SCHEMA_VERSION):
        raise RuntimeError(
            f"memory_v3.db has schema version {version}; this build expects {SCHEMA_VERSION}"
        )
    conn.executescript(DDL)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    for key, value in META_DEFAULTS.items():
        conn.execute("INSERT OR IGNORE INTO meta(key, value) VALUES (?, ?)", (key, value))
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
        (str(SCHEMA_VERSION),),
    )


def missing_objects(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Return missing tables, triggers, and indexes, for ``memory doctor``."""

    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }
    triggers = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    }
    indexes = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
    }
    expected_indexes = {
        "memory_hash_live",
        "memory_hash_idx",
        "memory_repo_version",
        "memory_uid_user",
        "memory_scope_idx",
        "memory_subject_idx",
        "memory_status_idx",
        "memory_embedding_model",
        "memory_use_idx",
        "job_ready_idx",
        "job_project_idx",
        "repo_file_memory",
    }
    return {
        "tables": sorted(REQUIRED_TABLES - tables),
        "triggers": sorted(REQUIRED_TRIGGERS - triggers),
        "indexes": sorted(expected_indexes - indexes),
    }


def fts5_available(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("SELECT rowid FROM memory_fts LIMIT 0").fetchall()
    except sqlite3.OperationalError:
        return False
    return True


def schema_ok(conn: sqlite3.Connection) -> bool:
    missing = missing_objects(conn)
    return not any(missing.values())

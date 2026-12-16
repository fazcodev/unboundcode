"""Transfer and index-rebuild helpers.

``promote`` writes the reviewable file first and then promotes the index row
in place, so a project fact is never left as a DB-only duplicate.  Export/import
is a small JSONL stream; it never loads the whole index into memory, and
``doctor --reindex`` rebuilds repo facts from the tracked files.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, TextIO

from unboundcode.memstore import repo, repo_sync
from unboundcode.memstore.models import (
    Fact,
    FactScope,
    FactStatus,
    FactType,
    MemoryError,
    SourceRef,
)
from unboundcode.memstore.store import MemoryStoreV3, _row_to_fact
from unboundcode.memstore.util import (
    content_hash,
    normalize_path,
    normalize_text,
    path_key,
    repo_relative,
    search_terms_for,
    utcnow_iso,
)

if TYPE_CHECKING:
    from unboundcode.memstore.service import MemoryService

EXPORT_FORMAT = "unboundcode-memory"
EXPORT_VERSION = 1
BATCH_SIZE = 200
MAX_REPORT_ERRORS = 50

_REF_RELS = {
    "supersedes",
    "related_to",
    "related",
    "depends_on",
    "caused_by",
    "derived_from",
}


def _project_path(value: Any) -> str | None:
    """Normalize a project path without requiring it to exist."""

    text = str(value or "").strip()
    if not text:
        return None
    if os.path.isabs(text) or (len(text) > 1 and text[1] == ":"):
        try:
            return normalize_path(text)
        except OSError:
            return text.replace("\\", "/").rstrip("/")
    return text.replace("\\", "/").rstrip("/")


def migrated_timestamp(value: Any) -> str | None:
    """Return the engine's fixed-width UTC text for an old timestamp."""

    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        try:
            moment = datetime.fromtimestamp(float(value), timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            try:
                moment = datetime.fromtimestamp(float(text), timezone.utc)
            except (OverflowError, OSError, ValueError):
                return None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── Backup ─────────────────────────────────────────────────────────────────


def backup_database(
    db_path: str | Path, *, backup_dir: str | Path | None = None
) -> dict[str, Any]:
    """Copy one SQLite file with ``VACUUM INTO`` and verify the copy."""

    source = Path(db_path).expanduser()
    if str(source) == ":memory:" or not source.exists():
        return {"created": False, "path": None, "bytes": 0, "integrity": None}
    directory = (
        Path(backup_dir).expanduser()
        if backup_dir is not None
        else source.parent / "backups"
    )
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    target = directory / f"{source.stem}-{stamp}.db"
    counter = 1
    while target.exists():
        target = directory / f"{source.stem}-{stamp}-{counter}.db"
        counter += 1
    conn = sqlite3.connect(str(source), timeout=10.0)
    try:
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("VACUUM INTO ?", (str(target),))
    finally:
        conn.close()
    check = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    try:
        integrity = check.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        check.close()
    if integrity != "ok":
        raise MemoryError(
            "BACKUP_FAILED",
            f"backup integrity check failed for {target}: {integrity}",
        )
    return {
        "created": True,
        "path": str(target),
        "bytes": target.stat().st_size,
        "integrity": integrity,
    }


# ── Import ─────────────────────────────────────────────────────────────────


def _clean_tags(tags: Iterable[str]) -> list[str]:
    cleaned: list[str] = []
    for tag in tags:
        value = str(tag).strip().lower()
        if value and value not in cleaned:
            cleaned.append(value[:64])
    return cleaned[:20]


# ── Repo export ────────────────────────────────────────────────────────────


def _project_matches(value: str | None, project: str) -> bool:
    return bool(value) and path_key(value) == path_key(project)


def to_repo(
    service: MemoryService,
    *,
    dry_run: bool = False,
    backup: bool = True,
) -> dict[str, Any]:
    """Export active project facts from the local index into fact files."""

    store = service.store
    target = service.repo
    if not target.initialized:
        raise MemoryError(
            "REPO_NOT_INITIALIZED",
            "repo memory is not initialized; run `unboundcode memory init --repo`",
        )
    rows = store.fetchall(
        "SELECT * FROM memory WHERE origin = 'user' "
        "AND scope IN ('project','file') AND status = 'active' ORDER BY id"
    )
    candidates = [
        _row_to_fact(row)
        for row in rows
        if _project_matches(row["project_path"], service.project_path)
    ]
    report: dict[str, Any] = {
        "dry_run": dry_run,
        "initialized": True,
        "candidates": len(candidates),
        "exported": 0,
        "skipped": 0,
        "files": [],
        "errors": [],
        "backup": None,
    }
    if dry_run:
        for fact in candidates:
            repo_fact = repo.RepoFact.from_fact(
                fact, sources=[source.path for source in store.sources(fact.id)]
            )
            try:
                repo.render_bytes(repo_fact, max_bytes=target.max_file_bytes)
            except MemoryError as error:
                report["errors"].append({"uid": fact.uid, "message": str(error)})
            else:
                report["exported"] += 1
        report["would_export"] = report["exported"]
        report["exported"] = 0
        report["ok"] = not report["errors"]
        return report

    if backup:
        report["backup"] = backup_database(service.db_path)
    migrator = repo_sync.RepoStore(
        store,
        project_path=target.project_path,
        worktree_path=target.worktree_path,
        memory_dir=target.memory_dir,
        max_file_bytes=target.max_file_bytes,
        require_sources=False,
    )
    for fact in candidates:
        try:
            repo_fact = repo.RepoFact.from_fact(
                fact, sources=[source.path for source in store.sources(fact.id)]
            )
            rel = _promote_fact(store, migrator, fact, repo_fact)
        except (MemoryError, sqlite3.IntegrityError, ValueError) as error:
            if len(report["errors"]) < MAX_REPORT_ERRORS:
                report["errors"].append({"uid": fact.uid, "message": str(error)})
            report["skipped"] += 1
            continue
        report["exported"] += 1
        report["files"].append(rel)
    report["ok"] = not report["errors"]
    return report


def _promote_fact(
    store: MemoryStoreV3,
    target: repo_sync.RepoStore,
    fact: Fact,
    repo_fact: repo.RepoFact,
) -> str:
    """Write the file, then promote the row and record presence."""

    rel = target.fact_rel_path(repo_fact.uid)
    target.ensure_repo_target(rel)
    data = repo.render_bytes(repo_fact, max_bytes=target.max_file_bytes)
    parsed = repo.parse(data, path=rel)
    duplicate = store.fetchone(
        "SELECT id FROM memory WHERE origin = 'repo' AND project_path = ? "
        "AND uid = ? AND version_hash = ?",
        (target.project_path, fact.uid, parsed.version_hash),
    )
    repo.atomic_write(target.root / rel, data)
    if duplicate is not None:
        # A prior sync already indexed this version. Keep the source row as an
        # archived audit entry; presence points at the existing version row.
        now = utcnow_iso()
        store.update(fact.id, status=FactStatus.ARCHIVED.value, valid_to=now)
        store.add_event(
            fact.id,
            "migrated",
            actor="migration",
            data={"to": "repo", "path": rel, "duplicate": True},
        )
        indexed = target.index_file(rel, data, fact=parsed)
    else:
        store.promote_to_repo(
            fact.id, repo_path=rel, version_hash=parsed.version_hash
        )
        indexed = target.index_file(rel, data, fact=parsed)
        store.add_event(
            indexed.id,
            "migrated",
            actor="migration",
            data={"to": "repo", "path": rel},
        )
    return rel


# ── JSONL export/import ────────────────────────────────────────────────────


def _fact_record(fact: Fact, sources: list[SourceRef]) -> dict[str, Any]:
    return {
        "record": "fact",
        "uid": fact.uid,
        "origin": fact.origin,
        "repo_path": fact.repo_path,
        "version_hash": fact.version_hash,
        "type": fact.type,
        "scope": fact.scope,
        "project_path": fact.project_path,
        "file_path": fact.file_path,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "content": fact.content,
        "rationale": fact.rationale,
        "search_terms": fact.search_terms,
        "tags": list(fact.tags),
        "importance": fact.importance,
        "confidence": fact.confidence,
        "feedback_delta": fact.feedback_delta,
        "pinned": fact.pinned,
        "status": fact.status,
        "created_by": fact.created_by,
        "content_hash": fact.content_hash,
        "valid_from": fact.valid_from,
        "valid_to": fact.valid_to,
        "created_at": fact.created_at,
        "updated_at": fact.updated_at,
        "last_used_at": fact.last_used_at,
        "use_count": fact.use_count,
        "sources": [
            {
                "path": source.path,
                "worktree_path": source.worktree_path,
                "line_start": source.line_start,
                "line_end": source.line_end,
            }
            for source in sources
        ],
    }


def write_export(
    service: MemoryService,
    out: TextIO,
    *,
    project_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stream the index to JSONL without reading the whole table."""

    store = service.store
    project = normalize_path(project_path) if project_path else None
    counts = {"facts": 0, "links": 0, "bytes": 0}

    def write(record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
        out.write(line + "\n")
        counts["bytes"] += len(line.encode("utf-8")) + 1

    write(
        {
            "record": "header",
            "format": EXPORT_FORMAT,
            "version": EXPORT_VERSION,
            "exported_at": utcnow_iso(),
            "project_path": project,
        }
    )

    last_id = 0
    while True:
        rows = store.fetchall(
            "SELECT * FROM memory WHERE id > ? ORDER BY id LIMIT ?",
            (last_id, BATCH_SIZE),
        )
        if not rows:
            break
        for row in rows:
            last_id = int(row["id"])
            fact = _row_to_fact(row)
            if project is not None and fact.scope != FactScope.GLOBAL.value:
                if not _project_matches(fact.project_path, project):
                    continue
            write(_fact_record(fact, store.sources(fact.id)))
            counts["facts"] += 1

    last_rowid = 0
    while True:
        rows = store.fetchall(
            """
            SELECT l.rowid AS rid, s.uid AS source_uid, t.uid AS target_uid,
                   l.rel, l.strength, s.scope AS source_scope,
                   s.project_path AS source_project
            FROM memory_link l
            JOIN memory s ON s.id = l.source_id
            JOIN memory t ON t.id = l.target_id
            WHERE l.rowid > ? ORDER BY l.rowid LIMIT ?
            """,
            (last_rowid, BATCH_SIZE),
        )
        if not rows:
            break
        for row in rows:
            last_rowid = int(row["rid"])
            if project is not None and row["source_scope"] != FactScope.GLOBAL.value:
                if not _project_matches(row["source_project"], project):
                    continue
            write(
                {
                    "record": "link",
                    "source_uid": row["source_uid"],
                    "target_uid": row["target_uid"],
                    "rel": row["rel"],
                    "strength": float(row["strength"]),
                }
            )
            counts["links"] += 1

    service.store.add_event(
        None,
        "exported",
        actor="user",
        data={"facts": counts["facts"], "links": counts["links"]},
    )
    counts["ok"] = True
    return counts


def export_path(
    service: MemoryService,
    path: str | Path,
    *,
    project_path: str | Path | None = None,
) -> dict[str, Any]:
    if str(path) == "-":
        return write_export(service, sys.stdout, project_path=project_path)
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        report = write_export(service, handle, project_path=project_path)
    report["path"] = str(target)
    return report


def _record_values(service: MemoryService, record: dict[str, Any]) -> dict[str, Any]:
    """Validate one fact record; never trust the exported hashes."""

    try:
        fact_type = FactType(str(record.get("type") or "")).value
        scope = FactScope(str(record.get("scope") or "")).value
        status = FactStatus(str(record.get("status") or "active")).value
    except ValueError as error:
        raise ValueError(f"invalid type, scope, or status: {error}") from error
    uid = str(record.get("uid") or "").strip()
    if not uid or "/" in uid or "\\" in uid or uid in (".", ".."):
        raise ValueError("uid is empty or unsafe")
    content = normalize_text(str(record.get("content") or ""))
    if not content:
        raise ValueError("content is empty")
    from unboundcode.memstore.secrets import scan

    if scan(content) or scan(str(record.get("subject") or "")) or scan(
        str(record.get("rationale") or "")
    ):
        raise ValueError("SECRET_DETECTED")
    tags_value = record.get("tags")
    if tags_value is None:
        tags_value = []
    if not isinstance(tags_value, list):
        raise ValueError("tags must be a list")
    tags = _clean_tags(tags_value)

    if scope == FactScope.GLOBAL.value:
        project_path = None
        file_path = None
    else:
        project_path = _project_path(record.get("project_path")) or service.project_path
        if not project_path:
            raise ValueError(f"scope={scope} requires a project path")
        file_path = None
        if scope == FactScope.FILE.value:
            raw = str(record.get("file_path") or "").strip()
            if not raw:
                raise ValueError("scope=file requires a file path")
            try:
                file_path = repo_relative(raw)
            except ValueError as error:
                raise ValueError(str(error)) from error

    subject = str(record.get("subject") or "").strip()[:160]
    if not subject:
        subject = tags[0] if tags else "imported"
    predicate = str(record.get("predicate") or "").strip() or None
    source_items = record.get("sources")
    if source_items is None:
        source_items = []
    if not isinstance(source_items, list):
        raise ValueError("sources must be a list")
    sources: list[str] = []
    if scope != FactScope.GLOBAL.value:
        for item in source_items:
            raw = item.get("path") if isinstance(item, dict) else item
            try:
                path = repo_relative(str(raw or ""))
            except ValueError as error:
                raise ValueError(str(error)) from error
            if path not in sources:
                sources.append(path)
    created = migrated_timestamp(record.get("created_at")) or utcnow_iso()
    updated = migrated_timestamp(record.get("updated_at")) or created
    return {
        "uid": uid,
        "type": fact_type,
        "scope": scope,
        "status": status,
        "project_path": project_path,
        "file_path": file_path,
        "subject": subject,
        "predicate": predicate,
        "content": content,
        "rationale": str(record.get("rationale") or "").strip() or None,
        "tags": tags,
        "importance": max(1, min(5, int(record.get("importance") or 3))),
        "confidence": max(0.0, min(1.0, float(record.get("confidence") or 0.8))),
        "created_by": str(record.get("created_by") or "migration")[:40],
        "content_hash": content_hash(
            scope=scope,
            project_path=project_path,
            file_path=file_path,
            type=fact_type,
            subject=subject,
            predicate=predicate,
            content=content,
        ),
        "created_at": created,
        "updated_at": updated,
        "valid_from": migrated_timestamp(record.get("valid_from")) or created,
        "valid_to": migrated_timestamp(record.get("valid_to")),
        "sources": sources,
    }


def _insert_import(
    service: MemoryService, values: dict[str, Any], *, dry_run: bool
) -> tuple[Fact | None, str | None]:
    store = service.store
    if store.fetchone("SELECT 1 FROM memory WHERE uid = ? LIMIT 1", (values["uid"],)):
        return None, "exists"
    if store.find_live_by_hash(values["content_hash"]) is not None:
        return None, "duplicate"
    if dry_run:
        return None, None
    fact = store.insert_fact(
        uid=values["uid"],
        type=values["type"],
        scope=values["scope"],
        project_path=values["project_path"],
        file_path=values["file_path"],
        subject=values["subject"],
        predicate=values["predicate"],
        content=values["content"],
        rationale=values["rationale"],
        content_hash=values["content_hash"],
        search_terms=search_terms_for(
            values["content"], values["subject"], values["predicate"]
        ),
        tags=values["tags"],
        importance=values["importance"],
        confidence=values["confidence"],
        status=values["status"],
        created_by=values["created_by"],
        valid_from=values["valid_from"],
        created_at=values["created_at"],
        updated_at=values["updated_at"],
    )
    if values["valid_to"]:
        fact = store.update(fact.id, valid_to=values["valid_to"])
    for path in values["sources"]:
        store.add_source(
            fact.id, SourceRef(path=path, worktree_path=service.worktree_path)
        )
    store.add_event(fact.id, "created", actor="import", data={"record": "fact"})
    return fact, None


def import_stream(
    service: MemoryService,
    lines: Iterable[str],
    *,
    dry_run: bool = False,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    """Import JSONL records line by line, batching writes."""

    report: dict[str, Any] = {
        "dry_run": dry_run,
        "imported": 0,
        "skipped": 0,
        "skipped_reasons": {},
        "errors": [],
        "links": 0,
        "global_facts": 0,
        "records": 0,
        "bytes": 0,
        "ok": True,
    }
    pending: list[dict[str, Any]] = []
    pending_links: list[tuple[int, dict[str, Any]]] = []
    size = max(1, min(int(batch_size), 1000))
    must_import: set[str] = set()
    must_import_hashes: set[str] = set()

    def flush() -> None:
        if not pending:
            return
        if dry_run:
            for values in pending:
                if (
                    values["uid"] in must_import
                    or values["content_hash"] in must_import_hashes
                ):
                    report["skipped"] += 1
                    report["skipped_reasons"]["duplicate"] = (
                        report["skipped_reasons"].get("duplicate", 0) + 1
                    )
                    continue
                fact, reason = _insert_import(service, values, dry_run=True)
                if reason is None:
                    report["imported"] += 1
                    must_import.add(values["uid"])
                    must_import_hashes.add(values["content_hash"])
                else:
                    report["skipped"] += 1
                    report["skipped_reasons"][reason] = (
                        report["skipped_reasons"].get(reason, 0) + 1
                    )
        else:
            with service.store.transaction():
                for values in pending:
                    try:
                        fact, reason = _insert_import(service, values, dry_run=False)
                    except (MemoryError, sqlite3.IntegrityError, ValueError) as error:
                        report["skipped"] += 1
                        if len(report["errors"]) < MAX_REPORT_ERRORS:
                            report["errors"].append(
                                {"uid": values.get("uid", "?"), "message": str(error)}
                            )
                        continue
                    if fact is None:
                        report["skipped"] += 1
                        report["skipped_reasons"][reason or "skipped"] = (
                            report["skipped_reasons"].get(reason or "skipped", 0) + 1
                        )
                    else:
                        report["imported"] += 1
        pending.clear()

    for line_number, raw in enumerate(lines, start=1):
        if not raw or not raw.strip():
            continue
        report["bytes"] += len(raw.encode("utf-8"))
        report["records"] += 1
        try:
            record = json.loads(raw)
        except (TypeError, ValueError) as error:
            if len(report["errors"]) < MAX_REPORT_ERRORS:
                report["errors"].append(
                    {"line": line_number, "message": f"invalid JSON: {error}"}
                )
            continue
        if not isinstance(record, dict):
            continue
        kind = record.get("record")
        if kind == "header":
            try:
                version = int(record.get("version") or 0)
            except (TypeError, ValueError):
                version = 0
            if record.get("format") != EXPORT_FORMAT or version > EXPORT_VERSION:
                if len(report["errors"]) < MAX_REPORT_ERRORS:
                    report["errors"].append(
                        {
                            "line": line_number,
                            "message": (
                                f"unsupported export format "
                                f"{record.get('format')!r} version {version}"
                            ),
                        }
                    )
            continue
        if kind == "link":
            pending_links.append((line_number, record))
            continue
        if kind != "fact":
            continue
        try:
            values = _record_values(service, record)
        except (TypeError, ValueError) as error:
            if len(report["errors"]) < MAX_REPORT_ERRORS:
                report["errors"].append({"line": line_number, "message": str(error)})
            continue
        if str(values.get("scope") or "") == "global":
            report["global_facts"] += 1
        pending.append(values)
        if len(pending) >= size:
            flush()
    flush()

    for line_number, record in pending_links:
        source_uid = str(record.get("source_uid") or "").strip()
        target_uid = str(record.get("target_uid") or "").strip()
        if not source_uid or not target_uid:
            if len(report["errors"]) < MAX_REPORT_ERRORS:
                report["errors"].append(
                    {"line": line_number, "message": "link requires both uids"}
                )
            continue
        source = service.store.fetchone(
            "SELECT id FROM memory WHERE uid = ? LIMIT 1", (source_uid,)
        )
        target = service.store.fetchone(
            "SELECT id FROM memory WHERE uid = ? LIMIT 1", (target_uid,)
        )
        if source is None or target is None:
            if dry_run and source_uid in must_import and target_uid in must_import:
                report["links"] += 1
            continue
        rel = str(record.get("rel") or "related_to").lower()
        if rel not in _REF_RELS:
            rel = "related_to"
        if rel == "related":
            rel = "related_to"
        if not dry_run:
            service.store.add_link(
                int(source["id"]),
                int(target["id"]),
                rel,
                strength=max(0.0, min(1.0, float(record.get("strength") or 1.0))),
            )
        report["links"] += 1

    report["ok"] = not report["errors"]
    if not dry_run:
        service.store.add_event(
            None,
            "imported",
            actor="user",
            data={
                "imported": report["imported"],
                "skipped": report["skipped"],
                "links": report["links"],
            },
        )
    return report


def import_path(
    service: MemoryService,
    path: str | Path,
    *,
    dry_run: bool = False,
    batch_size: int = BATCH_SIZE,
) -> dict[str, Any]:
    if str(path) == "-":
        return import_stream(service, sys.stdin, dry_run=dry_run, batch_size=batch_size)
    source = Path(path).expanduser()
    with source.open("r", encoding="utf-8") as handle:
        report = import_stream(service, handle, dry_run=dry_run, batch_size=batch_size)
    report["path"] = str(source)
    return report


# ── Reindex ────────────────────────────────────────────────────────────────


def reindex_repo(service: MemoryService, *, backup: bool = True) -> dict[str, Any]:
    """Drop and rebuild repo-origin index rows from every registered checkout."""

    target = service.repo
    if not target.available or not target.initialized:
        raise MemoryError(
            "REPO_NOT_INITIALIZED",
            "no initialized .unboundcode/memory directory in this checkout",
        )
    backup_info = backup_database(service.db_path) if backup else None
    registered = [
        str(row["worktree_path"])
        for row in service.store.fetchall(
            "SELECT worktree_path FROM repo_worktree WHERE project_path = ? "
            "ORDER BY is_main DESC, worktree_path",
            (service.project_path,),
        )
    ]
    candidates: list[str] = []
    seen: set[str] = set()
    for path in [service.worktree_path, *registered]:
        key = path_key(path)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(path)

    with service.store.transaction() as conn:
        deleted = conn.execute(
            "DELETE FROM memory WHERE origin = 'repo' AND project_path = ?",
            (service.project_path,),
        ).rowcount
    worktrees: list[dict[str, Any]] = []
    indexed = unchanged = archived = 0
    errors: list[dict[str, Any]] = []
    for path in candidates:
        if not Path(path).is_dir():
            worktrees.append(
                {"worktree_path": path, "available": False, "error": "directory missing"}
            )
            continue
        store = repo_sync.RepoStore(
            service.store,
            project_path=target.project_path,
            worktree_path=path,
            memory_dir=target.memory_dir,
            max_file_bytes=target.max_file_bytes,
        )
        result = store.sync()
        indexed += result.indexed
        unchanged += result.unchanged
        archived += result.archived
        for error in result.errors:
            errors.append({"worktree_path": path, **error})
        for conflict in result.conflicts:
            errors.append(
                {
                    "worktree_path": path,
                    "path": conflict,
                    "code": "REPO_CONFLICT",
                    "message": "fact file contains merge conflict markers",
                }
            )
        worktrees.append(
            {
                "worktree_path": path,
                "available": result.available,
                "initialized": result.initialized,
                "indexed": result.indexed,
                "unchanged": result.unchanged,
                "removed": result.removed,
                "archived": result.archived,
                "duplicates": len(result.duplicates),
                "conflicts": list(result.conflicts),
                "errors": list(result.errors),
            }
        )
    service.store.rebuild_fts()
    service.store.bump_embed_epoch()
    try:
        service.embed_missing(limit=1000)
    except Exception:  # noqa: BLE001 - vectors are optional after a rebuild
        pass
    return {
        "ok": not errors,
        "deleted": max(0, int(deleted)),
        "worktrees": worktrees,
        "indexed": indexed,
        "unchanged": unchanged,
        "archived": archived,
        "errors": errors,
        "backup": backup_info,
    }


__all__ = [
    "EXPORT_FORMAT",
    "EXPORT_VERSION",
    "backup_database",
    "export_path",
    "import_path",
    "import_stream",
    "migrated_timestamp",
    "reindex_repo",
    "to_repo",
    "write_export",
]

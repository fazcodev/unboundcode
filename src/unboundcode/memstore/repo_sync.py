"""Repository fact files as the source of truth, and the per-checkout index.

The index stores one row per fact *version*; ``repo_file`` records which
version each checkout contains. A branch switch is therefore a presence
change, not a new fact, and a fact that no registered checkout contains is
kept as the newest archived version so a returning file reactivates its uid.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from unboundcode.memstore import repo, secrets
from unboundcode.memstore.models import (
    Fact,
    FactStatus,
    MemoryError,
    SourceRef,
)
from unboundcode.memstore.store import MemoryStoreV3, _row_to_fact
from unboundcode.memstore.util import (
    content_hash,
    file_hash,
    normalize_path,
    search_terms_for,
    utcnow_iso,
)
from unboundcode.worktrees.paths import (
    canonical_project_root,
    is_within,
    path_key,
    safe_rel_path,
)

GIT_TIMEOUT = 15.0
Writer = Callable[[Path, bytes], None]


@dataclass(slots=True)
class SyncReport:
    """The outcome of one repository scan."""

    available: bool = False
    initialized: bool = False
    indexed: int = 0
    unchanged: int = 0
    removed: int = 0
    archived: int = 0
    reactivated: int = 0
    conflicts: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.conflicts

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "initialized": self.initialized,
            "indexed": self.indexed,
            "unchanged": self.unchanged,
            "removed": self.removed,
            "archived": self.archived,
            "reactivated": self.reactivated,
            "conflicts": list(self.conflicts),
            "duplicates": list(self.duplicates),
            "errors": list(self.errors),
            "files": list(self.files),
            "ok": self.ok,
        }


def _digest(data: bytes) -> str:
    return hashlib.blake2b(data).hexdigest()


def _git(
    root: Path, *args: str, input_text: str | None = None
) -> subprocess.CompletedProcess[str] | None:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=root)
    if git is None:
        return None
    try:
        return subprocess.run(
            [git, "-C", str(root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=GIT_TIMEOUT,
            check=False,
            input=input_text,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _git_refs(root: Path) -> tuple[str | None, str | None]:
    completed = _git(root, "rev-parse", "HEAD", "--abbrev-ref", "HEAD")
    if completed is None or completed.returncode != 0:
        return None, None
    lines = completed.stdout.splitlines()
    head = lines[0].strip() if lines else None
    branch = lines[1].strip() if len(lines) > 1 else None
    if branch == "HEAD":
        branch = None
    return head or None, branch or None


def git_ignored(root: str | Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """Return ``path -> ignore rule`` for repo-relative paths git ignores.

    A tracked file is not reported as ignored, which is the behaviour we want:
    once a fact file is committed it is shared even if an old rule matches.
    """

    if not rels:
        return {}
    # ``-z`` avoids CRLF translation on Windows, which would otherwise make
    # git treat ``\r`` as part of the path.
    completed = _git(
        Path(root),
        "check-ignore",
        "-z",
        "--stdin",
        "-v",
        input_text="\0".join(rels) + "\0",
    )
    if completed is None or completed.returncode not in (0, 1):
        return {}
    parts = completed.stdout.split("\0")
    found: dict[str, dict[str, Any]] = {}
    for index in range(0, len(parts) - 3, 4):
        source, line_number, pattern, raw_path = parts[index : index + 4]
        try:
            lineno = int(line_number)
        except ValueError:
            lineno = 0
        path = raw_path.replace("\\", "/")
        found[path] = {
            "path": path,
            "source": source,
            "line": lineno,
            "pattern": pattern,
        }
    return found


def _conflicted(text: str) -> bool:
    has_start = any(line.startswith("<<<<<<< ") for line in text.splitlines())
    has_middle = any(line.startswith("=======") for line in text.splitlines())
    has_end = any(line.startswith(">>>>>>> ") for line in text.splitlines())
    return has_start and has_middle and has_end


def _append_line(path: Path, line: str, writer: Writer | None = None) -> bool:
    try:
        existing = path.read_text(encoding="utf-8")
    except OSError:
        existing = ""
    if line in existing.splitlines():
        return False
    prefix = "" if not existing or existing.endswith("\n") else "\n"
    content = f"{existing}{prefix}{line}\n"
    if writer is not None:
        # Worktree write: the service passes a writer that holds the lock and
        # captures the before-image (plan 6.6).
        writer(path, content.encode("utf-8"))
    else:
        path.write_text(content, encoding="utf-8", newline="")
    return True


def _unignore_memory_dir(
    checkout: Path, memory_dir: str, source: str, writer: Writer | None = None
) -> bool:
    """Replace a directory rule with ``dir/*`` plus a memory re-include."""

    source_path = Path(source)
    if not source_path.is_absolute():
        source_path = checkout / source_path
    try:
        source_path = source_path.resolve()
    except OSError:
        return False
    if not is_within(source_path, checkout) or source_path.name != ".gitignore":
        raise MemoryError(
            "REPO_IGNORED_EXTERNAL",
            f"the ignore rule for {memory_dir} comes from {source}; "
            "edit that file yourself before enabling repo memory",
        )
    cleaned = memory_dir.replace("\\", "/").strip("/")
    base = cleaned.split("/", 1)[0]
    variants = {f"{base}/", base}
    try:
        lines = source_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise MemoryError("REPO_IGNORED", f"cannot read {source_path}: {error}") from error
    changed = False
    output: list[str] = []
    reinclude = f"!{cleaned}/"
    for line in lines:
        if line.strip() in variants:
            output.append(f"{base}/*")
            changed = True
        else:
            output.append(line)
    if not changed:
        return False
    if reinclude not in output:
        output.append(reinclude)
    if writer is not None:
        writer(source_path, ("\n".join(output) + "\n").encode("utf-8"))
    else:
        source_path.write_text("\n".join(output) + "\n", encoding="utf-8", newline="")
    return True


def init_repo(
    project: str | Path,
    *,
    worktree: str | Path | None = None,
    memory_dir: str = repo.DEFAULT_MEMORY_DIR,
    fix_ignore: bool = False,
    writer: Writer | None = None,
) -> dict[str, Any]:
    """Create ``config.toml`` and ``facts/`` without creating a database."""

    write = writer or repo.atomic_write
    checkout = Path(os.path.realpath(str(worktree or project)))
    memory_rel = memory_dir.replace("\\", "/").strip("/")
    config_rel = f"{memory_rel}/{repo.CONFIG_FILE}"
    facts_rel = f"{memory_rel}/{repo.FACTS_DIR}"
    probe = f"{facts_rel}/00000000-0000-0000-0000-000000000000.md"

    ignored = git_ignored(checkout, [config_rel, probe])
    problem = ignored.get(config_rel) or ignored.get(probe)
    gitignore_changed = False
    if problem is not None:
        if not fix_ignore:
            raise MemoryError(
                "REPO_IGNORED",
                f"{config_rel} is ignored by {problem['source']}:{problem['line']}; "
                "run `unboundcode memory init --repo --fix-ignore` or change the rule",
            )
        gitignore_changed = _unignore_memory_dir(
            checkout, memory_rel, str(problem["source"]), writer=writer
        )
        rechecked = git_ignored(checkout, [config_rel, probe])
        problem = rechecked.get(config_rel) or rechecked.get(probe)
        if problem is not None:
            raise MemoryError(
                "REPO_IGNORED",
                f"{config_rel} is still ignored by {problem['source']}:{problem['line']}",
            )

    config_path = checkout / config_rel
    facts_path = checkout / facts_rel
    created = not config_path.exists()
    if created:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        write(config_path, repo.RepoConfig().render().encode("utf-8"))
    facts_path.mkdir(parents=True, exist_ok=True)

    tmp_probe = f"{memory_rel}/{repo.FACTS_DIR}/probe{repo.TMP_SUFFIX}"
    if not git_ignored(checkout, [tmp_probe]):
        gitignore = checkout / ".gitignore"
        if _append_line(gitignore, f"{memory_rel}/*{repo.TMP_SUFFIX}", writer=writer):
            gitignore_changed = True
        if _append_line(gitignore, f"{memory_rel}/**/*{repo.TMP_SUFFIX}", writer=writer):
            gitignore_changed = True

    return {
        "ok": True,
        "repo_root": str(checkout),
        "project_path": normalize_path(canonical_project_root(checkout)),
        "memory_dir": memory_rel,
        "facts_dir": str(facts_path),
        "initialized": True,
        "created": created,
        "gitignore_changed": gitignore_changed,
        "ignored": None,
        "files": [config_rel, f"{facts_rel}/"],
    }


class RepoStore:
    """Read and write one checkout's repository memory files."""

    def __init__(
        self,
        store: MemoryStoreV3,
        *,
        project_path: str | Path,
        worktree_path: str | Path,
        memory_dir: str = repo.DEFAULT_MEMORY_DIR,
        max_file_bytes: int = repo.DEFAULT_MAX_FILE_BYTES,
        require_sources: bool | None = None,
    ) -> None:
        self.store = store
        self.project_path = normalize_path(project_path)
        self.worktree_path = normalize_path(worktree_path)
        self.root = Path(self.worktree_path)
        self.memory_dir = memory_dir.replace("\\", "/").strip("/")
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self._require_sources = require_sources
        self._config: repo.RepoConfig | None = None
        self._ignore_cache: dict[str, dict[str, Any] | None] = {}

    # ── Paths and configuration ────────────────────────────────────────────

    @property
    def memory_path(self) -> Path:
        return self.root / self.memory_dir

    @property
    def facts_path(self) -> Path:
        return self.memory_path / repo.FACTS_DIR

    @property
    def available(self) -> bool:
        return self.memory_path.is_dir()

    @property
    def initialized(self) -> bool:
        return (self.memory_path / repo.CONFIG_FILE).exists()

    @property
    def config(self) -> repo.RepoConfig:
        if self._config is None:
            self._config = repo.load_config(self.memory_path / repo.CONFIG_FILE)
        return self._config

    @property
    def require_sources(self) -> bool:
        if self._require_sources is not None:
            return bool(self._require_sources)
        try:
            return bool(self.config.require_sources)
        except MemoryError:
            return True

    def fact_rel_path(self, uid: str) -> str:
        return repo.fact_rel_path(self.memory_dir, uid)

    def ignore_problem(self, rel_path_value: str | None = None) -> dict[str, Any] | None:
        candidates = (
            [rel_path_value]
            if rel_path_value
            else [
                f"{self.memory_dir}/{repo.CONFIG_FILE}",
                f"{self.memory_dir}/{repo.FACTS_DIR}/probe.md",
            ]
        )
        found = git_ignored(self.root, [str(item) for item in candidates if item])
        for candidate in candidates:
            if candidate and candidate in found:
                return found[candidate]
        return None

    def ensure_repo_target(self, rel_path_value: str) -> None:
        if not self.initialized:
            raise MemoryError(
                "REPO_NOT_INITIALIZED",
                "repo memory is not initialized; run `unboundcode memory init --repo`",
            )
        problem = self.ignore_problem(rel_path_value)
        if problem is not None:
            raise MemoryError(
                "REPO_IGNORED",
                f"{rel_path_value} is ignored by {problem['source']}:{problem['line']}; "
                "a fact saved there would never be shared",
            )

    # ── Worktree registration ──────────────────────────────────────────────

    def register(self) -> None:
        head, branch = _git_refs(self.root)
        is_main = 1 if path_key(self.root) == path_key(self.project_path) else 0
        now = utcnow_iso()
        with self.store.transaction() as conn:
            conn.execute(
                """
                INSERT INTO repo_worktree (
                  project_path, worktree_path, branch, head, is_main, last_sync_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(project_path, worktree_path) DO UPDATE SET
                  branch = excluded.branch,
                  head = excluded.head,
                  is_main = excluded.is_main,
                  last_sync_at = excluded.last_sync_at
                """,
                (self.project_path, self.worktree_path, branch, head, is_main, now),
            )

    def reconcile_worktrees(self) -> dict[str, Any]:
        """Reconcile registered checkouts against ``git worktree list``."""

        git_paths = _git_worktree_paths(Path(self.project_path))
        if not git_paths:
            return {"available": False, "removed": 0, "registered": 0}
        keys = {path_key(path) for path in git_paths}
        registered = self.store.fetchall(
            "SELECT worktree_path FROM repo_worktree WHERE project_path = ?",
            (self.project_path,),
        )
        removed = 0
        registered_keys: set[str] = set()
        for row in registered:
            key = path_key(row["worktree_path"])
            if key not in keys:
                self.remove_worktree(row["worktree_path"])
                removed += 1
            else:
                registered_keys.add(key)
        added = 0
        for path in git_paths:
            key = path_key(path)
            if key in registered_keys:
                continue
            RepoStore(
                self.store,
                project_path=self.project_path,
                worktree_path=path,
                memory_dir=self.memory_dir,
                max_file_bytes=self.max_file_bytes,
            ).register()
            registered_keys.add(key)
            added += 1
        return {"available": True, "removed": removed, "registered": added}

    def remove_worktree(self, worktree_path: str | Path | None = None) -> dict[str, int]:
        """Drop this checkout's presence and source rows, then prune versions."""

        worktree = normalize_path(worktree_path or self.worktree_path)
        with self.store.transaction() as conn:
            files = conn.execute(
                "DELETE FROM repo_file WHERE project_path = ? AND worktree_path = ?",
                (self.project_path, worktree),
            ).rowcount
            sources = conn.execute(
                "DELETE FROM memory_source WHERE worktree_path = ?", (worktree,)
            ).rowcount
            conn.execute(
                "DELETE FROM repo_worktree WHERE project_path = ? AND worktree_path = ?",
                (self.project_path, worktree),
            )
        archived = self._prune_project()
        return {
            "files": max(0, int(files)),
            "sources": max(0, int(sources)),
            "archived": archived,
        }

    # ── Read and write ─────────────────────────────────────────────────────

    def load_fact(self, fact: Fact) -> repo.RepoFact:
        if fact.repo_path:
            path = self.root / fact.repo_path
            try:
                return repo.parse(path.read_bytes(), path=fact.repo_path)
            except FileNotFoundError:
                pass
        return repo.RepoFact.from_fact(
            fact,
            sources=[source.path for source in self.store.sources(fact.id)],
        )

    def write_fact(
        self,
        fact: repo.RepoFact,
        *,
        writer: Writer | None = None,
        validate_sources: bool = True,
    ) -> tuple[Fact, str]:
        """Write the file first, then index it; a failed write stores nothing."""

        rel = self.fact_rel_path(fact.uid)
        self.ensure_repo_target(rel)
        if self.require_sources and not fact.sources:
            raise MemoryError(
                "SOURCES_REQUIRED",
                "this repository requires at least one source path for project facts",
            )
        missing = [
            source
            for source in fact.sources
            if validate_sources and not (self.root / source).is_file()
        ]
        if missing:
            raise MemoryError(
                "SOURCE_NOT_FOUND",
                "source paths must exist in this checkout: " + ", ".join(missing[:5]),
            )
        data = repo.render_bytes(fact, max_bytes=self.max_file_bytes)
        target = self.root / rel
        (writer or repo.atomic_write)(target, data)
        indexed = self.index_file(rel, data)
        return indexed, rel

    def update_fact(
        self,
        fact: Fact,
        *,
        writer: Writer | None = None,
        **changes: Any,
    ) -> Fact:
        loaded = self.load_fact(fact)
        changes.setdefault("updated_at", utcnow_iso())
        updated, _rel = self.write_fact(
            loaded.with_changes(**changes), writer=writer, validate_sources=False
        )
        return updated

    def index_file(
        self,
        rel: str,
        data: bytes | None = None,
        *,
        fact: repo.RepoFact | None = None,
        prune: bool = True,
    ) -> Fact:
        """Index one fact file and point this checkout's presence at it."""

        safe = safe_rel_path(rel)
        prefix = f"{self.memory_dir}/{repo.FACTS_DIR}/"
        if not safe.startswith(prefix) or "/" in safe[len(prefix) :]:
            raise MemoryError("REPO_FORMAT", f"not a fact file path: {rel!r}")
        if data is None:
            data = (self.root / safe).read_bytes()
        fact = fact or repo.parse(data, path=safe)
        digest = _digest(data)
        fact_version = fact.version_hash
        fact_hash = content_hash(
            scope=fact.scope,
            project_path=self.project_path,
            file_path=fact.file_path,
            type=fact.type,
            subject=fact.subject,
            predicate=fact.predicate,
            content=fact.content,
        )
        self.register()
        existing = self.store.fetchone(
            """
            SELECT * FROM memory
            WHERE origin = 'repo' AND project_path = ? AND uid = ? AND version_hash = ?
            """,
            (self.project_path, fact.uid, fact_version),
        )
        reactivated = False
        if existing is None:
            row = self.store.insert_fact(
                uid=fact.uid,
                origin="repo",
                repo_path=safe,
                version_hash=fact_version,
                type=fact.type,
                scope=fact.scope,
                project_path=self.project_path,
                file_path=fact.file_path,
                subject=fact.subject,
                content=fact.content,
                content_hash=fact_hash,
                predicate=fact.predicate,
                rationale=fact.rationale,
                search_terms=search_terms_for(
                    fact.content, fact.subject, fact.predicate
                ),
                tags=fact.tags,
                importance=max(1, min(3, int(fact.importance))),
                confidence=fact.confidence,
                status=fact.status,
                created_by="repo",
                created_at=fact.created_at,
                updated_at=fact.updated_at,
                valid_from=fact.valid_from,
            )
            self.store.add_event(
                row.id,
                "created",
                actor="repo_sync",
                data={"path": safe, "origin": "repo"},
            )
            indexed = row
        else:
            indexed = _row_to_fact(existing)
            updates: dict[str, Any] = {}
            if indexed.repo_path != safe:
                updates["repo_path"] = safe
            if indexed.status != fact.status and indexed.status == FactStatus.ARCHIVED.value:
                updates["status"] = fact.status
                updates["valid_to"] = fact.valid_to
                reactivated = True
            if updates:
                indexed = self.store.update(indexed.id, **updates)
                if reactivated:
                    self.store.add_event(
                        indexed.id,
                        "confirmed",
                        actor="repo_sync",
                        data={"path": safe, "reason": "file returned"},
                    )

        with self.store.transaction() as conn:
            conn.execute(
                """
                DELETE FROM repo_file
                WHERE project_path = ? AND worktree_path = ? AND (uid = ? OR rel_path = ?)
                """,
                (self.project_path, self.worktree_path, fact.uid, safe),
            )
            conn.execute(
                """
                INSERT INTO repo_file (
                  project_path, worktree_path, uid, memory_id, rel_path, file_hash
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (self.project_path, self.worktree_path, fact.uid, indexed.id, safe, digest),
            )
            conn.execute(
                """
                DELETE FROM memory_source
                WHERE worktree_path = ?
                  AND memory_id IN (
                    SELECT id FROM memory WHERE origin = 'repo'
                      AND project_path = ? AND uid = ?
                  )
                """,
                (self.worktree_path, self.project_path, fact.uid),
            )
        for source in fact.sources:
            absolute = self.root / source
            ref = SourceRef(path=source, worktree_path=self.worktree_path)
            try:
                info = absolute.stat()
            except OSError:
                continue
            if not absolute.is_file():
                continue
            ref.file_size = info.st_size
            ref.file_mtime_ns = info.st_mtime_ns
            ref.blob_hash = file_hash(absolute)
            ref.last_seen_at = utcnow_iso()
            self.store.add_source(indexed.id, ref)
        # The presence row just moved, so an older version of this uid that
        # only this checkout held is now unreferenced and can be pruned. A sync
        # passes prune=False and prunes once at the end, not once per file.
        if prune:
            self._prune_project()
        return indexed

    # ── Sync ───────────────────────────────────────────────────────────────

    def sync(self) -> SyncReport:
        report = SyncReport(available=self.available, initialized=self.initialized)
        if not self.available:
            return report
        if not self.initialized:
            report.errors.append(
                {
                    "path": f"{self.memory_dir}/{repo.CONFIG_FILE}",
                    "code": "REPO_NOT_INITIALIZED",
                    "message": "run `unboundcode memory init --repo`",
                }
            )
            return report
        try:
            self.config
        except MemoryError as error:
            report.errors.append(
                {
                    "path": f"{self.memory_dir}/{repo.CONFIG_FILE}",
                    "code": error.code,
                    "message": str(error),
                }
            )
        self.register()

        presence = {
            row["rel_path"]: row
            for row in self.store.fetchall(
                "SELECT * FROM repo_file WHERE project_path = ? AND worktree_path = ?",
                (self.project_path, self.worktree_path),
            )
        }
        seen: set[str] = set()
        seen_uids: set[str] = set()
        for path in sorted(self.facts_path.glob("*.md")):
            rel = f"{self.memory_dir}/{repo.FACTS_DIR}/{path.name}"
            seen.add(rel)
            report.files.append(rel)
            try:
                data = path.read_bytes()
            except OSError as error:
                report.errors.append(
                    {"path": rel, "code": "REPO_READ_FAILED", "message": str(error)}
                )
                continue
            text = data.decode("utf-8", errors="replace")
            if _conflicted(text):
                report.conflicts.append(rel)
                continue
            cached = presence.get(rel)
            if cached is not None and cached["file_hash"] == _digest(data):
                row = self.store.get(int(cached["memory_id"]))
                if row is not None:
                    seen_uids.add(str(cached["uid"]))
                    report.unchanged += 1
                    continue
            try:
                parsed = repo.parse(data, path=rel)
            except MemoryError as error:
                report.errors.append(
                    {"path": rel, "code": error.code, "message": str(error)}
                )
                continue
            if parsed.uid in seen_uids:
                # Two files with one uid are indexed (first by rel path) and
                # reported, never treated as a sync failure.
                report.duplicates.append(rel)
                continue
            seen_uids.add(parsed.uid)
            try:
                self.index_file(rel, data, fact=parsed, prune=False)
            except MemoryError as error:
                report.errors.append(
                    {"path": rel, "code": error.code, "message": str(error)}
                )
                continue
            report.indexed += 1

        removed = [
            (rel, row)
            for rel, row in presence.items()
            if rel not in seen
        ]
        for rel, row in removed:
            with self.store.transaction() as conn:
                conn.execute(
                    "DELETE FROM repo_file "
                    "WHERE project_path = ? AND worktree_path = ? AND rel_path = ?",
                    (self.project_path, self.worktree_path, rel),
                )
            report.removed += 1
        report.archived = self._prune_project()
        self.store.meta_set("last_repo_sync_at", utcnow_iso())
        return report

    def _prune_project(self) -> int:
        """Delete unreferenced versions and archive uids present nowhere."""

        rows = self.store.fetchall(
            "SELECT * FROM memory WHERE origin = 'repo' AND project_path = ? ORDER BY id DESC",
            (self.project_path,),
        )
        if not rows:
            return 0
        present = {
            int(row["memory_id"])
            for row in self.store.fetchall(
                "SELECT memory_id FROM repo_file WHERE project_path = ?",
                (self.project_path,),
            )
        }
        by_uid: dict[str, list[Any]] = {}
        for row in rows:
            by_uid.setdefault(str(row["uid"]), []).append(row)
        archived = 0
        for uid, versions in by_uid.items():
            versions.sort(key=lambda item: int(item["id"]), reverse=True)
            referenced = [row for row in versions if int(row["id"]) in present]
            target = referenced[0] if referenced else versions[0]
            target_id = int(target["id"])
            if not referenced and target["status"] != FactStatus.ARCHIVED.value:
                self.store.update(
                    target_id,
                    status=FactStatus.ARCHIVED.value,
                    valid_to=utcnow_iso(),
                )
                self.store.add_event(
                    target_id,
                    "archived",
                    actor="repo_sync",
                    data={"reason": "absent from every registered worktree"},
                )
                archived += 1
            for row in versions:
                row_id = int(row["id"])
                if row_id == target_id or row_id in present:
                    continue
                self._copy_local_state(row, target_id)
                with self.store.transaction() as conn:
                    conn.execute("DELETE FROM memory WHERE id = ?", (row_id,))
        return archived

    def _copy_local_state(self, source: Any, target_id: int) -> None:
        target = self.store.get(target_id)
        if target is None:
            return
        updates: dict[str, Any] = {}
        if int(source["use_count"]) > target.use_count:
            updates["use_count"] = int(source["use_count"])
        if source["last_used_at"] and (
            not target.last_used_at or str(source["last_used_at"]) > target.last_used_at
        ):
            updates["last_used_at"] = str(source["last_used_at"])
        if bool(source["pinned"]) and not target.pinned:
            updates["pinned"] = True
        if not target.feedback_delta and float(source["feedback_delta"]):
            updates["feedback_delta"] = float(source["feedback_delta"])
        if updates:
            self.store.update(target_id, **updates)
        if str(source["content_hash"]) != target.content_hash:
            return
        embedding = self.store.fetchone(
            "SELECT 1 FROM memory_embedding WHERE memory_id = ?", (target_id,)
        )
        if embedding is not None:
            return
        source_embedding = self.store.fetchone(
            "SELECT 1 FROM memory_embedding WHERE memory_id = ?", (int(source["id"]),)
        )
        if source_embedding is None:
            return
        with self.store.transaction() as conn:
            conn.execute(
                "UPDATE memory_embedding SET memory_id = ? WHERE memory_id = ?",
                (target_id, int(source["id"])),
            )
        self.store.bump_embed_epoch()

    # ── Diagnostics ────────────────────────────────────────────────────────

    def diagnostics(self) -> dict[str, Any]:
        report: dict[str, Any] = {
            "available": self.available,
            "initialized": self.initialized,
            "project_path": self.project_path,
            "worktree_path": self.worktree_path,
            "memory_dir": self.memory_dir,
            "files": 0,
            "parse_errors": [],
            "conflicts": [],
            "duplicate_uids": [],
            "duplicate_hashes": [],
            "missing_sources": [],
            "absolute_paths": [],
            "ignored": [],
            "secret_findings": [],
            "ok": True,
        }
        if not self.available:
            return report
        uids: dict[str, list[str]] = {}
        rel_paths: list[str] = []
        if self.facts_path.is_dir():
            for path in sorted(self.facts_path.glob("*.md")):
                rel = f"{self.memory_dir}/{repo.FACTS_DIR}/{path.name}"
                rel_paths.append(rel)
                report["files"] += 1
                try:
                    data = path.read_bytes()
                except OSError as error:
                    report["parse_errors"].append(
                        {"path": rel, "code": "REPO_READ_FAILED", "message": str(error)}
                    )
                    continue
                if _conflicted(data.decode("utf-8", errors="replace")):
                    report["conflicts"].append(rel)
                    continue
                try:
                    fact = repo.parse(data, path=rel)
                except MemoryError as error:
                    report["parse_errors"].append(
                        {"path": rel, "code": error.code, "message": str(error)}
                    )
                    continue
                uids.setdefault(fact.uid, []).append(rel)
                for source in fact.sources:
                    if not (self.root / source).exists():
                        report["missing_sources"].append(
                            {"uid": fact.uid, "path": source}
                        )
                findings = secrets.scan(
                    " ".join(filter(None, [fact.content, fact.rationale or "", fact.subject]))
                )
                for finding in findings:
                    report["secret_findings"].append(
                        {"path": rel, "kind": finding.kind}
                    )
        for uid, paths in sorted(uids.items()):
            if len(paths) > 1:
                report["duplicate_uids"].append({"uid": uid, "paths": paths})
        duplicate_hashes = self.store.fetchall(
            """
            SELECT content_hash, COUNT(*) AS n FROM memory
            WHERE status IN ('pending','active','needs_review') AND project_path = ?
            GROUP BY content_hash HAVING n > 1
            """,
            (self.project_path,),
        )
        report["duplicate_hashes"] = [dict(row) for row in duplicate_hashes]
        ignored = git_ignored(
            self.root,
            [f"{self.memory_dir}/{repo.CONFIG_FILE}", *rel_paths],
        )
        report["ignored"] = list(ignored.values())
        report["ok"] = not (
            report["parse_errors"]
            or report["conflicts"]
            or report["duplicate_uids"]
            or report["duplicate_hashes"]
            or report["ignored"]
            or report["secret_findings"]
        )
        return report


def _git_worktree_paths(root: Path) -> list[str]:
    completed = _git(root, "worktree", "list", "--porcelain")
    if completed is None or completed.returncode != 0:
        return []
    paths: list[str] = []
    for line in completed.stdout.splitlines():
        if line.startswith("worktree "):
            value = line[len("worktree ") :].strip()
            if value:
                paths.append(normalize_path(value))
    return paths


def on_restored(
    service: Any,
    worktree_path: str | Path | None = None,
    rel_paths: Iterable[str] = (),
) -> dict[str, Any]:
    """Reconcile memory after a checkpoint rewind.

    The memory index follows the working tree: changed fact files are synced,
    sources are rehashed, a repo_sync job is queued for the next turn, and the
    vector epoch is bumped so a cached matrix cannot survive the rewind.
    """

    worktree = normalize_path(worktree_path or service.worktree_path)
    touched = [str(path).replace("\\", "/") for path in rel_paths if str(path)]
    sync_result: dict[str, Any] | None = None
    if service.repo.available:
        target = RepoStore(
            service.store,
            project_path=service.project_path,
            worktree_path=worktree,
            memory_dir=service.repo.memory_dir,
            max_file_bytes=service.repo.max_file_bytes,
        )
        try:
            sync_result = target.sync().to_dict()
        except Exception as error:  # noqa: BLE001 - restore already succeeded
            sync_result = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    try:
        stale = service.staleness(worktree)
    except Exception:  # noqa: BLE001
        stale = []
    service.store.bump_embed_epoch()

    from unboundcode.memstore import jobs

    try:
        project_id = None
        from unboundcode.worktrees.paths import project_id as canonical_project_id

        project_id = canonical_project_id(service.project_path)
    except Exception:
        project_id = None
    job_id = jobs.enqueue(
        service.store,
        "repo_sync",
        {
            "project_path": service.project_path,
            "worktree_path": worktree,
            "rel_paths": touched[:200],
        },
        key=f"repo_sync:{service.project_path}:{worktree}:{utcnow_iso()}",
        project_id=project_id,
    )
    return {
        "worktree_path": worktree,
        "rel_paths": touched,
        "sync": sync_result,
        "stale": stale,
        "job_id": job_id,
    }


def notify_restored(
    worktree_path: str | Path,
    rel_paths: Iterable[str] = (),
    *,
    config: Any | None = None,
) -> dict[str, Any] | None:
    """Build the memory service lazily and run the restore callback."""

    try:
        from unboundcode.config import get_settings
        from unboundcode.runtime import build_memory_service

        settings = get_settings()
        service = build_memory_service(
            config or settings.memory,
            project_path=worktree_path,
            worktree_path=worktree_path,
        )
        try:
            return service.on_restored(worktree_path, rel_paths)
        finally:
            service.close()
    except Exception:
        # Restore is already complete; memory repair is best-effort.
        return None


def notify_worktree_removed(
    project_path: str | Path,
    worktree_path: str | Path,
    branch: str | None = None,
    state: str | None = None,
) -> None:
    """Worktree-removal hook: drop presence, then prune unreferenced rows."""

    try:
        from unboundcode.config import get_settings
        from unboundcode.runtime import build_memory_service

        settings = get_settings()
        service = build_memory_service(
            settings.memory,
            project_path=project_path,
            worktree_path=worktree_path,
        )
        try:
            service.repo.remove_worktree(worktree_path)
            service.repo.reconcile_worktrees()
        finally:
            service.close()
    except Exception:
        # A removal callback must never make worktree cleanup fail.
        pass


def _install_removal_hook() -> None:
    """Register the presence cleanup with the worktree registry once."""

    try:
        from unboundcode.worktrees.registry import WorktreeRegistry

        WorktreeRegistry.on_worktree_removed(notify_worktree_removed)
    except Exception:
        pass


_install_removal_hook()


__all__ = [
    "RepoStore",
    "SyncReport",
    "git_ignored",
    "init_repo",
    "notify_restored",
    "notify_worktree_removed",
    "on_restored",
]

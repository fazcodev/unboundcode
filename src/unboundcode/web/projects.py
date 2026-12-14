"""Read-only project catalog for the dashboard.

The catalog is the one place that may read the session directory and the
index directly; every fact mutation still goes through ``MemoryService``.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from unboundcode.sessions.manager import SessionStore
from unboundcode.worktrees.paths import (
    canonical_project_root,
    path_identifier,
    path_key,
    worktree_entries,
)
from unboundcode.worktrees.registry import WorktreeRegistry

_CATALOG_TTL_SECONDS = 30.0
_BACKGROUND_THRESHOLD = 1_500
_catalog_cache: tuple[Any, float, list[dict[str, Any]]] | None = None
_meta_cache: tuple[float, dict[str, Any]] | None = None
_canonical_cache: dict[str, tuple[float, str]] = {}
_refresh_lock = threading.Lock()
_refresh_thread: threading.Thread | None = None
logger = logging.getLogger(__name__)


class ProjectError(ValueError):
    def __init__(self, message: str, code: str = "PROJECT_REQUIRED"):
        super().__init__(message)
        self.code = code


@dataclass
class Project:
    root: str
    sessions: list[dict[str, Any]] = field(default_factory=list)
    fact_counts: dict[str, int] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)
    stale: bool = False

    @property
    def id(self) -> str:
        return f"p_{path_identifier(self.root)}"

    @property
    def name(self) -> str:
        return Path(self.root).name or self.root

    @property
    def missing(self) -> bool:
        return not Path(self.root).is_dir()

    @property
    def last_used(self) -> float:
        return max(
            (float(row.get("updated_at") or 0) for row in self.sessions),
            default=0.0,
        )


def _iso(timestamp: float | None) -> str | None:
    if not timestamp:
        return None
    return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def _short_path(path: str) -> str:
    """A display label for the picker; never a full outside-home path.

    The detail response is the only place the API returns an absolute root
    (plan 4.1). For a checkout outside the home directory, keep the last two
    components so two projects are still distinguishable without leaking the
    host layout.
    """

    home = str(Path.home())
    if path == home:
        return "~"
    if path.startswith(home + os.sep):
        return "~" + path[len(home) :].replace("\\", "/")
    parts = Path(path).parts
    if len(parts) > 2:
        return "\u2026/" + "/".join(parts[-2:])
    return Path(path).name or path


def _git_root_hint(path: str) -> Path | None:
    """A cheap filesystem hint that *path* is inside a checkout.

    Sessions started in a subdirectory must still map to the repository root.
    Checking the path itself for ``.git`` would split them into their own
    projects, while calling git for every deleted path made a large catalog
    spend minutes in subprocesses.
    """

    candidate = Path(path)
    for parent in (candidate, *candidate.parents):
        if (parent / ".git").exists():
            return parent
        if parent.parent == parent:
            break
    return None


def _is_below(path: str, parent: str) -> bool:
    """String-only containment for already-normalized path keys."""

    if path == parent:
        return True
    return path.startswith(parent if parent.endswith(os.sep) else parent + os.sep)


def _expanded(path: str) -> Path:
    try:
        return Path(path).expanduser()
    except RuntimeError:
        # An unresolvable ~user is just an invalid path, not a catalog crash.
        return Path(path)


def _canonical(path: str) -> str:
    now = time.time()
    cached = _canonical_cache.get(path)
    if cached and now - cached[0] < _CATALOG_TTL_SECONDS:
        return cached[1]
    candidate = _expanded(path)
    expanded = str(candidate)
    hint = _git_root_hint(expanded) if candidate.is_dir() else None
    # Sessions are often started in different subdirectories of one checkout.
    # Cache and resolve by the repository root, not the subdirectory, so git
    # runs once per checkout instead of once per session path (plan 3.3).
    key = str(hint) if hint is not None else expanded
    cached = _canonical_cache.get(key)
    if cached and now - cached[0] < _CATALOG_TTL_SECONDS:
        _canonical_cache[path] = cached
        _canonical_cache[expanded] = cached
        return cached[1]
    if hint is None:
        root = os.path.realpath(expanded)
    else:
        try:
            root = str(canonical_project_root(hint))
        except Exception:
            # Never cache a failing subdirectory as the shared root.
            root = os.path.realpath(hint)
    _canonical_cache[path] = (now, root)
    _canonical_cache[expanded] = (now, root)
    _canonical_cache[key] = (now, root)
    return root


def _managed_worktrees_root() -> Path:
    """The configured worktree directory, never a hard-coded home path."""

    from unboundcode.config import get_settings

    settings = get_settings()
    configured = getattr(settings.worktree, "dir", None)
    return (
        _expanded(str(configured))
        if configured
        else Path(settings.config_dir) / "worktrees"
    )


def _registry_map() -> dict[str, str]:
    """Map every managed checkout (including removed workers) to its project."""

    mapping: dict[str, str] = {}
    try:
        records = WorktreeRegistry.list_all(root=_managed_worktrees_root())
    except Exception:
        return mapping
    for record in records:
        project = _canonical(record.project_path)
        for path in (
            record.project_path,
            record.checkout_path,
            record.integration_worktree,
            *(item.path for item in record.worktrees),
        ):
            if path:
                mapping[os.path.normcase(os.path.realpath(path))] = project
    return mapping


def _catalog_meta() -> dict[str, Any]:
    """Index enrichment: counts, repo staleness, and the last sync stamp."""

    global _meta_cache
    now = time.time()
    if _meta_cache and now - _meta_cache[0] < _CATALOG_TTL_SECONDS:
        return _meta_cache[1]

    result: dict[str, Any] = {
        "counts": {},
        "stale": set(),
        "last_sync": None,
    }
    from unboundcode.runtime import build_memory_service

    service = None
    try:
        service = build_memory_service(project_path=Path.cwd())
        # Global facts never inflate a project row. ``needs_review`` repo facts
        # are the visible signal that the checkout moved under the index.
        rows = service.store.fetchall(
            "SELECT project_path, status, origin, COUNT(*) AS n FROM memory "
            "WHERE project_path IS NOT NULL AND scope IN ('project','file') "
            "GROUP BY project_path, status, origin"
        )
        counts: dict[str, dict[str, int]] = {}
        stale: set[str] = set()
        for row in rows:
            root = _canonical(str(row["project_path"]))
            bucket = counts.setdefault(root, {})
            status = str(row["status"])
            count = int(row["n"])
            bucket[status] = bucket.get(status, 0) + count
            if status == "needs_review" and str(row["origin"]) == "repo":
                stale.add(root)
        result = {
            "counts": counts,
            "stale": stale,
            "last_sync": service.store.meta_get("last_repo_sync_at"),
        }
    except Exception:
        pass
    finally:
        if service is not None:
            service.close()
    _meta_cache = (now, result)
    return result


def invalidate_catalog() -> None:
    global _catalog_cache, _meta_cache
    _catalog_cache = None
    _meta_cache = None


def _session_signature(store: SessionStore) -> tuple[str, int, int] | None:
    """One-stat signature so a new or replaced session invalidates the cache."""

    try:
        stat = store.sessions_dir.stat()
        entries = list(os.scandir(store.sessions_dir))
    except OSError:
        return None
    count = sum(
        1 for entry in entries if entry.is_file() and entry.name.endswith(".jsonl")
    )
    return (str(store.sessions_dir), stat.st_mtime_ns, count)


def refresh_running() -> bool:
    thread = _refresh_thread
    return bool(thread is not None and thread.is_alive())


def _refresh_worker() -> None:
    try:
        build_catalog(force=True)
    except Exception:  # noqa: BLE001 - a cache warm must never kill the server
        logger.exception("background project catalog refresh failed")


def _start_background_refresh() -> bool:
    global _refresh_thread
    with _refresh_lock:
        if refresh_running():
            return False
        thread = threading.Thread(
            target=_refresh_worker,
            name="unboundcode-project-catalog",
            daemon=True,
        )
        _refresh_thread = thread
        thread.start()
        return True


def build_catalog(*, force: bool = False) -> list[dict[str, Any]]:
    global _catalog_cache
    now = time.time()
    store = SessionStore()
    signature = _session_signature(store)
    if (
        not force
        and _catalog_cache
        and _catalog_cache[0] == signature
        and now - _catalog_cache[1] < _CATALOG_TTL_SECONDS
    ):
        return _catalog_cache[2]

    registry = _registry_map()
    managed_key = path_key(_managed_worktrees_root())
    home = Path.home()
    projects: dict[str, Project] = {}
    try:
        sessions = store.iter_session_meta()
    except Exception:
        sessions = []
    # Resolve each distinct project_path once. Thousands of sessions usually
    # share a handful of checkouts, and canonical_project_root may spawn git.
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in sessions:
        raw = str(row.get("project_path") or "")
        if raw:
            grouped.setdefault(raw, []).append(row)
    for raw, group in grouped.items():
        raw_path = _expanded(raw)
        # A home directory or a filesystem root is not a project. Listing it
        # would put every unrelated session under one picker entry.
        if raw_path == home or raw_path.parent == raw_path:
            continue
        expanded = str(raw_path)
        key = os.path.normcase(os.path.realpath(expanded))
        if key in registry:
            root = registry[key]
        elif _is_below(key, managed_key):
            # A removed swarm worker without a surviving record is dropped,
            # never shown as its own missing project.
            continue
        else:
            root = _canonical(expanded)
        project = projects.setdefault(root, Project(root=root))
        project.sessions.extend(group)
        project.sources.add("sessions")

    meta = _catalog_meta()
    for root, counts in meta["counts"].items():
        project = projects.setdefault(root, Project(root=root))
        project.fact_counts = counts
        project.sources.add("index")

    # One id is one picker row. Two spellings of the same canonical path (a
    # trailing separator, a case difference) must never split a project.
    combined: dict[str, Project] = {}
    for project in projects.values():
        existing = combined.get(project.id)
        if existing is None:
            combined[project.id] = project
            continue
        existing.sessions.extend(project.sessions)
        existing.sources.update(project.sources)
        existing.stale = existing.stale or project.stale
        for status, count in project.fact_counts.items():
            existing.fact_counts[status] = existing.fact_counts.get(status, 0) + count

    rows: list[dict[str, Any]] = []
    for project in combined.values():
        active = project.fact_counts.get("active", 0)
        needs_review = project.fact_counts.get("needs_review", 0)
        project.stale = project.root in meta["stale"]
        rows.append(
            {
                "id": project.id,
                "name": project.name,
                "root": _short_path(project.root),
                "missing": project.missing,
                "last_used": _iso(project.last_used),
                "session_count": len(project.sessions),
                "fact_count": active + needs_review,
                "pending": project.fact_counts.get("pending", 0),
                "archived": project.fact_counts.get("archived", 0),
                "repo_state": _repo_state(project.root, project.stale),
                "worktree_count": len(_worktrees(project.root)),
                "sources": sorted(project.sources),
                "_root": project.root,
                "_last_used": project.last_used,
            }
        )
    rows.sort(key=lambda row: (row["missing"], -row["_last_used"]))
    # A bare basename is ambiguous when two clones share a folder name.
    basenames = Counter(row["name"] for row in rows)
    used: set[str] = set()
    for row in rows:
        if basenames[row["name"]] > 1:
            parent = Path(row["_root"]).parent.name
            label = f"{parent}/{row['name']}" if parent else row["name"]
            candidate = label
            suffix = 2
            while candidate in used:
                candidate = f"{label} ({suffix})"
                suffix += 1
            row["name"] = candidate
        used.add(row["name"])
    _catalog_cache = (signature, now, rows)
    return rows


def _repo_state(root: str, stale: bool) -> str:
    if not (Path(root) / ".unboundcode" / "memory").is_dir():
        return "none"
    return "stale" if stale else "initialized"


def _worktrees(root: str) -> list[dict[str, Any]]:
    if not Path(root).is_dir():
        return [
            {
                "id": f"w_{path_identifier(root)}",
                "path": root,
                "branch": None,
                "head": None,
                "is_main": True,
                "exists": False,
                "managed": False,
            }
        ]
    if not (Path(root) / ".git").exists():
        # A fixture or an unversioned folder still appears once, without
        # invoking git for every scanned project.
        return [
            {
                "id": f"w_{path_identifier(root)}",
                "path": root,
                "branch": None,
                "head": None,
                "is_main": True,
                "exists": True,
                "managed": False,
            }
        ]
    try:
        entries = worktree_entries(root)
    except Exception:
        entries = []
    if not entries:
        entries = []
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    main_key = os.path.normcase(os.path.realpath(root))
    for entry in entries:
        path = str(entry.path)
        key = os.path.normcase(os.path.realpath(path))
        if key in seen:
            continue
        seen.add(key)
        branch = entry.branch or ""
        if branch.startswith("refs/heads/"):
            branch = branch[len("refs/heads/") :]
        result.append(
            {
                "id": f"w_{path_identifier(path)}",
                "path": path,
                "branch": branch or None,
                "head": entry.head,
                "is_main": key == main_key,
                "exists": Path(path).is_dir(),
                "managed": key != main_key,
            }
        )
    if not any(item["is_main"] for item in result):
        result.insert(
            0,
            {
                "id": f"w_{path_identifier(root)}",
                "path": root,
                "branch": None,
                "head": None,
                "is_main": True,
                "exists": Path(root).is_dir(),
                "managed": False,
            },
        )
    return result


def public_project(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("_")}


def _default_id(rows: list[dict[str, Any]]) -> str | None:
    cwd_root = _canonical(str(Path.cwd()))
    default_id = next(
        (
            row["id"]
            for row in rows
            if row["id"] == f"p_{path_identifier(cwd_root)}" and not row["missing"]
        ),
        None,
    )
    if default_id is None:
        # A deleted checkout is listed and selectable, never the default when
        # any readable project exists.
        default_id = next((row["id"] for row in rows if not row["missing"]), None)
    if default_id is None and rows:
        # A catalog made only of missing checkouts still needs a selection, or
        # their indexed facts are unreachable from the page (plan 3.4).
        default_id = rows[0]["id"]
    return default_id


def list_projects(*, background: bool = False) -> dict[str, Any]:
    """Return the picker catalog.

    ``background`` is for the HTTP route only: a cold catalog with thousands
    of sessions returns the last cache and warms in a daemon thread instead of
    holding the request open. The CLI keeps the blocking default.
    """

    if background:
        store = SessionStore()
        signature = _session_signature(store)
        cached = _catalog_cache
        fresh = bool(
            cached
            and cached[0] == signature
            and time.time() - cached[1] < _CATALOG_TTL_SECONDS
        )
        if not fresh:
            count = signature[2] if signature else None
            if count is not None and count > _BACKGROUND_THRESHOLD:
                _start_background_refresh()
                rows = [public_project(row) for row in cached[2]] if cached else []
                payload: dict[str, Any] = {
                    "default_id": _default_id(rows),
                    "projects": rows,
                }
                if refresh_running():
                    payload["refreshing"] = True
                return payload

    rows = [public_project(row) for row in build_catalog()]
    return {"default_id": _default_id(rows), "projects": rows}


def _cache_is_fresh(signature: Any) -> bool:
    cached = _catalog_cache
    return bool(
        cached
        and cached[0] == signature
        and time.time() - cached[1] < _CATALOG_TTL_SECONDS
    )


def find_project(identifier: str | None) -> dict[str, Any]:
    if not identifier:
        raise ProjectError("A project id is required", "PROJECT_REQUIRED")
    cached = _catalog_cache
    if cached:
        for row in cached[2]:
            if row["id"] == identifier:
                # Answer the click from the last catalog even when it is
                # stale. Rebuilding a catalog of thousands of sessions took
                # several seconds and ran again after every 30 s idle gap; the
                # rows only need to be current on the next request.
                if not _cache_is_fresh(_session_signature(SessionStore())):
                    _start_background_refresh()
                return row
    for row in build_catalog():
        if row["id"] == identifier:
            return row
    raise ProjectError(f"Unknown project: {identifier}", "NOT_FOUND")


def project_detail(identifier: str) -> dict[str, Any]:
    row = find_project(identifier)
    root = row["_root"]
    worktrees = _worktrees(root)
    detail = {
        **public_project(row),
        "id": row["id"],
        "name": row["name"],
        "root": root,
        "missing": row["missing"],
        "repo_state": row["repo_state"],
        "worktrees": worktrees,
        "last_sync": _last_sync(root),
    }
    current = this_worktree(detail)
    detail["this_worktree_id"] = next(
        (
            item["id"]
            for item in worktrees
            if os.path.normcase(os.path.realpath(item["path"])) == current
        ),
        None,
    )
    return detail


def _last_sync(root: str) -> str | None:
    del root  # the sync stamp is one database wide value today
    return _catalog_meta().get("last_sync")


def this_worktree(detail: dict[str, Any]) -> str:
    """The project worktree containing the server cwd, else the main one.

    Resolving the cwd's own git root is wrong when a separate checkout (for
    example a nested clone) sits inside this project: it is not one of the
    project's worktrees. Match against the detail worktree list instead.
    """

    root = str(detail["root"])
    try:
        cwd_key = path_key(Path.cwd())
    except OSError:
        cwd_key = path_key(root)
    worktrees = detail.get("worktrees") or []
    containing = [
        item
        for item in worktrees
        if item.get("path") and _is_below(cwd_key, path_key(item["path"]))
    ]
    if containing:
        # Deepest match wins if one linked worktree is nested under another.
        chosen = max(containing, key=lambda item: len(path_key(item["path"])))
        return path_key(chosen["path"])
    main = next(
        (item for item in worktrees if item.get("is_main")),
        worktrees[0] if worktrees else None,
    )
    return path_key(main["path"] if main else root)


def resolve_worktree(detail: dict[str, Any], value: str | None) -> str | None:
    """Return a normalized path, or ``None`` for All worktrees."""

    if not value or value == "this":
        return this_worktree(detail)
    if value == "all":
        return None
    if value.startswith("w_"):
        for item in detail["worktrees"]:
            if item["id"] == value:
                return os.path.normcase(os.path.realpath(item["path"]))
        raise ProjectError(f"Unknown worktree: {value}", "INVALID_WORKTREE")
    raise ProjectError(
        "worktree must be this, all, or a w_ id", "INVALID_WORKTREE"
    )


def presence(fact: Any, detail: dict[str, Any]) -> dict[str, Any]:
    current = this_worktree(detail)
    paths = {
        os.path.normcase(os.path.realpath(source.worktree_path))
        for source in getattr(fact, "sources", [])
        if source.worktree_path
    }
    if not paths:
        return {"this": True, "other": False}
    return {
        "this": current in paths,
        "other": bool(paths - {current}),
    }


def fact_in_worktree(fact: Any, detail: dict[str, Any], selected: str | None) -> bool:
    if selected is None:
        return True
    paths = {
        os.path.normcase(os.path.realpath(source.worktree_path))
        for source in getattr(fact, "sources", [])
        if source.worktree_path
    }
    return not paths or selected in paths

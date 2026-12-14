"""Memory and project API routes backed by ``MemoryService``.

No route opens a v1 database or writes SQL directly. Project discovery is the
read-only catalog; facts, actions, health, jobs, and settings call the service
or the v3 job queue.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from unboundcode.auth.capabilities import Capability
from unboundcode.auth.session import Session
from unboundcode.memstore import MemoryError
from unboundcode.memstore.models import FactStatus
from unboundcode.memstore.service import default_recorder
from unboundcode.web.auth import (
    COOKIE_NAME,
    audit_service,
    build_memory_service,
    consume_bootstrap_nonce,
    error_detail,
    redact_paths,
    require_dashboard_session,
    require_memory_write,
    safe_next,
    set_session_cookie,
)
from unboundcode.web.projects import (
    ProjectError,
    invalidate_catalog,
    list_projects,
    presence,
    project_detail,
    resolve_worktree,
)

router = APIRouter()
bootstrap_router = APIRouter()


def _job_fallback(job: Any) -> str | None:
    """The fallback reason a completed job recorded, if any (plan 10.6.4, M10)."""

    result = (job.payload or {}).get("result")
    if not isinstance(result, dict):
        return None
    value = result.get("fallback")
    return str(value) if value else None


def _safe_error(value: str | None) -> str | None:
    return redact_paths((value or "")[:500]) or None


def _repo_summary(repo: dict[str, Any]) -> dict[str, Any]:
    """Counts only: the dashboard never needs absolute checkout paths."""

    def count(name: str) -> int:
        value = repo.get(name)
        return len(value) if isinstance(value, list) else int(value or 0)

    return {
        "available": bool(repo.get("available")),
        "initialized": bool(repo.get("initialized")),
        "files": count("files") if not isinstance(repo.get("files"), list) else len(repo["files"]),
        "parse_errors": count("parse_errors"),
        "conflicts": count("conflicts"),
        "duplicate_uids": count("duplicate_uids"),
        "duplicate_hashes": count("duplicate_hashes"),
        "missing_sources": count("missing_sources"),
        "absolute_paths": count("absolute_paths"),
        "ignored": count("ignored"),
        "secret_findings": count("secret_findings"),
        "ok": bool(repo.get("ok", True)),
    }


# ── Bootstrap (the only unauthenticated route in this boundary) ───────────


@bootstrap_router.get("/auth/bootstrap")
async def bootstrap(nonce: str = "", next: str = "/") -> Response:
    session = consume_bootstrap_nonce(nonce)
    if session is None:
        raise HTTPException(
            status_code=401,
            detail={"error": "Invalid or expired bootstrap nonce", "code": "UNAUTHORIZED"},
        )
    from fastapi.responses import RedirectResponse

    response = RedirectResponse(safe_next(next), status_code=303)
    set_session_cookie(response, session)
    return response


# ── Models ────────────────────────────────────────────────────────────────


class ConfirmRequest(BaseModel):
    expected_updated_at: str | None = None


class SupersedeRequest(BaseModel):
    content: str = Field(min_length=1, max_length=8_000)
    reason: str = ""
    expected_updated_at: str | None = None


class ForgetRequest(BaseModel):
    expected_updated_at: str | None = None


class SyncRequest(BaseModel):
    project: str | None = None


class ExtractionSettingsRequest(BaseModel):
    mode: Literal["off", "local", "hosted"]
    model: str | None = None
    confirm_hosted: bool = False


class DecisionSettingsRequest(BaseModel):
    model: str = ""
    stages: list[str] = Field(default_factory=list)
    confirm_model: bool = False
    api_key: str | None = Field(default=None, max_length=4_096)


# ── Helpers ───────────────────────────────────────────────────────────────


def _http(exc: Exception) -> HTTPException:
    code = str(getattr(exc, "code", "") or "")
    if code in ("NOT_FOUND",):
        status = 404
    elif code in ("CONFLICT",):
        status = 409
    elif code in ("UNAUTHORIZED",):
        status = 401
    elif code in ("FORBIDDEN", "MEMORY_DELETE_FORBIDDEN"):
        status = 403
    elif code in ("PROJECT_REQUIRED", "INVALID_WORKTREE", "INVALID_CURSOR"):
        status = 400
    else:
        status = 400
    return HTTPException(status_code=status, detail=error_detail(exc))


def _project(project_id: str | None) -> dict[str, Any]:
    try:
        # Detail rows carry the absolute root and worktree list; catalog rows
        # only carry a shortened display root and are not enough for presence.
        return project_detail(project_id or "")
    except ProjectError as exc:
        raise _http(exc) from exc


def _service(detail: dict[str, Any]):
    return build_memory_service(detail["root"])


def _fact_target(project: str | None) -> tuple[dict[str, Any], Any, bool]:
    """Resolve the service for one fact route.

    Global facts are readable and manageable without a project (plan 4.2). A
    project-scoped fact still requires one; the third value lets the caller
    reject that case instead of silently reading the server's cwd project.
    """

    if project:
        detail = _project(project)
        return detail, _service(detail), False
    return {"root": str(Path.cwd()), "worktrees": []}, build_memory_service(), True


def _path_key(path: str | Path | None) -> str:
    return os.path.normcase(os.path.realpath(str(path or "")))


def _require_fact_target(
    fact: Any, detail: dict[str, Any], global_only: bool
) -> None:
    """Keep a fact route inside the selected project.

    Global facts are allowed everywhere. A project-scoped fact is only
    reachable through its own project, so a guessed UID cannot mutate another
    checkout (hard delete already enforced this at the service layer).
    """

    if fact.scope == "global":
        return
    if global_only:
        raise HTTPException(
            status_code=400,
            detail={
                "error": "A project is required to open this fact",
                "code": "PROJECT_REQUIRED",
            },
        )
    if _path_key(fact.project_path) != _path_key(detail.get("root")):
        raise HTTPException(
            status_code=404,
            detail={
                "error": "Memory not found in this project",
                "code": "NOT_FOUND",
            },
        )


def _check_write(session: Session, request: Request) -> None:
    require_memory_write(session, request)


def _cursor_state(
    cursor: str | None,
) -> tuple[float | None, str | None, str | None]:
    """Decode a facts cursor into ``(score, updated_at, uid)``.

    Browse cursors carry ``{"u", "id"}``; search cursors additionally carry
    ``"s"`` (plan 4.4). A cursor with a score but no query, or vice versa, is
    rejected by the caller rather than silently switching orderings.
    """

    if not cursor:
        return None, None, None
    try:
        data = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
        updated_at = str(data["u"])
        uid = str(data["id"])
        if not updated_at or not uid:
            raise ValueError
        score = data.get("s")
        return (float(score) if score is not None else None), updated_at, uid
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": "Invalid cursor", "code": "INVALID_CURSOR"},
        ) from exc


def _make_cursor(updated_at: str, uid: str, score: float | None = None) -> str:
    """Opaque cursor over the stable browse or scored-search order."""

    payload: dict[str, Any] = {"u": updated_at, "id": uid}
    if score is not None:
        payload["s"] = score
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()


def _row(
    fact: Any,
    detail: dict[str, Any],
    review_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "uid": fact.uid,
        "type": fact.type,
        "scope": fact.scope,
        "status": fact.status,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "content": fact.content[:240],
        "tags": fact.tags[:10],
        "updated_at": fact.updated_at,
        "source_count": len(fact.sources),
        "needs_review": fact.status == FactStatus.NEEDS_REVIEW.value,
        "review_reason": review_reason,
        "superseded_by": fact.superseded_by,
        "presence": presence(fact, detail),
        "file_path": fact.file_path,
        "created_by": fact.created_by,
    }


def _row_review_reasons(
    service: Any, facts: list[Any]
) -> dict[int, str | None]:
    """Latest stale-event reason per needs-review fact, in one query.

    Plan 5.2 puts the review reason on the row (hover), not only in the
    drawer. Only needs-review facts on this page are looked up.
    """

    ids = [
        int(fact.id)
        for fact in facts
        if fact.status == FactStatus.NEEDS_REVIEW.value
    ]
    if not ids:
        return {}
    placeholders = ", ".join("?" for _ in ids)
    rows = service.store.fetchall(
        "SELECT memory_id, data FROM memory_event "
        f"WHERE memory_id IN ({placeholders}) AND event = 'stale' "
        "ORDER BY id DESC",
        tuple(ids),
    )
    reasons: dict[int, str | None] = {}
    for row in rows:
        memory_id = int(row["memory_id"])
        if memory_id in reasons:
            continue
        raw = row["data"]
        paths: list[Any] = []
        if raw:
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                data = None
            if isinstance(data, dict) and isinstance(data.get("paths"), list):
                paths = data["paths"]
        if paths:
            reasons[memory_id] = "Sources changed: " + ", ".join(
                str(path) for path in paths[:3]
            )
        else:
            reasons[memory_id] = "A source changed since this fact was confirmed"
    return reasons


def _source_row(source: Any, detail: dict[str, Any]) -> dict[str, Any]:
    """A source without its absolute worktree path.

    The project detail response is the only place the API returns a full
    checkout path; fact rows and sources carry the opaque worktree id instead.
    """

    key = os.path.normcase(os.path.realpath(source.worktree_path))
    worktree = next(
        (
            item
            for item in detail.get("worktrees", [])
            if os.path.normcase(os.path.realpath(item["path"])) == key
        ),
        None,
    )
    return {
        "path": source.path,
        "line_start": source.line_start,
        "line_end": source.line_end,
        "last_seen_hash": source.blob_hash,
        "last_seen_at": source.last_seen_at,
        "worktree_id": worktree["id"] if worktree else None,
        "worktree_branch": worktree["branch"] if worktree else None,
    }


def _review_reason(fact: Any, events: list[dict[str, Any]]) -> str | None:
    if fact.status != FactStatus.NEEDS_REVIEW.value:
        return None
    for event in events:
        if event.get("event") != "stale":
            continue
        data = event.get("data")
        paths = data.get("paths") if isinstance(data, dict) else None
        if isinstance(paths, list) and paths:
            shown = ", ".join(str(path) for path in paths[:3])
            return f"Sources changed: {shown}"
        break
    return "A source changed since this fact was confirmed"


def _presence_worktrees(fact: Any, detail: dict[str, Any]) -> list[dict[str, Any]]:
    """A path-free presence list for the detail drawer."""

    paths = {
        os.path.normcase(os.path.realpath(source.worktree_path))
        for source in getattr(fact, "sources", [])
        if source.worktree_path
    }
    return [
        {
            "id": item.get("id"),
            "branch": item.get("branch"),
            "is_main": bool(item.get("is_main")),
            "present": not paths
            or os.path.normcase(os.path.realpath(item.get("path", ""))) in paths,
        }
        for item in detail.get("worktrees", [])
    ]


def _detail(fact: Any, service: Any, detail: dict[str, Any]) -> dict[str, Any]:
    links = service.links(fact.uid)
    events = service.events(fact.uid, limit=20)
    link_ids = [row["source_id"] for row in links] + [
        row["target_id"] for row in links
    ]
    if fact.superseded_by:
        link_ids.append(int(fact.superseded_by))
    uids = service.uids_for(link_ids)
    return {
        **_row(fact, detail),
        "content": fact.content,
        "rationale": fact.rationale,
        "origin": fact.origin,
        "repo_path": fact.repo_path,
        "confidence": fact.confidence,
        "importance": fact.importance,
        "created_at": fact.created_at,
        "valid_from": fact.valid_from,
        "valid_to": fact.valid_to,
        "superseded_by_uid": uids.get(int(fact.superseded_by))
        if fact.superseded_by
        else None,
        "review_reason": _review_reason(fact, events),
        "presence_worktrees": _presence_worktrees(fact, detail),
        "sources": [_source_row(source, detail) for source in fact.sources],
        "links": [
            {
                "source_id": row["source_id"],
                "target_id": row["target_id"],
                "source_uid": uids.get(row["source_id"]),
                "target_uid": uids.get(row["target_id"]),
                "rel": row["rel"],
                "strength": row["strength"],
            }
            for row in links
        ],
        "events": events,
    }


def _conflict(fact: Any, expected: str | None) -> None:
    if expected and fact.updated_at != expected:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "The fact changed since this page loaded",
                "code": "CONFLICT",
            },
        )


# ── Projects ──────────────────────────────────────────────────────────────


@router.get("/projects")
def projects(
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    return list_projects(background=True)


@router.get("/projects/{project_id}")
def project(
    project_id: str,
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    try:
        return project_detail(project_id)
    except ProjectError as exc:
        raise _http(exc) from exc


# ── Facts ─────────────────────────────────────────────────────────────────


@router.get("/memory/facts")
def facts(
    project: str | None = Query(None),
    scope: str = Query("project"),
    status: str | None = Query(None),
    type: str | None = Query(None),
    q: str | None = Query(None),
    worktree: str = Query("this"),
    cursor: str | None = Query(None),
    limit: int = Query(50, ge=1, le=100),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    if scope not in ("project", "global"):
        raise HTTPException(
            status_code=400,
            detail={
                "error": "scope must be project or global",
                "code": "INVALID_REQUEST",
            },
        )
    if scope == "global":
        detail = {"root": str(Path.cwd()), "worktrees": []}
        try:
            selected = resolve_worktree(detail, "all")
        except ProjectError:
            selected = None
    else:
        detail = _project(project)
        try:
            selected = resolve_worktree(detail, worktree)
        except ProjectError as exc:
            raise _http(exc) from exc
    before_score, before_updated_at, before_uid = _cursor_state(cursor)
    service = _service(detail)
    try:
        # File-scope facts belong to "This project" but are not the literal
        # scope value; query both. The worktree and scope filters are SQL so
        # a cursor page is still exact and full when a facet has facts on
        # another branch or a file-scope fact only (plan 4.4).
        query_scope = None if scope == "project" else scope
        query_scopes = ("project", "file") if scope == "project" else None
        # Plan 4.4: a non-empty q orders by FTS5 score and the cursor carries
        # it, so search pagination never skips or duplicates rows. A query
        # with no usable terms (all stopwords/short) falls back to the
        # recency-ordered browse with a substring filter.
        match = ""
        if q:
            from unboundcode.memstore.retrieval import build_query

            match = build_query(q)
        if match and before_score is None and cursor:
            raise HTTPException(
                status_code=400,
                detail={"error": "Invalid cursor", "code": "INVALID_CURSOR"},
            )
        if not match and before_score is not None:
            raise HTTPException(
                status_code=400,
                detail={"error": "Invalid cursor", "code": "INVALID_CURSOR"},
            )
        scores: list[float] = []
        if match:
            pairs = service.list_facts_scored(
                match=match,
                project_path=detail["root"],
                scope=query_scope,
                scopes=query_scopes,
                status=status or None,
                type=type or None,
                limit=min(limit + 1, 101),
                before_score=before_score,
                before_updated_at=before_updated_at,
                before_uid=before_uid,
                worktree_path=selected,
                include_global=(scope == "global"),
                with_sources=True,
            )
            rows = [fact for fact, _score in pairs]
            scores = [score for _fact, score in pairs]
        else:
            rows = service.list_facts(
                project_path=detail["root"],
                scope=query_scope,
                scopes=query_scopes,
                status=status or None,
                type=type or None,
                query=q or None,
                limit=min(limit + 1, 101),
                before_updated_at=before_updated_at,
                before_uid=before_uid,
                worktree_path=selected,
                with_sources=True,
                # Browse always includes global rows (the scopes filter
                # narrows "This project" to project+file); the stopword
                # fallback must not drop global facts from a global search.
                include_global=True,
            )
        if scope == "project":
            kept = [
                (fact, score)
                for fact, score in zip(rows, scores or [0.0] * len(rows))
                if fact.scope in ("project", "file")
            ]
            rows = [fact for fact, _score in kept]
            scores = [score for _fact, score in kept]
        has_more = len(rows) > limit
        rows = rows[:limit]
        scores = scores[:limit]
        next_cursor = None
        if has_more and rows:
            last = rows[-1]
            next_cursor = _make_cursor(
                last.updated_at, last.uid, scores[-1] if match else None
            )
        reasons = _row_review_reasons(service, rows)
        return {
            "facts": [
                _row(fact, detail, reasons.get(int(fact.id))) for fact in rows
            ],
            "next_cursor": next_cursor,
        }
    finally:
        service.close()


@router.get("/memory/facts/{uid}")
def fact_detail(
    uid: str,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    detail, service, global_only = _fact_target(project)
    try:
        fact = service.get(uid)
        _require_fact_target(fact, detail, global_only)
        return _detail(fact, service, detail)
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        service.close()


@router.post("/memory/facts/{uid}/confirm")
async def confirm_fact(
    uid: str,
    request: Request,
    body: ConfirmRequest | None = None,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    detail, service, global_only = await asyncio.to_thread(_fact_target, project)
    try:
        before = await asyncio.to_thread(service.get, uid)
        _require_fact_target(before, detail, global_only)
        _conflict(before, body.expected_updated_at if body else None)
        fact = await service.confirm_locked(
            uid,
            session_id=f"dashboard:{session.session_id}",
            recorder=default_recorder(),
            own_batch=True,
        )
        invalidate_catalog()
        return await asyncio.to_thread(_detail, fact, service, detail)
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        await asyncio.to_thread(service.close)


@router.post("/memory/facts/{uid}/supersede")
async def supersede_fact(
    uid: str,
    body: SupersedeRequest,
    request: Request,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    detail, service, global_only = await asyncio.to_thread(_fact_target, project)
    try:
        before = await asyncio.to_thread(service.get, uid)
        _require_fact_target(before, detail, global_only)
        _conflict(before, body.expected_updated_at)
        result = await service.supersede_locked(
            uid,
            body.content,
            reason=body.reason,
            session_id=f"dashboard:{session.session_id}",
            recorder=default_recorder(),
            own_batch=True,
        )
        invalidate_catalog()
        return await asyncio.to_thread(
            lambda: {
                "uid": result.fact.uid,
                "superseded_uid": before.uid,
                "fact": _detail(result.fact, service, detail),
            }
        )
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        await asyncio.to_thread(service.close)


@router.post("/memory/facts/{uid}/forget")
async def forget_fact(
    uid: str,
    request: Request,
    body: ForgetRequest | None = None,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    detail, service, global_only = await asyncio.to_thread(_fact_target, project)
    try:
        before = await asyncio.to_thread(service.get, uid)
        _require_fact_target(before, detail, global_only)
        _conflict(before, body.expected_updated_at if body else None)
        result = await service.forget_locked(
            uid,
            hard=False,
            session_id=f"dashboard:{session.session_id}",
            recorder=default_recorder(),
            own_batch=True,
        )
        invalidate_catalog()
        return result
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        await asyncio.to_thread(service.close)


@router.delete("/memory/facts/{uid}")
async def hard_delete_fact(
    uid: str,
    request: Request,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    allowed, reason = session.capabilities.check(Capability.MEMORY_DELETE)
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail={"error": reason, "code": "FORBIDDEN"},
        )
    # Hard delete is the one destructive action reserved for the browser
    # bootstrap session. Bearer/script sessions archive instead, even when a
    # capability was granted to them. Check before opening a service so a
    # refused request never leaks one.
    if (
        request.headers.get("authorization")
        or not request.cookies.get(COOKIE_NAME)
        or not session.metadata.get("dashboard")
    ):
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Hard delete is available only in the local dashboard session",
                "code": "FORBIDDEN",
            },
        )
    detail, service, global_only = await asyncio.to_thread(_fact_target, project)
    try:
        before = await asyncio.to_thread(service.get, uid)
        _require_fact_target(before, detail, global_only)
        result = await service.forget_locked(
            uid,
            hard=True,
            allow_hard_delete=True,
            allow_global=True,
            session_id=f"dashboard:{session.session_id}",
            recorder=default_recorder(),
            own_batch=True,
        )
        invalidate_catalog()
        audit_service(
            "memory.hard_delete",
            session,
            data={
                "uid": uid,
                "request_id": getattr(request.state, "request_id", ""),
            },
        )
        return result
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        await asyncio.to_thread(service.close)


# ── Stats, health, jobs, sync ─────────────────────────────────────────────


@router.get("/memory/stats")
def memory_stats(
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    detail = _project(project)
    service = _service(detail)
    try:
        project_counts = service.counts(
            project_path=detail["root"], global_only=False
        )
        global_counts = service.counts(global_only=True)
        global_counts["global"] = True
        return {
            "project": project_counts,
            "global": global_counts,
            "index": {
                # No db path: the browser never needs a host filesystem path.
                "db_bytes": (
                    service.db_path.stat().st_size if service.db_path.exists() else 0
                ),
                "total": service.store.stats().get("total", 0),
            },
        }
    finally:
        service.close()


@router.get("/memory/health")
def memory_health(
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    detail = _project(project)
    service = _service(detail)
    try:
        health = service.health()
        try:
            repo = _repo_summary(service.repo_report())
        except Exception:
            repo = {}
        project_id = _raw_project_id(detail["root"])
        queue = service.job_counts(project_id=project_id)
        failed = service.list_jobs(
            project_id=project_id,
            status="failed",
            limit=5,
        )
        # A refused hosted call completes with a fallback instead of showing
        # under ``failed``; surface the newest fallback separately
        # (plan 10.6.4, M10).
        recent = service.list_jobs(
            project_id=_raw_project_id(detail["root"]),
            limit=20,
        )
        last_fallback = next(
            (value for value in map(_job_fallback, recent) if value),
            None,
        )
        extraction = service.get_extraction()
        migrated = service.store.fetchone(
            "SELECT COUNT(*) AS n FROM memory WHERE created_by = 'migration'"
        )
        try:
            embed_dim = int(service.store.meta_get("embed_dim", "0") or "0")
        except ValueError:
            embed_dim = 0
        return {
            "ok": health.get("ok", False),
            "project": project,
            "repo_state": detail.get("repo_state"),
            "repo": repo,
            "schema_version": health.get("schema_version"),
            "expected_schema_version": health.get("expected_schema_version"),
            "missing": health.get("missing", {}),
            "counts": health.get("counts", {}),
            "embed_model": service.store.meta_get("embed_model", "") or None,
            "embed_dim": embed_dim,
            "embed_epoch": service.store.embed_epoch(),
            "last_repo_sync_at": service.store.meta_get("last_repo_sync_at"),
            "migrated_facts": int(migrated["n"]) if migrated else 0,
            "jobs": queue,
            "failed_jobs": int(queue.get("failed", len(failed))),
            "last_job_error": _safe_error(failed[0].last_error) if failed else None,
            "last_fallback": last_fallback,
            "extraction": extraction["mode"],
            "light_model": extraction["model"],
            # Per-project audit, not the global settings card value.
            "last_hosted_job_at": service.last_hosted_job_at(
                project_id=_raw_project_id(detail["root"])
            ),
            "hosted_available": extraction["hosted_available"],
        }
    finally:
        service.close()


@router.get("/memory/jobs")
def memory_jobs(
    project: str | None = Query(None),
    status: str | None = Query(None),
    limit: int = Query(20, ge=1, le=20),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    del session
    detail = _project(project) if project else None
    service = _service(detail or {"root": str(Path.cwd())})
    try:
        project_id = (
            _raw_project_id(detail["root"]) if detail is not None else None
        )
        rows = service.list_jobs(
            project_id=project_id,
            status=status or None,
            limit=limit,
        )
        return {
            "jobs": [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "status": job.status,
                    "tries": job.tries,
                    "max_tries": job.max_tries,
                    "last_error": _safe_error(job.last_error),
                    "created_at": job.created_at,
                    "project_id": job.project_id,
                    # Plan 10.6.4, M10: a refused hosted call is visible as a
                    # fallback reason on the job.
                    "estimated_tokens": job.payload.get("estimated_tokens"),
                    "fallback": _job_fallback(job),
                }
                for job in rows
            ]
        }
    finally:
        service.close()


@router.post("/memory/jobs/{job_id}/retry")
def retry_job(
    job_id: int,
    request: Request,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    detail = _project(project) if project else None
    service = _service(detail or {"root": str(Path.cwd())})
    try:
        project_id = _raw_project_id(detail["root"]) if detail is not None else None
        queued = service.retry_job(job_id, project_id=project_id)
        audit_service(
            "memory.job_retry",
            session,
            data={
                "job_id": job_id,
                "request_id": getattr(request.state, "request_id", ""),
            },
        )
        return {"queued": queued}
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        service.close()


@router.post("/memory/jobs/tick")
async def tick_jobs(
    request: Request,
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    """Wake the single worker; never claim or run a job in the route."""

    _check_write(session, request)
    from unboundcode.web import worker

    woken = worker.wake()
    return {
        "woken": woken,
        "running": worker.running(),
        "queue_depth": worker.queue_depth(),
        "owner": worker.owner_label(),
    }


@router.post("/memory/repo/sync")
def sync_repo(
    request: Request,
    body: SyncRequest | None = None,
    project: str | None = Query(None),
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    target = project or (body.project if body else None)
    detail = _project(target)
    service = _service(detail)
    try:
        report = service.sync_repo()
        if not report.get("available"):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "This project has no repo memory",
                    "code": "SERVICE_UNAVAILABLE",
                },
            )
        invalidate_catalog()
        audit_service(
            "memory.repo_sync",
            session,
            data={"project": target, "request_id": getattr(request.state, "request_id", "")},
        )
        # Counts, not the raw report: its errors and files can carry paths.
        counts = service.counts(project_path=detail["root"])
        return {
            "available": bool(report.get("available")),
            "initialized": bool(report.get("initialized")),
            "indexed": int(report.get("indexed", 0)),
            "unchanged": int(report.get("unchanged", 0)),
            "removed": int(report.get("removed", 0)),
            "archived": int(report.get("archived", 0)),
            "reactivated": int(report.get("reactivated", 0)),
            "needs_review": int(counts.get("needs_review", 0)),
            "conflicts": len(report.get("conflicts") or []),
            "duplicates": len(report.get("duplicates") or []),
            "errors": len(report.get("errors") or []),
            "ok": bool(report.get("ok", True)),
        }
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        service.close()


# ── Extraction settings ───────────────────────────────────────────────────


def _extraction_payload(service: Any, session: Session) -> dict[str, Any]:
    payload = service.get_extraction()
    allowed, _ = session.capabilities.check(Capability.MEMORY_DELETE)
    payload["can_hard_delete"] = bool(
        allowed
        and getattr(service.config, "allow_hard_delete", False)
        and session.metadata.get("dashboard")
    )
    return payload


@router.get("/memory/decision")
def get_decision_settings(
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    """The same decision status the CLI menu shows (plan 13.3)."""

    from unboundcode.memstore import decision_settings

    return decision_settings.view()


@router.put("/memory/decision")
def put_decision_settings(
    body: DecisionSettingsRequest,
    request: Request,
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    """Validate and save the model and stages in one config write."""

    from unboundcode.memstore import decision_settings

    _check_write(session, request)
    try:
        return decision_settings.update(
            body.model,
            body.stages,
            confirm_model=body.confirm_model,
            api_key=body.api_key,
        )
    except PermissionError as exc:
        code = (
            "CONFIRM_REQUIRED"
            if "confirmation" in str(exc)
            else "DECISION_STAGE_FORBIDDEN"
        )
        raise HTTPException(
            status_code=400,
            detail={"error": str(exc), "code": code},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": str(exc), "code": "INVALID_DECISION_MODEL"},
        ) from exc


@router.post("/memory/decision/test")
def test_decision_settings(
    request: Request,
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    """One real decision call with the dashboard's configured model."""

    _check_write(session, request)
    from unboundcode.memstore import decision, decision_settings

    try:
        return {
            **decision_settings.view(),
            **decision_settings.test_call(),
            "ok": True,
        }
    except decision.DecisionError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "error": exc.reason,
                "code": "DECISION_TEST_FAILED",
                "fallback": "candidates stay pending ADDs; recall keeps the fused order",
            },
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=400,
            detail={"error": str(exc), "code": "DECISION_UNAVAILABLE"},
        ) from exc


@router.get("/memory/settings")
def get_extraction(
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    service = build_memory_service()
    try:
        return _extraction_payload(service, session)
    finally:
        service.close()


@router.put("/memory/settings")
def put_extraction(
    body: ExtractionSettingsRequest,
    request: Request,
    session: Session = Depends(require_dashboard_session),
) -> dict[str, Any]:
    _check_write(session, request)
    service = build_memory_service()
    try:
        service.set_extraction(
            body.mode,
            model=body.model,
            confirm_hosted=body.confirm_hosted,
        )
        invalidate_catalog()
        return _extraction_payload(service, session)
    except MemoryError as exc:
        raise _http(exc) from exc
    finally:
        service.close()


def _raw_project_id(root: str) -> str:
    from unboundcode.worktrees.paths import project_id

    return project_id(root)


# Keep the v3 bootstrap route importable by the server without a second module.
__all__ = ["router", "bootstrap_router", "bootstrap"]

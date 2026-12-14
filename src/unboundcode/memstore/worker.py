"""Lease-based background worker for extraction and maintenance jobs.

Any process may run a worker; correctness does not depend on there being
exactly one. A crashed lease is reclaimable, and the worker never writes the
working tree: pending extraction candidates stay in the local index.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Iterable

from unboundcode.memstore import extract, jobs
from unboundcode.memstore.models import MemoryError as StoreError
from unboundcode.memstore.util import normalize_path

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class WorkerResult:
    job_id: int
    kind: str
    ok: bool
    detail: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "ok": self.ok,
            **self.detail,
        }


def _reload_session(session_store: Any, session_key: str) -> Any:
    """Read the current JSONL, bypassing a SessionStore's in-memory cache.

    The loop that appends messages and a worker that extracts them can hold
    different ``SessionStore`` objects. Without a refresh the worker would
    extract the snapshot it first loaded and the cursor would never catch up.
    """

    reload = getattr(session_store, "reload", None)
    if callable(reload):
        return reload(session_key)
    return session_store.load(session_key)


def _session_bytes(session_store: Any | None, session_key: str) -> int:
    """Size of one session file, for the hosted-call estimate (plan 10.6.4)."""

    try:
        if session_store is None:
            from unboundcode.sessions.manager import SessionStore

            session_store = SessionStore()
        return int(session_store.path_for(session_key).stat().st_size)
    except Exception:  # noqa: BLE001 - an estimate is optional
        return 0


def enqueue_session_extraction(
    service: Any,
    session_key: str,
    *,
    diff_stat: str = "",
    source_paths: list[str] | None = None,
    session_store: Any | None = None,
    start: int | None = None,
    end: int | None = None,
) -> int:
    """Enqueue one extraction per span (or session); duplicates are idempotent."""

    max_tokens = int(
        getattr(service.config, "max_extract_input_tokens", extract.MAX_TEXT_TOKENS)
    )
    payload = {
        "session_key": str(session_key),
        "project_path": service.project_path,
        "worktree_path": service.worktree_path,
        "diff_stat": diff_stat[:2_000],
        "source_paths": list(source_paths or [])[:20],
        "estimated_tokens": min(_session_bytes(session_store, session_key) // 4, max_tokens)
        + extract.PROMPT_OVERHEAD_TOKENS,
    }
    key = f"extract:{session_key}"
    if start is not None and end is not None:
        # Plan D11: a span runs at most once, even across retries.
        payload["start"] = max(0, int(start))
        payload["end"] = max(0, int(end))
        key = f"extract:{session_key}:{payload['start']}-{payload['end']}"
    project_id = None
    try:
        from unboundcode.worktrees.paths import project_id as canonical_project_id

        project_id = canonical_project_id(service.project_path)
    except Exception:
        project_id = None
    return jobs.enqueue(
        service.store,
        "extract_session",
        payload,
        key=key,
        project_id=project_id,
    )


def enqueue_maintenance(service: Any) -> list[int]:
    """Queue this checkout's maintenance once per day (plan 6.3, 8.1, 8.3, 8.4).

    Keys include the project, the checkout, and the day, so repeated session
    starts add nothing. The digest is weekly. Whichever process owns the worker
    runs the jobs, so a CLI session does not need its own schedule.
    """

    from datetime import datetime, timezone

    now = datetime.now(timezone.utc)
    day = now.strftime("%Y-%m-%d")
    week = now.strftime("%G-W%V")
    # The sweep recovers crashed sessions, so an hourly key lets a later session
    # start in the same day retry instead of waiting for tomorrow's maintenance.
    hour = now.strftime("%Y-%m-%dT%H")
    payload = {
        "project_path": service.project_path,
        "worktree_path": service.worktree_path,
    }
    project_id = _project_id(service.project_path)
    ids: list[int] = []
    for kind in ("staleness", "promote", "consolidate", "prune"):
        ids.append(
            jobs.enqueue(
                service.store,
                kind,
                payload,
                key=f"{kind}:{service.project_path}:{service.worktree_path}:{day}",
                project_id=project_id,
            )
        )
    ids.append(
        jobs.enqueue(
            service.store,
            "digest",
            payload,
            key=f"digest:{service.project_path}:{week}",
            project_id=project_id,
        )
    )
    # Plan D11: recover sessions that never closed cleanly. This key is hourly
    # so a later start in the same day retries after a crash.
    ids.append(
        jobs.enqueue(
            service.store,
            "extract_sweep",
            payload,
            key=(
                f"extract_sweep:{service.project_path}:"
                f"{service.worktree_path}:{hour}"
            ),
            project_id=project_id,
        )
    )
    return ids


def _project_id(project_path: str) -> str | None:
    try:
        from unboundcode.worktrees.paths import project_id as canonical_project_id

        return canonical_project_id(project_path)
    except Exception:
        return None


async def promote_for_session(service: Any | None, recorder: Any | None) -> list[str]:
    """Write promotable candidates at the start of an interactive session (plan 6.3)."""

    if service is None:
        return []
    try:
        return await service.promote_ready_locked(recorder=recorder, own_batch=True)
    except Exception as error:  # noqa: BLE001 - promotion never blocks a session
        logger.info("promotion skipped: %s", error)
        return []


def record_session_success(
    service: Any | None, memory_context: Any | None, session_key: str
) -> None:
    """Credit the facts a session was shown with a successful outcome (plan 8.5).

    The loop has no per-task success signal yet, so a session that completed at
    least one turn counts as a success for everything it was shown, except the
    facts a correction already penalized in this session.
    """

    if service is None or memory_context is None or not getattr(memory_context, "turn", 0):
        return
    shown = list(getattr(memory_context, "shown", {}) or {})
    # Plan 8.5: a fact penalized for a correction in this session is not
    # simultaneously credited with a success.
    penalized = set(getattr(memory_context, "penalized", set()) or set())
    # Plan D11: an unconfirmed note is displayed, not promoted. It must not
    # collect success evidence merely by appearing in a successful session.
    pending = set(getattr(memory_context, "_pending_shown", set()) or set())
    shown = [
        fact_id
        for fact_id in shown
        if fact_id not in penalized and fact_id not in pending
    ]
    if not shown:
        return
    try:
        service.record_feedback(shown, outcome="success", session_id=session_key)
    except Exception as error:  # noqa: BLE001 - feedback is advisory
        logger.info("feedback skipped: %s", error)


def _max_candidates(service: Any) -> int:
    try:
        return max(1, int(getattr(service.config, "max_candidates_per_pass", 40)))
    except (TypeError, ValueError):
        return 40


def _decision_pass(
    service: Any, candidates: list[Any], *, triage: bool
) -> tuple[list[Any], dict[int, dict[str, Any]] | None, dict[str, Any]]:
    """Run the configured decision stages over one pass (plan 4.5 and 5).

    Returns the (possibly triaged) candidates, the decisions aligned with
    them, and job fields for the result. When no decision model is usable,
    nothing changes and the caller keeps its old path.
    """

    from unboundcode.memstore import decision as decision_module

    client = getattr(service, "decision_client", None)
    if not candidates:
        return candidates, None, {}
    if client is None:
        # Plan 12 Q3: a valid provider:model with no key still counts as
        # configured, so the light model must not take decisions over. The
        # caller keeps the deterministic gate and the regex triage path.
        configured = decision_module.parse_model(
            getattr(service.config, "decision_model", "")
        ) is not None
        if configured:
            return (
                candidates,
                None,
                {
                    "decision_model": str(
                        getattr(service.config, "decision_model", "")
                    ),
                    "fallback": "decision model is not usable (missing key)",
                },
            )
        return candidates, None, {}

    stages = decision_module.configured_stages(service.config)
    decide = "candidate" in stages
    triage_on = bool(triage and "triage" in stages)
    if not (decide or triage_on):
        return (
            candidates,
            None,
            {"decision_model": str(getattr(client, "name", ""))},
        )
    review, act = decision_module.probability_bands(service.config)
    try:
        timeout = float(
            getattr(service.config, "decision_timeout_seconds", 8.0) or 8.0
        )
    except (TypeError, ValueError):
        timeout = 8.0
    try:
        configured_calls = getattr(
            service.config, "decision_max_calls_per_pass", 6
        )
        # Zero is a valid ceiling: it disables calls while leaving the stages
        # configured. Only an unusable value falls back to the default.
        max_calls = max(0, int(6 if configured_calls is None else configured_calls))
    except (TypeError, ValueError):
        max_calls = 6
    try:
        outcome = extract.decide_with_decision_model(
            service,
            candidates,
            client,
            act=act,
            review=review,
            timeout=timeout,
            max_calls=max_calls,
            triage=triage_on,
            decide=decide,
        )
    except Exception as error:  # noqa: BLE001 - R2: never lose a candidate
        # The client validates its answers and every call is guarded inside the
        # pass; this is the last line of defence for a malformed mapping.
        logger.info("decision pass fell back: %s", type(error).__name__)
        return (
            candidates,
            None,
            {
                "decision_model": str(getattr(client, "name", "")),
                "fallback": f"decision pass failed: {type(error).__name__}",
            },
        )
    kept = outcome.candidates if outcome.candidates is not None else candidates
    decisions = outcome.decisions if decide else None
    meta: dict[str, Any] = {
        "decision_model": str(getattr(client, "name", "")),
        "decision_calls": outcome.calls,
    }
    if outcome.fallback:
        meta["fallback"] = outcome.fallback
    if outcome.dropped:
        meta["triage_dropped"] = outcome.dropped
    return kept, decisions, meta


def extract_session_locally(
    service: Any,
    session_key: str,
    *,
    diff_stat: str = "",
    source_paths: Iterable[str] = (),
    session_store: Any | None = None,
    start: int = 0,
    end: int | None = None,
    session: Any | None = None,
) -> dict[str, Any]:
    """Run deterministic extraction on one session span, with no model and no queue.

    Local extraction is regex over the user's text plus the repeated-command
    rule, so it takes milliseconds. Running it inline means a CLI session needs
    no worker for it at all. The cursor advances only after the save returns.
    """

    if session_store is None:
        from unboundcode.sessions.manager import SessionStore

        session_store = SessionStore()
    if session is None:
        session = _reload_session(session_store, session_key)
    if session is None:
        return {
            "session_key": session_key,
            "candidates": 0,
            "saved": [],
            "signals": [],
            "skipped": "no session",
        }
    max_tokens = int(
        getattr(service.config, "max_extract_input_tokens", extract.MAX_TEXT_TOKENS)
    )
    digest = extract.compress_session(
        session,
        diff_stat=diff_stat,
        max_tokens=max_tokens,
        start=start,
        end=end,
    )
    paths = [str(path) for path in source_paths if path][:20]
    candidates = extract.detect_candidates(
        digest.user_text,
        source_paths=paths,
        max_candidates=_max_candidates(service),
    )
    # Plan 5: local regex candidates get triage and a decision when a decision
    # model is configured; without one this is exactly the old local path.
    candidates, decisions, decision_meta = _decision_pass(
        service, candidates, triage=True
    )
    saved = extract.save_candidates(
        service, candidates, session_id=session_key, decisions=decisions
    )
    total = len(session.messages) if end is None else int(end)
    service.store.set_cursor(session_key, total)
    service.store.meta_set(f"extract_span:{session_key}", str(max(0, int(start))))
    return {
        "session_key": session_key,
        "tokens": digest.tokens,
        "candidates": len(candidates),
        "saved": saved,
        "signals": sorted(digest.signals),
        "model": None,
        **decision_meta,
    }


def _hosted_allowed(service: Any, session_key: str, user_turns: int) -> bool:
    """At most one hosted pass per configured number of user turns (D11)."""

    try:
        every = max(1, int(getattr(service.config, "hosted_extract_every_turns", 20)))
    except (TypeError, ValueError):
        every = 20
    key = f"extract_hosted_turns:{session_key}"
    try:
        last = int(service.store.meta_get(key, "0") or "0")
    except (TypeError, ValueError):
        last = 0
    return user_turns - last >= every


def _mark_hosted(service: Any, session_key: str, user_turns: int) -> None:
    service.store.meta_set(f"extract_hosted_turns:{session_key}", str(user_turns))


def _has_hosted_from(service: Any, session_key: str) -> bool:
    """Whether an earlier signal span was skipped by the hosted cadence (M11)."""

    try:
        return bool(service.store.meta_get(f"hosted_from:{session_key}", ""))
    except Exception:  # noqa: BLE001 - a missing marker just means no catch-up
        return False


def _hosted_closed(service: Any, session_key: str) -> bool:
    """Whether this session already had its one close-time hosted pass (M12)."""

    try:
        return bool(
            service.store.meta_get(f"extract_hosted_closed:{session_key}", "")
        )
    except Exception:  # noqa: BLE001 - a missing marker just means no close pass
        return False


def _mark_hosted_closed(service: Any, session_key: str) -> None:
    service.store.meta_set(f"extract_hosted_closed:{session_key}", "1")


def _local_closed(service: Any, session_key: str) -> bool:
    """Whether this session already had its one close-time local pass (M12)."""

    try:
        return bool(service.store.meta_get(f"extract_local_closed:{session_key}", ""))
    except Exception:  # noqa: BLE001 - a missing marker just means no close pass
        return False


def _mark_local_closed(service: Any, session_key: str) -> None:
    service.store.meta_set(f"extract_local_closed:{session_key}", "1")


def _remember_hosted_start(service: Any, session_key: str, start: int) -> None:
    """Record where a cadence-skipped hosted span begins (plan M11)."""

    key = f"hosted_from:{session_key}"
    if not service.store.meta_get(key, ""):
        service.store.meta_set(key, str(max(0, int(start))))


def _hosted_span_start(service: Any, session_key: str, fallback: int) -> int:
    """Start at the oldest span a previous pass could not host, else the cursor."""

    try:
        raw = service.store.meta_get(f"hosted_from:{session_key}", "") or ""
        remembered = int(raw) if raw else None
    except (TypeError, ValueError):
        remembered = None
    if remembered is not None and remembered < fallback:
        return remembered
    return fallback


def _split_hosted_span(
    session: Any,
    *,
    start: int,
    end: int,
    max_tokens: int,
    diff_stat: str,
) -> list[tuple[int, int]]:
    """Split a span on message boundaries, oldest first (plan M15).

    Each chunk is measured with the same compressor the job uses, so the split
    matches the text the hosted call will actually see.
    """

    limit = max(1, int(max_tokens))
    # The same character budget compress_session applies (it has a 1,000 floor).
    budget = max(1_000, limit * 4)
    spans: list[tuple[int, int]] = []
    position = max(0, int(start))
    stop = max(position, int(end))
    while position < stop:
        # A single message always makes progress, even if it exceeds the limit;
        # compress_session then keeps the newest part of that one chunk.
        best = position + 1
        low, high = position + 1, stop
        while low <= high:
            middle = (low + high) // 2
            digest = extract.compress_session(
                session,
                diff_stat=diff_stat,
                max_tokens=limit,
                start=position,
                end=middle,
            )
            if digest.raw_chars <= budget:
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        spans.append((position, best))
        position = best
    return spans


def _queue_hosted_pass(
    service: Any,
    session: Any,
    session_key: str,
    *,
    start: int,
    end: int,
    diff_stat: str,
    source_paths: Iterable[str],
    session_store: Any,
    user_turns: int,
) -> list[int]:
    """Queue this pass's hosted chunks and advance the catch-up marker (M11, M15)."""

    max_tokens = int(
        getattr(service.config, "max_extract_input_tokens", extract.MAX_TEXT_TOKENS)
    )
    cap = max(1, int(getattr(service.config, "max_hosted_chunks_per_pass", 3)))
    spans = _split_hosted_span(
        session, start=start, end=end, max_tokens=max_tokens, diff_stat=diff_stat
    )
    jobs_queued: list[int] = []
    for chunk_start, chunk_end in spans[:cap]:
        if chunk_end <= chunk_start:
            continue
        jobs_queued.append(
            enqueue_session_extraction(
                service,
                session_key,
                diff_stat=diff_stat,
                source_paths=list(source_paths),
                session_store=session_store,
                start=chunk_start,
                end=chunk_end,
            )
        )
    marker = f"hosted_from:{session_key}"
    if len(spans) > cap:
        # Continue at the first chunk this pass did not queue.
        service.store.meta_set(marker, str(spans[cap][0]))
    else:
        service.store.meta_set(marker, "")
    # Consume the cadence only after the queue accepted the chunks; a failed
    # enqueue must not suppress the next hosted pass.
    _mark_hosted(service, session_key, user_turns)
    return jobs_queued


def extract_incremental(
    service: Any | None,
    session_key: str,
    *,
    diff_stat: str = "",
    source_paths: Iterable[str] = (),
    session_store: Any | None = None,
    trigger: str = "turn",
    force_hosted: bool = False,
) -> dict[str, Any] | None:
    """Extract only the messages after this session's cursor (plan D11).

    The local pass runs inline. A configured hosted model is queued for the same
    span only when a signal fired in it and the hosted cadence allows it. The
    cursor advances after the local save succeeds, so a message is never
    extracted twice by the same path.
    """

    if service is None:
        return None
    mode = str(getattr(service.config, "extraction", "auto"))
    if mode == "off":
        return {"session_key": session_key, "skipped": "extraction off"}
    if session_store is None:
        from unboundcode.sessions.manager import SessionStore

        session_store = SessionStore()
    session = _reload_session(session_store, session_key)
    if session is None:
        return {
            "session_key": session_key,
            "candidates": 0,
            "saved": [],
            "signals": [],
            "skipped": "no session",
        }
    total = len(session.messages)
    user_turns = sum(
        1 for message in session.messages if getattr(message, "role", "") == "user"
    )
    cursor = service.store.get_cursor(session_key)
    light_model = str(getattr(service.config, "light_model", "") or "")
    if total <= cursor:
        result: dict[str, Any] = {
            "session_key": session_key,
            "skipped": "up to date",
            "cursor": cursor,
            "trigger": trigger,
        }
        # Plan M12: a close gets its hosted look at the last span once, even
        # when the cadence skipped it during the session. The close marker
        # makes a repeated close do nothing.
        if (
            force_hosted
            and not _hosted_closed(service, session_key)
            and mode in ("auto", "light-model")
            and light_model
            and total
        ):
            try:
                span_start = int(
                    service.store.meta_get(f"extract_span:{session_key}", "0") or "0"
                )
            except (TypeError, ValueError):
                span_start = 0
            span_start = _hosted_span_start(
                service, session_key, min(max(0, span_start), total)
            )
            digest = extract.compress_session(
                session,
                diff_stat=diff_stat,
                start=span_start,
                max_tokens=int(
                    getattr(
                        service.config,
                        "max_extract_input_tokens",
                        extract.MAX_TEXT_TOKENS,
                    )
                ),
            )
            if digest.signals or _has_hosted_from(service, session_key):
                queued = _queue_hosted_pass(
                    service,
                    session,
                    session_key,
                    start=span_start,
                    end=total,
                    diff_stat=diff_stat,
                    source_paths=source_paths,
                    session_store=session_store,
                    user_turns=user_turns,
                )
                if queued:
                    _mark_hosted_closed(service, session_key)
                    result["hosted_job"] = queued[0]
        # Plan M12: with no hosted model, the same once-only close pass runs on
        # the local extractor over the last span instead.
        if (
            force_hosted
            and total
            and not (mode in ("auto", "light-model") and light_model)
            and not _local_closed(service, session_key)
        ):
            try:
                span_start = int(
                    service.store.meta_get(f"extract_span:{session_key}", "0") or "0"
                )
            except (TypeError, ValueError):
                span_start = 0
            span_start = min(max(0, span_start), total)
            if span_start < total:
                local = extract_session_locally(
                    service,
                    session_key,
                    diff_stat=diff_stat,
                    source_paths=source_paths,
                    session_store=session_store,
                    start=span_start,
                    end=total,
                    session=session,
                )
                _mark_local_closed(service, session_key)
                local["trigger"] = trigger
                local["cursor"] = total
                return local
        return result
    result = extract_session_locally(
        service,
        session_key,
        diff_stat=diff_stat,
        source_paths=source_paths,
        session_store=session_store,
        start=cursor,
        end=total,
        session=session,
    )
    result["trigger"] = trigger
    result["cursor"] = total

    signals = result.get("signals") or []
    # Plan M11: a remembered span is itself a reason to run the next allowed
    # pass, even when the new local span carries no signal of its own.
    catch_up = _has_hosted_from(service, session_key)
    # Plan M12: the cadence limits passes during the session only; a close
    # gets one more pass for spans not yet hosted, and the close marker makes
    # a repeated close do nothing.
    if force_hosted:
        hosted_allowed = not _hosted_closed(service, session_key)
    else:
        hosted_allowed = _hosted_allowed(service, session_key, user_turns)
    if mode in ("auto", "light-model") and light_model and (signals or catch_up):
        if hosted_allowed:
            # Plan M11: a span the cadence skipped earlier is covered now, and
            # M15 splits it so the oldest text is not cut.
            span_start = _hosted_span_start(service, session_key, cursor)
            queued = _queue_hosted_pass(
                service,
                session,
                session_key,
                start=span_start,
                end=total,
                diff_stat=diff_stat,
                source_paths=source_paths,
                session_store=session_store,
                user_turns=user_turns,
            )
            if queued:
                if force_hosted:
                    _mark_hosted_closed(service, session_key)
                result["hosted_job"] = queued[0]
        else:
            # Plan M11: remember the skipped span start; do not overwrite an
            # earlier one, because that span is still not hosted.
            _remember_hosted_start(service, session_key, cursor)
    return result


def maybe_extract_incremental(
    service: Any | None,
    session_key: str,
    *,
    user_turns: int,
    user_text: str = "",
    user_tokens: int | None = None,
    source_paths: Iterable[str] = (),
    session_store: Any | None = None,
    before_compaction: bool = False,
) -> dict[str, Any] | None:
    """Run an incremental pass only when a configured trigger fires (plan D11)."""

    if service is None or not session_key:
        return None
    config = getattr(service, "config", None)
    if config is None or str(getattr(config, "extraction", "auto")) == "off":
        return None
    try:
        every = max(1, int(getattr(config, "extract_every_turns", 10)))
    except (TypeError, ValueError):
        every = 10
    try:
        min_tokens = max(1, int(getattr(config, "extract_min_tokens", 2_000)))
    except (TypeError, ValueError):
        min_tokens = 2_000
    triggered = before_compaction or (
        bool(user_turns) and user_turns % every == 0
    )
    # Plan D11 counts the text accumulated since the last pass, not only the
    # current message. Callers that do not track it keep the per-message fallback.
    if not triggered and user_tokens is None:
        user_tokens = (len(user_text) + 3) // 4 if user_text else 0
    if not triggered and user_tokens:
        triggered = user_tokens >= min_tokens
    if not triggered:
        return None
    return extract_incremental(
        service,
        session_key,
        source_paths=source_paths,
        session_store=session_store,
        trigger="compaction" if before_compaction else "turn",
    )


def sweep_unextracted(
    service: Any,
    *,
    session_store: Any | None = None,
    idle_seconds: float = 3_600,
    limit: int | None = None,
    max_extract: int = 20,
) -> dict[str, Any]:
    """Extract sessions that were left behind, once their file is idle (D11).

    A crash or a killed terminal never calls close, so the cursor stays behind
    the JSONL message count. The one-hour idle guard keeps a session that is
    actively being written by another process out of this sweep.

    Plan M14: the project filter applies before any limit, already-extracted
    sessions do not take a slot, and one run extracts at most ``max_extract``
    sessions so a large history cannot monopolize the worker.
    """

    if session_store is None:
        from unboundcode.sessions.manager import SessionStore

        session_store = SessionStore()
    now = time.time()
    swept: list[dict[str, Any]] = []
    current_projects = {
        normalize_path(service.project_path),
    }
    worktree = getattr(service, "worktree_path", "") or ""
    if worktree:
        current_projects.add(normalize_path(worktree))
    # Plan M14: a 1,000-file listing measured about 22 s here, so after a clean
    # pass remember when it started. Later runs skip older, already-examined
    # files; the floor moves only when nothing was deferred, so an active or
    # failed session is never skipped out of the sweep.
    floor_key = (
        f"sweep_floor:{normalize_path(service.project_path)}:"
        f"{normalize_path(worktree) if worktree else ''}"
    )
    try:
        floor = float(service.store.meta_get(floor_key, "") or 0) or None
    except (TypeError, ValueError):
        floor = None
    started = now
    complete = True
    deferred: float | None = None
    extracted = 0
    for summary in session_store.list_sessions(
        project_path=service.project_path, limit=limit, since=floor
    ):
        key = str(summary.get("key") or "")
        if not key:
            continue
        # A sweep service is scoped to one checkout. Extracting another
        # project's JSONL here would save its candidates under the wrong
        # project_path, so only sessions from this checkout are eligible.
        session_project = str(summary.get("project_path") or "")
        if (
            not session_project
            or normalize_path(session_project) not in current_projects
        ):
            continue
        try:
            cursor = service.store.get_cursor(key)
        except Exception:  # noqa: BLE001 - one bad session never stops the sweep
            continue
        if int(summary.get("message_count") or 0) <= cursor:
            continue
        updated_at = float(summary.get("updated_at") or 0)
        # Plan M14: zero disables the idle wait. A filesystem mtime can be a
        # moment ahead of the process clock, and that must not make a file look
        # actively written when the caller asked to sweep it now.
        if idle_seconds > 0 and now - updated_at < idle_seconds:
            # Still being written; the floor must stay at or below this file so
            # it remains eligible next hour.
            deferred = updated_at if deferred is None else min(deferred, updated_at)
            continue
        try:
            result = extract_incremental(
                service,
                key,
                session_store=session_store,
                trigger="sweep",
            )
        except Exception as error:  # noqa: BLE001
            result = {"session_key": key, "error": type(error).__name__}
            deferred = updated_at if deferred is None else min(deferred, updated_at)
        swept.append(result or {"session_key": key})
        if result and "cursor" in result:
            extracted += 1
            if extracted >= max(1, int(max_extract)):
                complete = False
                break
    if limit is not None and len(swept) >= max(1, int(limit)):
        complete = False
    if complete:
        # Filesystem mtimes can lag the system clock by a moment; keep the last
        # minute eligible rather than risk skipping a just-crashed session.
        # A deferred session pulls the floor down to just before itself, so the
        # older files this pass fully examined are still skipped next time.
        base = started if deferred is None else min(started, deferred)
        service.store.meta_set(floor_key, str(max(0.0, base - 60.0)))
    return {"swept": swept, "count": len(swept)}


def finish_session_extraction(
    service: Any | None,
    session_key: str,
    *,
    diff_stat: str = "",
    source_paths: Iterable[str] = (),
    session_store: Any | None = None,
) -> dict[str, Any] | None:
    """Close-time pass: extract the remainder, then run one final hosted pass.

    With no hosted model configured, the final pass runs on the local extractor
    instead (plan M12).
    """

    return extract_incremental(
        service,
        session_key,
        diff_stat=diff_stat,
        source_paths=source_paths,
        session_store=session_store,
        trigger="close",
        force_hosted=True,
    )


class JobWorker:
    """Claim and run background memory jobs."""

    def __init__(
        self,
        service: Any,
        *,
        session_store: Any | None = None,
        extraction: str | None = None,
        light_model: str | None = None,
        caller: Callable[[str, str], Awaitable[str]] | None = None,
        poll_seconds: float = 1.0,
    ):
        self.service = service
        self.session_store = session_store
        self._extraction_override = extraction
        self._light_model_override = light_model
        self.extraction = extraction or str(
            getattr(service.config, "extraction", "auto")
        )
        self.light_model = (
            light_model
            if light_model is not None
            else str(getattr(service.config, "light_model", "") or "")
        )
        self.caller = caller
        self.poll_seconds = max(0.1, poll_seconds)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_result: WorkerResult | None = None

    # ── Lifecycle ──────────────────────────────────────────────────────

    def wake(self) -> None:
        """Wake a waiting worker, for example from ``jobs/tick``."""

        self._wake.set()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self.run_forever,
            name="unboundcode-memory-worker",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def run_forever(self) -> None:
        while not self._stop.is_set():
            try:
                result = self.run_once()
            except Exception:  # noqa: BLE001 - a worker cycle must not die
                logger.exception("memory worker cycle failed")
                result = None
            if result is None:
                self._wake.wait(self.poll_seconds)
                self._wake.clear()

    # ── One job ────────────────────────────────────────────────────────

    def _refresh_extraction(self) -> None:
        """Read the mode at claim time, not only at worker construction.

        The dashboard writes the mode through the same ``MemoryConfig`` object
        this service holds, so switching Off (or to a hosted model) must apply
        to the next job without restarting the server. Explicit constructor
        overrides stay fixed for tests and embedding callers.
        """

        if self._extraction_override is None:
            self.extraction = str(getattr(self.service.config, "extraction", "auto"))
        if self._light_model_override is None:
            self.light_model = str(
                getattr(self.service.config, "light_model", "") or ""
            )

    def run_once(self) -> WorkerResult | None:
        self._refresh_extraction()
        extraction_on = self.extraction != "off"
        job = jobs.claim(self.service.store, extraction_on=extraction_on)
        if job is None:
            return None
        service, owned = self._service_for(job.payload)
        try:
            detail = self._handle(job, service)
        except Exception as error:  # noqa: BLE001 - one job never kills the worker
            jobs.fail(self.service.store, job, f"{type(error).__name__}: {error}")
            result = WorkerResult(
                job_id=job.id,
                kind=job.kind,
                ok=False,
                detail={"error": f"{type(error).__name__}: {str(error)[:300]}"},
            )
        else:
            jobs.complete(self.service.store, job, detail)
            result = WorkerResult(
                job_id=job.id,
                kind=job.kind,
                ok=True,
                detail=detail,
            )
        finally:
            if owned:
                service.close()
        self.last_result = result
        return result

    def _service_for(self, payload: dict[str, Any]) -> tuple[Any, bool]:
        project = payload.get("project_path")
        if not project:
            return self.service, False
        worktree = payload.get("worktree_path") or project
        # Staleness and fact writes are per checkout, so the worktree must match
        # too, not only the project (plan 8.1).
        if (
            normalize_path(project) == self.service.project_path
            and normalize_path(worktree) == self.service.worktree_path
        ):
            return self.service, False
        from unboundcode.runtime import build_memory_service

        return (
            build_memory_service(
                self.service.config,
                db_path=self.service.db_path,
                project_path=project,
                worktree_path=payload.get("worktree_path") or project,
            ),
            True,
        )

    def _handle(self, job: jobs.Job, service: Any) -> dict[str, Any]:
        if job.kind == "extract_session":
            return self._extract_session(job, service)
        if job.kind == "staleness":
            stale = service.staleness()
            return {"stale": len(stale), "items": stale[:20]}
        if job.kind == "repo_sync":
            if not hasattr(service, "sync_repo"):
                raise RuntimeError("this memory service does not support repo sync")
            return {"sync": service.sync_repo()}
        if job.kind == "embed":
            fact_id = job.payload.get("fact_id")
            if fact_id not in (None, ""):
                try:
                    embedded = service.embed_fact(int(fact_id))
                except StoreError as error:
                    if error.code == "NOT_FOUND":
                        # The fact was deleted or removed from the index while
                        # queued; retrying cannot succeed, so discard the job.
                        return {"fact_id": int(fact_id), "embedded": False, "skipped": "gone"}
                    raise
                return {"fact_id": int(fact_id), "embedded": embedded}
            return {"embedded": service.embed_missing(limit=100)}
        if job.kind == "digest":
            fact = service.digest(project_path=job.payload.get("project_path"))
            return {"fact_id": fact.id if fact else None}
        if job.kind == "consolidate":
            return {"consolidate": service.consolidate()}
        if job.kind == "prune":
            return {"prune": service.prune()}
        if job.kind == "promote":
            from unboundcode.memstore.extract import promote_pending

            marked = [
                fact_id
                for fact_id in promote_pending(service)
                if service.mark_promotable(fact_id)
            ]
            return {"promotable": marked}
        if job.kind == "extract_sweep":
            return sweep_unextracted(service, session_store=self.session_store)
        raise ValueError(f"unsupported job kind: {job.kind}")

    def _extract_session(self, job: jobs.Job, service: Any) -> dict[str, Any]:
        if self.extraction == "off":
            raise RuntimeError("extraction is disabled")
        payload = job.payload or {}
        session_key = str(payload.get("session_key") or "")
        if not session_key:
            raise ValueError("extract_session payload has no session_key")
        store = self.session_store
        if store is None:
            from unboundcode.sessions.manager import SessionStore

            store = SessionStore()
        session = _reload_session(store, session_key)
        if session is None:
            # A queued job can outlive its JSONL (a deleted or archived
            # session). No retry can succeed, so discard it the way an embed
            # job discards a fact that is already gone.
            return {"session_key": session_key, "skipped": "session gone"}
        start = max(0, int(payload.get("start") or 0))
        end_value = payload.get("end")
        end = int(end_value) if end_value is not None else None
        digest = extract.compress_session(
            session,
            diff_stat=str(payload.get("diff_stat") or ""),
            max_tokens=int(
                getattr(service.config, "max_extract_input_tokens", extract.MAX_TEXT_TOKENS)
            ),
            start=start,
            end=end,
        )
        source_paths = [
            str(path) for path in (payload.get("source_paths") or []) if path
        ]
        mode = self.extraction
        # Both the mode and the model are read at claim time. A queued job must
        # not pin the model that was configured when it was enqueued (plan 4.3).
        model = self.light_model if mode in ("auto", "light-model") else ""
        from unboundcode.memstore import budget
        decisions: dict[int, dict[str, Any]] | None = None
        decision_meta: dict[str, Any] = {}
        fallback: str | None = None
        if mode in ("auto", "light-model") and model:
            try:
                reservation = budget.reserve(
                    model, digest.tokens + extract.PROMPT_OVERHEAD_TOKENS
                )
            except budget.BudgetRefused as refusal:
                # Plan 10.6.4: a refused hosted call falls back to the local pass.
                fallback = str(refusal)
                model = ""
            else:
                try:
                    try:
                        hosted = asyncio.run(
                            extract.extract_with_light_model(
                                digest,
                                model=model,
                                caller=self.caller,
                                source_paths=source_paths,
                                max_candidates=_max_candidates(service),
                            )
                        )
                    except Exception as error:  # noqa: BLE001 - fall back, never lose the span
                        hosted = None
                        fallback = (
                            "hosted extraction failed: "
                            f"{type(error).__name__}"
                        )
                    if hosted is None:
                        # Plan D12: a failed hosted call falls back to the local
                        # path. None means no usable answer; [] is a real empty
                        # answer and must not trigger a fallback.
                        model = ""
                        fallback = (
                            fallback
                            or "hosted extraction returned no usable candidates"
                        )
                    else:
                        candidates = hosted
                        from unboundcode.memstore import decision as decision_module

                        decision_configured = (
                            decision_module.parse_model(
                                getattr(service.config, "decision_model", "")
                            )
                            is not None
                        )
                        if decision_configured:
                            # Plan 3.3: with a decision model configured, the
                            # light model never decides, even when the call
                            # fails or its key is missing; the candidates stay
                            # pending ADDs for the deterministic gate.
                            candidates, decisions, decision_meta = _decision_pass(
                                service, candidates, triage=False
                            )
                            if decision_meta.get("fallback"):
                                fallback = str(decision_meta["fallback"])
                        else:
                            decisions = (
                                asyncio.run(
                                    extract.decide_with_light_model(
                                        service,
                                        candidates,
                                        model=model,
                                        caller=self.caller,
                                    )
                                )
                                if candidates
                                else {}
                            )
                            if decisions is None:
                                # Plan 6.3, M10: a refused or invalid decision
                                # call keeps the hosted candidates as pending.
                                # Without a decision no candidate can supersede
                                # an existing fact; review resolves any
                                # contradiction.
                                fallback = "hosted decisions were not valid"
                finally:
                    budget.release(reservation)
        if not model:
            candidates = extract.detect_candidates(
                digest.user_text,
                source_paths=source_paths,
                max_candidates=_max_candidates(service),
            )
            candidates, decisions, decision_meta = _decision_pass(
                service, candidates, triage=True
            )
            if decision_meta.get("fallback"):
                fallback = str(decision_meta["fallback"])
        saved = extract.save_candidates(
            service,
            candidates,
            session_id=session_key,
            decisions=decisions,
        )
        cursor_end = (
            len(session.messages)
            if end is None
            else min(max(start, int(end)), len(session.messages))
        )
        service.store.set_cursor(session_key, cursor_end)
        return {
            "session_key": session_key,
            "tokens": digest.tokens,
            "candidates": len(candidates),
            "saved": saved,
            "model": model or None,
            "decision_model": decision_meta.get("decision_model"),
            "decision_calls": int(decision_meta.get("decision_calls") or 0),
            "triage_dropped": int(decision_meta.get("triage_dropped") or 0),
            "fallback": fallback,
            "signals": sorted(digest.signals),
            "span": [start, cursor_end],
        }

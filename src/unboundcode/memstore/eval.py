"""A small, reproducible recall@5 evaluation for the memory engine.

The default pair set is deliberately local and deterministic: it checks that
the store, scope filter, FTS, vector path, and fusion work together without
requiring a hosted model or a network fetch. A project can pass its own pairs
with ``memory eval --pairs FILE``.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

from unboundcode.memstore import MemoryService
from unboundcode.memstore.util import normalize_text


@dataclass(frozen=True, slots=True)
class EvalPair:
    query: str
    fact: str
    subject: str = ""


_RAW_PAIRS: tuple[tuple[str, str], ...] = (
    ("pnpm dependency installs", "Use pnpm for dependency installs"),
    ("jwt refresh tokens", "The auth service refreshes JWT tokens"),
    ("sqlite wal mode", "SQLite runs in WAL mode for the local index"),
    ("checkpoint restore lock", "Checkpoint restore takes the checkout lock"),
    ("repo fact files", "Project facts live in .unboundcode/memory/facts"),
    ("vector rrf fusion", "Retrieval fuses FTS and vectors with reciprocal rank fusion"),
    ("worktree presence", "A worktree-only fact stays invisible on main"),
    ("extraction pending", "Extracted candidates stay pending until confirmed"),
    ("secret scan", "The write gate rejects content that looks like a secret"),
    ("memory budget", "The per-turn memory part stays under 700 tokens"),
    ("delta injection", "Only newly changed memory versions are injected"),
    ("compaction strip", "Compaction strips memory parts before summarizing"),
    ("capability gate", "A denied memory write never falls through to approval"),
    ("hard delete", "Hard delete requires MEMORY_DELETE and a config opt-in"),
    ("source hash", "A changed source file marks its fact needs_review"),
    ("supersede history", "Superseded facts stay available for audit"),
    ("feedback delta", "Background feedback changes only the local delta"),
    ("pinned facts", "Pinned facts are never auto-pruned"),
    ("repo sync branch", "A branch switch updates repo_file presence"),
    ("duplicate uid", "Two fact files with one uid are reported by doctor"),
    ("repo size cap", "A fact file larger than the repo cap is rejected"),
    ("atomic write", "Fact files are written through a temp file then replaced"),
    ("global facts", "Global facts never create a repository file"),
    ("source paths", "Project facts cite repository-relative source paths"),
    ("worktree key", "Every checkout shares the main checkout project key"),
    ("session key", "Session extraction is idempotent by session key"),
    ("job lease", "An expired job lease is claimable by another worker"),
    ("embed epoch", "The embedding epoch invalidates the matrix cache"),
    ("fix ignore", "memory init --repo can fix an ignored memory directory"),
    ("legacy migration", "Migration preserves original timestamps and uids"),
)

DEFAULT_PAIRS: tuple[EvalPair, ...] = tuple(
    EvalPair(query=query, fact=fact) for query, fact in _RAW_PAIRS
)


def load_pairs(path: str | Path) -> list[EvalPair]:
    """Load pairs from JSON or JSONL: ``{"query": ..., "fact": ...}``."""

    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    records: list[Any]
    try:
        parsed = json.loads(text)
    except ValueError:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        records = parsed if isinstance(parsed, list) else parsed.get("pairs", [])
    pairs: list[EvalPair] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        query = str(record.get("query") or "").strip()
        fact = str(record.get("fact") or record.get("content") or "").strip()
        if query and fact:
            pairs.append(
                EvalPair(
                    query=query,
                    fact=normalize_text(fact),
                    subject=str(record.get("subject") or "").strip(),
                )
            )
    return pairs


def seed_pairs(service: MemoryService, pairs: Iterable[EvalPair]) -> list[int]:
    """Seed a temporary/eval store; existing exact duplicates are merged."""

    ids: list[int] = []
    for index, pair in enumerate(pairs, start=1):
        result = service.save(
            pair.fact,
            scope="project",
            subject=pair.subject or f"eval {index}",
            storage="user",
            tags=["eval"],
        )
        ids.append(result.fact.id)
    return ids


def run_eval(
    service: MemoryService,
    pairs: Iterable[EvalPair] = DEFAULT_PAIRS,
    *,
    limit: int = 5,
) -> dict[str, Any]:
    """Return recall@k plus per-case detail for a pair set."""

    cases = list(pairs)
    details: list[dict[str, Any]] = []
    hits = 0
    for pair in cases:
        expected = normalize_text(pair.fact)
        results = service.search(pair.query, limit=max(1, min(int(limit), 20)))
        rank = next(
            (
                index
                for index, hit in enumerate(results, start=1)
                if normalize_text(hit.fact.content) == expected
            ),
            None,
        )
        if rank is not None:
            hits += 1
        details.append(
            {
                "query": pair.query,
                "expected": expected[:160],
                "rank": rank,
                "returned": [
                    {"uid": hit.fact.uid, "score": round(hit.score, 6)}
                    for hit in results
                ],
            }
        )
    total = len(cases)
    return {
        "cases": total,
        "hits": hits,
        "limit": max(1, int(limit)),
        "recall_at_k": (hits / total) if total else 0.0,
        "ok": bool(total and hits / total >= 0.80),
        "details": details,
    }


@dataclass(frozen=True, slots=True)
class ExtractCase:
    """One labeled transcript and the durable facts a reviewer expects."""

    messages: tuple[dict[str, Any], ...]
    facts: tuple[dict[str, str], ...]


def load_extract_cases(path: str | Path) -> list[ExtractCase]:
    """Load ``{"messages": [...], "facts": [...]}`` records from JSON/JSONL."""

    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
    except ValueError:
        records: list[Any] = [
            json.loads(line) for line in text.splitlines() if line.strip()
        ]
    else:
        records = parsed if isinstance(parsed, list) else parsed.get("cases", [])
    cases: list[ExtractCase] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        messages = tuple(
            message
            for message in record.get("messages") or []
            if isinstance(message, dict) and message.get("role")
        )
        facts = tuple(
            {
                "content": str(fact.get("content") or "").strip(),
                "type": str(fact.get("type") or "fact").strip(),
            }
            for fact in record.get("facts") or []
            if isinstance(fact, dict) and str(fact.get("content") or "").strip()
        )
        if messages:
            cases.append(ExtractCase(messages=messages, facts=facts))
    return cases


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", normalize_text(text)))


def _overlap(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run_extract_eval(
    cases: Iterable[ExtractCase],
    *,
    model: str = "",
    caller: Any | None = None,
    max_candidates: int = 40,
) -> dict[str, Any]:
    """Measure extraction precision and recall per fact type (plan D12).

    The local path is always measured. When ``model`` is set the hosted path is
    measured too, and its evidence check applies exactly as in production.
    """

    from unboundcode.memstore import extract
    from unboundcode.sessions.manager import (
        ConversationSession,
        SessionKey,
        SessionMessage,
    )

    case_list = list(cases)
    expected_total = 0
    expected_found = 0
    candidate_total = 0
    candidate_matched = 0
    by_type: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []
    for case in case_list:
        session = ConversationSession(
            key=SessionKey(session_id="eval"),
            messages=[SessionMessage.from_dict(dict(message)) for message in case.messages],
        )
        digest = extract.compress_session(session)
        if model:
            candidates = (
                asyncio.run(
                    extract.extract_with_light_model(
                        digest,
                        model=model,
                        caller=caller,
                        max_candidates=max_candidates,
                    )
                )
                or []
            )
        else:
            candidates = extract.detect_candidates(
                digest.user_text,
                max_candidates=max_candidates,
            )
        found: list[str] = []
        for expected in case.facts:
            bucket = by_type.setdefault(
                expected["type"],
                {"expected": 0, "found": 0, "candidates": 0, "matched": 0},
            )
            bucket["expected"] += 1
            expected_total += 1
            if any(
                _overlap(expected["content"], candidate.content) >= 0.6
                for candidate in candidates
            ):
                bucket["found"] += 1
                expected_found += 1
                found.append(expected["content"][:120])
        for candidate in candidates:
            candidate_total += 1
            bucket = by_type.setdefault(
                candidate.type,
                {"expected": 0, "found": 0, "candidates": 0, "matched": 0},
            )
            bucket["candidates"] += 1
            if any(
                _overlap(candidate.content, expected["content"]) >= 0.6
                for expected in case.facts
            ):
                bucket["matched"] += 1
                candidate_matched += 1
        details.append(
            {
                "expected": len(case.facts),
                "found": found,
                "candidates": [candidate.content[:160] for candidate in candidates],
                "signals": sorted(digest.signals),
            }
        )
    recall = expected_found / expected_total if expected_total else 0.0
    precision = candidate_matched / candidate_total if candidate_total else 0.0
    return {
        "cases": len(case_list),
        "expected": expected_total,
        "found": expected_found,
        "candidates": candidate_total,
        "precision": precision,
        "recall": recall,
        "by_type": by_type,
        "path": "hosted" if model else "local",
        "ok": bool(expected_total and recall >= 0.80),
        "details": details,
    }


# ── Decision and triage evaluation (decision-model plan 8) ───────────────

_RELATION_FROM_ACTION = {
    "ADD": "new",
    "NOOP": "same",
    "UPDATE": "refines",
    "SUPERSEDE": "replaces",
}


@dataclass(frozen=True, slots=True)
class DecisionNeighbour:
    content: str
    subject: str = ""
    predicate: str = ""
    status: str = "active"


@dataclass(frozen=True, slots=True)
class DecisionCase:
    """One labeled candidate, its neighbours, and the expected answer."""

    candidate: Any
    neighbours: tuple[DecisionNeighbour, ...]
    relation: str
    target: int | None = None


def load_decision_cases(path: str | Path) -> list[DecisionCase]:
    """Load labeled decision rows from JSON/JSONL (plan 8).

    Each record is ``{"candidate": {...}, "neighbours": [...],
    "relation": "new|same|refines|replaces", "target": int|null}``.
    """

    from unboundcode.memstore.extract import Candidate

    source = Path(path).expanduser()
    text = source.read_text(encoding="utf-8")
    try:
        parsed = json.loads(text)
    except ValueError:
        records: list[Any] = [
            json.loads(line) for line in text.splitlines() if line.strip()
        ]
    else:
        records = parsed if isinstance(parsed, list) else parsed.get("cases", [])
    cases: list[DecisionCase] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        raw_candidate = record.get("candidate")
        relation = str(record.get("relation") or "").strip().lower()
        if not isinstance(raw_candidate, dict) or relation not in _RELATION_FROM_ACTION.values():
            continue
        content = str(raw_candidate.get("content") or "").strip()
        if not content:
            continue
        candidate = Candidate(
            type=str(raw_candidate.get("type") or "fact"),
            scope=str(raw_candidate.get("scope") or "project"),
            subject=str(raw_candidate.get("subject") or content[:80]),
            predicate=(str(raw_candidate["predicate"]) if raw_candidate.get("predicate") else None),
            content=content,
        )
        neighbours = tuple(
            DecisionNeighbour(
                content=str(item.get("content") or "").strip(),
                subject=str(item.get("subject") or "").strip(),
                predicate=str(item.get("predicate") or "").strip(),
                status=str(item.get("status") or "active"),
            )
            for item in record.get("neighbours") or []
            if isinstance(item, dict) and str(item.get("content") or "").strip()
        )
        target = record.get("target")
        try:
            target_index = int(target) if target is not None else None
        except (TypeError, ValueError):
            target_index = None
        if target_index is not None and not 0 <= target_index < len(neighbours):
            target_index = None
        if relation == "new":
            # A new fact has no neighbour to target; a stale column in a
            # labeled row must not make both methods look wrong.
            target_index = None
        cases.append(
            DecisionCase(
                candidate=candidate,
                neighbours=neighbours,
                relation=relation,
                target=target_index,
            )
        )
    return cases


class _NeighbourService:
    """The tiny seam ``_decision_request`` needs, backed by a labeled row."""

    def __init__(self, neighbours: Iterable[DecisionNeighbour]):
        self._facts = [
            SimpleNamespace(
                id=index,
                subject=neighbour.subject,
                content=neighbour.content,
                status=neighbour.status,
            )
            for index, neighbour in enumerate(neighbours, start=1)
        ]

    def decision_neighbours(self, candidate: Any, *, k: int = 3) -> list[Any]:
        del candidate
        return self._facts[: max(1, k)]


def _new_bucket() -> dict[str, Any]:
    return {
        "cases": 0,
        "relation_correct": 0,
        "target_correct": 0,
        "targeted_cases": 0,
        "targeted_correct": 0,
        "by_relation": {},
    }


def _add_bucket(
    bucket: dict[str, Any],
    expected_relation: str,
    expected_target: int | None,
    relation: str,
    target: int | None,
) -> bool:
    bucket["cases"] += 1
    correct = relation == expected_relation
    if correct:
        bucket["relation_correct"] += 1
    if target == expected_target:
        bucket["target_correct"] += 1
    if expected_relation != "new":
        bucket["targeted_cases"] += 1
        if target == expected_target:
            bucket["targeted_correct"] += 1
    row = bucket["by_relation"].setdefault(
        expected_relation, {"cases": 0, "correct": 0}
    )
    row["cases"] += 1
    if correct:
        row["correct"] += 1
    return correct


def _finish_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    cases = bucket["cases"]
    targeted = bucket["targeted_cases"]
    return {
        "cases": cases,
        "relation_accuracy": (
            bucket["relation_correct"] / cases if cases else 0.0
        ),
        "target_accuracy": (
            bucket["target_correct"] / cases if cases else 0.0
        ),
        "target_accuracy_targeted": (
            bucket["targeted_correct"] / targeted if targeted else 0.0
        ),
        "by_relation": {
            relation: {
                "cases": row["cases"],
                "accuracy": row["correct"] / row["cases"] if row["cases"] else 0.0,
            }
            for relation, row in bucket["by_relation"].items()
        },
    }


def _deterministic_prediction(
    candidate: Any, neighbours: tuple[DecisionNeighbour, ...]
) -> tuple[str, int | None, float]:
    """The write gate's baseline: exact match, same key, then overlap bands."""

    if not neighbours:
        return "new", None, 0.0
    expected = normalize_text(candidate.content)
    for index, neighbour in enumerate(neighbours):
        if normalize_text(neighbour.content) == expected:
            return "same", index, 1.0
    if candidate.subject and candidate.predicate:
        for index, neighbour in enumerate(neighbours):
            if (
                neighbour.predicate
                and normalize_text(neighbour.subject) == normalize_text(candidate.subject)
                and normalize_text(neighbour.predicate)
                == normalize_text(candidate.predicate)
            ):
                return "replaces", index, 0.8
    scores = [_overlap(candidate.content, item.content) for item in neighbours]
    best = max(range(len(scores)), key=lambda index: scores[index])
    if scores[best] >= 0.80:
        return "same", best, scores[best]
    if scores[best] >= 0.50:
        return "refines", best, scores[best]
    return "new", None, scores[best]


def _decision_prediction(
    client: Any,
    case: DecisionCase,
    *,
    timeout: float,
) -> tuple[str, int | None, float] | None:
    from unboundcode.memstore import extract

    service = _NeighbourService(case.neighbours)
    state, questions, ids = extract._decision_request(
        service, [case.candidate], triage=False, decide=True
    )
    answers = client.decide(state, questions, timeout=timeout)
    relation_answer = answers.get("c1_relation")
    if relation_answer is None:
        return None
    relation = str(relation_answer.value)
    probability = float(
        relation_answer.probabilities.get(relation, relation_answer.confidence)
    )
    target: int | None = None
    target_probability = probability
    target_answer = answers.get("c1_target")
    if target_answer is not None and relation != "new":
        local = str(target_answer.value)
        if local in ids.get(0, {}):
            target = ids[0][local] - 1
            target_probability = float(
                target_answer.probabilities.get(local, target_answer.confidence)
            )
    confidence = (
        probability
        if relation == "new" or target is None
        else probability * target_probability
    )
    return relation, target, confidence


def _light_prediction(
    case: DecisionCase,
    *,
    model: str,
    caller: Any | None,
) -> tuple[str, int | None, float] | None:
    from unboundcode.memstore import extract

    decisions = asyncio.run(
        extract.decide_with_light_model(
            _NeighbourService(case.neighbours),
            [case.candidate],
            model=model,
            caller=caller,
        )
    )
    if not decisions or 0 not in decisions:
        return None
    decision = decisions[0]
    relation = _RELATION_FROM_ACTION.get(str(decision.get("action")), "new")
    target = None
    if decision.get("target_id") is not None:
        target = int(decision["target_id"]) - 1
    return relation, target, float(decision.get("confidence") or 0.0)


def _calibration_rows(
    samples: list[tuple[float, bool]], *, act: float, review: float
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    buckets = [{"cases": 0, "errors": 0} for _ in range(10)]
    for confidence, correct in samples:
        index = max(0, min(9, int(confidence * 10)))
        buckets[index]["cases"] += 1
        if not correct:
            buckets[index]["errors"] += 1
    rows = [
        {
            "band": f"{index / 10:.1f}-{(index + 1) / 10:.1f}",
            "cases": bucket["cases"],
            "error_rate": (
                bucket["errors"] / bucket["cases"] if bucket["cases"] else 0.0
            ),
        }
        for index, bucket in enumerate(buckets)
        if bucket["cases"]
    ]

    def band_error(low: float, high: float | None = None) -> dict[str, Any]:
        selected = [
            correct
            for confidence, correct in samples
            if confidence >= low and (high is None or confidence < high)
        ]
        return {
            "cases": len(selected),
            "error_rate": (
                1.0 - sum(selected) / len(selected) if selected else 0.0
            ),
        }

    return rows, {
        "act": {"threshold": act, **band_error(act)},
        "review": {"threshold": review, **band_error(review, act)},
    }


def run_decision_eval(
    cases: Iterable[DecisionCase],
    *,
    client: Any | None = None,
    light_model: str = "",
    caller: Any | None = None,
    act: float = 0.85,
    review: float = 0.55,
    timeout: float = 8.0,
) -> dict[str, Any]:
    """Compare the deterministic gate, light model, and decision model (plan 8)."""

    case_list = list(cases)
    buckets = {"deterministic": _new_bucket()}
    if light_model:
        buckets["light_model"] = _new_bucket()
    if client is not None:
        buckets["decision_model"] = _new_bucket()
    samples: list[tuple[float, bool]] = []
    details: list[dict[str, Any]] = []
    for case in case_list:
        predictions: dict[str, tuple[str, int | None, float] | None] = {
            "deterministic": _deterministic_prediction(
                case.candidate, case.neighbours
            )
        }
        if light_model:
            try:
                predictions["light_model"] = _light_prediction(
                    case, model=light_model, caller=caller
                )
            except Exception:  # noqa: BLE001 - one failed case never stops the eval
                predictions["light_model"] = None
        if client is not None:
            try:
                predictions["decision_model"] = _decision_prediction(
                    client, case, timeout=timeout
                )
            except Exception:  # noqa: BLE001 - fall back is recorded as a miss
                predictions["decision_model"] = None
        row: dict[str, Any] = {
            "expected_relation": case.relation,
            "expected_target": case.target,
            "predictions": {},
        }
        for name, prediction in predictions.items():
            if prediction is None:
                if name == "decision_model":
                    # Count a provider failure as a miss, not as a skipped row;
                    # otherwise a broken client would look perfectly accurate.
                    _add_bucket(
                        buckets[name], case.relation, case.target, "__failed__", -1
                    )
                    # A provider failure has no confidence to calibrate. The
                    # miss still counts in the accuracy bucket above, but a
                    # 0.0 sample would falsely widen the bottom band (plan 8).
                    row["predictions"][name] = {"error": "no usable answer"}
                else:
                    row["predictions"][name] = None
                continue
            relation, target, confidence = prediction
            correct = _add_bucket(
                buckets[name], case.relation, case.target, relation, target
            )
            row["predictions"][name] = {
                "relation": relation,
                "target": target,
                "confidence": round(confidence, 4),
                "correct": correct,
            }
            if name == "decision_model":
                # Plan 4.4 makes confidence p x t for targeted relations, so a
                # high-confidence correct relation with the wrong target is a
                # wrong action. Calibration must count that as an error in the
                # act band, not credit the relation alone.
                action_correct = correct and (
                    case.relation == "new" or target == case.target
                )
                samples.append((confidence, action_correct))
        details.append(row)
    calibration, bands = _calibration_rows(samples, act=act, review=review)
    completed = {name: _finish_bucket(bucket) for name, bucket in buckets.items()}
    return {
        "cases": len(case_list),
        "methods": completed,
        "calibration": calibration,
        "bands": bands,
        "ok": bool(case_list),
        "details": details,
    }


def run_triage_eval(
    cases: Iterable[ExtractCase],
    *,
    client: Any,
    act: float = 0.85,
    review: float = 0.55,
    timeout: float = 8.0,
    max_candidates: int = 40,
) -> dict[str, Any]:
    """Measure durable-candidate precision and recall after triage (plan 8)."""

    from unboundcode.memstore import extract
    from unboundcode.sessions.manager import (
        ConversationSession,
        SessionKey,
        SessionMessage,
    )

    case_list = list(cases)
    expected_total = 0
    found_total = 0
    kept_total = 0
    matched_total = 0
    dropped_total = 0
    fallback_cases = 0
    samples: list[tuple[float, bool]] = []
    details: list[dict[str, Any]] = []
    empty_service = SimpleNamespace()
    for case in case_list:
        session = ConversationSession(
            key=SessionKey(session_id="eval"),
            messages=[
                SessionMessage.from_dict(dict(message)) for message in case.messages
            ],
        )
        digest = extract.compress_session(session)
        candidates = extract.detect_candidates(
            digest.user_text,
            max_candidates=max_candidates,
        )
        outcome = extract.decide_with_decision_model(
            empty_service,
            candidates,
            client,
            act=act,
            review=review,
            timeout=timeout,
            triage=True,
            decide=False,
        )
        kept = list(outcome.candidates or [])
        kept_total += len(kept)
        dropped_total += outcome.dropped
        if outcome.fallback:
            fallback_cases += 1
        expected = [fact["content"] for fact in case.facts]
        # Plan 8: calibrate the durable probability against the same labeled
        # facts precision and recall use. A candidate with no answer (failed
        # call) has no probability and is not a calibration sample.
        for index, candidate in enumerate(candidates):
            probability = outcome.durable.get(index)
            if probability is None:
                continue
            durable_expected = any(
                _overlap(candidate.content, content) >= 0.6
                for content in expected
            )
            samples.append((probability, durable_expected))
        expected_total += len(expected)
        matched_expected: set[int] = set()
        matched_kept: set[int] = set()
        for expected_index, content in enumerate(expected):
            for kept_index, candidate in enumerate(kept):
                if kept_index in matched_kept:
                    continue
                if _overlap(content, candidate.content) >= 0.6:
                    matched_expected.add(expected_index)
                    matched_kept.add(kept_index)
                    break
        found_total += len(matched_expected)
        matched_total += len(matched_kept)
        details.append(
            {
                "expected": expected,
                "kept": [candidate.content[:160] for candidate in kept],
                "dropped": outcome.dropped,
                "fallback": outcome.fallback,
            }
        )
    recall = found_total / expected_total if expected_total else 0.0
    precision = matched_total / kept_total if kept_total else 0.0
    calibration, bands = _calibration_rows(samples, act=act, review=review)
    return {
        "cases": len(case_list),
        "expected": expected_total,
        "found": found_total,
        "kept": kept_total,
        "matched": matched_total,
        "dropped": dropped_total,
        "fallback_cases": fallback_cases,
        "precision": precision,
        "recall": recall,
        "calibration": calibration,
        "bands": bands,
        # Keeping every regex candidate after a failed call looks like perfect
        # recall, so a fallback case is not a clean measurement (R6, plan 8).
        "ok": bool(expected_total and recall >= 0.80 and not fallback_cases),
        "details": details,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * fraction))))
    return ordered[index]


def _measure_pairs(
    service: MemoryService, pairs: list[EvalPair], *, limit: int
) -> dict[str, Any]:
    ranks: list[int | None] = []
    latencies: list[float] = []
    for pair in pairs:
        started = time.perf_counter()
        hits = service.search(pair.query, limit=limit)
        latencies.append((time.perf_counter() - started) * 1000.0)
        expected = normalize_text(pair.fact)
        ranks.append(
            next(
                (
                    index
                    for index, hit in enumerate(hits, start=1)
                    if normalize_text(hit.fact.content) == expected
                ),
                None,
            )
        )
    total = len(ranks)
    reciprocal = sum(1.0 / rank for rank in ranks if rank)
    return {
        "recall_at_k": (sum(1 for rank in ranks if rank) / total) if total else 0.0,
        "mrr": reciprocal / total if total else 0.0,
        "p50_ms": round(_percentile(latencies, 0.50), 2),
        "p95_ms": round(_percentile(latencies, 0.95), 2),
        "latencies_ms": latencies,
        "ranks": ranks,
    }


def run_rerank_eval(
    service: MemoryService,
    pairs: Iterable[EvalPair],
    *,
    limit: int = 5,
) -> dict[str, Any]:
    """Compare recall/MRR/latency with and without the decision reranker (8)."""

    case_list = list(pairs)
    cutoff = max(1, min(int(limit), 20))
    original = getattr(service, "_decision_reranker", None)
    reranker = original
    client = getattr(service, "decision_client", None)
    if reranker is None and client is not None:
        # Plan R6: rerank stays off until the eval shows a lift, so the eval
        # must be able to measure the stage before it is in decision_stages.
        from unboundcode.memstore import rerank as rerank_module

        reranker = rerank_module.DecisionReranker(
            client,
            timeout_ms=int(
                getattr(service.config, "decision_rerank_timeout_ms", 400) or 400
            ),
            candidates=int(
                getattr(service.config, "decision_rerank_candidates", 15) or 15
            ),
        )
    before_cost = float(getattr(client, "total_cost", 0.0) or 0.0)
    before_calls = int(getattr(client, "calls", 0) or 0)

    service._decision_reranker = None
    try:
        baseline = _measure_pairs(service, case_list, limit=cutoff)
    finally:
        # Restore before the measured pass; an exception here must not leave
        # the temporary reranker installed on the service (plan R2).
        service._decision_reranker = original
    before_rerank_cost = float(getattr(client, "total_cost", 0.0) or 0.0)
    service._decision_reranker = reranker
    try:
        reranked = _measure_pairs(service, case_list, limit=cutoff)
    finally:
        # The eval only measures the stage; it must not enable it in-process.
        service._decision_reranker = original
    after_cost = float(getattr(client, "total_cost", 0.0) or 0.0)
    after_calls = int(getattr(client, "calls", 0) or 0)

    added = [
        used - base
        for used, base in zip(reranked["latencies_ms"], baseline["latencies_ms"])
    ]
    recall_gain = reranked["recall_at_k"] - baseline["recall_at_k"]
    p95_added = _percentile(added, 0.95)
    cost_delta = max(0.0, after_cost - before_rerank_cost)
    return {
        "cases": len(case_list),
        "limit": cutoff,
        "baseline": baseline,
        "reranked": reranked,
        "recall_gain": recall_gain,
        "mrr_gain": reranked["mrr"] - baseline["mrr"],
        "p50_added_ms": round(_percentile(added, 0.50), 2),
        "p95_added_ms": round(p95_added, 2),
        "decision_reranker_active": reranker is not None,
        "decision_calls": max(0, after_calls - before_calls),
        "cost_usd": round(max(0.0, after_cost - before_cost), 8),
        "cost_per_1000_usd": round(
            cost_delta / len(case_list) * 1000.0 if case_list else 0.0, 6
        ),
        "gate": {
            "recall_gain_at_least_0_03": round(recall_gain, 9) >= 0.03,
            "p95_added_at_most_300_ms": p95_added <= 300.0,
        },
        "ok": bool(case_list),
    }


__all__ = [
    "DEFAULT_PAIRS",
    "DecisionCase",
    "DecisionNeighbour",
    "EvalPair",
    "ExtractCase",
    "load_decision_cases",
    "load_extract_cases",
    "load_pairs",
    "run_decision_eval",
    "run_eval",
    "run_extract_eval",
    "run_rerank_eval",
    "run_triage_eval",
    "seed_pairs",
]

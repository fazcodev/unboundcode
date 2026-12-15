"""Optional cross-encoder reranking (plan 7.4).

Off by default: ``memory.reranker`` is ``none`` until the eval set shows that a
reranker lifts recall or MRR enough to justify its latency. When it is enabled
and its model is present, the top fused candidates are scored as (query,
passage) pairs and the scored head is reordered ahead of the unscored tail.
Past the 300 ms budget, or when any step fails, the fused order is kept
unchanged. The caller keeps its own limit (plan M26).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RERANK_BUDGET_SECONDS = 0.300
RERANK_MIN_CANDIDATES = 6
RERANK_CANDIDATES = 15
# Decision-model plan 6.3/6.4: probabilities vary by a few hundredths, so a
# near tie keeps the fused order; weak hits move behind the other scored ones
# but are never dropped before the eval supports a cut-off.
DECISION_TIE = 0.02
DECISION_WEAK = 0.10
DECISION_FAILURE_LIMIT = 3
DECISION_COOLDOWN_SECONDS = 600
# Plan 6.4: the pause belongs to the process. A memory tool call builds its own
# service, so a counter on the instance would never reach three timeouts.
_PAUSES: dict[str, dict[str, float]] = {}
_PAUSE_LOCK = threading.Lock()
# The decision call runs on a worker thread, so the recall waits at most the
# limit, including the budget reservation and release that the call makes.
_CALLS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="decision-rerank")


class OnnxReranker:
    """Cross-encoder scorer backed by onnxruntime, one (query, passage) pair per run."""

    def __init__(self, model_dir: Path):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            str(model_dir / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {item.name for item in self._session.get_inputs()}
        self._lock = threading.Lock()

    def score(self, query: str, passage: str) -> float:
        encoding = self._tokenizer.encode(query, passage)
        feeds: dict[str, Any] = {}
        array = self._np.asarray
        if "input_ids" in self._inputs:
            feeds["input_ids"] = array([encoding.ids], dtype=self._np.int64)
        if "attention_mask" in self._inputs:
            feeds["attention_mask"] = array([encoding.attention_mask], dtype=self._np.int64)
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = array([encoding.type_ids], dtype=self._np.int64)
        with self._lock:
            output = self._session.run(None, feeds)[0]
        return float(self._np.asarray(output).reshape(-1)[0])


def build_reranker(name: str | None, *, min_free_mb: int = 0) -> OnnxReranker | None:
    """Load the configured reranker, or None when it is disabled or not installed."""

    if not name or name.strip().lower() in {"none", "off"}:
        return None
    if min_free_mb > 0:
        from unboundcode.memstore.bench import free_memory_mb

        available = free_memory_mb()
        if available is not None and available < min_free_mb:
            logger.info(
                "only %.0f MiB free, below the %s MiB rerank floor; reranking off",
                available,
                min_free_mb,
            )
            return None
    candidate = Path(name).expanduser()
    if candidate.is_dir():
        directory = candidate
    else:
        try:
            from importlib.resources import files

            directory = Path(str(files("unboundcode.model_data").joinpath(name.split("/")[-1])))
        except Exception:  # noqa: BLE001
            return None
    if not directory.is_dir():
        logger.info("reranker %s is not installed; fused order is kept", name)
        return None
    try:
        return OnnxReranker(directory)
    except Exception as error:  # noqa: BLE001 - a broken reranker never blocks recall
        logger.warning("reranker %s could not load: %s", name, error)
        return None


def rerank(reranker: Any | None, query: str, hits: list[Any]) -> list[Any]:
    """Rescore the top fused candidates, keeping the rest in fused order.

    The score only reorders the head; the unscored tail follows it, so a caller
    that asked for 20 results still gets 20 (plan M26). A tie keeps fused order
    because the sort is stable.
    """

    if reranker is None or len(hits) < RERANK_MIN_CANDIDATES or not query.strip():
        return hits
    started = time.monotonic()
    scored: list[tuple[float, Any]] = []
    for hit in hits[:RERANK_CANDIDATES]:
        if time.monotonic() - started > RERANK_BUDGET_SECONDS:
            return hits
        passage = f"{hit.fact.subject}. {hit.fact.content}"
        try:
            score = reranker.score(query, passage)
        except Exception:  # noqa: BLE001 - keep the fused order on any failure
            return hits
        scored.append((score, hit))
    scored.sort(key=lambda item: item[0], reverse=True)
    kept = [hit for _score, hit in scored] + list(hits[RERANK_CANDIDATES:])
    _assign_ranks(kept)
    return kept


def _assign_ranks(hits: list[Any]) -> None:
    for rank, hit in enumerate(hits, start=1):
        hit.rank = rank


class DecisionReranker:
    """Rerank the fused head with one decision call (plan 6.2-6.4).

    ``rerank`` returns the reordered hits, or None when the call failed or the
    provider is cooling down. The caller then runs the ONNX reranker, then
    the fused order (plan 6.0).
    """

    def __init__(
        self,
        client: Any,
        *,
        timeout_ms: int = 400,
        candidates: int = 15,
    ) -> None:
        self._client = client
        self._timeout = max(0.05, float(timeout_ms) / 1000.0)
        self._candidates = max(RERANK_MIN_CANDIDATES, int(candidates))
        key = str(getattr(client, "name", "") or id(client))
        with _PAUSE_LOCK:
            self._pause = _PAUSES.setdefault(
                key, {"timeouts": 0.0, "disabled_until": 0.0}
            )

    def rerank(
        self, query: str, context: str, hits: list[Any]
    ) -> list[Any] | None:
        with _PAUSE_LOCK:
            if time.monotonic() < self._pause["disabled_until"]:
                return None
        from unboundcode.memstore.decision import DecisionError, NoulQ
        from unboundcode.memstore.retrieval import build_query

        if (
            len(hits) < RERANK_MIN_CANDIDATES
            or not build_query(query or "")
            or all(
                getattr(hit.fact, "pinned", False)
                for hit in hits[: self._candidates]
            )
        ):
            # Skipping is not a failure: there is nothing a utility call can
            # improve, so keep the fused order and do not spend an ONNX pass.
            return hits

        head = list(hits[: self._candidates])
        memories = {
            f"m{index + 1}": f"{hit.fact.subject}. {hit.fact.content}"
            for index, hit in enumerate(head)
        }
        questions = {
            f"m{index + 1}_help": NoulQ(
                text=(
                    f"Does `memories.m{index + 1}` contain information that "
                    "helps answer or act on `query`, using `context` only to "
                    "resolve what `query` refers to?"
                )
            )
            for index in range(len(head))
        }
        state = {"query": query, "context": context, "memories": memories}
        future = _CALLS.submit(
            self._client.decide, state, questions, timeout=self._timeout
        )
        try:
            answers = future.result(timeout=self._timeout)
        except FutureTimeoutError:
            # The call keeps running in the background and releases its budget
            # there; recall has already moved on.
            self._note_failure(True, kind="timeout")
            return None
        except DecisionError as error:
            # Plan 6.4 pauses only after three *timeouts* in a row. A transport
            # error, refusal, or HTTP status is a failure but breaks the streak.
            self._note_failure(error.kind == "timeout", kind=error.kind)
            return None
        except Exception:  # noqa: BLE001 - a broken reranker never blocks recall
            self._note_failure(False, kind="error")
            return None
        try:
            utilities = [
                float(answers[f"m{index + 1}_help"].value)
                for index in range(len(head))
            ]
        except (AttributeError, KeyError, TypeError, ValueError):
            # R2: a malformed answer must fall back, never fail the recall
            # call that produced these hits.
            self._note_failure(False, kind="invalid")
            return None
        self._note_success()
        ordered = _order_by_utility(head, utilities)
        return ordered + list(hits[self._candidates :])

    def _note_failure(self, timed_out: bool, *, kind: str) -> None:
        with _PAUSE_LOCK:
            if not timed_out:
                # Plan 6.4 counts timeouts *in a row*, so any other failure
                # (refusal, HTTP error, bad answer) breaks the streak.
                self._pause["timeouts"] = 0.0
                logger.info("decision rerank fell back: %s", kind)
                return
            self._pause["timeouts"] += 1
            if self._pause["timeouts"] >= DECISION_FAILURE_LIMIT:
                self._pause["disabled_until"] = (
                    time.monotonic() + DECISION_COOLDOWN_SECONDS
                )
                self._pause["timeouts"] = 0.0
                logger.info(
                    "decision rerank paused for %ds after %d timeouts",
                    DECISION_COOLDOWN_SECONDS,
                    DECISION_FAILURE_LIMIT,
                )

    def _note_success(self) -> None:
        with _PAUSE_LOCK:
            self._pause["timeouts"] = 0.0

def _order_by_utility(
    hits: list[Any], utilities: list[float]
) -> list[Any]:
    """Sort by utility, keep near ties fused, and move weak hits last.

    Ties are grouped against the group's first (highest) utility rather than
    compared pairwise: a non-transitive comparator would let a chain of
    near-ties reorder memories that differ by more than the tie width.
    """

    pairs = list(enumerate(zip(hits, utilities)))
    ordered = sorted(pairs, key=lambda pair: pair[1][1], reverse=True)
    groups: list[list[tuple[int, tuple[Any, float]]]] = []
    for pair in ordered:
        # The tolerance absorbs float error, so a gap of exactly the tie width ties.
        if groups and groups[-1][0][1][1] - pair[1][1] <= DECISION_TIE + 1e-9:
            groups[-1].append(pair)
        else:
            groups.append([pair])
    placed: list[tuple[Any, float]] = []
    for group in groups:
        # Plan 6.3: within a near tie the fused order wins.
        group.sort(key=lambda pair: pair[0])
        placed.extend(item for _index, item in group)
    strong = [pair for pair in placed if pair[1] >= DECISION_WEAK]
    weak = [pair for pair in placed if pair[1] < DECISION_WEAK]
    return [hit for hit, _utility in strong + weak]


def _is_strong_hit(hit: Any) -> bool:
    """Whether a hit carries independent relevance evidence (floor keepers).

    A hit is strong when any of these hold: it is pinned, its file was
    touched this session, both FTS and vectors matched it, its subject
    holds at least two query terms, or it carries at least two distinct
    query terms overall. Everything else is weak: typically an FTS-only
    hit that shares a single common word with the query.
    """

    fact = getattr(hit, "fact", None)
    if fact is None:
        return False
    if bool(getattr(fact, "pinned", False)):
        return True
    if bool(getattr(hit, "file_match", False)):
        return True
    if str(getattr(hit, "matched_by", "")) == "hybrid":
        return True
    if bool(getattr(hit, "subject_match", False)):
        return True
    return int(getattr(hit, "matched_terms", 0) or 0) >= 2


def apply_relevance_floor(
    hits: list[Any],
    *,
    min_strong: int = 1,
    enabled: bool = True,
) -> list[Any]:
    """Drop weak hits when no reranker scored them (deterministic fallback).

    With no decision model and no ONNX reranker configured, the fused list
    is rank-ordered but has no relevance cutoff: every turn injects the
    full ``max_items`` even when most hits merely share one common word
    with the prompt, spending input tokens on noise. This floor keeps only
    strong hits (see _is_strong_hit), always preserving at least the top
    ``min_strong`` hits so a genuinely thin query still surfaces its best
    match. Order and ranks are preserved (ranks reassigned).

    Two guards keep the floor from eating recall it cannot judge:
    - When every query term is common (a one-word query like "widget"),
      term counts cannot separate signal from noise — all hits share the
      same single term — so the list is returned unchanged. The floor
      only bites when the query carries at least two distinct terms.
    - Pending notes are session-local visibility, not recall results;
      they are never dropped here (render_part caps them separately).
    """

    if not enabled or len(hits) <= max(1, int(min_strong)):
        return hits
    if max(int(getattr(hit, "matched_terms", 0) or 0) for hit in hits) < 2:
        return hits
    keep_at_least = max(1, int(min_strong))
    kept: list[Any] = []
    for index, hit in enumerate(hits):
        fact = getattr(hit, "fact", None)
        is_pending = str(getattr(fact, "status", "") or "") == "pending"
        if index < keep_at_least or is_pending or _is_strong_hit(hit):
            kept.append(hit)
    if len(kept) == len(hits):
        return hits
    _assign_ranks(kept)
    return kept


def rerank_with_fallback(
    decision_reranker: DecisionReranker | None,
    onnx_reranker: Any | None,
    query: str,
    context: str,
    hits: list[Any],
    *,
    rerank_query: str | None = None,
) -> list[Any]:
    """Decision reranker first, then ONNX, then the relevance floor (plan 6.0).

    ``query`` is the full fused search text (current message plus history),
    which is what the existing ONNX reranker has always scored. The decision
    reranker gets ``rerank_query`` alone so an older topic cannot outweigh the
    current message in its utility score (plan 6.2).

    When neither reranker actually scored the hits (both absent, or the
    decision call failed/paused and no ONNX reranker is configured), the
    deterministic relevance floor applies automatically: weak
    single-signal hits are dropped so per-turn injection stops spending
    tokens on noise. There is no toggle — configuring a decision model
    with the rerank stage, or an ONNX reranker, disables the floor by
    scoring the hits instead.
    """

    if decision_reranker is not None:
        ordered = decision_reranker.rerank(
            rerank_query if rerank_query is not None else query, context, hits
        )
        if ordered is not None:
            _assign_ranks(ordered)
            return ordered
    if onnx_reranker is not None:
        return rerank(onnx_reranker, query, hits)
    return apply_relevance_floor(hits)

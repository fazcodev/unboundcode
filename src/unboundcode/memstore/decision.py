"""Typed decision-model adapters for memory (decision-model plan P1).

A decision model answers closed questions about a piece of text and returns
calibrated probabilities instead of generated text. Two providers are
supported and both use the same request shape:

- OpenRouter's Decisions API (Jev and the other decision models there);
- Google's Gemini Decisions API (``gemini-decision-1``).

Nothing here is enabled unless ``memory.decision_model`` names a provider and
model. ``build_decision_client`` returns ``None`` for an empty value, an
unknown provider, or a missing key, and every caller then keeps the behavior
it had before this module existed (plan R1).

Every call is redacted, reserved against the memory budget, timed out, and
logged with ids, probabilities, and timings but never memory text (plan R4).
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from unboundcode.memstore.secrets import redact

logger = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/alpha/decisions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
SUPPORTED_PROVIDERS = frozenset({"openrouter", "gemini"})
STAGE_NAMES = frozenset({"candidate", "triage", "rerank"})
DEFAULT_TIMEOUT = 8.0
# The request estimate includes the instructions around the state.
TOKEN_OVERHEAD = 64


class DecisionError(RuntimeError):
    """A decision call did not produce a usable answer.

    ``kind`` is one of ``timeout``, ``transport``, ``auth``, ``rate``,
    ``http``, ``budget``, or ``invalid``. Callers use it to choose the
    fallback and to log a reason without memory text.
    """

    def __init__(self, kind: str, reason: str):
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


@dataclass(frozen=True, slots=True)
class NoulQ:
    """A yes/no question: the answer is the probability of yes."""

    text: str


@dataclass(frozen=True, slots=True)
class ChoiceQ:
    """One of named options; ``options`` maps a key to its description."""

    text: str
    options: dict[str, str]


@dataclass(frozen=True, slots=True)
class Answer:
    """One validated answer.

    ``value`` is the winning option key for a choice question and the
    probability of yes (a float) for a noul question.
    """

    value: str | float
    probabilities: dict[str, float]
    confidence: float


class DecisionClient(Protocol):
    """The synchronous seam the extractor and reranker use."""

    name: str

    def decide(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, NoulQ | ChoiceQ],
        *,
        timeout: float,
    ) -> dict[str, Answer]: ...


# ── Configuration helpers ───────────────────────────────────────────────


def parse_model(value: str | None) -> tuple[str, str] | None:
    """Parse ``<provider>:<model>``, or return None for an unusable value."""

    text = (value or "").strip()
    if ":" not in text:
        return None
    provider, model = text.split(":", 1)
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in SUPPORTED_PROVIDERS or not model:
        return None
    return provider, model


def configured_stages(config: Any) -> set[str]:
    """The known decision stages this config enables.

    Plan R6: ``rerank`` stays off until the recorded eval passes, even when a
    hand-edited config names it. The menu and the dashboard enforce the same flag.
    """

    raw = getattr(config, "decision_stages", None) or []
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",")]
    stages = {str(stage).strip().lower() for stage in raw} & STAGE_NAMES
    from unboundcode.memstore import decision_settings

    if not decision_settings.RERANK_EVAL_PASSED:
        stages.discard("rerank")
    return stages


def probability_bands(config: Any) -> tuple[float, float]:
    """Return ``(review, act)`` with act never below review.

    A hand-edited config with the two values reversed would otherwise make a
    candidate both act and fall back; ordering them keeps every mapping total.
    """

    review = _threshold(config, "decision_review_threshold", 0.55)
    act = _threshold(config, "decision_act_threshold", 0.85)
    return (min(review, act), max(review, act))


def _threshold(config: Any, name: str, default: float) -> float:
    """One validated band edge, or the plan default for an unusable value.

    A hand-edited ``.nan`` or ``.inf`` would otherwise collapse a band: a
    review of 1.0 drops every triage candidate, and an act of 0.0 acts on
    every relation. Falling back to the documented default keeps the bands
    total and predictable.
    """

    try:
        value = float(getattr(config, name, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return max(0.0, min(1.0, value))


def _redact_state(value: Any) -> Any:
    """Redact every string in a request state before it leaves the process."""

    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {key: _redact_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_state(item) for item in value]
    return value


def _question_payload(
    questions: dict[str, NoulQ | ChoiceQ],
) -> dict[str, dict[str, Any]]:
    payload: dict[str, dict[str, Any]] = {}
    for key, question in questions.items():
        if isinstance(question, NoulQ):
            payload[key] = {
                "type": "noul",
                "instructions": redact(question.text),
            }
        elif isinstance(question, ChoiceQ):
            if not question.options:
                raise ValueError(f"choice question {key!r} has no options")
            payload[key] = {
                "type": "choice",
                "instructions": redact(question.text),
                "criteria": {
                    option: redact(description)
                    for option, description in question.options.items()
                },
            }
        else:  # pragma: no cover - the union above is exhaustive
            raise TypeError(f"unsupported question type: {type(question).__name__}")
    if not payload:
        raise ValueError("a decision call needs at least one question")
    return payload


def _probability(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionError("invalid", "answer probability is not a number")
    number = float(value)
    if number != number or number < 0.0 or number > 1.0:
        raise DecisionError("invalid", "answer probability is out of range")
    return number


def _parse_answers(
    raw: Any,
    questions: dict[str, NoulQ | ChoiceQ],
) -> dict[str, Answer]:
    """Validate every answer; one malformed answer invalidates the call."""

    if not isinstance(raw, dict):
        raise DecisionError("invalid", "response has no answers object")
    answers: dict[str, Answer] = {}
    for key, question in questions.items():
        item = raw.get(key)
        if not isinstance(item, dict):
            raise DecisionError("invalid", f"missing answer for {key!r}")
        kind = item.get("type")
        if kind == "refusal" or "refusal" in item:
            raise DecisionError("invalid", f"provider refused {key!r}")
        if isinstance(question, NoulQ):
            if kind not in (None, "noul"):
                raise DecisionError("invalid", f"wrong answer type for {key!r}")
            probability = _probability(item.get("noul"))
            # The provider's confidence is optional; when present it follows
            # the same range rule as a probability (plan 7).
            raw_confidence = item.get("confidence")
            confidence = (
                probability
                if raw_confidence is None
                else _probability(raw_confidence)
            )
            answers[key] = Answer(
                value=probability,
                probabilities={
                    "yes": probability,
                    "no": 1.0 - probability,
                },
                confidence=confidence,
            )
            continue
        if kind not in (None, "choice"):
            raise DecisionError("invalid", f"wrong answer type for {key!r}")
        choice = item.get("choice")
        if not isinstance(choice, str) or choice not in question.options:
            raise DecisionError("invalid", f"unknown option for {key!r}")
        raw_probabilities = item.get("probabilities")
        probabilities: dict[str, float] = {}
        if isinstance(raw_probabilities, dict):
            for option, value in raw_probabilities.items():
                # Plan 7: an answer may only pick among the options it was
                # given; an unknown probability key makes the answer invalid.
                if option not in question.options:
                    raise DecisionError(
                        "invalid", f"unknown option probability for {key!r}"
                    )
                probabilities[str(option)] = _probability(value)
        confidence = item.get("confidence")
        if confidence is not None:
            # Plan 7: an out-of-range top-level confidence is invalid even when a
            # probability map takes precedence below.
            confidence = _probability(confidence)
        if choice in probabilities:
            confidence = probabilities[choice]
        elif confidence is not None:
            # Plan 7: an out-of-range or non-finite probability is an invalid
            # answer. Clamping it to 1.0 would let a bad answer act.
            confidence = _probability(confidence)
        if confidence is None:
            raise DecisionError("invalid", f"no probability for {key!r}")
        probabilities.setdefault(choice, confidence)
        answers[key] = Answer(
            value=choice,
            probabilities=probabilities,
            confidence=float(confidence),
        )
    return answers


class _HttpDecisionClient:
    """Shared request/response handling for the two REST providers."""

    provider = ""
    endpoint = ""
    _state_field = "state"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        http: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self.model = model
        self.name = f"{self.provider}:{model}"
        self.billing_model = f"{self.provider}/{model}"
        self.last_usage: dict[str, Any] = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0,
        }
        self.total_input_tokens = 0
        self.total_cost = 0.0
        self.calls = 0
        self.last_latency_ms = 0.0
        self._http = http
        self._lock = threading.Lock()

    def _client(self) -> httpx.Client:
        # One keep-alive client per adapter, created on first use so building
        # a service never opens a connection or a socket.
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    timeout=DEFAULT_TIMEOUT,
                    headers=self._headers(),
                )
            return self._http

    def _headers(self) -> dict[str, str]:
        raise NotImplementedError

    def close(self) -> None:
        with self._lock:
            if self._http is not None:
                self._http.close()
                self._http = None

    def _request_body(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, NoulQ | ChoiceQ],
    ) -> dict[str, Any]:
        return {
            "model": self.model,
            self._state_field: _redact_state(state),
            "questions": _question_payload(questions),
        }

    def decide(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, NoulQ | ChoiceQ],
        *,
        timeout: float,
    ) -> dict[str, Answer]:
        entered = time.monotonic()
        body = self._request_body(state, questions)
        estimate = max(
            1,
            (len(json.dumps(body, ensure_ascii=False)) + 3) // 4 + TOKEN_OVERHEAD,
        )
        from unboundcode.memstore import budget

        try:
            reservation = budget.reserve(
                self.billing_model, estimate, output_tokens=0
            )
        except budget.BudgetRefused as refusal:
            raise DecisionError("budget", str(refusal)) from refusal
        started = time.monotonic()
        # Count the attempt, not only a parsed success: the eval and audit
        # report calls made, including the ones that fall back.
        self.calls += 1
        # The caller's timeout is a budget for the whole call, so local work
        # (serialising, reserving) comes out of the time left for the request.
        remaining = max(0.05, float(timeout) - (started - entered))
        response: httpx.Response | None = None
        try:
            try:
                response = self._client().post(
                    self.endpoint,
                    json=body,
                    headers=self._headers(),
                    timeout=remaining,
                )
            except httpx.TimeoutException as error:
                raise DecisionError("timeout", "decision call timed out") from error
            except httpx.HTTPError as error:
                raise DecisionError(
                    "transport", f"decision transport failed: {type(error).__name__}"
                ) from error
            if response.status_code in (401, 403):
                raise DecisionError("auth", "decision key was rejected")
            if response.status_code == 429:
                raise DecisionError("rate", "decision provider rate limited")
            if response.status_code >= 400:
                raise DecisionError(
                    "http", f"decision provider returned {response.status_code}"
                )
            try:
                data = response.json()
            except ValueError as error:
                raise DecisionError("invalid", "response was not JSON") from error
            # Record the usage before validating the answers: a 200 response
            # with an invalid answer still spends the provider's tokens
            # (plan R3). Accounting never turns a good answer into a fallback.
            usage = data.get("usage") if isinstance(data, dict) else None
            try:
                self._record_usage(usage if isinstance(usage, dict) else {})
            except (TypeError, ValueError):
                # Accounting never turns a valid answer into a failure (R2).
                self.last_usage = {"input_tokens": 0, "output_tokens": 0, "cost": 0.0}
                logger.info("decision usage was not numeric; not recorded")
            answers = _parse_answers(
                data.get("answers") if isinstance(data, dict) else None,
                questions,
            )
            self.last_latency_ms = (time.monotonic() - started) * 1000.0
            request_id = (
                str(data.get("id") or response.headers.get("x-request-id") or "-")
                if isinstance(data, dict)
                else "-"
            )
            logger.info(
                "decision call model=%s request_id=%s questions=%d "
                "latency_ms=%.0f input_tokens=%d cost=%.6f",
                self.name,
                request_id,
                len(questions),
                self.last_latency_ms,
                self.last_usage["input_tokens"],
                self.last_usage["cost"],
            )
            return answers
        finally:
            budget.release(reservation)

    def _record_usage(self, usage: dict[str, Any]) -> None:
        input_tokens = int(
            usage.get(self._input_tokens_field, usage.get("input_tokens", 0)) or 0
        )
        output_tokens = int(
            usage.get("total_output_tokens", usage.get("output_tokens", 0)) or 0
        )
        cost = float(usage.get("cost", 0.0) or 0.0)
        if not cost and (input_tokens or output_tokens):
            # Gemini reports tokens but no price. Without this the menu and
            # the rerank eval would report $0 for real spend (plan 8, 13.5).
            # Accounting must never turn a good answer into a fallback (R2).
            try:
                from unboundcode.usage import UsageTracker

                cost = float(
                    UsageTracker.estimate_cost(
                        self.billing_model, input_tokens, output_tokens
                    )
                )
            except Exception:  # noqa: BLE001 - keep the provider's own number
                cost = 0.0
        self.last_usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost": cost,
        }
        self.total_input_tokens += input_tokens
        self.total_cost += cost
        from unboundcode.memstore import budget

        budget.reconcile(self.billing_model, input_tokens, output_tokens)

    _input_tokens_field = "input_tokens"


class OpenRouterDecisions(_HttpDecisionClient):
    """Decisions through ``POST /api/alpha/decisions``."""

    provider = "openrouter"
    endpoint = OPENROUTER_URL

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://unboundcode.dev",
            "X-Title": "UnboundCode memory",
        }


class GeminiDecisions(_HttpDecisionClient):
    """Decisions through Gemini's Decisions API.

    The documented interface is the ``google-genai`` call
    ``client.decisions.create``. The REST path in ``GEMINI_URL`` and its answer
    shape are not verified against Google's documentation (plan 3.1, open item).
    Until they are, a wrong path returns an HTTP error and every call falls back.
    """

    provider = "gemini"
    endpoint = GEMINI_URL
    _state_field = "input"
    _input_tokens_field = "total_input_tokens"

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _request_body(
        self,
        state: dict[str, Any] | str,
        questions: dict[str, NoulQ | ChoiceQ],
    ) -> dict[str, Any]:
        body = super()._request_body(state, questions)
        # Gemini's ``input`` is text or content parts, not a JSON object; the
        # documented Python example sends a json.dumps string for structured
        # state, so an object would be rejected before the model sees it.
        if not isinstance(body[self._state_field], str):
            body[self._state_field] = json.dumps(
                body[self._state_field], ensure_ascii=False
            )
        return body


def build_decision_client(
    config: Any,
    *,
    api_key: str | None = None,
    http: httpx.Client | None = None,
) -> DecisionClient | None:
    """Build the configured client, or None when decisions are off or unusable.

    A missing key is not an error at this point: the caller keeps its
    deterministic fallback. The key is read from the same credential store the
    chat provider uses and is never placed in ``os.environ``.
    """

    parsed = parse_model(getattr(config, "decision_model", ""))
    if parsed is None:
        if str(getattr(config, "decision_model", "") or "").strip():
            logger.info("decision model is not a supported provider:model pair")
        return None
    provider, model = parsed
    if api_key is None:
        try:
            from unboundcode.onboarding import get_provider_api_key

            api_key = get_provider_api_key(provider)
        except Exception:  # noqa: BLE001 - no credential store means no decisions
            api_key = None
    if not api_key:
        return None
    client_type = (
        OpenRouterDecisions if provider == "openrouter" else GeminiDecisions
    )
    return client_type(api_key, model, http=http)


__all__ = [
    "Answer",
    "ChoiceQ",
    "DecisionClient",
    "DecisionError",
    "GeminiDecisions",
    "NoulQ",
    "OpenRouterDecisions",
    "build_decision_client",
    "configured_stages",
    "parse_model",
    "probability_bands",
]

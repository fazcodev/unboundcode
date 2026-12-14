"""Decision-model settings shared by the CLI menu and the dashboard.

The config file remains the single source of truth: the menu, the dashboard,
and a hand-edited ``config.yaml`` all write and read the same keys (plan 13.3).
Changes are validated here so both surfaces apply the same consent and rerank
rules.
"""

from __future__ import annotations

import time
from typing import Any, Iterable

from unboundcode.memstore import decision, extraction

# Plan R6 and 13.2: the rerank stage is never turned on before the eval shows
# a recall lift at an acceptable latency. Flip this only with a recorded eval.
RERANK_EVAL_PASSED = False

DECISION_MODELS: tuple[tuple[str, str], ...] = (
    ("openrouter:typesafe/jev-1.14", "Jev (OpenRouter)"),
    ("gemini:gemini-decision-1", "Gemini Decision 1"),
)

CONSENT_TEXT = (
    "Sends candidate, neighbour, memory, and recent query text to the decision "
    "provider. Secrets are redacted first and only ids, probabilities, and "
    "timings are logged."
)

TEST_STATE = {
    "example": (
        "The deploy script must run the database migration before the "
        "application starts."
    )
}


def _config() -> Any:
    from unboundcode.config import get_settings

    return get_settings().memory


def _decision_billing_models(configured_model: str | None) -> set[str]:
    """Billing model ids that belong to a decision model, never a chat model."""

    models: set[str] = set()
    for value in (configured_model, *(value for value, _label in DECISION_MODELS)):
        parsed = decision.parse_model(value or "")
        if parsed is not None:
            models.add(f"{parsed[0]}/{parsed[1]}")
    return models


def _cost_today(configured_model: str | None) -> float:
    """Today's decision-model spend, or 0 when the ledger cannot be read.

    Only decision model ids count. An OpenRouter chat model shares the same
    usage ledger, so a provider-prefix match would report that spend as if it
    were memory decisions.
    """

    try:
        from unboundcode.usage import get_usage_tracker

        rows = get_usage_tracker().get_model_breakdown("today")
    except Exception:  # noqa: BLE001 - status must work without a ledger
        return 0.0
    wanted = _decision_billing_models(configured_model)
    total = 0.0
    for row in rows:
        if str(row.get("model") or "") in wanted:
            total += float(row.get("cost_usd") or 0.0)
    return round(total, 8)


def _key_available(parsed: tuple[str, str] | None) -> bool:
    """True when a usable credential exists, without constructing a client."""

    if parsed is None:
        return False
    try:
        from unboundcode.onboarding import load_credential

        return bool(load_credential(parsed[0]))
    except Exception:  # noqa: BLE001 - status must work without a credential store
        return False


def view() -> dict[str, Any]:
    """Return the status header both surfaces show (plan 13.2)."""

    config = _config()
    raw = str(getattr(config, "decision_model", "") or "")
    parsed = decision.parse_model(raw)
    available = _key_available(parsed)
    stages = sorted(decision.configured_stages(config))
    review, act = decision.probability_bands(config)
    light_model = str(getattr(config, "light_model", "") or "")
    return {
        "configured": bool(raw),
        "model": raw or None,
        "provider": parsed[0] if parsed else None,
        "available": available,
        "key_set": available,
        "stages": stages,
        "data_leaves": available and bool(stages),
        "destination": parsed[0] if parsed else None,
        "thresholds": {"review": review, "act": act},
        "bypassed": [light_model] if parsed is not None and light_model else [],
        "fallbacks": {
            "candidate": "deterministic gate; candidates stay pending ADDs",
            "triage": "regex candidates are kept",
            "rerank": "ONNX reranker, then the fused order",
        },
        "rerank_allowed": bool(RERANK_EVAL_PASSED),
        "cost_today_usd": _cost_today(raw),
        "applies_to": "all_projects",
    }


def _clean_stages(stages: Iterable[str]) -> list[str]:
    wanted: list[str] = []
    for stage in stages:
        name = str(stage).strip().lower()
        if not name:
            continue
        if name not in decision.STAGE_NAMES:
            raise ValueError(f"unknown decision stage: {name}")
        if name not in wanted:
            wanted.append(name)
    return [name for name in ("candidate", "triage", "rerank") if name in wanted]


def update(
    model: str,
    stages: Iterable[str],
    *,
    confirm_model: bool = False,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Validate and write the model and stages in one atomic config write."""

    text = (model or "").strip()
    normalised = "" if text.lower() in ("", "off", "none") else text
    parsed = None
    if normalised:
        parsed = decision.parse_model(normalised)
        if parsed is None:
            raise ValueError(
                "model must be provider:model, for example "
                "openrouter:typesafe/jev-1.14"
            )
    current = str(getattr(_config(), "decision_model", "") or "")
    if api_key and parsed is None:
        # A key has no provider to belong to without a model; refusing keeps
        # the dashboard from reporting a save that never happened.
        raise ValueError("choose a decision model before saving its key")
    if normalised and normalised != current and not confirm_model:
        raise PermissionError(
            "Choosing or changing a decision model requires confirmation"
        )
    wanted = _clean_stages(stages)
    current_stages = decision.configured_stages(_config())
    if (
        "rerank" in wanted
        and "rerank" not in current_stages
        and not RERANK_EVAL_PASSED
    ):
        # Plan R6/13.2 forbids turning rerank on before the eval. A config
        # that already contains it must still be editable so it can be
        # turned back off.
        raise PermissionError(
            "the rerank stage needs the decision and rerank eval before it can be enabled"
        )
    if "rerank" in wanted and not normalised:
        raise PermissionError("the rerank stage needs a decision model")

    data = extraction.read_config()
    memory = data.setdefault("memory", {})
    if not isinstance(memory, dict):
        memory = {}
        data["memory"] = memory
    memory["decision_model"] = normalised
    memory["decision_stages"] = wanted
    extraction.write_config(data)

    if api_key and parsed is not None:
        from unboundcode.onboarding import save_credential

        save_credential(parsed[0], api_key.strip())

    try:
        from unboundcode.config import get_settings

        settings = get_settings().memory
        settings.decision_model = normalised
        settings.decision_stages = wanted
    except Exception:  # noqa: BLE001 - the file is already written
        pass
    return view()


def test_call(
    *, model: str | None = None, timeout: float | None = None
) -> dict[str, Any]:
    """Make one real call with a fixed example (plan 13.1).

    ``model`` tests a model the menu has not saved yet; otherwise the saved
    model is used.
    """

    from unboundcode.memstore.decision import NoulQ

    config = _config()
    if model:
        config = config.model_copy(update={"decision_model": model})
    client = decision.build_decision_client(config)
    if client is None:
        raise RuntimeError(_unavailable_reason(config))
    started = time.monotonic()
    try:
        answers = client.decide(
            TEST_STATE,
            {"durable": NoulQ("Is `example` a lasting project rule?")},
            timeout=float(
                timeout
                if timeout is not None
                else getattr(config, "decision_timeout_seconds", 8.0) or 8.0
            ),
        )
        latency_ms = (time.monotonic() - started) * 1000.0
    finally:
        # A test call builds its own short-lived client; closing it here keeps
        # repeated menu/dashboard tests from leaking sockets.
        close = getattr(client, "close", None)
        if callable(close):
            close()
    usage = dict(getattr(client, "last_usage", {}) or {})
    if not usage.get("cost"):
        from unboundcode.usage import UsageTracker

        usage["cost"] = UsageTracker.estimate_cost(
            str(getattr(client, "billing_model", "") or ""),
            int(usage.get("input_tokens", 0) or 0),
            0,
        )
    return {
        "probability": round(float(answers["durable"].value), 4),
        "latency_ms": round(latency_ms, 1),
        "input_tokens": int(usage.get("input_tokens", 0) or 0),
        "cost_usd": round(float(usage.get("cost", 0.0) or 0.0), 8),
    }


def _unavailable_reason(config: Any) -> str:
    raw = str(getattr(config, "decision_model", "") or "")
    if not raw:
        return "no decision model is configured"
    parsed = decision.parse_model(raw)
    if parsed is None:
        return "the configured value is not a supported provider:model pair"
    return f"no API key is configured for {parsed[0]}"


def unavailable_reason() -> str:
    """The reason ``test_call`` would fail, without making a call."""

    return _unavailable_reason(_config())


__all__ = [
    "CONSENT_TEXT",
    "DECISION_MODELS",
    "RERANK_EVAL_PASSED",
    "TEST_STATE",
    "test_call",
    "unavailable_reason",
    "update",
    "view",
]

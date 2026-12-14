"""Reasoning effort levels for models that accept them.

One effort level is sent to LiteLLM as ``reasoning_effort``. LiteLLM maps it
to each provider's native control (OpenAI reasoning models, Anthropic effort
and thinking budgets, Gemini thinking budgets). Models do not share one
ladder: GPT-5 accepts ``minimal`` through ``high``, some Anthropic models add
``max``, and some only accept ``low`` through ``high``. The installed LiteLLM
model table is the source of truth for those levels.

The empty string means "model default": no parameter is sent. ``none`` is not
a picker level; LiteLLM uses it to disable reasoning, which is a different
concept from leaving the model default in place.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

EFFORT_LADDER: tuple[str, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
EFFORT_DEFAULT = ""
# Menus and status lines show the exact value sent to the provider. Only the
# empty value has a name of its own, because no effort parameter is sent then.
EFFORT_LABELS: dict[str, str] = {
    "": "Model default",
    **{level: level for level in EFFORT_LADDER},
}
_EFFORT_ALIASES = {
    "": EFFORT_DEFAULT,
    "default": EFFORT_DEFAULT,
    "none": EFFORT_DEFAULT,
    "off": EFFORT_DEFAULT,
    "disable": EFFORT_DEFAULT,
    "disabled": EFFORT_DEFAULT,
    "extra high": "xhigh",
    "extra-high": "xhigh",
    "x-high": "xhigh",
    "xhigh": "xhigh",
}
_PORTABLE_LEVELS: tuple[str, ...] = ("low", "medium", "high")
_LEVEL_FLAG_KEYS: tuple[str, ...] = tuple(
    f"supports_{level}_reasoning_effort" for level in EFFORT_LADDER
)

# A prefixed id lets LiteLLM answer for the exact route the app will call.
_PROVIDER_PREFIXES: dict[str, str] = {
    "anthropic": "anthropic/",
    "deepseek": "deepseek/",
    "fireworks_ai": "fireworks_ai/",
    "gemini": "gemini/",
    "groq": "groq/",
    "mistral": "mistral/",
    "ollama": "ollama/",
    "openrouter": "openrouter/",
    "together_ai": "together_ai/",
    "xai": "xai/",
}

# LiteLLM does not know a brand-new or custom id yet. These families accept
# reasoning_effort even before the installed model table lists them. Only used
# when LiteLLM has no parameter list for any candidate id, so a known model
# that rejects the parameter is never overridden here. The fallback is the
# portable three-level set; it does not claim xhigh or max.
_KNOWN_EFFORT_FAMILIES = (
    re.compile(r"^(?:[\w.-]+/)?(?:gpt-5|gpt-6|gpt-7)(?:[.-]|$)"),
    re.compile(r"^(?:[\w.-]+/)?(?:o3|o4)(?:[.-]|$)"),
    re.compile(r"^(?:[\w.-]+/)?claude-(?:opus|sonnet|fable)-(?:4-[5-9]|[5-9])"),
    re.compile(r"^(?:[\w.-]+/)?gemini-(?:2\.5|3|4)"),
    re.compile(r"^(?:[\w.-]+/)?grok-(?:3-mini|4)"),
    re.compile(r"^(?:[\w.-]+/)?deepseek-reasoner"),
)


def normalize_effort(value: str | None) -> str | None:
    """Return a normalized effort value, or None when the text is not one.

    ``default``, ``none``, ``off``, and an empty value mean "send no effort
    parameter" and normalize to an empty string. Unknown text returns None.
    """

    text = (value or "").strip().lower()
    if text in _EFFORT_ALIASES:
        return _EFFORT_ALIASES[text]
    if text in EFFORT_LADDER:
        return text
    return None


def effort_label(value: str | None) -> str:
    """A human label for an effort value. Unknown text reads as the default."""

    normalized = normalize_effort(value)
    return EFFORT_LABELS[normalized if normalized is not None else EFFORT_DEFAULT]


def _ordered_levels(values: Any) -> tuple[str, ...]:
    """Normalize, filter, de-duplicate, and order a level list."""

    if not isinstance(values, (list, tuple)):
        return ()
    found: set[str] = set()
    for value in values:
        normalized = normalize_effort(str(value))
        if normalized:
            found.add(normalized)
    return tuple(level for level in EFFORT_LADDER if level in found)


def _has_level_flags(info: Mapping[str, Any]) -> bool:
    """True when LiteLLM records per-level support on this entry."""

    return any(info.get(key) is not None for key in _LEVEL_FLAG_KEYS)


def _levels_from_flags(info: Mapping[str, Any]) -> tuple[str, ...]:
    """Build a ladder from LiteLLM's per-level support booleans.

    ``supports_low``, ``supports_medium``, and ``supports_high`` default to
    available when the key is absent; a present ``False`` removes the level.
    ``minimal``, ``xhigh``, and ``max`` are opt-in.
    """

    levels: set[str] = set()
    if info.get("supports_minimal_reasoning_effort") is True:
        levels.add("minimal")
    for level in _PORTABLE_LEVELS:
        if info.get(f"supports_{level}_reasoning_effort") is not False:
            levels.add(level)
    if info.get("supports_xhigh_reasoning_effort") is True:
        levels.add("xhigh")
    if info.get("supports_max_reasoning_effort") is True:
        levels.add("max")
    return tuple(level for level in EFFORT_LADDER if level in levels)


def _candidate_ids(model_id: str, provider: str | None) -> list[str]:
    """Ids LiteLLM may know the model under, most specific first."""

    base = (model_id or "").strip()
    if not base:
        return []
    candidates = [base]
    if provider:
        # Use the LiteLLM spelling when known, else the provider name as the
        # caller configured it. Custom providers can still be probed.
        prefix = _PROVIDER_PREFIXES.get(provider, f"{provider}/")
        if not base.lower().startswith(prefix):
            candidates.append(prefix + base)
    if "/" in base:
        # A full route id can also be listed under the bare model name.
        candidates.append(base.split("/", 1)[1])
    return list(dict.fromkeys(candidates))


_LITELLM_PRINT_LOCK = threading.Lock()


def _supported_params(model: str) -> list[str] | None:
    """LiteLLM's accepted OpenAI-style params for one id, or None if unknown.

    LiteLLM prints its provider list to stdout for an id it cannot route. The
    capability check is internal, so that banner is suppressed and restored
    around the lookup. Kept as a module function so tests can answer without
    LiteLLM's table.
    """

    try:
        import litellm

        with _LITELLM_PRINT_LOCK:
            previous = litellm.suppress_debug_info
            litellm.suppress_debug_info = True
            try:
                params = litellm.get_supported_openai_params(model=model)
            finally:
                litellm.suppress_debug_info = previous
    except Exception:  # noqa: BLE001 - an unknown model is not an error
        return None
    if isinstance(params, (list, tuple)):
        return [str(param) for param in params]
    return None


def _params_accept_effort(model_id: str, provider: str | None) -> bool:
    for candidate in _candidate_ids(model_id, provider):
        params = _supported_params(candidate)
        if params is not None and "reasoning_effort" in params:
            return True
    return False


def _model_info(
    model_id: str, provider: str | None = None
) -> Mapping[str, Any] | None:
    """The first LiteLLM model-cost entry for an id, when one exists."""

    try:
        import litellm
    except Exception:  # noqa: BLE001 - capability checks must not fail import
        return None
    for candidate in _candidate_ids(model_id, provider):
        info = litellm.model_cost.get(candidate)
        if isinstance(info, Mapping):
            return info
    return None


def _is_known_family(model_id: str) -> bool:
    lowered = (model_id or "").strip().lower()
    return any(pattern.search(lowered) for pattern in _KNOWN_EFFORT_FAMILIES)


def _openrouter_catalog_levels(
    model_id: str, provider: str | None
) -> tuple[str, ...] | None:
    """Effort levels from OpenRouter's live catalog, when it has them.

    LiteLLM's installed table lists only a handful of OpenRouter ids, so it
    reports no effort support for most of that provider's models even though
    OpenRouter publishes ``supported_efforts`` per model. The live catalog is
    the authority there. ``None`` means it has no data for the id.
    """

    if (provider or "").strip().lower() != "openrouter":
        return None
    try:
        from unboundcode.onboarding import openrouter_reasoning_efforts

        return openrouter_reasoning_efforts(model_id)
    except Exception:  # noqa: BLE001 - a capability check never fails a call
        return None


def effort_levels(model_id: str, provider: str | None = None) -> tuple[str, ...]:
    """The ordered levels a model accepts; empty means unavailable.

    Precedence follows the plan:

    0. OpenRouter's live catalog, when it has data for the id;
    1. an explicit ``reasoning_effort_levels`` list;
    2. the per-level support booleans on the model entry;
    3. LiteLLM's accepted-parameter table;
    4. a conservative family fallback for ids LiteLLM does not know yet.

    The OpenRouter branch is deliberately uncached: the catalog loads lazily
    and can fail while offline, so a cached fallthrough computed before the
    catalog arrived would freeze the wrong answer for the process lifetime.
    Once the catalog answers, it wins before the cached core is consulted.
    """

    base = (model_id or "").strip()
    if not base:
        return ()
    catalog = _openrouter_catalog_levels(base, provider)
    if catalog is not None:
        return _ordered_levels(catalog)
    return _effort_levels_cached(base, provider)


@lru_cache(maxsize=1024)
def _effort_levels_cached(
    model_id: str, provider: str | None = None
) -> tuple[str, ...]:
    """Installed-table resolution (plan steps 1-4), cached per id."""

    info = _model_info(model_id, provider)
    if info is not None:
        explicit = info.get("reasoning_effort_levels")
        if isinstance(explicit, (list, tuple)):
            # An explicit list is authoritative, including an empty result
            # after filtering "none" out.
            return _ordered_levels(explicit)
        # Some entries carry the per-level flags without a top-level
        # supports_reasoning flag. The flags are still authoritative.
        if _has_level_flags(info) or info.get("supports_reasoning") is True:
            return _levels_from_flags(info)
        if _params_accept_effort(model_id, provider):
            return _levels_from_flags(info)
        return ()

    if _params_accept_effort(model_id, provider):
        return _PORTABLE_LEVELS
    if _is_known_family(model_id):
        return _PORTABLE_LEVELS
    return ()


def supports_effort(model_id: str, provider: str | None = None) -> bool:
    """True when the model accepts any reasoning effort level."""

    return bool(effort_levels(model_id, provider))


def supports_effort_level(
    model_id: str, provider: str | None, level: str | None
) -> bool:
    """True only when this exact level is in the model's ladder."""

    normalized = normalize_effort(level)
    if not normalized:
        return False
    return normalized in effort_levels(model_id, provider)


def effort_choices(
    model_id: str, provider: str | None = None
) -> tuple[tuple[str, str], ...]:
    """The menu rows for one model: default, then that model's levels."""

    return (
        (EFFORT_DEFAULT, "Model default"),
        *(
            (level, EFFORT_LABELS[level])
            for level in effort_levels(model_id, provider)
        ),
    )

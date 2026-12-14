"""Build the quality-tier catalog from LiteLLM's installed model table.

LiteLLM answers "which models exist"; ``families.py`` answers "how good are
they". This module joins the two, collapses provider aliases into one entry,
and orders the routes so a native provider is preferred over an aggregator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from unboundcode.model_tiers.families import assign_tier

# Providers this app can route to directly or through a listed aggregator.
ALLOWED_PROVIDERS: tuple[str, ...] = (
    "anthropic",
    "openai",
    "gemini",
    "deepseek",
    "xai",
    "groq",
    "mistral",
    "together_ai",
    "fireworks_ai",
    "perplexity",
    "cerebras",
    "openrouter",
    "ollama",
)

_PROVIDER_ORDER = {name: index for index, name in enumerate(ALLOWED_PROVIDERS)}
_DATE_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{4})$")
# API version suffixes are written ``-v1:0``. A bare ``-v3`` is a model family
# name (``deepseek-v3``), not a snapshot suffix, so it must not be stripped.
_VERSION_SUFFIX = re.compile(r"-v\d+:\d+$")
_REGIONAL_PREFIXES = ("us.", "eu.", "global.", "jp.", "au.")
_FIREWORKS_PREFIXES = (
    "accounts/fireworks/models/",
    "accounts/fireworks/routers/",
)
# Fireworks and some hosted tables spell point releases as ``v3p1`` or
# ``qwen3p8``. Collapsing those to dots lets one family rule cover every
# provider's spelling.
_VERSION_P = re.compile(r"(?<=\d)p(?=\d)")
# Some tables write Qwen as ``qwen-3-32b``. That is the same model as
# ``qwen3-32b``, so the hyphen goes when a digit follows.
_QWEN_DASH = re.compile(r"^qwen-(?=\d)")
# LiteLLM marks these generators as chat mode, but none can answer a coding
# turn, so they stay out of the model browser.
_NOT_TEXT = (
    "container",
    "lyria",
    "flux-",
    "dall-e",
    "gpt-image",
    "muse-image",
    "whisper",
    "tts-",
)
# Chat models the installed LiteLLM table lists only under providers this app
# cannot call (Meta's own API, Vertex). OpenRouter serves the same bare id, so
# these stay visible and tiered on the route users actually have.
AGGREGATOR_MODELS: tuple[tuple[str, int], ...] = (
    ("meta/muse-ember", 1_048_576),
    ("meta/muse-ember-1.1:free", 1_048_576),
    ("meta/muse-spark-1.1", 1_048_576),
    ("meta/muse-spark-1.2", 1_048_576),
    ("meta/muse-spark-1.3", 1_048_576),
    ("meta/muse-wonder", 1_048_576),
    ("recursive/flint-v1.1:free", 262_144),
)
_SUPPLEMENT_DEFAULTS: dict[str, Any] = {
    "mode": "chat",
    "supports_function_calling": True,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
}


@dataclass(frozen=True)
class TierRoute:
    """One provider that can serve a model."""

    provider: str
    model_id: str


@dataclass(frozen=True)
class TierEntry:
    """One model, deduplicated across providers, with its quality tier."""

    id: str
    name: str
    family: str | None
    tier: int | None
    rank: int
    tags: tuple[str, ...]
    open_weights: bool
    supports_tools: bool
    context: int
    input_usd_per_mtok: float
    output_usd_per_mtok: float
    routes: tuple[TierRoute, ...]

    @property
    def ranked(self) -> bool:
        return self.tier is not None


@dataclass(frozen=True)
class TierCatalog:
    """The deduplicated catalog, ranked first."""

    entries: tuple[TierEntry, ...]

    @property
    def ranked(self) -> tuple[TierEntry, ...]:
        return tuple(entry for entry in self.entries if entry.ranked)


def canonical_id(model_id: str) -> str:
    """Collapse a provider-specific LiteLLM id to its family model name."""

    name = model_id.strip().lower()
    if name.startswith("openrouter/"):
        parts = name.split("/")
        name = "/".join(parts[2:]) if len(parts) > 2 else parts[-1]
    elif name.startswith("together_ai/"):
        name = name.split("/", 1)[1]
        if "/" in name:
            name = name.split("/", 1)[1]
    elif name.startswith("fireworks_ai/"):
        name = name.split("/", 1)[1]
        for prefix in _FIREWORKS_PREFIXES:
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
    elif name.startswith("groq/"):
        name = name.split("/", 1)[1]
        if "/" in name:
            name = name.split("/", 1)[1]
    else:
        for prefix in (
            "gemini/",
            "anthropic/",
            "openai/",
            "deepseek/",
            "xai/",
            "mistral/",
            "perplexity/",
            "cerebras/",
            "meta/",
            "ollama/",
        ):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
    # Strip an API version suffix before the colon split below, which is for
    # Ollama/model tags (``llama3.1:8b``), not for ``-v1:0``.
    name = _VERSION_SUFFIX.sub("", name)
    if ":" in name:
        name = name.split(":", 1)[0]
    for prefix in _REGIONAL_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    name = _VERSION_P.sub(".", name)
    name = _QWEN_DASH.sub("qwen", name)
    if name.startswith("qwen-v") and len(name) > 6 and name[6].isdigit():
        name = "qwen" + name[6:]
    if name.startswith("llama-v") and len(name) > 7 and name[7].isdigit():
        name = "llama-" + name[7:]
    if name.startswith("meta-llama-"):
        name = name[5:]
    if name.startswith("zai-"):
        name = name[4:]
    # A dated snapshot can also carry a version suffix, e.g.
    # ``claude-3-5-sonnet-20241022-v2:0``. Strip both trailing forms so every
    # spelling collapses to the same canonical id without eating family names.
    while True:
        stripped = _VERSION_SUFFIX.sub("", name)
        stripped = _DATE_SUFFIX.sub("", stripped)
        if stripped == name:
            return name
        name = stripped


def tier_for_choice(
    catalog: TierCatalog, provider_name: str, model_id: str
) -> int | None:
    """The catalog tier of one provider/model route, when the catalog knows it.

    Shared by the swarm picker and the model plan so a pinned or configured
    model is tiered identically in both. Matches the exact route id first,
    then the canonical family id, so provider spellings of the same model
    agree.
    """

    canonical = canonical_id(model_id)
    for entry in catalog.entries:
        for route in entry.routes:
            if route.provider != provider_name:
                continue
            if route.model_id == model_id or canonical_id(route.model_id) == canonical:
                return entry.tier
    return None


def _price(info: Mapping[str, Any], key: str) -> float:
    value = info.get(key)
    try:
        return float(value) * 1_000_000 if value else 0.0
    except (TypeError, ValueError):
        return 0.0


def _context(info: Mapping[str, Any]) -> int:
    value = info.get("max_input_tokens") or info.get("max_tokens") or 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def build_catalog(
    model_cost: Mapping[str, Mapping[str, Any]] | None = None,
    supplements: bool | None = None,
) -> TierCatalog:
    """Build the catalog from a LiteLLM ``model_cost`` mapping.

    Tests pass an injected table so a LiteLLM upgrade cannot break them. An
    injected table is used exactly as written; ``AGGREGATOR_MODELS`` is added
    only for the installed table unless the caller asks for it.
    """

    if supplements is None:
        supplements = model_cost is None
    if model_cost is None:
        from litellm import model_cost as installed

        model_cost = installed

    groups: dict[str, list[tuple[int, str, str, Mapping[str, Any]]]] = {}
    for raw_id, info in model_cost.items():
        if raw_id.startswith("ft:"):
            continue
        info = info or {}
        if info.get("mode") != "chat":
            continue
        if canonical_id(raw_id).startswith(_NOT_TEXT):
            continue
        provider = str(info.get("litellm_provider") or "")
        order = _PROVIDER_ORDER.get(provider)
        if order is None:
            continue
        canonical = canonical_id(raw_id)
        if not canonical:
            continue
        groups.setdefault(canonical, []).append((order, provider, raw_id, info))

    for name, context in AGGREGATOR_MODELS if supplements else ():
        canonical = canonical_id(name)
        if canonical in groups:
            continue
        info = {
            **_SUPPLEMENT_DEFAULTS,
            "max_input_tokens": context,
            **(model_cost.get(name) or {}),
        }
        # The route keeps the bare id, which is what OpenRouter accepts and
        # what setup saves for a picked OpenRouter model.
        groups.setdefault(canonical, []).append(
            (_PROVIDER_ORDER["openrouter"], "openrouter", name, info)
        )

    entries: list[TierEntry] = []
    for canonical, routes in groups.items():
        # One route per provider; the undated id is preferred when both exist.
        routes.sort(key=lambda item: (item[0], len(item[2]), item[2]))
        chosen: list[tuple[int, str, str, Mapping[str, Any]]] = []
        seen_providers: set[str] = set()
        for route in routes:
            if route[1] in seen_providers:
                continue
            seen_providers.add(route[1])
            chosen.append(route)
        provider, raw_id, info = chosen[0][1], chosen[0][2], chosen[0][3]
        match = assign_tier(canonical)
        family = match[0] if match else None
        tier = match[1] if match else None
        rank = match[2] if match else 10_000
        tags = match[3] if match else ()
        open_weights = match[4] if match else False
        entries.append(
            TierEntry(
                id=canonical,
                name=canonical,
                family=family,
                tier=tier,
                rank=rank,
                tags=tags,
                open_weights=open_weights,
                supports_tools=bool(info.get("supports_function_calling")),
                context=_context(info),
                input_usd_per_mtok=_price(info, "input_cost_per_token"),
                output_usd_per_mtok=_price(info, "output_cost_per_token"),
                routes=tuple(
                    TierRoute(provider=item[1], model_id=item[2]) for item in chosen
                ),
            )
        )

    entries.sort(
        key=lambda entry: (
            0 if entry.tier is not None else 1,
            entry.tier if entry.tier is not None else 99,
            entry.rank,
            entry.input_usd_per_mtok,
            entry.id,
        )
    )
    return TierCatalog(entries=tuple(entries))


_CATALOG: TierCatalog | None = None


def get_catalog() -> TierCatalog:
    """The process-wide catalog. ``model_cost`` is static per process."""

    global _CATALOG
    if _CATALOG is None:
        _CATALOG = build_catalog()
    return _CATALOG


def reset_catalog_cache() -> None:
    """Drop the cached catalog (tests and long-lived processes)."""

    global _CATALOG
    _CATALOG = None

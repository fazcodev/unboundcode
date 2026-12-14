"""Which providers the user can call, and which route to use for a model.

Availability is local: a settings key, a saved credential, an exported
environment variable, or a configured Ollama. There is no network probe and no
key validation, so a saved but revoked key counts as available and fails at the
provider exactly where it does today.
"""

from __future__ import annotations

import os

from unboundcode.config import Settings
from unboundcode.model_tiers.catalog import (
    ALLOWED_PROVIDERS,
    TierCatalog,
    TierEntry,
    TierRoute,
)
from unboundcode.onboarding import load_credential
from unboundcode.providers import Provider

# LiteLLM provider name -> environment variables that hold its key. The names
# come from provider_env.KNOWN_PROVIDER_ENV_VARS; this map adds the lookup.
PROVIDER_ENV: dict[str, tuple[str, ...]] = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "xai": ("XAI_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "mistral": ("MISTRAL_API_KEY",),
    "together_ai": ("TOGETHER_API_KEY",),
    "fireworks_ai": ("FIREWORKS_API_KEY",),
    "perplexity": ("PERPLEXITY_API_KEY",),
    "cerebras": ("CEREBRAS_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "ollama": (),
}

# The catalog uses LiteLLM's routing names, but setup stores the shorter names
# a user recognizes (``together``, ``fireworks``).
PROVIDER_ALIASES: dict[str, str] = {
    "together_ai": "together",
    "fireworks_ai": "fireworks",
}


def credential_for(settings: Settings, name: str) -> str | None:
    """The saved or environment credential for a provider, if there is one."""

    alias = PROVIDER_ALIASES.get(name)
    config = settings.providers.get(name)
    if config is None and alias:
        config = settings.providers.get(alias)
    if config is not None and config.api_key:
        return config.api_key
    try:
        return load_credential(name) or (load_credential(alias) if alias else None)
    except Exception:  # noqa: BLE001 - a broken credentials file is not fatal
        return None


def provider_available(settings: Settings, name: str) -> bool:
    """Whether one provider has local credentials. Never returns a key value."""

    alias = PROVIDER_ALIASES.get(name)
    config = settings.providers.get(name)
    if config is None and alias:
        config = settings.providers.get(alias)
    if name == "ollama":
        # Ollama needs no key, only a configured entry (optionally a base_url).
        return config is not None
    if config is not None and (config.base_url or config.provider == "ollama"):
        return True
    if credential_for(settings, name):
        return True
    return any(os.environ.get(var) for var in PROVIDER_ENV.get(name, ()))


def available_providers(settings: Settings) -> frozenset[str]:
    """Provider names the catalog can use. Never returns a key value."""

    return frozenset(
        name for name in ALLOWED_PROVIDERS if provider_available(settings, name)
    )


def choose_route(entry: TierEntry, available: frozenset[str]) -> TierRoute | None:
    """The first available route, native providers before aggregators."""

    order = {name: index for index, name in enumerate(ALLOWED_PROVIDERS)}
    for route in sorted(entry.routes, key=lambda item: order.get(item.provider, 99)):
        if route.provider in available:
            return route
    return None


def eligible_entries(
    catalog: TierCatalog, available: frozenset[str]
) -> list[tuple[TierEntry, TierRoute]]:
    """Ranked, tool-capable entries with an available route."""

    result: list[tuple[TierEntry, TierRoute]] = []
    for entry in catalog.ranked:
        if not entry.supports_tools:
            continue
        route = choose_route(entry, available)
        if route is None:
            continue
        result.append((entry, route))
    return result


# Providers whose key is on a free tier: paid models fail the provider's
# affordability pre-flight (observed live on OpenRouter: a $40/Mtok model
# answers a 50-token request but rejects 2,000 tokens with "can only afford
# N tokens"). Probed once per process; any failure means "unknown", which
# callers treat as no restriction.
_FREE_TIER_PROVIDERS: frozenset[str] | None = None


def _probe_openrouter_free_tier(settings: Settings) -> bool:
    """True when the OpenRouter key is free-tier (`is_free_tier` on /auth/key)."""

    key = credential_for(settings, "openrouter")
    if not key:
        return False
    try:
        import json
        import urllib.request

        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/auth/key",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.load(response)
        return bool((data.get("data") or {}).get("is_free_tier"))
    except Exception:  # noqa: BLE001 - affordability is best-effort
        return False


def free_tier_providers(settings: Settings) -> frozenset[str]:
    """Providers whose key is free-tier, so only their $0 models are callable.

    Detection, in order:
    1. User-declared: ``ProviderConfig.free_tier`` — the basic logic for
       custom providers and aggregators whose tier cannot be probed.
    2. Probed: OpenRouter exposes ``is_free_tier`` on ``/api/v1/auth/key``.
       Other known providers expose no equivalent, so they rely on (1) or
       stay unrestricted (a $0-balance key then fails honestly at call time).

    The probed result is cached for the process and fails open: offline or
    unparseable responses mean no restriction from probing (the declared
    flags still apply).
    """

    global _FREE_TIER_PROVIDERS
    declared = frozenset(
        name
        for name, config in settings.providers.items()
        if getattr(config, "free_tier", False)
    )
    if _FREE_TIER_PROVIDERS is not None:
        return declared | _FREE_TIER_PROVIDERS
    probed: set[str] = set()
    if _probe_openrouter_free_tier(settings):
        probed.add("openrouter")
    _FREE_TIER_PROVIDERS = frozenset(probed)
    return declared | _FREE_TIER_PROVIDERS


def reset_free_tier_cache() -> None:
    """Forget the probed free-tier result (tests, credential changes)."""

    global _FREE_TIER_PROVIDERS
    _FREE_TIER_PROVIDERS = None


def _entry_is_free(entry: TierEntry, route: TierRoute) -> bool:
    """Whether this route is actually callable for $0 on a free-tier key.

    OpenRouter's live catalog pricing wins when known: LiteLLM's table lists
    some paid routes at $0 (observed live: ``meta/muse-ember`` 402s while
    ``meta/muse-ember-1.1:free`` works). Without live data, an OpenRouter
    route counts as free only with the ``:free`` variant suffix; other
    providers fall back to the catalog price.
    """

    if route.provider == "openrouter":
        try:
            from unboundcode.onboarding import openrouter_model_is_free

            live = openrouter_model_is_free(route.model_id)
        except Exception:  # noqa: BLE001 - affordability is best-effort
            live = None
        if live is not None:
            return live
        return (
            entry.input_usd_per_mtok == 0
            and entry.output_usd_per_mtok == 0
            and route.model_id.endswith(":free")
        )
    return entry.input_usd_per_mtok == 0 and entry.output_usd_per_mtok == 0


def affordable_entries(
    eligible: list[tuple[TierEntry, TierRoute]],
    free_tier: frozenset[str],
) -> list[tuple[TierEntry, TierRoute]]:
    """Drop paid models routed through free-tier providers.

    Entries on other providers are untouched. If the restriction would leave
    nothing, the original list is returned (a degraded pick beats none).
    """

    if not free_tier:
        return eligible
    kept = [
        (entry, route)
        for entry, route in eligible
        if route.provider not in free_tier or _entry_is_free(entry, route)
    ]
    return kept or eligible


def default_choice(settings: Settings) -> tuple[str, str]:
    """The session default model and its provider.

    Settings first, matching ``swarm_models.default_model_choice``: the
    configured ``default_provider`` and its model are the one definition of
    "default" every surface shares. ``Provider()`` is only the fallback for
    an env-only provider with no settings entry; asking it first could name
    a different provider's model (the env-only Gemini fallback).
    """

    config = settings.providers.get(settings.default_provider)
    model_id = (config.model or "").strip() if config is not None else ""
    if model_id:
        return model_id, settings.default_provider
    provider = Provider()
    return provider.config.model, provider.provider_name

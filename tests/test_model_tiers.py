"""Quality tier catalog and provider availability."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode.config import (
    CheckpointConfig,
    ProviderConfig,
    Settings,
    WorktreeConfig,
)
from unboundcode.model_tiers.availability import (
    available_providers,
    choose_route,
)
from unboundcode.model_tiers.catalog import (
    TierEntry,
    TierRoute,
    build_catalog,
    canonical_id,
    get_catalog,
    reset_catalog_cache,
    tier_for_choice,
)


def _entry(provider: str, **overrides: object) -> dict[str, object]:
    data: dict[str, object] = {
        "mode": "chat",
        "litellm_provider": provider,
        "max_input_tokens": 200_000,
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "supports_function_calling": True,
    }
    data.update(overrides)
    return data


def _settings(tmp_path: Path, **providers: ProviderConfig) -> Settings:
    return Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(dir=tmp_path / "checkpoints"),
        worktree=WorktreeConfig(dir=tmp_path / "worktrees"),
        providers=providers,
    )


@pytest.fixture(autouse=True)
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from unboundcode.provider_env import KNOWN_PROVIDER_ENV_VARS

    for name in KNOWN_PROVIDER_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "unboundcode.model_tiers.availability.load_credential",
        lambda provider: None,
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("claude-sonnet-5", "claude-sonnet-5"),
        ("anthropic/claude-sonnet-5", "claude-sonnet-5"),
        ("gemini/gemini-2.5-flash", "gemini-2.5-flash"),
        ("openrouter/anthropic/claude-fable-5.2", "claude-fable-5.2"),
        ("together_ai/Qwen/Qwen3.5-9B", "qwen3.5-9b"),
        (
            "fireworks_ai/accounts/fireworks/models/deepseek-v4-pro",
            "deepseek-v4-pro",
        ),
        ("groq/qwen/qwen3.8-27b", "qwen3.8-27b"),
        ("ollama/deepseek-v3.1:671b-cloud", "deepseek-v3.1"),
        ("ollama/llama3.1", "llama3.1"),
        ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
        ("gpt-5.2-2025-12-11", "gpt-5.2"),
        ("us.claude-sonnet-5", "claude-sonnet-5"),
        ("perplexity/sonar-pro", "sonar-pro"),
        ("cerebras/llama-3.3-70b", "llama-3.3-70b"),
        ("qwen-3-32b", "qwen3-32b"),
        ("meta/muse-ember-1.1:free", "muse-ember-1.1"),
        ("openrouter/meta/muse-ember", "muse-ember"),
    ],
)
def test_canonical_id_collapses_provider_forms(raw: str, expected: str) -> None:
    assert canonical_id(raw) == expected


def test_build_catalog_keeps_chat_and_allowed_providers() -> None:
    catalog = build_catalog(
        {
            "claude-fable-5": _entry("anthropic"),
            "gpt-6-astra": _entry("openai"),
            "bedrock/claude-fable-5": _entry("bedrock_converse"),
            "openai/text-embedding-3": _entry("openai", mode="embedding"),
            "ft:gpt-5": _entry("openai"),
        }
    )

    assert [entry.id for entry in catalog.entries] == ["claude-fable-5", "gpt-6-astra"]


def test_build_catalog_dedupes_and_orders_native_routes() -> None:
    catalog = build_catalog(
        {
            "claude-sonnet-5": _entry("anthropic"),
            "claude-sonnet-5-20260101": _entry("anthropic"),
            "openrouter/anthropic/claude-sonnet-5": _entry("openrouter"),
            "together_ai/anthropic/claude-sonnet-5": _entry("together_ai"),
        }
    )

    assert len(catalog.entries) == 1
    entry = catalog.entries[0]
    assert [route.provider for route in entry.routes] == [
        "anthropic",
        "together_ai",
        "openrouter",
    ]
    assert entry.routes[0].model_id == "claude-sonnet-5"


def test_build_catalog_tiers_every_chat_model() -> None:
    catalog = build_catalog(
        {
            "claude-fable-5": _entry("anthropic"),
            "claude-sonnet-5": _entry("anthropic"),
            "claude-haiku-4-5": _entry("anthropic"),
            "ministral-3b-2512": _entry("mistral"),
            "some-unknown-model-9": _entry("openai"),
        }
    )
    tiers = {entry.id: entry.tier for entry in catalog.entries}

    assert tiers["claude-fable-5"] == 1
    assert tiers["claude-sonnet-5"] == 2
    assert tiers["claude-haiku-4-5"] == 3
    assert tiers["ministral-3b"] == 4
    # Every chat model gets a tier, so the browser never shows "--".
    assert tiers["some-unknown-model-9"] == 4
    assert all(entry.ranked for entry in catalog.entries)


def test_unknown_model_sorts_below_known_families() -> None:
    catalog = build_catalog(
        {
            "fireworks_ai/accounts/fireworks/models/mystery-chat-9": _entry(
                "fireworks_ai"
            ),
            "ollama/mystery-chat-9": _entry("ollama"),
        }
    )

    assert len(catalog.entries) == 1
    assert catalog.entries[0].tier == 4
    assert catalog.entries[0].rank == 900


def test_unknown_ollama_only_model_is_tier_4() -> None:
    catalog = build_catalog({"ollama/my-local-model": _entry("ollama")})

    assert catalog.entries[0].tier == 4


def test_muse_ember_is_tier_2_like_gemini_hydrogen() -> None:
    catalog = build_catalog({}, supplements=True)
    tiers = {entry.id: entry.tier for entry in catalog.entries}

    assert tiers["muse-ember"] == 2
    assert tiers["muse-ember-1.1"] == 2
    assert tiers["recursive/flint-v1.1"] == 2
    assert tiers["muse-spark-1.2"] == 2
    entry = next(item for item in catalog.entries if item.id == "muse-ember")
    assert entry.routes == (TierRoute("openrouter", "meta/muse-ember"),)
    assert entry.supports_tools is True


def test_tier_for_choice_reads_a_saved_openrouter_pick() -> None:
    catalog = build_catalog({}, supplements=True)

    assert tier_for_choice(catalog, "openrouter", "meta/muse-ember-1.1:free") == 2
    assert tier_for_choice(catalog, "openrouter", "recursive/flint-v1.1:free") == 2


def test_override_beats_family_and_new_point_release_inherits() -> None:
    catalog = build_catalog(
        {
            "claude-opus-4-5": _entry("anthropic"),
            "claude-opus-4-9": _entry("anthropic"),
        }
    )
    tiers = {entry.id: entry.tier for entry in catalog.entries}

    assert tiers["claude-opus-4-5"] == 2
    assert tiers["claude-opus-4-9"] == 1


def test_prices_context_and_tool_flags() -> None:
    catalog = build_catalog(
        {
            "gemini/gemini-4-neon": _entry(
                "gemini",
                max_input_tokens=None,
                max_tokens=1_000_000,
                input_cost_per_token=0.00000125,
                output_cost_per_token=0.00001,
                supports_function_calling=False,
            )
        }
    )
    entry = catalog.entries[0]

    assert entry.context == 1_000_000
    assert entry.input_usd_per_mtok == pytest.approx(1.25)
    assert entry.output_usd_per_mtok == pytest.approx(10.0)
    assert entry.supports_tools is False


def test_get_catalog_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_catalog_cache()
    calls: list[int] = []

    def fake_build() -> object:
        calls.append(1)
        return build_catalog({"claude-fable-5": _entry("anthropic")})

    monkeypatch.setattr(
        "unboundcode.model_tiers.catalog.build_catalog", fake_build
    )

    first = get_catalog()
    second = get_catalog()

    assert len(calls) == 1
    assert first is second
    reset_catalog_cache()


def test_available_providers_from_settings(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        openai=ProviderConfig(model="gpt-5", api_key="sk-test"),
        gemini=ProviderConfig(model="gemini/gemini-2.5-flash"),
    )

    assert available_providers(settings) == frozenset({"openai"})


def test_available_providers_from_env_and_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    monkeypatch.setattr(
        "unboundcode.model_tiers.availability.load_credential",
        lambda provider: {"deepseek": "sk-ds"}.get(provider),
    )

    assert available_providers(_settings(tmp_path)) == frozenset(
        {"anthropic", "deepseek"}
    )


def test_ollama_needs_no_key(tmp_path: Path) -> None:
    settings = _settings(tmp_path, ollama=ProviderConfig(model="llama3.2"))

    assert available_providers(settings) == frozenset({"ollama"})


def test_choose_route_prefers_native_over_aggregator() -> None:
    entry = TierEntry(
        id="claude-sonnet-5",
        name="claude-sonnet-5",
        family="anthropic-sonnet",
        tier=2,
        rank=200,
        tags=("coding",),
        open_weights=False,
        supports_tools=True,
        context=200_000,
        input_usd_per_mtok=3.0,
        output_usd_per_mtok=15.0,
        routes=(
            TierRoute("openrouter", "openrouter/anthropic/claude-sonnet-5"),
            TierRoute("anthropic", "claude-sonnet-5"),
        ),
    )

    route = choose_route(entry, frozenset({"openrouter", "anthropic"}))

    assert route is not None
    assert route.provider == "anthropic"

"""Smart routing must stay inside the provider the agent is configured for."""

from unboundcode.routing.router import RoutingProfile, SmartRouter


def test_openrouter_keeps_its_model_instead_of_switching_to_an_openai_id() -> None:
    router = SmartRouter(preferred_provider="openrouter")

    decision = router.route(
        "hi",
        profile=RoutingProfile.AUTO,
        current_model="meta/muse-ember-1.1:free",
    )

    assert decision.model_id == "meta/muse-ember-1.1:free"
    assert decision.provider == "openrouter"
    assert decision.fallback_models == []
    assert decision.pinned is True


def test_tier_selection_still_works_within_the_provider() -> None:
    router = SmartRouter(preferred_provider="anthropic")

    decision = router.route(
        "hi",
        profile=RoutingProfile.AUTO,
        current_model="claude-sonnet-4-20250514",
    )

    assert decision.provider == "anthropic"
    assert decision.model_id == "claude-3-5-haiku-20241022"
    assert decision.pinned is False


def test_fallbacks_never_name_another_provider() -> None:
    router = SmartRouter(preferred_provider="anthropic")

    decision = router.route(
        "hi",
        profile=RoutingProfile.AUTO,
        current_model="claude-sonnet-4-20250514",
    )

    assert decision.fallback_models == []


def test_eco_override_cannot_switch_providers() -> None:
    router = SmartRouter(
        default_profile=RoutingProfile.ECO,
        preferred_provider="openrouter",
    )

    decision = router.route("hi", current_model="meta/muse-ember-1.1:free")

    assert decision.model_id == "meta/muse-ember-1.1:free"
    assert decision.provider == "openrouter"

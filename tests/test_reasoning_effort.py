"""Reasoning effort: capability checks, picker flow, planner, and provider wire."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from unboundcode.autonomous import swarm_model_plan, swarm_models
from unboundcode.autonomous.swarm_model_plan import resolve_model_plan
from unboundcode.autonomous.swarm_models import (
    AGENT_ROLES,
    ModelChoice,
    ModelRow,
    PickerState,
    reduce_key,
)
from unboundcode.config import ProviderConfig, Settings
from unboundcode.model_tiers.catalog import build_catalog
from unboundcode.providers.llm import Message, Provider
from unboundcode.reasoning import (
    effort_choices,
    effort_label,
    effort_levels,
    normalize_effort,
    supports_effort,
    supports_effort_level,
)


def _route_stub(model: str, effort: str) -> Any:
    """A loop-shaped object for the routing status line."""

    from types import MethodType

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    stub = SimpleNamespace(
        provider=SimpleNamespace(
            provider_name="openrouter",
            reasoning_effort=effort,
            config=ProviderConfig(model=model),
        )
    )
    stub._current_model = MethodType(EnhancedAgentLoop._current_model, stub)
    return stub


def test_route_line_names_complexity_and_effort_separately(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    monkeypatch.setattr(
        "unboundcode.agent.enhanced_loop.supports_effort_level",
        lambda *args: True,
    )
    stub = _route_stub("meta/muse-ember-1.1:free", "xhigh")
    decision = SimpleNamespace(
        tier=SimpleNamespace(value="medium"),
        model_id="meta/muse-ember-1.1:free",
        estimated_cost_per_1k=0.0,
    )

    line = EnhancedAgentLoop._route_line(stub, decision)

    assert "complexity medium" in line
    assert "effort: xhigh" in line
    # The bare tier used to read as the effort.
    assert "Route: medium →" not in line


def test_route_line_reports_an_effort_the_model_cannot_take(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    monkeypatch.setattr(
        "unboundcode.agent.enhanced_loop.supports_effort_level",
        lambda *args: False,
    )
    stub = _route_stub("gpt-4o", "xhigh")
    decision = SimpleNamespace(
        tier=SimpleNamespace(value="simple"),
        model_id="gpt-4o",
        estimated_cost_per_1k=0.0,
    )

    line = EnhancedAgentLoop._route_line(stub, decision)

    assert "xhigh not available" in line


def _state(model_id: str = "gpt-5", provider: str = "openai") -> PickerState:
    return PickerState(
        roles=list(AGENT_ROLES),
        models=[ModelRow(ModelChoice(model_id, provider), 1, True, "")],
        default_model="gpt-4o",
    )


def _open_browser(state: PickerState) -> PickerState:
    state = reduce_key(state, "right")  # models menu
    state = reduce_key(state, "down")  # best
    state = reduce_key(state, "down")  # browse
    state = reduce_key(state, "enter")  # open browser
    return state


def test_openrouter_catalog_wins_over_cached_fallthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A catalog answer arriving after an offline probe must not stay frozen.

    The installed-table core is cached; the OpenRouter branch is not, so once
    the live catalog answers it overrides the earlier fallthrough.
    """
    from unboundcode import reasoning

    reasoning._effort_levels_cached.cache_clear()
    monkeypatch.setattr(reasoning, "_model_info", lambda *a, **k: None)
    monkeypatch.setattr(reasoning, "_params_accept_effort", lambda *a, **k: False)
    monkeypatch.setattr(reasoning, "_is_known_family", lambda *a, **k: False)
    monkeypatch.setattr(
        reasoning, "_openrouter_catalog_levels", lambda *a, **k: None
    )
    try:
        # Offline first: no catalog data, no table entry -> unavailable, cached.
        assert effort_levels("vendor/some-model", "openrouter") == ()
        # Catalog arrives: its ladder wins despite the cached fallthrough.
        monkeypatch.setattr(
            reasoning,
            "_openrouter_catalog_levels",
            lambda *a, **k: ("low", "high"),
        )
        assert effort_levels("vendor/some-model", "openrouter") == ("low", "high")
    finally:
        reasoning._effort_levels_cached.cache_clear()


def test_effort_values_are_normalized() -> None:
    assert normalize_effort("HIGH") == "high"
    assert normalize_effort("minimal") == "minimal"
    assert normalize_effort("xhigh") == "xhigh"
    assert normalize_effort("extra high") == "xhigh"
    assert normalize_effort("MAX") == "max"
    assert normalize_effort(" off ") == ""
    assert normalize_effort("bogus") is None
    assert effort_label("") == "Model default"
    assert effort_label("xhigh") == "xhigh"


def test_supports_effort_uses_litellm_params(monkeypatch: pytest.MonkeyPatch) -> None:
    def params(model: str) -> list[str]:
        return ["reasoning_effort"] if model == "provider/effort-model" else ["tools"]

    monkeypatch.setattr("unboundcode.reasoning._supported_params", params)

    assert supports_effort("effort-model", "provider") is True
    assert effort_levels("effort-model", "provider") == ("low", "medium", "high")
    assert supports_effort_level("effort-model", "provider", "high") is True
    assert supports_effort_level("effort-model", "provider", "max") is False
    assert supports_effort("plain-model", "provider") is False


def test_installed_table_exposes_extra_levels() -> None:
    assert ("minimal", "minimal") in effort_choices("gpt-5", "openai")
    assert ("max", "max") in effort_choices("claude-opus-4-6", "anthropic")
    assert ("xhigh", "xhigh") in effort_choices("claude-haiku-5-5", "anthropic")
    assert "xhigh" not in [level for level, _ in effort_choices("o3", "openai")]
    assert "max" not in [level for level, _ in effort_choices("o3", "openai")]


def test_effort_levels_follow_model_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    infos: dict[str, dict[str, Any]] = {
        "explicit-model": {"reasoning_effort_levels": ["none", "low", "max"]},
        "flags-model": {
            "supports_reasoning": True,
            "supports_minimal_reasoning_effort": True,
            "supports_xhigh_reasoning_effort": True,
            "supports_max_reasoning_effort": True,
        },
        "narrow-model": {
            "supports_reasoning": True,
            "supports_low_reasoning_effort": False,
            "supports_xhigh_reasoning_effort": True,
        },
        "flags-without-support-flag": {
            "supports_minimal_reasoning_effort": False,
            "supports_low_reasoning_effort": False,
        },
        "none-only-model": {"reasoning_effort_levels": ["none"]},
    }
    monkeypatch.setattr(
        "unboundcode.reasoning._model_info",
        lambda model, provider=None: infos.get(model),
    )
    monkeypatch.setattr("unboundcode.reasoning._supported_params", lambda model: None)

    assert effort_levels("explicit-model", "p") == ("low", "max")
    assert effort_levels("flags-model", "p") == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert effort_levels("narrow-model", "p") == ("medium", "high", "xhigh")
    assert effort_levels("flags-without-support-flag", "p") == (
        "medium",
        "high",
    )
    assert effort_levels("none-only-model", "p") == ()
    assert supports_effort_level("explicit-model", "p", "max") is True
    assert supports_effort_level("explicit-model", "p", "high") is False
    assert supports_effort("explicit-model", "p") is True


def test_unknown_models_get_only_the_portable_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("unboundcode.reasoning._model_info", lambda *args: None)
    monkeypatch.setattr("unboundcode.reasoning._supported_params", lambda model: None)

    assert effort_levels("gpt-7-experimental", None) == ("low", "medium", "high")
    assert effort_levels("totally-custom-chat", None) == ()


def test_picking_a_model_opens_the_effort_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        swarm_models, "effort_levels", lambda *args: ("low", "medium", "high")
    )
    monkeypatch.setattr(
        swarm_models,
        "effort_choices",
        lambda *args: (
            ("", "Model default"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
        ),
    )

    state = _open_browser(_state())
    state = reduce_key(state, "enter")  # pick gpt-5

    assert state.focus == "effort"
    assert state.effort_role == "coder"
    state = reduce_key(state, "down")  # low
    state = reduce_key(state, "down")  # medium
    state = reduce_key(state, "down")  # high
    state = reduce_key(state, "enter")

    assert state.assignments["coder"] == ModelChoice("gpt-5", "openai", "high")
    assert state.focus == "agents"
    assert "high effort" in state.message

    # Reopening the effort step and leaving it keeps the chosen level.
    state = reduce_key(state, "right")
    kinds = [option.kind for option in swarm_models.options_for(state, "coder")]
    state.model_index = kinds.index("effort")
    state = reduce_key(state, "enter")
    state = reduce_key(state, "esc")
    assert state.assignments["coder"].effort == "high"
    assert "high effort" in state.message


def test_picker_can_choose_minimal() -> None:
    # gpt-5 starts its ladder at minimal in the installed LiteLLM table.
    state = reduce_key(_open_browser(_state()), "enter")
    assert state.focus == "effort"
    state = reduce_key(state, "down")
    state = reduce_key(state, "enter")

    assert state.assignments["coder"] == ModelChoice("gpt-5", "openai", "minimal")
    assert "minimal effort" in state.message


def test_picker_can_choose_max_for_claude_opus() -> None:
    state = reduce_key(
        _open_browser(_state("claude-opus-4-6", "anthropic")), "enter"
    )
    assert state.focus == "effort"
    for _ in range(4):  # default -> low -> medium -> high -> max
        state = reduce_key(state, "down")
    state = reduce_key(state, "enter")

    assert state.assignments["coder"] == ModelChoice(
        "claude-opus-4-6", "anthropic", "max"
    )


def test_picker_can_choose_xhigh_and_max(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        swarm_models,
        "effort_levels",
        lambda *args: ("low", "medium", "high", "xhigh", "max"),
    )
    monkeypatch.setattr(
        swarm_models,
        "effort_choices",
        lambda *args: (
            ("", "Model default"),
            ("low", "low"),
            ("medium", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "max"),
        ),
    )

    state = reduce_key(_open_browser(_state()), "enter")
    assert state.focus == "effort"
    for _ in range(5):  # default -> low -> medium -> high -> xhigh -> max
        state = reduce_key(state, "down")
    state = reduce_key(state, "enter")

    assert state.assignments["coder"] == ModelChoice("gpt-5", "openai", "max")
    assert "max effort" in state.message


def test_unsupported_model_keeps_the_pick_and_explains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(swarm_models, "effort_levels", lambda *args: ())

    state = reduce_key(_open_browser(_state()), "enter")

    assert state.assignments["coder"] == ModelChoice("gpt-5", "openai")
    assert state.focus == "agents"
    assert state.message == "coder uses gpt-5."

    state = reduce_key(state, "right")
    kinds = [option.kind for option in swarm_models.options_for(state, "coder")]
    assert kinds == ["default", "best", "browse", "effort"]
    state.model_index = kinds.index("effort")
    state = reduce_key(state, "enter")

    assert state.focus == "agents"
    assert state.message == "Effort selection is not available for this model."


def _entry(provider: str) -> dict[str, Any]:
    return {
        "mode": "chat",
        "litellm_provider": provider,
        "max_input_tokens": 200_000,
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "supports_function_calling": True,
    }


class FakeProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[list[Any]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> SimpleNamespace:
        self.calls.append(messages)
        return SimpleNamespace(content=self.content)


@pytest.mark.asyncio
async def test_planner_picks_effort_for_a_best_role(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = build_catalog({"gpt-5": _entry("openai")})
    monkeypatch.setattr(swarm_model_plan, "get_catalog", lambda: catalog)
    monkeypatch.setattr(
        swarm_model_plan,
        "effort_levels",
        lambda *args: ("low", "medium", "high", "max"),
    )
    monkeypatch.setattr(
        swarm_model_plan, "supports_effort_level", lambda *args: True
    )
    monkeypatch.setattr(
        "unboundcode.model_tiers.availability.load_credential",
        lambda provider: None,
    )
    fake = FakeProvider(
        json.dumps({"coder": {"model": "gpt-5", "effort": "max"}})
    )
    settings = Settings(
        config_dir=tmp_path / "config",
        providers={"openai": ProviderConfig(model="gpt-5", api_key="sk-test")},
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["coder"] == ModelChoice("gpt-5", "openai", "max")
    assert plan.planned[0].choice.effort == "max"
    prompt = fake.calls[0][1].content or ""
    assert '"efforts":["low","medium","high","max"]' in prompt


@pytest.mark.asyncio
async def test_planner_rejects_a_level_the_model_does_not_accept(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = build_catalog({"gpt-5": _entry("openai")})
    monkeypatch.setattr(swarm_model_plan, "get_catalog", lambda: catalog)
    monkeypatch.setattr(
        swarm_model_plan,
        "effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        swarm_model_plan,
        "supports_effort_level",
        lambda model, provider, level: level in ("low", "medium", "high"),
    )
    fake = FakeProvider(
        json.dumps({"coder": {"model": "gpt-5", "effort": "max"}})
    )
    settings = Settings(
        config_dir=tmp_path / "config",
        providers={"openai": ProviderConfig(model="gpt-5", api_key="sk-test")},
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["coder"].effort == ""
    assert plan.planned[0].choice.effort == ""
    assert any("does not accept effort" in note for note in plan.notes)


@pytest.mark.asyncio
async def test_planner_notes_an_unknown_effort(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = build_catalog({"gpt-5": _entry("openai")})
    monkeypatch.setattr(swarm_model_plan, "get_catalog", lambda: catalog)
    monkeypatch.setattr(
        swarm_model_plan,
        "effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        swarm_model_plan, "supports_effort_level", lambda *args: False
    )
    fake = FakeProvider(
        json.dumps({"coder": {"model": "gpt-5", "effort": "ultra"}})
    )
    settings = Settings(
        config_dir=tmp_path / "config",
        providers={"openai": ProviderConfig(model="gpt-5", api_key="sk-test")},
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["coder"].effort == ""
    assert any("does not accept effort 'ultra'" in note for note in plan.notes)


@pytest.mark.asyncio
async def test_pinned_effort_aliases_become_model_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = build_catalog({"gpt-5": _entry("openai")})
    monkeypatch.setattr(swarm_model_plan, "get_catalog", lambda: catalog)
    settings = Settings(
        config_dir=tmp_path / "config",
        providers={"openai": ProviderConfig(model="gpt-5", api_key="sk-test")},
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=[],
        pinned={"coder": ModelChoice("gpt-5", "openai", "none")},
        disabled=[],
        settings=settings,
    )

    assert plan.assignments["coder"].effort == ""
    assert plan.planned[0].choice.effort == ""
    assert not any("pinned coder effort" in note for note in plan.notes)


@pytest.mark.asyncio
async def test_pinned_effort_is_cleared_without_losing_auto_roles(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = build_catalog({"gpt-5": _entry("openai")})
    monkeypatch.setattr(swarm_model_plan, "get_catalog", lambda: catalog)
    monkeypatch.setattr(
        swarm_model_plan,
        "effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        swarm_model_plan, "supports_effort_level", lambda *args: False
    )
    fake = FakeProvider(json.dumps({"tester": {"model": "gpt-5"}}))
    settings = Settings(
        config_dir=tmp_path / "config",
        providers={"openai": ProviderConfig(model="gpt-5", api_key="sk-test")},
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["tester"],
        pinned={"coder": ModelChoice("gpt-5", "openai", "max")},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["coder"].effort == ""
    assert plan.planned[0].choice.effort == ""
    assert plan.assignments["tester"].model_id == "gpt-5"
    assert any("pinned coder effort" in note for note in plan.notes)
    assert not any("NO_CATALOG_MODELS" in note for note in plan.notes)


@pytest.mark.asyncio
async def test_provider_sends_the_configured_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=0, completion_tokens=0, total_tokens=0
            ),
        )

    monkeypatch.setattr("litellm.acompletion", fake_acompletion)
    provider = Provider("openai")
    provider.config = ProviderConfig(model="gpt-5")
    provider.reasoning_effort = "high"

    await provider.chat([Message(role="user", content="hi")])

    assert captured["reasoning_effort"] == "high"

    captured.clear()
    provider.reasoning_effort = "max"  # gpt-5 does not accept max
    await provider.chat([Message(role="user", content="hi")])

    assert "reasoning_effort" not in captured


def test_cli_effort_rejects_an_unsupported_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import typer

    from unboundcode import cli

    provider = SimpleNamespace(
        config=SimpleNamespace(model="gpt-5"),
        reasoning_effort=None,
        provider_name="openai",
    )
    monkeypatch.setattr(
        cli,
        "_setup_provider",
        lambda **kwargs: (provider, "openai", "gpt-5", SimpleNamespace()),
    )
    monkeypatch.setattr(
        "unboundcode.reasoning.effort_levels",
        lambda *args: ("low", "medium", "high"),
    )

    with pytest.raises(typer.Exit) as exc:
        cli._run_chat(effort="max", headless=True)

    assert exc.value.exit_code == 2
    assert provider.reasoning_effort is None


def test_openrouter_catalog_efforts_drive_the_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "unboundcode.onboarding.openrouter_reasoning_efforts",
        lambda model: ("max", "xhigh", "high", "medium", "low", "minimal"),
    )

    assert effort_levels("meta/muse-ember-1.1:free", "openrouter") == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    )
    assert supports_effort_level("meta/muse-ember-1.1:free", "openrouter", "max")


def test_openrouter_model_without_efforts_has_no_ladder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "unboundcode.onboarding.openrouter_reasoning_efforts", lambda model: ()
    )

    assert effort_levels("recursive/flint-v1.1:free", "openrouter") == ()


@pytest.mark.asyncio
async def test_openrouter_allows_the_effort_parameter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=0, completion_tokens=0, total_tokens=0
            ),
        )

    monkeypatch.setattr("litellm.acompletion", fake_acompletion)
    monkeypatch.setattr(
        "unboundcode.providers.llm.supports_effort_level", lambda *args: True
    )
    provider = Provider("openrouter")
    provider.config = ProviderConfig(model="meta/muse-ember-1.1:free")
    provider.reasoning_effort = "xhigh"

    await provider.chat([Message(role="user", content="hi")])

    # The chosen level goes on the wire unchanged, not as a display name.
    assert captured["reasoning_effort"] == "xhigh"
    assert captured["allowed_openai_params"] == ["reasoning_effort"]

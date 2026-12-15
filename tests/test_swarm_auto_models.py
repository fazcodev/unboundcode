"""Picker rows, the model browser, and Best-role resolution."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from unboundcode.autonomous import swarm_models
from unboundcode.autonomous.swarm import AgentRole
from unboundcode.autonomous.swarm_model_plan import (
    ModelPlan,
    PlannedModel,
    resolve_model_plan,
)
from unboundcode.autonomous.swarm_models import (
    AGENT_ROLES,
    DISABLEABLE_ROLES,
    ModelChoice,
    ModelRow,
    PickerState,
    browse_rows,
    cursor_for,
    options_for,
    reduce_key,
)
from unboundcode.autonomous.swarm_picker import decode_windows_key
from unboundcode.config import (
    CheckpointConfig,
    ProviderConfig,
    Settings,
    WorktreeConfig,
)
from unboundcode.model_tiers.catalog import build_catalog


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


CATALOG = build_catalog(
    {
        "claude-fable-5": _entry("anthropic"),
        "claude-sonnet-5": _entry("anthropic"),
        "claude-haiku-4-5": _entry("anthropic"),
        "gpt-6-astra": _entry("openai"),
        "gemini/gemini-4-neon": _entry("gemini"),
        "deepseek/deepseek-v4-pro": _entry("deepseek"),
    }
)


@pytest.mark.asyncio
async def test_free_tier_key_restricts_best_to_free_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A free-tier OpenRouter key cannot pay for priced models at swarm sizes.

    Observed live: the provider rejects a $40/Mtok model beyond a few hundred
    output tokens ("can only afford N tokens"), so Best must resolve only to
    $0 models even though the key is present and the paid models rank higher.
    """
    from unboundcode.autonomous import swarm_model_plan
    from unboundcode.model_tiers.availability import affordable_entries
    from unboundcode.model_tiers.catalog import TierEntry, TierRoute

    def _route(provider: str, model_id: str) -> TierRoute:
        return TierRoute(provider=provider, model_id=model_id)

    paid = TierEntry(
        id="paid-pro", name="Paid Pro", family=None, tier=1, rank=1,
        tags=("reasoning", "coding", "tools"), open_weights=False,
        supports_tools=True, context=200_000,
        input_usd_per_mtok=8.0, output_usd_per_mtok=40.0,
        routes=(_route("openrouter", "openrouter/paid-pro"),),
    )
    free = TierEntry(
        id="free-one", name="Free One", family=None, tier=2, rank=200,
        tags=("reasoning", "coding", "tools"), open_weights=False,
        supports_tools=True, context=200_000,
        input_usd_per_mtok=0.0, output_usd_per_mtok=0.0,
        routes=(_route("openrouter", "free-one:free"),),
    )
    eligible = [(paid, paid.routes[0]), (free, free.routes[0])]
    assert affordable_entries(eligible, frozenset({"openrouter"})) == [
        (free, free.routes[0])
    ]
    # Restriction that would empty the pool falls back to the full list.
    assert affordable_entries(
        [(paid, paid.routes[0])], frozenset({"openrouter"})
    ) == [(paid, paid.routes[0])]

    monkeypatch.setattr(
        swarm_model_plan, "free_tier_providers", lambda settings: frozenset({"openrouter"})
    )
    settings = _settings(
        tmp_path, openrouter=ProviderConfig(model="free-one:free", api_key="sk-or")
    )
    settings.default_provider = "openrouter"

    class _Catalog:
        ranked = [paid, free]

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["planner", "coder"],
        pinned={},
        disabled=[],
        settings=settings,
        catalog=_Catalog(),  # type: ignore[arg-type]
        provider_factory=lambda: _FailingSelector(),
    )

    assert plan.assignments["planner"].model_id == "free-one:free"
    assert plan.assignments["coder"].model_id == "free-one:free"
    assert any("free-tier key" in note for note in plan.notes)


class _FailingSelector:
    async def chat(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("selector unavailable")


@pytest.mark.asyncio
async def test_selector_sends_no_output_cap_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No max_tokens is ever sent; an empty first reply still retries.

    Output caps were removed entirely: reasoning models spend a capped
    budget thinking and return empty content (observed live at 800/4096),
    and caps trip provider affordability pre-flights. The selector now
    sends no cap and relies on the retry for transient/unparseable replies.
    """
    from unboundcode.autonomous import swarm_model_plan

    monkeypatch.setattr(
        swarm_model_plan, "free_tier_providers", lambda settings: frozenset()
    )
    seen_kwargs: list[dict[str, Any]] = []

    class _ShySelector:
        async def chat(self, messages: Any, **kwargs: Any) -> Any:
            seen_kwargs.append(dict(kwargs))
            if len(seen_kwargs) == 1:
                return SimpleNamespace(content="")
            return SimpleNamespace(
                content=json.dumps({"coder": {"model": "gpt-6-astra", "effort": "low"}})
            )

    settings = _settings(tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk"))
    settings.default_provider = "openai"
    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        catalog=CATALOG,
        provider_factory=lambda: _ShySelector(),
    )

    assert len(seen_kwargs) == 2
    assert all("max_tokens" not in kw for kw in seen_kwargs)
    assert plan.degraded is False
    assert plan.assignments["coder"].effort == "low"


@pytest.mark.asyncio
async def test_free_model_best_role_gets_second_highest_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free models run near-max effort; paid models keep the planner's pick.

    The planner prompt says "lowest level that fits", which on a trivial task
    yields minimal even for free models. Effort on a $0 model costs nothing
    extra, so Best resolution overrides it to the second-highest level.
    """
    from unboundcode.autonomous import swarm_model_plan
    from unboundcode.model_tiers.catalog import TierEntry, TierRoute

    monkeypatch.setattr(
        swarm_model_plan, "free_tier_providers", lambda settings: frozenset()
    )
    # Hermetic effort ladder: effort_levels() depends on the installed
    # LiteLLM table / live OpenRouter catalog, which differ per machine
    # (empty on a clean CI runner). Stub it so the policy is tested, not
    # the environment's model database.
    _ladder = ("minimal", "low", "medium", "high")
    monkeypatch.setattr(
        swarm_model_plan,
        "effort_levels",
        lambda model_id, provider=None: _ladder
        if model_id in ("free-one:free", "gpt-6-astra")
        else (),
    )

    def _route(provider: str, model_id: str) -> TierRoute:
        return TierRoute(provider=provider, model_id=model_id)

    free = TierEntry(
        id="free-one", name="Free One", family=None, tier=2, rank=200,
        tags=("reasoning", "coding", "tools"), open_weights=False,
        supports_tools=True, context=200_000,
        input_usd_per_mtok=0.0, output_usd_per_mtok=0.0,
        routes=(_route("openrouter", "free-one:free"),),
    )
    paid = TierEntry(
        id="gpt-6-astra", name="GPT 6 Astra", family=None, tier=1, rank=40,
        tags=("reasoning", "coding", "tools"), open_weights=False,
        supports_tools=True, context=200_000,
        input_usd_per_mtok=8.0, output_usd_per_mtok=40.0,
        routes=(_route("openai", "gpt-6-astra"),),
    )

    class _Catalog:
        ranked = [paid, free]

    class _Selector:
        async def chat(self, messages: Any, **kwargs: Any) -> Any:
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "coder": {"model": "free-one", "effort": "minimal"},
                        "tester": {"model": "gpt-6-astra", "effort": "low"},
                    }
                )
            )

    settings = _settings(
        tmp_path,
        openrouter=ProviderConfig(model="free-one:free", api_key="sk-or"),
        openai=ProviderConfig(model="gpt-6-astra", api_key="sk"),
    )
    settings.default_provider = "openrouter"
    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder", "tester", "planner"],
        pinned={},
        disabled=[],
        settings=settings,
        catalog=_Catalog(),  # type: ignore[arg-type]
        provider_factory=lambda: _Selector(),
    )

    # Free model: planner said minimal, policy overrides to second-highest.
    # pick_tier1 prefers the Tier 1 paid entry for planner/researcher, so
    # the planner assertion only applies when the tier-1 pick IS the free
    # model; the coder assertion (selector pick) always applies.
    free_levels = ("minimal", "low", "medium", "high")
    assert plan.assignments["coder"].effort == free_levels[-2]
    if plan.assignments["planner"].model_id == "free-one:free":
        assert plan.assignments["planner"].effort == free_levels[-2]
    # Paid model: planner's task-based pick stands.
    assert plan.assignments["tester"].effort == "low"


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


@pytest.fixture(autouse=True)
def test_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_model_plan.get_catalog", lambda: CATALOG
    )
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.get_catalog", lambda: CATALOG
    )


def _row(model_id: str, tier: int | None = 2, provider: str = "openai") -> ModelRow:
    return ModelRow(ModelChoice(model_id, provider), tier, True, provider)


def _state(**kwargs: Any) -> PickerState:
    return PickerState(
        roles=list(AGENT_ROLES),
        models=[_row("one/model"), _row("two/model", 3)],
        default_model="default/model",
        **kwargs,
    )


def _focus_role(state: PickerState, role: str) -> PickerState:
    while state.role != role:
        state = reduce_key(state, "down")
    return state


def _kinds(state: PickerState, role: str) -> list[str]:
    return [option.kind for option in options_for(state, role)]


def test_menu_is_default_best_browse_and_optional_disable() -> None:
    state = _state()

    for role in AGENT_ROLES:
        kinds = _kinds(state, role)
        if role in DISABLEABLE_ROLES:
            assert kinds == ["default", "best", "browse", "disable"], role
        else:
            assert kinds == ["default", "best", "browse"], role


def test_best_sets_auto_and_clears_a_pin_and_disable() -> None:
    state = _focus_role(
        _state(
            assignments={"coder": ModelChoice("one/model", "openai")},
            disabled_roles={"coder"},
        ),
        "coder",
    )
    state = reduce_key(state, "right")
    assert state.model_index == _kinds(state, "coder").index("enable")
    state = reduce_key(state, "up")  # enable -> browse
    state = reduce_key(state, "up")  # browse -> best
    state = reduce_key(state, "enter")

    assert state.auto_roles == {"coder"}
    assert "coder" not in state.assignments
    assert "coder" not in state.disabled_roles
    assert state.message == "coder will use the best available model at run time."


def test_default_clears_auto_and_returns_to_the_default() -> None:
    state = _focus_role(_state(auto_roles={"coder"}), "coder")
    state = reduce_key(state, "right")
    assert state.model_index == _kinds(state, "coder").index("best")
    state = reduce_key(state, "up")  # best -> default
    state = reduce_key(state, "enter")

    assert state.auto_roles == set()
    assert "coder" not in state.assignments
    assert state.default_model in state.message


def test_cursor_tracks_default_best_pin_and_disable() -> None:
    default_state = _state()
    assert cursor_for(default_state, "coder") == 0

    best_state = _state(auto_roles={"coder"})
    assert cursor_for(best_state, "coder") == 1

    pinned = _state(assignments={"coder": ModelChoice("one/model", "openai")})
    assert cursor_for(pinned, "coder") == 2

    disabled = _state(disabled_roles={"debugger"})
    assert cursor_for(disabled, "debugger") == 3


def test_browser_filters_to_available_providers_and_keeps_pins(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        anthropic=ProviderConfig(model="claude-fable-5", api_key="sk-test"),
    )
    rows = swarm_models.browser_models(
        settings,
        keep=[ModelChoice("retired/model", "openai")],
    )
    ids = [row.choice.model_id for row in rows]

    assert "claude-fable-5" in ids
    assert "gpt-6-astra" not in ids
    assert "retired/model" in ids
    pinned = next(row for row in rows if row.choice.model_id == "retired/model")
    assert pinned.available is False
    assert "no key" in pinned.note


def test_browser_filter_and_typed_id_row() -> None:
    state = _state(browse_role="coder", browse_filter="two")
    rows = browse_rows(state)
    assert [row.model.choice.model_id for row in rows if row.model] == ["two/model"]

    state = reduce_key(state, "enter")
    assert state.assignments["coder"] == ModelChoice("two/model", "openai")
    assert state.browse_role is None

    typed = _state(browse_role="coder", browse_filter="my-custom/model")
    typed = reduce_key(typed, "enter")
    assert typed.assignments["coder"].model_id == "my-custom/model"
    assert typed.assignments["coder"].provider_name == "gemini"


def test_use_row_appears_only_without_an_exact_match() -> None:
    exact = _state(browse_role="coder", browse_filter="two/model")
    assert [row.use_text for row in browse_rows(exact)] == [""]

    partial = _state(browse_role="coder", browse_filter="two")
    rows = browse_rows(partial)
    assert [row.model.choice.model_id for row in rows if row.model] == ["two/model"]
    assert rows[-1].use_text == "two"


def test_typed_model_id_keeps_its_case() -> None:
    assert decode_windows_key("Q") == "Q"
    assert decode_windows_key("q") == "q"

    state = _state(browse_role="coder", browse_filter="My-Custom/Model")
    state = reduce_key(state, "enter")

    assert state.assignments["coder"].model_id == "My-Custom/Model"
    assert swarm_models.provider_for_model("Claude-Sonnet-5", "gemini") == "anthropic"
    assert swarm_models.provider_for_model("OPENAI/gpt-x", "gemini") == "openai"
    assert swarm_models.provider_for_model("My-Custom/Model", "gemini") == "gemini"


def test_uppercase_q_quits_the_agent_menu_but_filters_in_the_browser() -> None:
    state = reduce_key(_state(), decode_windows_key("Q"))
    assert state.done is True

    menu = _focus_role(_state(), "coder")
    menu = reduce_key(menu, "right")
    menu = reduce_key(menu, decode_windows_key("Q"))
    assert menu.focus == "agents"

    browser = _state(browse_role="coder")
    browser = reduce_key(browser, decode_windows_key("Q"))
    assert browser.browse_role == "coder"
    assert browser.browse_filter == "Q"


def test_invalid_typed_id_is_refused_with_the_existing_message() -> None:
    state = _state(browse_role="coder", browse_filter="bad id")
    state = reduce_key(state, "enter")

    assert "coder" not in state.assignments
    assert state.message.startswith("coder was not changed:")
    assert "spaces" in state.message


def test_env_only_provider_builds_the_real_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.get_settings", lambda: settings
    )
    monkeypatch.setattr("unboundcode.providers.llm.get_settings", lambda: settings)

    provider = swarm_models.build_provider(
        ModelChoice("claude-fable-5", "anthropic")
    )

    assert provider.provider_name == "anthropic"
    assert provider.config.model == "claude-fable-5"
    assert provider.config.api_key is None


@pytest.mark.asyncio
async def test_planner_and_researcher_share_one_tier1_model(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        anthropic=ProviderConfig(model="claude-fable-5", api_key="sk-test"),
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["planner", "researcher"],
        pinned={},
        disabled=[],
        settings=settings,
    )

    assert plan.assignments["planner"] == plan.assignments["researcher"]
    assert plan.assignments["planner"].model_id == "claude-fable-5"
    assert plan.used_selector is False
    assert {row.source for row in plan.planned} == {"tier-1"}


@pytest.mark.asyncio
async def test_pinned_researcher_is_never_changed(tmp_path: Path) -> None:
    pin = ModelChoice("gpt-6-astra", "openai")
    settings = _settings(
        tmp_path,
        anthropic=ProviderConfig(model="claude-fable-5", api_key="sk-test"),
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["planner", "researcher"],
        pinned={"researcher": pin},
        disabled=[],
        settings=settings,
    )

    assert plan.assignments["researcher"] == pin
    assert plan.assignments["planner"].model_id == "claude-fable-5"


class FakeProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls: list[list[Any]] = []

    async def chat(self, messages: list[Any], **kwargs: Any) -> SimpleNamespace:
        self.calls.append(messages)
        return SimpleNamespace(content=self.content)


@pytest.mark.asyncio
async def test_selector_assigns_a_worker_role(tmp_path: Path) -> None:
    fake = FakeProvider(json.dumps({"coder": "gpt-6-astra"}))
    settings = _settings(
        tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test")
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.used_selector is True
    assert plan.assignments["coder"] == ModelChoice("gpt-6-astra", "openai")
    assert plan.planned[0].source == "planner"
    prompt = fake.calls[0][1].content or ""
    assert "claude-fable-5" not in prompt
    assert '"id":"gpt-6-astra"' in prompt


@pytest.mark.asyncio
async def test_selector_unknown_id_falls_back(tmp_path: Path) -> None:
    fake = FakeProvider(json.dumps({"coder": "made-up-model"}))
    settings = _settings(
        tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test")
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["coder"].model_id == "gpt-6-astra"
    assert plan.planned[0].source == "fallback"
    assert any("unknown id" in note for note in plan.notes)


@pytest.mark.asyncio
async def test_selector_cannot_change_a_pinned_role(tmp_path: Path) -> None:
    pin = ModelChoice("claude-sonnet-5", "anthropic")
    fake = FakeProvider(
        json.dumps({"coder": "gpt-6-astra", "tester": "gpt-6-astra"})
    )
    settings = _settings(
        tmp_path,
        anthropic=ProviderConfig(model="claude-sonnet-5", api_key="sk-test"),
        openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test"),
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={"tester": pin},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert plan.assignments["tester"] == pin
    assert plan.assignments["coder"].model_id == "gpt-6-astra"


@pytest.mark.asyncio
async def test_no_auto_roles_makes_no_selector_call(tmp_path: Path) -> None:
    def explode() -> None:
        raise AssertionError("provider_factory must not be called")

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=[],
        pinned={},
        disabled=[],
        settings=_settings(tmp_path),
        provider_factory=explode,
    )

    assert plan.used_selector is False
    assert plan.assignments == {}


@pytest.mark.asyncio
async def test_disabled_auto_role_is_not_sent_to_the_selector(
    tmp_path: Path,
) -> None:
    fake = FakeProvider(json.dumps({"coder": "gpt-6-astra"}))
    settings = _settings(
        tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test")
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder", "debugger"],
        pinned={},
        disabled=["debugger"],
        settings=settings,
        provider_factory=lambda: fake,
    )

    prompt = fake.calls[0][1].content or ""
    assert "debugger" not in prompt.split("Role needs:")[0].split(
        "Roles to assign:"
    )[1]
    assert "debugger" not in plan.assignments


@pytest.mark.asyncio
async def test_orchestrator_applies_and_reports_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unboundcode.autonomous.swarm import SwarmOrchestrator, SwarmTask

    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
        auto_roles=["planner"],
    )
    choice = ModelChoice("claude-fable-5", "anthropic")

    async def fake_resolve(**kwargs: Any) -> ModelPlan:
        return ModelPlan(
            assignments={"planner": choice},
            planned=[PlannedModel("planner", choice, 1, "tier-1")],
        )

    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_model_plan.resolve_model_plan",
        fake_resolve,
    )

    await orchestrator._resolve_models("fix it")

    # Resolution must not overwrite the user's pins: the resolved Best model
    # lives separately, so a second run re-resolves instead of treating the
    # resolved model as an explicit pick.
    assert "planner" not in orchestrator.role_models
    assert orchestrator._resolved_role_models["planner"] == choice
    assert orchestrator._provider_for_role(AgentRole.PLANNER) is not None
    assert orchestrator._model_plan_rows[0]["source"] == "tier-1"
    result = orchestrator._result(SwarmTask(description="fix it"), 0.0, success=False)
    assert result.model_plan[0]["model"] == "claude-fable-5"


def test_default_model_choice_prefers_settings_over_provider_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 3: the picker's "default" is the settings default, not Provider()'s."""

    settings = _settings(
        tmp_path,
        openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test"),
    )
    settings.default_provider = "openai"

    class WrongProvider:
        provider_name = "gemini"

        class config:
            model = "gemini-fallback-model"

    monkeypatch.setattr(swarm_models, "Provider", lambda *a, **k: WrongProvider())

    choice = swarm_models.default_model_choice(settings)
    assert choice == ModelChoice("gpt-6-astra", "openai")


class FlakyProvider:
    """Fails the first call, then answers. Proves the selector retries once."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, messages: list[Any], **kwargs: Any) -> SimpleNamespace:
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient rate limit")
        return SimpleNamespace(content=json.dumps({"coder": "gpt-6-astra"}))


@pytest.mark.asyncio
async def test_selector_retries_once_after_a_transient_failure(
    tmp_path: Path,
) -> None:
    fake = FlakyProvider()
    settings = _settings(
        tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test")
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: fake,
    )

    assert fake.calls == 2
    assert plan.assignments["coder"] == ModelChoice("gpt-6-astra", "openai")
    assert plan.planned[0].source == "planner"
    assert plan.degraded is False


@pytest.mark.asyncio
async def test_selector_double_failure_marks_the_plan_degraded(
    tmp_path: Path,
) -> None:
    class AlwaysFails:
        async def chat(self, messages: list[Any], **kwargs: Any) -> SimpleNamespace:
            raise RuntimeError("provider down")

    settings = _settings(
        tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk-test")
    )

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=["coder"],
        pinned={},
        disabled=[],
        settings=settings,
        provider_factory=lambda: AlwaysFails(),
    )

    assert plan.degraded is True
    assert plan.planned[0].source == "fallback"
    assert any("MODEL_SELECTION_DEGRADED" in note for note in plan.notes)
    assert any("after retry" in note for note in plan.notes)


def test_spawn_subagent_uses_the_role_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 1: spawn_subagent honours /swarm-models pins for its template."""
    import asyncio as _asyncio

    import unboundcode.agent.loop as loop_module
    from unboundcode.agent.subagent import SubagentTool

    captured: dict[str, Any] = {}

    class Approval:
        auto_approve_ask = False
        auto_approve_tools: set[str] = set()

    class CapturingAgent:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)
            self.tool_executor = SimpleNamespace(
                checkpoint_ids=[], budget=SimpleNamespace(touched_paths=[])
            )
            self.approval_context = Approval()

        async def run(self, task: str) -> str:
            return "done"

    monkeypatch.setattr(loop_module, "AgentLoop", CapturingAgent)
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.build_provider",
        lambda choice: SimpleNamespace(provider_name=choice.provider_name, choice=choice),
    )

    tool = SubagentTool(project_path=tmp_path)
    tool._role_models = {"reviewer": ModelChoice("claude-sonnet-5", "anthropic")}
    result = _asyncio.run(tool.execute(template="reviewer", task="review it"))

    assert result.success is True
    provider = captured["provider"]
    assert provider.choice == ModelChoice("claude-sonnet-5", "anthropic")


def test_swarm_picks_persist_and_seed_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix 4: _save_swarm_models writes settings.swarm; seeding reads it back."""
    from unboundcode import cli as cli_module
    from unboundcode.config import get_settings

    config_path = tmp_path / "config.yaml"
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.get_settings",
        lambda: get_settings(),
    )

    settings = _settings(tmp_path, openai=ProviderConfig(model="gpt-6-astra", api_key="sk"))
    monkeypatch.setattr(cli_module, "get_settings", lambda: settings, raising=False)
    monkeypatch.setattr(
        "unboundcode.config.get_config_path", lambda: config_path
    )

    picks = {"coder": ModelChoice("gpt-6-astra", "openai", "high")}
    cli_module._save_swarm_models(picks, {"debugger"}, {"tester"})

    from unboundcode.config import load_config

    reloaded = load_config()
    assert reloaded.swarm.role_models["coder"].model == "gpt-6-astra"
    assert reloaded.swarm.role_models["coder"].provider == "openai"
    assert reloaded.swarm.role_models["coder"].effort == "high"
    assert reloaded.swarm.disabled_roles == ["debugger"]
    assert reloaded.swarm.auto_roles == ["tester"]

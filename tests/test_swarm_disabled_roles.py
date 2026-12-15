"""Disabling swarm agent roles from /swarm-models and honoring it in the swarm."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from unboundcode.autonomous.swarm import (
    WORKER_ROLES,
    AgentRole,
    SwarmOrchestrator,
    planner_prompt,
)
from unboundcode.autonomous.swarm_models import (
    AGENT_ROLES,
    DISABLEABLE_ROLES,
    ModelChoice,
    ModelRow,
    PickerState,
    new_picker_state,
    options_for,
    reduce_key,
)
from unboundcode.config import CheckpointConfig, Settings, WorktreeConfig


def test_load_persisted_role_models_filters_unknown_roles(tmp_path: Path) -> None:
    """The shared loader (CLI + web routes) drops stale roles and broken pins."""
    from unboundcode.autonomous.swarm_models import load_persisted_role_models
    from unboundcode.config import SwarmConfig, SwarmRoleModel

    settings = _settings(tmp_path)
    settings.swarm = SwarmConfig(
        role_models={
            "reviewer": SwarmRoleModel(model="gpt-x", provider="openai", effort="high"),
            "ghost-role": SwarmRoleModel(model="gpt-y", provider="openai"),
            "coder": SwarmRoleModel(model="", provider="openai"),
        }
    )

    pins = load_persisted_role_models(settings)

    assert pins == {"reviewer": ModelChoice("gpt-x", "openai", "high")}


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(dir=tmp_path / "checkpoints"),
        worktree=WorktreeConfig(dir=tmp_path / "worktrees"),
    )


def _state(**kwargs: Any) -> PickerState:
    return PickerState(
        roles=list(AGENT_ROLES),
        models=[
            ModelRow(ModelChoice("one/model", "openai"), 2, True, "openai"),
            ModelRow(ModelChoice("two/model", "openai"), 3, True, "openai"),
        ],
        default_model="default/model",
        **kwargs,
    )


def _kinds(state: PickerState, role: str) -> list[str]:
    return [option.kind for option in options_for(state, role)]


def _focus_role(state: PickerState, role: str) -> PickerState:
    while state.role != role:
        state = reduce_key(state, "down")
    return state


def test_disable_row_toggles_role_off_and_on() -> None:
    state = _focus_role(_state(), "debugger")
    state = reduce_key(state, "right")  # focus the model menu
    assert state.role == "debugger"
    assert _kinds(state, "debugger") == [
        "default",
        "best",
        "browse",
        "disable",
    ]

    for _ in range(_kinds(state, "debugger").index("disable")):
        state = reduce_key(state, "down")
    state = reduce_key(state, "enter")

    assert "debugger" in state.disabled_roles
    assert state.focus == "agents"
    assert "enable" in _kinds(state, "debugger")

    # Re-entering the menu starts on the enable row for a disabled role.
    state = reduce_key(state, "right")
    assert state.model_index == _kinds(state, "debugger").index("enable")
    state = reduce_key(state, "enter")

    assert "debugger" not in state.disabled_roles


def test_only_optional_specialists_offer_a_disable_row() -> None:
    state = _state()

    for role in AGENT_ROLES:
        kinds = _kinds(state, role)
        if role in DISABLEABLE_ROLES:
            assert kinds == ["default", "best", "browse", "disable"], role
        else:
            assert kinds == ["default", "best", "browse"], role


def test_choosing_a_model_reenables_a_disabled_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Hermetic effort ladder: _open_effort clears the confirmation message
    # when the picked model accepts effort; whether "two/model" does
    # depends on the host's LiteLLM table. Stub it to the no-effort case
    # so the plain confirmation stands (the effort-step path is covered
    # by the effort-menu tests).
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.effort_levels", lambda *a, **k: ()
    )
    state = _focus_role(_state(disabled_roles={"debugger"}), "debugger")
    state = reduce_key(state, "right")
    state = reduce_key(state, "up")  # enable row -> browse row
    state = reduce_key(state, "enter")  # open the browser
    assert state.browse_role == "debugger"
    state = reduce_key(state, "down")  # first model -> second model
    state = reduce_key(state, "enter")

    assert state.disabled_roles == set()
    assert state.assignments["debugger"] == ModelChoice("two/model", "openai")
    assert state.message == "debugger uses two/model."
    assert state.browse_role is None


def test_structural_role_cannot_be_disabled_through_reduce_key() -> None:
    # A stale state can still hold a structural role; the enable row is shown
    # so it can be undone, but no disable row is offered.
    state = _focus_role(_state(disabled_roles={"tester"}), "tester")
    state = reduce_key(state, "right")

    kinds = _kinds(state, "tester")
    assert "disable" not in kinds
    assert state.model_index == kinds.index("enable")
    state = reduce_key(state, "enter")

    assert "tester" not in state.disabled_roles


def test_new_picker_state_keeps_disabled_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "unboundcode.autonomous.swarm_models.Provider",
        lambda: SimpleNamespace(
            config=SimpleNamespace(model="default/model"),
            provider_name="gemini",
        ),
    )

    state = new_picker_state(_settings(tmp_path), {}, {"devops"})

    assert state.disabled_roles == {"devops"}
    assert "devops" in state.roles
    assert "enable" in _kinds(state, "devops")


def test_orchestrator_ignores_unknown_and_structural_roles(
    tmp_path: Path,
) -> None:
    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
        disabled_roles=["debugger", "planner", "tester", "reviewer", "not-a-role"],
    )

    assert orchestrator.disabled_roles == {AgentRole.DEBUGGER}
    assert AgentRole.DEBUGGER not in orchestrator._enabled_worker_roles()
    assert AgentRole.TESTER in orchestrator._enabled_worker_roles()
    assert AgentRole.REVIEWER in orchestrator._enabled_worker_roles()
    assert orchestrator._fallback_worker_role() == AgentRole.CODER


@pytest.mark.asyncio
async def test_every_structural_role_survives_a_disable_attempt(
    tmp_path: Path,
) -> None:
    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
        disabled_roles=[role.value for role in AgentRole],
    )

    # Only the three optional specialists survive the filter, and at least
    # coder, tester, and reviewer remain available to run the swarm.
    assert orchestrator.disabled_roles == {
        AgentRole.DEBUGGER,
        AgentRole.DEVOPS,
        AgentRole.MERGER,
    }
    assert set(orchestrator._enabled_worker_roles()) == set(WORKER_ROLES) - {
        AgentRole.DEBUGGER,
        AgentRole.DEVOPS,
    }
    assert orchestrator._enabled_worker_roles()


@pytest.mark.asyncio
async def test_planned_disabled_role_is_reassigned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
        disabled_roles=["debugger"],
    )
    prompts: list[str] = []
    system_prompts: list[str] = []

    class FakePlanner:
        async def run(self, prompt: str) -> str:
            prompts.append(prompt)
            return json.dumps(
                [
                    {"description": "fix it", "role": "debugger", "depends_on": []},
                    {"description": "build it", "role": "coder", "depends_on": []},
                ]
            )

    def fake_make_agent(*args: Any, **kwargs: Any) -> FakePlanner:
        system_prompts.append(kwargs.get("system_prompt", ""))
        return FakePlanner()

    monkeypatch.setattr(orchestrator, "_make_agent", fake_make_agent)
    subtasks = await orchestrator._plan("build and fix it")

    assert [subtask.role for subtask in subtasks] == [
        AgentRole.CODER,
        AgentRole.CODER,
    ]
    enabled_line = next(
        line for line in prompts[0].splitlines() if line.startswith("Enabled roles:")
    )
    assert "coder" in enabled_line
    assert "debugger" not in enabled_line

    available_line = next(
        line
        for line in system_prompts[0].splitlines()
        if line.startswith("Available roles for this run:")
    )
    assert "coder" in available_line
    assert "tester" in available_line
    assert "devops" in available_line  # only debugger was disabled
    assert "debugger" not in available_line
    assert "merger" not in available_line
    assert "planner" not in available_line


def test_planner_prompt_describes_the_flow_and_parallelism() -> None:
    prompt = planner_prompt(
        [
            AgentRole.CODER,
            AgentRole.TESTER,
            AgentRole.REVIEWER,
            AgentRole.RESEARCHER,
        ],
        max_parallel=3,
    )

    assert "Available roles for this run: coder, tester, reviewer, researcher" in prompt
    assert "Up to 3 subtasks can run in parallel." in prompt
    assert '"depends_on"' in prompt
    assert "Never create a cycle" in prompt
    assert "research and reading before code changes" in prompt
    assert "Add a review subtask at the end" in prompt
    assert "Workers cannot talk to each other" in prompt


@pytest.mark.asyncio
async def test_planned_phase_roles_are_reassigned_to_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Planner/merger run as phases, never as subtasks, whatever the planner emits."""
    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
    )

    class FakePlanner:
        async def run(self, prompt: str) -> str:
            return json.dumps(
                [
                    {"description": "merge it", "role": "merger", "depends_on": []},
                    {"description": "plan it", "role": "planner", "depends_on": []},
                    {"description": "code it", "role": "coder", "depends_on": []},
                ]
            )

    monkeypatch.setattr(
        orchestrator, "_make_agent", lambda *a, **k: FakePlanner()
    )
    subtasks = await orchestrator._plan("build it")

    assert [subtask.role for subtask in subtasks] == [
        AgentRole.CODER,
        AgentRole.CODER,
        AgentRole.CODER,
    ]
    assert all(subtask.role in WORKER_ROLES for subtask in subtasks)


@pytest.mark.asyncio
async def test_disabled_pin_stays_out_of_plan_assignments(
    tmp_path: Path,
) -> None:
    """Assignments mean 'roles that will run': a disabled role's pin is excluded."""
    from unboundcode.autonomous.swarm_model_plan import resolve_model_plan
    from unboundcode.config import ProviderConfig

    settings = _settings(tmp_path)
    settings.providers["openai"] = ProviderConfig(model="gpt-x", api_key="sk-test")
    settings.default_provider = "openai"

    plan = await resolve_model_plan(
        task_description="fix it",
        auto_roles=[],
        pinned={
            "debugger": ModelChoice("gpt-x", "openai"),
            "coder": ModelChoice("gpt-x", "openai"),
        },
        disabled=["debugger"],
        settings=settings,
    )

    assert "debugger" not in plan.assignments
    assert plan.assignments["coder"] == ModelChoice("gpt-x", "openai")
    assert all(row.role != "debugger" for row in plan.planned)


@pytest.mark.asyncio
async def test_worker_provider_error_is_not_a_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop that reports failure as reply text must fail the subtask.

    Observed live: every provider call 402'd, the loop returned "Error: ..."
    as text, subtasks reported Done, and the run claimed success while the
    tests still failed. The orchestrator now reads ``last_turn_error``.
    """
    from unboundcode.autonomous.swarm import SwarmSubtask

    orchestrator = SwarmOrchestrator(
        tmp_path, settings=_settings(tmp_path), quiet=True
    )

    class FakeWorker:
        last_turn_error = "402: insufficient credits"
        _files_modified_this_task: list[str] = []
        tool_executor = SimpleNamespace(_checkpoint_recorder=None)

        async def run(self, prompt: str) -> str:
            return "Error: 402: insufficient credits. Please try again."

    monkeypatch.setattr(orchestrator, "_make_agent", lambda *a, **k: FakeWorker())
    subtask = SwarmSubtask(subtask_id="0", description="do it", role=AgentRole.CODER)
    report = await orchestrator._execute_subtask(subtask, tmp_path, "parent", "")

    assert report.error.startswith("provider_error:")
    assert "402" in report.error


def test_declared_free_tier_covers_custom_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ProviderConfig.free_tier is the basic logic for unprobeable providers."""
    from unboundcode.config import ProviderConfig
    from unboundcode.model_tiers import availability
    from unboundcode.model_tiers import free_tier_providers, reset_free_tier_cache

    monkeypatch.setattr(availability, "_probe_openrouter_free_tier", lambda s: False)
    reset_free_tier_cache()
    try:
        settings = _settings(tmp_path)
        settings.providers["my-gateway"] = ProviderConfig(
            model="some-model", api_key="sk", base_url="https://gw.example/v1",
            free_tier=True,
        )
        settings.providers["openai"] = ProviderConfig(model="gpt-x", api_key="sk")
        assert free_tier_providers(settings) == frozenset({"my-gateway"})
    finally:
        reset_free_tier_cache()


def test_orchestrator_default_provider_uses_settings_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpinned roles run on the settings default, not bare Provider()'s."""
    from unboundcode.config import ProviderConfig

    settings = _settings(tmp_path)
    settings.providers["openai"] = ProviderConfig(model="gpt-settings-default", api_key="sk")
    settings.default_provider = "openai"

    built: list[ModelChoice] = []

    def fake_build(choice: ModelChoice) -> SimpleNamespace:
        built.append(choice)
        return SimpleNamespace(choice=choice)

    monkeypatch.setattr(
        "unboundcode.autonomous.swarm.build_provider", fake_build
    )
    orchestrator = SwarmOrchestrator(tmp_path, settings=settings, quiet=True)
    provider = orchestrator._default_provider()

    assert provider.choice == ModelChoice("gpt-settings-default", "openai")
    assert built == [ModelChoice("gpt-settings-default", "openai")]


def test_reviewer_cannot_be_disabled(tmp_path: Path) -> None:
    orchestrator = SwarmOrchestrator(
        tmp_path,
        settings=_settings(tmp_path),
        quiet=True,
        enable_review=True,
        disabled_roles=["reviewer"],
    )

    assert AgentRole.REVIEWER not in orchestrator.disabled_roles
    assert orchestrator._review_enabled() is True


def test_disabled_merger_removes_agent_callback(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    worktree = SimpleNamespace(mode="worktree")
    enabled = SwarmOrchestrator(tmp_path, settings=settings, quiet=True)
    disabled = SwarmOrchestrator(
        tmp_path, settings=settings, quiet=True, disabled_roles=["merger"]
    )

    assert enabled._merger_enabled(worktree) is True
    assert disabled._merger_enabled(worktree) is False
    assert disabled._merger_enabled(SimpleNamespace(mode="serialized")) is False

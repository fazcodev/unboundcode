"""Shared decision settings, the interactive menu, and the dashboard routes."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from unboundcode.config import MemoryConfig, Settings
from unboundcode.decision_menu import MenuState, reduce_menu_key, render_menu
from unboundcode.memstore import decision_settings
from unboundcode.memstore.decision import Answer


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    memory = MemoryConfig(db_path=tmp_path / "decision_ui.db", embedder="none")
    settings = Settings(memory=memory)
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.config_path",
        lambda: tmp_path / "config.yaml",
    )
    monkeypatch.setattr(
        "unboundcode.onboarding.get_credentials_path",
        lambda: tmp_path / "credentials.yaml",
    )
    return {
        "settings": settings,
        "memory": memory,
        "path": tmp_path / "config.yaml",
        "credentials": tmp_path / "credentials.yaml",
    }


class FakeDecisionClient:
    name = "openrouter:test"
    billing_model = "openrouter/test"

    def __init__(self, *, probability: float = 0.91):
        self.probability = probability
        self.last_usage = {"input_tokens": 12, "output_tokens": 3, "cost": 0.00042}
        self.calls = 0

    def decide(self, state, questions, *, timeout):
        self.calls += 1
        return {
            key: Answer(
                value=self.probability,
                probabilities={"yes": self.probability, "no": 1 - self.probability},
                confidence=self.probability,
            )
            for key in questions
        }


def test_view_off_by_default_and_no_client_is_built(settings, monkeypatch) -> None:
    def old_build(*args, **kwargs):
        raise AssertionError("view must not build a client")

    monkeypatch.setattr(decision_settings.decision, "build_decision_client", old_build)
    payload = decision_settings.view()
    assert payload["configured"] is False
    assert payload["model"] is None
    assert payload["available"] is False
    assert set(payload["stages"]) == {"candidate", "triage"}
    assert payload["rerank_allowed"] is False
    assert payload["thresholds"]["review"] <= payload["thresholds"]["act"]


def test_update_requires_confirmation_then_persists(settings) -> None:
    with pytest.raises(PermissionError, match="confirmation"):
        decision_settings.update("openrouter:typesafe/jev-1.14", [])

    payload = decision_settings.update(
        "openrouter:typesafe/jev-1.14",
        ["triage", "candidate", "triage"],
        confirm_model=True,
    )
    assert payload["configured"] is True
    assert payload["model"] == "openrouter:typesafe/jev-1.14"
    assert payload["stages"] == ["candidate", "triage"]
    saved = yaml.safe_load(settings["path"].read_text(encoding="utf-8"))
    assert saved["memory"]["decision_model"] == "openrouter:typesafe/jev-1.14"
    assert saved["memory"]["decision_stages"] == ["candidate", "triage"]
    assert settings["memory"].decision_model == "openrouter:typesafe/jev-1.14"


def test_update_rejects_unknown_ids_and_gated_rerank(settings, monkeypatch) -> None:
    with pytest.raises(ValueError, match="provider:model"):
        decision_settings.update("not-a-model", [], confirm_model=True)
    with pytest.raises(ValueError, match="unknown decision stage"):
        decision_settings.update(
            "openrouter:typesafe/jev-1.14", ["everything"], confirm_model=True
        )
    with pytest.raises(ValueError, match="before saving its key"):
        decision_settings.update("", [], api_key="sk-or-test")
    with pytest.raises(PermissionError, match="eval"):
        decision_settings.update(
            "openrouter:typesafe/jev-1.14", ["rerank"], confirm_model=True
        )

    monkeypatch.setattr(decision_settings, "RERANK_EVAL_PASSED", True)
    payload = decision_settings.update(
        "openrouter:typesafe/jev-1.14",
        ["rerank"],
        confirm_model=True,
        api_key="sk-or-test",
    )
    assert payload["stages"] == ["rerank"]
    assert decision_settings.view()["rerank_allowed"] is True
    assert "sk-or-test" in settings["credentials"].read_text(encoding="utf-8")


def test_update_can_remove_a_preexisting_gated_rerank(settings) -> None:
    decision_settings.update(
        "openrouter:typesafe/jev-1.14", ["candidate"], confirm_model=True
    )
    # A hand-edited config can contain the gated stage; the UI must still be
    # able to turn it back off (the gate only forbids turning it on).
    settings["memory"].decision_stages = ["candidate", "rerank"]
    payload = decision_settings.update(
        "openrouter:typesafe/jev-1.14", ["candidate"], confirm_model=True
    )
    assert payload["stages"] == ["candidate"]


def test_off_does_not_need_confirmation(settings) -> None:
    decision_settings.update(
        "openrouter:typesafe/jev-1.14", ["candidate"], confirm_model=True
    )
    payload = decision_settings.update("off", ["candidate"])
    assert payload["configured"] is False
    assert payload["model"] is None
    assert payload["stages"] == ["candidate"]


def test_view_names_the_bypassed_light_model_without_a_key(
    settings, monkeypatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings["memory"].decision_model = "openrouter:typesafe/jev-1.14"
    settings["memory"].light_model = "openrouter/light"
    payload = decision_settings.view()
    assert payload["available"] is False
    # Plan 13.5: the worker still skips the light model when a decision model
    # is configured but its key is missing, so the header must say so.
    assert payload["bypassed"] == ["openrouter/light"]


def test_test_call_closes_its_client(settings, monkeypatch) -> None:
    closed = {"value": False}

    class ClosingFake(FakeDecisionClient):
        def close(self) -> None:
            closed["value"] = True

    fake = ClosingFake()
    decision_settings.update(
        "openrouter:typesafe/jev-1.14", ["candidate"], confirm_model=True
    )
    monkeypatch.setattr(
        decision_settings.decision, "build_decision_client", lambda config: fake
    )
    decision_settings.test_call()
    assert closed["value"] is True


def test_test_call_uses_the_configured_client(settings, monkeypatch) -> None:
    fake = FakeDecisionClient()
    decision_settings.update(
        "openrouter:typesafe/jev-1.14", ["candidate"], confirm_model=True
    )
    monkeypatch.setattr(
        decision_settings.decision, "build_decision_client", lambda config: fake
    )
    result = decision_settings.test_call()
    assert result["probability"] == 0.91
    assert result["cost_usd"] == 0.00042
    assert fake.calls == 1


def test_menu_stages_a_model_and_toggles_a_stage() -> None:
    state = MenuState(model="", stages=set())
    state, action = reduce_menu_key(state, "down")  # stages row
    assert action is None and state.row == 1
    state, _ = reduce_menu_key(state, "enter")
    assert state.screen == "stages"
    state, _ = reduce_menu_key(state, "enter")  # candidate without a model
    assert "Choose a decision model" in state.message
    assert state.stages == set()

    state, _ = reduce_menu_key(state, "esc")
    assert state.screen == "main"
    state, _ = reduce_menu_key(state, "up")  # model row
    state, _ = reduce_menu_key(state, "enter")
    state, _ = reduce_menu_key(state, "up")  # Off -> Jev
    state, _ = reduce_menu_key(state, "up")
    state, _ = reduce_menu_key(state, "enter")  # Jev
    assert state.screen == "confirm"
    assert state.pending_model == "openrouter:typesafe/jev-1.14"
    state, _ = reduce_menu_key(state, "enter")
    assert state.model == "openrouter:typesafe/jev-1.14"
    assert state.screen == "main"

    state, _ = reduce_menu_key(state, "down")
    state, _ = reduce_menu_key(state, "enter")
    state, _ = reduce_menu_key(state, "enter")  # candidate
    assert state.stages == {"candidate"}
    state, _ = reduce_menu_key(state, "down")
    state, _ = reduce_menu_key(state, "enter")  # triage
    assert state.stages == {"candidate", "triage"}
    state, _ = reduce_menu_key(state, "down")
    state, _ = reduce_menu_key(state, "enter")  # rerank is gated
    assert state.stages == {"candidate", "triage"}
    assert "needs" in state.message


def test_menu_can_turn_off_a_preexisting_gated_rerank() -> None:
    state = MenuState(
        model="openrouter:typesafe/jev-1.14",
        stages={"candidate", "rerank"},
        screen="stages",
        stage_index=2,
    )
    state, _ = reduce_menu_key(state, "enter")
    assert state.stages == {"candidate"}


def test_menu_done_saves_and_escape_cancels() -> None:
    state = MenuState(model="", stages=set(), row=4)
    state, action = reduce_menu_key(state, "enter")
    assert state.done is True
    assert action == "save"

    cancelled, _ = reduce_menu_key(MenuState(model="", stages=set()), "esc")
    assert cancelled.cancelled is True
    interrupted, _ = reduce_menu_key(MenuState(model="", stages=set()), "ctrl_c")
    assert interrupted.cancelled is True


def test_menu_renders_status_and_consent() -> None:
    from rich.console import Console

    console = Console(record=True, width=120)
    console.print(
        render_menu(
            MenuState(
                model="openrouter:typesafe/jev-1.14",
                stages={"candidate"},
            ),
            status={"cost_today_usd": 0.0123, "bypassed": ["gemini/light"]},
        )
    )
    rendered = console.export_text()
    assert "Decision model" in rendered
    assert "openrouter:typesafe/jev-1.14" in rendered
    assert "gemini/light" in rendered
    assert "candidate" in rendered
    assert "0.012300" in rendered
    assert "Fallbacks" in rendered


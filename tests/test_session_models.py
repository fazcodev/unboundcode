from types import SimpleNamespace

from unboundcode import session_models
from unboundcode.config import ProviderConfig
from unboundcode.session_models import (
    apply_model,
    format_context,
    normalize_model,
    persist_choice,
    persist_session_choice,
    restore_session_choice,
    switch_provider,
)


class FakeMeter:
    def __init__(self) -> None:
        self.invalidated = 0

    def invalidate(self) -> None:
        self.invalidated += 1


class FakeProvider:
    def __init__(self, name: str, model: str) -> None:
        self.provider_name = name
        self.config = ProviderConfig(model=model)
        self.reasoning_effort = "high"
        self._session_id = "session-1"
        self._task_id = "task-1"
        self._request_type = "daemon"


class FakeAgent:
    def __init__(self) -> None:
        self.provider = FakeProvider("openrouter", "old/model")
        self._base_provider = self.provider
        self.auto_route_model = True
        self.router = SimpleNamespace(preferred_provider="openrouter")
        self.context_compactor = SimpleNamespace(provider=self.provider)
        self._meter = FakeMeter()
        self.messages = ["system", "user", "assistant"]


def test_apply_model_keeps_the_transcript_and_repoints_helpers() -> None:
    agent = FakeAgent()
    messages = agent.messages

    model = apply_model(agent, "meta/muse-ember-1.1:free", provider="openrouter")

    assert model == "meta/muse-ember-1.1:free"
    assert agent.messages is messages
    assert agent.provider.config.model == model
    assert agent.provider.reasoning_effort is None
    assert agent.auto_route_model is False
    assert agent.context_compactor.provider is agent.provider
    assert agent._meter.invalidated == 1


def test_switch_provider_keeps_the_transcript(monkeypatch) -> None:
    class FakeLLMProvider:
        def __init__(self, name: str) -> None:
            self.provider_name = name
            self.config = ProviderConfig(model="placeholder")
            self.reasoning_effort = "high"

    monkeypatch.setattr(
        "unboundcode.providers.llm.Provider", FakeLLMProvider
    )
    monkeypatch.setattr(session_models, "load_credential", lambda name: "stored-key")
    monkeypatch.setattr(
        session_models, "default_model_for", lambda name: "gpt-4o-mini"
    )

    agent = FakeAgent()
    messages = agent.messages

    provider, model = switch_provider(agent, "openai")

    assert provider == "openai"
    assert model == "gpt-4o-mini"
    assert agent.provider.provider_name == "openai"
    assert agent.provider.config.api_key == "stored-key"
    assert agent.provider.config.model == "gpt-4o-mini"
    assert agent.messages is messages
    assert agent._base_provider is agent.provider
    assert agent.context_compactor.provider is agent.provider
    assert agent.auto_route_model is False
    assert agent.provider._session_id == "session-1"
    assert agent.provider._task_id == "task-1"
    assert agent.provider._request_type == "daemon"


def test_stored_ids_do_not_double_the_provider_prefix() -> None:
    assert (
        normalize_model("openrouter", "openrouter/meta/muse-ember-1.1:free")
        == "meta/muse-ember-1.1:free"
    )
    assert normalize_model("gemini", "gemini/gemini-2.0-flash") == "gemini-2.0-flash"
    assert normalize_model("openai", "gpt-4o") == "gpt-4o"


def test_persist_choice_writes_a_bare_model_and_updates_settings(monkeypatch) -> None:
    saved: dict = {}

    class LiveSettings:
        default_provider = "gemini"
        providers: dict = {}

    live = LiveSettings()
    monkeypatch.setattr(session_models, "load_config", lambda: {"providers": {}})
    monkeypatch.setattr(
        session_models, "save_config", lambda data: saved.update(data)
    )
    monkeypatch.setattr("unboundcode.config.get_settings", lambda: live)

    persist_choice("openrouter", "openrouter/meta/muse-ember-1.1:free")

    assert saved["default_provider"] == "openrouter"
    assert (
        saved["providers"]["openrouter"]["model"]
        == "meta/muse-ember-1.1:free"
    )
    assert live.default_provider == "openrouter"
    assert live.providers["openrouter"].model == "meta/muse-ember-1.1:free"


def _capture_config(monkeypatch, data: dict, saved: dict) -> None:
    class LiveSettings:
        default_provider = "gemini"
        providers: dict = {}

    live = LiveSettings()
    monkeypatch.setattr(session_models, "load_config", lambda: data)
    monkeypatch.setattr(
        session_models, "save_config", lambda value: saved.update(value)
    )
    monkeypatch.setattr("unboundcode.config.get_settings", lambda: live)
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: True,
    )


def test_persist_choice_saves_the_effort_with_the_model(monkeypatch) -> None:
    saved: dict = {}
    _capture_config(monkeypatch, {"providers": {}}, saved)

    persist_choice("openrouter", "meta/muse-ember-1.1:free", "low")

    entry = saved["providers"]["openrouter"]
    assert entry["model"] == "meta/muse-ember-1.1:free"
    assert entry["effort"] == "low"


def test_persist_choice_clears_the_old_effort_on_a_model_change(monkeypatch) -> None:
    saved: dict = {}
    _capture_config(
        monkeypatch,
        {"providers": {"openrouter": {"model": "old/model", "effort": "high"}}},
        saved,
    )

    persist_choice("openrouter", "meta/muse-ember-1.1:free")

    entry = saved["providers"]["openrouter"]
    assert entry["model"] == "meta/muse-ember-1.1:free"
    assert "effort" not in entry


def test_default_effort_for_reads_the_saved_effort(monkeypatch) -> None:
    monkeypatch.setattr(
        session_models,
        "load_config",
        lambda: {"providers": {"openrouter": {"effort": "xhigh"}}},
    )
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: level == "xhigh" and model == "meta/muse-ember",
    )

    assert session_models.default_effort_for("openrouter", "meta/muse-ember") == "xhigh"
    assert session_models.default_effort_for("openrouter", "old/model") == ""


class _Store:
    def __init__(self, session) -> None:
        self.session = session
        self.states: list[dict] = []

    def append_state(self, key, state: dict) -> bool:
        self.states.append(state)
        self.session.metadata.update(state)
        return True


def _session(metadata: dict):
    return SimpleNamespace(
        key="openrouter:unboundcode:abc123", metadata=dict(metadata)
    )


def test_the_effort_is_saved_on_the_session(monkeypatch) -> None:
    agent = FakeAgent()
    agent.provider.reasoning_effort = "medium"
    subject = _session({})
    agent.conv_session = subject
    agent.session_key = subject.key
    agent.session_store = _Store(subject)

    assert persist_session_choice(agent)
    assert subject.metadata["model_provider"] == "openrouter"
    assert subject.metadata["model"] == "old/model"
    assert subject.metadata["reasoning_effort"] == "medium"


def test_resuming_a_session_restores_its_effort(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: True,
    )
    agent = FakeAgent()
    agent.provider.reasoning_effort = None
    subject = _session(
        {
            "model_provider": "openrouter",
            "model": "old/model",
            "reasoning_effort": "xhigh",
        }
    )

    assert restore_session_choice(agent, subject)
    assert agent.provider.reasoning_effort == "xhigh"
    assert agent.provider.config.model == "old/model"


def test_resuming_drops_an_effort_the_model_does_not_accept(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: False,
    )
    agent = FakeAgent()
    agent.provider.reasoning_effort = None
    subject = _session({"model": "old/model", "reasoning_effort": "xhigh"})

    assert not restore_session_choice(agent, subject)
    assert agent.provider.reasoning_effort is None


def test_a_session_default_clears_an_effort_left_over_from_another_session(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: True,
    )
    agent = FakeAgent()
    agent.provider.reasoning_effort = "high"
    subject = _session(
        {"model": "old/model", "model_provider": "openrouter", "reasoning_effort": ""}
    )

    assert restore_session_choice(agent, subject)
    assert agent.provider.reasoning_effort is None


def test_a_stored_model_on_another_provider_is_not_applied(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.supports_effort_level",
        lambda model, provider, level: True,
    )
    agent = FakeAgent()
    agent.provider.reasoning_effort = None
    subject = _session(
        {
            "model_provider": "gemini",
            "model": "gemini-4-hydrogen",
            "reasoning_effort": "low",
        }
    )

    restore_session_choice(agent, subject)

    assert agent.provider.provider_name == "openrouter"
    assert agent.provider.config.model == "old/model"
    # The level was chosen for another provider's model, so it is dropped.
    assert agent.provider.reasoning_effort is None


def test_the_effort_command_saves_the_session_and_the_new_default(
    monkeypatch,
) -> None:
    calls: dict = {}

    class _Agent:
        provider = SimpleNamespace(
            provider_name="openrouter",
            config=ProviderConfig(model="meta/muse-ember"),
            reasoning_effort=None,
        )
        auto_route_model = True

    monkeypatch.setattr(
        "unboundcode.reasoning.effort_levels",
        lambda model, provider="": ("low", "medium", "high"),
    )
    def _fake_session(agent, *, effort=None):
        calls["session"] = effort
        return True

    monkeypatch.setattr(session_models, "persist_session_choice", _fake_session)
    monkeypatch.setattr(
        session_models,
        "persist_choice",
        lambda provider, model, effort="": calls.setdefault(
            "default", (provider, model, effort)
        ),
    )
    from unboundcode import cli

    agent = _Agent()
    cli._handle_effort_command("/effort high", agent)

    assert _Agent.provider.reasoning_effort == "high"
    # A routed model may reject the level, so the pick stops auto-routing.
    assert agent.auto_route_model is False
    assert "session" in calls
    assert calls.get("default") == ("openrouter", "meta/muse-ember", "high")


def test_context_note_warns_when_the_new_window_is_too_small() -> None:
    note = format_context(
        {
            "tokens": 120_000,
            "window": 128_000,
            "trigger": 90_000,
            "hard_limit": 110_000,
        }
    )
    assert "Context kept" in note
    assert "hard limit" in note
    assert "/compaction" in note


def test_context_note_is_quiet_when_the_history_fits() -> None:
    note = format_context(
        {
            "tokens": 1_000,
            "window": 128_000,
            "trigger": 90_000,
            "hard_limit": 110_000,
        }
    )
    assert "Context kept" in note
    assert "/compaction" not in note

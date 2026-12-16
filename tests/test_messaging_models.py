"""Chat-side provider and model selection for default chats."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
import yaml

from unboundcode.config import ProviderConfig, Settings
from unboundcode.messaging import (
    IncomingMessage,
    Messenger,
    Platform,
    TelegramChatHandler,
    available_chat_models,
    available_chat_providers,
    chat_effort_choice,
    chat_model_choice,
)

MODELS = {
    "gemini": ["gemini-2.0-flash", "gemini-2.5-pro"],
    "openai": ["gpt-4o", "gpt-4o-mini"],
}


@pytest.fixture
def chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        default_provider="gemini",
        providers={
            "gemini": ProviderConfig(model="gemini-2.5-pro", api_key="gemini-key"),
            "openai": ProviderConfig(model="gpt-4o", api_key="openai-key"),
            # No key: never offered by /model.
            "anthropic": ProviderConfig(model="claude-sonnet-4-20250514"),
        },
    )
    monkeypatch.setattr("unboundcode.config._settings", settings)
    config_file = tmp_path / "config.yaml"
    config_file.write_text("default_provider: gemini\n", encoding="utf-8")
    monkeypatch.setattr(
        "unboundcode.onboarding.get_config_path", lambda: config_file
    )
    monkeypatch.setattr(
        "unboundcode.onboarding.load_credential", lambda provider: None
    )
    monkeypatch.setattr(
        "unboundcode.onboarding.get_models_for_provider",
        lambda provider, include_custom=True: list(MODELS.get(provider, [])),
    )

    messenger = Messenger(config_path=tmp_path / "messaging.json")
    messenger.register_chat(Platform.TELEGRAM, "chat-1")
    return messenger, settings, config_file


def _message(text: str) -> IncomingMessage:
    return IncomingMessage(
        platform=Platform.TELEGRAM,
        chat_id="chat-1",
        # H5: a private chat sender id equals the chat id.
        sender_id="chat-1",
        sender_name="Sender",
        text=text,
        message_id="msg-1",
    )


def _send(messenger: Messenger, text: str) -> str:
    return asyncio.run(messenger.handle_incoming(_message(text))) or ""


def test_model_lists_only_usable_models(chat) -> None:
    messenger, _, _ = chat

    reply = _send(messenger, "/model")

    assert "1. `gemini-2.0-flash`" in reply
    assert "2. `gemini-2.5-pro`" in reply
    assert "3. `gpt-4o`" in reply
    assert "4. `gpt-4o-mini`" in reply
    assert "anthropic" not in reply
    assert "claude" not in reply
    assert "Reply /model <number>" in reply
    assert available_chat_providers() == ["gemini", "openai"]
    assert available_chat_models() == [
        ("gemini", "gemini-2.0-flash"),
        ("gemini", "gemini-2.5-pro"),
        ("openai", "gpt-4o"),
        ("openai", "gpt-4o-mini"),
    ]


def test_numbered_choice_saves_provider_and_model(chat) -> None:
    messenger, settings, config_file = chat

    models = _send(messenger, "/model")
    assert "3. `gpt-4o`" in models

    saved = _send(messenger, "/model 3")
    assert "✅ Chat model set to `gpt-4o`" in saved
    assert settings.messaging.chat_provider == "openai"
    assert settings.messaging.chat_model == "gpt-4o"
    assert chat_model_choice() == ("openai", "gpt-4o")

    stored = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert stored["messaging"]["chat_provider"] == "openai"
    assert stored["messaging"]["chat_model"] == "gpt-4o"


def test_exact_model_can_be_typed(chat) -> None:
    messenger, settings, _ = chat

    reply = _send(messenger, "/model openai gpt-4o-mini")

    assert "✅" in reply
    assert settings.messaging.chat_provider == "openai"
    assert settings.messaging.chat_model == "gpt-4o-mini"


def test_bare_model_name_can_be_typed(chat) -> None:
    messenger, settings, _ = chat

    reply = _send(messenger, "/model gpt-4o-mini")

    assert "✅ Chat model set to `gpt-4o-mini`" in reply
    assert settings.messaging.chat_provider == "openai"
    assert settings.messaging.chat_model == "gpt-4o-mini"


def test_reset_returns_to_the_default_model(chat) -> None:
    messenger, settings, config_file = chat
    _send(messenger, "/model openai gpt-4o-mini")

    reply = _send(messenger, "/model reset")

    assert "gemini" in reply
    assert "gemini-2.5-pro" in reply
    assert settings.messaging.chat_provider == ""
    assert settings.messaging.chat_model == ""
    stored = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert "messaging" not in stored


def test_provider_without_key_is_refused(chat) -> None:
    messenger, settings, _ = chat

    reply = _send(messenger, "/model anthropic claude-sonnet-4-20250514")

    assert "not available" in reply
    assert settings.messaging.chat_provider == ""


def test_effort_is_saved_and_cleared_when_the_model_changes(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    messenger, settings, config_file = chat
    monkeypatch.setattr(
        "unboundcode.messaging.effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        "unboundcode.messaging.supports_effort_level", lambda *args: True
    )

    reply = _send(messenger, "/effort high")

    assert "Reasoning effort set to `high`" in reply
    assert settings.messaging.chat_effort == "high"
    stored = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert stored["messaging"]["chat_effort"] == "high"

    _send(messenger, "/model openai gpt-4o-mini")

    assert settings.messaging.chat_effort == ""
    stored = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert "chat_effort" not in stored["messaging"]


def test_effort_is_refused_for_an_unsupported_model(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    messenger, settings, _ = chat
    monkeypatch.setattr("unboundcode.messaging.effort_levels", lambda *args: ())
    monkeypatch.setattr(
        "unboundcode.messaging.supports_effort_level", lambda *args: False
    )

    reply = _send(messenger, "/effort")

    assert "Effort selection is not available" in reply
    assert settings.messaging.chat_effort == ""


def test_effort_max_is_saved_when_the_model_supports_it(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    messenger, settings, config_file = chat
    monkeypatch.setattr(
        "unboundcode.messaging.effort_levels",
        lambda *args: ("low", "medium", "high", "max"),
    )
    monkeypatch.setattr(
        "unboundcode.messaging.supports_effort_level",
        lambda *args: args[-1] in ("low", "medium", "high", "max"),
    )

    reply = _send(messenger, "/effort max")

    assert "Reasoning effort set to `max`" in reply
    assert settings.messaging.chat_effort == "max"
    stored = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert stored["messaging"]["chat_effort"] == "max"


def test_effort_level_beyond_the_model_ladder_is_refused(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    messenger, settings, _ = chat
    monkeypatch.setattr(
        "unboundcode.messaging.effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        "unboundcode.messaging.supports_effort_level", lambda *args: False
    )

    reply = _send(messenger, "/effort max")

    assert "`max` is not available" in reply
    assert "Available: low, medium, high" in reply
    assert settings.messaging.chat_effort == ""


def test_stale_chat_effort_is_treated_as_model_default(
    chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, settings, _ = chat
    settings.messaging.chat_effort = "max"
    monkeypatch.setattr(
        "unboundcode.messaging.effort_levels",
        lambda *args: ("low", "medium", "high"),
    )
    monkeypatch.setattr(
        "unboundcode.messaging.supports_effort_level", lambda *args: False
    )

    assert chat_effort_choice(settings) == ""


def test_handler_keeps_the_selected_thinking_model(chat) -> None:
    messenger, _, _ = chat
    handler = TelegramChatHandler()

    # The old code silently swapped any "pro"/"2.5" model for gemini-2.0-flash.
    provider = handler._get_provider()
    assert provider.provider_name == "gemini"
    assert provider.config.model == "gemini-2.5-pro"

    _send(messenger, "/model openai gpt-4o-mini")

    provider = handler._get_provider()
    assert provider.provider_name == "openai"
    assert provider.config.model == "gpt-4o-mini"

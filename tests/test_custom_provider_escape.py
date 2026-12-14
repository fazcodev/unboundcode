"""Esc cancels the custom-provider form instead of trapping the user."""

from __future__ import annotations

from io import StringIO

import pytest
from rich.console import Console

from unboundcode import onboarding


class FakeReader:
    """Stands in for KeyReader and feeds a fixed key sequence."""

    def __init__(self, keys: list[str]) -> None:
        self.keys = list(keys)

    def __enter__(self) -> "FakeReader":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def read(self, timeout: float = 0.05) -> str:
        if not self.keys:
            raise AssertionError("ask_text kept reading after the keys ran out")
        return self.keys.pop(0)


def _reader(monkeypatch: pytest.MonkeyPatch, keys: list[str]) -> None:
    monkeypatch.setattr(onboarding, "_keys_available", lambda: True)
    monkeypatch.setattr(
        "unboundcode.agent.terminal_keys.KeyReader",
        lambda **kwargs: FakeReader(keys),
    )


def test_escape_cancels_and_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    _reader(monkeypatch, ["a", "b", "esc"])

    assert onboarding.ask_text("Name") is None


def test_enter_submits_the_typed_text(monkeypatch: pytest.MonkeyPatch) -> None:
    _reader(monkeypatch, ["l", "o", "c", "a", "l", "enter"])

    assert onboarding.ask_text("Name") == "local"


def test_a_blank_enter_keeps_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _reader(monkeypatch, ["enter"])

    assert (
        onboarding.ask_text("Base URL", default="https://api.example.com/v1")
        == "https://api.example.com/v1"
    )


def test_backspace_removes_the_last_character(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _reader(monkeypatch, ["a", "b", "backspace", "enter"])

    assert onboarding.ask_text("Name") == "a"


def test_custom_provider_escape_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(onboarding, "ask_text", lambda *args, **kwargs: None)
    saved: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        onboarding,
        "save_custom_provider",
        lambda *args, **kwargs: saved.append(args) or "local",
    )
    output = StringIO()
    monkeypatch.setattr(onboarding, "console", Console(file=output, width=100))

    assert onboarding.prompt_custom_provider() is None
    assert saved == []
    assert "cancelled" in output.getvalue().lower()


def test_custom_provider_escape_mid_form_saves_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(["Local", None])
    monkeypatch.setattr(onboarding, "ask_text", lambda *args, **kwargs: next(answers))
    saved: list[tuple[object, ...]] = []
    monkeypatch.setattr(
        onboarding,
        "save_custom_provider",
        lambda *args, **kwargs: saved.append(args) or "local",
    )
    monkeypatch.setattr(onboarding, "console", Console(file=StringIO(), width=100))

    assert onboarding.prompt_custom_provider() is None
    assert saved == []


def test_custom_provider_saves_after_all_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answers = iter(["Local", "https://host/v1", "my-model", ""])
    monkeypatch.setattr(onboarding, "ask_text", lambda *args, **kwargs: next(answers))
    calls: list[tuple[object, ...]] = []

    def fake_save(*args: object, **kwargs: object) -> str:
        calls.append(args)
        return "local"

    monkeypatch.setattr(onboarding, "save_custom_provider", fake_save)
    monkeypatch.setattr(onboarding, "provider_label", lambda slug: "Local")
    monkeypatch.setattr(onboarding, "console", Console(file=StringIO(), width=100))

    assert onboarding.prompt_custom_provider() == ("local", "my-model")
    assert calls[0][:3] == ("Local", "https://host/v1", "my-model")
    assert calls[0][3] is None

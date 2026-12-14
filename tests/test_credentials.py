"""Credential precedence: a saved key wins and later saves replace it."""

from __future__ import annotations

from pathlib import Path

import pytest

from unboundcode import onboarding


def test_saved_key_overrides_an_exported_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(onboarding, "get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")

    onboarding.save_credential("gemini", "saved-first")
    assert onboarding.load_credential("gemini") == "saved-first"

    onboarding.save_credential("gemini", "saved-last")
    assert onboarding.load_credential("gemini") == "saved-last"


def test_exported_key_is_used_when_nothing_is_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(onboarding, "get_config_dir", lambda: tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "from-shell")

    assert onboarding.load_credential("gemini") == "from-shell"

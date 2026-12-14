"""Provider credentials are removed from every model-started child process."""

from __future__ import annotations

import os

from unboundcode.provider_env import expand_env, scrubbed_env


def test_scrubbed_env_removes_provider_keys(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test")
    monkeypatch.setenv("UNBOUNDCODE_TEST_SENTINEL", "kept")

    env = scrubbed_env()

    assert "OPENAI_API_KEY" not in env
    assert "GEMINI_API_KEY" not in env
    assert env.get("UNBOUNDCODE_TEST_SENTINEL") == "kept"
    assert env.get("PATH") == os.environ.get("PATH")


def test_extra_values_cannot_reintroduce_a_provider_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")

    env = scrubbed_env(extra={"ANTHROPIC_API_KEY": "again", "SAFE_VALUE": "1"})

    assert "ANTHROPIC_API_KEY" not in env
    assert env["SAFE_VALUE"] == "1"


def test_scrubbed_env_accepts_an_explicit_base() -> None:
    env = scrubbed_env(
        base={"OPENAI_API_KEY": "sk-test", "KEEP": "yes"},
        extra={"KEEP": "updated"},
    )

    assert "OPENAI_API_KEY" not in env
    assert env["KEEP"] == "updated"


def test_expansion_never_reads_the_parent_environment(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    env = scrubbed_env()

    # An MCP entry that references a provider key keeps the literal text
    # instead of expanding to the parent process's real key.
    assert expand_env("$OPENAI_API_KEY", env) == "$OPENAI_API_KEY"
    assert expand_env("${OPENAI_API_KEY}", env) == "${OPENAI_API_KEY}"

    env["SAFE"] = "yes"
    assert expand_env("${SAFE}/path", env) == "yes/path"
    assert expand_env("%SAFE%/path", env) == "yes/path"

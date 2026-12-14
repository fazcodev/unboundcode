"""Prompt history cursor tests: recall, draft restore, dedupe, limit."""

from __future__ import annotations

from unboundcode.agent.prompt_history import PromptHistory


def test_up_recalls_newest_and_down_restores_the_draft() -> None:
    history = PromptHistory()
    history.remember("first")
    history.remember("second")

    assert history.up("draft") == "second"
    assert history.up("draft") == "first"
    assert history.down() == "second"
    assert history.down() == "draft"
    assert history.down() is None


def test_empty_draft_is_restored_as_empty_text() -> None:
    history = PromptHistory()
    history.remember("only")
    assert history.up("") == "only"
    assert history.down() == ""


def test_consecutive_duplicates_are_not_stored() -> None:
    history = PromptHistory()
    history.remember("same")
    history.remember("same")
    history.remember("other")
    history.remember("other")
    assert history.entries == ("same", "other")


def test_limit_drops_the_oldest_prompt() -> None:
    history = PromptHistory(limit=2)
    history.remember("one")
    history.remember("two")
    history.remember("three")
    assert history.entries == ("two", "three")
    assert history.up("") == "three"
    assert history.up("") == "two"


def test_remember_resets_the_cursor() -> None:
    history = PromptHistory()
    history.remember("old")
    assert history.up("draft") == "old"
    history.remember("new")
    assert history.up("draft") == "new"

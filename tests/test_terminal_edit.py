"""Word navigation and deletion used by the prompt editors."""

from __future__ import annotations

from unboundcode.agent.terminal_edit import (
    delete_range,
    delete_word_after,
    delete_word_before,
    next_word_end,
    previous_word_start,
)


def test_previous_word_start_skips_whitespace_and_the_word() -> None:
    text = "fix the login bug"
    assert previous_word_start(text, len(text)) == 14
    assert previous_word_start(text, 14) == 8
    assert previous_word_start(text, 8) == 4
    assert previous_word_start(text, 0) == 0
    assert previous_word_start("   ", 3) == 0


def test_next_word_end_stops_after_the_word_and_its_spaces() -> None:
    text = "fix the login bug"
    assert next_word_end(text, 0) == 3
    assert next_word_end(text, 3) == 7
    assert next_word_end(text, 9) == 13
    assert next_word_end(text, len(text)) == len(text)
    assert next_word_end("one   two", 3) == 9


def test_delete_word_before_removes_one_word_and_keeps_the_rest() -> None:
    assert delete_word_before("fix the login bug", 19) == ("fix the login ", 14)
    assert delete_word_before("hello", 0) == ("hello", 0)
    assert delete_word_before("hello", 5) == ("", 0)


def test_delete_word_after_removes_one_word_and_keeps_the_caret() -> None:
    assert delete_word_after("fix the login bug", 4) == ("fix login bug", 4)
    assert delete_word_after("hello", 5) == ("hello", 5)


def test_delete_range_clamps_to_the_text() -> None:
    assert delete_range("abcdef", 1, 3) == ("adef", 1)
    assert delete_range("abcdef", 4, 2) == ("abef", 2)
    assert delete_range("abc", 9, 10) == ("abc", 3)

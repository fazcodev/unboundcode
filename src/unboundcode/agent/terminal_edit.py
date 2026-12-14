"""Small, pure text-editing operations shared by the prompt surfaces.

Word movement follows the usual terminal rules: a word is a run of non-space
characters, and moving right lands on the first character after the following
whitespace so repeated presses step over each word.
"""

from __future__ import annotations

WHITESPACE = " \t\n\r\f\v"


def _is_space(char: str) -> bool:
    return char in WHITESPACE


def previous_word_start(text: str, index: int) -> int:
    """Index where the word before ``index`` starts."""

    position = max(0, min(len(text), index))
    while position > 0 and _is_space(text[position - 1]):
        position -= 1
    while position > 0 and not _is_space(text[position - 1]):
        position -= 1
    return position


def next_word_end(text: str, index: int) -> int:
    """Index just after the next word, following readline's forward-word.

    Inside a word the caret moves to that word's end; on whitespace it skips
    the gap and lands after the following word.
    """

    position = max(0, min(len(text), index))
    if position < len(text) and not _is_space(text[position]):
        while position < len(text) and not _is_space(text[position]):
            position += 1
        return position
    while position < len(text) and _is_space(text[position]):
        position += 1
    while position < len(text) and not _is_space(text[position]):
        position += 1
    return position


def delete_word_before(text: str, index: int) -> tuple[str, int]:
    """Remove the word before ``index``; return the new text and caret."""

    start = previous_word_start(text, index)
    caret = max(0, min(len(text), index))
    return text[:start] + text[caret:], start


def delete_word_after(text: str, index: int) -> tuple[str, int]:
    """Remove the word after ``index``; return the new text and caret.

    Inside a word the trailing space goes with it, so the sentence keeps single
    spacing. Starting on whitespace removes that gap plus the word.
    """

    caret = max(0, min(len(text), index))
    inside_word = caret < len(text) and not _is_space(text[caret])
    end = next_word_end(text, caret)
    if inside_word:
        while end < len(text) and _is_space(text[end]):
            end += 1
    if end == caret and caret < len(text):
        end = caret + 1
    return text[:caret] + text[end:], caret


def delete_range(text: str, start: int, end: int) -> tuple[str, int]:
    """Remove ``[start, end)`` clamped to the text; return text and caret."""

    left = max(0, min(len(text), min(start, end)))
    right = max(left, min(len(text), max(start, end)))
    return text[:left] + text[right:], left


__all__ = [
    "delete_range",
    "delete_word_after",
    "delete_word_before",
    "next_word_end",
    "previous_word_start",
]

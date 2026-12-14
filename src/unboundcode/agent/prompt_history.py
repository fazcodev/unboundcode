"""Submitted-prompt recall for the chat and queue input boxes.

Up recalls the previous prompt, Down walks forward and finally returns the
draft the user was typing before the first Up. The store is shared by both
boxes so a prompt queued during a turn is recalled at the idle prompt too.
"""

from __future__ import annotations


class PromptHistory:
    """A bounded list of submitted prompts plus the saved draft cursor."""

    def __init__(self, limit: int = 200) -> None:
        self.limit = max(1, int(limit))
        self._entries: list[str] = []
        self._index: int | None = None
        self._draft = ""

    @property
    def entries(self) -> tuple[str, ...]:
        """Submitted prompts, oldest first (tests and display helpers)."""

        return tuple(self._entries)

    def remember(self, text: str) -> None:
        """Record one submitted prompt and reset the recall cursor."""

        value = text or ""
        if not value.strip():
            self.reset()
            return
        if not self._entries or self._entries[-1] != value:
            self._entries.append(value)
            overflow = len(self._entries) - self.limit
            if overflow > 0:
                del self._entries[:overflow]
        self.reset()

    def showing(self, text: str) -> bool:
        """True while ``text`` is the entry the Up/Down cursor points at."""

        return self._index is not None and self._entries[self._index] == text

    def up(self, current: str) -> str | None:
        """Previous prompt; the first call saves ``current`` as the draft."""

        if not self._entries:
            return None
        if self._index is None:
            self._draft = current
            self._index = len(self._entries) - 1
        elif self._index > 0:
            self._index -= 1
        return self._entries[self._index]

    def down(self) -> str | None:
        """Next prompt, then the saved draft; ``None`` means no recall."""

        if self._index is None:
            return None
        if self._index < len(self._entries) - 1:
            self._index += 1
            return self._entries[self._index]
        draft = self._draft
        self._index = None
        self._draft = ""
        return draft

    def reset(self) -> None:
        """Forget the cursor without dropping the stored prompts."""

        self._index = None
        self._draft = ""


__all__ = ["PromptHistory"]

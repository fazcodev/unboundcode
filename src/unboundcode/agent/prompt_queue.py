"""In-memory prompt queue used by the interactive terminal chat.

The queue is deliberately small: it stores prompts typed while an agent turn is
running and hands them back to the loop at safe boundaries. It is not persisted;
an injected prompt is persisted as a normal ``user`` message by the loop.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class QueuedPrompt:
    """One prompt waiting to be injected or run as the next turn."""

    id: str
    text: str
    created_at: float


class PromptQueue:
    """A bounded FIFO with mutation notifications.

    The input session and the agent loop can touch the queue from different
    execution contexts, so every mutation is guarded by one lock. Listeners run
    after the lock is released and must be cheap; a listener that raises never
    breaks a queue operation.
    """

    def __init__(self, limit: int = 100) -> None:
        self._items: list[QueuedPrompt] = []
        self._listeners: list[Callable[[], None]] = []
        self._lock = threading.RLock()
        self._limit = max(1, int(limit))

    def add(self, text: str) -> QueuedPrompt | None:
        """Append ``text`` unless the queue is at its limit."""

        prompt = QueuedPrompt(
            id=uuid.uuid4().hex,
            text=text,
            created_at=time.time(),
        )
        with self._lock:
            if len(self._items) >= self._limit:
                return None
            self._items.append(prompt)
        self._notify()
        return prompt

    def snapshot(self) -> tuple[QueuedPrompt, ...]:
        """Return an immutable copy of the current order."""

        with self._lock:
            return tuple(self._items)

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def peek(self) -> QueuedPrompt | None:
        with self._lock:
            return self._items[0] if self._items else None

    def contains(self, prompt_id: str) -> bool:
        with self._lock:
            return any(item.id == prompt_id for item in self._items)

    def pop(self) -> QueuedPrompt | None:
        """Remove and return the FIFO head; the single drain point."""

        with self._lock:
            if not self._items:
                return None
            prompt = self._items.pop(0)
        self._notify()
        return prompt

    def remove(self, prompt_id: str) -> bool:
        with self._lock:
            for index, item in enumerate(self._items):
                if item.id == prompt_id:
                    del self._items[index]
                    break
            else:
                return False
        self._notify()
        return True

    def move(self, prompt_id: str, delta: int) -> bool:
        """Move one prompt by ``delta`` positions, clamped at both ends."""

        if delta == 0:
            return False
        with self._lock:
            for index, item in enumerate(self._items):
                if item.id != prompt_id:
                    continue
                target = max(0, min(len(self._items) - 1, index + delta))
                if target == index:
                    return False
                self._items.insert(target, self._items.pop(index))
                break
            else:
                return False
        self._notify()
        return True

    def clear(self) -> int:
        with self._lock:
            removed = len(self._items)
            self._items.clear()
        if removed:
            self._notify()
        return removed

    def subscribe(self, listener: Callable[[], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def unsubscribe(self, listener: Callable[[], None]) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def _notify(self) -> None:
        # Copy under the lock so a listener cannot mutate the list being walked.
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener()
            except Exception:  # noqa: BLE001 - a listener must not break the queue
                pass

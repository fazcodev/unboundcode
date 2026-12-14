"""Helpers for injecting queued prompts into a running agent turn.

These helpers have no Rich dependency. The agent loops use them at the boundary
between model calls, and the CLI uses the same drain loop after a turn returns.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from typing import Any, Protocol

from unboundcode.agent.prompt_queue import PromptQueue


class QuiescenceSource(Protocol):
    """Minimal surface the loop needs from the terminal input session."""

    def queue_quiescence_remaining(self) -> float:
        """Seconds to wait before draining, so a reorder is not interrupted."""


async def wait_for_queue_quiescence(
    guard: QuiescenceSource | None,
    queue: PromptQueue | None,
    *,
    cap: float = 1.0,
    slice: float = 0.02,
) -> None:
    """Wait briefly while the user is actively working in the queue view.

    The wait is bounded by ``cap`` so an open panel can never stall a turn. It
    is skipped entirely when there is no guard, no queue, or nothing queued.
    """

    if guard is None or queue is None or queue.count() == 0:
        return
    deadline = time.monotonic() + cap
    while (remaining := guard.queue_quiescence_remaining()) > 0:
        if time.monotonic() >= deadline:
            return
        await asyncio.sleep(min(slice, remaining))


async def run_turns_with_queue(
    agent: Any,
    first_prompt: str,
    queue: PromptQueue,
    on_response: Callable[[str], Any],
    *,
    guard: QuiescenceSource | None = None,
) -> None:
    """Run ``first_prompt`` and then each queued prompt as its own turn.

    A prompt queued while the first turn runs is drained before the next model
    request inside the loop; anything left over runs here as normal consecutive
    turns, preserving order. If a turn raises, the exception propagates and the
    remaining prompts stay in the queue for the caller to report.
    """

    response = await agent.run(first_prompt)
    if inspect.isawaitable(result := on_response(response)):
        await result
    while True:
        await wait_for_queue_quiescence(guard, queue)
        item = queue.pop()
        if item is None:
            return
        response = await agent.run(item.text)
        if inspect.isawaitable(result := on_response(response)):
            await result


__all__ = [
    "QuiescenceSource",
    "run_turns_with_queue",
    "wait_for_queue_quiescence",
]

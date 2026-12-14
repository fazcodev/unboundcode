"""Prompt queue model: order, atomicity, limits, and listeners."""

from __future__ import annotations

import threading

from unboundcode.agent.prompt_queue import PromptQueue


def test_fifo_preserves_exact_text() -> None:
    queue = PromptQueue()
    first = queue.add("first\nline")
    second = queue.add("second")

    assert first is not None and second is not None
    assert queue.count() == 2
    assert queue.peek() == first
    assert queue.snapshot() == (first, second)
    assert queue.pop() == first
    assert queue.pop() == second
    assert queue.pop() is None


def test_contains_remove_and_missing_ids() -> None:
    queue = PromptQueue()
    first = queue.add("a")
    second = queue.add("b")
    assert first is not None and second is not None

    assert queue.contains(first.id)
    assert queue.remove(first.id) is True
    assert not queue.contains(first.id)
    assert queue.remove(first.id) is False
    assert queue.move("missing", 1) is False
    assert queue.snapshot() == (second,)


def test_move_clamps_and_keeps_order() -> None:
    queue = PromptQueue()
    first = queue.add("a")
    second = queue.add("b")
    third = queue.add("c")
    assert first is not None and second is not None and third is not None

    assert queue.move(third.id, -1) is True
    assert [item.text for item in queue.snapshot()] == ["a", "c", "b"]
    assert queue.move(third.id, -1) is True
    assert [item.text for item in queue.snapshot()] == ["c", "a", "b"]
    assert queue.move(third.id, -1) is False
    assert queue.move(second.id, 1) is False
    assert queue.move(second.id, 0) is False


def test_clear_returns_count_and_listeners_fire_once() -> None:
    queue = PromptQueue()
    calls: list[int] = []
    queue.subscribe(lambda: calls.append(1))
    queue.add("a")
    queue.add("b")
    assert calls == [1, 1]

    assert queue.clear() == 2
    assert calls == [1, 1, 1]
    assert queue.clear() == 0
    assert calls == [1, 1, 1]
    queue.unsubscribe(lambda: None)


def test_listener_errors_never_break_mutations() -> None:
    queue = PromptQueue()

    def broken() -> None:
        raise RuntimeError("listener failed")

    queue.subscribe(broken)
    assert queue.add("a") is not None
    assert queue.pop() is not None


def test_limit_rejects_new_items_without_touching_existing() -> None:
    queue = PromptQueue(limit=2)
    first = queue.add("a")
    second = queue.add("b")
    assert first is not None and second is not None
    assert queue.add("c") is None
    assert queue.snapshot() == (first, second)


def test_concurrent_add_and_pop_loses_nothing() -> None:
    queue = PromptQueue(limit=1000)
    added: list[str] = []
    lock = threading.Lock()

    def producer(index: int) -> None:
        for offset in range(50):
            prompt = queue.add(f"{index}-{offset}")
            assert prompt is not None
            with lock:
                added.append(prompt.id)

    threads = [threading.Thread(target=producer, args=(index,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert queue.count() == 200
    popped = {queue.pop().id for _ in range(200)}  # type: ignore[union-attr]
    assert popped == set(added)
    assert queue.pop() is None

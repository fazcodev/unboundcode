"""Failure-triggered memory hints (UNBOUNDCODE-MEMORY-ROBUSTNESS-PLAN.md).

Covers: error-signature matching, the injector (delivery, session dedupe,
never-raise), the executor `_finish` wire-in, the `CheckoutBusy` recovery
hint, and turn-boundary failure carryover ranking.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService
from unboundcode.memstore.context import MemoryContextBuilder, fact_version
from unboundcode.memstore.failure_hints import (
    FailureHintInjector,
    match_signature,
)
from unboundcode.providers import Message
from unboundcode.tools.execution import ToolExecutor, ToolResult
from unboundcode.worktrees.lock import CheckoutBusy


@pytest.fixture
def service(tmp_path: Path):
    config = MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="hybrid",
        max_items=8,
        max_context_tokens=700,
        max_session_memory_tokens=4_000,
    )
    project = tmp_path / "project"
    project.mkdir()
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


def _save_lock_fact(service: MemoryService):
    return service.save(
        "Checkout lock live-holder wedge: when 'Checkout is busy after 30s' "
        "names a live pid, kill that pid from an outside terminal; "
        "process_stop cannot help.",
        subject="checkout lock",
        tags=["checkout-lock"],
    ).fact


# ── Signature matching ──────────────────────────────────────────────────────


def test_match_signature_hits_checkout_busy():
    sig = match_signature("Checkout is busy after 30s (pid 17344, purpose tool bash_execute)")
    assert sig is not None
    assert sig.needle == "checkout is busy"


def test_match_signature_is_case_insensitive():
    sig = match_signature("ERROR: WORKTREE_BUSY on this checkout")
    assert sig is not None
    assert sig.query


def test_match_signature_misses_unrelated_text():
    assert match_signature("file not found: README.md") is None
    assert match_signature("") is None
    assert match_signature(None) is None


# ── Injector ────────────────────────────────────────────────────────────────


def test_injector_delivers_hint_and_marks_shown(service: MemoryService):
    fact = _save_lock_fact(service)
    shown: dict[int, str] = {}
    injector = FailureHintInjector(service, shown)

    hinted = injector.hint_for("Checkout is busy after 30s (pid 42)")
    assert hinted is not None
    hint_text, fact_id = hinted
    assert fact_id == fact.id
    assert f"[Memory hint #{fact.id}]" in hint_text
    assert "memory_get" in hint_text
    # Marked shown so turn-boundary injection will not repeat it.
    assert shown[fact.id] == fact_version(fact)


def test_injector_skips_already_shown_facts(service: MemoryService):
    fact = _save_lock_fact(service)
    shown = {fact.id: fact_version(fact)}
    injector = FailureHintInjector(service, shown)
    assert injector.hint_for("Checkout is busy after 30s") is None


def test_injector_resolves_each_signature_once(service: MemoryService):
    _save_lock_fact(service)
    shown: dict[int, str] = {}
    injector = FailureHintInjector(service, shown)
    first = injector.hint_for("Checkout is busy after 30s (pid 1)")
    assert first is not None
    # Same signature again: no second hint (and no second search).
    assert injector.hint_for("Checkout is busy after 30s (pid 2)") is None


def test_injector_never_raises_on_broken_service():
    class Broken:
        def search(self, *args, **kwargs):
            raise RuntimeError("db gone")

    injector = FailureHintInjector(Broken(), {})
    assert injector.hint_for("Checkout is busy after 30s") is None
    assert injector.hint_for(None) is None
    assert injector.hint_for("unrelated failure") is None


# ── Executor wire-in ────────────────────────────────────────────────────────


def test_executor_finish_appends_hint_and_tracks_last_error(
    service: MemoryService, tmp_path: Path
):
    fact = _save_lock_fact(service)
    executor = ToolExecutor(settings=Settings(), roots=[tmp_path])
    executor.memory_hints = FailureHintInjector(service, {})

    result = ToolResult(
        success=False,
        output="",
        error="Checkout is busy after 30s (pid 17344, purpose tool bash_execute)",
    )
    finished = executor._finish(result)
    assert "[Memory hint #" in finished.output
    assert finished.metadata["memory_hint"] == fact.id
    assert "Checkout is busy" in executor.last_error_text


def test_executor_finish_healthy_result_has_no_hint(
    service: MemoryService, tmp_path: Path
):
    _save_lock_fact(service)
    executor = ToolExecutor(settings=Settings(), roots=[tmp_path])
    executor.memory_hints = FailureHintInjector(service, {})

    result = ToolResult(success=True, output="all good")
    finished = executor._finish(result)
    assert "Memory hint" not in finished.output
    assert "memory_hint" not in finished.metadata
    assert executor.last_error_text == ""


def test_executor_finish_hint_respects_result_cap(
    service: MemoryService, tmp_path: Path
):
    _save_lock_fact(service)
    executor = ToolExecutor(settings=Settings(), roots=[tmp_path])
    executor.memory_hints = FailureHintInjector(service, {})
    executor.result_cap = 64  # tiny cap: output alone fills it

    result = ToolResult(
        success=False,
        output="x" * 500,
        error="Checkout is busy after 30s (pid 17344)",
    )
    finished = executor._finish(result)
    # Output + hint together stay within the per-result cap.
    assert len(finished.output.encode("utf-8")) <= executor.result_cap
    # Hint was truncated away entirely, so no metadata claims it.
    assert "memory_hint" not in finished.metadata
    # bytes metadata reflects the final capped output.
    assert finished.metadata["bytes"] == len(finished.output.encode("utf-8"))


def test_executor_finish_without_injector_is_unchanged(tmp_path: Path):
    executor = ToolExecutor(settings=Settings(), roots=[tmp_path])
    assert executor.memory_hints is None
    result = ToolResult(
        success=False,
        output="",
        error="Checkout is busy after 30s (pid 17344)",
    )
    finished = executor._finish(result)
    assert "Memory hint" not in finished.output
    # Carryover tracking still works without an injector.
    assert "Checkout is busy" in executor.last_error_text


def test_consume_last_error_is_one_shot(tmp_path: Path):
    executor = ToolExecutor(settings=Settings(), roots=[tmp_path])
    executor._finish(
        ToolResult(success=False, output="", error="Checkout is busy after 30s")
    )
    assert executor.consume_last_error() == "Checkout is busy after 30s"
    # Second consume: bias does not outlive the failure.
    assert executor.consume_last_error() == ""


def test_injector_stats_count_matched_and_delivered(service: MemoryService):
    _save_lock_fact(service)
    injector = FailureHintInjector(service, {})

    injector.hint_for("Checkout is busy after 30s (pid 1)")  # delivered
    injector.hint_for("Checkout is busy after 30s (pid 2)")  # matched, resolved
    injector.hint_for("Maximum iterations reached")  # matched, no fact -> dead
    injector.hint_for("unrelated failure")  # not counted

    stats = injector.stats()
    assert stats["checkout is busy"] == {"matched": 2, "delivered": 1}
    assert stats["maximum iterations reached"] == {"matched": 1, "delivered": 0}


# ── CheckoutBusy recovery hint ──────────────────────────────────────────────


def test_checkout_busy_hint_for_live_pid(tmp_path: Path):
    busy = CheckoutBusy(
        tmp_path,
        {"pid": os.getpid(), "purpose": "tool bash_execute"},
        timeout=30,
    )
    message = str(busy)
    assert "Checkout is busy after 30s" in message
    assert "taskkill" in message or "kill -9" in message
    assert str(os.getpid()) in message


def test_checkout_busy_no_hint_without_holder(tmp_path: Path):
    busy = CheckoutBusy(tmp_path, None, timeout=30)
    assert "taskkill" not in str(busy)
    assert "kill -9" not in str(busy)


def test_checkout_busy_no_hint_for_dead_pid(tmp_path: Path):
    busy = CheckoutBusy(
        tmp_path,
        {"pid": 999_999_999, "purpose": "tool bash_execute"},
        timeout=30,
    )
    assert "taskkill" not in str(busy)


# ── Failure carryover ranking ───────────────────────────────────────────────


def test_failure_query_surfaces_error_fact_for_unrelated_prompt(
    service: MemoryService,
):
    fact = _save_lock_fact(service)
    builder = MemoryContextBuilder(service)
    messages = [Message(role="user", content="what should we do next?")]

    # Without the failure query, the lock fact is not relevant to the prompt.
    plain = builder.build("what should we do next?", messages=messages)
    if plain is not None:
        assert fact.id not in plain.fact_ids

    builder2 = MemoryContextBuilder(service)
    carried = builder2.build(
        "what should we do next?",
        messages=messages,
        failure_query="Checkout is busy after 30s (pid 17344, purpose tool bash_execute)",
    )
    assert carried is not None
    assert fact.id in carried.fact_ids

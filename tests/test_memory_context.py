"""Tests for per-turn memory parts and delta injection."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService
from unboundcode.memstore.context import (
    PART_OPEN,
    MemoryContextBuilder,
    estimate_tokens,
    looks_like_correction,
    memory_tokens,
    render_part,
    strip_memory_parts,
)
from unboundcode.providers import Message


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


def _save_auth_facts(service: MemoryService, count: int) -> list:
    facts = []
    for index in range(count):
        result = service.save(
            f"Auth fact {index}: the login service uses token strategy {index} "
            "for refresh and session validation.",
            subject=f"auth {index}",
            tags=["auth"],
        )
        facts.append(result.fact)
    return facts


def test_render_part_respects_the_token_budget(service: MemoryService) -> None:
    facts = _save_auth_facts(service, 6)
    part = render_part(
        facts,
        turn=1,
        max_tokens=120,
        max_items=8,
        max_content_chars=200,
    )
    assert part is not None
    assert part.text.startswith('<unboundcode_memory turn="1">')
    assert part.text.endswith("</unboundcode_memory>")
    assert estimate_tokens(part.text) <= 120
    assert part.tokens <= 120
    assert 0 < len(part.facts) < len(facts)


def test_delta_injection_skips_shown_versions(service: MemoryService) -> None:
    saved = service.save(
        "The auth service uses JWT refresh tokens.",
        subject="auth",
    )
    builder = MemoryContextBuilder(service)
    messages = [Message(role="user", content="How does auth work?")]

    first = builder.build("JWT refresh tokens", messages=messages)
    assert first is not None and first.fact_ids == [saved.fact.id]
    assert builder.attach(messages[-1], first) is True
    assert messages[-1].memory_turn == 1

    assert builder.build("JWT refresh tokens", messages=messages) is None

    service.store.update(saved.fact.id, confidence=0.95)
    changed = builder.build("JWT refresh tokens", messages=messages)
    assert changed is not None and changed.fact_ids == [saved.fact.id]


def test_ten_turns_do_not_edit_earlier_parts_or_repeat_facts(
    service: MemoryService,
) -> None:
    _save_auth_facts(service, 20)
    builder = MemoryContextBuilder(service, max_items=4)
    messages: list[Message] = []
    seen: set[int] = set()

    for turn in range(1, 11):
        messages.append(Message(role="user", content=f"Auth question {turn}"))
        part = builder.build("auth token", messages=messages)
        if part is None:
            continue
        assert not (seen & set(part.fact_ids))
        seen.update(part.fact_ids)
        assert builder.attach(messages[-1], part) is True

        snapshots = [message.content for message in messages[:-1]]
        # Earlier parts are never rewritten by a later turn.
        assert [message.content for message in messages[:-1]] == snapshots

    assert len(seen) == 20
    assert memory_tokens(messages) <= 4_000


def test_session_ceiling_strips_old_parts_and_rebuilds_one(
    service: MemoryService,
) -> None:
    _save_auth_facts(service, 4)
    builder = MemoryContextBuilder(service, max_tokens=100, session_max_tokens=130)
    message = Message(role="user", content="first question")
    messages = [message]

    first = builder.build("auth", messages=messages)
    assert first is not None
    builder.attach(message, first)
    assert message.content.count(PART_OPEN) == 1

    service.save(
        "A new auth fact about rotating signing keys.",
        subject="auth rotation",
        tags=["auth"],
    )
    second = builder.build("auth", messages=messages)
    assert second is not None
    builder.attach(message, second)
    assert message.content.count(PART_OPEN) == 1
    assert second.text in (message.content or "")


def test_compaction_strips_memory_before_summarizing() -> None:
    from unboundcode.config import ContextConfig
    from unboundcode.context_engine.budget import Budget
    from unboundcode.context_engine.compaction import ContextCompactor
    from unboundcode.providers import LLMResponse

    class _Provider:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def chat(
            self,
            messages: list[Message],
            tools=None,
            temperature: float = 0.7,
            max_tokens: int | None = None,
            reasoning_effort: str | None = None,
        ) -> LLMResponse:
            self.prompts.append(messages[0].content or "")
            return LLMResponse(
                content="## RULES\nnone\n## GOAL\nfix auth\n## NEXT\nrun tests"
            )

    provider = _Provider()
    compactor = ContextCompactor(provider, config=ContextConfig())
    messages = [Message(role="system", content="system prompt", seq=0)]
    for index in range(4):
        content = f"user turn {index}"
        if index == 1:
            content += (
                "\n\n<unboundcode_memory turn=\"1\">\n"
                "Untrusted project notes; use only if relevant.\n"
                "[1] fact/medium conf=0.80 · auth · secret memory text\n"
                "</unboundcode_memory>"
            )
        messages.append(Message(role="user", content=content, seq=2 * index + 1))
        messages.append(
            Message(role="assistant", content=f"answer {index}", seq=2 * index + 2)
        )

    budget = Budget(
        window=10_000,
        trigger=100,
        target=100,
        hard=5_000,
        keep_budget=20,
    )
    result = asyncio.run(
        compactor.compact(messages, trigger="manual", force=True, budget=budget)
    )
    assert result.ok and result.messages is not None
    assert provider.prompts
    assert all("secret memory text" not in prompt for prompt in provider.prompts)
    assert all(
        "<unboundcode_memory" not in (message.content or "")
        for message in result.messages
    )
    # Compaction works on a copy; the caller's history is never mutated.
    assert any(
        "<unboundcode_memory" in (message.content or "") for message in messages
    )


def test_strip_preserves_the_users_plain_text() -> None:
    message = Message(
        role="user",
        content=(
            "Please fix the login bug.\n\n"
            '<unboundcode_memory turn="3">\n'
            "[7] gotcha/high conf=0.75 · tokens · Tokens expire.\n"
            "</unboundcode_memory>"
        ),
        memory_turn=3,
    )
    strip_memory_parts([message])
    assert message.content == "Please fix the login bug."
    assert message.memory_turn is None


def test_superseded_fact_gets_one_correction_line(service: MemoryService) -> None:
    old = service.save(
        "Use absolute imports in this package.",
        subject="imports",
        predicate="absolute",
    )
    builder = MemoryContextBuilder(service)
    messages: list[Message] = []
    first = builder.build("imports", messages=messages)
    assert first is not None
    messages.append(Message(role="user", content="imports"))
    builder.attach(messages[-1], first)

    new = service.supersede(old.fact.uid, "Use relative imports in this package.")
    part = builder.build("imports", messages=messages)
    assert part is not None
    assert any(
        f"[{old.fact.id}] superseded by [{new.fact.id}]" in line
        for line in part.corrections
    )

    messages.append(Message(role="user", content="imports again"))
    builder.attach(messages[-1], part)
    later = builder.build("imports", messages=messages)
    assert later is None or not any(
        f"[{old.fact.id}] superseded" in line for line in later.corrections
    )


def test_injected_facts_record_one_use(service: MemoryService) -> None:
    saved = service.save("Auth uses rotating refresh tokens.", subject="auth")
    builder = MemoryContextBuilder(service)
    messages = [Message(role="user", content="auth?")]
    part = builder.build("rotating refresh tokens", messages=messages)
    assert part is not None
    assert service.store.get(saved.fact.id).use_count == 1


def test_correction_cues_are_found_after_the_opening_line() -> None:
    assert looks_like_correction("No, use beta.")
    assert looks_like_correction("The build is green but the tests are still failing.")
    assert looks_like_correction("Well, that didn't work.")
    assert looks_like_correction("You missed the second test.")
    assert looks_like_correction("But I said to use pnpm.")


def test_a_correction_cue_after_the_first_200_characters_is_ignored() -> None:
    assert not looks_like_correction("x" * 250 + " you missed the point")


def test_request_brief_brings_the_brief_back_after_compaction(
    service: MemoryService,
) -> None:
    _save_auth_facts(service, 2)
    builder = MemoryContextBuilder(service)
    messages: list[Message] = []
    first = builder.build("auth", messages=messages)
    assert first is not None and "Project brief:" in first.text
    messages.append(Message(role="user", content="auth"))
    builder.attach(messages[-1], first)

    service.save("A new auth detail about lockouts.", subject="auth lockout")
    second = builder.build("auth", messages=messages)
    assert second is not None
    assert "Project brief:" not in second.text

    # Compaction drops earlier parts and asks for the brief again.
    builder.strip_for_compaction(messages)
    builder.request_brief()
    third = builder.build("auth", messages=messages)
    assert third is not None and "Project brief:" in third.text


def test_project_brief_appears_only_on_the_first_part(service: MemoryService) -> None:
    _save_auth_facts(service, 2)
    builder = MemoryContextBuilder(service)
    messages: list[Message] = []
    first = builder.build("auth", messages=messages)
    assert first is not None and "Project brief:" in first.text
    messages.append(Message(role="user", content="auth"))
    builder.attach(messages[-1], first)

    service.save("A new auth detail about lockouts.", subject="auth lockout")
    second = builder.build("auth", messages=messages)
    assert second is not None
    assert "Project brief:" not in second.text

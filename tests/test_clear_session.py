"""The /clear path must leave no context behind in the same session."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console

from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
from unboundcode.config import ContextConfig, ProviderConfig, Settings
from unboundcode.memstore.context import MemoryContextBuilder
from unboundcode.providers import LLMResponse
from unboundcode.providers.llm import describe_provider_error
from unboundcode.sessions.manager import (
    SessionMessage,
    SessionStore,
    restore_context,
)


class QuietProvider:
    """A provider that never runs; these tests only inspect state."""

    config = ProviderConfig(model="test/model")

    async def chat(self, *args, **kwargs):
        return LLMResponse(content="ok", usage={"prompt_tokens": 1})


def test_session_store_clear_hides_the_old_transcript(tmp_path: Path) -> None:
    directory = tmp_path / "sessions"
    store = SessionStore(directory)
    session = store.create(
        agent_id="unboundcode", session_id="abc", project_path=str(tmp_path)
    )
    store.append(session.key, SessionMessage(role="user", content="old question"))
    store.append(session.key, SessionMessage(role="assistant", content="old answer"))

    assert store.clear(session.key) is True

    reloaded = SessionStore(directory).load("agent:unboundcode:abc")
    assert reloaded is not None
    assert reloaded.messages == []
    assert restore_context(reloaded) == []

    rows = SessionStore(directory).list_sessions()
    row = next(item for item in rows if item["session_id"] == "abc")
    assert row["message_count"] == 0
    assert row["preview"] == ""


def test_agent_reset_with_clear_session_drops_history_and_queue(
    tmp_path: Path,
) -> None:
    agent = EnhancedAgentLoop(
        provider=QuietProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=Settings(context=ContextConfig()),
    )
    try:
        agent.session_store.append(
            agent.session_key, SessionMessage(role="user", content="old question")
        )
        agent.prompt_queue.add("queued for the old chat")
        agent._system_persisted = True

        agent.reset(clear_session=True)

        assert agent.messages == []
        assert agent._restored_messages == []
        assert agent.prompt_queue.count() == 0
        assert agent._system_persisted is False
        reloaded = SessionStore(tmp_path / "sessions").load(agent.session_key)
        assert reloaded is not None
        assert reloaded.messages == []
    finally:
        agent.close()


def test_a_switch_reset_keeps_the_stored_transcript(tmp_path: Path) -> None:
    directory = tmp_path / "sessions"
    store = SessionStore(directory)
    session = store.create(
        agent_id="unboundcode", session_id="keep", project_path=str(tmp_path)
    )
    store.append(session.key, SessionMessage(role="user", content="keep me"))
    agent = EnhancedAgentLoop(
        provider=QuietProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=directory,
        console=Console(file=io.StringIO()),
        settings=Settings(context=ContextConfig()),
    )
    try:
        agent.conv_session = session
        agent.session_key = session.key
        agent.reset()
        assert SessionStore(directory).load(session.key).messages != []
    finally:
        agent.close()


def test_invalid_parameter_error_shows_the_upstream_reason() -> None:
    error = Exception(
        'litellm.BadRequestError: {"error": {"message": "reasoning_effort is '
        'not supported", "type": "invalid_request_error"}}'
    )
    message = describe_provider_error(error)
    assert "HTTP 400" in message
    assert "reasoning_effort is not supported" in message


def test_session_candidates_accepts_a_clear_floor(tmp_path: Path) -> None:
    from unboundcode.config import MemoryConfig
    from unboundcode.memstore import MemoryService, retrieval

    project = tmp_path / "project"
    project.mkdir()
    service = MemoryService(
        MemoryConfig(db_path=tmp_path / "memory.db", storage="hybrid"),
        project_path=project,
        worktree_path=project,
    )
    try:
        assert (
            retrieval.session_candidates(
                service.store,
                session_id="session",
                project_path=str(project),
                since="2026-01-01T00:00:00.000Z",
            )
            == []
        )
    finally:
        service.close()


def test_memory_reset_for_clear_keeps_shown_facts() -> None:
    builder = MemoryContextBuilder(
        SimpleNamespace(
            config=SimpleNamespace(
                max_items=8,
                max_context_tokens=700,
                max_session_memory_tokens=4_000,
            )
        )
    )
    builder.shown[7] = "v1"
    builder._recent_user_text.extend(["old topic", "older topic"])
    builder._pending_shown.add(3)

    builder.reset_for_clear()

    # A fact already sent must not be sent again after the clear.
    assert builder.shown == {7: "v1"}
    # Old queries must not steer the next retrieval.
    assert builder._recent_user_text == []
    assert builder._pending_shown == set()
    assert builder.cleared_at

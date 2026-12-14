"""Steering drain order, loop boundaries, and quiescence."""

from __future__ import annotations

import asyncio
import json
import time
from io import StringIO

import pytest
from rich.console import Console

from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
from unboundcode.agent.loop import AgentLoop
from unboundcode.agent.prompt_queue import PromptQueue
from unboundcode.agent.steering import (
    run_turns_with_queue,
    wait_for_queue_quiescence,
)
from unboundcode.providers.llm import LLMResponse, ToolCall


def _console() -> Console:
    return Console(file=StringIO(), width=100, no_color=True)


class _TwoStepProvider:
    reasoning_effort = None
    _session_id = None

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str | None]]] = []

    async def chat(self, messages, tools):
        self.calls.append([(message.role, message.content) for message in messages])
        if len(self.calls) == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="call_1", name="unknown_tool", arguments={})
                ]
            )
        return LLMResponse(content="done")


class _ThreeStepProvider:
    reasoning_effort = None
    _session_id = None

    def __init__(self) -> None:
        self.calls: list[list[tuple[str, str | None]]] = []

    async def chat(self, messages, tools):
        self.calls.append([(message.role, message.content) for message in messages])
        if len(self.calls) < 3:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"call_{len(self.calls)}",
                        name="unknown_tool",
                        arguments={},
                    )
                ]
            )
        return LLMResponse(content="done")


class _StreamingProvider:
    reasoning_effort = None
    _session_id = None

    def __init__(self, queue: PromptQueue) -> None:
        self.queue = queue
        self.calls = 0
        self.messages_after_add: int | None = None

    async def stream_chat_events(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            yield {"type": "reasoning_delta", "text": "thinking"}
            self.queue.add("mid-stream")
            self.messages_after_add = len(messages)
            yield {
                "type": "done",
                "response": LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_stream",
                            name="unknown_tool",
                            arguments={},
                        )
                    ]
                ),
            }
        else:
            yield {"type": "done", "response": LLMResponse(content="done")}


class _TextProvider:
    reasoning_effort = None
    _session_id = None

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, messages, tools):
        self.calls += 1
        return LLMResponse(content="answer")


class _StubAgent:
    def __init__(self, fail_on: str | None = None) -> None:
        self.prompts: list[str] = []
        self.fail_on = fail_on

    async def run(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt == self.fail_on:
            raise RuntimeError("turn failed")
        return f"answer:{prompt}"


def test_run_turns_with_queue_drains_in_fifo_order() -> None:
    async def scenario() -> None:
        agent = _StubAgent()
        queue = PromptQueue()
        queue.add("second")
        queue.add("third")
        responses: list[str] = []

        await run_turns_with_queue(agent, "first", queue, responses.append)

        assert agent.prompts == ["first", "second", "third"]
        assert responses == ["answer:first", "answer:second", "answer:third"]
        assert queue.count() == 0

    asyncio.run(scenario())


def test_run_turns_with_queue_keeps_the_remainder_on_error() -> None:
    async def scenario() -> None:
        agent = _StubAgent(fail_on="second")
        queue = PromptQueue()
        queue.add("second")
        queue.add("third")
        responses: list[str] = []

        with pytest.raises(RuntimeError, match="turn failed"):
            await run_turns_with_queue(agent, "first", queue, responses.append)

        assert agent.prompts == ["first", "second"]
        assert responses == ["answer:first"]
        assert [item.text for item in queue.snapshot()] == ["third"]

    asyncio.run(scenario())


class _Guard:
    def __init__(self, values: list[float]) -> None:
        self.values = values
        self.calls = 0

    def queue_quiescence_remaining(self) -> float:
        self.calls += 1
        return self.values.pop(0) if self.values else 0.0


class _TimedGuard:
    def __init__(self, seconds: float) -> None:
        self.deadline = time.monotonic() + seconds

    def queue_quiescence_remaining(self) -> float:
        return max(0.0, self.deadline - time.monotonic())


def test_quiescence_wait_loops_until_quiet_and_skips_empty_queues() -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("queued")
        guard = _Guard([0.001, 0.0])
        started = time.monotonic()
        await wait_for_queue_quiescence(guard, queue, cap=1.0, slice=0.001)
        assert guard.calls >= 2
        assert time.monotonic() >= started

        empty = PromptQueue()
        calls = _Guard([1.0])
        await wait_for_queue_quiescence(calls, empty)
        assert calls.calls == 0

    asyncio.run(scenario())


def test_quiescence_wait_is_capped() -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("queued")
        guard = _Guard([1.0])
        await wait_for_queue_quiescence(guard, queue, cap=0.0)
        assert guard.calls == 1

    asyncio.run(scenario())


def test_classic_loop_injects_after_tool_results(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("steer now")
        provider = _TwoStepProvider()
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )
        try:
            answer = await agent.run("first")
        finally:
            agent.close()

        assert answer == "done"
        assert len(provider.calls) == 2
        roles = [role for role, _ in provider.calls[1]]
        assert roles == ["system", "user", "assistant", "tool", "user"]
        assert provider.calls[1][-1][1] == "steer now"
        assert queue.count() == 0

    asyncio.run(scenario())


def test_one_prompt_is_injected_per_boundary(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("steer one")
        queue.add("steer two")
        provider = _ThreeStepProvider()
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )
        try:
            answer = await agent.run("first")
        finally:
            agent.close()

        assert answer == "done"
        assert len(provider.calls) == 3
        second = provider.calls[1]
        third = provider.calls[2]
        assert ("user", "steer one") in second
        assert ("user", "steer two") not in second
        assert ("user", "steer one") in third
        assert ("user", "steer two") in third
        assert third.index(("user", "steer one")) < third.index(
            ("user", "steer two")
        )
        assert queue.count() == 0

    asyncio.run(scenario())


def test_prompt_added_mid_stream_waits_for_the_boundary(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        provider = _StreamingProvider(queue)
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )

        async def noop(_event: dict) -> None:
            return None

        agent.set_event_handler(noop)
        try:
            answer = await agent.run("first")
        finally:
            agent.close()

        assert answer == "done"
        # The queue was filled while the first completion was streaming; the
        # user message must not appear until the next request.
        assert provider.messages_after_add == 2
        assert provider.calls == 2
        assert queue.count() == 0

    asyncio.run(scenario())


def test_quiescence_at_a_boundary_delays_the_injection(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        provider = _QueueingProvider(queue)
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )
        agent.input_guard = _TimedGuard(0.04)
        try:
            started = time.monotonic()
            answer = await agent.run("first")
            elapsed = time.monotonic() - started
        finally:
            agent.close()

        assert answer == "done"
        assert elapsed >= 0.03
        assert provider.calls[1][-1] == ("user", "queued")

    asyncio.run(scenario())


class _QueueingProvider:
    reasoning_effort = None
    _session_id = None

    def __init__(self, queue: PromptQueue) -> None:
        self.queue = queue
        self.calls: list[list[tuple[str, str | None]]] = []

    async def chat(self, messages, tools):
        self.calls.append([(message.role, message.content) for message in messages])
        if len(self.calls) == 1:
            self.queue.add("queued")
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="call_1", name="unknown_tool", arguments={})
                ]
            )
        return LLMResponse(content="done")


def test_classic_loop_leaves_queue_on_text_only_answer(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("after")
        provider = _TextProvider()
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )
        try:
            answer = await agent.run("first")
        finally:
            agent.close()

        assert answer == "answer"
        assert provider.calls == 1
        assert [item.text for item in queue.snapshot()] == ["after"]

    asyncio.run(scenario())


def test_remote_turn_never_consumes_the_local_queue(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("local only")
        provider = _TextProvider()
        agent = AgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
            console=_console(),
            prompt_queue=queue,
        )
        try:
            answer = await agent.run_remote_turn("remote")
        finally:
            agent.close()

        assert answer == "answer"
        assert [item.text for item in queue.snapshot()] == ["local only"]

    asyncio.run(scenario())


def test_enhanced_loop_injects_after_tool_results(tmp_path) -> None:
    async def scenario() -> None:
        queue = PromptQueue()
        queue.add("steer now")
        provider = _TwoStepProvider()
        agent = EnhancedAgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            enable_audit=False,
            enable_heartbeat=False,
            auto_route_model=False,
            interactive=True,
            sessions_dir=tmp_path / "sessions",
            console=_console(),
            prompt_queue=queue,
        )
        try:
            answer = await agent.run("first")
            path = agent.session_store.path_for(agent.session_key)
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()[1:]
            ]
        finally:
            agent.close()

        assert answer == "done"
        assert len(provider.calls) == 2
        roles = [role for role, _ in provider.calls[1]]
        assert roles == ["system", "user", "assistant", "tool", "user"]
        assert provider.calls[1][-1][1] == "steer now"
        assert queue.count() == 0
        user_texts = [
            record.get("content")
            for record in records
            if record.get("role") == "user"
        ]
        assert user_texts.count("steer now") == 1

    asyncio.run(scenario())

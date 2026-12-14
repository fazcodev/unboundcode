"""Agent events: tool descriptions, provider streaming, and remote approvals."""

from __future__ import annotations

import asyncio
from io import StringIO
from types import SimpleNamespace

import litellm
from rich.console import Console

from unboundcode.agent.events import AgentEvents, describe_tool_call
from unboundcode.agent.loop import AgentLoop
from unboundcode.agent.terminal_events import TerminalEventRenderer, thinking_frame
from unboundcode.providers.llm import LLMResponse, Message, Provider, ToolCall


class _Provider:
    reasoning_effort = None
    _session_id = None


class _EventHarness(AgentEvents):
    """Just enough of a loop to exercise the completion helper."""

    def __init__(self, provider):
        self.provider = provider
        self.messages: list = []
        self.init_events()


class _InterruptedProvider:
    """Streams reasoning, then fails before sending a final response."""

    reasoning_effort = None

    async def stream_chat_events(self, messages, tools):
        yield {"type": "reasoning_delta", "text": "partial thought"}
        raise RuntimeError("stream dropped")

    async def chat(self, messages, tools):
        return LLMResponse(
            reasoning="complete thought", content="complete answer"
        )


def test_bash_description_shows_the_command() -> None:
    display = describe_tool_call("bash_execute", {"command": "npm test"})
    assert display["title"] == "Run command"
    assert display["code"] == "npm test"
    assert display["kind"] == "command"


def test_file_description_uses_the_path() -> None:
    display = describe_tool_call("file_edit", {"path": "src/app.py"})
    assert display["kind"] == "file"
    assert display["code"] == "src/app.py"


def test_file_edit_description_includes_a_line_diff() -> None:
    display = describe_tool_call(
        "file_edit",
        {
            "path": "src/app.py",
            "old_content": "def greet():\n    return 'hi'\n",
            "new_content": "def greet():\n    return 'hello'\n",
        },
    )
    rows = display["diff"]
    assert {"op": "-", "text": "    return 'hi'"} in rows
    assert {"op": "+", "text": "    return 'hello'"} in rows
    assert any(row["op"] == " " and row["text"] == "def greet():" for row in rows)
    assert display["diff_added"] == 1
    assert display["diff_removed"] == 1


def test_file_write_description_previews_added_lines() -> None:
    display = describe_tool_call(
        "file_write", {"path": "src/new.py", "content": "one\ntwo\n"}
    )
    assert display["diff"] == [
        {"op": "+", "text": "one"},
        {"op": "+", "text": "two"},
    ]
    assert display["diff_added"] == 2
    assert display["diff_removed"] == 0


def test_long_file_preview_shows_one_hundred_lines() -> None:
    content = "\n".join(f"line {index}" for index in range(100))
    display = describe_tool_call("file_write", {"path": "big.txt", "content": content})
    rows = display["diff"]
    assert len(rows) == 100
    assert all("more lines" not in row["text"] for row in rows)
    assert display["diff_added"] == 100


def test_long_file_preview_is_bounded_with_the_remainder_counted() -> None:
    content = "\n".join(f"line {index}" for index in range(200))
    display = describe_tool_call("file_write", {"path": "big.txt", "content": content})
    rows = display["diff"]
    assert len(rows) == 100
    assert rows[92] == {"op": "…", "text": "101 more lines"}
    assert rows[93]["text"] == "line 193"
    assert display["diff_added"] == 200


def test_diff_keeps_content_lines_that_start_with_markers() -> None:
    display = describe_tool_call(
        "file_edit",
        {
            "path": "notes.txt",
            "old_content": "-- old comment",
            "new_content": "++ new comment",
        },
    )
    assert {"op": "-", "text": "-- old comment"} in display["diff"]
    assert {"op": "+", "text": "++ new comment"} in display["diff"]


def test_terminal_renderer_prints_the_edit_diff() -> None:
    async def scenario() -> str:
        console, stream = _capture_console()
        renderer = TerminalEventRenderer(console)
        await renderer(
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "file_edit",
                "display": describe_tool_call(
                    "file_edit",
                    {
                        "path": "src/app.py",
                        "old_content": "return 1",
                        "new_content": "return 2",
                    },
                ),
            }
        )
        return stream.getvalue()

    output = asyncio.run(scenario())
    assert "- return 1" in output
    assert "+ return 2" in output
    assert "file_edit" in output


def test_stream_accumulates_reasoning_and_tool_arguments(monkeypatch) -> None:
    async def fake_acompletion(**kwargs):
        async def chunks():
            yield SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason=None,
                        delta=SimpleNamespace(
                            reasoning_content="Look ", content=None,
                            tool_calls=None, thinking_blocks=None,
                        ),
                    )
                ],
            )
            yield SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content="Running ",
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id="call_1",
                                    function=SimpleNamespace(
                                        name="bash_execute",
                                        arguments='{"command":',
                                    ),
                                )
                            ],
                            thinking_blocks=None,
                        ),
                    )
                ],
            )
            yield SimpleNamespace(
                usage=None,
                choices=[
                    SimpleNamespace(
                        finish_reason="tool_calls",
                        delta=SimpleNamespace(
                            reasoning_content=None,
                            content=None,
                            tool_calls=[
                                SimpleNamespace(
                                    index=0,
                                    id=None,
                                    function=SimpleNamespace(
                                        name=None, arguments=' "npm test"}'
                                    ),
                                )
                            ],
                            thinking_blocks=None,
                        ),
                    )
                ],
            )

        return chunks()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    async def scenario():
        provider = Provider("gemini")
        events = [event async for event in provider.stream_chat_events([], None)]
        assert [event["type"] for event in events] == [
            "reasoning_delta",
            "content_delta",
            "done",
        ]
        response = events[-1]["response"]
        assert response.reasoning == "Look "
        assert response.content == "Running "
        assert response.tool_calls[0].name == "bash_execute"
        assert response.tool_calls[0].arguments == {"command": "npm test"}

    asyncio.run(scenario())


def test_remote_approval_round_trip(tmp_path) -> None:
    async def scenario():
        agent = AgentLoop(
            provider=_Provider(),
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
        )
        queue: asyncio.Queue = asyncio.Queue()
        agent.set_event_handler(queue.put)
        waiter = asyncio.create_task(
            asyncio.to_thread(
                agent._bridge_approval,
                "bash_execute",
                {"command": "echo hi"},
                "manual approval required",
            )
        )
        event = await asyncio.wait_for(queue.get(), timeout=5)
        assert event["type"] == "approval_request"
        assert event["display"]["code"] == "echo hi"
        assert agent.resolve_approval(event["id"], True) is True
        assert await asyncio.wait_for(waiter, timeout=5) == "y"
        agent.close()

    asyncio.run(scenario())


def test_cancel_approvals_denies_and_notifies(tmp_path) -> None:
    async def scenario():
        agent = AgentLoop(
            provider=_Provider(),
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
        )
        queue: asyncio.Queue = asyncio.Queue()
        agent.set_event_handler(queue.put)
        waiter = asyncio.create_task(
            asyncio.to_thread(
                agent._bridge_approval,
                "bash_execute",
                {"command": "echo hi"},
                "manual approval required",
            )
        )
        request = await asyncio.wait_for(queue.get(), timeout=5)
        assert request["type"] == "approval_request"

        agent.cancel_approvals()

        assert await asyncio.wait_for(waiter, timeout=5) == "n"
        result = await asyncio.wait_for(queue.get(), timeout=5)
        assert result["type"] == "approval_result"
        assert result["id"] == request["id"]
        assert result["approved"] is False
        assert result["cancelled"] is True
        assert agent.resolve_approval(request["id"], True) is False
        agent.close()

    asyncio.run(scenario())


def test_interrupted_turn_gets_results_for_unanswered_calls(tmp_path) -> None:
    agent = AgentLoop(
        provider=_Provider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
    )
    agent.messages = [
        Message(role="user", content="run it"),
        Message(
            role="assistant",
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "bash_execute", "arguments": "{}"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "file_read", "arguments": "{}"},
                },
            ],
        ),
        Message(
            role="tool",
            content="ok",
            tool_call_id="call_1",
            name="bash_execute",
        ),
    ]

    assert agent.repair_interrupted_turn() == 1
    repaired = agent.messages[-1]
    assert repaired.role == "tool"
    assert repaired.tool_call_id == "call_2"
    assert "cancelled" in (repaired.content or "")
    # Running it again must not duplicate the synthetic result.
    assert agent.repair_interrupted_turn() == 0
    agent.close()


def test_stream_failure_replays_the_full_response() -> None:
    async def scenario():
        harness = _EventHarness(_InterruptedProvider())
        events: list[dict] = []

        async def collect(event: dict) -> None:
            events.append(event)

        harness.set_event_handler(collect)
        response = await harness._request_completion([], None)

        assert response.content == "complete answer"
        assert [event["type"] for event in events] == [
            "thinking_start",
            "thinking_delta",
            "stream_reset",
            "thinking_delta",
            "content_delta",
            "thinking_end",
        ]
        # The surface discarded the partial text, so the complete reasoning and
        # answer must be replayed instead of being suppressed as duplicates.
        assert events[1]["text"] == "partial thought"
        assert events[3]["text"] == "complete thought"
        assert events[4]["text"] == "complete answer"

    asyncio.run(scenario())


class _ScriptedProvider:
    """Streams reasoning plus one tool call, then answers."""

    reasoning_effort = None
    _session_id = None

    def __init__(self):
        self.turn = 0

    async def stream_chat_events(self, messages, tools):
        self.turn += 1
        if self.turn == 1:
            yield {"type": "reasoning_delta", "text": "Running the test suite."}
            yield {
                "type": "done",
                "response": LLMResponse(
                    reasoning="Running the test suite.",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="bash_execute",
                            arguments={"command": "pytest -q"},
                        )
                    ],
                ),
            }
        else:
            yield {"type": "done", "response": LLMResponse(content="All done.")}


def _capture_console() -> tuple[Console, StringIO]:
    stream = StringIO()
    return Console(file=stream, width=100, no_color=True), stream


def test_terminal_renderer_shows_thinking_and_the_command() -> None:
    async def scenario():
        console, stream = _capture_console()
        renderer = TerminalEventRenderer(console)
        await renderer({"type": "thinking_start"})
        await renderer(
            {"type": "thinking_delta", "text": "Checking the failing test."}
        )
        await renderer({"type": "thinking_end"})
        await renderer(
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "bash_execute",
                "display": describe_tool_call(
                    "bash_execute", {"command": "npm test"}
                ),
            }
        )
        return stream.getvalue()

    output = asyncio.run(scenario())
    assert "Thinking" in output
    assert "Checking the failing test." in output
    assert "Run command" in output
    assert "npm test" in output


def test_thinking_frame_types_each_word_then_repeats() -> None:
    def word(tick: int) -> str:
        return thinking_frame(tick).split(" ", 1)[1]

    assert word(0) == "t"
    assert word(1) == "th"
    assert word(len("thinking") - 1) == "thinking"
    # A phase lasts as long as the longest word plus its hold.
    span = len("reasoning") + 4
    assert word(span) == "r"
    assert word(span + 1) == "re"
    assert word(span + 8) == "reasoning"
    assert word(2 * span) == "t"


def test_reasoning_sink_gets_the_tail_and_expands_the_full_text() -> None:
    async def scenario() -> tuple[list[str], str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        previews: list[str] = []
        renderer = TerminalEventRenderer(console, status=lambda _text: None)
        renderer.set_reasoning_sink(previews.append)
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "alpha "})
        renderer.expand_reasoning()
        await renderer({"type": "thinking_delta", "text": "beta"})
        await renderer({"type": "thinking_end"})
        return previews, stream.getvalue()

    previews, output = asyncio.run(scenario())
    assert previews[0] == ""
    assert "alpha " in previews
    assert previews[-1] == ""
    # Clicking printed the part that existed then; the end printed the rest
    # once, so no reasoning text is duplicated.
    assert output.count("alpha ") == 1
    assert output.count("beta") == 1


def test_reasoning_without_expansion_is_printed_once_at_the_end() -> None:
    async def scenario() -> str:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        renderer = TerminalEventRenderer(console, status=lambda _text: None)
        renderer.set_reasoning_sink(lambda _text: None)
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "full thought"})
        await renderer({"type": "thinking_end"})
        return stream.getvalue()

    output = asyncio.run(scenario())
    assert output.count("full thought") == 1
    assert "Thinking (full)" in output


def test_renderer_animates_the_label_through_the_status_sink() -> None:
    async def scenario() -> tuple[list[str], str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        await renderer({"type": "thinking_start"})
        assert frames == []  # no reasoning text yet, so no thinking label
        await renderer({"type": "thinking_delta", "text": "Weighing options."})
        await asyncio.sleep(0.12)
        await renderer({"type": "thinking_end"})
        return frames, stream.getvalue()

    frames, output = asyncio.run(scenario())
    # The last write clears the row, and the static words are not printed when
    # the animation is running.
    assert frames and frames[-1] == ""
    assert frames[0].endswith("t")
    assert any(frame.endswith("th") for frame in frames)
    assert "Thinking" not in output
    assert "Weighing options." in output


def test_turn_reasoning_accumulates_in_one_box_across_completions() -> None:
    async def scenario() -> tuple[list[str], str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        previews: list[str] = []
        renderer = TerminalEventRenderer(console, status=lambda _text: None)
        renderer.set_reasoning_sink(previews.append)
        renderer.begin_turn()
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "First thought. "})
        await renderer({"type": "thinking_end"})
        await renderer({"type": "tool_result", "id": "call_1", "success": True})
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "Second thought."})
        await renderer({"type": "thinking_end"})
        before_end = previews[-1]
        await renderer.end_turn()
        return [before_end], stream.getvalue()

    previews, output = asyncio.run(scenario())
    # The live box keeps growing across tool calls instead of restarting, and
    # nothing is printed into scrollback as a second box mid-turn.
    assert "First thought." in previews[0]
    assert "Second thought." in previews[0]
    assert output.count("First thought.") == 0
    assert "Thinking (full)" not in output


def test_turn_shows_only_working_when_the_model_does_not_reason() -> None:
    async def scenario() -> tuple[list[str], str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        renderer.begin_turn()
        await renderer({"type": "thinking_start"})
        await asyncio.sleep(0.12)
        # A plain answer with no reasoning text at all.
        await renderer({"type": "thinking_end"})
        await renderer({"type": "tool_result", "id": "call_1", "success": True})
        await asyncio.sleep(0.12)
        await renderer.end_turn()
        return frames, stream.getvalue()

    frames, output = asyncio.run(scenario())
    shown = [frame for frame in frames if frame]
    # "working" owns the row; the thinking typewriter must not appear just
    # because the provider opened (empty) thinking blocks.
    assert shown
    assert all("working" in frame for frame in shown)
    assert not any("thinking" in frame or "reasoning" in frame for frame in shown)
    assert "Thinking" not in output
    assert frames[-1] == ""


def test_no_thinking_line_is_printed_without_reasoning() -> None:
    async def scenario() -> str:
        console, stream = _capture_console()
        renderer = TerminalEventRenderer(console)
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_end"})
        return stream.getvalue()

    output = asyncio.run(scenario())
    assert "Thinking" not in output


def test_turn_status_keeps_spinning_until_the_turn_ends() -> None:
    async def scenario() -> tuple[list[str], bool]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        renderer.begin_turn()
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "Plan."})
        await renderer({"type": "thinking_end"})
        await asyncio.sleep(0.12)
        running = renderer._animation is not None
        await renderer(
            {"type": "tool_result", "id": "call_1", "success": True}
        )
        await renderer.end_turn()
        return frames, running

    frames, running = asyncio.run(scenario())
    # Reasoning ended, but the answer is still streaming: the spinner stays.
    assert running
    assert any("working" in frame for frame in frames)
    # Only end_turn clears the row above the queue box.
    assert frames[-1] == ""


def test_renderer_keeps_animating_while_a_tool_runs() -> None:
    async def scenario() -> list[str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        await renderer(
            {
                "type": "tool_call",
                "id": "call_1",
                "name": "bash_execute",
                "display": describe_tool_call(
                    "bash_execute", {"command": "npm test"}
                ),
            }
        )
        await asyncio.sleep(0.12)
        await renderer(
            {"type": "tool_result", "id": "call_1", "success": True}
        )
        return frames

    frames = asyncio.run(scenario())
    # The command can take minutes; the status row must show it running.
    assert any("Run command: npm test" in frame for frame in frames)
    assert frames[-1] == ""


def test_renderer_names_the_compaction_phase_in_the_status_row() -> None:
    async def scenario() -> list[str]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        await renderer({"type": "compaction_start", "trigger": "manual"})
        await asyncio.sleep(0.12)
        await renderer({"type": "compaction_end", "trigger": "manual"})
        return frames

    frames = asyncio.run(scenario())
    assert any("compacting context" in frame for frame in frames)
    assert frames[-1] == ""


def test_compaction_keeps_the_turn_spinner_after_it_finishes() -> None:
    async def scenario() -> tuple[list[str], bool]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        frames: list[str] = []
        renderer = TerminalEventRenderer(console, status=frames.append)
        renderer.begin_turn()
        await renderer({"type": "compaction_start", "trigger": "auto"})
        await asyncio.sleep(0.12)
        await renderer({"type": "compaction_end", "trigger": "auto"})
        await asyncio.sleep(0.12)
        running = renderer._animation is not None
        await renderer.end_turn()
        return frames, running

    frames, running = asyncio.run(scenario())
    compacting = [index for index, frame in enumerate(frames) if "compacting" in frame]
    working = [index for index, frame in enumerate(frames) if "working" in frame]
    # The compaction owns the row while it runs, then the turn gets it back.
    assert compacting and working and compacting[0] < working[-1]
    assert running
    assert frames[-1] == ""


def test_terminal_session_shows_thinking_and_tool_cards(
    tmp_path, monkeypatch
) -> None:
    async def scenario():
        console, stream = _capture_console()
        # The interactive terminal answers the permission panel itself; say no
        # so the scripted command is never executed.
        monkeypatch.setattr("unboundcode.agent.loop.console", console)
        monkeypatch.setattr(
            "unboundcode.agent.loop.Prompt.ask", lambda *args, **kwargs: "n"
        )
        agent = AgentLoop(
            provider=_ScriptedProvider(),
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            interactive=True,
        )
        agent.set_event_handler(TerminalEventRenderer(console))
        try:
            answer = await agent.run("run the tests")
        finally:
            agent.close()
        assert answer == "All done."
        return stream.getvalue()

    output = asyncio.run(scenario())
    assert "Thinking" in output
    assert "Running the test suite." in output
    assert "pytest -q" in output
    assert "Permission Request" in output


def test_terminal_permission_panel_shows_the_command(tmp_path, monkeypatch) -> None:
    agent = AgentLoop(
        provider=_Provider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
    )
    console, stream = _capture_console()
    agent.console = console
    monkeypatch.setattr(
        "unboundcode.agent.loop.Prompt.ask", lambda *args, **kwargs: "n"
    )

    answer = agent._prompt_permission(
        "bash_execute", {"command": "rm -rf build"}, "manual approval required"
    )

    output = stream.getvalue()
    assert answer == "n"
    assert "Permission Request" in output
    assert "rm -rf build" in output
    assert "manual approval required" in output
    agent.close()


def test_permission_prompt_suspends_and_resumes_the_queue(tmp_path, monkeypatch) -> None:
    agent = AgentLoop(
        provider=_Provider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
    )
    calls: list[str] = []

    class Guard:
        def suspend(self) -> None:
            calls.append("suspend")

        def resume(self) -> None:
            calls.append("resume")

        def queue_quiescence_remaining(self) -> float:
            return 0.0

    agent.console = _capture_console()[0]
    agent.input_guard = Guard()
    monkeypatch.setattr(
        "unboundcode.agent.loop.Prompt.ask", lambda *args, **kwargs: "n"
    )

    assert agent._prompt_permission("bash_execute", {"command": "ls"}, "ask") == "n"
    assert calls == ["suspend", "resume"]
    agent.close()


def test_openai_stream_requests_usage() -> None:
    provider = Provider("openai")
    kwargs = provider._request_kwargs([], None, 0.7, stream=True)
    assert kwargs["stream_options"] == {"include_usage": True}

    gemini = Provider("gemini")
    gemini_kwargs = gemini._request_kwargs([], None, 0.7, stream=True)
    assert "stream_options" not in gemini_kwargs


def test_openrouter_model_id_gets_the_provider_prefix() -> None:
    from unboundcode.config import ProviderConfig

    provider = Provider("openrouter")
    # The picker shows ids without the prefix, so a saved pick arrives bare.
    provider.config = ProviderConfig(model="meta/muse-ember-1.1:free")
    assert provider._get_model_name() == "openrouter/meta/muse-ember-1.1:free"

    # An id that already carries the prefix is left untouched.
    provider.config = ProviderConfig(model="openrouter/meta/muse-ember-1.1:free")
    assert provider._get_model_name() == "openrouter/meta/muse-ember-1.1:free"

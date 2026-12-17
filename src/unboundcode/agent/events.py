"""Agent event stream shared by the terminal and dashboard surfaces.

An agent loop can publish what it is doing while a turn is in flight:

* ``thinking_start`` / ``thinking_delta`` / ``thinking_end`` for reasoning text
* ``content_delta`` for the answer as it streams
* ``tool_call`` / ``tool_result`` for every tool execution
* ``approval_request`` / ``approval_result`` for ASK-level permissions

Events are plain dictionaries so they can be forwarded to a WebSocket without
translation. A loop without an event handler keeps its original behavior.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import difflib
import json
import uuid
from typing import Any, Awaitable, Callable

from unboundcode.providers.llm import Message

EventHandler = Callable[[dict[str, Any]], Awaitable[None]]


class EmptyModelResponseError(RuntimeError):
    """The provider returned no content and no tool calls, twice in a row."""


_MAX_DETAIL = 240
_MAX_OUTPUT = 8_000

# File cards preview the change, not a whole file. Show up to 100 rows, then
# a count of what was skipped, then the tail for context. Cap each line so
# minified sources cannot flood the panel.
_DIFF_VISIBLE_LINES = 100
_DIFF_CONTEXT_LINES = 3
_DIFF_ALIGN_LIMIT = 600
_DIFF_LINE_CHARS = 240


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _preview(value: Any, limit: int = _MAX_DETAIL) -> str:
    """A one-line, bounded rendering of an arbitrary argument value."""

    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        return text[: limit - 1] + "…"
    return text


def _diff_cell(text: str) -> str:
    """One preview line, with tabs expanded and an overlong line clipped."""

    text = text.replace("\t", "    ")
    if len(text) > _DIFF_LINE_CHARS:
        return text[: _DIFF_LINE_CHARS - 1] + "…"
    return text


def _diff_row(op: str, text: str) -> dict[str, str]:
    return {"op": op, "text": _diff_cell(text)}


def _hidden_row(hidden: int) -> dict[str, str]:
    noun = "line" if hidden == 1 else "lines"
    return {"op": "…", "text": f"{hidden} more {noun}"}


def _bounded_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep a diff useful at a glance: the start, a count, and the tail."""

    if len(rows) <= _DIFF_VISIBLE_LINES:
        return rows
    head = rows[: _DIFF_VISIBLE_LINES - 8]
    tail = rows[-7:]
    return [*head, _hidden_row(len(rows) - len(head) - len(tail)), *tail]


def _one_sided_preview(
    lines: list[str], op: str, budget: int = _DIFF_VISIBLE_LINES
) -> list[dict[str, str]]:
    """Preview a block that is entirely added or entirely removed."""

    if len(lines) <= budget:
        return [_diff_row(op, line) for line in lines]
    head = lines[: budget - 8]
    tail = lines[-7:]
    rows = [_diff_row(op, line) for line in head]
    rows.append(_hidden_row(len(lines) - len(head) - len(tail)))
    rows.extend(_diff_row(op, line) for line in tail)
    return rows


def _edit_preview(old: str, new: str) -> tuple[list[dict[str, str]], int, int]:
    """Line rows for an edit, plus how many lines it adds and removes."""

    old_lines = old.splitlines()
    new_lines = new.splitlines()
    if old_lines == new_lines:
        return [], 0, 0
    if len(old_lines) + len(new_lines) > _DIFF_ALIGN_LIMIT:
        # A very large replacement: show both blocks rather than paying for an
        # alignment nobody can read on a terminal screen.
        half = _DIFF_VISIBLE_LINES // 2
        return (
            [
                *_one_sided_preview(old_lines, "-", half),
                *_one_sided_preview(new_lines, "+", half),
            ],
            len(new_lines),
            len(old_lines),
        )
    rows: list[dict[str, str]] = []
    added = removed = 0
    header_lines = 2  # unified_diff starts with the from/to file headers
    for line in difflib.unified_diff(
        old_lines, new_lines, n=_DIFF_CONTEXT_LINES, lineterm=""
    ):
        if header_lines:
            header_lines -= 1
            continue
        if line.startswith("@@"):
            # A second hunk means lines were skipped between the changes.
            if rows:
                rows.append({"op": "…", "text": ""})
            continue
        op = line[:1]
        if op not in ("+", "-", " "):
            continue
        rows.append(_diff_row(op, line[1:]))
        if op == "+":
            added += 1
        elif op == "-":
            removed += 1
    return _bounded_rows(rows), added, removed


def _write_preview(content: str) -> tuple[list[dict[str, str]], int]:
    lines = content.splitlines()
    return _one_sided_preview(lines, "+"), len(lines)


def describe_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    """Return a display-friendly description of one tool call.

    The dashboard and the terminal use the same shape, so a command always
    renders as a command instead of a raw argument dictionary.
    """

    args = arguments if isinstance(arguments, dict) else {}
    label = name.replace("_", " ").strip().title() or "Tool"
    display: dict[str, Any] = {
        "tool": name,
        "title": label,
        "detail": "",
        "code": "",
        "language": "",
        "kind": "tool",
    }

    if name == "bash_execute":
        command = _text(args.get("command"))
        detail = _text(args.get("working_directory")) or "project directory"
        requested_env = args.get("env")
        if isinstance(requested_env, list) and requested_env:
            try:
                from unboundcode.provider_env import provider_env_vars

                provider_names = provider_env_vars()
            except Exception:  # noqa: BLE001 - display must still work
                provider_names = frozenset()
            labels = []
            for raw_name in requested_env:
                env_name = str(raw_name)
                if env_name in provider_names:
                    labels.append(f"{env_name} (AI provider key)")
                else:
                    labels.append(env_name)
            detail += "\nEnv access requested: " + ", ".join(labels)
        display.update(
            title="Run command",
            detail=detail,
            code=command,
            language="bash",
            kind="command",
        )
    elif name in ("file_read", "file_stat"):
        path = _text(args.get("path"))
        display.update(
            title="Read file" if name == "file_read" else "Inspect file",
            detail=path,
            code=path,
            language="path",
            kind="file",
        )
    elif name == "file_write":
        path = _text(args.get("path"))
        rows, added = _write_preview(_text(args.get("content")))
        display.update(
            title="Write file", detail=path, code=path, language="path", kind="file"
        )
        display["diff"] = rows
        display["diff_added"] = added
        display["diff_removed"] = 0
    elif name == "file_edit":
        path = _text(args.get("path"))
        rows, added, removed = _edit_preview(
            _text(args.get("old_content")), _text(args.get("new_content"))
        )
        display.update(
            title="Edit file", detail=path, code=path, language="path", kind="file"
        )
        display["diff"] = rows
        display["diff_added"] = added
        display["diff_removed"] = removed
    elif name == "file_delete":
        path = _text(args.get("path")) or _text(args.get("source"))
        display.update(
            title="Delete file",
            detail=f"{path} (moved to trash; items older than 30 days are purged)"
            if path
            else "moved to trash; items older than 30 days are purged",
            code=path,
            language="path",
            kind="file",
        )
    elif name == "file_glob":
        pattern = _text(args.get("pattern"))
        display.update(
            title="Find files", detail=pattern, code=pattern, language="glob", kind="search"
        )
    elif name == "file_grep":
        pattern = _text(args.get("pattern"))
        display.update(
            title="Search code", detail=pattern, code=pattern, language="text", kind="search"
        )
    elif name == "directory_list":
        path = _text(args.get("path")) or "."
        display.update(
            title="List directory", detail=path, code=path, language="path", kind="file"
        )
    elif name == "batch_read":
        calls = args.get("calls")
        count = len(calls) if isinstance(calls, list) else 0
        display.update(
            title="Read several files", detail=f"{count} operation(s)", kind="file"
        )
    elif name == "web_search":
        query = _text(args.get("query"))
        display.update(
            title="Search the web", detail=query, code=query, language="text", kind="web"
        )
    elif name == "web_fetch":
        url = _text(args.get("url"))
        display.update(
            title="Fetch URL", detail=url, code=url, language="url", kind="web"
        )
    elif name == "git":
        action = _text(args.get("action")) or "status"
        display.update(title=f"Git {action}", detail=_preview(args), kind="git")
    elif name.startswith("memory_"):
        subject = _text(args.get("subject")) or _text(args.get("query"))
        display.update(title=label, detail=subject or _preview(args), kind="memory")
    elif name == "browser_tool":
        action = _text(args.get("action")) or "open"
        display.update(
            title=f"Browser {action}",
            detail=_text(args.get("url")) or _preview(args),
            kind="browser",
        )
    elif name == "subagent":
        display.update(
            title="Spawn subagent",
            detail=_text(args.get("description")) or _text(args.get("task")),
            kind="agent",
        )
    elif name in ("process_status", "process_stop"):
        display.update(title=label, detail=_text(args.get("process_id")), kind="process")
    elif name.startswith("checkpoint_"):
        display.update(title=label, detail=_preview(args), kind="checkpoint")
    else:
        display["detail"] = _preview(args)

    if not display["detail"] and display["code"]:
        display["detail"] = display["code"]
    try:
        from unboundcode.display_safety import escape_display

        for key in ("title", "detail", "code"):
            if isinstance(display.get(key), str):
                display[key] = escape_display(display[key])
        rows = display.get("diff")
        if isinstance(rows, list):
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("text"), str):
                    row["text"] = escape_display(row["text"])
    except Exception:  # noqa: BLE001 - never break the approval panel
        pass
    return display


class AgentEvents:
    """Event emission and remote approval support for an agent loop.

    Mixed into both ``AgentLoop`` and ``EnhancedAgentLoop``. The mixin only
    relies on attributes both loops already own: ``provider``, ``messages``,
    ``permission_gate``, ``approval_context``, ``conversation_id`` and
    ``interactive``.
    """

    _event_handler: EventHandler | None = None
    _approval_loop: asyncio.AbstractEventLoop | None = None
    _pending_approvals: dict[str, concurrent.futures.Future[str]]
    _approval_tasks: set[asyncio.Task[Any]]
    _approval_generation: int = 0
    approval_timeout: float = 180.0

    def init_events(self) -> None:
        self._event_handler = None
        self._approval_loop = None
        self._pending_approvals = {}
        self._approval_tasks = set()
        self._approval_generation = 0
        self.approval_timeout = 180.0

    @property
    def has_event_handler(self) -> bool:
        return self._event_handler is not None

    def set_event_handler(self, handler: EventHandler | None) -> None:
        """Attach (or detach) a listener for this loop's events."""

        self._event_handler = handler
        self._approval_loop = None
        if handler is not None:
            try:
                self._approval_loop = asyncio.get_running_loop()
            except RuntimeError:
                # A handler installed outside a loop can still receive events;
                # remote approvals will be denied until a loop is available.
                self._approval_loop = None

    async def _emit(self, event_type: str, **data: Any) -> None:
        handler = self._event_handler
        if handler is None:
            return
        try:
            await handler({"type": event_type, **data})
        except Exception:  # noqa: BLE001 - a broken listener never breaks a turn
            pass

    # ── Remote approvals ─────────────────────────────────────────────────────

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        """Resolve a pending remote approval from the UI thread."""

        future = self._pending_approvals.pop(approval_id, None)
        if future is None or future.done():
            return False
        future.set_result("y" if approved else "n")
        self._emit_soon("approval_result", id=approval_id, approved=approved)
        return True

    def repair_interrupted_turn(self) -> int:
        """Close tool calls that a cancelled turn never answered.

        Providers reject an assistant message with tool calls when the
        following tool message is missing, so a resumed conversation needs an
        error result for every call that did not finish. Returns the number of
        synthetic results appended.
        """

        from unboundcode.providers.llm import Message

        answered = {
            message.tool_call_id
            for message in self.messages
            if message.role == "tool" and message.tool_call_id
        }
        repaired = 0
        for message in list(self.messages):
            if message.role != "assistant" or not message.tool_calls:
                continue
            for call in message.tool_calls:
                if isinstance(call, dict):
                    call_id = _text(call.get("id"))
                    function = call.get("function")
                    name = (
                        _text(function.get("name"))
                        if isinstance(function, dict)
                        else ""
                    )
                else:
                    call_id = _text(getattr(call, "id", None))
                    name = _text(getattr(call, "name", None))
                if not call_id or call_id in answered:
                    continue
                content = "Error: the turn was cancelled before this tool finished."
                repaired_message = Message(
                    role="tool",
                    content=content,
                    tool_call_id=call_id,
                    name=name or None,
                )
                self.messages.append(repaired_message)
                persist = getattr(self, "_persist_message", None)
                if callable(persist):
                    try:
                        repaired_message.seq = persist(
                            "tool", content, tool_call_id=call_id, name=name or None
                        )
                    except Exception:  # noqa: BLE001 - repair must not break a turn
                        pass
                answered.add(call_id)
                repaired += 1
        return repaired

    def cancel_approvals(self) -> None:
        """Deny every pending prompt so a cancelled turn cannot hang."""

        # Bumping the generation also denies a prompt that was scheduled just
        # before the cancellation but has not reached the loop yet.
        self._approval_generation += 1
        for approval_id, future in list(self._pending_approvals.items()):
            if not future.done():
                future.set_result("n")
            self._pending_approvals.pop(approval_id, None)
            # Resolve the card on the surface that was already shown it.
            self._emit_soon(
                "approval_result", id=approval_id, approved=False, cancelled=True
            )

    def _emit_soon(self, event_type: str, **data: Any) -> None:
        loop = self._approval_loop
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.ensure_future(self._emit(event_type, **data))
            )
        except RuntimeError:
            pass

    def _bridge_approval(
        self, tool_name: str, arguments: dict[str, Any], reason: str
    ) -> str:
        """Blocking prompter used by the permission gate's worker thread."""

        loop = self._approval_loop
        if loop is None or loop.is_closed():
            return "n"
        approval_id = uuid.uuid4().hex
        future: concurrent.futures.Future[str] = concurrent.futures.Future()
        generation = self._approval_generation
        try:
            loop.call_soon_threadsafe(
                self._start_approval,
                approval_id,
                future,
                tool_name,
                arguments,
                reason,
                generation,
            )
        except RuntimeError:
            return "n"
        try:
            return future.result(timeout=self.approval_timeout)
        except concurrent.futures.TimeoutError:
            self._pending_approvals.pop(approval_id, None)
            self._emit_soon(
                "approval_result", id=approval_id, approved=False, expired=True
            )
            return "n"

    def _start_approval(
        self,
        approval_id: str,
        future: concurrent.futures.Future[str],
        tool_name: str,
        arguments: dict[str, Any],
        reason: str,
        generation: int,
    ) -> None:
        if generation != self._approval_generation:
            # The turn was cancelled before this prompt reached the loop.
            if not future.done():
                future.set_result("n")
            return
        # Register before announcing so an instant response is never lost.
        self._pending_approvals[approval_id] = future
        task = asyncio.ensure_future(
            self._emit(
                "approval_request",
                id=approval_id,
                tool=tool_name,
                display=describe_tool_call(tool_name, arguments),
                arguments=arguments,
                reason=reason,
            )
        )
        self._approval_tasks.add(task)
        task.add_done_callback(self._approval_tasks.discard)

    async def _authorize_with_approval(self, tool: Any, call: Any) -> Any:
        """Run the permission gate, routing ASK decisions to the right surface."""

        from unboundcode.auth.gate import attachment_origin, attachment_prompter

        if attachment_origin():
            return await asyncio.to_thread(
                self.permission_gate.authorize,
                tool,
                call.arguments,
                self.approval_context,
                prompter=attachment_prompter(),
                session_id=self.conversation_id,
            )
        external_prompter = getattr(self, "external_prompter", None)
        if callable(external_prompter):
            # C2: daemon messaging tasks can route ASK to the paired chat.
            return await asyncio.to_thread(
                self.permission_gate.authorize,
                tool,
                call.arguments,
                self.approval_context,
                prompter=external_prompter,
                session_id=self.conversation_id,
            )
        if self._event_handler is not None and not getattr(self, "interactive", False):
            # The gate is synchronous, so authorize off the loop and let the
            # prompter wait for an approval event from the UI.
            if self._approval_loop is None:
                self._approval_loop = asyncio.get_running_loop()
            return await asyncio.to_thread(
                self.permission_gate.authorize,
                tool,
                call.arguments,
                self.approval_context,
                prompter=self._bridge_approval,
                session_id=self.conversation_id,
            )
        return self.permission_gate.authorize(
            tool,
            call.arguments,
            self.approval_context,
            prompter=self._prompt_permission if self.interactive else None,
            session_id=self.conversation_id,
        )

    # ── Isolated workspace monitoring ───────────────────────────────────────

    async def _check_workspace_main_changes(self, *, force: bool = False) -> str | None:
        """Add a context-only notice when main moved while isolated.

        The notice is a synthetic user message with ``seq=None`` (like the
        stuck signal): it is never persisted, and compaction does not treat
        it as a real user request or pinned-rule source.
        """
        executor = getattr(self, "tool_executor", None)
        checker = getattr(executor, "workspace_main_update", None)
        if not callable(checker):
            return None
        try:
            notice = await checker(force=force)
        except Exception:  # noqa: BLE001 - monitoring never breaks a turn
            return None
        if not notice:
            return None
        self.messages.append(Message(role="user", content=notice))
        console = getattr(self, "console", None)
        if console is not None:
            console.print(
                "[dim]Main checkout changed since this workspace branched; "
                "update added to context.[/dim]"
            )
        return notice

    # ── Streaming completions ────────────────────────────────────────────────

    async def _request_completion(self, tool_definitions: list[Any], console: Any) -> Any:
        response = await self._request_completion_once(tool_definitions, console)
        # An empty reply (no content, no tool calls) is almost always a
        # provider quirk — a reasoning model that spent its whole budget
        # thinking, a safety-filter refusal, or a truncated stream — not a
        # real answer. Retry once with a nudge before giving up, and if it
        # is still empty, say so honestly instead of masking it as a
        # conversational "I'm not sure how to respond".
        if not self._is_empty_response(response):
            return response
        console.print(
            "[yellow]⚠ The model returned an empty reply; retrying once...[/yellow]"
        )
        self.messages.append(
            Message(
                role="user",
                content=(
                    "Your previous reply was empty. Please respond now: give "
                    "the answer, or make the tool call(s) needed to proceed."
                ),
            )
        )
        response = await self._request_completion_once(tool_definitions, console)
        if self._is_empty_response(response):
            raise EmptyModelResponseError(
                "The model returned an empty reply twice (no content and no "
                "tool calls)."
            )
        return response

    @staticmethod
    def _is_empty_response(response: Any) -> bool:
        if response is None:
            return True
        if getattr(response, "tool_calls", None):
            return False
        content = getattr(response, "content", None)
        return not (isinstance(content, str) and content.strip())

    def _model_messages(self) -> list[Any]:
        """Model-facing copy with high-confidence vendor secrets redacted (H6)."""

        from unboundcode.redaction import redact_messages_for_model

        return redact_messages_for_model(self.messages)

    async def _request_completion_once(self, tool_definitions: list[Any], console: Any) -> Any:
        """Get one model response, streaming reasoning when a listener is set."""

        stream = getattr(self.provider, "stream_chat_events", None)
        if self._event_handler is None or not callable(stream):
            console.print("[dim]Thinking...[/dim]")
            return await self.provider.chat(
                messages=self._model_messages(), tools=tool_definitions
            )

        await self._emit("thinking_start")
        saw_reasoning = False
        saw_content = False
        try:
            response = None
            try:
                async for event in stream(
                    messages=self._model_messages(), tools=tool_definitions
                ):
                    kind = event.get("type")
                    if kind == "reasoning_delta":
                        saw_reasoning = True
                        await self._emit("thinking_delta", text=event.get("text", ""))
                    elif kind == "content_delta":
                        saw_content = True
                        await self._emit("content_delta", text=event.get("text", ""))
                    elif kind == "done":
                        response = event.get("response")
            except Exception:  # noqa: BLE001 - fall back to a normal request
                # Partial deltas may already be on screen; tell the surface to
                # discard them before the non-streaming answer arrives. Reset
                # the flags too so the complete response is published below.
                await self._emit("stream_reset")
                saw_reasoning = False
                saw_content = False
                response = await self.provider.chat(
                    messages=self._model_messages(), tools=tool_definitions
                )
            if response is None:
                # The stream ended without a final response; its partial
                # deltas cannot become a complete answer, so reset them and
                # request the whole answer again.
                await self._emit("stream_reset")
                saw_reasoning = False
                saw_content = False
                response = await self.provider.chat(
                    messages=self._model_messages(), tools=tool_definitions
                )
            # A provider that cannot stream (or fell back) has no deltas on
            # screen yet, so publish the whole answer once instead.
            if not saw_reasoning and getattr(response, "reasoning", None):
                await self._emit("thinking_delta", text=response.reasoning)
            if not saw_content and getattr(response, "content", None):
                await self._emit("content_delta", text=response.content)
            return response
        finally:
            await self._emit("thinking_end")

    async def _emit_tool_call(self, call: Any) -> None:
        await self._emit(
            "tool_call",
            id=call.id,
            name=call.name,
            display=describe_tool_call(call.name, call.arguments),
            arguments=call.arguments,
        )

    async def _emit_tool_result(self, call: Any, result: Any) -> None:
        output = getattr(result, "output", "") or ""
        await self._emit(
            "tool_result",
            id=call.id,
            name=call.name,
            success=bool(getattr(result, "success", False)),
            output=output[:_MAX_OUTPUT],
            truncated=len(output) > _MAX_OUTPUT,
            error=getattr(result, "error", None),
        )

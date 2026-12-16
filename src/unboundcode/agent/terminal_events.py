"""Render agent events in an interactive terminal."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

# The label types each word one letter at a time, holds it, then starts the
# next word, so the line never looks frozen while a model reasons.
THINKING_WORDS = ("thinking", "reasoning")
COMPACTION_LABEL = "compacting context"
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
TYPING_HOLD = 4
TICK_SECONDS = 0.09
_ANIMATION_WIDTH = max(len(word) for word in THINKING_WORDS) + TYPING_HOLD
# Cadence for revealing streamed reasoning a word at a time. Providers often
# deliver a whole sentence in one SSE chunk; revealing one word per tick keeps
# the inline thinking block moving smoothly instead of jumping by sentences.
STREAM_WORD_SECONDS = 0.045


def _next_stream_unit_end(text: str, start: int) -> int:
    """End index of the next word (with its trailing whitespace) in text."""

    length = len(text)
    if start >= length:
        return length
    index = start
    while index < length and text[index].isspace():
        index += 1
    while index < length and not text[index].isspace():
        index += 1
    while index < length and text[index].isspace():
        index += 1
    return max(start + 1, index)


def thinking_frame(tick: int) -> str:
    """One frame of the animated label: a turning spinner plus typed letters."""

    word = THINKING_WORDS[(tick // _ANIMATION_WIDTH) % len(THINKING_WORDS)]
    step = tick % _ANIMATION_WIDTH
    visible = word[: min(len(word), step + 1)]
    return f"{SPINNER[tick % len(SPINNER)]} {visible}"


def running_frame(label: str, tick: int) -> str:
    """One frame for a tool that is executing: spinner, title, animated dots."""

    dots = "." * (1 + (tick // 4) % 3)
    return f"{SPINNER[tick % len(SPINNER)]} {label}{dots}"


def _tool_status_label(event: dict[str, Any]) -> str:
    """Name the running tool, plus a short command or path when there is one."""

    display = event.get("display") or {}
    title = str(display.get("title") or event.get("name") or "Tool")
    code = " ".join(str(display.get("code") or "").split())
    if not code:
        return title
    if len(code) > 48:
        code = code[:47] + "…"
    return f"{title}: {code}"


class TerminalEventRenderer:
    """Print thinking text and tool calls while a turn is running.

    Results are still printed by the agent loop itself, so this renderer only
    adds the live view the terminal was missing: reasoning as it arrives and a
    readable card for each command before it runs.

    The animated label is pushed through ``status`` instead of being printed:
    during a turn the queue dock owns the bottom line, and a plain print would
    add one scrollback line per frame. Without a sink (headless, no TTY) the
    renderer falls back to the static words.
    """

    _FLUSH_SECONDS = 0.05

    def __init__(
        self,
        console: Console | None = None,
        status: Callable[[str], None] | None = None,
    ):
        self.console = console or Console()
        self._status = status
        self._animation: asyncio.Task[None] | None = None
        self._animated = False
        # While a turn is active the spinner runs from the first model call to
        # the final answer, not just while reasoning streams.
        self._turn_active = False
        # Empty means the thinking typewriter; a label means a tool is running.
        self._label = ""
        self._reasoning_open = False
        self._reasoning_buffer = ""
        self._last_flush = 0.0
        # Full reasoning for this completion, plus how much of it the
        # transcript already shows. With a preview sink the reasoning is not
        # streamed to scrollback: the dock shows it in one live box.
        self._reasoning_all = ""
        self._reasoning_printed = 0
        # Reasoning accumulated over the whole turn. The dock's box keeps
        # growing across tool calls instead of restarting for each completion.
        self._turn_reasoning = ""
        self._reasoning_sink: Callable[[str], None] | None = None
        # Inline frame segment for the current continuous reasoning run.
        # Each run (thinking_start..thinking_end, or until a tool call)
        # becomes its own collapsible block in the transcript flow.
        self._segment_id: str | None = None
        self._segment_text = ""
        # How much of the segment target the inline box shows so far, and
        # the timer that keeps revealing the rest word by word.
        self._segment_shown = 0
        self._segment_reveal_timer: asyncio.TimerHandle | None = None

    def set_status_sink(self, status: Callable[[str], None] | None) -> None:
        """Route the animation to the surface that owns the bottom line."""

        self._status = status

    def set_reasoning_sink(
        self, sink: Callable[[str], None] | None
    ) -> None:
        """Route reasoning to a live preview instead of the transcript."""

        self._reasoning_sink = sink

    def _frame(self) -> Any | None:
        try:
            from unboundcode.agent.terminal_frame import get_frame

            frame = get_frame()
        except Exception:  # noqa: BLE001 - frame is optional
            return None
        return frame if frame is not None and frame.active else None

    def _begin_segment(self) -> None:
        frame = self._frame()
        if frame is None:
            return
        self._segment_id = frame.begin_thinking_segment()
        self._segment_text = ""
        self._segment_shown = 0
        # The inline segment is the live thinking block. Clear the dock's
        # preview so the same text is not shown in two places.
        if self._reasoning_sink is not None:
            self._reasoning_sink("")

    def _cancel_segment_reveal(self) -> None:
        timer, self._segment_reveal_timer = self._segment_reveal_timer, None
        if timer is not None:
            timer.cancel()

    def _advance_segment_reveal(self, units: int = 1) -> bool:
        text = self._segment_text
        if self._segment_shown >= len(text):
            return False
        shown = self._segment_shown
        for _ in range(max(1, units)):
            if shown >= len(text):
                break
            shown = _next_stream_unit_end(text, shown)
        if shown == self._segment_shown:
            return False
        self._segment_shown = shown
        return True

    def _schedule_segment_reveal(self) -> None:
        if self._segment_id is None or self._segment_reveal_timer is not None:
            return
        if self._segment_shown >= len(self._segment_text):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._segment_reveal_timer = loop.call_later(
            STREAM_WORD_SECONDS, self._tick_segment_reveal
        )

    def _tick_segment_reveal(self) -> None:
        self._segment_reveal_timer = None
        if self._segment_id is None:
            return
        remaining = len(self._segment_text) - self._segment_shown
        if remaining <= 0:
            return
        # Keep up when a provider buffers a large sentence, while still
        # revealing a visible run of words instead of a sudden jump.
        units = min(6, 1 + remaining // 160)
        self._advance_segment_reveal(units)
        self._update_segment()
        if self._segment_shown < len(self._segment_text):
            self._schedule_segment_reveal()

    def _update_segment(self) -> None:
        if self._segment_id is None:
            return
        frame = self._frame()
        if frame is not None:
            frame.update_thinking_segment(
                self._segment_id, self._segment_text[: self._segment_shown]
            )

    def _freeze_segment(self) -> None:
        if self._segment_id is None:
            return
        self._cancel_segment_reveal()
        if self._segment_shown < len(self._segment_text):
            # The run is ending: show the complete text before freezing it so
            # collapsing/expanding always acts on the whole reasoning block.
            self._segment_shown = len(self._segment_text)
            self._update_segment()
        frame = self._frame()
        if frame is not None:
            frame.end_thinking_segment(self._segment_id)
        self._segment_id = None
        self._segment_text = ""
        self._segment_shown = 0

    def begin_turn(self) -> None:
        """Keep the status row animating until the whole turn is answered."""

        self._turn_active = True
        # The turn starts as plain work; the thinking label is only switched
        # on once reasoning text actually arrives.
        self._label = "working"
        self._turn_reasoning = ""
        self._freeze_segment()
        if self._reasoning_sink is not None:
            self._reasoning_sink("")
        self._animated = self._start_animation()

    def begin_compaction(self) -> None:
        """Name the summarizer phase in the status row."""

        self._label = COMPACTION_LABEL
        self._animated = self._start_animation()

    async def end_compaction(self) -> None:
        """Give the row back to the turn, or clear it when the chat is idle."""

        self._label = "working" if self._turn_active else ""
        if not self._turn_active:
            await self._stop_animation()

    async def end_turn(self) -> None:
        """The turn is fully answered: remove the animation, keep no status."""

        self._turn_active = False
        self._label = ""
        self._turn_reasoning = ""
        self._reasoning_all = ""
        self._reasoning_printed = 0
        if self._reasoning_sink is not None:
            self._reasoning_sink("")
        await self._stop_animation()

    def expand_reasoning(self) -> None:
        """Print the reasoning the transcript does not have yet."""

        remaining = self._reasoning_all[self._reasoning_printed :]
        if not remaining.strip():
            return
        self.console.print(
            Panel(
                Text(remaining, style="dim italic"),
                title="Thinking (full)",
                title_align="left",
                border_style="dim cyan",
            )
        )
        self._reasoning_printed = len(self._reasoning_all)

    def _start_animation(self) -> bool:
        if self._status is None or not getattr(self.console, "is_terminal", False):
            return False
        if self._animation is None:
            self._animation = asyncio.create_task(self._animate())
        return True

    async def _animate(self) -> None:
        tick = 0
        while True:
            if self._status is not None:
                frame = (
                    running_frame(self._label, tick)
                    if self._label
                    else thinking_frame(tick)
                )
                self._status(frame)
            tick += 1
            await asyncio.sleep(TICK_SECONDS)

    async def _stop_animation(self) -> None:
        task, self._animation = self._animation, None
        self._animated = False
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._status is not None:
            self._status("")

    async def __call__(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")

        if event_type == "thinking_start":
            self._reasoning_open = False
            self._reasoning_buffer = ""
            self._reasoning_all = ""
            self._reasoning_printed = 0
            # A new completion starts a new inline segment; the previous
            # run (if any) is already frozen in the transcript flow.
            self._freeze_segment()
            if self._reasoning_sink is not None and (
                not self._turn_active or self._frame() is not None
            ):
                # With an inline frame block, the dock box stays empty for the
                # whole turn; without one it previews the reasoning instead.
                self._reasoning_sink("")
            # Every completion opens a thinking block, even when the model
            # answers without reasoning. Keep the "working" label here so the
            # thinking typewriter only appears once reasoning really streams.
        elif event_type == "thinking_delta":
            text = event.get("text") or ""
            if not text:
                return
            # Reasoning is actually arriving: switch from "working" to the
            # thinking typewriter (and start it for surfaces without a sink).
            if self._label or not self._animated:
                self._label = ""
                self._animated = self._start_animation()
            self._reasoning_all += text
            # Inline segment: created on the first delta of this run and
            # updated in place while streaming, at its transcript position.
            if self._segment_id is None:
                self._begin_segment()
            self._segment_text += text
            # The inline transcript segment owns this run. Reveal its text a
            # word at a time so batched chunks still look like streaming; do
            # not mirror it into the dock box, which has its own toggle state.
            if self._segment_id is not None:
                self._advance_segment_reveal()
                self._update_segment()
                self._schedule_segment_reveal()
                self._reasoning_open = True
                return
            self._update_segment()
            if self._reasoning_sink is not None:
                if self._turn_active:
                    self._turn_reasoning += text
                    # With an inline frame segment owning this run in the
                    # transcript, the dock box previews only the current
                    # segment; without a frame it keeps the whole turn.
                    preview = (
                        self._segment_text
                        if self._segment_id is not None
                        else self._turn_reasoning
                    )
                else:
                    preview = self._reasoning_all
                now = time.monotonic()
                if not self._reasoning_open:
                    self._reasoning_open = True
                    self._last_flush = now
                    self._reasoning_sink(preview)
                elif "\n" in text or now - self._last_flush >= self._FLUSH_SECONDS:
                    self._last_flush = now
                    self._reasoning_sink(preview)
                return
            if not self._reasoning_open:
                # The animated label already names the phase.
                if not self._animated:
                    self.console.print(
                        Text("Thinking…", style="dim"),
                        highlight=False,
                    )
                self._reasoning_open = True
                self._last_flush = time.monotonic()
            self._reasoning_buffer += text
            # Batch tokens so the Live queue dock is not repositioned on every
            # delta while still showing text arrive in near-real time.
            if (
                "\n" in text
                or time.monotonic() - self._last_flush >= self._FLUSH_SECONDS
            ):
                self._flush_reasoning()
        elif event_type == "thinking_end":
            self._flush_reasoning()
            inline_owned = self._segment_id is not None
            # Freeze this run as its own inline segment; the next run (or
            # tool card, or answer) flows after it.
            self._freeze_segment()
            # The answer still streams after the reasoning ends, and it may be
            # followed by more tool calls. Keep the spinner above the input box
            # and let the CLI stop it when the turn is really done.
            self._label = "working" if self._turn_active else ""
            if not self._turn_active:
                await self._stop_animation()
            # Without a turn the dock is not owning this reasoning: print it
            # once. During a turn the live box keeps it, growing in place, so
            # printing here would create the second box the user sees.
            preview_owned = inline_owned or (
                self._reasoning_sink is not None and self._turn_active
            )
            if self._reasoning_sink is not None and not self._turn_active:
                self.expand_reasoning()
                self._reasoning_sink("")
                self._reasoning_all = ""
                self._reasoning_printed = 0
            if self._reasoning_open and not preview_owned:
                self.console.print()
            self._reasoning_open = False
        elif event_type == "compaction_start":
            self.begin_compaction()
        elif event_type == "compaction_end":
            await self.end_compaction()
        elif event_type == "stream_reset":
            self._freeze_segment()
            self._label = "working" if self._turn_active else ""
            if not self._turn_active:
                await self._stop_animation()
            self._reasoning_buffer = ""
            self._reasoning_all = ""
            self._reasoning_printed = 0
            if self._reasoning_sink is not None and not self._turn_active:
                self._reasoning_sink("")
            if self._reasoning_open and not self._turn_active:
                self.console.print()
            self.console.print(
                Text("Stream interrupted; retrying without streaming…", style="yellow")
            )
            self._reasoning_open = False
        elif event_type == "tool_call":
            if not self._turn_active:
                await self._stop_animation()
            self._flush_reasoning()
            self._freeze_segment()
            if self._reasoning_open:
                self.console.print()
                self._reasoning_open = False
            self._render_tool_call(event)
            # A command or a large file operation can run for minutes. Keep the
            # animated status line alive for the whole execution so the
            # terminal never looks idle while the tool works.
            self._label = _tool_status_label(event)
            self._animated = self._start_animation()
        elif event_type == "tool_result":
            self._label = "working" if self._turn_active else ""
            if not self._turn_active:
                await self._stop_animation()
        elif event_type == "approval_request":
            if not self._turn_active:
                await self._stop_animation()
                self._label = ""
            # Interactive terminals prompt directly in the permission gate.
            # This path is a safety net for other event-driven surfaces.
            if not getattr(self.console, "is_terminal", False):
                return
            display = event.get("display") or {}
            self.console.print(
                Panel(
                    Text(
                        f"{display.get('title', event.get('tool', 'tool'))}\n"
                        f"{event.get('reason', 'Approval required')}",
                        style="yellow",
                    ),
                    title="Permission required",
                    border_style="yellow",
                )
            )

    def _flush_reasoning(self) -> None:
        if not self._reasoning_buffer:
            return
        self.console.print(
            Text(self._reasoning_buffer, style="dim italic"),
            end="",
            highlight=False,
        )
        self._reasoning_buffer = ""
        self._last_flush = time.monotonic()

    def _render_tool_call(self, event: dict[str, Any]) -> None:
        self._flush_reasoning()
        display = event.get("display") or {}
        title = str(display.get("title") or event.get("name") or "Tool")
        code = str(display.get("code") or "")
        detail = str(display.get("detail") or "")

        diff = display.get("diff") or []
        added = int(display.get("diff_added") or 0)
        removed = int(display.get("diff_removed") or 0)

        body = Text()
        body.append(title, style="bold cyan")
        if code:
            body.append("\n")
            body.append(code, style="bold")
        if detail and detail != code:
            body.append("\n")
            body.append(detail, style="dim")

        for index, row in enumerate(diff):
            body.append("\n")
            if index == 0:
                body.append("\n")
            op = str(row.get("op") or " ")
            text = str(row.get("text") or "")
            if op == "+":
                body.append("+ ", style="bold green")
                body.append(text or " ", style="green")
            elif op == "-":
                body.append("- ", style="bold red")
                body.append(text or " ", style="red")
            elif op == " ":
                body.append("  ", style="dim")
                body.append(text or " ", style="dim")
            else:
                body.append("  ", style="dim")
                body.append(f"… {text}".rstrip() if text else "…", style="dim italic")

        subtitle = None
        if diff:
            subtitle = Text()
            subtitle.append(f"+{added}", style="bold green")
            if removed:
                subtitle.append("  ")
                subtitle.append(f"-{removed}", style="bold red")

        self.console.print(
            Panel(
                body,
                title=f"🔧 {event.get('name', 'tool')}",
                title_align="left",
                subtitle=subtitle,
                subtitle_align="right",
                border_style="green" if diff else "cyan",
            )
        )


__all__ = [
    "SPINNER",
    "THINKING_WORDS",
    "TerminalEventRenderer",
    "running_frame",
    "thinking_frame",
]

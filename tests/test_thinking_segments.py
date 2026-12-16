"""Inline collapsible thinking segments in the frame transcript.

Each continuous reasoning run becomes its own segment at its transcript
position: collapsed shows header + newest tail rows, expanded shows the
whole run from its first line, and toggling one segment never touches
the others or the surrounding tool/chat rows.
"""

from __future__ import annotations

import asyncio
from io import StringIO

from rich.console import Console
from rich.text import Text

from unboundcode.agent.terminal_events import TerminalEventRenderer
from unboundcode.agent.terminal_frame import TerminalFrame


def _frame(width: int = 60) -> TerminalFrame:
    console = Console(file=StringIO(), width=width, no_color=True)
    frame = TerminalFrame(console)
    # Segments work on the captured line buffer without a live screen.
    frame._active = False
    return frame


def _plain(frame: TerminalFrame) -> list[str]:
    return [row.plain for row in frame._lines]


def test_segment_collapsed_shows_header_and_tail() -> None:
    frame = _frame()
    frame.append_text("before")
    seg = frame.begin_thinking_segment()
    frame.update_thinking_segment(seg, "\n".join(f"thought {i}" for i in range(10)))
    frame.end_thinking_segment(seg)
    frame.append_text("after")

    lines = _plain(frame)
    assert lines[0] == "before"
    assert "thinking" in lines[1]
    assert "click or Alt+T to expand" in lines[1]
    assert lines[2] == "  … earlier lines"
    assert lines[3:] == ["  thought 7", "  thought 8", "  thought 9", "after"]


def test_segment_toggle_expands_whole_run_in_place() -> None:
    frame = _frame()
    seg = frame.begin_thinking_segment()
    frame.update_thinking_segment(seg, "\n".join(f"thought {i}" for i in range(6)))
    frame.end_thinking_segment(seg)
    frame.append_text("tool card")

    assert frame.toggle_thinking_segment(seg)
    lines = _plain(frame)
    assert "click or Alt+T to collapse" in lines[0]
    assert lines[1:] == [f"  thought {i}" for i in range(6)] + ["tool card"]

    assert frame.toggle_thinking_segment(seg)
    lines = _plain(frame)
    assert lines[1] == "  … earlier lines"
    assert lines[-1] == "tool card"


def test_two_segments_toggle_independently() -> None:
    frame = _frame()
    first = frame.begin_thinking_segment()
    frame.update_thinking_segment(first, "alpha\nbeta\ngamma\ndelta")
    frame.end_thinking_segment(first)
    frame.append_text("middle")
    second = frame.begin_thinking_segment()
    frame.update_thinking_segment(second, "one\ntwo\nthree\nfour")
    frame.end_thinking_segment(second)

    assert frame.toggle_thinking_segment(first)
    lines = _plain(frame)
    joined = "\n".join(lines)
    # First expanded fully; second still collapsed with its tail.
    assert "alpha" in joined
    assert "four" in joined
    assert "one" not in joined
    assert "middle" in joined

    assert frame.toggle_thinking_segment(second)
    joined = "\n".join(_plain(frame))
    assert "one" in joined and "alpha" in joined


def test_toggle_at_row_and_latest() -> None:
    frame = _frame()
    seg = frame.begin_thinking_segment()
    frame.update_thinking_segment(seg, "a\nb\nc\nd")
    frame.end_thinking_segment(seg)

    assert frame.segment_at_row(0) == seg
    assert frame.toggle_thinking_at(0)
    assert _plain(frame)[0].endswith("click or Alt+T to collapse")
    assert frame.toggle_latest_thinking()
    assert _plain(frame)[0].endswith("click or Alt+T to expand")
    assert frame.segment_at_row(999) is None


def test_segment_survives_trim_shift() -> None:
    frame = _frame()
    frame.append_text("seed")
    seg = frame.begin_thinking_segment()
    frame.update_thinking_segment(seg, "x\ny\nz\nw")
    frame.end_thinking_segment(seg)

    with frame._lock:
        # Simulate the capture trim deleting the seeded first line.
        del frame._lines[0]
        frame._shift_segments_locked(-1)
    assert frame.segment_at_row(0) == seg
    assert frame.toggle_thinking_segment(seg)
    assert "  x" in _plain(frame)


def test_notice_rows_are_ephemeral_not_transcript() -> None:
    """Command feedback via set_notice never enters _lines, and clears."""
    frame = _frame()
    frame.append_text("chat line")
    frame.set_notice([Text("toggle feedback", style="green")])
    assert frame.has_notice
    assert "toggle feedback" not in _plain(frame)
    frame.clear_notice()
    assert not frame.has_notice
    frame.clear_notice()  # idempotent


def test_worktree_notice_routes_to_frame(monkeypatch) -> None:
    """_worktree_notice uses the frame notice when framed; prints otherwise."""
    import io

    from rich.console import Console

    from unboundcode.cli import _worktree_notice

    stream = io.StringIO()
    console = Console(file=stream, width=80, no_color=True)

    class FakeFrame:
        active = True

        def __init__(self) -> None:
            self.notice = None

        def _render_rows(self, renderable, width):
            return [Text(renderable.plain)]

        def set_notice(self, rows) -> None:
            self.notice = rows

    fake = FakeFrame()
    monkeypatch.setattr(
        "unboundcode.agent.terminal_frame.get_frame", lambda: fake
    )
    _worktree_notice(console, None, "[green]hello[/green]")
    assert fake.notice is not None
    assert fake.notice[0].plain == "hello"
    assert stream.getvalue() == ""  # nothing printed to the transcript


def test_renderer_does_not_mirror_inline_reasoning_into_the_dock() -> None:
    """One run has one live block: the inline segment, not a dock copy."""

    class FakeFrame:
        def __init__(self) -> None:
            self.active = True
            self.segments: dict[str, str] = {}
            self.order: list[str] = []
            self.seq = 0

        def begin_thinking_segment(self) -> str:
            self.seq += 1
            seg_id = f"think-{self.seq}"
            self.segments[seg_id] = ""
            self.order.append(seg_id)
            return seg_id

        def update_thinking_segment(self, seg_id: str, text: str) -> None:
            self.segments[seg_id] = text

        def end_thinking_segment(self, seg_id: str) -> None:
            pass

    async def scenario() -> tuple[FakeFrame, list[str]]:
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        previews: list[str] = []
        renderer = TerminalEventRenderer(console, status=lambda _t: None)
        renderer.set_reasoning_sink(previews.append)
        renderer.begin_turn()
        fake = FakeFrame()
        renderer._frame = lambda: fake  # type: ignore[method-assign]

        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "one thought"})
        await renderer({"type": "thinking_end"})
        await renderer.end_turn()
        return fake, previews

    fake, previews = asyncio.run(scenario())
    assert fake.order == ["think-1"]
    assert fake.segments["think-1"] == "one thought"
    # The dock is cleared, never fed the inline block's text.
    assert all(text == "" for text in previews)


def test_renderer_creates_one_segment_per_run() -> None:
    """Two reasoning runs separated by a tool call become two segments,
    each frozen at its own transcript position."""

    class FakeFrame:
        def __init__(self) -> None:
            self.active = True
            self.segments: dict[str, str] = {}
            self.order: list[str] = []
            self.seq = 0

        def begin_thinking_segment(self) -> str:
            self.seq += 1
            seg_id = f"think-{self.seq}"
            self.segments[seg_id] = ""
            self.order.append(seg_id)
            return seg_id

        def update_thinking_segment(self, seg_id: str, text: str) -> None:
            self.segments[seg_id] = text

        def end_thinking_segment(self, seg_id: str) -> None:
            pass

    async def scenario():
        stream = StringIO()
        console = Console(file=stream, width=100, force_terminal=True)
        renderer = TerminalEventRenderer(console, status=lambda _t: None)
        renderer.set_reasoning_sink(lambda _t: None)
        renderer.begin_turn()
        fake = FakeFrame()
        renderer._frame = lambda: fake  # type: ignore[method-assign]

        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "first run"})
        await renderer({"type": "thinking_end"})
        await renderer({"type": "tool_call", "name": "bash_execute", "display": {}})
        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": "second run"})
        await renderer({"type": "thinking_end"})
        await renderer.end_turn()
        return fake

    fake = asyncio.run(scenario())
    assert fake.order == ["think-1", "think-2"]
    assert fake.segments["think-1"] == "first run"
    assert fake.segments["think-2"] == "second run"


def test_renderer_reveals_thinking_words_gradually(monkeypatch) -> None:
    import unboundcode.agent.terminal_events as terminal_events

    monkeypatch.setattr(terminal_events, "STREAM_WORD_SECONDS", 0.01)

    class FakeFrame:
        def __init__(self) -> None:
            self.active = True
            self.segments: dict[str, str] = {}
            self.seq = 0

        def begin_thinking_segment(self) -> str:
            self.seq += 1
            seg_id = f"think-{self.seq}"
            self.segments[seg_id] = ""
            return seg_id

        def update_thinking_segment(self, seg_id: str, text: str) -> None:
            self.segments[seg_id] = text

        def end_thinking_segment(self, seg_id: str) -> None:
            pass

    async def scenario() -> tuple[FakeFrame, str, str]:
        console = Console(file=StringIO(), width=100, force_terminal=True)
        renderer = TerminalEventRenderer(console, status=lambda _t: None)
        renderer.begin_turn()
        fake = FakeFrame()
        renderer._frame = lambda: fake  # type: ignore[method-assign]
        full = "one two three four five six seven eight"

        await renderer({"type": "thinking_start"})
        await renderer({"type": "thinking_delta", "text": full})
        first = fake.segments["think-1"]
        await asyncio.sleep(0.02)
        partial = fake.segments["think-1"]
        await renderer({"type": "thinking_end"})
        await renderer.end_turn()
        assert fake.segments["think-1"] == full
        return fake, first, partial

    _fake, first, partial = asyncio.run(scenario())
    assert first == "one "
    assert partial.startswith(first)
    assert len(first) < len(partial) < len("one two three four five six seven eight")

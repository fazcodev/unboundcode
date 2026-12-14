"""Worktree command feedback: notice above the prompt, panels in the chat."""

from __future__ import annotations

import time
from io import StringIO
from types import SimpleNamespace

import pytest
from rich.console import Console
from rich.text import Text

from unboundcode import cli
from unboundcode.agent.terminal_frame import NOTICE_SPIN_FRAMES, TerminalFrame


def _frame(width: int = 40, height: int = 10) -> tuple[TerminalFrame, Console]:
    console = Console(file=StringIO(), width=width, height=height)
    frame = TerminalFrame(console, bottom=lambda: Text("PROMPT"))
    # A real frame takes a TTY in start(); the notice layout does not need one.
    frame._active = True
    frame._stream = StringIO()
    return frame, console


def _pin(monkeypatch: pytest.MonkeyPatch, frame: TerminalFrame) -> None:
    monkeypatch.setattr(
        "unboundcode.agent.terminal_frame.get_frame", lambda: frame
    )


def test_notice_paints_one_row_above_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)

    cli._worktree_notice(console, None, "[green]Isolated workspace active[/green]")

    rows = [row.plain for row in frame._visible_rows]
    notice = next(index for index, row in enumerate(rows) if "Isolated workspace" in row)
    assert rows[notice + 1] == "PROMPT"
    # A notice never becomes a chat line.
    assert console.file.getvalue() == ""


def test_clear_notice_restores_the_prompt_row(monkeypatch: pytest.MonkeyPatch) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    cli._worktree_notice(console, None, "Temporary")

    frame.clear_notice()
    frame.repaint()

    rows = [row.plain for row in frame._visible_rows]
    assert not frame.has_notice
    assert "Temporary" not in rows
    assert rows[rows.index("PROMPT") - 1] != "Temporary"


@pytest.mark.asyncio
async def test_worktree_approve_all_leaves_a_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    executor = SimpleNamespace(
        decide_all_workspace_resolutions=lambda decision: ["a.py", "b.py"],
    )
    agent = SimpleNamespace(tool_executor=executor)

    await cli._handle_worktree_command("/worktree approve-all", agent, console)

    assert frame.has_notice
    text = " ".join(row.plain for row in frame._notice_rows)
    assert "approve recorded for 2 file(s)" in text
    assert console.file.getvalue() == ""


def test_merge_conflict_panel_goes_to_the_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    result = SimpleNamespace(
        outcome="conflict",
        conflicts=[SimpleNamespace(path="a.py", kind="content")],
        message="",
    )

    cli._print_merge_result(console, result, agent=None)

    assert "Merge conflict" in console.file.getvalue()
    assert not frame.has_notice


def test_progress_notice_spins_until_the_final_notice_replaces_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)

    cli._worktree_notice(
        console,
        None,
        "[cyan]Provisioning isolated workspace…[/cyan]",
        spin=True,
    )

    assert frame._notice_spin_stop is not None
    first = frame._notice_rows[0].plain
    assert first.startswith(NOTICE_SPIN_FRAMES[0])
    assert "Provisioning isolated workspace" in first
    # The next frame of the animation moves the glyph, not the text.
    second = frame._spinner_rows(1)[0].plain
    assert second.split(" ", 1)[1] == first.split(" ", 1)[1]
    assert second != first

    # The daemon thread really advances the glyph on screen.
    time.sleep(0.45)
    assert frame._notice_rows[0].plain != first

    cli._worktree_notice(console, None, "[green]Done[/green]")

    assert frame._notice_spin_stop is None
    assert "Done" in frame._notice_rows[0].plain
    assert NOTICE_SPIN_FRAMES[0] not in frame._notice_rows[0].plain


@pytest.mark.asyncio
async def test_a_failed_worktree_command_stops_the_spinner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)

    class BrokenExecutor:
        async def enter_isolated_workspace(self, session_id: str) -> None:
            raise RuntimeError("clone failed")

    agent = SimpleNamespace(tool_executor=BrokenExecutor(), conversation_id="s")

    await cli._handle_worktree_command("/worktree on", agent, console)

    assert frame._notice_spin_stop is None
    assert not frame.has_notice
    assert "clone failed" in console.file.getvalue()


def test_a_conflict_panel_clears_the_progress_spinner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    cli._worktree_notice(
        console, None, "[cyan]Merging back into main…[/cyan]", spin=True
    )
    result = SimpleNamespace(
        outcome="conflict",
        conflicts=[SimpleNamespace(path="a.py", kind="content")],
        message="",
    )

    cli._print_merge_result(console, result, agent=None)

    assert frame._notice_spin_stop is None
    assert not frame.has_notice
    assert "Merge conflict" in console.file.getvalue()


def test_diff_menu_prints_the_diff_into_the_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    answers = iter(["view", "reject"])
    monkeypatch.setattr(
        "unboundcode.terminal_menu.pick", lambda *args, **kwargs: next(answers)
    )
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: True))
    executor = SimpleNamespace(
        workspace_conflict_diff=lambda path: "--- a\n+++ b\n+new line\n",
        decide_workspace_resolution=lambda path, choice: None,
    )

    cli._diff_menu(console, executor, "a.py", agent=SimpleNamespace())

    assert "Conflict diff: a.py" in console.file.getvalue()
    note = " ".join(row.plain for row in frame._notice_rows)
    assert "reject recorded for a.py" in note


@pytest.mark.asyncio
async def test_manual_compaction_runs_in_the_frame_and_clears_its_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    seen: dict[str, bool] = {}

    async def compact_context(focus: str | None = None) -> None:
        seen["active"] = frame.active
        seen["notice"] = frame.has_notice

    agent = SimpleNamespace(compact_context=compact_context)

    await cli._handle_compaction_command(
        "/compaction", agent, console, classic=False
    )

    assert seen == {"active": True, "notice": True}
    assert not frame.has_notice
    assert "Compacting context" not in console.file.getvalue()


def test_merge_success_leaves_a_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame, console = _frame()
    _pin(monkeypatch, frame)
    result = SimpleNamespace(
        outcome="merged", changed_files=["a.py"], message=""
    )

    cli._print_merge_result(console, result, agent=None)

    assert frame.has_notice
    text = " ".join(row.plain for row in frame._notice_rows)
    assert "Back in shared mode" in text
    assert console.file.getvalue() == ""

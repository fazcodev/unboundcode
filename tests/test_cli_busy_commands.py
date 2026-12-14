"""Commands that may run while a model turn is already working."""

from __future__ import annotations

from types import SimpleNamespace

from rich.console import Console

from unboundcode.auth.gate import ApprovalContext
from unboundcode.cli_busy_commands import busy_disposition, run_busy_command


def test_safe_commands_are_allowed() -> None:
    for text in (
        "/help",
        "/status",
        "/session",
        "/auto-approve",
        "/autoapprove",
        "/auto-approve off",
    ):
        allowed, reason = busy_disposition(text)
        assert allowed, text
        assert reason == ""


def test_model_commands_are_refused_with_a_reason() -> None:
    allowed, reason = busy_disposition("/models")
    assert not allowed
    assert "/models" in reason
    assert "model can't change" in reason

    allowed, reason = busy_disposition("/compaction")
    assert not allowed
    assert "wait for the turn" in reason


def test_exit_is_refused_while_busy() -> None:
    allowed, reason = busy_disposition("exit")
    assert not allowed
    assert "Esc" in reason
    assert "exit" in reason


def test_unknown_command_is_refused() -> None:
    allowed, reason = busy_disposition("/nope")
    assert not allowed
    assert "Unknown command /nope" in reason


def test_plain_prompts_are_not_treated_as_commands() -> None:
    assert busy_disposition("fix the tests") == (True, "")


def test_help_runs_without_touching_messages() -> None:
    agent = SimpleNamespace(
        approval_context=ApprovalContext(), messages=["keep me"]
    )
    console = Console(record=True, width=120)
    assert run_busy_command("/help", agent=agent, console=console) == ""
    assert agent.messages == ["keep me"]
    assert "/auto-approve" in console.export_text()


def test_status_uses_the_agent_summary() -> None:
    calls: list[bool] = []

    def summary() -> dict[str, int]:
        calls.append(True)
        return {"messages": 3}

    agent = SimpleNamespace(get_session_summary=summary)
    console = Console(record=True, width=100)
    assert run_busy_command("/status", agent=agent, console=console) == ""
    assert calls == [True]
    text = console.export_text()
    assert "Session Status" in text
    assert '"messages": 3' in text


def test_status_outside_enhanced_mode_returns_a_notice() -> None:
    agent = SimpleNamespace()
    console = Console(record=True, width=100)
    notice = run_busy_command("/status", agent=agent, console=console)
    assert "enhanced mode" in notice


def test_auto_approve_toggles_without_a_model_turn() -> None:
    agent = SimpleNamespace(
        approval_context=ApprovalContext(), messages=["keep me"]
    )
    console = Console(record=True, width=100)

    assert run_busy_command("/auto-approve", agent=agent, console=console) == ""
    assert agent.approval_context.auto_approve_ask is True
    assert agent.messages == ["keep me"]

    assert run_busy_command("/auto-approve", agent=agent, console=console) == ""
    assert agent.approval_context.auto_approve_ask is False


def test_refused_command_prints_nothing_and_returns_the_reason() -> None:
    agent = SimpleNamespace(approval_context=ApprovalContext())
    console = Console(record=True, width=100)
    notice = run_busy_command("/models", agent=agent, console=console)
    assert "Can't run /models" in notice
    assert console.export_text() == ""

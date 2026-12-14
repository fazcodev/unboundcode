"""The session-only /auto-approve toggle."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from rich.console import Console

from unboundcode.agent import chat_prompt
from unboundcode.auth.gate import ApprovalContext
from unboundcode.cli_auto_approve import (
    command_state,
    handle_auto_approve_command,
    is_auto_approve_command,
    restore_auto_approve,
)
from unboundcode.cli_help import print_session_help
from unboundcode.sessions.manager import AUTO_APPROVE_STATE, SessionStore


@pytest.fixture(autouse=True)

def _reset_state_provider():
    yield
    chat_prompt.set_command_state_provider(None)



def _run(agent: SimpleNamespace, line: str) -> tuple[bool, str]:
    console = Console(record=True, width=100)
    handled = handle_auto_approve_command(line, agent=agent, output=console)
    return handled, console.export_text()


def _agent() -> SimpleNamespace:
    return SimpleNamespace(approval_context=ApprovalContext())


def test_recognizes_the_command_and_its_alias() -> None:
    assert is_auto_approve_command("/auto-approve")
    assert is_auto_approve_command("/AUTO-APPROVE off")
    assert is_auto_approve_command("/autoapprove on")
    assert not is_auto_approve_command("/auto-approvex")
    assert not is_auto_approve_command("please auto-approve this")


def test_bare_command_toggles_on_with_a_critical_warning() -> None:
    agent = _agent()
    handled, text = _run(agent, "/auto-approve")

    assert handled
    assert agent.approval_context.auto_approve_ask is True
    assert "Auto-approve is ON" in text
    assert "file writes and deletes" in text
    assert "run arbitrary commands" in text
    assert "still require a confirmation" in text
    assert "saved with this session" in text


def test_toggle_turns_it_off_again() -> None:
    agent = _agent()
    _run(agent, "/auto-approve on")
    assert agent.approval_context.auto_approve_ask

    handled, text = _run(agent, "/auto-approve")

    assert handled
    assert agent.approval_context.auto_approve_ask is False
    assert "Auto-approve is off" in text


def test_explicit_on_and_off_are_idempotent() -> None:
    agent = _agent()
    _run(agent, "/auto-approve on")
    _run(agent, "/auto-approve on")
    assert agent.approval_context.auto_approve_ask

    _run(agent, "/auto-approve off")
    _run(agent, "/auto-approve off")
    assert agent.approval_context.auto_approve_ask is False


def test_unknown_argument_shows_usage_and_keeps_the_state() -> None:
    agent = _agent()
    handled, text = _run(agent, "/auto-approve maybe")

    assert handled
    assert "Usage: /auto-approve [on|off]" in text
    assert agent.approval_context.auto_approve_ask is False


def test_suggestion_row_shows_state_and_enter_toggles_it() -> None:
    agent = _agent()
    chat_prompt.set_command_state_provider(
        lambda name: command_state(agent, name)
    )

    specs = chat_prompt.suggestions_for("/auto")
    assert [spec.name for spec in specs] == ["/auto-approve"]
    assert not specs[0].takes_arg
    assert specs[0].state == "OFF"

    console = Console(record=True, width=100)
    console.print(chat_prompt.render_prompt(chat_prompt.PromptState(text="/auto")))
    assert "OFF" in console.export_text()

    # Selecting the row returns the bare command name, which toggles.
    assert _run(agent, specs[0].name)[0]
    assert chat_prompt.suggestions_for("/auto")[0].state == "ON"

    assert _run(agent, specs[0].name)[0]
    assert chat_prompt.suggestions_for("/auto")[0].state == "OFF"


def test_help_shows_the_current_state() -> None:
    console = Console(record=True, width=120)
    print_session_help(console, auto_approve=True)
    assert "currently ON" in console.export_text()

    console = Console(record=True, width=120)
    print_session_help(console, auto_approve=False)
    assert "currently OFF" in console.export_text()


def test_other_input_is_not_swallowed() -> None:
    agent = _agent()
    handled, text = _run(agent, "/help")

    assert not handled
    assert text == ""
    assert agent.approval_context.auto_approve_ask is False


def test_the_switch_is_saved_with_the_session(tmp_path) -> None:
    store = SessionStore(tmp_path)
    session = store.create(agent_id="test", session_id="keep")
    agent = SimpleNamespace(
        approval_context=ApprovalContext(),
        session_store=store,
        session_key=session.key,
        conv_session=session,
    )

    _run(agent, "/auto-approve on")
    reloaded = store.reload(session.key)
    assert reloaded is not None
    assert reloaded.metadata[AUTO_APPROVE_STATE] is True

    # A resume starts from a fresh approval context and restores the switch.
    resumed = SimpleNamespace(
        approval_context=ApprovalContext(), conv_session=reloaded
    )
    assert restore_auto_approve(resumed) is True
    assert resumed.approval_context.auto_approve_ask is True

    _run(agent, "/auto-approve off")
    paused = store.reload(session.key)
    assert paused is not None
    assert paused.metadata[AUTO_APPROVE_STATE] is False
    resumed_off = SimpleNamespace(
        approval_context=ApprovalContext(auto_approve_ask=True),
        conv_session=paused,
    )
    assert restore_auto_approve(resumed_off) is False
    assert resumed_off.approval_context.auto_approve_ask is False

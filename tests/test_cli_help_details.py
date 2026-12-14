"""Per-command reference pages reached with ``/<command> help``."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace

from rich.console import Console

from unboundcode.auth.gate import ApprovalContext
from unboundcode.cli_busy_commands import busy_disposition, run_busy_command
from unboundcode.cli_help import (
    COMMAND_DETAILS,
    SESSION_COMMANDS,
    command_help_request,
    handle_command_help,
    print_command_help,
    print_session_help,
    resolve_command,
)


def _render(render: Callable[[Console], None]) -> str:
    console = Console(record=True, width=120)
    render(console)
    return console.export_text()


def test_every_session_command_has_a_detail_page() -> None:
    for usage, _purpose in SESSION_COMMANDS:
        name = usage.split()[0]
        assert resolve_command(name) == name, usage
        assert resolve_command(name.lstrip("/")) == name, usage


def test_aliases_resolve_to_their_canonical_page() -> None:
    assert resolve_command("/session") == "/status"
    assert resolve_command("/autoapprove") == "/auto-approve"
    assert resolve_command("QUIT") == "exit"
    assert resolve_command("/unknown") is None


def test_both_help_spellings_are_recognized() -> None:
    assert command_help_request("/compaction help") == "/compaction"
    assert command_help_request("/help compaction") == "compaction"
    assert resolve_command("compaction") == "/compaction"
    assert command_help_request("/help /allow") == "/allow"
    assert command_help_request("/HELP /models") == "/models"
    assert command_help_request("/help") is None
    assert command_help_request("/compaction status") is None
    assert command_help_request("tell me about help") is None


def test_page_lists_usage_arguments_notes_and_examples() -> None:
    text = _render(lambda console: print_command_help(console, "/compaction"))

    assert "Checkpoint the context now" in text
    assert "Usage" in text
    assert "/compaction auto <NN%>" in text
    assert "Arguments" in text
    assert "auto on|off" in text
    assert "Notes" in text
    assert "Enhanced mode only" in text
    assert "Examples" in text


def test_allow_page_describes_both_scopes() -> None:
    text = _render(lambda console: print_command_help(console, "/allow"))

    assert "Allow a directory root" in text
    assert "--global" in text
    assert "--project" in text


def test_auto_approve_page_can_show_the_live_state() -> None:
    text = _render(
        lambda console: print_command_help(
            console, "/auto-approve", auto_approve=True
        )
    )
    assert "Currently ON in this session." in text


def test_handle_command_help_consumes_the_line() -> None:
    console = Console(record=True, width=120)
    assert handle_command_help("/forget help", console)
    assert "Archive a memory fact" in console.export_text()


def test_unknown_command_prints_an_error_instead_of_being_sent() -> None:
    console = Console(record=True, width=120)
    assert handle_command_help("/nope help", console)
    text = console.export_text()
    assert "Unknown command: /nope" in text
    assert "/help" in text


def test_handle_command_help_can_place_the_page_in_a_box() -> None:
    seen: list[str] = []
    console = Console(record=True, width=120)

    assert handle_command_help(
        "/compaction help",
        console,
        show=lambda title, body: seen.append(title),
    )

    assert seen == ["/compaction"]
    # Nothing went into the chat transcript.
    assert console.export_text() == ""


def test_session_help_can_place_the_page_in_a_box() -> None:
    seen: list[str] = []
    console = Console(record=True, width=120)

    print_session_help(console, show=lambda title, body: seen.append(title))

    assert seen == ["UnboundCode session help"]
    assert console.export_text() == ""


def test_plain_input_is_not_consumed() -> None:
    console = Console(record=True, width=120)
    assert not handle_command_help("/clear", console)
    assert not handle_command_help("/compaction status", console)
    assert not handle_command_help("help me fix this", console)
    assert console.export_text() == ""


def test_help_arguments_run_mid_turn_without_touching_messages() -> None:
    for text in ("/allow help", "/compaction help", "/swarm help", "/help models"):
        assert busy_disposition(text) == (True, ""), text

    agent = SimpleNamespace(
        approval_context=ApprovalContext(), messages=["keep me"]
    )
    console = Console(record=True, width=120)
    assert run_busy_command("/compaction help", agent=agent, console=console) == ""
    assert agent.messages == ["keep me"]
    assert "Checkpoint the context now" in console.export_text()


def test_session_help_points_at_the_per_command_pages() -> None:
    text = _render(lambda console: print_session_help(console))
    assert "/help <command>" in text
    assert "/<command> help" in text
    assert "unboundcode <command> --help" in text


def test_details_cover_exactly_the_documented_session_commands() -> None:
    documented = {usage.split()[0] for usage, _purpose in SESSION_COMMANDS}
    assert set(COMMAND_DETAILS) == documented

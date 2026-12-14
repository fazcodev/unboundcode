"""Stuck detection: repetition during productive work must not force a stop."""

from __future__ import annotations

from unboundcode.agent.enhanced_loop import EnhancedAgentLoop


def _loop() -> EnhancedAgentLoop:
    loop = EnhancedAgentLoop.__new__(EnhancedAgentLoop)
    loop._recent_tool_calls = []
    loop._stuck_warnings_given = 0
    loop._iterations_without_progress = 0
    loop._stuck_bail_threshold = 3
    return loop


def test_using_one_tool_repeatedly_during_productive_work_is_not_stuck() -> None:
    loop = _loop()
    for index in range(8):
        loop._track_tool_call("file_read", {"path": f"src/module_{index}.py"})
        # Every call succeeded, so this turn is making progress.
        loop._iterations_without_progress = 0

    assert loop._detect_stuck(1) is None
    assert loop._stuck_warnings_given == 0


def test_repeated_identical_failing_calls_still_escalate_to_bail() -> None:
    loop = _loop()
    loop._track_tool_call("file_read", {"path": "app.py"})
    for _ in range(3):
        loop._track_tool_call("bash_execute", {"command": "pytest -q"})
        loop._iterations_without_progress = 1

    assert loop._detect_stuck(1)  # warning
    assert loop._detect_stuck(2)  # warning
    assert loop._detect_stuck(3) == "BAIL"

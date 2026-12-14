"""Tool-call parsing, aliasing, coercion, and the one-retry rule."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from unboundcode.tools.repair import (
    InvalidToolArguments,
    RetryTracker,
    canonical_tool_name,
    parse_arguments,
    validate_arguments,
)


def test_parse_direct_json():
    assert parse_arguments('{"path": "a.py"}') == {"path": "a.py"}


def test_parse_code_fence_and_prose():
    raw = 'Sure, here you go:\n```json\n{"path": "a.py", "content": "x"}\n```'
    assert parse_arguments(raw)["path"] == "a.py"


def test_parse_trailing_comma_and_comments():
    raw = '{// comment\n "path": "a.py",\n "content": "x",\n}'
    assert parse_arguments(raw) == {"path": "a.py", "content": "x"}


def test_parse_literal_newlines_in_string():
    raw = '{"path": "a.py", "content": "line one\nline two"}'
    assert parse_arguments(raw)["content"] == "line one\nline two"


def test_parse_unbalanced_closer():
    assert parse_arguments('{"path": "a.py"') == {"path": "a.py"}


def test_parse_garbage_raises():
    with pytest.raises(InvalidToolArguments):
        parse_arguments("this is not json at all")


def test_validate_union_type_items():
    """Union item types (memory ids: integer|string) reject garbage items."""
    schema = {
        "properties": {
            "ids": {"type": "array", "items": {"type": ["integer", "string"]}}
        }
    }
    assert validate_arguments({"ids": [1, "abc"]}, schema) == []
    problems = validate_arguments({"ids": [{"x": 1}]}, schema)
    assert any("items" in p for p in problems)


def test_validate_numeric_ranges():
    """Declared minimum/maximum are enforced (importance, confidence, depth)."""
    schema = {
        "properties": {
            "importance": {"type": "integer", "minimum": 1, "maximum": 5},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        }
    }
    assert validate_arguments({"importance": 3, "confidence": 0.5}, schema) == []
    problems = validate_arguments({"importance": 9, "confidence": 1.5}, schema)
    assert len(problems) == 2
    problems = validate_arguments({"importance": 0}, schema)
    assert any("at least" in p for p in problems)


def test_tool_aliases_case_and_separator_insensitive():
    assert canonical_tool_name("Read") == "file_read"
    assert canonical_tool_name("read_file") == "file_read"
    assert canonical_tool_name("str-replace") == "file_edit"
    assert canonical_tool_name("Grep") == "file_grep"
    assert canonical_tool_name("ls") == "directory_list"
    assert canonical_tool_name("unknown-tool") is None


def test_normalize_call_aliases_and_coercion():
    from unboundcode.tools.file import FileReadTool
    from unboundcode.tools.repair import normalize_tool_call

    tools = {"file_read": FileReadTool()}
    name, args, repairs = normalize_tool_call(
        "read_file",
        {"file_path": "a.py", "start_line": "10", "bogus": 1},
        tools,
    )
    assert name == "file_read"
    assert args["path"] == "a.py"
    assert args["start_line"] == 10
    assert "bogus" not in args
    assert any(repair.startswith("tool:") for repair in repairs)
    assert any(repair.startswith("arg:") for repair in repairs)


def test_query_survives_for_tools_that_define_it():
    from unboundcode.tools.repair import normalize_tool_call
    from unboundcode.tools.web import WebSearchTool

    tool = WebSearchTool()
    name, args, repairs = normalize_tool_call(
        tool.name, {"query": "python asyncio"}, {tool.name: tool}
    )

    assert name == "web_search"
    assert args == {"query": "python asyncio"}
    assert repairs == []


def test_query_still_aliases_to_pattern_for_grep():
    from unboundcode.tools.file import FileGrepTool
    from unboundcode.tools.repair import normalize_tool_call

    _name, args, repairs = normalize_tool_call(
        "grep", {"query": "needle", "path": "."}, {"file_grep": FileGrepTool()}
    )

    assert args["pattern"] == "needle"
    assert "query" not in args
    assert "arg:query->pattern" in repairs


def test_coercion_never_changes_meaning():
    from unboundcode.tools.file import FileReadTool
    from unboundcode.tools.repair import normalize_arguments

    _args, repairs = normalize_arguments(
        {"path": "a.py", "start_line": "01"},
        FileReadTool().parameters,
    )
    # "01" must stay a string, not become 1.
    assert not any(repair == "coerce:start_line" for repair in repairs)


def test_one_corrected_retry_then_final():
    tracker = RetryTracker()
    tracker.begin_turn()
    assert tracker.note_validation_failure("file_edit") is True
    assert tracker.note_validation_failure("file_edit") is False


def test_per_turn_repair_cap():
    tracker = RetryTracker()
    tracker.begin_turn()
    assert tracker.note_repairs(2) is True
    assert tracker.note_repairs(2) is False


def test_invalid_arguments_include_the_schema_hint():
    from unboundcode.config import get_settings
    from unboundcode.tools.execution import ToolExecutor
    from unboundcode.tools.file import FileReadTool

    executor = ToolExecutor(get_settings())
    result = executor.invalid_arguments_result(
        "path is required", "file_read", tool=FileReadTool()
    )
    assert result.success is False
    assert result.metadata["code"] == "INVALID_ARGUMENT"
    assert "Expected parameters" in (result.error or "")
    assert '"path"' in (result.error or "")


def test_begin_turn_resets_retries():
    tracker = RetryTracker()
    tracker.note_validation_failure("x")
    tracker.note_validation_failure("x")
    tracker.begin_turn()
    assert tracker.note_validation_failure("x") is True


def test_second_validation_failure_blocks_further_execution():
    from unboundcode.config import get_settings
    from unboundcode.tools.base import Tool, ToolResult
    from unboundcode.tools.execution import ToolExecutor

    class InvalidTool(Tool):
        name = "invalid_tool"
        description = "always invalid"
        parameters = {"type": "object", "properties": {}}
        calls = 0

        async def execute(self, **kwargs):
            type(self).calls += 1
            return ToolResult(
                success=False,
                output="",
                error="bad arguments",
                metadata={"code": "INVALID_ARGUMENT"},
            )

    executor = ToolExecutor(get_settings())
    call = SimpleNamespace(id="retry-1", name="invalid_tool", arguments={})

    first = asyncio.run(executor.execute(InvalidTool(), call))
    second = asyncio.run(executor.execute(InvalidTool(), call))
    third = asyncio.run(executor.execute(InvalidTool(), call))

    assert first.metadata["retry_allowed"] is True
    assert second.metadata["retry_allowed"] is False
    assert second.metadata["retry_exhausted"] is True
    assert third.metadata["retry_exhausted"] is True
    assert InvalidTool.calls == 2

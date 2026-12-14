"""Regression tests for repair-audit fixes 3-8.

3. "offset" must not alias to start_line (byte-offset semantics on paging
   tools vs line numbers on file_read).
4. Audit TOOL_REQUEST must log argument shapes, never values.
5. _coerce must handle union types like the validator does.
6. RetryTracker keys failures by (tool, argument-shape signature).
7. Bare "stat" must not alias to file_stat (ambiguous with process_status).
8. Repair-cap rejection must not also burn a validation-failure slot.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from unboundcode.config import Settings
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import ToolExecutor, redact_arguments
from unboundcode.tools.repair import (
    RetryTracker,
    _coerce,
    call_signature,
    canonical_tool_name,
    normalize_arguments,
)

# ── 3: offset alias removed ──────────────────────────────────────────────────


def test_offset_not_aliased_to_start_line() -> None:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
        },
    }
    normalized, repairs = normalize_arguments({"path": "f", "offset": 5}, schema)
    assert "start_line" not in normalized
    assert "offset" not in normalized  # dropped as unknown, not remapped
    assert not any("offset->start_line" in r for r in repairs)


def test_line_start_alias_still_works() -> None:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "start_line": {"type": "integer"},
        },
    }
    normalized, repairs = normalize_arguments(
        {"path": "f", "line_start": 7}, schema
    )
    assert normalized["start_line"] == 7
    assert "arg:line_start->start_line" in repairs


# ── 7: stat alias removed ────────────────────────────────────────────────────


def test_stat_is_not_an_alias() -> None:
    tools = {"file_stat": object(), "process_status": object()}
    # Unknown name -> InvalidToolArguments path returns the name unchanged
    # only when it IS a tool; "stat" is neither a tool nor an alias now.
    try:
        result = canonical_tool_name("stat", tools)
    except Exception:
        result = None
    assert result != "file_stat"


def test_file_info_alias_still_works() -> None:
    tools = {"file_stat": object()}
    assert canonical_tool_name("file_info", tools) == "file_stat"


# ── 5: union coercion ────────────────────────────────────────────────────────


def test_union_integer_string_coerces() -> None:
    schema = {"type": ["integer", "string"]}
    coerced = _coerce("42", schema)
    assert coerced == 42
    assert isinstance(coerced, int)


def test_union_leaves_non_numeric_string() -> None:
    schema = {"type": ["integer", "string"]}
    assert _coerce("abc", schema) == "abc"


def test_union_string_first_does_not_force_string() -> None:
    # Member order: integer listed second still coerces numeric strings.
    schema = {"type": ["string", "integer"]}
    assert _coerce("42", schema) == 42


def test_normalize_coerces_union_id() -> None:
    schema = {
        "type": "object",
        "properties": {"id": {"type": ["integer", "string"]}},
    }
    normalized, _ = normalize_arguments({"id": "17"}, schema)
    assert normalized["id"] == 17


# ── 6: signature-keyed retries ───────────────────────────────────────────────


def test_signature_is_keys_only() -> None:
    assert call_signature({"b": 1, "a": "secret"}) == "a,b"
    assert call_signature({}) == ""
    assert call_signature(None) == ""


def test_retry_tracker_keys_by_signature() -> None:
    tracker = RetryTracker()
    tracker.begin_turn()
    # Shape A fails twice -> blocked for shape A only.
    assert tracker.note_validation_failure("file_read", "path") is True
    assert tracker.note_validation_failure("file_read", "path") is False
    assert tracker.is_blocked("file_read", "path") is True
    # Shape B (different keys) is a different mistake: still gets its retry.
    assert tracker.is_blocked("file_read", "path,start_line") is False
    assert tracker.note_validation_failure("file_read", "path,start_line") is True


def test_retry_tracker_clear_is_signature_scoped() -> None:
    tracker = RetryTracker()
    tracker.begin_turn()
    tracker.note_validation_failure("t", "a")
    tracker.note_validation_failure("t", "a")
    tracker.note_validation_failure("t", "b")
    tracker.clear("t", "a")
    assert tracker.is_blocked("t", "a") is False
    # Shape b still has its one failure recorded.
    assert tracker.note_validation_failure("t", "b") is False


def test_retry_tracker_legacy_single_arg_still_works() -> None:
    tracker = RetryTracker()
    tracker.begin_turn()
    assert tracker.note_validation_failure("file_edit") is True
    assert tracker.note_validation_failure("file_edit") is False
    assert tracker.is_blocked("file_edit") is True


# ── 4: audit redaction ───────────────────────────────────────────────────────


def test_redact_arguments_never_leaks_values() -> None:
    args = {
        "command": "curl -H 'Authorization: Bearer SECRET' https://x",
        "url": "https://api.example.test/key=SECRET2",
        "count": 3,
        "flag": True,
        "items": [1, 2, 3],
        "nested": {"token": "SECRET3"},
        "nothing": None,
    }
    redacted = redact_arguments(args)
    blob = repr(redacted)
    assert "SECRET" not in blob
    assert redacted["command"] == {"type": "str", "len": len(args["command"])}
    assert redacted["count"] == 3
    assert redacted["flag"] is True
    assert redacted["items"] == {"type": "list", "len": 3}
    assert redacted["nested"] == {"type": "dict", "keys": ["token"]}
    assert redacted["nothing"] is None


def test_redact_arguments_non_dict() -> None:
    assert redact_arguments(None) == {"arguments_type": "NoneType"}
    assert redact_arguments("x") == {"arguments_type": "str"}


# ── 8: repair-cap rejection does not burn a validation slot ─────────────────


class _EchoTool(Tool):
    @property
    def name(self) -> str:
        return "echo_tool"

    @property
    def description(self) -> str:
        return "Echoes its argument."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="ok")


def test_repair_cap_rejection_skips_failure_count(tmp_path) -> None:
    settings = Settings(config_dir=str(tmp_path))
    executor = ToolExecutor(settings, roots=[tmp_path])
    executor.retry.begin_turn()
    # Exhaust the per-turn repair budget (cap is 3).
    assert executor.retry.note_repairs(3) is True

    tool = _EchoTool()
    call = SimpleNamespace(id="c1", name="echo_tool", arguments={"path": "x"})
    result = asyncio.run(
        executor.execute(tool, call, repairs=["arg:filepath->path"])
    )
    assert not result.success
    assert "repair limit" in (result.error or "")
    # The rejection must NOT have recorded a validation failure: the same
    # shape still gets its one corrected retry afterwards.
    assert executor.retry.is_blocked("echo_tool", "path") is False
    assert executor.retry.note_validation_failure("echo_tool", "path") is True

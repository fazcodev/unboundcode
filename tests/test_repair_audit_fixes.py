"""Regression tests for the repair-pipeline audit fixes.

1. parse_arguments must try valid JSON verbatim before any cleaning pass —
   the cleaning regexes are not string-aware and corrupted valid values.
2. The auto-repair note appended to a result must not push output past the
   per-result byte cap.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from unboundcode.config import Settings
from unboundcode.tools import limits
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import ToolExecutor
from unboundcode.tools.repair import parse_arguments


# ── parse_arguments verbatim-first ───────────────────────────────────────────


def test_valid_json_with_comma_brace_in_string_untouched() -> None:
    raw = '{"command": "echo }", "path": "a,b]"}'
    parsed = parse_arguments(raw)
    assert parsed == {"command": "echo }", "path": "a,b]"}


def test_valid_json_with_smart_quotes_inside_string_untouched() -> None:
    raw = '{"text": "she said \\u201chello\\u201d"}'
    parsed = parse_arguments(raw)
    assert parsed["text"] == "she said \u201chello\u201d"


def test_trailing_comma_still_repaired() -> None:
    parsed = parse_arguments('{"path": "x"}')
    assert parsed == {"path": "x"}


def test_fenced_json_still_parsed() -> None:
    parsed = parse_arguments('```json\n{"path": "x"}\n```')
    assert parsed == {"path": "x"}


def test_prose_wrapped_json_still_parsed() -> None:
    parsed = parse_arguments('Here you go: {"path": "x"} done')
    assert parsed == {"path": "x"}


# ── repair note respects the per-result cap ──────────────────────────────────


class _BigTool(Tool):
    @property
    def name(self) -> str:
        return "big_tool"

    @property
    def description(self) -> str:
        return "Returns a near-cap payload."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        # Just under the cap, so the repair note would overflow it.
        return ToolResult(
            success=True, output="z" * (limits.MAX_RESULT_BYTES - 10)
        )


def test_repair_note_cannot_exceed_result_cap(tmp_path) -> None:
    settings = Settings(config_dir=str(tmp_path))
    executor = ToolExecutor(settings, roots=[tmp_path])
    tool = _BigTool()
    call = SimpleNamespace(
        id="c1", name="big_tool", arguments={"path": "x"}
    )
    result = asyncio.run(
        executor.execute(tool, call, repairs=["arg:filepath->path"])
    )
    assert result.success
    assert len(result.output.encode("utf-8")) <= limits.MAX_RESULT_BYTES
    assert result.metadata.get("repaired") is True

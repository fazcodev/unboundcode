"""Read-only batch tool.

One call replaces several reads/searches. The permission gate authorizes every
sub-call with that sub-operation's capability, so a batch cannot smuggle a
write.
"""

from __future__ import annotations

from typing import Any

from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import get_tool_executor


class BatchReadTool(Tool):
    """Run several read-only operations in one call."""

    @property
    def name(self) -> str:
        return "batch_read"

    @property
    def description(self) -> str:
        return (
            "Run up to 16 read-only operations in one call: read, list, glob, grep, "
            "stat. Prefer this over several separate read/search calls when you "
            "already know what you need. Results are returned in request order and "
            "each is capped. Writes and shell commands are not allowed."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "calls": {
                    "type": "array",
                    "description": "Read-only calls to run in order",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {
                                "type": "string",
                                "enum": ["read", "list", "glob", "grep", "stat"],
                                "description": "Read-only operation",
                            },
                            "args": {
                                "type": "object",
                                "description": "Arguments for the operation",
                            },
                        },
                        "required": ["op"],
                    },
                }
            },
            "required": ["calls"],
        }

    async def execute(self, calls: list[dict[str, Any]], **kwargs: Any) -> ToolResult:
        return await get_tool_executor().call_for_tool("batch_read", {"calls": calls})

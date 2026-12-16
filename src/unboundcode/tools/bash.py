"""Shell execution tool backed by the shared tool runtime."""

from __future__ import annotations

from typing import Any

from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import get_tool_executor


class BashExecuteTool(Tool):
    """Execute shell commands with bounded output and truthful status."""

    @property
    def name(self) -> str:
        return "bash_execute"

    @property
    def description(self) -> str:
        return (
            "Execute a shell command and return its output. Output is capped at 128 KiB. "
            "A timeout is always reported as a failure. For long-running commands such "
            "as servers, set background=true explicitly; the result then reports only "
            "that the process started and where its log is."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to execute",
                },
                "working_directory": {
                    "type": "string",
                    "description": "Directory to run the command in (optional)",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (default 60, max 600)",
                },
                "background": {
                    "type": "boolean",
                    "description": "Start the command detached and return immediately",
                },
                "max_output_bytes": {
                    "type": "integer",
                    "description": "Lower the combined output cap for this call",
                },
                "env": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Exact environment variable names the command needs "
                        "from the user's shell (for example ['AWS_PROFILE']). "
                        "The user gets a manual y/n prompt; it is never "
                        "auto-approved and lasts for this command only."
                    ),
                },
            },
            "required": ["command"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    @property
    def timeout_seconds(self) -> float | None:
        # The shell has its own per-call timeout (default 60s, max 600s);
        # the executor cap only guards a hung runtime call.
        return 660.0

    async def execute(
        self,
        command: str,
        working_directory: str | None = None,
        timeout: int = 60,
        background: bool = False,
        max_output_bytes: int | None = None,
        env: list[str] | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {
            "command": command,
            "timeout": timeout,
            "background": bool(background),
        }
        if working_directory:
            args["working_directory"] = working_directory
        if max_output_bytes is not None:
            args["max_output_bytes"] = max_output_bytes
        if env:
            args["env"] = list(env)
        return await get_tool_executor().call_for_tool("bash_execute", args)

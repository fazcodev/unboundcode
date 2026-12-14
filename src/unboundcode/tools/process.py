"""Background process status and stop tools."""

from __future__ import annotations

from typing import Any

from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import get_tool_executor


class ProcessStatusTool(Tool):
    """Check whether a background process is still running."""

    @property
    def name(self) -> str:
        return "process_status"

    @property
    def description(self) -> str:
        return (
            "Check a background process started by bash_execute. Reports whether the "
            "PID is alive and shows the tail of its log. It never infers success or "
            "failure from the process being gone."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pid": {
                    "type": "integer",
                    "description": "Process ID returned by a background start",
                },
                "log_path": {
                    "type": "string",
                    "description": "Log path returned by the background start (optional)",
                },
            },
            "required": ["pid"],
        }

    async def execute(
        self,
        pid: int,
        log_path: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {"pid": pid}
        if log_path:
            args["log_path"] = log_path
        return await get_tool_executor().call_for_tool("process_status", args)


class ProcessStopTool(Tool):
    """Stop a background process started by this runtime."""

    @property
    def name(self) -> str:
        return "process_stop"

    @property
    def description(self) -> str:
        return (
            "Stop a background process started by bash_execute, killing it and its "
            "child processes. Only PIDs recorded by this runtime are accepted, so it "
            "cannot target unrelated processes. Use it to shut down a server or watcher "
            "you started; check the result with process_status."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pid": {
                    "type": "integer",
                    "description": "Process ID returned by a background start",
                },
            },
            "required": ["pid"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(self, pid: int, **kwargs: Any) -> ToolResult:
        return await get_tool_executor().call_for_tool("process_stop", {"pid": pid})


class ProcessListTool(Tool):
    """List background processes this runtime started."""

    @property
    def name(self) -> str:
        return "process_list"

    @property
    def description(self) -> str:
        return (
            "List background processes started by bash_execute in this runtime, "
            "with each PID, whether it is still running, and its log path. "
            "Use process_status for one PID and process_logs for a log tail."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
        }

    async def execute(self, **kwargs: Any) -> ToolResult:
        return await get_tool_executor().call_for_tool("process_list", {})


class ProcessLogsTool(Tool):
    """Read the tail of a background process log."""

    @property
    def name(self) -> str:
        return "process_logs"

    @property
    def description(self) -> str:
        return (
            "Read the tail of a background process log, by PID or by an explicit "
            "log_path inside the runtime log directory. Returns at most the "
            "configured byte cap."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pid": {
                    "type": "integer",
                    "description": "Process ID returned by a background start",
                },
                "log_path": {
                    "type": "string",
                    "description": "Log path inside the runtime log directory (optional)",
                },
                "max_bytes": {
                    "type": "integer",
                    "description": "Maximum bytes of tail to return (optional)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Byte offset from the start of the log "
                    "(optional). When set, pages forward from there instead "
                    "of returning the tail; use the next offset from a "
                    "truncated result to continue.",
                },
            },
        }

    async def execute(
        self,
        pid: int | None = None,
        log_path: str | None = None,
        max_bytes: int | None = None,
        offset: int | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {}
        if pid is not None:
            args["pid"] = pid
        if log_path:
            args["log_path"] = log_path
        if max_bytes is not None:
            args["max_bytes"] = max_bytes
        if offset is not None:
            args["offset"] = offset
        return await get_tool_executor().call_for_tool("process_logs", args)

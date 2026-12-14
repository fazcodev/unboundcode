"""Tools module for UnboundCode."""

from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.bash import BashExecuteTool
from unboundcode.tools.batch import BatchReadTool
from unboundcode.tools.browser import BrowserTool
from unboundcode.tools.checkpoint import (
    CheckpointCreateTool,
    CheckpointListTool,
    CheckpointRestoreTool,
)
from unboundcode.tools.file import (
    DirectoryListTool,
    FileDeleteTool,
    FileEditTool,
    FileGlobTool,
    FileGrepTool,
    FileMoveTool,
    FileReadTool,
    FileStatTool,
    FileWriteTool,
)
from unboundcode.tools.git import GitTool
from unboundcode.tools.memory import (
    MemoryConfirmTool,
    MemoryForgetTool,
    MemoryGetTool,
    MemoryRelatedTool,
    MemorySaveTool,
    MemorySearchTool,
    MemorySupersedeTool,
)
from unboundcode.tools.notify import NotifyOwnerTool
from unboundcode.tools.process import (
    ProcessListTool,
    ProcessLogsTool,
    ProcessStatusTool,
    ProcessStopTool,
)
from unboundcode.tools.web import WebFetchTool, WebSearchTool


def get_default_tools() -> list[Tool]:
    """Get the default set of tools."""
    # Lazy import to avoid circular dependency
    from unboundcode.agent.subagent import SubagentTool

    tools: list[Tool] = [
        FileReadTool(),
        FileStatTool(),
        FileWriteTool(),
        FileEditTool(),
        FileDeleteTool(),
        FileMoveTool(),
        FileGlobTool(),
        FileGrepTool(),
        DirectoryListTool(),
        BatchReadTool(),
        BashExecuteTool(),
        ProcessStatusTool(),
        ProcessStopTool(),
        ProcessListTool(),
        ProcessLogsTool(),
        WebFetchTool(),
        WebSearchTool(),
        BrowserTool(),
        MemorySearchTool(),
        MemoryGetTool(),
        MemorySaveTool(),
        MemorySupersedeTool(),
        MemoryConfirmTool(),
        MemoryRelatedTool(),
        MemoryForgetTool(),
        GitTool(),
        SubagentTool(),
        NotifyOwnerTool(),
    ]
    try:
        from unboundcode.config import get_settings

        if get_settings().checkpoint.enabled:
            tools.extend(
                [CheckpointCreateTool(), CheckpointListTool(), CheckpointRestoreTool()]
            )
    except Exception:
        # A malformed user config must not remove the core tool set.
        pass
    return tools


__all__ = [
    "Tool",
    "ToolResult",
    "FileReadTool",
    "FileStatTool",
    "FileWriteTool",
    "FileEditTool",
    "FileDeleteTool",
    "FileMoveTool",
    "FileGlobTool",
    "FileGrepTool",
    "DirectoryListTool",
    "BatchReadTool",
    "BashExecuteTool",
    "ProcessStatusTool",
    "ProcessStopTool",
    "ProcessListTool",
    "ProcessLogsTool",
    "WebFetchTool",
    "WebSearchTool",
    "BrowserTool",
    "MemorySearchTool",
    "MemoryGetTool",
    "MemorySaveTool",
    "MemorySupersedeTool",
    "MemoryConfirmTool",
    "MemoryRelatedTool",
    "MemoryForgetTool",
    "GitTool",
    "NotifyOwnerTool",
    "CheckpointCreateTool",
    "CheckpointListTool",
    "CheckpointRestoreTool",
    "get_default_tools",
]

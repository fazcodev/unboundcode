"""File system tools backed by the shared tool runtime.

Names, descriptions, and parameter names are unchanged. Optional parameters
are additive. Read hashes are cached so a write or edit can prove the model saw
the current file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import get_tool_executor


_READ_CACHE: dict[str, str] = {}


def _cache_key(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def remember_read(path: str, digest: str | None) -> None:
    """Record the hash returned by a successful read."""
    if digest:
        _READ_CACHE[_cache_key(path)] = digest


def cached_read_hash(path: str) -> str | None:
    """Return the hash of the last read of ``path`` in this process."""
    return _READ_CACHE.get(_cache_key(path))


def clear_read_cache() -> None:
    """Drop all cached read hashes (tests and session reset)."""
    _READ_CACHE.clear()


class FileReadTool(Tool):
    """Read the contents of a file."""

    @property
    def name(self) -> str:
        return "file_read"

    @property
    def description(self) -> str:
        return (
            "Read the contents of a file, optionally a line range. Results are capped "
            "at 2,000 lines and 512 KiB; use start_line with the returned "
            "next_start_line to continue. The result includes a hash for safe edits."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the file to read",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Starting line number (1-indexed, optional)",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Ending line number (1-indexed, inclusive, optional)",
                },
                "numbered": {
                    "type": "boolean",
                    "description": "Prefix each line with its line number (optional)",
                },
                "max_bytes": {
                    "type": "integer",
                    "description": "Lower the byte cap for this read (optional)",
                },
            },
            "required": ["path"],
        }

    async def execute(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        numbered: bool = False,
        max_bytes: int | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {"path": path}
        if start_line is not None:
            args["start_line"] = start_line
        if end_line is not None:
            args["end_line"] = end_line
        if numbered:
            args["numbered"] = True
        if max_bytes is not None:
            args["max_bytes"] = max_bytes

        result = await get_tool_executor().call_for_tool("file_read", args)
        if result.success:
            # The executor owns the session read-hash cache; mirror it here so
            # direct tool.execute() callers (tests, embeddings) see the same
            # hash the executor would inject.
            remember_read(path, result.metadata.get("hash"))
        return result


class FileStatTool(Tool):
    """Report file metadata and the current content hash."""

    @property
    def name(self) -> str:
        return "file_stat"

    @property
    def description(self) -> str:
        return (
            "Show metadata for a file or directory: type, size, modification time, "
            "and for a file its current hash. Use it to confirm a file exists or to "
            "check whether it changed before writing."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the file or directory",
                },
            },
            "required": ["path"],
        }

    async def execute(self, path: str, **kwargs: Any) -> ToolResult:
        result = await get_tool_executor().call_for_tool("file_stat", {"path": path})
        if result.success:
            remember_read(path, result.metadata.get("hash"))
        return result


class FileWriteTool(Tool):
    """Write content to a file."""

    @property
    def name(self) -> str:
        return "file_write"

    @property
    def description(self) -> str:
        return (
            "Create a new file or overwrite an existing file with the given content. "
            "Parent directories are created. Overwriting requires a prior read "
            "(the hash is supplied automatically) or overwrite=true. Writes are "
            "atomic and blocked if the new content looks like a secret."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the file to write",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file",
                },
                "expected_hash": {
                    "type": "string",
                    "description": "Hash returned by a prior read (injected automatically)",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Overwrite without a prior read (optional)",
                },
                "allow_secret": {
                    "type": "boolean",
                    "description": "Allow content that looks like a secret (requires approval)",
                },
                "create_dirs": {
                    "type": "boolean",
                    "description": "Create parent directories (default true)",
                },
            },
            "required": ["path", "content"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        path: str,
        content: str,
        expected_hash: str | None = None,
        overwrite: bool = False,
        allow_secret: bool = False,
        create_dirs: bool = True,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {
            "path": path,
            "content": content,
            "overwrite": bool(overwrite),
            "allow_secret": bool(allow_secret),
            "create_dirs": bool(create_dirs),
        }
        digest = expected_hash or cached_read_hash(path)
        if digest:
            args["expected_hash"] = digest

        result = await get_tool_executor().call_for_tool("file_write", args)
        if result.success:
            remember_read(path, result.metadata.get("hash"))
        return result


class FileEditTool(Tool):
    """Edit an existing file by replacing content."""

    @property
    def name(self) -> str:
        return "file_edit"

    @property
    def description(self) -> str:
        return (
            "Edit an existing file by finding and replacing text. The match is unique "
            "and tolerant of indentation/whitespace drift; the result reports whether "
            "it was exact. Read the file first: edits require the hash from that read. "
            "Content that looks like a secret is blocked unless allow_secret=true "
            "(which requires approval)."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the file to edit",
                },
                "old_content": {
                    "type": "string",
                    "description": "The content to find and replace",
                },
                "new_content": {
                    "type": "string",
                    "description": "The content to replace it with",
                },
                "expected_hash": {
                    "type": "string",
                    "description": "Hash returned by a prior read (injected automatically)",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "Replace every unique match instead of rejecting ambiguity",
                },
                "allow_secret": {
                    "type": "boolean",
                    "description": "Allow content that looks like a secret (requires approval)",
                },
            },
            "required": ["path", "old_content", "new_content"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        path: str,
        old_content: str,
        new_content: str,
        expected_hash: str | None = None,
        replace_all: bool = False,
        allow_secret: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        digest = expected_hash or cached_read_hash(path)

        args: dict[str, Any] = {
            "path": path,
            "old_content": old_content,
            "new_content": new_content,
            "replace_all": bool(replace_all),
            "allow_secret": bool(allow_secret),
        }
        if digest:
            args["expected_hash"] = digest

        result = await get_tool_executor().call_for_tool("file_edit", args)
        if result.success:
            remember_read(path, result.metadata.get("hash"))
        return result


class FileGlobTool(Tool):
    """Find files matching a glob pattern."""

    @property
    def name(self) -> str:
        return "file_glob"

    @property
    def description(self) -> str:
        return (
            "Find files matching a glob pattern. Use patterns like '**/*.py'. "
            "Respects .gitignore and generated directories; results are capped at 300. "
            "When truncated, call again with offset set to the returned next_offset."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern (e.g., '**/*.py', 'src/**/*.ts')",
                },
                "directory": {
                    "type": "string",
                    "description": "Base directory to search in (defaults to current directory)",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default 300)",
                },
                "include_ignored": {
                    "type": "boolean",
                    "description": "Include git-ignored files (optional)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Resume offset from a truncated result (optional)",
                },
            },
            "required": ["pattern"],
        }

    async def execute(
        self,
        pattern: str,
        directory: str = ".",
        max_results: int = 300,
        include_ignored: bool = False,
        offset: int = 0,
        **kwargs: Any,
    ) -> ToolResult:
        return await get_tool_executor().call_for_tool(
            "file_glob",
            {
                "pattern": pattern,
                "directory": directory,
                "max_results": max_results,
                "include_ignored": bool(include_ignored),
                "offset": offset,
            },
        )


class FileGrepTool(Tool):
    """Search for text patterns in files."""

    @property
    def name(self) -> str:
        return "file_grep"

    @property
    def description(self) -> str:
        return (
            "Search for a text or regex pattern in files. Respects .gitignore, skips "
            "binary and generated files, and caps results at 200 matches. When "
            "truncated, call again with cursor set to the returned next_cursor."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Text or regex pattern to search for",
                },
                "path": {
                    "type": "string",
                    "description": "File or directory to search in",
                },
                "file_pattern": {
                    "type": "string",
                    "description": "Glob pattern to filter files (e.g., '*.py')",
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "Whether to ignore case in matching",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results (default 200)",
                },
                "context": {
                    "type": "integer",
                    "description": "Context lines before and after each match (0-5)",
                },
                "include_ignored": {
                    "type": "boolean",
                    "description": "Include git-ignored files (optional)",
                },
                "cursor": {
                    "type": "string",
                    "description": "Resume cursor from a truncated result (optional)",
                },
            },
            "required": ["pattern", "path"],
        }

    async def execute(
        self,
        pattern: str,
        path: str,
        file_pattern: str = "*",
        ignore_case: bool = False,
        max_results: int = 200,
        context: int = 0,
        include_ignored: bool = False,
        cursor: str | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        args: dict[str, Any] = {
            "pattern": pattern,
            "path": path,
            "file_pattern": file_pattern,
            "ignore_case": bool(ignore_case),
            "max_results": max_results,
            "context": context,
            "include_ignored": bool(include_ignored),
        }
        if cursor:
            args["cursor"] = cursor
        return await get_tool_executor().call_for_tool("file_grep", args)


class DirectoryListTool(Tool):
    """List contents of a directory."""

    @property
    def name(self) -> str:
        return "directory_list"

    @property
    def description(self) -> str:
        return (
            "List the contents of a directory, showing files and subdirectories. "
            "One level only; generated directories are skipped. When truncated, "
            "call again with offset set to the returned next_offset."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the directory to list",
                },
                "show_hidden": {
                    "type": "boolean",
                    "description": "Whether to show hidden files (starting with .)",
                },
                "max_entries": {
                    "type": "integer",
                    "description": "Maximum entries to return (default 400)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Resume offset from a truncated result (optional)",
                },
            },
            "required": ["path"],
        }

    async def execute(
        self,
        path: str,
        show_hidden: bool = False,
        max_entries: int = 400,
        offset: int = 0,
        **kwargs: Any,
    ) -> ToolResult:
        return await get_tool_executor().call_for_tool(
            "directory_list",
            {
                "path": path,
                "show_hidden": bool(show_hidden),
                "max_entries": max_entries,
                "offset": offset,
            },
        )


class FileDeleteTool(Tool):
    """Move a file or directory into the recoverable trash."""

    @property
    def name(self) -> str:
        return "file_delete"

    @property
    def description(self) -> str:
        return (
            "Delete a file or directory by moving it into the recoverable trash "
            "(~/.unboundcode/trash) instead of unlinking it. The result reports the "
            "trash path. Trash items older than 30 days are purged at startup and on delete. "
            "Directories require recursive=true. Checkpoint capture runs "
            "before the move, so the deletion is also covered by rollback."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute path to the file or directory to delete",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "Required to delete a directory (optional)",
                },
            },
            "required": ["path"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        path: str,
        recursive: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        return await get_tool_executor().call_for_tool(
            "file_delete",
            {"path": path, "recursive": bool(recursive)},
            capture=True,
        )


class FileMoveTool(Tool):
    """Move or rename a file or directory within the allowed roots."""

    @property
    def name(self) -> str:
        return "file_move"

    @property
    def description(self) -> str:
        return (
            "Move or rename a file or directory. Both paths must be inside the "
            "allowed roots. The destination must not exist unless overwrite=true. "
            "Checkpoint capture covers both paths."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "source": {
                    "type": "string",
                    "description": "Absolute path of the file or directory to move",
                },
                "destination": {
                    "type": "string",
                    "description": "Absolute destination path",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "Replace an existing destination (optional)",
                },
            },
            "required": ["source", "destination"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        source: str,
        destination: str,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        return await get_tool_executor().call_for_tool(
            "file_move",
            {
                "source": source,
                "destination": destination,
                "overwrite": bool(overwrite),
            },
            capture=True,
        )

"""Tool executor routing, read-hash caching, and path resolution tests."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from unboundcode.config import get_settings
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.execution import ToolExecutor, executor_scope


def _settings():
    return get_settings()


class _NativeEcho(Tool):
    name = "native_echo"
    description = "echo"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}}

    async def execute(self, text: str = "") -> ToolResult:
        return ToolResult(success=True, output=text)


def test_executor_routes_native_tools(backend, tmp_path):
    executor = ToolExecutor(_settings(), roots=[tmp_path], log_dir=tmp_path / "logs")
    call = SimpleNamespace(id="n1", name="native_echo", arguments={"text": "hello"})

    result = asyncio.run(executor.execute(_NativeEcho(), call))

    assert result.success
    assert result.output == "hello"


def test_executor_caches_read_hash_for_writes(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    target = tool_repo / "cached.txt"
    target.write_text("before\n", encoding="utf-8")

    read = asyncio.run(executor.call_for_tool("file_read", {"path": str(target)}))
    assert read.success
    write = asyncio.run(
        executor.call_for_tool(
            "file_write", {"path": str(target), "content": "after\n"}
        )
    )
    assert write.success, write.error
    assert target.read_text(encoding="utf-8") == "after\n"


def test_read_cache_is_scoped_to_one_executor(backend, tool_repo):
    first = ToolExecutor(_settings(), roots=[tool_repo], log_dir=tool_repo / "logs")
    second = ToolExecutor(_settings(), roots=[tool_repo], log_dir=tool_repo / "logs")
    target = tool_repo / "session.txt"
    target.write_text("before\n", encoding="utf-8")

    read = asyncio.run(first.call_for_tool("file_read", {"path": str(target)}))
    assert read.success
    write = asyncio.run(
        second.call_for_tool(
            "file_write", {"path": str(target), "content": "after\n"}
        )
    )
    assert write.success is False
    assert write.metadata["code"] == "READ_REQUIRED"


def test_relative_tool_paths_resolve_against_the_session_root(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)

    result = asyncio.run(
        executor.call_for_tool("file_read", {"path": "src/a.py"})
    )

    assert result.success, result.error
    assert "def add" in result.output


def test_glob_skips_ignore_files(backend, tool_repo, executor_for):
    from unboundcode.tools.file import FileGlobTool

    executor_for(tool_repo)
    result = asyncio.run(
        FileGlobTool().execute(
            pattern=".gitignore", directory=str(tool_repo), include_ignored=True
        )
    )
    assert result.success
    assert ".gitignore" not in result.output


def test_file_stat_reports_type_and_hash(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"

    result = asyncio.run(executor.call_for_tool("file_stat", {"path": str(target)}))

    assert result.success, result.error
    assert "type: file" in result.output
    assert "hash: sha256:" in result.output


def test_replace_all_skips_overlapping_matches(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    target = tool_repo / "overlap.txt"
    target.write_text("a\na\na\n", encoding="utf-8")

    read = asyncio.run(executor.call_for_tool("file_read", {"path": str(target)}))
    assert read.success
    edit = asyncio.run(
        executor.call_for_tool(
            "file_edit",
            {
                "path": str(target),
                "old_content": "a\na",
                "new_content": "b",
                "replace_all": True,
            },
        )
    )

    assert edit.success, edit.error
    assert target.read_text(encoding="utf-8") == "b\na\n"


def test_process_stop_kills_a_background_process(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    command = f'"{sys.executable}" -c "import time; time.sleep(60)"'

    start = asyncio.run(
        executor.call_for_tool(
            "bash_execute", {"command": command, "background": True}
        )
    )
    assert start.success, start.error
    pid = start.metadata["status"]["pid"]

    stop = asyncio.run(executor.call_for_tool("process_stop", {"pid": pid}))
    assert stop.success, stop.error
    assert stop.metadata["status"]["alive"] is False

    status = asyncio.run(executor.call_for_tool("process_status", {"pid": pid}))
    assert status.success
    assert "is not running" in status.output


def test_process_stop_refuses_an_unrecorded_pid(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)

    result = asyncio.run(executor.call_for_tool("process_stop", {"pid": 999_999}))

    assert result.success is False
    assert result.metadata["code"] == "PERMISSION_DENIED"


def test_edit_blocks_a_secret_unless_allowed(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    target = tool_repo / "notes.txt"
    target.write_text("value = 1\n", encoding="utf-8")
    read = asyncio.run(executor.call_for_tool("file_read", {"path": str(target)}))
    assert read.success

    secret = 'key = "sk-' + "a" * 24 + '"\n'
    blocked = asyncio.run(
        executor.call_for_tool(
            "file_edit",
            {
                "path": str(target),
                "old_content": "value = 1\n",
                "new_content": secret,
            },
        )
    )
    assert blocked.success is False
    assert blocked.metadata["code"] == "SECRET_DETECTED"

    allowed = asyncio.run(
        executor.call_for_tool(
            "file_edit",
            {
                "path": str(target),
                "old_content": "value = 1\n",
                "new_content": secret,
                "allow_secret": True,
            },
        )
    )
    assert allowed.success, allowed.error


def test_git_runs_in_the_session_root(backend, tool_repo, executor_for):
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    subprocess.run(["git", "init", "-q"], cwd=tool_repo, check=True)
    (tool_repo / "untracked.txt").write_text("x\n", encoding="utf-8")
    executor = executor_for(tool_repo)

    from unboundcode.tools.git import GitTool

    result = asyncio.run(
        executor.execute(
            GitTool(),
            SimpleNamespace(id="git-1", name="git", arguments={"action": "status"}),
        )
    )

    assert result.success, result.error
    assert "untracked.txt" in result.output


def test_batch_read_warms_the_hash_cache(backend, tool_repo, executor_for):
    executor = executor_for(tool_repo)
    target = tool_repo / "batch-cached.txt"
    target.write_text("batched\n", encoding="utf-8")

    batch = asyncio.run(
        executor.call_for_tool(
            "batch_read",
            {"calls": [{"op": "read", "args": {"path": str(target)}}]},
        )
    )
    assert batch.success, batch.error
    write = asyncio.run(
        executor.call_for_tool(
            "file_write", {"path": str(target), "content": "written\n"}
        )
    )
    assert write.success, write.error
    assert target.read_text(encoding="utf-8") == "written\n"

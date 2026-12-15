"""Stale writes, fuzzy edits, secrets, shell timeout, and batch safety."""

from __future__ import annotations

import asyncio
import codecs
import os
import sys
import time
from pathlib import Path

from unboundcode.tools import pyops
from unboundcode.tools.bash import BashExecuteTool
from unboundcode.tools.batch import BatchReadTool
from unboundcode.tools.file import (
    FileEditTool,
    FileGlobTool,
    FileGrepTool,
    FileReadTool,
    FileWriteTool,
)
from unboundcode.tools.process import ProcessStatusTool


def _run(coro):
    return asyncio.run(coro)


def test_write_requires_prior_read(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "existing.txt"
    target.write_text("original\n", encoding="utf-8")

    result = _run(FileWriteTool().execute(path=str(target), content="changed\n"))
    assert result.success is False
    assert result.metadata["code"] == "READ_REQUIRED"
    assert target.read_text(encoding="utf-8") == "original\n"


def test_stale_write_leaves_file_untouched(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "stale.txt"
    target.write_text("first\n", encoding="utf-8")
    read = _run(FileReadTool().execute(path=str(target)))
    assert read.success

    target.write_text("external change\n", encoding="utf-8")
    result = _run(
        FileWriteTool().execute(
            path=str(target),
            content="model change\n",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "FILE_CHANGED_SINCE_READ"
    assert target.read_text(encoding="utf-8") == "external change\n"


def test_secret_blocks_write_and_value_is_absent(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "leak.txt"
    secret = "AKIAIOSFODNN7EXAMPLE"
    result = _run(
        FileWriteTool().execute(path=str(target), content=f"aws = {secret}\n")
    )
    assert result.success is False
    assert result.metadata["code"] == "SECRET_DETECTED"
    assert secret not in (result.output + (result.error or ""))
    assert not target.exists()


def test_edit_requires_read(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"
    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="return a + b",
            new_content="return b + a",
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "READ_REQUIRED"


def test_fuzzy_edit_is_reported(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"
    read = _run(FileReadTool().execute(path=str(target)))
    assert read.success

    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="def add(a, b):\n        return a + b",
            new_content="def add(a, b):\n    return b + a",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success, result.error
    assert result.metadata["match"] in ("indent", "whitespace")
    assert "not an exact byte match" in result.output
    assert "return b + a" in target.read_text(encoding="utf-8")


def test_ambiguous_edit_lists_candidates(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "repeat.txt"
    target.write_text("same\nother\nsame\n", encoding="utf-8")
    read = _run(FileReadTool().execute(path=str(target)))

    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="same",
            new_content="changed",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "AMBIGUOUS_MATCH"
    assert result.metadata["details"]["candidate_lines"] == [1, 3]
    assert target.read_text(encoding="utf-8") == "same\nother\nsame\n"


def test_no_match_returns_hint(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"
    read = _run(FileReadTool().execute(path=str(target)))

    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="totally absent content",
            new_content="replacement",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "MATCH_NOT_FOUND"
    assert result.metadata["details"]["closest_lines"]


def test_empty_file_reads_successfully_with_hash(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "empty.txt"
    target.write_bytes(b"")

    result = _run(FileReadTool().execute(path=str(target)))
    assert result.success, result.error
    assert result.output == ""
    assert result.metadata["lines"] == 0
    assert result.metadata["hash"].startswith("sha256:")


def test_crlf_round_trip(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "crlf.txt"
    # Write CRLF bytes explicitly: the fixture is stored LF in git and only
    # becomes CRLF via Windows autocrlf checkout, so on macOS/Linux runners
    # the copied fixture is LF and this test must not depend on that.
    target.write_bytes(b"first\r\nsecond\r\n")
    read = _run(FileReadTool().execute(path=str(target)))
    assert read.success

    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="first\nsecond",
            new_content="first\nchanged",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success, result.error
    assert result.metadata["match"] == "exact"
    # CRLF round-trips on every platform (the edit tool preserves the
    # file's dominant line ending instead of normalizing to the host's).
    assert target.read_bytes() == b"first\r\nchanged\r\n"


def test_bom_preserved(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "bom.txt"
    read = _run(FileReadTool().execute(path=str(target)))
    assert read.success

    result = _run(
        FileWriteTool().execute(
            path=str(target),
            content="new body\n",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success, result.error
    assert target.read_bytes().startswith(codecs.BOM_UTF8)
    assert b"new body" in target.read_bytes()


def test_edit_secret_blocks_and_value_is_absent(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "edited-secret.txt"
    target.write_text("safe\n", encoding="utf-8")
    read = _run(FileReadTool().execute(path=str(target)))
    assert read.success
    secret = "AKIAIOSFODNN7EXAMPLE"

    result = _run(
        FileEditTool().execute(
            path=str(target),
            old_content="safe",
            new_content=f"aws = {secret}",
            expected_hash=read.metadata["hash"],
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "SECRET_DETECTED"
    assert secret not in (result.output + (result.error or ""))
    assert target.read_text(encoding="utf-8") == "safe\n"


def test_shell_timeout_is_failure(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    command = "ping -n 6 127.0.0.1 > nul" if os.name == "nt" else "sleep 5"
    result = _run(BashExecuteTool().execute(command=command, timeout=1))
    assert result.success is False
    assert result.metadata["code"] == "TIMEOUT"
    assert result.metadata["details"]["status"]["timed_out"] is True
    assert result.metadata["details"]["status"]["exit_code"] is None
    assert result.metadata["status"]["timed_out"] is True


def test_shell_timeout_preserves_partial_output(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    command = (
        "echo BEFORE-TIMEOUT & ping -n 6 127.0.0.1 > nul"
        if os.name == "nt"
        else "echo BEFORE-TIMEOUT; sleep 5"
    )
    result = _run(BashExecuteTool().execute(command=command, timeout=1))
    assert result.success is False
    assert result.metadata["code"] == "TIMEOUT"
    assert "BEFORE-TIMEOUT" in result.output
    assert result.metadata["status"]["timed_out"] is True


def test_timeout_kills_the_process_tree(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    marker = tool_repo / "late-marker.txt"
    if os.name == "nt":
        command = (
            f'start /b cmd /c "ping -n 4 127.0.0.1 >nul & echo late> {marker}" '
            "& ping -n 6 127.0.0.1 >nul"
        )
    else:
        command = f"(sleep 3; printf late > '{marker}') & sleep 6"

    result = _run(BashExecuteTool().execute(command=command, timeout=1))
    assert result.success is False
    assert result.metadata["code"] == "TIMEOUT"

    import time

    time.sleep(4)
    assert not marker.exists(), "a grandchild survived the timeout"


def test_background_start_is_not_success_of_command(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    command = "ping -n 5 127.0.0.1 > nul" if os.name == "nt" else "sleep 4"
    result = _run(BashExecuteTool().execute(command=command, background=True))
    assert result.success is True
    assert "Background process started" in result.output
    assert result.metadata["status"]["started"] is True


def test_background_start_returns_before_command_finishes(
    backend, tool_repo, executor_for
):
    executor_for(tool_repo)
    command = "ping -n 30 127.0.0.1" if os.name == "nt" else "sleep 30"
    started = time.monotonic()
    result = _run(BashExecuteTool().execute(command=command, background=True))
    elapsed = time.monotonic() - started
    assert result.success
    assert elapsed < 3, f"background start blocked for {elapsed:.1f}s"

    pid = result.metadata["status"]["pid"]
    status = _run(
        ProcessStatusTool().execute(
            pid=pid, log_path=result.metadata["log_path"]
        )
    )
    assert status.metadata["status"]["alive"] is True

    # The sidecar lets a later status call find the log without the caller
    # having to remember the path.
    sidecar_status = _run(ProcessStatusTool().execute(pid=pid))
    assert sidecar_status.success
    assert sidecar_status.metadata["log_path"].endswith(".log")
    pyops.kill_tree(pid)


def test_batch_rejects_write(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"
    result = _run(
        BatchReadTool().execute(
            calls=[{"op": "write", "args": {"path": str(target), "content": "x"}}]
        )
    )
    assert result.success is False
    assert result.metadata["code"] == "INVALID_ARGUMENT"
    assert target.read_text(encoding="utf-8").startswith("def add")


def test_batch_returns_reads_in_order(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    target = tool_repo / "src" / "a.py"
    result = _run(
        BatchReadTool().execute(
            calls=[
                {"op": "read", "args": {"path": str(target)}},
                {"op": "grep", "args": {"pattern": "return", "path": str(target)}},
            ]
        )
    )
    assert result.success
    assert result.output.index("[1] read (ok)") < result.output.index("[2] grep (ok)")


def test_env_file_is_denied(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    result = _run(FileReadTool().execute(path=str(tool_repo / ".env")))
    assert result.success is False
    assert result.metadata["code"] in ("PERMISSION_DENIED", "OUTSIDE_ALLOWED_ROOTS")


def test_glob_and_grep_hide_policy_denied_files(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    denied = tool_repo / "private.pem"
    denied.write_text("TOKEN=must-not-leak\n", encoding="utf-8")
    glob = _run(FileGlobTool().execute(pattern="*.pem", directory=str(tool_repo)))
    assert glob.success
    assert "private.pem" not in glob.output
    grep = _run(FileGrepTool().execute(pattern="TOKEN", path=str(tool_repo)))
    assert grep.success
    assert "must-not-leak" not in grep.output


def test_grep_respects_gitignore(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    result = _run(
        FileGrepTool().execute(pattern="IGNORED_MARKER", path=str(tool_repo))
    )
    assert result.success
    assert "ignored_dir" not in result.output
    assert result.output.strip() == "No matches found."


def test_grep_respects_nested_gitignore(backend, tool_repo, executor_for):
    executor_for(tool_repo)
    nested = tool_repo / "nested" / "deep"
    nested.mkdir(parents=True)
    (tool_repo / "nested" / ".gitignore").write_text(
        "secret.txt\n", encoding="utf-8"
    )
    (nested / "secret.txt").write_text("NESTED_MARKER\n", encoding="utf-8")

    result = _run(FileGrepTool().execute(pattern="NESTED_MARKER", path=str(tool_repo)))
    assert result.success
    assert "NESTED_MARKER" not in result.output


def test_background_log_is_capped(tmp_path):
    from unboundcode.tools import pyops

    command = f'"{sys.executable}" -c "print(\'x\' * 5000)"'
    _, meta = _run(
        pyops.shell(
            {"command": command, "background": True},
            cwd=tmp_path,
            caps={"shell_log_bytes": 256},
            policy={"allowed_roots": [str(tmp_path)]},
            log_dir=tmp_path / "logs",
        )
    )

    log = Path(meta["log_path"])
    pid = meta["status"]["pid"]
    for _ in range(100):
        state = pyops.process_status(
            {"pid": pid}, caps={}, log_dir=tmp_path / "logs"
        )[1]["status"]
        if log.exists() and not state["alive"]:
            break
        time.sleep(0.05)

    assert log.stat().st_size <= 256


def _isolate_git_config(monkeypatch, tmp_path: Path) -> None:
    """Keep the developer's real Git config out of ignore-rule tests."""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("", encoding="utf-8")
    empty_ignore = tmp_path / "empty-ignore"
    empty_ignore.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.excludesFile")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(empty_ignore))


def test_git_info_exclude_is_honored(backend, tmp_path, monkeypatch, executor_for):
    repo = tmp_path / "repo"
    (repo / ".git" / "info").mkdir(parents=True)
    (repo / "keep.txt").write_text("needle\n", encoding="utf-8")
    (repo / "secret.txt").write_text("needle\n", encoding="utf-8")
    (repo / ".git" / "info" / "exclude").write_text("secret.txt\n", encoding="utf-8")
    _isolate_git_config(monkeypatch, tmp_path)
    executor_for(repo)

    result = _run(FileGrepTool().execute(pattern="needle", path=str(repo)))

    assert result.success, result.error
    assert "keep.txt" in result.output
    assert "secret.txt" not in result.output


def test_git_global_excludes_are_honored(backend, tmp_path, monkeypatch, executor_for):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "keep.txt").write_text("needle\n", encoding="utf-8")
    (repo / "global.txt").write_text("needle\n", encoding="utf-8")
    ignore_file = tmp_path / "global-ignore"
    ignore_file.write_text("global.txt\n", encoding="utf-8")
    _isolate_git_config(monkeypatch, tmp_path)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.excludesFile")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(ignore_file))
    executor_for(repo)

    result = _run(FileGrepTool().execute(pattern="needle", path=str(repo)))

    assert result.success, result.error
    assert "keep.txt" in result.output
    assert "global.txt" not in result.output

"""Git tool — async subprocess execution with per-action capabilities.

Every action runs through ``asyncio.create_subprocess_exec`` so a slow git
command never blocks the event loop. Arguments are passed as an argv list
(never a shell string), and branch/ref arguments are validated so a value
like ``--upload-pack=touch /tmp/pwned`` cannot be smuggled in as a flag.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

from unboundcode.auth.capabilities import Capability
from unboundcode.provider_env import scrubbed_env
from unboundcode.tools.base import Tool, ToolResult

# Actions that only read repository state.
READ_ACTIONS = {"status", "log", "diff", "show", "blame"}

# branch/ref values must look like refs, never like options.
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_REF_FORBIDDEN = ("..", "//", "@{", "~", "^", ":", "?", "*", "[", "\\")


def _validate_ref(value: str, label: str) -> str | None:
    """Return an error message if a branch/ref argument is unsafe."""
    if not value:
        return f"'{label}' is required"
    if value.startswith("-"):
        return f"'{label}' must not start with '-': {value!r}"
    if any(token in value for token in _REF_FORBIDDEN):
        return f"'{label}' contains forbidden characters: {value!r}"
    if not _REF_RE.match(value):
        return f"'{label}' is not a valid ref: {value!r}"
    return None


def _num(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


async def _run_git(args: list[str], cwd: str, timeout: float) -> tuple[int, str, str]:
    """Run git with an argv list; returns (returncode, stdout, stderr)."""
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=cwd)
    if git is None:
        return 127, "", "git was not found in PATH (or points inside the workspace)"
    # L5: in an untrusted folder, block repository git hooks for agent calls.
    action = args[0] if args else ""
    if action in ("pull", "checkout", "commit", "merge"):
        try:
            from unboundcode.folder_trust import is_folder_trusted

            trusted = is_folder_trusted(cwd)
        except Exception:  # noqa: BLE001 - fail closed for hooks
            trusted = False
        if not trusted:
            empty_hooks = Path.home() / ".unboundcode" / "empty-hooks"
            empty_hooks.mkdir(parents=True, exist_ok=True)
            args = ["-c", f"core.hooksPath={empty_hooks}", *args]
    process = await asyncio.create_subprocess_exec(
        git,
        *args,
        cwd=cwd,
        env=scrubbed_env(allow=("SSH_AUTH_SOCK",)),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        # asyncio.timeout (not wait_for): wait_for can swallow an external
        # cancellation on 3.11 when communicate() finishes at the same moment.
        async with asyncio.timeout(timeout):
            stdout, stderr = await process.communicate()
    finally:
        # Kill on timeout AND on user cancellation. The old code only killed
        # on TimeoutError, so a cancelled turn left the git subprocess running
        # orphaned (e.g. holding .git/index.lock). The shielded wait is
        # best-effort: under external cancellation the await raises again,
        # but the kill already landed and the child watcher reaps the rest.
        if process.returncode is None:
            try:
                process.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.shield(process.wait())
            except Exception:
                pass
    return (
        process.returncode or 0,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


class GitTool(Tool):
    """Git version control operations."""

    @property
    def name(self) -> str:
        return "git"

    @property
    def description(self) -> str:
        return (
            "Git version control: status, log, diff, show, blame, add, "
            "commit, branch, checkout, push, pull. Runs asynchronously; "
            "branch and ref arguments are validated against option injection."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "status",
                        "log",
                        "diff",
                        "show",
                        "blame",
                        "add",
                        "commit",
                        "branch",
                        "checkout",
                        "push",
                        "pull",
                    ],
                    "description": "The git action to perform",
                },
                "message": {
                    "type": "string",
                    "description": "Commit message (for commit action)",
                },
                "branch_name": {
                    "type": "string",
                    "description": "Branch name (for branch/checkout actions)",
                },
                "ref": {
                    "type": "string",
                    "description": "Commit ref or range (for show/blame/diff)",
                },
                "file_path": {
                    "type": "string",
                    "description": "Specific file to operate on (for add/diff/blame)",
                },
                "max_count": {
                    "type": "integer",
                    "description": "Max commits to show (for log, default 20)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line offset into the output (default 0). "
                    "Use the next offset from a truncated result to page "
                    "through long output without re-running the command.",
                },
                "max_lines": {
                    "type": "integer",
                    "description": "Max output lines per call (default 2000, max 10000).",
                },
                "cwd": {
                    "type": "string",
                    "description": "Working directory (set by the executor)",
                },
            },
            "required": ["action"],
        }

    @property
    def timeout_seconds(self) -> float | None:
        return 120.0

    def required_capabilities(self, args: dict[str, Any]) -> list[Capability]:
        action = str(args.get("action", "") or "")
        if action in READ_ACTIONS:
            return [Capability.GIT_READ]
        if action in ("add", "commit"):
            return [Capability.GIT_WRITE]
        if action in ("branch", "checkout"):
            return [Capability.GIT_BRANCH]
        if action == "push":
            return [Capability.GIT_PUSH]
        if action == "pull":
            # Pull mutates the working tree; there is no GIT_PULL capability
            # (matches the gate's mapping in auth/gate.py).
            return [Capability.GIT_WRITE]
        return [Capability.GIT_READ]

    async def execute(self, **kwargs: Any) -> ToolResult:
        action = str(kwargs.get("action", "") or "")
        cwd = str(kwargs.get("cwd") or ".")
        timeout = float(self.timeout_seconds or 120.0)

        # Validate ref-like arguments before building any argv. This is the
        # option-injection guard: a value starting with '-' or containing
        # shell/metacharacters never reaches git.
        branch_name = str(kwargs.get("branch_name") or "")
        ref = str(kwargs.get("ref") or "")
        if action in ("branch", "checkout", "push", "pull") and branch_name:
            error = _validate_ref(branch_name, "branch_name")
            if error:
                return ToolResult(success=False, output="", error=error)
        if action in ("show", "blame", "diff", "log") and ref:
            # A range like HEAD~3..HEAD is legitimate for show/diff; validate
            # each side separately. A lone ref for blame must be a commit.
            sides = ref.split("..") if ".." in ref else [ref]
            for side in sides:
                if side:
                    error = _validate_ref(side, "ref")
                    if error:
                        return ToolResult(success=False, output="", error=error)

        file_path = str(kwargs.get("file_path") or "")
        # Output paging: slice stdout lines here so a huge diff/log/blame can
        # be walked with offset instead of dying at the executor's byte cap
        # with no way forward.
        try:
            page_offset = max(0, int(kwargs.get("offset") or 0))
        except (TypeError, ValueError):
            page_offset = 0
        try:
            page_max = int(kwargs.get("max_lines") or 2000)
        except (TypeError, ValueError):
            page_max = 2000
        page_max = max(1, min(page_max, 10_000))

        def _result(code: int, out: str, err: str, label: str) -> ToolResult:
            return GitTool._result(code, out, err, label, page_offset, page_max)

        try:
            if action == "status":
                code, out, err = await _run_git(
                    ["status", "--porcelain=v1", "-b"], cwd, timeout
                )
                return _result(code, out, err, "git status")

            if action == "log":
                count = max(1, min(_num(kwargs.get("max_count"), 20), 200))
                args = ["log", f"--max-count={count}", "--oneline", "--decorate"]
                if ref:
                    args.append(ref)
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git log")

            if action == "diff":
                args = ["diff", "--stat"]
                if ref:
                    args.append(ref)
                if file_path:
                    args += ["--", file_path]
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git diff")

            if action == "show":
                args = ["show", "--stat"]
                if ref:
                    args.append(ref)
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git show")

            if action == "blame":
                if not file_path:
                    return ToolResult(
                        success=False,
                        output="",
                        error="'file_path' is required for blame",
                    )
                args = ["blame", "--line-porcelain"]
                if ref:
                    args.append(ref)
                args += ["--", file_path]
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git blame")

            if action == "add":
                args = ["add", "--"]
                if file_path:
                    args.append(file_path)
                else:
                    args.append(".")
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git add")

            if action == "commit":
                message = str(kwargs.get("message") or "")
                if not message:
                    return ToolResult(
                        success=False,
                        output="",
                        error="'message' is required for commit",
                    )
                code, out, err = await _run_git(
                    ["commit", "-m", message], cwd, timeout
                )
                return _result(code, out, err, "git commit")

            if action == "branch":
                if branch_name:
                    code, out, err = await _run_git(
                        ["branch", branch_name], cwd, timeout
                    )
                    return _result(code, out, err, "git branch")
                code, out, err = await _run_git(["branch", "-a"], cwd, timeout)
                return _result(code, out, err, "git branch")

            if action == "checkout":
                if not branch_name:
                    return ToolResult(
                        success=False,
                        output="",
                        error="'branch_name' is required for checkout",
                    )
                code, out, err = await _run_git(
                    ["checkout", branch_name], cwd, timeout
                )
                return _result(code, out, err, "git checkout")

            if action == "push":
                args = ["push"]
                if branch_name:
                    args += ["origin", branch_name]
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git push")

            if action == "pull":
                args = ["pull"]
                if branch_name:
                    args += ["origin", branch_name]
                code, out, err = await _run_git(args, cwd, timeout)
                return _result(code, out, err, "git pull")

            return ToolResult(
                success=False,
                output="",
                error=f"Unknown action: {action!r}",
            )
        except asyncio.TimeoutError:
            return ToolResult(
                success=False,
                output="",
                error=f"git {action} timed out after {timeout:g} seconds",
            )
        except FileNotFoundError:
            return ToolResult(
                success=False,
                output="",
                error="git executable not found on PATH",
            )
        except OSError as error:
            return ToolResult(
                success=False,
                output="",
                error=f"git {action} failed to start: {error}",
            )

    @staticmethod
    def _result(
        code: int,
        out: str,
        err: str,
        label: str,
        offset: int = 0,
        max_lines: int = 2000,
    ) -> ToolResult:
        text = out.rstrip("\n")
        lines = text.split("\n") if text else []
        window = lines[offset : offset + max_lines]
        end = offset + len(window)
        truncated = end < len(lines)
        output = "\n".join(window)
        if truncated:
            output += f"\n[... {len(lines) - end} more lines; call again with offset={end}]"
        metadata: dict[str, Any] = {
            "exit_code": code,
            "truncated": truncated,
            "next_offset": end if truncated else None,
            "total_lines": len(lines),
        }
        if code == 0:
            return ToolResult(
                success=True,
                output=output or f"{label}: ok",
                metadata=metadata,
            )
        message = (err or out).strip()
        return ToolResult(
            success=False,
            output=output,
            error=f"{label} failed (exit {code}): {message}",
            metadata=metadata,
        )

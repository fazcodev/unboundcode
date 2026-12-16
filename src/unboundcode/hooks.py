"""Hooks system for pre/post tool execution automation.

Project hooks live in ``<project>/.unboundcode/hooks.yaml`` — a file that
ships with the repository. Running those commands just because a session
started in the folder would let any cloned repo execute shell commands with
the user's environment, so project hooks only run after the project is
trusted for its exact current definitions (the Command Code / Gemini CLI
trusted-folder model, and the same fingerprint pattern as MCP server
confirmations):

- Trust is recorded in ``~/.unboundcode/hook_trust.json``, keyed by the
  project's real path and a hash of the hook definitions. Editing a hook
  changes the fingerprint and requires re-trust.
- ``UNBOUNDCODE_TRUST_PROJECT_HOOKS=1`` trusts the current project for this
  process (the headless/CI equivalent of an interactive ``--trust``).
- Hook processes receive ``scrubbed_env()`` — provider credentials are
  removed. A hook that legitimately needs a variable declares it in
  ``env_passthrough``; provider key names are still never passed through.
- Script hooks must resolve inside the project directory.
- The command guard is applied to every shell segment (split on ``&&``,
  ``||``, ``;``, ``|``), not only to the whole command string.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

_TRUST_ENV_VAR = "UNBOUNDCODE_TRUST_PROJECT_HOOKS"


def hooks_fingerprint(
    hooks: list[dict[str, Any]], project_path: str | Path | None = None
) -> str:
    """Hash hook definitions plus the bytes of each script hook (H3)."""

    root = Path(project_path).resolve() if project_path is not None else None
    enriched: list[Any] = []
    for hook in hooks:
        item = dict(hook)
        script = item.get("script")
        if root is not None and isinstance(script, str) and script:
            candidate = (root / script).resolve()
            try:
                candidate.relative_to(root)
                if candidate.is_file():
                    item["__script_sha256"] = hashlib.sha256(
                        candidate.read_bytes()
                    ).hexdigest()
            except (OSError, ValueError):
                pass
        enriched.append(item)
    body = json.dumps(enriched, sort_keys=True, default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _project_key(project_path: Path) -> str:
    return str(project_path.resolve())


def is_project_trusted(project_path: Path, fingerprint: str) -> bool:
    """True when the person trusted this project for these exact hooks."""

    from unboundcode.folder_trust import is_hook_trusted

    return is_hook_trusted(project_path, fingerprint)


def trust_project(project_path: Path, fingerprint: str) -> None:
    """Record trust for a project and hook fingerprint."""

    from unboundcode.folder_trust import set_hook_trust

    set_hook_trust(project_path, fingerprint)


def forget_project_trust(project_path: Path) -> None:
    """Drop a project's trust entry."""

    from unboundcode.folder_trust import forget_project_trust as _forget

    _forget(project_path)


@dataclass
class Hook:
    """A single hook definition."""

    name: str
    event: str  # "pre_tool" or "post_tool"
    tool_name: str | None = None  # None = all tools
    command: str | None = None  # Shell command to run
    script: str | None = None  # Python script path
    # Environment variable names a hook may explicitly opt into receiving.
    # Provider credential names are filtered out regardless (scrubbed_env).
    env_passthrough: list[str] = field(default_factory=list)


@dataclass
class HooksConfig:
    """Configuration for the hooks system."""

    hooks: list[Hook] = field(default_factory=list)


_SEGMENT_SPLIT = re.compile(r"&&|\|\||[;|]")


class HooksEngine:
    """Engine for executing hooks before/after tool calls.

    Project hooks run only when the project is trusted for the loaded
    definitions (see module docstring). Untrusted hooks are skipped, never
    executed, and ``execute_hooks`` reports the skip so callers can surface
    how to trust the project.
    """

    def __init__(
        self,
        project_path: Path | None = None,
        command_guard: Callable[[str], tuple[bool, str]] | None = None,
    ):
        self.project_path = project_path or Path.cwd()
        self.command_guard = command_guard
        self.config_path = self.project_path / ".unboundcode" / "hooks.yaml"
        self._hooks: list[Hook] = []
        self._raw_hooks: list[dict[str, Any]] = []
        self._load_hooks()
        self.fingerprint = hooks_fingerprint(self._raw_hooks, self.project_path)

    @property
    def trusted(self) -> bool:
        """Live check so /trust and hook script edits apply without a restart."""

        current = hooks_fingerprint(self._raw_hooks, self.project_path)
        return is_project_trusted(self.project_path, current)

    def _load_hooks(self) -> None:
        """Load hooks from configuration file."""
        if not self.config_path.exists():
            return

        try:
            with open(self.config_path) as f:
                data = yaml.safe_load(f) or {}

            for hook_data in data.get("hooks", []):
                if not isinstance(hook_data, dict):
                    continue
                self._raw_hooks.append(hook_data)
                passthrough = hook_data.get("env_passthrough") or []
                self._hooks.append(Hook(
                    name=str(hook_data.get("name", "unnamed")),
                    event=str(hook_data.get("event", "post_tool")),
                    tool_name=hook_data.get("tool"),
                    command=hook_data.get("command"),
                    script=hook_data.get("script"),
                    env_passthrough=[str(v) for v in passthrough]
                    if isinstance(passthrough, list)
                    else [],
                ))
        except Exception:
            pass  # Silently ignore malformed hooks

    def get_hooks(self, event: str, tool_name: str | None = None) -> list[Hook]:
        """Get hooks for a specific event and tool.

        Args:
            event: "pre_tool" or "post_tool"
            tool_name: Name of the tool (or None for tool-agnostic hooks)

        Returns:
            List of matching hooks.
        """
        matching = []
        for hook in self._hooks:
            if hook.event != event:
                continue
            if hook.tool_name and hook.tool_name != tool_name:
                continue
            matching.append(hook)
        return matching

    async def execute_hooks(
        self,
        event: str,
        tool_name: str,
        tool_args: dict[str, Any] | None = None,
        tool_result: Any = None,
    ) -> list[dict[str, Any]]:
        """Execute hooks for an event.

        Args:
            event: "pre_tool" or "post_tool"
            tool_name: Name of the tool being called
            tool_args: Arguments passed to the tool (for pre hooks)
            tool_result: Result from the tool (for post hooks)

        Returns:
            List of hook execution results.
        """
        hooks = self.get_hooks(event, tool_name)
        if hooks and not self.trusted:
            return [{
                "hook": h.name,
                "success": False,
                "output": (
                    "Project hooks are not trusted for this folder; they were "
                    "skipped. Trust the project (interactive prompt or "
                    f"{_TRUST_ENV_VAR}=1) to run its .unboundcode/hooks.yaml."
                ),
                "blocked": True,
                "untrusted": True,
            } for h in hooks]

        results = []

        for hook in hooks:
            result = await self._execute_single_hook(hook, tool_name, tool_args, tool_result)
            results.append({
                "hook": hook.name,
                "success": result.get("success", False),
                "output": result.get("output", ""),
            })

        return results

    def _check_command(self, command: str) -> tuple[bool, str]:
        """Run the guard over the whole command and each shell segment.

        A whole-string fnmatch misses compound commands such as
        ``echo ok && sudo rm -rf /``; every segment must pass on its own.
        """

        if self.command_guard is None:
            return True, ""
        allowed, reason = self.command_guard(command)
        if not allowed:
            return False, reason
        for segment in _SEGMENT_SPLIT.split(command):
            segment = segment.strip()
            if not segment:
                continue
            allowed, reason = self.command_guard(segment)
            if not allowed:
                return False, f"command segment {segment!r}: {reason}"
        return True, ""

    def _hook_env(
        self,
        hook: Hook,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        tool_result: Any,
    ) -> dict[str, str]:
        from unboundcode.provider_env import scrubbed_env

        extra: dict[str, str] = {}
        for name in hook.env_passthrough:
            if name in os.environ:
                extra[name] = os.environ[name]
        env = scrubbed_env(extra=extra)
        env["UNBOUNDCODE_TOOL_NAME"] = tool_name
        env["UNBOUNDCODE_HOOK_EVENT"] = hook.event

        if tool_args:
            env["UNBOUNDCODE_TOOL_ARGS"] = json.dumps(tool_args)

        if tool_result:
            env["UNBOUNDCODE_TOOL_RESULT"] = str(tool_result)[:10000]  # Limit size

        return env

    async def _execute_single_hook(
        self,
        hook: Hook,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        tool_result: Any,
    ) -> dict[str, Any]:
        """Execute a single hook."""
        env = self._hook_env(hook, tool_name, tool_args, tool_result)

        # Hooks must not be a policy bypass. Check the command before it runs.
        if hook.command:
            allowed, reason = self._check_command(hook.command)
            if not allowed:
                return {
                    "success": False,
                    "output": f"Hook blocked by policy: {reason}",
                    "blocked": True,
                }

        try:
            if hook.command:
                result = subprocess.run(
                    hook.command,
                    shell=True,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=str(self.project_path),
                    env=env,
                )
                return {
                    "success": result.returncode == 0,
                    "output": self._cap_output(result.stdout + result.stderr),
                }

            elif hook.script:
                script_path = (self.project_path / hook.script).resolve()
                project_root = self.project_path.resolve()
                try:
                    script_path.relative_to(project_root)
                except ValueError:
                    return {
                        "success": False,
                        "output": f"Hook script escapes the project directory: {hook.script}",
                        "blocked": True,
                    }
                if script_path.exists():
                    # Script hooks are execution too; apply the same deny-list
                    # guard before starting the interpreter.
                    allowed, reason = self._check_command(f"python3 {script_path}")
                    if not allowed:
                        return {
                            "success": False,
                            "output": f"Hook blocked by policy: {reason}",
                            "blocked": True,
                        }
                    result = subprocess.run(
                        ["python3", str(script_path)],
                        capture_output=True,
                        text=True,
                        timeout=30,
                        cwd=str(self.project_path),
                        env=env,
                    )
                    return {
                        "success": result.returncode == 0,
                        "output": self._cap_output(result.stdout + result.stderr),
                    }
                else:
                    return {"success": False, "output": f"Script not found: {hook.script}"}

            return {"success": True, "output": "No action defined"}

        except subprocess.TimeoutExpired:
            return {"success": False, "output": "Hook timed out"}
        except Exception as e:
            return {"success": False, "output": f"Hook error: {str(e)}"}

    @staticmethod
    def _cap_output(output: str, limit: int = 10 * 1024) -> str:
        """Cap hook output at 10 KiB before it can reach the agent."""
        from unboundcode.tools.limits import truncate_bytes

        if len(output.encode("utf-8")) <= limit:
            return output
        return truncate_bytes(output, limit)[0]


def create_hooks_template() -> str:
    """Create a template hooks.yaml file."""
    return """# UnboundCode Hooks Configuration
# Hooks run before (pre_tool) or after (post_tool) tool execution
# Project hooks run only after the project is trusted for these exact
# definitions (see ~/.unboundcode/hook_trust.json).

hooks:
  # Example: Run linter after file edits
  - name: auto-lint
    event: post_tool
    tool: file_edit
    command: "ruff check --fix ."

  # Example: Run tests after any bash command
  - name: auto-test
    event: post_tool
    tool: bash_execute
    command: "echo 'Bash command completed'"

  # Example: Log all tool calls
  # - name: logger
  #   event: pre_tool
  #   command: "echo \\"Running tool: $UNBOUNDCODE_TOOL_NAME\\" >> .unboundcode/tool.log"
"""

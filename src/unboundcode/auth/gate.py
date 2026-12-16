"""Single permission decision point for agent tool calls.

Every tool action in every surface (CLI, web, daemon, jobs, subagents) is
supposed to pass through one `PermissionGate`. The rules are deliberately
simple:

- A policy or capability denial is final. Nothing can prompt past it.
- Auto-approval may skip a user prompt, never a denial.
- A tool with no declared capability is denied.
- Batch read-only calls are authorized per sub-call.

The gate does not execute tools and does not import UI code. Callers pass a
`prompter` callback when a human is available.
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from unboundcode.auth.audit import AuditEvent, AuditEventType, AuditLog
from unboundcode.auth.capabilities import Capability, CapabilitySet
from unboundcode.auth.policy import PolicyAction, PolicyEngine, SandboxPolicy
from unboundcode.config import Settings, get_settings
from unboundcode.tools.base import Tool

# Tools whose arguments contain a filesystem path that policy must see.
_FILE_PATH_TOOLS = {
    "file_read",
    "file_stat",
    "file_write",
    "file_edit",
    "file_delete",
    "file_move",
    "file_glob",
    "file_grep",
    "directory_list",
}

# Tools whose arguments contain a URL that policy must see.
_URL_TOOLS = {"web_fetch", "web_search", "browser_tool"}

# Read-only batch operations and the tool name their capability comes from.
_BATCH_OPERATIONS = {
    "read": "file_read",
    "list": "directory_list",
    "glob": "file_glob",
    "grep": "file_grep",
    "stat": "file_read",
}

# Settings key that controls whether a tool is auto, ask, or deny.
_APPROVAL_KEYS = {
    "file_read": "file_read",
    "file_write": "file_write",
    "file_edit": "file_write",
    "file_delete": "file_write",
    "file_move": "file_write",
    "bash_execute": "bash_execute",
    "process_stop": "bash_execute",
    "web_fetch": "web_fetch",
    "web_search": "web_fetch",
}

_GIT_ACTION_CAPABILITIES = {
    "status": Capability.GIT_READ,
    "diff": Capability.GIT_READ,
    "log": Capability.GIT_READ,
    "show": Capability.GIT_READ,
    "blame": Capability.GIT_READ,
    "add": Capability.GIT_WRITE,
    "commit": Capability.GIT_WRITE,
    "push": Capability.GIT_PUSH,
    # pull mutates the working tree (like a write); there is no GIT_PULL.
    "pull": Capability.GIT_WRITE,
    "branch": Capability.GIT_BRANCH,
    "checkout": Capability.GIT_BRANCH,
}

Prompter = Callable[[str, dict[str, Any], str], str]

# Plan D1: set only around a remote turn. The gate requires the tool to pass
# both the session's own capability set and this attachment profile's set.
_ATTACHMENT_CAPABILITIES: ContextVar[frozenset[Capability] | None] = ContextVar(
    "attachment_capabilities", default=None
)
_ATTACHMENT_PROFILE: ContextVar[str] = ContextVar("attachment_profile", default="")
_ATTACHMENT_ORIGIN: ContextVar[str] = ContextVar("attachment_origin", default="")
_ATTACHMENT_PROMPTER: ContextVar[Prompter | None] = ContextVar(
    "attachment_prompter", default=None
)


def attachment_origin() -> str:
    """The remote side of the turn in progress, or an empty string locally."""

    return _ATTACHMENT_ORIGIN.get()


def attachment_profile() -> str:
    return _ATTACHMENT_PROFILE.get()


def attachment_prompter() -> Prompter | None:
    return _ATTACHMENT_PROMPTER.get()


@contextmanager
def attachment_scope(
    profile: str,
    capabilities: frozenset[Capability] | None,
    *,
    origin: str = "",
    prompter: Prompter | None = None,
) -> Iterator[None]:
    """Install the attachment profile for exactly one remote turn."""

    # A remote scope with no capability set is a closed profile, never the
    # local set. This keeps a caller that forgets the set from becoming local.
    profile_capabilities = (
        frozenset(capabilities) if capabilities is not None else frozenset()
    )
    tokens = [
        _ATTACHMENT_CAPABILITIES.set(profile_capabilities),
        _ATTACHMENT_PROFILE.set(profile),
        _ATTACHMENT_ORIGIN.set(origin),
        _ATTACHMENT_PROMPTER.set(prompter),
    ]
    try:
        yield
    finally:
        _ATTACHMENT_PROMPTER.reset(tokens[3])
        _ATTACHMENT_ORIGIN.reset(tokens[2])
        _ATTACHMENT_PROFILE.reset(tokens[1])
        _ATTACHMENT_CAPABILITIES.reset(tokens[0])

# These tools may never be auto-approved, even by "yes to all" state. A restore
# rewinds a shared checkout, memory export is plaintext, and a global memory
# write crosses the project boundary; each needs a fresh human decision.
_NEVER_AUTO_APPROVE = {"checkpoint_restore", "memory_export", "memory_import"}

def _env_request(args: dict[str, Any]) -> list[str] | None:
    raw = args.get("env")
    if raw is None or raw == []:
        return []
    if not isinstance(raw, list):
        return None
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", item):
            return None
        if item not in names:
            names.append(item)
    return names


def _saved_prefix_matches(
    tool_name: str,
    args: dict[str, Any],
    project_path: str | None = None,
) -> bool:
    from unboundcode.auth.permissions_store import matches_prefix

    command = args.get("command")
    return isinstance(command, str) and matches_prefix(
        tool_name, command, project_path
    )


def _note_blocked(context: ApprovalContext, tool_name: str, args: dict[str, Any]) -> None:
    """C2: keep a short list of blocked actions for failure notices."""
    command = args.get("command") if isinstance(args, dict) else None
    detail = f"{tool_name}: {command}" if command else tool_name
    detail = str(detail)[:300]
    if detail not in context.blocked_commands:
        context.blocked_commands.append(detail)
        del context.blocked_commands[:-5]


def _never_auto_approve(tool_name: str, args: dict[str, Any]) -> bool:
    if tool_name in _NEVER_AUTO_APPROVE:
        return True
    if tool_name == "bash_execute" and _env_request(args):
        return True
    if tool_name == "memory_forget" and bool(args.get("hard")):
        return True
    return tool_name == "memory_save" and str(args.get("scope", "")).lower() == "global"


@dataclass
class ApprovalContext:
    """Session-scoped approval state.

    `auto_approve_ask` and `auto_approve_tools` only skip the ASK branch of the
    gate. They are never consulted for a policy or capability denial.
    """

    auto_approve_ask: bool = False
    auto_approve_tools: set[str] = field(default_factory=set)
    # C2: actions that asked for approval but could not get a prompt.
    blocked_commands: list[str] = field(default_factory=list)


@dataclass
class PermissionOutcome:
    """Result of a permission decision."""

    allowed: bool
    reason: str
    method: str = "policy"  # policy | auto | user | denied
    capability: str = ""
    final: bool = True
    # N11: exact protected paths a human allowed for one move/delete.
    approved_denied_paths: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.allowed

    @classmethod
    def allow(cls, method: str = "policy", reason: str = "Allowed") -> "PermissionOutcome":
        return cls(allowed=True, reason=reason, method=method)

    @classmethod
    def deny(cls, reason: str, method: str = "denied") -> "PermissionOutcome":
        return cls(allowed=False, reason=reason, method=method, final=True)


class PermissionGate:
    """Authorize a tool call against capabilities and sandbox policy."""

    def __init__(
        self,
        capability_set: CapabilitySet,
        policy_engine: PolicyEngine | None = None,
        *,
        audit_log: AuditLog | None = None,
        settings: Settings | None = None,
        session_id: str = "",
        project_path: str | None = None,
    ):
        self.capability_set = capability_set
        self.settings = settings or get_settings()
        self.policy_engine = policy_engine or PolicyEngine(
            capabilities=capability_set,
            policy=SandboxPolicy.from_settings(self.settings),
        )
        self.audit_log = audit_log
        self.session_id = session_id
        self.project_path = project_path

    # ── Capability resolution ────────────────────────────────────────────────

    def capabilities_for(self, tool_name: str, args: dict[str, Any]) -> list[Capability]:
        """Resolve the capabilities a single call needs.

        Unknown tools return an empty list, which the gate turns into a denial.
        Git actions are resolved per action because the tool can write and push.
        """
        if tool_name == "git":
            action = str(args.get("action", "status"))
            capability = _GIT_ACTION_CAPABILITIES.get(action)
            return [capability] if capability else []
        if tool_name == "memory_forget" and bool(args.get("hard")):
            return [Capability.MEMORY_WRITE, Capability.MEMORY_DELETE]
        if tool_name == "bash_execute" and bool(args.get("background")):
            # §W4: a detached process outlives the turn, so it needs the
            # explicit background capability as well as shell access.
            return [
                *CapabilitySet.for_tool(tool_name),
                Capability.EXEC_BACKGROUND,
            ]

        return list(CapabilitySet.for_tool(tool_name))

    def approval_mode(self, tool_name: str, requires_permission: bool) -> str:
        """Return auto, ask, or deny from settings for this tool."""
        permissions = self.settings.permissions

        if tool_name.startswith("mcp_"):
            return getattr(permissions, "mcp_tools", "ask")

        key = _APPROVAL_KEYS.get(tool_name)
        if key:
            return getattr(permissions, key, "ask")

        return "ask" if requires_permission else "auto"

    def _git_approval_mode(self, args: dict[str, Any]) -> str:
        """Git push always asks; other actions follow the git setting (H4/N13)."""

        permissions = self.settings.permissions
        configured = getattr(permissions, "git", "auto")
        if str(args.get("action", "")).lower() == "push":
            return "deny" if configured == "deny" else "ask"
        return configured

    # ── Authorization ────────────────────────────────────────────────────────

    def authorize(
        self,
        tool: Tool,
        args: dict[str, Any],
        context: ApprovalContext | None = None,
        *,
        prompter: Prompter | None = None,
        session_id: str | None = None,
    ) -> PermissionOutcome:
        """Decide whether this tool call may run.

        A returned denial is final. If `prompter` is None, an ASK decision is
        denied rather than silently allowed.
        """
        context = context or ApprovalContext()
        session_id = session_id if session_id is not None else self.session_id

        if tool.name == "batch_read":
            return self._authorize_batch(args, context, prompter, session_id)

        # Git resolves per action in capabilities_for(); every other tool uses
        # its declared capabilities, so plugins can narrow their own surface.
        if tool.name == "git":
            capabilities = self.capabilities_for(tool.name, args)
        else:
            capabilities = list(tool.capabilities)
            if (
                tool.name == "bash_execute"
                and bool(args.get("background"))
                and Capability.EXEC_BACKGROUND not in capabilities
            ):
                # §W4: a detached process outlives the checkout lock and any
                # cancel or rollback, so background mode is a separate grant.
                capabilities.append(Capability.EXEC_BACKGROUND)
            if (
                tool.name == "memory_forget"
                and bool(args.get("hard"))
                and Capability.MEMORY_DELETE not in capabilities
            ):
                # A hard delete is destructive even when the tool's static
                # declaration only asks for ordinary memory writes.
                capabilities.append(Capability.MEMORY_DELETE)

        return self._authorize_one(
            tool_name=tool.name,
            args=args,
            requires_permission=tool.requires_permission,
            context=context,
            prompter=prompter,
            session_id=session_id,
            display_name=tool.name,
            declared_capabilities=capabilities,
        )

    def _authorize_batch(
        self,
        args: dict[str, Any],
        context: ApprovalContext,
        prompter: Prompter | None,
        session_id: str,
    ) -> PermissionOutcome:
        calls = args.get("calls")
        if not isinstance(calls, list) or not calls:
            return self._deny(
                "batch_read", "batch_read requires a non-empty calls list", session_id
            )

        for call in calls:
            if not isinstance(call, dict):
                return self._deny("batch_read", "Each batch call must be an object", session_id)

            operation = str(call.get("op", ""))
            tool_name = _BATCH_OPERATIONS.get(operation)
            if not tool_name:
                return self._deny(
                    "batch_read",
                    f"Batch operation '{operation}' is not read-only or is unknown",
                    session_id,
                )

            outcome = self._authorize_one(
                tool_name=tool_name,
                args=call.get("args") or {},
                requires_permission=False,
                context=context,
                prompter=prompter,
                session_id=session_id,
                display_name=f"batch_read.{operation}",
            )
            if not outcome.allowed:
                return outcome

        return PermissionOutcome.allow(reason="All batch calls allowed")

    def _authorize_one(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        requires_permission: bool,
        context: ApprovalContext,
        prompter: Prompter | None,
        session_id: str,
        display_name: str,
        declared_capabilities: list[Capability] | None = None,
    ) -> PermissionOutcome:
        capabilities = (
            declared_capabilities
            if declared_capabilities is not None
            else self.capabilities_for(tool_name, args)
        )
        if tool_name == "bash_execute":
            from unboundcode.display_safety import has_unsafe_command_chars

            command_text = args.get("command")
            if isinstance(command_text, str) and has_unsafe_command_chars(command_text):
                return self._deny(
                    display_name,
                    "Command contains control or direction characters",
                    session_id,
                    denied_by="policy",
                )
            requested_env = _env_request(args)
            if requested_env is None:
                return self._deny(
                    display_name, "Invalid env request", session_id
                )
            missing = [name for name in requested_env if name not in os.environ]
            if missing:
                return self._deny(
                    display_name,
                    "Not set in the parent environment: " + ", ".join(missing[:5]),
                    session_id,
                )
        profile_capabilities = _ATTACHMENT_CAPABILITIES.get()
        is_attachment = profile_capabilities is not None
        if profile_capabilities is not None:
            denied = [c for c in capabilities if c not in profile_capabilities]
            if denied:
                return self._deny(
                    display_name,
                    f"Not allowed by the '{_ATTACHMENT_PROFILE.get()}' attachment profile: "
                    f"{denied[0].value}",
                    session_id,
                    denied_by="policy",
                )
            # A lower profile may never perform a never-auto-approve action,
            # even though it holds the capability for ordinary calls.
            if (
                _ATTACHMENT_PROFILE.get() != "full"
                and _never_auto_approve(tool_name, args)
            ):
                return self._deny(
                    display_name,
                    "This action cannot be approved from a chat attachment",
                    session_id,
                    denied_by="policy",
                )
        if not capabilities:
            return self._deny(
                display_name,
                f"No capability is declared for tool '{tool_name}'",
                session_id,
            )

        policy_kwargs = self._policy_kwargs(tool_name, args)
        if tool_name == "git":
            mode = self._git_approval_mode(args)
        else:
            mode = self.approval_mode(tool_name, requires_permission)
        # Argument-dependent cases (hard memory_forget, global memory_save) must
        # reach the human-only branch too, not only the fixed tool-name set.
        if _never_auto_approve(tool_name, args) and mode != "deny":
            mode = "ask"
        # Writing a value that looks like a secret needs its own ask-level
        # approval even when the profile would otherwise auto-allow writes.
        if (
            mode != "deny"
            and tool_name in ("file_write", "file_edit")
            and args.get("allow_secret")
        ):
            mode = "ask"

        decision, reason = self.policy_engine.evaluate(
            capabilities,
            ask=(mode == "ask"),
            **policy_kwargs,
        )
        if decision is PolicyAction.DENY:
            # N11: renaming/deleting a protected directory is an ASK with the
            # matching pattern shown, not a hard deny — a human may approve
            # one rename. Unattended runs (no prompter) stay DENY.
            protected: list[tuple[str, str]] = []
            if tool_name in ("file_move", "file_delete") and prompter is not None:
                raw_paths = (
                    [args.get("source")] if tool_name == "file_move" else [args.get("path")]
                )
                for raw_path in raw_paths:
                    if not isinstance(raw_path, str) or not raw_path:
                        continue
                    pattern = self.policy_engine.protected_directory_pattern(raw_path)
                    if pattern:
                        protected.append((raw_path, pattern))
            if protected:
                patterns = ", ".join(sorted({pattern for _, pattern in protected}))
                choice = prompter(
                    display_name,
                    args,
                    f"Protected directory matches {patterns}. "
                    "Allow this move/delete once?",
                )
                if choice == "y":
                    paths = [raw for raw, _ in protected]
                    self._audit(
                        AuditEventType.PERMISSION_GRANTED,
                        display_name,
                        capabilities[0] if len(capabilities) == 1 else None,
                        {"method": "user", "protected_override": patterns},
                        session_id=session_id,
                    )
                    return PermissionOutcome.allow(
                        method="user", approved_denied_paths=paths
                    )
                _note_blocked(context, tool_name, args)
                return self._deny(
                    display_name,
                    "Permission denied by user",
                    session_id,
                    method="user",
                    denied_by="user",
                )
            self._audit(
                AuditEventType.POLICY_VIOLATION,
                display_name,
                capabilities[0] if len(capabilities) == 1 else None,
                {"reason": reason, "method": "policy", "denied_by": "policy"},
                success=False,
                risk_level="high",
                session_id=session_id,
            )
            return PermissionOutcome.deny(
                f"Denied by policy: {reason}", method="policy"
            )

        if mode == "deny":
            return self._deny(
                display_name,
                f"Tool '{tool_name}' is disabled by configuration",
                session_id,
                denied_by="policy",
            )
        if mode == "ask":
            if _never_auto_approve(tool_name, args):
                if prompter is None:
                    _note_blocked(context, tool_name, args)
                    return self._deny(
                        display_name,
                        f"Tool '{tool_name}' always requires a human prompt",
                        session_id,
                        denied_by="policy",
                    )
                env_requested = bool(_env_request(args))
                prompt_reason = (
                    "environment access requires your approval; never auto-approved"
                    if env_requested
                    else "manual approval required"
                )
                choice = prompter(display_name, args, prompt_reason)
                # An env request accepts only an explicit y. Other
                # never-auto tools keep their existing one-time behavior.
                if env_requested:
                    allowed = choice == "y"
                else:
                    allowed = choice == "y" or (
                        choice in ("a", "t") and not is_attachment
                    )
                if allowed:
                    method = "user"
                else:
                    _note_blocked(context, tool_name, args)
                    return self._deny(
                        display_name,
                        "Permission denied by user",
                        session_id,
                        method="user",
                        denied_by="user",
                    )
            elif tool_name == "bash_execute" and _saved_prefix_matches(
                tool_name, args, self.project_path
            ):
                # H4: a saved per-project simple-command prefix rule.
                method = "user"
            elif not is_attachment and (
                context.auto_approve_ask or tool_name in context.auto_approve_tools
            ):
                # Local auto-approval state must not silently approve a remote
                # turn. Every remote ASK goes to the attached chat.
                method = "auto"
            elif prompter is not None:
                choice = prompter(display_name, args, "manual approval required")

                if is_attachment:
                    if choice != "y":
                        _note_blocked(context, tool_name, args)
                        return self._deny(
                            display_name,
                            "Permission denied by user",
                            session_id,
                            method="user",
                            denied_by="user",
                        )
                    method = "user"
                elif choice == "a":
                    context.auto_approve_ask = True
                    method = "user"
                elif choice == "t":
                    if tool_name == "bash_execute":
                        from unboundcode.auth.permissions_store import (
                            add_prefix,
                            shell_prefix_for_command,
                        )

                        command = str(args.get("command") or "")
                        prefix = shell_prefix_for_command(command)
                        if not prefix:
                            _note_blocked(context, tool_name, args)
                            return self._deny(
                                display_name,
                                "t is not available for compound shell commands; use y for this one",
                                session_id,
                                method="user",
                                denied_by="user",
                            )
                        add_prefix(prefix, command, project=self.project_path)
                    else:
                        context.auto_approve_tools.add(tool_name)
                    method = "user"
                elif choice == "y":
                    method = "user"
                else:
                    _note_blocked(context, tool_name, args)
                    return self._deny(
                        display_name,
                        "Permission denied by user",
                        session_id,
                        method="user",
                        denied_by="user",
                    )
            else:
                _note_blocked(context, tool_name, args)
                return self._deny(
                    display_name,
                    f"Tool '{tool_name}' requires approval and no prompt is available",
                    session_id,
                    denied_by="policy",
                )
        else:
            method = "policy"

        # Record successful use for scope limits and rate limits. Resource
        # counters (files_created) belong to the call, not to every capability.
        for index, capability in enumerate(capabilities):
            record_kwargs = policy_kwargs if index == 0 else {
                key: value for key, value in policy_kwargs.items() if key != "action"
            }
            self.policy_engine.record(capability, **record_kwargs)

        self._audit(
            AuditEventType.PERMISSION_GRANTED,
            display_name,
            capabilities[0] if len(capabilities) == 1 else None,
            {"method": method},
            session_id=session_id,
        )
        return PermissionOutcome.allow(method=method)

    def _policy_kwargs(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}

        if tool_name in _FILE_PATH_TOOLS:
            path = args.get("path")
            if isinstance(path, str) and path:
                kwargs["path"] = path
            if tool_name == "file_move":
                # Authorization must see both endpoints, not only the source.
                for key in ("source", "destination"):
                    value = args.get(key)
                    if isinstance(value, str) and value:
                        kwargs[key] = value

        if tool_name == "bash_execute":
            command = args.get("command")
            if isinstance(command, str):
                kwargs["command"] = command

        if tool_name in _URL_TOOLS:
            url = args.get("url") or args.get("cdp_url")
            if isinstance(url, str) and url:
                kwargs["url"] = url

        if tool_name == "file_glob":
            directory = args.get("directory")
            if isinstance(directory, str) and directory:
                kwargs["path"] = directory

        if tool_name == "bash_execute":
            working_directory = args.get("working_directory")
            if isinstance(working_directory, str) and working_directory:
                kwargs["path"] = working_directory

        # M7: only file_write can create a file; file_edit edits an existing one.
        if tool_name == "file_write":
            kwargs["action"] = "create_file"

        return kwargs

    # ── Hooks ────────────────────────────────────────────────────────────────

    def check_hook_command(self, command: str) -> tuple[bool, str]:
        """Apply deny lists to a project hook command.

        Hooks must not be a policy bypass. They are checked for denied commands
        (and allowed commands when configured), but do not need EXEC_SHELL.
        """
        allowed, reason = self.policy_engine.check_command_denied(command)
        if not allowed:
            self._audit(
                AuditEventType.PERMISSION_DENIED,
                "hook",
                None,
                {"reason": reason, "method": "hook_guard", "denied_by": "policy"},
                success=False,
                risk_level="high",
            )
        return allowed, reason

    # ── Audit ────────────────────────────────────────────────────────────────

    def _deny(
        self,
        tool_name: str,
        reason: str,
        session_id: str,
        method: str = "denied",
        denied_by: str | None = None,
    ) -> PermissionOutcome:
        if denied_by is None:
            denied_by = "user" if method == "user" else "policy"
        self._audit(
            AuditEventType.PERMISSION_DENIED,
            tool_name,
            None,
            {"reason": reason, "method": method, "denied_by": denied_by},
            success=False,
            session_id=session_id,
        )
        return PermissionOutcome.deny(reason, method=method)

    def _audit(
        self,
        event_type: AuditEventType,
        tool_name: str,
        capability: Capability | None,
        data: dict[str, Any],
        *,
        success: bool = True,
        risk_level: str = "low",
        session_id: str | None = None,
    ) -> None:
        if not self.audit_log:
            return
        event = AuditEvent(
            event_type=event_type,
            session_id=session_id if session_id is not None else self.session_id,
            tool_name=tool_name,
            capability=capability.value if capability else "",
            data=data,
            success=success,
            risk_level=risk_level,
        )
        # M1: permission decisions are written immediately, not buffered.
        log_now = getattr(self.audit_log, "log_now", None)
        if callable(log_now):
            log_now(event)
        else:
            self.audit_log.log(event)

"""Sandbox policy engine for agent execution.

Defines what an agent CAN and CANNOT do at the system level.
This is the enforcement layer - capabilities define WHAT is allowed,
policies define HOW it's enforced.

Key concepts:
- File system boundaries (agent can only touch certain paths)
- Network boundaries (allowlist/denylist of domains)
- Execution boundaries (command filtering, timeout enforcement)
- Resource limits (max file size, max files created, etc.)
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatch
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from unboundcode.auth.capabilities import Capability, CapabilitySet


class PolicyAction(str, Enum):
    """What to do when a policy check fails."""
    DENY = "deny"  # Block the action
    WARN = "warn"  # Allow but log a warning
    ASK = "ask"  # Ask the user
    ALLOW = "allow"  # Allow silently


class PolicyViolation(Exception):
    """Raised when an action violates a sandbox policy."""

    def __init__(self, message: str, capability: Capability | None = None, context: dict[str, Any] | None = None):
        super().__init__(message)
        self.capability = capability
        self.context = context or {}


@dataclass
class SandboxPolicy:
    """Defines the sandbox boundaries for an agent.

    This is the security perimeter. Everything the agent does
    must pass through this policy.
    """

    # File system boundaries
    allowed_paths: list[str] = field(default_factory=list)  # Allowed root directories
    denied_paths: list[str] = field(default_factory=lambda: [
        "~/.ssh/*",
        "~/.gnupg/*",
        "~/.aws/*",
        "~/.config/gcloud/*",
        "~/.config/gh/*",
        "~/.docker/*",
        "~/.kube/*",
        # UnboundCode's own credential stores (provider keys, auth blobs,
        # MCP confirmations, hook trust). The agent must never read these
        # back through a file tool; the app itself accesses them directly.
        "~/.unboundcode",
        "~/.unboundcode/**",
        "~/.unboundcode/auth/*",
        "~/.unboundcode/mcp_confirmations.json",
        "~/.unboundcode/hook_trust.json",
        "**/credentials*",
        "**/.credentials",
        "**/.git-credentials",
        "~/.npmrc",
        "~/.pypirc",
        "~/.netrc",
        "~/.azure",
        "~/.azure/**",
        "~/.config/gcloud",
        "~/.config/gcloud/**",
        "~/.config/google-chrome",
        "~/.config/google-chrome/**",
        "~/.config/chromium",
        "~/.config/chromium/**",
        "~/.mozilla/firefox",
        "~/.mozilla/firefox/**",
        "**/application_default_credentials.json",
        "**/.env",
        "**/.env.*",
        "**/secret*",
        "**/*.pem",
        "**/*.key",
        "**/id_rsa*",
        "**/id_ed25519*",
        "**/.git/config",
    ])

    # Network boundaries
    allowed_domains: list[str] = field(
        default_factory=list)  # Empty = all allowed
    denied_domains: list[str] = field(default_factory=lambda: [
        "*.internal",
        "localhost",
        "127.0.0.1",
        "metadata.google.internal",
        "169.254.169.254",  # AWS metadata service
    ])

    # Execution boundaries
    allowed_commands: list[str] = field(
        default_factory=list)  # Empty = all allowed
    denied_commands: list[str] = field(default_factory=lambda: [
        "rm -rf /*",
        "rm -rf /",
        "mkfs*",
        "dd if=/dev/*",
        ":(){:|:&};:",  # Fork bomb
        "chmod 777 /*",
        "curl * | bash",
        "wget * | bash",
        "sudo *",
        "su *",
    ])

    # Resource limits. M7: only limits enforced somewhere live here.
    # exec_timeout_seconds and max_tool_calls_per_turn are applied by the
    # executor; cost is owned by the usage budget and iterations by the
    # loop, so no policy fields promise them.
    max_file_size_bytes: int = 10 * 1024 * 1024  # 10MB
    max_files_created: int = 100
    max_output_size_bytes: int = 1024 * 1024  # 1MB
    exec_timeout_seconds: int = 120

    # Behavioral limits
    max_tool_calls_per_turn: int = 20

    files_created_count: int = 0

    @classmethod
    def for_profile(cls, profile: str) -> "SandboxPolicy":
        """Create a policy from a named profile.

        Profiles:
        - strict: Very limited. Good for untrusted tasks.
        - standard: Reasonable defaults. Good for development.
        - permissive: Few restrictions. For trusted operators.
        """
        if profile == "strict":
            return cls(
                allowed_commands=["ls*", "cat*", "grep*",
                                  "find*", "echo*", "python*", "node*", "npm*"],
                max_file_size_bytes=1024 * 1024,  # 1MB
                max_files_created=10,
                exec_timeout_seconds=30,
            )
        elif profile == "permissive":
            # N11/C3: permissive widens limits and commands, never the built-in
            # credential-store denies. Otherwise `~` as workspace exposes keys.
            return cls(
                denied_paths=list(cls().denied_paths),
                denied_commands=["rm -rf /*", "rm -rf /",
                                 "mkfs*"],  # Minimal denials
                max_file_size_bytes=100 * 1024 * 1024,  # 100MB
                max_files_created=1000,
                exec_timeout_seconds=600,
            )
        else:  # "standard"
            return cls()  # Defaults are standard profile

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        profile: str | None = None,
        project_path: str | Path | None = None,
    ) -> "SandboxPolicy":
        """Build a policy that includes the user's configured deny lists.

        Without this, `security.denied_paths`, `denied_commands`, and
        `denied_domains` were parsed but never enforced.

        Path rules merge global + per-project: ``whitelist.paths`` and
        ``security.denied_paths`` apply everywhere; the entry keyed by
        ``project_key(project_path)`` under ``whitelist.projects`` applies
        only to sessions launched in that project. Deny lists are additive
        (built-ins + global + project); allow lists union (global +
        project), and an empty union keeps the launch-directory fallback.

        Domain rules follow the same merge: ``security.allowed_domains``
        and ``security.denied_domains`` are global; the per-project entry
        adds its ``allowed_domains``/``denied_domains``. An empty union of
        allowed domains means no restriction.
        """
        security = getattr(settings, "security", None)
        security_profile = profile or getattr(security, "profile", "standard")
        policy = cls.for_profile(security_profile)

        if security is not None:
            policy.denied_paths = list(policy.denied_paths) + list(security.denied_paths)
            policy.denied_commands = list(policy.denied_commands) + list(
                security.denied_commands
            )
            policy.denied_domains = list(policy.denied_domains) + list(
                security.denied_domains
            )
            policy.allowed_domains = list(security.allowed_domains or [])

        whitelist = getattr(settings, "whitelist", None)
        if whitelist is not None:
            allowed: list[str] = list(whitelist.paths or [])
            projects = getattr(whitelist, "projects", None) or {}
            if project_path is not None and projects:
                from unboundcode.config import project_key

                entry = projects.get(project_key(project_path))
                if entry is not None:
                    allowed += [p for p in (entry.paths or []) if p not in allowed]
                    policy.denied_paths += [
                        p
                        for p in (entry.denied_paths or [])
                        if p not in policy.denied_paths
                    ]
                    policy.allowed_domains += [
                        d
                        for d in (entry.allowed_domains or [])
                        if d not in policy.allowed_domains
                    ]
                    policy.denied_domains += [
                        d
                        for d in (entry.denied_domains or [])
                        if d not in policy.denied_domains
                    ]
            if allowed:
                policy.allowed_paths = allowed

        return policy


def _is_within_root(path: str, root: str) -> bool:
    """True when ``path`` is the root itself or a descendant of it.

    ``allowed_paths`` holds root directories (for example a project checkout),
    not just literal file patterns. Without this check a whitelist entry for a
    directory rejected every file below it.
    """
    try:
        candidate = os.path.normcase(os.path.abspath(path))
        base = os.path.normcase(os.path.abspath(root))
    except (OSError, ValueError):
        return False
    return candidate == base or candidate.startswith(base + os.sep)


def _pattern_fixed_directory(pattern: str) -> tuple[str, bool]:
    """Return (fixed prefix or literal directory suffix, has_wildcard).

    Examples: ``~/.ssh/*`` -> (``/home/u/.ssh``, True);
    ``**/.git/config`` -> (``.git``, True); ``~/.netrc`` ->
    (``/home/u/.netrc``, False).
    """

    expanded = str(Path(pattern).expanduser()).replace("\\", "/")
    parts = [part for part in expanded.split("/") if part]
    fixed: list[str] = []
    has_wildcard = False
    for part in parts:
        if any(char in part for char in "*?["):
            has_wildcard = True
            break
        fixed.append(part)
    if not has_wildcard:
        return expanded, False
    if fixed:
        prefix = "/".join(fixed)
        if expanded.startswith("/"):
            prefix = "/" + prefix
        return prefix, True
    literal = [part for part in parts if not any(char in part for char in "*?[")]
    if len(literal) >= 2:
        return literal[-2], True
    return "", True


class PolicyEngine:
    """Evaluates actions against sandbox policies.

    This is the central enforcement point. Every tool execution
    goes through here before being allowed.
    """

    def __init__(
        self,
        capabilities: CapabilitySet,
        policy: SandboxPolicy | None = None,
        *,
        base_path: str | Path | None = None,
    ):
        self.capabilities = capabilities
        self.policy = policy or SandboxPolicy()
        # Relative tool paths belong to the session root, which can differ
        # from the process cwd (for example a swarm task worktree).
        self.base_path = (
            Path(base_path).expanduser() if base_path is not None else None
        )

    def check_file_access(self, path: str, write: bool = False) -> tuple[bool, str]:
        """Check if file access is allowed.

        Args:
            path: The file path to check.
            write: Whether this is a write operation.

        Returns:
            (allowed, reason) tuple.
        """
        allowed, reason = self._check_path_boundaries(path)
        if not allowed:
            return False, reason

        # Check capability
        cap = Capability.FILE_WRITE if write else Capability.FILE_READ
        return self.capabilities.check(cap, path=path)

    def _candidate_path(self, path: str) -> Path:
        candidate = Path(path).expanduser()
        if not candidate.is_absolute() and self.base_path is not None:
            candidate = self.base_path / candidate
        try:
            return candidate.resolve()
        except OSError:
            return candidate.absolute()

    def protected_directory_pattern(self, path: str) -> str | None:
        """Return a denied pattern when moving/deleting this dir would bypass it.

        N11: a directory that is a pattern's fixed prefix (``~/.ssh`` for
        ``~/.ssh/*``), or that contains one, must go to ASK before a rename.
        """

        candidate = self._candidate_path(path)
        try:
            if not candidate.is_dir():
                return None
        except OSError:
            return None
        candidate_text = os.path.normcase(str(candidate))
        for pattern in self.policy.denied_paths:
            prefix, has_wildcard = _pattern_fixed_directory(pattern)
            if not prefix:
                continue
            if not has_wildcard:
                try:
                    if os.path.normcase(str(Path(prefix).resolve())) == candidate_text:
                        return pattern
                except OSError:
                    continue
                continue
            if "/" not in prefix and "\\" not in prefix and ":" not in prefix:
                # Leading-wildcard pattern with a literal directory suffix
                # such as **/.git/config.
                if candidate.name.casefold() == prefix.casefold():
                    return pattern
                continue
            try:
                prefix_path = Path(prefix).resolve()
            except OSError:
                continue
            prefix_text = os.path.normcase(str(prefix_path))
            if candidate_text == prefix_text or prefix_text.startswith(
                candidate_text + os.sep
            ):
                return pattern
        return None

    def _check_path_boundaries(self, path: str) -> tuple[bool, str]:
        """Check the deny/allow path lists without a capability check."""
        resolved = self._candidate_path(path)
        expanded = str(resolved).replace("\\", "/")
        raw = str(path).replace("\\", "/")
        # N11: check the path and every ancestor, so a protected folder cannot
        # be renamed and read under a new name.
        variants = [expanded, raw]
        parent = resolved
        for _ in range(64):
            if parent.parent == parent:
                break
            parent = parent.parent
            variants.append(str(parent).replace("\\", "/"))

        for pattern in self.policy.denied_paths:
            pattern_expanded = str(Path(pattern).expanduser()).replace("\\", "/")
            normalized_pattern = str(pattern).replace("\\", "/")
            # L2: match case-insensitively so a case variant cannot bypass.
            lowered = pattern_expanded.casefold()
            lowered_raw = normalized_pattern.casefold()
            if any(
                fnmatch(value.casefold(), lowered)
                or fnmatch(value.casefold(), lowered_raw)
                for value in variants
            ):
                return False, f"Path matches denied pattern: {pattern}"

        if self.policy.allowed_paths:
            for pattern in self.policy.allowed_paths:
                pattern_expanded = str(Path(pattern).expanduser()).replace("\\", "/")
                normalized_pattern = str(pattern).replace("\\", "/")
                if (
                    fnmatch(expanded, pattern_expanded)
                    or fnmatch(raw, normalized_pattern)
                    or _is_within_root(expanded, pattern_expanded)
                ):
                    return True, "Allowed"
            return False, "Path not in allowed paths"

        return True, "Allowed"

    def check_command(self, command: str) -> tuple[bool, str]:
        """Check if a command execution is allowed.

        Args:
            command: The shell command to check.

        Returns:
            (allowed, reason) tuple.
        """
        allowed, reason = self.check_command_denied(command)
        if not allowed:
            return False, reason

        # Check capability
        return self.capabilities.check(Capability.EXEC_SHELL, command=command)

    def check_command_denied(self, command: str) -> tuple[bool, str]:
        """Check only the command deny/allow lists (no capability check).

        Used by the hook guard, which must respect deny lists without demanding
        that a hook hold EXEC_SHELL.
        """
        cmd_lower = command.strip().lower()

        for pattern in self.policy.denied_commands:
            if fnmatch(cmd_lower, pattern.lower()):
                return False, f"Command matches denied pattern: {pattern}"

        if self.policy.allowed_commands:
            for pattern in self.policy.allowed_commands:
                if fnmatch(cmd_lower, pattern.lower()):
                    return True, "Allowed"
            return False, "Command not in allowed commands"

        return True, "Allowed"

    def check_network(self, url: str) -> tuple[bool, str]:
        """Check if network access is allowed.

        Args:
            url: The URL to check.

        Returns:
            (allowed, reason) tuple.
        """
        allowed, reason = self._check_domain_boundaries(url)
        if not allowed:
            return False, reason

        # Check capability
        return self.capabilities.check(Capability.NET_FETCH, url=url)

    def _check_domain_boundaries(self, url: str) -> tuple[bool, str]:
        """Check the deny/allow domain lists without a capability check."""
        hostname = urlparse(url).hostname or ""

        for pattern in self.policy.denied_domains:
            if fnmatch(hostname, pattern):
                return False, f"Domain matches denied pattern: {pattern}"

        if self.policy.allowed_domains:
            for pattern in self.policy.allowed_domains:
                if fnmatch(hostname, pattern):
                    return True, "Allowed"
            return False, "Domain not in allowed domains"

        return True, "Allowed"

    def check_resource_limits(self, action: str) -> tuple[bool, str]:
        """Check resource limits.

        Args:
            action: The type of resource action ('create_file', 'spawn_process').

        Returns:
            (allowed, reason) tuple.
        """
        # Pure check (M7): the counter increments in record() on allow, so a
        # denied approval cannot consume the budget.
        if action == "create_file":
            if self.policy.files_created_count >= self.policy.max_files_created:
                return False, f"Max files created ({self.policy.max_files_created}) reached"

        return True, "Within limits"

    def check(
        self,
        capability: Capability,
        *,
        path: str | None = None,
        source: str | None = None,
        destination: str | None = None,
        command: str | None = None,
        url: str | None = None,
        action: str | None = None,
    ) -> tuple[bool, str]:
        """Check an action without recording it.

        Unlike `enforce`, this does not increment scope invocations, so a
        denied user approval cannot consume a capability's budget.
        """
        allowed, reason = self.capabilities.check(
            capability, path=path, command=command, url=url
        )
        if not allowed:
            return False, reason

        # A move must pass the boundary check at both endpoints, not only the
        # source it came from.
        for candidate in (path, source, destination):
            if not candidate:
                continue
            allowed, reason = self._check_path_boundaries(candidate)
            if not allowed:
                return False, reason

        if command:
            allowed, reason = self.check_command_denied(command)
            if not allowed:
                return False, reason

        if url:
            allowed, reason = self._check_domain_boundaries(url)
            if not allowed:
                return False, reason

        if action:
            allowed, reason = self.check_resource_limits(action)
            if not allowed:
                return False, reason

        return True, "Allowed"

    def evaluate(
        self,
        capabilities: Capability | list[Capability] | tuple[Capability, ...],
        *,
        path: str | None = None,
        source: str | None = None,
        destination: str | None = None,
        command: str | None = None,
        url: str | None = None,
        action: str | None = None,
        ask: bool = False,
    ) -> tuple[PolicyAction, str]:
        """Evaluate one or more capabilities without recording a use.

        Returns ALLOW, ASK, or DENY and a human-readable reason. ASK is used when
        the policy itself is satisfied but the caller needs user approval; the
        permission gate decides that part from settings.
        """
        entries = (
            [capabilities]
            if isinstance(capabilities, Capability)
            else list(capabilities)
        )
        for capability in entries:
            allowed, reason = self.check(
                capability,
                path=path,
                source=source,
                destination=destination,
                command=command,
                url=url,
                action=action,
            )
            if not allowed:
                return PolicyAction.DENY, reason
        if ask:
            return PolicyAction.ASK, "Approval required"
        return PolicyAction.ALLOW, "Allowed"

    def decide(
        self,
        capabilities: Capability | list[Capability] | tuple[Capability, ...],
        *,
        path: str | None = None,
        source: str | None = None,
        destination: str | None = None,
        command: str | None = None,
        url: str | None = None,
        action: str | None = None,
        ask: bool = False,
    ) -> PolicyAction:
        """Return the gate's policy action for one or more capabilities."""
        return self.evaluate(
            capabilities,
            path=path,
            source=source,
            destination=destination,
            command=command,
            url=url,
            action=action,
            ask=ask,
        )[0]

    def record(
        self,
        capability: Capability,
        *,
        path: str | None = None,
        source: str | None = None,
        destination: str | None = None,
        command: str | None = None,
        url: str | None = None,
        action: str | None = None,
    ) -> tuple[bool, str]:
        """Record a successful capability use for scope and rate limits."""
        # source/destination are accepted for a move; the scope rules count
        # the call once, under the primary path.
        del source, destination
        if action == "create_file":
            self.policy.files_created_count += 1
        return self.capabilities.use(capability, path=path, command=command, url=url)

    def enforce(
        self,
        capability: Capability,
        *,
        path: str | None = None,
        command: str | None = None,
        url: str | None = None,
        action: str | None = None,
    ) -> None:
        """Enforce a policy check, raising PolicyViolation on failure.

        This is the main method tools should call.

        Args:
            capability: The capability needed.
            path: File path (for file operations).
            command: Shell command (for exec operations).
            url: URL (for network operations).
            action: Resource action type.

        Raises:
            PolicyViolation: If the action is not allowed.
        """
        # Check capability
        allowed, reason = self.capabilities.use(
            capability, path=path, command=command, url=url
        )
        if not allowed:
            raise PolicyViolation(
                f"Capability denied: {reason}",
                capability=capability,
                context={"path": path, "command": command, "url": url},
            )

        # Check policy-level restrictions
        if path:
            write = capability in (Capability.FILE_WRITE,
                                   Capability.FILE_DELETE)
            allowed, reason = self.check_file_access(path, write=write)
            if not allowed:
                raise PolicyViolation(
                    f"File access denied: {reason}",
                    capability=capability,
                    context={"path": path},
                )

        if command:
            allowed, reason = self.check_command(command)
            if not allowed:
                raise PolicyViolation(
                    f"Command denied: {reason}",
                    capability=capability,
                    context={"command": command},
                )

        if url:
            allowed, reason = self.check_network(url)
            if not allowed:
                raise PolicyViolation(
                    f"Network access denied: {reason}",
                    capability=capability,
                    context={"url": url},
                )

        if action:
            allowed, reason = self.check_resource_limits(action)
            if not allowed:
                raise PolicyViolation(
                    f"Resource limit: {reason}",
                    capability=capability,
                    context={"action": action},
                )

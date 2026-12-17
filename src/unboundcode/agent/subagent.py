"""Subagent system for specialized task delegation.

Now with Pact capability delegation: subagents receive narrowed
cryptographic delegations from their parent, not blank Provider instances.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, TYPE_CHECKING

from unboundcode.tools.base import Tool, ToolResult

if TYPE_CHECKING:
    from unboundcode.auth.pact_identity import PactIdentityManager, PactSessionInfo


@dataclass
class SubagentConfig:
    """Configuration for a subagent."""

    name: str
    description: str
    system_prompt: str
    allowed_tools: list[str] = field(default_factory=list)  # Empty = all tools
    max_iterations: int = 10


# Pre-defined subagent templates
SUBAGENT_TEMPLATES = {
    "reviewer": SubagentConfig(
        name="Code Reviewer",
        description="Reviews code for bugs, style issues, and improvements",
        system_prompt="""You are a Code Reviewer Agent. Your job is to:
1. Analyze the provided code carefully
2. Identify potential bugs, security issues, and performance problems
3. Suggest improvements for readability and maintainability
4. Check for compliance with best practices

Be thorough but constructive. Provide actionable feedback.""",
        allowed_tools=["file_read", "file_grep", "directory_list"],
        max_iterations=5,
    ),
    "tester": SubagentConfig(
        name="Test Writer",
        description="Writes comprehensive tests for code",
        system_prompt="""You are a Test Writer Agent. Your job is to:
1. Analyze the code that needs testing
2. Write comprehensive unit tests covering edge cases
3. Write integration tests where appropriate
4. Ensure good test coverage

Use pytest style. Include both happy path and error cases.""",
        allowed_tools=["file_read", "file_write", "bash_execute"],
        max_iterations=10,
    ),
    "documenter": SubagentConfig(
        name="Documentation Writer",
        description="Writes and improves documentation",
        system_prompt="""You are a Documentation Writer Agent. Your job is to:
1. Read the code and understand its purpose
2. Write clear, helpful documentation
3. Add docstrings to functions and classes
4. Create README sections as needed

Be concise but comprehensive. Use examples where helpful.""",
        allowed_tools=["file_read", "file_write", "file_edit"],
        max_iterations=8,
    ),
    "debugger": SubagentConfig(
        name="Debugger",
        description="Investigates and fixes bugs",
        system_prompt="""You are a Debugger Agent. Your job is to:
1. Understand the bug or error being reported
2. Investigate the root cause systematically
3. Propose and implement a fix
4. Verify the fix works

Be methodical. Check logs, trace execution, and test your fixes.""",
        allowed_tools=["file_read", "file_grep", "bash_execute", "file_edit"],
        max_iterations=15,
    ),
}


class SubagentTool(Tool):
    """Tool for spawning specialized subagents with Pact delegation."""

    def __init__(
        self,
        pact_identity: PactIdentityManager | None = None,
        parent_session: PactSessionInfo | None = None,
        capability_set: Any | None = None,
        permission_gate: Any | None = None,
        approval_context: Any | None = None,
        project_path: Any | None = None,
        role_models: Any | None = None,
    ):
        self._project_path = project_path
        self._pact_identity = pact_identity
        self._parent_session = parent_session
        # Role -> ModelChoice pins from /swarm-models, kept by reference so
        # picker changes in the same session apply to later delegations.
        self._role_models = role_models
        self._parent_capability_set = capability_set
        self._parent_gate = permission_gate
        self._parent_approval_context = approval_context
        # Workspace inheritance (plan §8): optional providers resolved at
        # spawn time so a subagent spawned after /worktree on inherits the
        # parent's isolated root and mode instead of the construction-time
        # shared checkout.
        self._project_path_provider: Any = None
        self._workspace_mode_provider: Any = None
        # Canonical main project root (memory/checkpoint namespace), separate
        # from the live working root when the parent is in a hidden workspace.
        self._canonical_project_provider: Any = None

    def _resolve_project_path(self) -> Any:
        if self._project_path_provider is not None:
            try:
                resolved = self._project_path_provider()
            except Exception:  # noqa: BLE001 - fall back to the static path
                resolved = None
            if resolved is not None:
                return resolved
        return self._project_path

    def _resolve_workspace_mode(self) -> str | None:
        if self._workspace_mode_provider is not None:
            try:
                return self._workspace_mode_provider()
            except Exception:  # noqa: BLE001
                return None
        return None

    def _resolve_canonical_project(self) -> Any:
        if self._canonical_project_provider is not None:
            try:
                resolved = self._canonical_project_provider()
            except Exception:  # noqa: BLE001 - fall back to the live root
                resolved = None
            if resolved:
                return resolved
        return self._resolve_project_path()

    def configure_parent(
        self,
        permission_gate: Any,
        capability_set: Any,
        pact_identity: Any | None = None,
        parent_session: Any | None = None,
        approval_context: Any | None = None,
        project_path: Any | None = None,
        role_models: Any | None = None,
    ) -> None:
        """Attach the parent's gate and capabilities.

        The child gate is built by intersecting these capabilities with the
        template, so the subagent can never gain a capability the parent lacks.
        """
        self._parent_gate = permission_gate
        self._parent_capability_set = capability_set
        if pact_identity is not None:
            self._pact_identity = pact_identity
        if parent_session is not None:
            self._parent_session = parent_session
        if approval_context is not None:
            self._parent_approval_context = approval_context
        if project_path is not None:
            self._project_path = project_path
        if role_models is not None:
            self._role_models = role_models

    @property
    def name(self) -> str:
        return "spawn_subagent"

    @property
    def description(self) -> str:
        templates = ", ".join(SUBAGENT_TEMPLATES.keys())
        return (
            f"Spawn a specialized subagent to handle a specific task. "
            f"Available templates: {templates}. "
            f"Use this to delegate complex subtasks to focused specialists."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "template": {
                    "type": "string",
                    "enum": list(SUBAGENT_TEMPLATES.keys()),
                    "description": "Subagent template to use",
                },
                "task": {
                    "type": "string",
                    "description": "Specific task for the subagent to complete",
                },
                "context": {
                    "type": "string",
                    "description": "Additional context or files to focus on",
                },
            },
            "required": ["template", "task"],
        }

    @property
    def requires_permission(self) -> bool:
        return True  # Subagents can execute actions

    async def execute(
        self,
        template: str,
        task: str,
        context: str = "",
        **kwargs: Any,
    ) -> ToolResult:
        from unboundcode.agent.loop import AgentLoop
        from unboundcode.auth.capabilities import CapabilitySet
        from unboundcode.auth.gate import PermissionGate
        from unboundcode.auth.policy import PolicyEngine, SandboxPolicy
        from unboundcode.config import get_settings
        from unboundcode.providers.llm import Provider
        from unboundcode.tools import get_default_tools

        if template not in SUBAGENT_TEMPLATES:
            return ToolResult(
                success=False,
                output="",
                error=f"Unknown template: {template}. Available: {list(SUBAGENT_TEMPLATES.keys())}",
            )

        config = SUBAGENT_TEMPLATES[template]

        # Narrow the parent's capabilities to this template first. The same
        # intersected set is used for the child gate and for the Pact
        # delegation, so neither can be wider than the parent.
        settings = getattr(self._parent_gate, "settings", None) or get_settings()
        parent_caps = self._parent_capability_set or CapabilitySet(
            settings.security.profile
        )
        child_caps = _template_capabilities(template).intersect(parent_caps)

        subagent_pact_session = None
        # When Pact is configured at all, say so if a delegation cannot be
        # created (for example, because there is no parent session).
        delegation_requested = self._pact_identity is not None
        if delegation_requested:
            try:
                from unboundcode.auth.capabilities import Capability

                # Map template to Pact capability URIs, then keep only the ones
                # the intersected child set actually holds.
                template_capabilities = {
                    "reviewer": ["file:read", "memory:read"],
                    "tester": ["file:read", "file:write", "shell:execute", "memory:read"],
                    "documenter": ["file:read", "file:write", "memory:read"],
                    "debugger": ["file:read", "shell:execute", "file:write", "memory:read"],
                }
                pact_caps = {
                    "file:read": Capability.FILE_READ,
                    "file:write": Capability.FILE_WRITE,
                    "shell:execute": Capability.EXEC_SHELL,
                    "memory:read": Capability.MEMORY_READ,
                }
                requested = template_capabilities.get(template, ["file:read"])
                caps = [
                    uri
                    for uri in requested
                    if pact_caps.get(uri) is not None
                    and child_caps.has(pact_caps[uri])
                ]
                if caps:
                    subagent_pact_session = self._pact_identity.create_subagent_delegation(
                        parent_session=self._parent_session,
                        capabilities=caps,
                    )
            except Exception:
                subagent_pact_session = None  # Fall back to non-delegated execution

        subagent = None
        try:
            parent_policy = getattr(
                getattr(self._parent_gate, "policy_engine", None), "policy", None
            )
            if parent_policy is not None:
                # A runtime denial added to the parent's policy (for example a
                # session-only denied path) must stay denied in the child.
                child_policy = replace(parent_policy)
                child_policy.denied_paths = list(parent_policy.denied_paths)
                child_policy.denied_commands = list(parent_policy.denied_commands)
                child_policy.denied_domains = list(parent_policy.denied_domains)
                child_policy.allowed_paths = list(parent_policy.allowed_paths)
                child_policy.allowed_commands = list(parent_policy.allowed_commands)
                child_policy.allowed_domains = list(parent_policy.allowed_domains)
            else:
                child_policy = SandboxPolicy.from_settings(settings)
            live_project = self._resolve_project_path()
            gate_project = live_project or getattr(self, "_project_path", None)
            child_gate = PermissionGate(
                child_caps,
                PolicyEngine(
                    capabilities=child_caps,
                    policy=child_policy,
                    base_path=gate_project,
                ),
                settings=settings,
                project_path=gate_project,
            )
            child_gate.audit_log = getattr(self._parent_gate, "audit_log", None)

            # Filter tools if specified
            all_tools = get_default_tools()
            if config.allowed_tools:
                tools = [t for t in all_tools if t.name in config.allowed_tools]
            else:
                tools = all_tools

            # A /swarm-models pin for this template's role wins over the
            # default provider, exactly as in the swarm orchestrator. The
            # template names (reviewer/tester/debugger/documenter) are the
            # swarm role names, so the same pick applies to both paths.
            provider = Provider()
            role_models = self._role_models or {}
            pinned = role_models.get(template) if isinstance(role_models, dict) else None
            if pinned is not None:
                try:
                    from unboundcode.autonomous.swarm_models import build_provider

                    provider = build_provider(pinned)
                except Exception:  # noqa: BLE001 - a bad pin must not block delegation
                    provider = Provider()

            # Create subagent with specialized prompt. The project path is
            # resolved at spawn time so isolated parents pass their hidden
            # workspace root (plan §8), not the construction-time checkout.
            canonical_project = self._resolve_canonical_project()
            subagent = AgentLoop(
                provider=provider,
                tools=tools,
                max_iterations=config.max_iterations,
                # Keep the canonical main root for memory/checkpoint identity
                # while the child works in the inherited live root (a hidden
                # workspace repo when the parent is isolated).
                project_path=canonical_project or live_project,
                worktree_path=live_project,
                system_prompt=config.system_prompt + "\n\n{context_additions}",
                enable_memory=True,
                memory_read_only=True,  # Plan 10.6.6: retrieve memory, never write it
                permission_gate=child_gate,
                pact_session=subagent_pact_session,
            )

            # Workspace inheritance (plan §8): the child's executor adopts
            # the parent's mode so its _policy whitelist override matches
            # the inherited root.
            inherited_mode = self._resolve_workspace_mode()
            if inherited_mode:
                child_executor = getattr(subagent, "tool_executor", None)
                if child_executor is not None:
                    child_executor.workspace_mode = inherited_mode

            # Auto-approval follows the parent, but only for ASK decisions; the
            # child gate still treats every policy denial as final.
            if self._parent_approval_context is not None:
                subagent.approval_context.auto_approve_ask = (
                    self._parent_approval_context.auto_approve_ask
                )
                subagent.approval_context.auto_approve_tools = set(
                    self._parent_approval_context.auto_approve_tools
                )

            # Construct the full task
            full_task = task
            if context:
                full_task = f"{task}\n\nContext:\n{context}"

            # Add delegation context if available; say so when it is not.
            if subagent_pact_session:
                chain_info = (
                    f"\n\n[Security: Running with delegated capabilities from parent session. "
                    f"Identity: {subagent_pact_session.identity.id[:16]}. "
                    f"Chain depth: {len(subagent_pact_session.chain)}.]"
                )
                full_task += chain_info
            elif delegation_requested:
                full_task += (
                    "\n\n[Security: Pact delegation unavailable; running with "
                    "intersected parent capabilities.]"
                )

            # Run subagent
            result = await subagent.run(full_task)

            # Close subagent session
            if subagent_pact_session:
                self._pact_identity.end_session(
                    subagent_pact_session.session_id)

            touched = list(
                getattr(subagent.tool_executor.budget, "touched_paths", [])
            )
            checkpoint_ids = list(
                getattr(subagent.tool_executor, "checkpoint_ids", [])
            )
            return ToolResult(
                success=True,
                output=f"[{config.name}] Completed:\n\n{result}",
                metadata={
                    "touched_paths": touched,
                    "checkpoint_ids": checkpoint_ids,
                },
            )

        except Exception as e:
            # Checkpoints may already have been written before the failure;
            # return their ids so the parent can still rewind or inspect them.
            checkpoint_ids = (
                list(
                    getattr(
                        getattr(subagent, "tool_executor", None),
                        "checkpoint_ids",
                        [],
                    )
                )
                if subagent is not None
                else []
            )
            # Clean up subagent session on error
            if subagent_pact_session:
                try:
                    self._pact_identity.end_session(
                        subagent_pact_session.session_id)
                except Exception:
                    pass
            return ToolResult(
                success=False,
                output="",
                error=f"Subagent error: {str(e)}",
                metadata={
                    "touched_paths": [],
                    "checkpoint_ids": checkpoint_ids,
                },
            )


def _template_capabilities(template: str):
    """Capabilities a subagent template may use, before parent narrowing."""
    from unboundcode.auth.capabilities import Capability, CapabilitySet

    caps = CapabilitySet(profile="subagent")
    if template in ("tester", "debugger"):
        caps.grant(Capability.EXEC_SHELL, reason="Subagent template: shell")
    if template in ("tester", "documenter", "debugger"):
        caps.grant(Capability.FILE_WRITE, reason="Subagent template: write")
    return caps


def configure_subagent_tools(
    tools: list[Any],
    permission_gate: Any,
    capability_set: Any,
    pact_identity: Any | None = None,
    pact_session: Any | None = None,
    approval_context: Any | None = None,
    project_path: Any | None = None,
    role_models: Any | None = None,
    project_path_provider: Any | None = None,
    workspace_mode_provider: Any | None = None,
    canonical_project_provider: Any | None = None,
) -> None:
    """Attach parent security context to every SubagentTool in a list."""
    for tool in tools:
        if isinstance(tool, SubagentTool):
            tool.configure_parent(
                permission_gate,
                capability_set,
                pact_identity,
                pact_session,
                approval_context,
                project_path,
                role_models,
            )
            if project_path_provider is not None:
                tool._project_path_provider = project_path_provider
            if workspace_mode_provider is not None:
                tool._workspace_mode_provider = workspace_mode_provider
            if canonical_project_provider is not None:
                tool._canonical_project_provider = canonical_project_provider

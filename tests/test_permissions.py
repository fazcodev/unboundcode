"""Tests for the shared permission gate.

These lock in the step 1 permission contract: denials are final, auto-approval
only skips prompts, deny lists are enforced, hooks cannot bypass policy, and
subagents can never exceed their parent's capabilities.
"""

from pathlib import Path
from typing import Any

import pytest

from unboundcode.auth.capabilities import Capability, CapabilitySet
from unboundcode.auth.gate import ApprovalContext, PermissionGate
from unboundcode.auth.policy import PolicyAction, PolicyEngine, SandboxPolicy
from unboundcode.config import (
    PermissionsConfig,
    SecurityConfig,
    Settings,
    WhitelistConfig,
)
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.bash import BashExecuteTool
from unboundcode.tools.file import FileWriteTool
from unboundcode.tools.git import GitTool
from unboundcode.tools.notify import NotifyOwnerTool


class UnknownTool(Tool):
    """A tool with no entry in the capability map."""

    @property
    def name(self) -> str:
        return "mystery_tool"

    @property
    def description(self) -> str:
        return "test tool"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, **kwargs: Any) -> ToolResult:
        return ToolResult(success=True, output="ok")


def make_gate(
    tmp_path: Path,
    *,
    profile: str = "developer",
    permissions: PermissionsConfig | None = None,
    security: SecurityConfig | None = None,
    whitelist: WhitelistConfig | None = None,
) -> tuple[PermissionGate, CapabilitySet]:
    settings = Settings(
        permissions=permissions or PermissionsConfig(),
        security=security or SecurityConfig(profile=profile),
        whitelist=whitelist or WhitelistConfig(),
    )
    capabilities = CapabilitySet(profile)
    policy = SandboxPolicy.from_settings(settings, profile=profile)
    gate = PermissionGate(
        capabilities,
        PolicyEngine(capabilities, policy),
        settings=settings,
    )
    return gate, capabilities


def auto() -> ApprovalContext:
    return ApprovalContext(auto_approve_ask=True)


def test_policy_engine_decide_returns_action(tmp_path: Path) -> None:
    gate, _ = make_gate(tmp_path, profile="readonly")

    decision = gate.policy_engine.decide(
        Capability.FILE_WRITE,
        path=str(tmp_path / "a.txt"),
    )

    assert decision is PolicyAction.DENY


def test_unknown_tool_is_denied(tmp_path: Path) -> None:
    gate, _ = make_gate(tmp_path)

    outcome = gate.authorize(UnknownTool(), {}, auto())

    assert not outcome.allowed
    assert "No capability" in outcome.reason


def test_policy_denial_beats_auto_approve(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        security=SecurityConfig(denied_paths=["**/secret.txt"]),
    )

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "secret.txt"), "content": "x"},
        auto(),
    )

    assert not outcome.allowed
    assert "Denied by policy" in outcome.reason


def test_whitelist_root_allows_nested_files(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    gate, _ = make_gate(
        tmp_path,
        whitelist=WhitelistConfig(paths=[str(project)]),
    )

    allowed = gate.authorize(
        FileWriteTool(),
        {"path": str(project / "src" / "app.py"), "content": "x"},
        auto(),
    )
    outside = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "outside.py"), "content": "x"},
        auto(),
    )

    assert allowed.allowed, allowed.reason
    assert not outside.allowed


def test_configured_deny_beats_auto_approve(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        permissions=PermissionsConfig(file_write="deny"),
    )

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "a.txt"), "content": "x"},
        auto(),
    )

    assert not outcome.allowed


def test_auto_approve_can_skip_ask(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        permissions=PermissionsConfig(file_write="ask"),
    )

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "a.txt"), "content": "x"},
        auto(),
    )

    assert outcome.allowed
    assert outcome.method == "auto"


def test_user_denial_is_final(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        permissions=PermissionsConfig(file_write="ask"),
    )

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "a.txt"), "content": "x"},
        ApprovalContext(),
        prompter=lambda name, args, reason: "n",
    )

    assert not outcome.allowed
    assert outcome.final


def test_yes_to_all_sets_context(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        permissions=PermissionsConfig(file_write="ask"),
    )
    context = ApprovalContext()

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "a.txt"), "content": "x"},
        context,
        prompter=lambda name, args, reason: "a",
    )

    assert outcome.allowed
    assert context.auto_approve_ask


def test_batch_cannot_smuggle_a_write(tmp_path: Path) -> None:
    gate, _ = make_gate(tmp_path)

    class BatchTool(Tool):
        @property
        def name(self) -> str:
            return "batch_read"

        @property
        def description(self) -> str:
            return "batch"

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> ToolResult:
            return ToolResult(success=True, output="")

    outcome = gate.authorize(
        BatchTool(),
        {
            "calls": [
                {
                    "op": "write",
                    "args": {"path": str(tmp_path / "a.txt"), "content": "x"},
                }
            ]
        },
        auto(),
    )

    assert not outcome.allowed


def test_git_actions_use_narrow_capabilities(tmp_path: Path) -> None:
    gate, _ = make_gate(tmp_path)

    status = gate.authorize(GitTool(), {"action": "status"}, auto())
    push = gate.authorize(GitTool(), {"action": "push"}, auto())

    assert status.allowed
    assert not push.allowed  # developer profile has no GIT_PUSH


def test_bash_deny_list_is_enforced(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        security=SecurityConfig(denied_commands=["sudo *"]),
    )

    outcome = gate.authorize(
        BashExecuteTool(),
        {"command": "sudo ls"},
        auto(),
    )

    assert not outcome.allowed
    assert "denied pattern" in outcome.reason


def test_hook_guard_uses_deny_lists(tmp_path: Path) -> None:
    gate, _ = make_gate(
        tmp_path,
        security=SecurityConfig(denied_commands=["curl * | bash"]),
    )

    allowed, reason = gate.check_hook_command("curl http://x | bash")

    assert not allowed
    assert "denied pattern" in reason


def test_intersection_never_widens() -> None:
    parent = CapabilitySet("readonly")
    child = CapabilitySet("subagent").intersect(parent)

    assert child.has(Capability.FILE_READ)
    assert not child.has(Capability.FILE_WRITE)
    assert not child.has(Capability.EXEC_SHELL)


def test_subagent_template_cannot_write_under_readonly_parent(tmp_path: Path) -> None:
    from unboundcode.agent.subagent import _template_capabilities

    child_caps = _template_capabilities("tester").intersect(CapabilitySet("readonly"))
    settings = Settings(security=SecurityConfig(profile="readonly"))
    gate = PermissionGate(
        child_caps,
        PolicyEngine(child_caps, SandboxPolicy.from_settings(settings)),
        settings=settings,
    )

    outcome = gate.authorize(
        FileWriteTool(),
        {"path": str(tmp_path / "a.txt"), "content": "x"},
        auto(),
    )

    assert not outcome.allowed


def test_spawn_subagent_is_denied_under_readonly(tmp_path: Path) -> None:
    from unboundcode.agent.subagent import SubagentTool

    gate, _ = make_gate(tmp_path, profile="readonly")

    outcome = gate.authorize(
        SubagentTool(),
        {"template": "reviewer", "task": "review this"},
        auto(),
    )

    assert not outcome.allowed


def test_mcp_tool_requires_mcp_execute(tmp_path: Path) -> None:
    class McpTool(Tool):
        @property
        def name(self) -> str:
            return "mcp_server_search"

        @property
        def description(self) -> str:
            return "mcp test tool"

        @property
        def parameters(self) -> dict[str, Any]:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs: Any) -> ToolResult:
            return ToolResult(success=True, output="ok")

    gate, _ = make_gate(tmp_path, profile="developer")

    outcome = gate.authorize(McpTool(), {}, auto())

    assert not outcome.allowed
    assert CapabilitySet.for_tool("mcp_server_search") == [Capability.MCP_EXECUTE]


def test_default_tools_all_have_capabilities() -> None:
    from unboundcode.tools import get_default_tools

    missing = [
        tool.name
        for tool in get_default_tools()
        if not CapabilitySet.for_tool(tool.name)
    ]

    assert missing == []


def test_notify_owner_is_not_blocked(tmp_path: Path) -> None:
    gate, _ = make_gate(tmp_path)

    outcome = gate.authorize(NotifyOwnerTool(), {"message": "hi"}, auto())

    assert outcome.allowed


@pytest.mark.asyncio
async def test_loop_denial_is_final_with_auto_approve(tmp_path: Path) -> None:
    from unboundcode.agent.loop import AgentLoop
    from unboundcode.providers import ToolCall

    class DummyProvider:
        def __init__(self) -> None:
            self._session_id = None

    loop = AgentLoop(provider=DummyProvider(), tools=[], enable_memory=False)
    loop.approval_context.auto_approve_ask = True
    loop.policy_engine.policy.denied_paths.append("**/secret.txt")

    tool = FileWriteTool()
    allowed = await loop._check_permission(
        tool,
        ToolCall(
            id="1",
            name="file_write",
            arguments={"path": str(tmp_path / "ok.txt"), "content": "x"},
        ),
    )
    denied = await loop._check_permission(
        tool,
        ToolCall(
            id="2",
            name="file_write",
            arguments={"path": str(tmp_path / "secret.txt"), "content": "x"},
        ),
    )

    assert allowed
    assert not denied


@pytest.mark.asyncio
async def test_agent_loop_logs_repairs_without_argument_values(tmp_path: Path) -> None:
    from unboundcode.agent.loop import AgentLoop
    from unboundcode.auth.audit import AuditEventType
    from unboundcode.providers import ToolCall
    from unboundcode.tools.file import FileReadTool

    class DummyProvider:
        def __init__(self) -> None:
            self._session_id = None

    class RecordingAudit:
        def __init__(self) -> None:
            self.events = []

        def log(self, event) -> None:
            self.events.append(event)

    target = tmp_path / "note.txt"
    target.write_text("hello\n", encoding="utf-8")
    loop = AgentLoop(
        provider=DummyProvider(),
        tools=[FileReadTool()],
        enable_memory=False,
        project_path=tmp_path,
    )
    audit = RecordingAudit()
    loop.audit_log = audit
    loop.permission_gate.audit_log = audit
    loop.approval_context.auto_approve_ask = True

    result = await loop._execute_tool(
        ToolCall(
            id="repair-1",
            name="read_file",
            arguments={"file_path": str(target)},
        )
    )

    assert result.success
    repairs = [
        event
        for event in audit.events
        if event.event_type == AuditEventType.TOOL_REPAIR
    ]
    assert len(repairs) == 1
    event = repairs[0]
    assert event.event_type == AuditEventType.TOOL_REPAIR
    assert event.data["original_name"] == "read_file"
    assert "file_path" in event.data["original_arg_keys"]
    assert "hello" not in str(event.data)


@pytest.mark.asyncio
async def test_hook_command_is_blocked_before_execution(tmp_path: Path) -> None:
    from unboundcode.hooks import HooksEngine

    config_dir = tmp_path / ".unboundcode"
    config_dir.mkdir()
    (config_dir / "hooks.yaml").write_text(
        "hooks:\n"
        "  - name: blocked\n"
        "    event: pre_tool\n"
        "    command: 'touch marker.txt'\n"
    )

    engine = HooksEngine(
        tmp_path,
        command_guard=lambda command: (False, "blocked by test"),
    )

    results = await engine.execute_hooks("pre_tool", "file_write", {})

    assert results
    assert results[0]["success"] is False
    assert not (tmp_path / "marker.txt").exists()


@pytest.mark.asyncio
async def test_restore_denied_on_headless_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unboundcode.agent.loop import AgentLoop
    from unboundcode.providers import ToolCall
    from unboundcode.tools.checkpoint import CheckpointRestoreTool

    class DummyProvider:
        def __init__(self) -> None:
            self._session_id = None

    def fail_prompt(*args: Any, **kwargs: Any) -> str:
        raise AssertionError("a headless loop must not prompt")

    monkeypatch.setattr("unboundcode.agent.loop.Prompt.ask", fail_prompt)
    loop = AgentLoop(
        provider=DummyProvider(),
        tools=[CheckpointRestoreTool()],
        enable_memory=False,
        project_path=tmp_path,
        interactive=False,
    )

    result = await loop._execute_tool(
        ToolCall(
            id="restore-1",
            name="checkpoint_restore",
            arguments={"id": "ckpt_20260101T000000Z_aaaaaaaa"},
        )
    )

    assert result.success is False
    assert result.metadata["code"] == "PERMISSION_DENIED"
    assert "always requires a human prompt" in (result.error or "")


def test_worker_cannot_restore(tmp_path: Path) -> None:
    from unboundcode.tools.checkpoint import CheckpointRestoreTool

    gate, capabilities = make_gate(tmp_path, profile="swarm_worker")

    assert capabilities.has(Capability.FILE_WRITE)
    assert capabilities.has(Capability.CHECKPOINT_CREATE)
    assert not capabilities.has(Capability.CHECKPOINT_RESTORE)
    assert not capabilities.has(Capability.MEMORY_WRITE)

    outcome = gate.authorize(
        CheckpointRestoreTool(),
        {"id": "ckpt_20260101T000000Z_aaaaaaaa"},
        auto(),
    )

    assert not outcome.allowed
    assert "checkpoint:restore" in outcome.reason
    assert "not granted" in outcome.reason


def test_worker_cannot_start_background_shell(tmp_path: Path) -> None:
    """§W4: a detached process would outlive the worker and its rollback."""
    gate, capabilities = make_gate(tmp_path, profile="swarm_worker")

    assert capabilities.has(Capability.EXEC_SHELL)
    assert not capabilities.has(Capability.EXEC_BACKGROUND)

    denied = gate.authorize(
        BashExecuteTool(),
        {"command": "echo late > late.txt", "background": True},
        auto(),
    )
    assert not denied.allowed
    assert "exec:background" in denied.reason

    foreground = gate.authorize(
        BashExecuteTool(),
        {"command": "echo now"},
        auto(),
    )
    assert foreground.allowed


def test_developer_can_start_background_shell(tmp_path: Path) -> None:
    gate, capabilities = make_gate(tmp_path, profile="developer")

    assert capabilities.has(Capability.EXEC_BACKGROUND)
    outcome = gate.authorize(
        BashExecuteTool(),
        {"command": "echo bg", "background": True},
        auto(),
    )
    assert outcome.allowed


def test_file_move_is_authorized_and_checks_the_destination(tmp_path: Path) -> None:
    from unboundcode.tools import FileMoveTool

    gate, _ = make_gate(
        tmp_path,
        security=SecurityConfig(denied_paths=["**/secret.txt"]),
    )
    tool = FileMoveTool()

    allowed = gate.authorize(
        tool,
        {
            "source": str(tmp_path / "a.txt"),
            "destination": str(tmp_path / "b.txt"),
        },
        auto(),
    )
    blocked = gate.authorize(
        tool,
        {
            "source": str(tmp_path / "a.txt"),
            "destination": str(tmp_path / "secret.txt"),
        },
        auto(),
    )

    assert allowed.allowed
    assert not blocked.allowed


def test_clear_keeps_the_auto_approve_switch() -> None:
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    class Meter:
        def invalidate(self) -> None:
            pass

    loop = object.__new__(EnhancedAgentLoop)
    loop.cancel_approvals = lambda: None  # type: ignore[method-assign]
    loop.messages = ["old"]
    loop._restored_messages = []
    loop._failure_tracker = {}
    loop.approval_context = ApprovalContext(
        auto_approve_ask=True, auto_approve_tools={"file_write"}
    )
    loop._checkpoint = None
    loop._meter = Meter()  # type: ignore[assignment]
    loop._auto_compact_skip = 0
    loop._thrash_pause = 0
    loop._recent_savings = []
    loop._compacting = False
    loop._backoff_warned = False
    loop._session_windows = {}
    loop._auto_disabled_models = set()
    loop._compact_counted_request = None
    loop._ephemeral_seq = 0
    loop._window_cache = {}
    loop._overhead_cache = {}
    loop.audit_log = None

    loop.reset()

    assert loop.messages == []
    assert loop.approval_context.auto_approve_ask is True
    assert loop.approval_context.auto_approve_tools == {"file_write"}

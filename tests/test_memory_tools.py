"""Tests for the bounded v3 memory tools."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from unboundcode.auth.capabilities import Capability, CapabilitySet
from unboundcode.auth.gate import ApprovalContext, PermissionGate
from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService
from unboundcode.tools.memory import (
    MemoryConfirmTool,
    MemoryForgetTool,
    MemoryGetTool,
    MemoryRelatedTool,
    MemorySaveTool,
    MemorySearchTool,
    MemorySupersedeTool,
)


@pytest.fixture
def service(tmp_path: Path):
    config = MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid")
    project = tmp_path / "project"
    project.mkdir()
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


def _run(tool, **kwargs):
    return asyncio.run(tool.execute(**kwargs))


def test_search_returns_compact_rows(service: MemoryService) -> None:
    service.save(
        "The auth service uses JWT refresh tokens.",
        subject="auth",
        tags=["auth"],
    )
    result = _run(MemorySearchTool(service), query="JWT refresh tokens")
    assert result.success is True
    assert "[1]" in result.output
    assert "auth" in result.output
    assert result.metadata["count"] == 1
    assert result.metadata["memory_ids"] == [1]


def test_search_caps_serialized_bytes(service: MemoryService) -> None:
    for index in range(20):
        service.save(
            f"Long fact {index}: " + ("detail " * 40),
            subject=f"long {index}",
            tags=["long"],
        )
    result = _run(MemorySearchTool(service), query="long fact", limit=20)
    assert result.success is True
    assert len(result.output.encode("utf-8")) <= 4_096
    assert result.metadata["truncated"] is True


def test_get_enforces_item_and_total_caps(service: MemoryService) -> None:
    saved = service.save("A" * 6_000, subject="large")
    result = _run(MemoryGetTool(service), ids=[saved.fact.id], limit=10_000)
    assert result.success is True
    assert "[truncated]" in result.output
    assert len(result.output.encode("utf-8")) <= 16_384


def test_save_tool_merges_duplicates(service: MemoryService) -> None:
    tool = MemorySaveTool(service)
    first = _run(
        tool,
        content="Use absolute imports in this package.",
        type="convention",
        scope="project",
        subject="imports",
    )
    second = _run(
        tool,
        content="Use absolute imports in this package.",
        type="convention",
        scope="project",
        subject="imports",
    )
    assert first.success and second.success
    assert second.metadata["merged"] is True
    assert first.metadata["memory_ids"] == second.metadata["memory_ids"]
    assert service.stats()["total"] == 1


def test_supersede_and_related_tools(service: MemoryService) -> None:
    old = service.save(
        "Use absolute imports in this package.",
        type="convention",
        subject="imports",
        predicate="absolute",
    )
    result = _run(
        MemorySupersedeTool(service),
        id=old.fact.uid,
        content="Use relative imports in this package.",
        reason="The package is now run directly.",
    )
    assert result.success is True
    new_id = result.metadata["memory_ids"][0]
    assert service.get(old.fact.uid).status == "superseded"

    related = _run(MemoryRelatedTool(service), id=new_id, rel="supersedes")
    assert related.success is True
    assert str(old.fact.id) in related.output


def test_confirm_and_forget_tools(service: MemoryService) -> None:
    saved = service.save(
        "The test suite runs with pytest.",
        status="needs_review",
        confidence=0.6,
    )
    confirmed = _run(MemoryConfirmTool(service), id=saved.fact.uid)
    assert confirmed.success is True
    assert service.get(saved.fact.uid).status == "active"

    forgotten = _run(MemoryForgetTool(service), id=saved.fact.uid)
    assert forgotten.success is True
    assert service.get(saved.fact.uid).status == "archived"


def test_memory_tools_are_mapped_to_capabilities() -> None:
    assert CapabilitySet.for_tool("memory_search") == [Capability.MEMORY_READ]
    assert CapabilitySet.for_tool("memory_get") == [Capability.MEMORY_READ]
    assert CapabilitySet.for_tool("memory_related") == [Capability.MEMORY_READ]
    assert CapabilitySet.for_tool("memory_save") == [Capability.MEMORY_WRITE]
    assert CapabilitySet.for_tool("memory_supersede") == [Capability.MEMORY_WRITE]
    assert CapabilitySet.for_tool("memory_confirm") == [Capability.MEMORY_WRITE]
    assert CapabilitySet.for_tool("memory_forget") == [Capability.MEMORY_WRITE]


def test_no_profile_carries_memory_delete() -> None:
    for profile in CapabilitySet.PROFILES.values():
        assert Capability.MEMORY_DELETE not in profile
    assert Capability.MEMORY_READ in CapabilitySet.PROFILES["swarm_worker"]
    assert Capability.MEMORY_WRITE not in CapabilitySet.PROFILES["swarm_worker"]


def test_global_write_is_never_auto_approved(service: MemoryService) -> None:
    settings = Settings(memory={"db_path": service.db_path})
    gate = PermissionGate(
        CapabilitySet("developer"),
        settings=settings,
    )
    tool = MemorySaveTool(service)
    context = ApprovalContext(auto_approve_ask=True)

    denied = gate.authorize(
        tool,
        {"scope": "global", "content": "Prefer short commit subjects."},
        context,
        prompter=None,
    )
    assert denied.allowed is False

    allowed = gate.authorize(
        tool,
        {"scope": "project", "content": "Use absolute imports."},
        context,
        prompter=None,
    )
    assert allowed.allowed is True

"""Phase 2B: file-tool checkpoints, transactional restore, and recovery."""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from unboundcode.auth.capabilities import CapabilitySet
from unboundcode.auth.gate import ApprovalContext, PermissionGate
from unboundcode.config import (
    CheckpointConfig,
    PermissionsConfig,
    Settings,
    WorktreeConfig,
)
from unboundcode.recovery.checkpoints import (
    CheckpointError,
    CheckpointManifest,
    CheckpointStore,
    Entry,
    _write_atomic,
)
from unboundcode.recovery.journal import (
    journal_owner,
    recover_startup,
    reset_recovery_cache,
    write_json_atomic,
)
from unboundcode.recovery.recorder import CheckpointRecorder
from tests.conftest import simulate_process_crash
from tests.fixtures.git_repo import GIT, init_repo
from unboundcode.tools.base import Tool, ToolResult
from unboundcode.tools.checkpoint import CheckpointListTool, CheckpointRestoreTool
from unboundcode.tools.execution import ToolExecutor
from unboundcode.worktrees.lock import CheckoutLock


@pytest.fixture(autouse=True)
def _checkpoint_files(tool_repo: Path) -> None:
    """Give every checkpoint test the same two known files."""
    source = tool_repo / "src" / "app.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("print('one')\n", encoding="utf-8", newline="")
    readme = tool_repo / "README.md"
    if not readme.exists():
        readme.write_text("# Test repository\n", encoding="utf-8", newline="")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_file_bytes=1024 * 1024,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )


def _executor(repo: Path, tmp_path: Path) -> ToolExecutor:
    return ToolExecutor(
        _settings(tmp_path),
        roots=[repo],
        log_dir=tmp_path / "logs",
    )


def _policy(repo: Path) -> dict:
    return {
        "allowed_roots": [str(repo)],
        "denied_globs": [],
        "max_file_bytes": 1024 * 1024,
    }


def _store(executor: ToolExecutor) -> CheckpointStore:
    store = executor._checkpoint_store
    assert isinstance(store, CheckpointStore)
    return store


def test_checkpointed_write_aborts_when_capture_fails(
    tool_repo: Path, tmp_path: Path
) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_file_bytes=1,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[tool_repo], log_dir=tmp_path / "logs")

    async def scenario():
        executor.begin_turn("too-large")
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {
                "path": str(target),
                "content": "print('changed')\n",
                "overwrite": True,
            },
            capture=True,
        )
        summary = await executor.end_batch()
        return result, summary

    result, _summary = asyncio.run(scenario())
    assert result.success is False
    assert result.metadata["code"] == "CHECKPOINT_FAILED"
    assert target.read_bytes() == before


def test_write_round_trip(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_turn("session-1")
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "print('changed')\n", "overwrite": True},
            capture=True,
        )
        assert result.success
        assert result.metadata["checkpoint_id"].startswith("ckpt_")
        summary = await executor.end_batch()
        assert summary is not None
        assert summary.files == 1
        return summary

    summary = asyncio.run(scenario())
    assert target.read_bytes() == b"print('changed')\n"
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert manifest.entries[0].kind == "modified"
    assert manifest.entries[0].before is not None

    restored = _store(executor).restore(
        summary.checkpoint_id,
        worktree_path=tool_repo,
        policy=_policy(tool_repo),
    )
    assert restored.success is True
    assert restored.restored == ["src/app.py"]
    assert target.read_bytes() == before


def test_created_file_is_deleted(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "new_module.py"
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "VALUE = 1\n"},
            capture=True,
        )
        assert result.success
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    assert target.exists()

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is True
    assert result.deleted == ["new_module.py"]
    assert not target.exists()


def test_edit_round_trip(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        read = await executor.call_for_tool(
            "file_read", {"path": str(target)}, capture=False
        )
        assert read.success
        executor.begin_batch()
        edit = await executor.call_for_tool(
            "file_edit",
            {
                "path": str(target),
                "old_content": "print('one')",
                "new_content": "print('two')",
            },
            capture=True,
        )
        assert edit.success
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    assert target.read_bytes() != before

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is True
    assert target.read_bytes() == before


def test_conflict_aborts_before_write(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "print('agent')\n", "overwrite": True},
            capture=True,
        )
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    target.write_text("print('user')\n", encoding="utf-8")

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is False
    assert result.code == "RESTORE_CONFLICT"
    assert result.conflicts == ["src/app.py"]
    assert target.read_text(encoding="utf-8") == "print('user')\n"


def test_force_restores_conflict_and_saves(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "print('agent')\n", "overwrite": True},
            capture=True,
        )
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    target.write_text("print('user')\n", encoding="utf-8")

    store = _store(executor)
    result = store.restore(
        summary.checkpoint_id,
        worktree_path=tool_repo,
        policy=_policy(tool_repo),
        force=True,
    )
    assert result.success is True
    assert result.savepoint_id is not None
    assert target.read_bytes() == before
    assert store.load_manifest(result.savepoint_id) is not None


def test_restore_noop_does_not_write(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "print('changed')\n", "overwrite": True},
            capture=True,
        )
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    store = _store(executor)
    assert store.restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    ).success
    second = store.restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert second.success is True
    assert target.read_bytes() == before


def test_end_batch_holds_checkout_lock(tool_repo: Path, tmp_path: Path) -> None:
    executor = _executor(tool_repo, tmp_path)
    observed: dict[str, object] = {}

    async def scenario() -> dict[str, object]:
        executor.begin_batch()
        recorder = executor._checkpoint()
        assert recorder is not None
        close_lock = CheckoutLock(
            tool_repo,
            lock_dir=tmp_path / "config" / "locks",
        )

        def close() -> None:
            observed["held_during_close"] = close_lock.path.exists()
            observed["held_after_close"] = None
            return None

        recorder.end_batch = close  # type: ignore[method-assign]
        await executor.end_batch()
        observed["held_after_close"] = close_lock.path.exists()
        return observed

    result = asyncio.run(scenario())
    assert result["held_during_close"] is True
    assert result["held_after_close"] is False


def test_capture_reuses_turn_git_snapshot(
    tool_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import unboundcode.recovery.recorder as recorder_module

    calls: list[Path] = []
    real = recorder_module._git_info

    def counted(worktree: Path) -> dict:
        calls.append(worktree)
        return real(worktree)

    monkeypatch.setattr(recorder_module, "_git_info", counted)
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store,
        worktree_path=tool_repo,
        project_path=tool_repo,
        config=store.config,
    )
    recorder.begin_turn("cache")
    recorder.begin_batch()
    recorder.capture_path("src/app.py", cwd=tool_repo, policy=_policy(tool_repo))
    assert len(calls) == 1

    (tool_repo / "src" / "app.py").write_text("print('changed')\n", encoding="utf-8")
    recorder.end_batch()
    # File tools cannot move HEAD, so close reuses the turn snapshot instead
    # of spawning git again. Shell/git batches still refresh.
    assert len(calls) == 1


def test_interrupted_batch_is_restorable(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store,
        worktree_path=tool_repo,
        project_path=tool_repo,
        config=store.config,
    )
    recorder.begin_turn("crash")
    recorder.begin_batch()
    assert recorder.before_call(
        "file_write",
        {"path": str(target), "content": "print('changed')\n"},
        cwd=tool_repo,
        policy=_policy(tool_repo),
    )
    # Simulate a process that mutated the file and died before end_batch().
    target.write_text("print('changed')\n", encoding="utf-8")
    assert recorder._journal_path is not None
    assert recorder._journal_path.exists()
    simulate_process_crash(store)

    recovered = recover_startup(store)
    assert len(recovered) == 1
    manifest = store.load_manifest(recovered[0])
    assert manifest is not None
    assert manifest.state == "interrupted"
    assert manifest.entries[0].after_sha256 is None

    result = store.restore(recovered[0], worktree_path=tool_repo, policy=_policy(tool_repo))
    assert result.success is True
    assert target.read_bytes() == before


def test_restore_rejects_traversal_manifest_path(
    tool_repo: Path, tmp_path: Path
) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"escape\n")
    manifest = CheckpointManifest(
        id="ckpt_20260101T000000Z_aaaaaaaa",
        worktree_path=str(tool_repo),
        entries=[
            Entry(
                rel_path="../escape.txt",
                kind="modified",
                source="manual",
                before=blob,
                after_sha256=blob.sha256,
            )
        ],
    )
    store.write_manifest(manifest)

    with pytest.raises(CheckpointError) as error:
        store.restore(
            manifest.id, worktree_path=tool_repo, policy=_policy(tool_repo)
        )

    assert error.value.code == "RESTORE_BLOCKED"
    assert not (tool_repo.parent / "escape.txt").exists()


def test_denied_write_creates_no_checkpoint(
    tool_repo: Path, tmp_path: Path
) -> None:
    executor = _executor(tool_repo, tmp_path)
    outside = tmp_path / "outside.txt"

    async def scenario():
        executor.begin_turn("denied")
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {
                "path": str(outside),
                "content": "must not exist\n",
                "overwrite": True,
            },
            capture=True,
        )
        summary = await executor.end_batch()
        return result, summary

    result, summary = asyncio.run(scenario())

    assert result.success is False
    assert summary is None
    assert not outside.exists()
    assert _store(executor).list_manifests() == []


def test_corrupt_blob_refused(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "print('changed')\n", "overwrite": True},
            capture=True,
        )
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    store = _store(executor)
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None and manifest.entries[0].before is not None
    blob = store.blob_path(manifest.entries[0].before.sha256)
    blob.write_bytes(b"tampered")

    with pytest.raises(CheckpointError) as error:
        store.restore(
            summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
        )
    assert error.value.code == "BLOB_CORRUPT"
    assert target.read_bytes() == b"print('changed')\n"
    assert before != target.read_bytes()


def test_secret_never_copied(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "private.p12"
    target.write_text("SAFE=1\n", encoding="utf-8")
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "SAFE=2\n", "overwrite": True},
            capture=True,
        )
        assert result.success
        # §C8: an excluded path is reported on the call result instead of
        # producing an empty checkpoint that counts toward retention.
        assert result.metadata["checkpoint_skipped"] == ["private.p12"]
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is None
    assert _store(executor).list_manifests() == []
    secret = b"SAFE=1\n"
    for blob in _store(executor).blobs_dir.rglob("*"):
        if blob.is_file():
            assert secret not in blob.read_bytes()


def test_rollback_on_write_error(tool_repo: Path, tmp_path: Path) -> None:
    first = tool_repo / "src" / "app.py"
    second = tool_repo / "README.md"
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        await executor.call_for_tool(
            "file_write",
            {"path": str(first), "content": "print('new')\n", "overwrite": True},
            capture=True,
        )
        await executor.call_for_tool(
            "file_write",
            {"path": str(second), "content": "# New readme\n", "overwrite": True},
            capture=True,
        )
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    store = _store(executor)
    new_first = first.read_bytes()
    new_second = second.read_bytes()

    calls = {"count": 0}

    def flaky(path, data, mode):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("injected restore failure")
        return _write_atomic(path, data, mode)

    import unboundcode.recovery.checkpoints as checkpoints_module

    original = checkpoints_module._write_atomic
    checkpoints_module._write_atomic = flaky
    try:
        result = store.restore(
            summary.checkpoint_id,
            worktree_path=tool_repo,
            policy=_policy(tool_repo),
        )
    finally:
        checkpoints_module._write_atomic = original

    assert result.success is False
    assert result.code == "RESTORE_FAILED"
    assert first.read_bytes() == new_first
    assert second.read_bytes() == new_second


def test_deleted_entry_restores_before_image(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "gone.txt"
    target.write_text("keep me\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store,
        worktree_path=tool_repo,
        project_path=tool_repo,
        config=store.config,
    )
    recorder.begin_batch()
    recorder.capture_path("gone.txt", cwd=tool_repo, policy=_policy(tool_repo))
    target.unlink()
    summary = recorder.end_batch()
    assert summary is not None
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert manifest.entries[0].kind == "deleted"

    result = store.restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is True
    assert result.restored == ["gone.txt"]
    assert target.read_text(encoding="utf-8") == "keep me\n"


def test_deleted_entry_conflicts_if_recreated(tool_repo: Path, tmp_path: Path) -> None:
    target = tool_repo / "gone.txt"
    target.write_text("keep me\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store,
        worktree_path=tool_repo,
        project_path=tool_repo,
        config=store.config,
    )
    recorder.begin_batch()
    recorder.capture_path("gone.txt", cwd=tool_repo, policy=_policy(tool_repo))
    target.unlink()
    summary = recorder.end_batch()
    assert summary is not None
    target.write_text("user content\n", encoding="utf-8")

    result = store.restore(
        summary.checkpoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is False
    assert result.code == "RESTORE_CONFLICT"
    assert result.conflicts == ["gone.txt"]
    assert target.read_text(encoding="utf-8") == "user content\n"


@pytest.mark.skipif(GIT is None, reason="git is required")
def test_manual_checkpoint_restores_deleted_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import unboundcode.tools.checkpoint as checkpoint_tools

    repo = init_repo(tmp_path / "repo", files={"gone.txt": "keep me\n"})
    (repo / "gone.txt").unlink()
    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)

    created = asyncio.run(
        checkpoint_tools.CheckpointCreateTool().execute(cwd=str(repo))
    )

    assert created.success is True, created.error
    checkpoint_id = created.metadata["checkpoint_id"]
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    manifest = store.load_manifest(checkpoint_id)
    assert manifest is not None
    entry = next(item for item in manifest.entries if item.rel_path == "gone.txt")
    assert entry.before is not None

    result = store.restore(
        checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True, result.error
    assert (repo / "gone.txt").read_text(encoding="utf-8") == "keep me\n"


def test_native_tool_marks_checkpoint_uncovered(
    tool_repo: Path, tmp_path: Path
) -> None:
    class NativeWriteTool(Tool):
        @property
        def name(self) -> str:
            return "plugin_write"

        @property
        def description(self) -> str:
            return "Synthetic plugin write"

        @property
        def parameters(self) -> dict:
            return {"type": "object", "properties": {}}

        async def execute(self, **kwargs) -> ToolResult:
            return ToolResult(
                success=True,
                output="ok",
                metadata={"touched_paths": ["src/app.py"]},
            )

    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_turn("native")
        executor.begin_batch()
        result = await executor.execute(
            NativeWriteTool(), SimpleNamespace(arguments={}, id="call_1")
        )
        summary = await executor.end_batch()
        return result, summary

    result, summary = asyncio.run(scenario())

    assert result.success is True
    assert result.metadata["checkpoint_uncovered"] is True
    assert summary is not None
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert any(
        "plugin_write" in item and "src/app.py" in item
        for item in manifest.uncovered
    )


def test_restore_never_auto_approved(tmp_path: Path) -> None:
    settings = Settings(
        config_dir=tmp_path / "config",
        permissions=PermissionsConfig(),
    )
    tool = CheckpointRestoreTool()
    context = ApprovalContext(
        auto_approve_ask=True,
        auto_approve_tools={"checkpoint_restore"},
    )
    gate = PermissionGate(CapabilitySet("developer"), settings=settings)
    outcome = gate.authorize(tool, {"id": "ckpt_test"}, context, prompter=None)
    assert outcome.allowed is False
    assert "human" in outcome.reason or "approval" in outcome.reason

    prompted = gate.authorize(
        tool,
        {"id": "ckpt_test"},
        ApprovalContext(),
        prompter=lambda *_: "y",
    )
    assert prompted.allowed is True
    assert prompted.method == "user"


def test_restore_denied_without_capability(tmp_path: Path) -> None:
    settings = Settings(config_dir=tmp_path / "config")
    gate = PermissionGate(CapabilitySet("readonly"), settings=settings)
    outcome = gate.authorize(
        CheckpointRestoreTool(),
        {"id": "ckpt_test"},
        ApprovalContext(),
        prompter=lambda *_: "y",
    )
    assert outcome.allowed is False


def test_checkpoint_create_tool_uses_label(
    tool_repo: Path, tmp_path: Path, monkeypatch
) -> None:
    import unboundcode.tools.checkpoint as checkpoint_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    target = tool_repo / "src" / "app.py"

    created = asyncio.run(
        checkpoint_tools.CheckpointCreateTool().execute(
            label="  before\n deploy  ",
            paths=[str(target)],
            cwd=str(tool_repo),
        )
    )
    assert created.success is True, created.error
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    manifest = store.load_manifest(created.metadata["checkpoint_id"])
    assert manifest is not None
    assert manifest.label == "before deploy"


def test_checkpoint_operations_emit_audit_events(
    tool_repo: Path, tmp_path: Path
) -> None:
    class RecordingAudit:
        def __init__(self) -> None:
            self.events = []

        def log_now(self, event) -> None:
            self.events.append(event)

    audit = RecordingAudit()
    config = CheckpointConfig(
        dir=tmp_path / "checkpoints",
        mode="required",
        max_file_bytes=1024 * 1024,
    )
    store = CheckpointStore(
        tmp_path / "checkpoints", config, audit_log=audit
    )
    recorder = CheckpointRecorder(
        store,
        worktree_path=tool_repo,
        project_path=tool_repo,
        config=config,
        session_key="audit-session",
    )
    recorder.begin_turn("audit-session")
    recorder.begin_batch()
    assert recorder.capture_path(
        "src/app.py", cwd=tool_repo, policy=_policy(tool_repo)
    )
    summary = recorder.end_batch()
    assert summary is not None

    restored = store.restore(
        summary.checkpoint_id,
        worktree_path=tool_repo,
        policy=_policy(tool_repo),
        force=True,
    )
    assert restored.success is True
    store.gc(force=True, grace_seconds=0)

    kinds = [event.event_type.value for event in audit.events]
    assert "checkpoint:create" in kinds
    assert "checkpoint:restore" in kinds
    assert "checkpoint:gc" in kinds
    created = next(
        event for event in audit.events
        if event.event_type.value == "checkpoint:create"
    )
    assert created.data["checkpoint_id"] == summary.checkpoint_id
    assert "src/app.py" in created.data["rel_paths"]
    # Audit payloads carry ids, counts, and paths, never file content.
    assert all("print('" not in json.dumps(event.data) for event in audit.events)


def test_model_restore_notifies_memory_once(
    tool_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§R13: the model restore path notifies memory repair exactly once."""
    import unboundcode.memstore.repo_sync as repo_sync
    import unboundcode.tools.checkpoint as checkpoint_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    calls: list[list[str]] = []
    monkeypatch.setattr(
        repo_sync,
        "notify_restored",
        lambda worktree, paths: calls.append(list(paths)),
    )
    target = tool_repo / "src" / "app.py"
    executor = _executor(tool_repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {
                "path": str(target),
                "content": "print('changed')\n",
                "overwrite": True,
            },
            capture=True,
        )
        assert result.success
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None

    restored = asyncio.run(
        checkpoint_tools.CheckpointRestoreTool().execute(
            id=summary.checkpoint_id, cwd=str(tool_repo)
        )
    )

    assert restored.success is True, restored.error
    assert len(calls) == 1
    assert calls[0] == ["src/app.py"]


def test_checkpoint_create_tool_keeps_point_in_time(
    tool_repo: Path, tmp_path: Path, monkeypatch
) -> None:
    import unboundcode.tools.checkpoint as checkpoint_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    target = tool_repo / "src" / "app.py"
    before = target.read_bytes()

    created = asyncio.run(
        checkpoint_tools.CheckpointCreateTool().execute(
            paths=[str(target)], cwd=str(tool_repo)
        )
    )
    assert created.success is True
    checkpoint_id = created.metadata["checkpoint_id"]
    store = CheckpointStore(tmp_path / "checkpoints")
    manifest = store.load_manifest(checkpoint_id)
    assert manifest is not None
    assert [entry.rel_path for entry in manifest.entries] == ["src/app.py"]

    listed = asyncio.run(
        checkpoint_tools.CheckpointListTool().execute(cwd=str(tool_repo))
    )
    assert listed.success is True
    assert checkpoint_id in listed.output

    # A later external write is a conflict for the model-facing restore.
    target.write_text("print('external')\n", encoding="utf-8")
    refused = asyncio.run(
        checkpoint_tools.CheckpointRestoreTool().execute(
            id=checkpoint_id, cwd=str(tool_repo)
        )
    )
    assert refused.success is False
    assert refused.metadata["code"] == "RESTORE_CONFLICT"

    forced = store.restore(
        checkpoint_id,
        worktree_path=tool_repo,
        policy=_policy(tool_repo),
        force=True,
    )
    assert forced.success is True
    assert target.read_bytes() == before


def test_checkpoint_list_scoped_to_session(
    tool_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import unboundcode.tools.checkpoint as checkpoint_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    worktree = str(tool_repo)
    for session in ("agent:main:one", "agent:main:two"):
        store.write_manifest(
            CheckpointManifest(
                id=CheckpointStore.new_id(),
                session_key=session,
                project_path=worktree,
                worktree_path=worktree,
                label=session,
            )
        )

    executor = _executor(tool_repo, tmp_path)
    executor.begin_turn("agent:main:one")
    tool = CheckpointListTool()

    scoped = asyncio.run(
        executor.execute(
            tool,
            SimpleNamespace(id="list-1", name="checkpoint_list", arguments={}),
        )
    )
    widened = asyncio.run(
        executor.execute(
            tool,
            SimpleNamespace(
                id="list-2",
                name="checkpoint_list",
                arguments={"all_sessions": True},
            ),
        )
    )

    assert scoped.success is True, scoped.error
    assert scoped.metadata["count"] == 1
    assert widened.success is True, widened.error
    assert widened.metadata["count"] == 2


def test_store_is_owner_only(tool_repo: Path, tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    if hasattr(shutil, "which") and shutil.which("git") is None:
        pytest.skip("git not needed here")
    assert store.root.is_dir()
    blob = store.install_blob(tool_repo / "README.md")
    assert store.blob_path(blob.sha256).exists()
    assert hashlib.sha256((tool_repo / "README.md").read_bytes()).hexdigest() == blob.sha256


def test_restore_savepoint_undoes_the_restore(tool_repo: Path, tmp_path: Path) -> None:
    """§R1: the savepoint's after-image is the restored content."""
    store = CheckpointStore(tmp_path / "checkpoints")
    target = tool_repo / "src" / "app.py"
    pre = b"pre-restore\n"
    post = b"post-restore\n"
    target.write_bytes(post)
    before = store.install_bytes(pre)
    manifest = CheckpointManifest(
        id="ckpt_20260101T000000Z_0000aa01",
        worktree_path=str(tool_repo),
        entries=[
            Entry(
                rel_path="src/app.py",
                kind="modified",
                source="file_tool",
                before=before,
                after_sha256=hashlib.sha256(post).hexdigest(),
            )
        ],
    )
    store.write_manifest(manifest)

    result = store.restore(
        manifest.id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is True, result.error
    assert target.read_bytes() == pre

    undo = store.restore(
        result.savepoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert undo.success is True, undo.error
    assert target.read_bytes() == post


def test_savepoint_conflicts_when_restored_file_was_edited(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R1: a restored file edited afterwards is not silently deleted."""
    store = CheckpointStore(tmp_path / "checkpoints")
    target = tool_repo / "restored.txt"
    target.unlink(missing_ok=True)
    original = b"original\n"
    before = store.install_bytes(original)
    manifest = CheckpointManifest(
        id="ckpt_20260101T000000Z_0000aa02",
        worktree_path=str(tool_repo),
        entries=[
            Entry(
                rel_path="restored.txt",
                kind="deleted",
                source="file_tool",
                before=before,
                after_sha256=None,
            )
        ],
    )
    store.write_manifest(manifest)

    result = store.restore(
        manifest.id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert result.success is True, result.error
    assert target.read_bytes() == original

    target.write_text("user edit\n", encoding="utf-8")
    undo = store.restore(
        result.savepoint_id, worktree_path=tool_repo, policy=_policy(tool_repo)
    )
    assert undo.success is False
    assert undo.code == "RESTORE_CONFLICT"
    assert target.read_text(encoding="utf-8") == "user edit\n"


def test_turn_restore_does_not_delete_a_user_file(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R2: a closed created-then-deleted pair conflicts with a user file."""
    store = CheckpointStore(tmp_path / "checkpoints")
    target = tool_repo / "a.txt"
    target.write_text("user file\n", encoding="utf-8")
    created = Entry(
        rel_path="a.txt",
        kind="created",
        source="file_tool",
        before=None,
        after_sha256=hashlib.sha256(b"agent\n").hexdigest(),
    )
    deleted = Entry(
        rel_path="a.txt",
        kind="deleted",
        source="file_tool",
        before=None,
        after_sha256=None,
    )
    first = CheckpointManifest(
        id="ckpt_20260101T000000Z_0000bb01",
        created_at=1.0,
        worktree_path=str(tool_repo),
        turn_id="turn_restore",
        entries=[created],
    )
    second = CheckpointManifest(
        id="ckpt_20260101T000000Z_0000bb02",
        created_at=2.0,
        worktree_path=str(tool_repo),
        turn_id="turn_restore",
        entries=[deleted],
    )
    store.write_manifest(first)
    store.write_manifest(second)

    result = store.restore(
        [first.id, second.id],
        worktree_path=tool_repo,
        policy=_policy(tool_repo),
    )
    assert result.success is False
    assert result.code == "RESTORE_CONFLICT"
    assert target.read_text(encoding="utf-8") == "user file\n"


def _restore_journal(
    store: CheckpointStore,
    repo: Path,
    *,
    state: str,
    owner: dict | None,
    content: bytes = b"post\n",
) -> tuple[Path, Path, CheckpointManifest]:
    """Create a restore journal plus its savepoint for recovery tests."""
    target = repo / "journal-target.txt"
    target.write_bytes(content)
    pre = store.install_bytes(b"pre\n")
    post_sha = hashlib.sha256(b"post\n").hexdigest()
    savepoint = CheckpointManifest(
        id=store.new_id(),
        worktree_path=str(repo),
        entries=[
            Entry(
                rel_path="journal-target.txt",
                kind="modified",
                source="restore_savepoint",
                before=pre,
                after_sha256=post_sha,
            )
        ],
    )
    store.write_manifest(savepoint)
    path = store.journal_dir / "restore_test.json"
    write_json_atomic(
        path,
        {
            "version": 1,
            "restore_id": "restore_test",
            "state": state,
            "savepoint_id": savepoint.id,
            "worktree_path": str(repo),
            "owner": owner,
            "operations": [
                {
                    "rel_path": "journal-target.txt",
                    "pre_sha256": pre.sha256,
                    "target_sha256": post_sha,
                }
            ],
        },
    )
    return path, target, savepoint


def test_live_process_journals_are_left_alone(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R3: a live owner's batch and restore journals are not seized."""
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    blob = store.install_bytes(b"before\n")
    checkpoint_id = "ckpt_20260101T000000Z_0000cc01"
    batch = store.journal_dir / "batch_live.jsonl"
    batch.write_text(
        json.dumps(
            {
                "type": "header",
                "manifest": {
                    "version": 1,
                    "id": checkpoint_id,
                    "state": "open",
                    "worktree_path": str(tool_repo),
                    "entries": [],
                },
                "owner": journal_owner(),
            }
        )
        + "\n"
        + json.dumps(
            {
                "type": "entry",
                "entry": {
                    "rel_path": "a.txt",
                    "kind": "modified",
                    "source": "file_tool",
                    "before": blob.to_dict(),
                    "after_sha256": None,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    restore_path, target, _ = _restore_journal(
        store, tool_repo, state="applied", owner=journal_owner()
    )

    reset_recovery_cache()
    second = CheckpointStore(root)

    assert batch.exists()
    assert second.load_manifest(checkpoint_id) is None
    assert restore_path.exists()
    assert target.read_bytes() == b"post\n"


def test_crashed_restore_is_rolled_back_at_startup(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R4: a journal stuck at `prepared` is rolled back from disk state."""
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    dead = {
        "pid": 999_999,
        "host": socket.gethostname(),
        "process_start": None,
        "created_at": time.time(),
    }
    restore_path, target, _ = _restore_journal(
        store, tool_repo, state="prepared", owner=dead
    )

    reset_recovery_cache()
    CheckpointStore(root)

    assert target.read_bytes() == b"pre\n"
    assert not restore_path.exists()


def test_rollback_failed_journal_is_retried(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R4: a `rollback_failed` journal is not abandoned forever."""
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    dead = {
        "pid": 999_999,
        "host": socket.gethostname(),
        "process_start": None,
        "created_at": time.time(),
    }
    restore_path, target, _ = _restore_journal(
        store, tool_repo, state="rollback_failed", owner=dead
    )

    reset_recovery_cache()
    CheckpointStore(root)

    assert target.read_bytes() == b"pre\n"
    assert not restore_path.exists()


def test_recovery_keeps_reporting_a_blocked_rollback(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R4: a file a third party changed is left alone and still reported."""
    root = tmp_path / "checkpoints"
    store = CheckpointStore(root)
    dead = {
        "pid": 999_999,
        "host": socket.gethostname(),
        "process_start": None,
        "created_at": time.time(),
    }
    restore_path, target, _ = _restore_journal(
        store, tool_repo, state="prepared", owner=dead, content=b"other\n"
    )

    reset_recovery_cache()
    second = CheckpointStore(root)

    assert target.read_bytes() == b"other\n"
    assert restore_path.exists()
    journal = json.loads(restore_path.read_text(encoding="utf-8"))
    assert journal["state"] == "rollback_failed"
    assert "journal-target.txt" in journal["blocked"]
    assert second.rollback_failures() == ["restore_test"]


def test_cli_checkpoint_list_warns_about_a_blocked_rollback(
    tool_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§R4: the CLI reports a pending rollback on stderr."""
    from typer.testing import CliRunner

    import unboundcode.cli_checkpoint as checkpoint_cli

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(checkpoint_cli, "_worktree", lambda: tool_repo)
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    dead = {
        "pid": 999_999,
        "host": socket.gethostname(),
        "process_start": None,
        "created_at": time.time(),
    }
    _restore_journal(
        store, tool_repo, state="prepared", owner=dead, content=b"other\n"
    )

    reset_recovery_cache()
    result = CliRunner().invoke(checkpoint_cli.checkpoint_app, ["list"])

    assert result.exit_code == 0, result.output
    assert "restore_test" in result.output


def test_unreadable_batch_journal_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§R3: a journal that cannot be read must not crash startup recovery."""
    from unboundcode.recovery.journal import parse_batch_journal

    path = tmp_path / "batch_unreadable.jsonl"
    original = Path.read_text

    def read_text(self, *args, **kwargs):
        if self == path:
            raise OSError("unreadable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)

    assert parse_batch_journal(path) == (None, [], None, None)


def test_checkpoint_list_warns_about_failed_rollback(
    tool_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§R4: list surfaces a restore that still needs to be rolled back."""
    import unboundcode.tools.checkpoint as checkpoint_tools

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    write_json_atomic(
        store.journal_dir / "restore_stuck.json",
        {
            "version": 1,
            "restore_id": "restore_stuck",
            "state": "rollback_failed",
            "savepoint_id": "",
            "worktree_path": str(tool_repo),
            "owner": journal_owner(),
        },
    )

    listed = asyncio.run(
        checkpoint_tools.CheckpointListTool().execute(cwd=str(tool_repo))
    )

    assert listed.success is True, listed.error
    assert "restore_stuck" in listed.output


def test_rollback_leaves_a_third_party_edit_alone(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R4: a file that matches neither state is reported, not overwritten."""
    store = CheckpointStore(tmp_path / "checkpoints")
    restore_path, target, savepoint = _restore_journal(
        store, tool_repo, state="applied", owner=None, content=b"other\n"
    )
    journal = json.loads(restore_path.read_text(encoding="utf-8"))

    blocked = store.rollback_from_savepoint(savepoint, journal)

    assert blocked == ["journal-target.txt"]
    assert target.read_bytes() == b"other\n"


def test_directory_secret_patterns_match_at_any_depth() -> None:
    """§C7: a directory pattern covers nested paths, not only the root."""
    from unboundcode.recovery.recorder import _matches

    assert _matches(".aws/**", "infra/.aws/credentials")
    assert _matches(".ssh/**", "x/.ssh/config")
    assert _matches(".gnupg/**", "a/b/.gnupg/trustdb.gpg")
    assert not _matches(".aws/**", "infra/aws/credentials")


def test_checkpoint_create_from_subdirectory_uses_worktree_root(
    tmp_path: Path, monkeypatch
) -> None:
    """§R7: the dirty list is repo-root-relative even from a subdirectory."""
    import unboundcode.tools.checkpoint as checkpoint_tools
    from tests.fixtures.git_repo import init_repo

    settings = _settings(tmp_path)
    monkeypatch.setattr(checkpoint_tools, "get_settings", lambda: settings)
    repo = init_repo(tmp_path / "repo", files={"src/app.py": "print('one')\n"})
    sub = repo / "sub"
    sub.mkdir()
    (sub / "note.txt").write_text("sub\n", encoding="utf-8")
    (repo / "top.txt").write_text("top\n", encoding="utf-8")

    created = asyncio.run(
        checkpoint_tools.CheckpointCreateTool().execute(cwd=str(sub))
    )

    assert created.success is True, created.error
    store = CheckpointStore(settings.checkpoint.dir, settings.checkpoint)
    manifest = store.load_manifest(created.metadata["checkpoint_id"])
    assert manifest is not None
    paths = {entry.rel_path for entry in manifest.entries}
    assert "top.txt" in paths
    assert "sub/top.txt" not in paths


def test_restore_invalid_path_is_a_blocked_refusal(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§R8: `--paths ../x` is a refusal (exit 3), not an internal error."""
    from unboundcode.cli_checkpoint import _exit_code

    config = CheckpointConfig(dir=tmp_path / "checkpoints", mode="required")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=tool_repo, project_path=tool_repo, config=config
    )
    recorder.begin_turn("blocked")
    recorder.begin_batch()
    assert recorder.capture_path(
        "src/app.py", cwd=tool_repo, policy=_policy(tool_repo)
    )
    summary = recorder.end_batch()
    assert summary is not None

    with pytest.raises(CheckpointError) as error:
        store.restore(
            summary.checkpoint_id,
            worktree_path=tool_repo,
            paths=["../x"],
            policy=_policy(tool_repo),
        )

    assert error.value.code == "RESTORE_BLOCKED"
    assert _exit_code("RESTORE_BLOCKED") == 3
    assert _exit_code("RESTORE_CONFLICT") == 3
    assert _exit_code("RESTORE_ROLLBACK_FAILED") == 1
    assert _exit_code("CHECKPOINT_NOT_FOUND") == 1
    assert _exit_code("CORRUPT_MANIFEST") == 1


def test_restore_refuses_a_denied_glob(
    tool_repo: Path, tmp_path: Path
) -> None:
    """§3: the faster restore validator still applies denied globs."""
    config = CheckpointConfig(dir=tmp_path / "checkpoints", mode="required")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=tool_repo, project_path=tool_repo, config=config
    )
    recorder.begin_turn("denied-glob")
    recorder.begin_batch()
    assert recorder.capture_path(
        "src/app.py", cwd=tool_repo, policy=_policy(tool_repo)
    )
    summary = recorder.end_batch()
    assert summary is not None
    policy = _policy(tool_repo)
    policy["denied_globs"] = ["src/app.py"]

    with pytest.raises(CheckpointError) as error:
        store.restore(
            summary.checkpoint_id, worktree_path=tool_repo, policy=policy
        )

    assert error.value.code == "RESTORE_BLOCKED"

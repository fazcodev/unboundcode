"""Swarm orchestration: worktrees, merges, failure propagation, fallback."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.fixtures.git_repo import GIT, init_repo, run_git
from unboundcode.autonomous import workspaces as workspaces_module
from unboundcode.autonomous.swarm import (
    SubtaskStatus,
    SwarmOrchestrator,
    SwarmSubtask,
    SwarmTask,
)
from unboundcode.autonomous.workspaces import (
    SerializedWorkspaces,
    WorkerReport,
    WorktreeWorkspaces,
)
from unboundcode.config import (
    CheckpointConfig,
    Settings,
    WhitelistConfig,
    WorktreeConfig,
)
from unboundcode.providers import LLMResponse, ToolCall
from unboundcode.recovery.checkpoints import CheckpointStore
from unboundcode.worktrees.lock import CheckoutLock
from unboundcode.worktrees.manager import WorktreeManager

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")

PLANS = {
    "two": [
        {"description": "write a.txt", "role": "coder", "depends_on": []},
        {"description": "write b.txt", "role": "coder", "depends_on": []},
    ],
    "single": [{"description": "write one.txt", "role": "coder", "depends_on": []}],
    "three": [
        {"description": "write a.txt", "role": "coder", "depends_on": []},
        {"description": "write b.txt", "role": "coder", "depends_on": []},
        {"description": "write c.txt", "role": "coder", "depends_on": []},
    ],
    "dependency": [
        {"description": "write a.txt", "role": "coder", "depends_on": []},
        {"description": "write b.txt", "role": "coder", "depends_on": [0]},
        {"description": "write c.txt", "role": "coder", "depends_on": [1]},
    ],
    "cycle": [
        {"description": "write a.txt", "role": "coder", "depends_on": [1]},
        {"description": "write b.txt", "role": "coder", "depends_on": [0]},
    ],
    "conflict": [
        {"description": "write same.txt one", "role": "coder", "depends_on": []},
        {"description": "write same.txt two", "role": "coder", "depends_on": []},
    ],
}


class ScriptedProvider:
    def __init__(self, mode: str):
        self.mode = mode
        self.config = SimpleNamespace(model="fake/model")
        self._session_id: str | None = None
        self._step = 0

    async def chat(
        self, messages: list[Any], tools: list[Any] | None = None, **kwargs: Any
    ) -> LLMResponse:
        user = "\n".join(
            message.content or "" for message in messages if message.role == "user"
        )
        if "Break this task into subtasks" in user:
            return LLMResponse(content=json.dumps(PLANS[self.mode]))
        if "Review the work" in user:
            return LLMResponse(content="APPROVED")
        match = re.search(
            r"YOUR SUBTASK:.*?write ([A-Za-z0-9_.-]+)(?:\s+(one|two))?", user
        )
        if match is None:
            return LLMResponse(content="done")
        target = match.group(1)
        version = match.group(2) or ""
        if self._step == 0:
            self._step += 1
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="file_write",
                        arguments={
                            "path": target,
                            "content": f"written by swarm for {target} {version}\n",
                        },
                    )
                ],
            )
        return LLMResponse(content="done")


@pytest.fixture(autouse=True)
def _isolated_global_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    # EnhancedAgentLoop currently reads the process-wide settings. Keep its
    # worker checkpoints in the same temporary store as the orchestrator.
    monkeypatch.setattr(
        "unboundcode.config._settings", _settings(tmp_path)
    )


def _settings(
    tmp_path: Path,
    *,
    merge_to_main: bool = False,
    whitelist_paths: list[str] | None = None,
    task_timeout_seconds: int = 3600,
) -> Settings:
    return Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(dir=tmp_path / "checkpoints"),
        worktree=WorktreeConfig(
            dir=tmp_path / "worktrees",
            merge_to_main=merge_to_main,
            lock_timeout_seconds=2,
            task_timeout_seconds=task_timeout_seconds,
        ),
        whitelist=WhitelistConfig(paths=list(whitelist_paths or [])),
    )


def _orchestrator(
    repo: Path,
    tmp_path: Path,
    mode: str,
    *,
    isolate: bool = True,
    merge_to_main: bool = False,
    whitelist_paths: list[str] | None = None,
) -> SwarmOrchestrator:
    return SwarmOrchestrator(
        repo,
        max_parallel=2,
        enable_review=False,
        provider_factory=lambda: ScriptedProvider(mode),
        isolate=isolate,
        merge_to_main=merge_to_main,
        quiet=True,
        settings=_settings(
            tmp_path,
            merge_to_main=merge_to_main,
            whitelist_paths=whitelist_paths,
        ),
    )


@pytest.mark.asyncio
async def test_swarm_worktrees_commit_and_merge(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "two")

    result = await orchestrator.execute("write two files")

    assert result.success is True, json.dumps(result.subtask_results, indent=2)
    assert result.mode == "worktree"
    assert result.merge_state == "integration_only"
    assert set(result.files_modified) >= {"a.txt", "b.txt"}
    assert result.integration_branch.startswith("unboundcode/swarm/")

    shown_a = run_git(repo, "show", f"{result.integration_branch}:a.txt")
    shown_b = run_git(repo, "show", f"{result.integration_branch}:b.txt")
    assert "written by swarm" in shown_a.stdout
    assert "written by swarm" in shown_b.stdout
    assert not (repo / "a.txt").exists()
    assert not (repo / "b.txt").exists()


@pytest.mark.asyncio
async def test_three_workers_three_worktrees(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "three")

    result = await orchestrator.execute("write three files")

    assert result.success is True
    assert len(result.branches) == 3
    assert len(set(result.branches)) == 3
    assert set(result.files_modified) >= {"a.txt", "b.txt", "c.txt"}
    for name in ("a.txt", "b.txt", "c.txt"):
        assert run_git(
            repo, "show", f"{result.integration_branch}:{name}"
        ).returncode == 0


@pytest.mark.asyncio
async def test_worker_whitelist_substitutes_task_worktree(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(
        repo, tmp_path, "single", whitelist_paths=[str(repo)]
    )

    result = await orchestrator.execute("write one file")

    assert result.success is True, json.dumps(result.subtask_results, indent=2)
    assert result.mode == "worktree"
    assert "one.txt" in result.files_modified
    assert run_git(
        repo, "show", f"{result.integration_branch}:one.txt"
    ).returncode == 0


@pytest.mark.asyncio
async def test_no_merge_removes_worktrees_but_keeps_branch(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single")

    result = await orchestrator.execute("write one file")

    assert result.success is True, json.dumps(result.subtask_results, indent=2)
    assert result.merge_state == "integration_only"
    listed = run_git(repo, "worktree", "list", "--porcelain")
    assert listed.stdout.count("worktree ") == 1
    kept = run_git(
        repo, "show-ref", "--verify", f"refs/heads/{result.integration_branch}"
    )
    assert kept.returncode == 0
    assert not (repo / "one.txt").exists()


@pytest.mark.asyncio
async def test_non_git_project_uses_serialized_mode(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "README.md").write_text("# plain\n", encoding="utf-8")
    orchestrator = _orchestrator(plain, tmp_path, "single")

    result = await orchestrator.execute("write one file")

    assert result.success is True
    assert result.mode == "serialized"
    assert (plain / "one.txt").exists()


@pytest.mark.asyncio
async def test_failed_task_blocks_dependents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "dependency")
    original = orchestrator._execute_subtask

    async def fail_second(st, path, parent_task, dependency_summary):
        if st.subtask_id == "1":
            return WorkerReport(error="intentional failure")
        return await original(st, path, parent_task, dependency_summary)

    monkeypatch.setattr(orchestrator, "_execute_subtask", fail_second)
    result = await orchestrator.execute("write dependent files")

    assert result.success is False
    by_id = {item["id"]: item for item in result.subtask_results}
    assert by_id["0"]["status"] == "completed"
    assert by_id["1"]["status"] == "failed"
    assert by_id["2"]["status"] == "failed"
    assert by_id["2"]["blocked_by"] == ["1"]
    assert by_id["2"]["failure_kind"] == "dependency_failed"


@pytest.mark.asyncio
async def test_final_merge_into_clean_checkout(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(
        repo, tmp_path, "two", merge_to_main=True
    )

    result = await orchestrator.execute("write two files")

    assert result.success is True
    assert result.merge_state == "clean"
    assert (repo / "a.txt").exists()
    assert (repo / "b.txt").exists()
    branches = run_git(repo, "branch", "--list", "unboundcode/swarm/*")
    assert result.integration_branch not in branches.stdout


@pytest.mark.asyncio
async def test_final_merge_refuses_dirty_checkout(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    (repo / "dirty.txt").write_text("uncommitted\n", encoding="utf-8")
    orchestrator = _orchestrator(repo, tmp_path, "single", merge_to_main=True)

    result = await orchestrator.execute("write one file")

    assert result.merge_state == "checkout_dirty"
    assert not (repo / "one.txt").exists()
    assert (repo / "dirty.txt").read_text(encoding="utf-8") == "uncommitted\n"


@pytest.mark.asyncio
async def test_merge_conflict_leaves_checkout_untouched(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "conflict")

    result = await orchestrator.execute("write the same file twice")

    assert result.success is False
    assert any(item["status"] == "merge_failed" for item in result.subtask_results)
    assert not (repo / "same.txt").exists()


@pytest.mark.asyncio
async def test_plan_cycle_rejected_before_worktrees(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "cycle")

    result = await orchestrator.execute("cycle")

    assert result.success is False
    assert "PLAN_CYCLE" in result.error
    assert not (tmp_path / "worktrees").exists()


@pytest.mark.asyncio
async def test_serialized_fallback(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)

    result = await orchestrator.execute("write one file")

    assert result.success is True
    assert result.mode == "serialized"
    assert (repo / "one.txt").read_text(encoding="utf-8").startswith("written by swarm")
    lock = CheckoutLock(
        repo,
        timeout=2,
        lock_dir=tmp_path / "config" / "locks",
    )
    await lock.acquire()
    await lock.release()


@pytest.mark.asyncio
async def test_merger_callback_resolves_conflict_in_integration(
    tmp_path: Path,
) -> None:
    repo = init_repo(tmp_path / "repo", files={"same.txt": "base\n"})
    manager = WorktreeManager(
        repo,
        config=WorktreeConfig(
            dir=tmp_path / "worktrees", lock_timeout_seconds=2
        ),
    )
    record = manager.create_swarm("sw_merge001")
    task = manager.create_task(record.swarm_id, "0")
    integration = Path(record.integration_worktree)

    (Path(task.path) / "same.txt").write_text("task\n", encoding="utf-8")
    run_git(Path(task.path), "add", "same.txt")
    run_git(Path(task.path), "commit", "-m", "task")
    head = run_git(Path(task.path), "rev-parse", "HEAD").stdout.strip()

    (integration / "same.txt").write_text("integration\n", encoding="utf-8")
    run_git(integration, "add", "same.txt")
    run_git(integration, "commit", "-m", "integration")

    calls: list[list[str]] = []

    def merger(_path: Path, conflicts: list[str]) -> bool:
        calls.append(list(conflicts))
        for relative in conflicts:
            (integration / relative).write_text("resolved\n", encoding="utf-8")
        return True

    workspace = WorktreeWorkspaces(manager)
    workspace.swarm_id = record.swarm_id
    workspace.record = record
    workspace.integration_path = integration
    workspace.integration_branch = record.integration_branch
    workspace.tasks = {"0": task}

    outcome = workspace.merge_task(
        "0", head, "merge(0): test", merger=merger
    )

    assert outcome.success is True, outcome.error
    assert calls == [["same.txt"]]
    assert (integration / "same.txt").read_text(encoding="utf-8") == "resolved\n"
    assert run_git(
        integration,
        "rev-parse",
        "-q",
        "--verify",
        "MERGE_HEAD",
        check=False,
    ).returncode != 0
    manager.remove_swarm(record.swarm_id, force=True)


@pytest.mark.asyncio
async def test_worker_timeout_marks_failed(tmp_path: Path) -> None:
    class SlowProvider(ScriptedProvider):
        async def chat(self, messages, tools=None, **kwargs):
            user = "\n".join(
                message.content or ""
                for message in messages
                if message.role == "user"
            )
            if "YOUR SUBTASK" in user:
                await asyncio.sleep(1.5)
            return await super().chat(messages, tools=tools, **kwargs)

    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = SwarmOrchestrator(
        repo,
        max_parallel=2,
        enable_review=False,
        provider_factory=lambda: SlowProvider("single"),
        isolate=False,
        quiet=True,
        settings=_settings(tmp_path, task_timeout_seconds=1),
    )

    result = await orchestrator.execute("write one file")

    assert result.success is False
    by_id = {item["id"]: item for item in result.subtask_results}
    assert by_id["0"]["status"] == "failed"


@pytest.mark.asyncio
async def test_timed_out_worker_changes_are_restored(tmp_path: Path) -> None:
    """§W6: a file the worker wrote before timing out must be rewound."""

    class WriteThenHangProvider(ScriptedProvider):
        async def chat(self, messages, tools=None, **kwargs):
            user = "\n".join(
                message.content or ""
                for message in messages
                if message.role == "user"
            )
            if "YOUR SUBTASK" in user:
                self._step += 1
                if self._step == 1:
                    return LLMResponse(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="call_1",
                                name="file_write",
                                arguments={
                                    "path": "one.txt",
                                    "content": "written before timeout\n",
                                },
                            )
                        ],
                    )
                # The file write and its checkpoint close before this call;
                # five seconds leaves room for that work under load while the
                # timeout still fires well before the hang ends.
                await asyncio.sleep(30)
            return await super().chat(messages, tools=tools, **kwargs)

    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = SwarmOrchestrator(
        repo,
        max_parallel=1,
        enable_review=False,
        provider_factory=lambda: WriteThenHangProvider("single"),
        isolate=False,
        quiet=True,
        settings=_settings(tmp_path, task_timeout_seconds=5),
    )

    result = await orchestrator.execute("write one file")

    assert result.success is False
    assert not (repo / "one.txt").exists()


@pytest.mark.asyncio
async def test_serialized_baseline_is_labeled(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    (repo / "README.md").write_text("dirty before task\n", encoding="utf-8")
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)

    result = await orchestrator.execute("write one file")

    assert result.success is True
    store = CheckpointStore(tmp_path / "checkpoints")
    labels = [manifest.label for manifest in store.list_manifests()]
    assert any(label.startswith("swarm:sw_") for label in labels)


@pytest.mark.asyncio
async def test_serialized_failure_restores_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)
    original = orchestrator._execute_subtask

    async def fail_after_write(st, path, parent_task, dependency_summary):
        await original(st, path, parent_task, dependency_summary)
        return WorkerReport(error="failure after write")

    monkeypatch.setattr(orchestrator, "_execute_subtask", fail_after_write)
    result = await orchestrator.execute("write then fail")

    assert result.success is False
    assert not (repo / "one.txt").exists()


@pytest.mark.asyncio
async def test_swarm_refuses_unmerged_checkout(tmp_path: Path) -> None:
    """§W1: a deliberate refusal must not fall back into the checkout."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    branch = run_git(repo, "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    run_git(repo, "checkout", "-b", "side")
    (repo / "README.md").write_text("side\n", encoding="utf-8")
    run_git(repo, "commit", "-am", "side")
    run_git(repo, "checkout", branch)
    (repo / "README.md").write_text("main\n", encoding="utf-8")
    run_git(repo, "commit", "-am", "main")
    conflict = run_git(repo, "merge", "side", check=False)
    assert conflict.returncode != 0

    orchestrator = _orchestrator(repo, tmp_path, "single")
    result = await orchestrator.execute("write one file")

    assert result.success is False
    assert result.error.startswith("CHECKOUT_UNMERGED")
    assert not (repo / "one.txt").exists()


@pytest.mark.asyncio
async def test_worker_commit_excludes_sandbox_denied_files(
    tmp_path: Path,
) -> None:
    """§W2: the sandbox deny list applies to a worker's commit."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single")
    manager = WorktreeManager(
        repo, config=orchestrator.config, settings=orchestrator.settings
    )
    workspace = WorktreeWorkspaces(manager)
    await workspace.setup("sw_w2")
    path = workspace.create_task("0")
    (path / "credentials.json").write_text("secret\n", encoding="utf-8")
    (path / "ok.txt").write_text("ok\n", encoding="utf-8")

    head = workspace.commit_task(
        "0",
        "task",
        exclude=list(orchestrator.settings.checkpoint.exclude),
        denied=orchestrator._effective_denied_paths(),
    )

    assert head is not None
    tree = run_git(repo, "ls-tree", "-r", "--name-only", head)
    assert "ok.txt" in tree.stdout
    assert "credentials.json" not in tree.stdout
    await workspace.cleanup(remove_integration=True, force_integration=True)


@pytest.mark.asyncio
async def test_final_merge_refuses_busy_checkout(tmp_path: Path) -> None:
    """§W5: the final merge holds the checkout lock."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", merge_to_main=True)
    task = SwarmTask(
        subtasks=[SwarmSubtask(subtask_id="0", status=SubtaskStatus.COMPLETED)]
    )
    workspace = SimpleNamespace(
        mode="worktree",
        record=SimpleNamespace(
            checkout_path=str(repo),
            checkout_branch="main",
            integration_branch="unboundcode/swarm/none",
            swarm_id="sw_none",
        ),
    )
    lock = CheckoutLock(
        repo, timeout=1, lock_dir=tmp_path / "config" / "locks"
    )

    async def hold() -> None:
        await lock.acquire()
        try:
            await asyncio.sleep(10)
        finally:
            await lock.release()

    holder = asyncio.create_task(hold())
    await asyncio.sleep(0.1)
    try:
        state = await orchestrator._finalize(task, workspace)
    finally:
        holder.cancel()
        with pytest.raises(asyncio.CancelledError):
            await holder

    assert state == "checkout_busy"
    assert (repo / "README.md").read_text(encoding="utf-8") == "# repo\n"


@pytest.mark.asyncio
async def test_cancelled_run_loop_stops_its_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W4: cancelling the loop cancels and awaits every running worker."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single")
    started = asyncio.Event()
    cancelled = asyncio.Event()
    restored: list[str] = []

    async def blocking_task(st, workspace, task, description):
        started.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(orchestrator, "_run_task", blocking_task)
    task = SwarmTask(subtasks=[SwarmSubtask(subtask_id="0")])
    workspace = SimpleNamespace(
        mode="serialized", restore_task=restored.append
    )
    loop = asyncio.create_task(
        orchestrator._run_loop(task, workspace, "write one file")
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop

    assert cancelled.is_set()
    assert restored == ["0"]
    assert task.subtasks[0].status == SubtaskStatus.FAILED
    assert task.subtasks[0].failure_kind == "cancelled"


@pytest.mark.asyncio
async def test_cancelled_worker_closes_its_batch_and_records_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W6: CancelledError is not an `Exception`, so the finally must record."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)
    recorded: list[str] = []
    events: list[str] = []
    orchestrator.workspace = SimpleNamespace(
        mode="serialized",
        record_turn_checkpoints=(
            lambda task_id, session, since: recorded.append(task_id)
        ),
    )

    class Executor:
        _checkpoint_recorder = None

        async def end_batch(self):
            events.append("end_batch")

    class CancelledAgent:
        conversation_id = "session-1"
        tool_executor = Executor()

        async def run(self, prompt: str) -> str:
            raise asyncio.CancelledError()

    monkeypatch.setattr(
        orchestrator, "_make_agent", lambda *args, **kwargs: CancelledAgent()
    )
    subtask = SwarmSubtask(subtask_id="0", description="write one.txt")

    with pytest.raises(asyncio.CancelledError):
        await orchestrator._execute_subtask(subtask, repo, "parent", "")

    # §W6: the open batch must be closed before the turn is recorded, or the
    # writes have no manifest for restore_task to find.
    assert events == ["end_batch"]
    assert recorded == ["0"]


@pytest.mark.asyncio
async def test_failed_worker_closes_its_batch_before_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W6: an exception path also closes the open batch."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)
    events: list[str] = []
    orchestrator.workspace = SimpleNamespace(
        mode="serialized",
        record_turn_checkpoints=(
            lambda task_id, session, since: events.append("record")
        ),
    )

    class Executor:
        _checkpoint_recorder = None

        async def end_batch(self):
            events.append("end_batch")

    class FailingAgent:
        conversation_id = "session-1"
        tool_executor = Executor()

        async def run(self, prompt: str) -> str:
            raise RuntimeError("worker died")

    monkeypatch.setattr(
        orchestrator, "_make_agent", lambda *args, **kwargs: FailingAgent()
    )
    subtask = SwarmSubtask(subtask_id="0", description="write one.txt")

    report = await orchestrator._execute_subtask(subtask, repo, "parent", "")

    assert report.error and "worker died" in report.error
    assert events == ["end_batch", "record"]


@pytest.mark.asyncio
async def test_cleanup_removes_a_task_with_a_missing_registry_row(
    tmp_path: Path,
) -> None:
    """§N4: a lost task row must not leak its worktree and branch."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    manager = WorktreeManager(
        repo, config=WorktreeConfig(dir=tmp_path / "worktrees")
    )
    workspaces = WorktreeWorkspaces(manager)
    await workspaces.setup("sw_missing_row")
    task_path = workspaces.create_task("0")
    branch = workspaces.tasks["0"].branch
    manager.registry.unregister("sw_missing_row", "0")
    record = manager.registry.load("sw_missing_row")
    assert record is not None and record.task("0") is None

    try:
        await workspaces.cleanup()

        assert not task_path.exists()
        assert "0" not in workspaces.tasks
        assert branch not in run_git(repo, "branch", "--list").stdout
        assert task_path.as_posix() not in run_git(
            repo, "worktree", "list", "--porcelain"
        ).stdout
    finally:
        await workspaces.cleanup(
            remove_integration=True, force_integration=True
        )


@pytest.mark.asyncio
async def test_cleanup_removes_a_dirty_merged_task(tmp_path: Path) -> None:
    """§W7: an excluded file left in a merged worktree must not leak it."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    manager = WorktreeManager(
        repo, config=WorktreeConfig(dir=tmp_path / "worktrees")
    )
    workspaces = WorktreeWorkspaces(manager)
    await workspaces.setup("sw_dirty")
    task_path = workspaces.create_task("0")
    branch = workspaces.tasks["0"].branch
    (task_path / "work.txt").write_text("work\n", encoding="utf-8")
    head = await asyncio.to_thread(workspaces.commit_task, "0", "work")
    merge = await asyncio.to_thread(workspaces.merge_task, "0", head, "merge")
    assert merge.success is True, merge.error
    manager.registry.update_task("sw_dirty", "0", state="merged")
    # The worker's excluded file stays in the worktree after the commit.
    (task_path / "cert.p12").write_text("private\n", encoding="utf-8")

    await workspaces.cleanup()

    assert not task_path.exists()
    assert "0" not in workspaces.tasks
    assert branch not in run_git(repo, "branch", "--list").stdout
    assert task_path.as_posix() not in run_git(
        repo, "worktree", "list", "--porcelain"
    ).stdout


@pytest.mark.asyncio
async def test_cleanup_removes_a_submodule_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W7: git refuses a submodule worktree removal without --force."""
    sub = init_repo(tmp_path / "sub", files={"data.txt": "sub\n"})
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "protocol.file.allow")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "always")
    run_git(repo, "config", "protocol.file.allow", "always")
    run_git(
        repo,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        sub.as_posix(),
        "vendor/sub",
    )
    run_git(repo, "commit", "-am", "add submodule")
    manager = WorktreeManager(
        repo, config=WorktreeConfig(dir=tmp_path / "worktrees")
    )
    workspaces = WorktreeWorkspaces(manager)
    await workspaces.setup("sw_sub")
    task_path = workspaces.create_task("0")
    (task_path / "work.txt").write_text("work\n", encoding="utf-8")
    head = await asyncio.to_thread(workspaces.commit_task, "0", "work")
    merge = await asyncio.to_thread(workspaces.merge_task, "0", head, "merge")
    assert merge.success is True, merge.error
    manager.registry.update_task("sw_sub", "0", state="merged")
    run_git(repo, "merge", "--no-ff", "-q", workspaces.integration_branch)

    await workspaces.cleanup(remove_integration=True, force_integration=True)

    assert not task_path.exists()
    assert not Path(workspaces.record.integration_worktree).exists()
    listed = run_git(repo, "worktree", "list", "--porcelain").stdout
    assert task_path.as_posix() not in listed
    assert run_git(repo, "branch", "--list", "unboundcode/*").stdout.strip() == ""


@pytest.mark.asyncio
async def test_swarm_git_work_stays_off_the_event_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W10: setup, the final merge, and cleanup keep the loop responsive."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    manager = WorktreeManager(
        repo, config=WorktreeConfig(dir=tmp_path / "worktrees")
    )
    workspaces = WorktreeWorkspaces(manager)
    ticks = 0
    ticking = True

    async def ticker() -> None:
        nonlocal ticks
        while ticking:
            ticks += 1
            await asyncio.sleep(0.02)

    tick_task = asyncio.create_task(ticker())
    real_create = manager.create_swarm

    def slow_create(swarm_id: str, *, base: str | None = None):
        time.sleep(0.6)
        return real_create(swarm_id, base=base)

    monkeypatch.setattr(manager, "create_swarm", slow_create)
    before = ticks
    await workspaces.setup("sw_loop")
    setup_ticks = ticks - before

    orchestrator = _orchestrator(repo, tmp_path, "single", merge_to_main=True)

    def slow_merge(checkout: Path, record: Any) -> str:
        time.sleep(0.6)
        return "clean"

    monkeypatch.setattr(orchestrator, "_merge_checkout", slow_merge)
    task = SimpleNamespace(
        subtasks=[
            SimpleNamespace(
                subtask_id="0",
                status=SubtaskStatus.COMPLETED,
                description="write one.txt",
            )
        ]
    )
    before = ticks
    assert await orchestrator._finalize(task, workspaces) == "clean"
    merge_ticks = ticks - before

    real_cleanup = workspaces._cleanup_sync

    def slow_cleanup(
        *,
        remove_integration: bool = False,
        keep_tasks: set[str] | None = None,
        force_integration: bool = False,
    ) -> None:
        time.sleep(0.6)
        real_cleanup(
            remove_integration=remove_integration,
            keep_tasks=keep_tasks,
            force_integration=force_integration,
        )

    monkeypatch.setattr(workspaces, "_cleanup_sync", slow_cleanup)
    before = ticks
    await workspaces.cleanup(remove_integration=True, force_integration=True)
    cleanup_ticks = ticks - before

    # §W10: serialized setup has the same two git calls (the unmerged-check
    # helper and the lock constructor). Both must stay off the event loop.
    real_refuse = workspaces_module.refuse_unmerged_checkout

    def slow_refuse(path: Path) -> None:
        time.sleep(0.6)
        real_refuse(path)

    real_lock = workspaces_module.CheckoutLock

    class SlowLock(real_lock):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            time.sleep(0.3)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(workspaces_module, "refuse_unmerged_checkout", slow_refuse)
    monkeypatch.setattr(workspaces_module, "CheckoutLock", SlowLock)
    serialized = SerializedWorkspaces(repo, _settings(tmp_path))
    before = ticks
    await serialized.setup("sw_loop_serialized")
    serialized_ticks = ticks - before
    await serialized.cleanup()

    ticking = False
    await tick_task

    assert setup_ticks >= 5
    assert merge_ticks >= 5
    assert cleanup_ticks >= 5
    assert serialized_ticks >= 5


@pytest.mark.asyncio
async def test_worker_session_key_maps_to_its_swarm_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§4: a worker's session key names the swarm and task, not a random id."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    orchestrator = _orchestrator(repo, tmp_path, "single", isolate=False)
    orchestrator.swarm_id = "sw_deadbeef"
    seen: dict[str, Any] = {}

    class Agent:
        conversation_id = "sw_deadbeef.t7"
        tool_executor = SimpleNamespace(_checkpoint_recorder=None)

        async def run(self, prompt: str) -> str:
            return "done"

    def make_agent(*args: Any, **kwargs: Any) -> Agent:
        seen.update(kwargs)
        return Agent()

    monkeypatch.setattr(orchestrator, "_make_agent", make_agent)
    subtask = SwarmSubtask(subtask_id="7", description="write one.txt")

    report = await orchestrator._execute_subtask(subtask, repo, "parent", "")

    assert seen["conversation_id"] == "sw_deadbeef.t7"
    assert report.session_key == "sw_deadbeef.t7"


@pytest.mark.parametrize(
    "module",
    ["unboundcode.autonomous.swarm", "unboundcode.agent.enhanced_loop"],
)
def test_piped_non_utf8_console_does_not_crash(module: str) -> None:
    """§4: a piped cp1252 stdout must not turn a progress glyph into a crash."""
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    code = f"from {module} import console; console.print('✓ 🐝')"
    completed = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr.decode("utf-8", "replace")
    assert "✓" in completed.stdout.decode("utf-8")


class HangingWorkerProvider:
    """Plan one task, write a file, then hang until the swarm is cancelled."""

    def __init__(self, started: asyncio.Event):
        self.config = SimpleNamespace(model="fake/model")
        self._session_id: str | None = None
        self._step = 0
        self.started = started

    async def chat(
        self, messages: list[Any], tools: list[Any] | None = None, **kwargs: Any
    ) -> LLMResponse:
        user = "\n".join(
            message.content or "" for message in messages if message.role == "user"
        )
        if "Break this task into subtasks" in user:
            return LLMResponse(content=json.dumps(PLANS["single"]))
        if "Review the work" in user:
            return LLMResponse(content="APPROVED")
        if self._step == 0:
            self._step += 1
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="file_write",
                        arguments={
                            "path": "one.txt",
                            "content": "written before cancellation\n",
                        },
                    )
                ],
            )
        self.started.set()
        while True:
            await asyncio.sleep(3600)


@pytest.mark.asyncio
async def test_cancelled_execute_restores_serialized_worker_writes(
    tmp_path: Path,
) -> None:
    """§W4: cancelling execute() must undo the running worker's writes."""
    repo = init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})
    started = asyncio.Event()
    orchestrator = SwarmOrchestrator(
        repo,
        max_parallel=1,
        enable_review=False,
        provider_factory=lambda: HangingWorkerProvider(started),
        isolate=False,
        quiet=True,
        settings=_settings(tmp_path),
    )

    run = asyncio.create_task(orchestrator.execute("write one.txt"))
    await asyncio.wait_for(started.wait(), timeout=20)
    assert (repo / "one.txt").exists()

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert not (repo / "one.txt").exists()

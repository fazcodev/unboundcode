"""Low-severity step-2 checkpoint, GC, worktree, and swarm fixes."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from tests.fixtures.git_repo import GIT, commit_file, init_repo, run_git
from unboundcode import config as config_module
from unboundcode.agent.arcane import ArcaneMode
from unboundcode.autonomous.swarm import SwarmOrchestrator, SwarmSubtask
from unboundcode.autonomous.workspaces import WorktreeWorkspaces, _commit
from unboundcode.config import CheckpointConfig, Settings, WorktreeConfig
from unboundcode.recovery.checkpoints import CheckpointManifest, CheckpointStore
from unboundcode.recovery.recorder import CheckpointRecorder
from unboundcode.tools.execution import _NATIVE_CHECKPOINT_EXEMPT
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.manager import WorktreeManager

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


def _live_other_pid() -> int:
    """A PID that is alive on this host but is not this process's PID."""
    import subprocess

    mine = os.getpid()
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout
        for line in out.splitlines():
            parts = line.strip().strip('"').split('","')
            if len(parts) >= 2:
                try:
                    pid = int(parts[1])
                except ValueError:
                    continue
                if pid != mine and pid > 0:
                    return pid
    else:
        out = subprocess.run(
            ["ps", "-eo", "pid="], capture_output=True, text=True,
            timeout=30, check=False,
        ).stdout
        for line in out.splitlines():
            line = line.strip()
            if line.isdigit():
                pid = int(line)
                if pid != mine and pid > 0:
                    return pid
    raise AssertionError("no other live PID found on this host")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "repo", files={"README.md": "# repo\n"})


def test_manifest_keeps_pre_shell_git_state(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"a.txt": "main\n"})
    run_git(repo, "checkout", "-q", "-b", "other")
    commit_file(repo, "a.txt", "other\n", "other")
    run_git(repo, "checkout", "-q", "main")
    pre = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=CheckpointConfig()
    )
    recorder.begin_turn("t")
    recorder.begin_batch()
    recorder.before_git(cwd=repo, policy={})
    run_git(repo, "checkout", "-q", "other")

    summary = recorder.end_batch()

    assert summary is not None
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert manifest.git["head"] == pre
    assert manifest.git["branch"] == "main"
    assert manifest.git["after_head"] != pre
    assert manifest.git["after_branch"] == "other"


def test_shell_mode_only_change_is_captured(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"mode.txt": "value\n"})
    target = repo / "mode.txt"
    # Make the path part of the pre-shell snapshot so the close comparison
    # has a before-image even on Windows, where git does not track chmod.
    target.write_text("dirty\n", encoding="utf-8")
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=CheckpointConfig()
    )
    recorder.begin_turn("t")
    recorder.begin_batch()
    recorder.before_shell(cwd=repo, policy={})
    os.chmod(target, stat.S_IREAD)

    summary = recorder.end_batch()

    assert summary is not None
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert [entry.rel_path for entry in manifest.entries] == ["mode.txt"]


def test_checkpoint_mode_rejects_typos() -> None:
    with pytest.raises(ValidationError):
        CheckpointConfig(mode="requird")  # type: ignore[arg-type]


def test_memory_tools_are_checkpoint_exempt() -> None:
    assert {
        "memory_get",
        "memory_related",
        "memory_supersede",
        "memory_confirm",
        "memory_forget",
    } <= _NATIVE_CHECKPOINT_EXEMPT


def test_store_size_cache_avoids_repeated_walks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    store.install_bytes(b"first")
    calls = 0
    real = store._walk_store_size

    def counted() -> int:
        nonlocal calls
        calls += 1
        return real()

    monkeypatch.setattr(store, "_walk_store_size", counted)
    first = store.store_size()
    assert first > 0
    assert store.store_size() == first
    assert calls == 1

    store.install_bytes(b"second")
    assert store.store_size() > first
    # The running size is incremented on install, so no second walk is needed.
    assert calls == 1


def test_store_size_tracks_open_journals(tmp_path: Path) -> None:
    repo = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    store = CheckpointStore(tmp_path / "checkpoints")
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=CheckpointConfig()
    )
    recorder.begin_turn("t")
    recorder.begin_batch()
    recorder.capture_path("a.txt", cwd=repo, policy={})

    assert store.store_size() == store._walk_store_size()
    recorder.end_batch()
    assert store.store_size() == store._walk_store_size()


def test_manager_uses_global_config_dir_without_settings(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        config_dir=tmp_path / "global-config", worktree=WorktreeConfig()
    )
    monkeypatch.setattr(config_module, "_settings", settings)

    manager = WorktreeManager(repo)

    assert manager.worktrees_dir == settings.config_dir / "worktrees"


def test_prune_audits_removed_ids_when_gc_is_skipped(tmp_path: Path) -> None:
    class RecordingAudit:
        def __init__(self) -> None:
            self.events = []

        def log_now(self, event) -> None:
            self.events.append(event)

    audit = RecordingAudit()
    store = CheckpointStore(
        tmp_path / "checkpoints",
        CheckpointConfig(keep_per_session=1, keep_days=3650),
        audit_log=audit,
    )
    now = time.time()
    old = "ckpt_20260101T000000Z_00000001"
    new = "ckpt_20260101T000001Z_00000002"
    store.write_manifest(
        CheckpointManifest(id=old, created_at=now - 100, worktree_path=str(tmp_path))
    )
    store.write_manifest(
        CheckpointManifest(id=new, created_at=now, worktree_path=str(tmp_path))
    )
    (store.root / "gc.json").write_text(
        json.dumps({"last_gc": time.time(), "store_bytes": 0}), encoding="utf-8"
    )

    removed = store.prune()

    assert removed == [old]
    events = [
        event.data
        for event in audit.events
        if getattr(event.event_type, "value", "") == "checkpoint:gc"
    ]
    assert any(old in data.get("removed_ids", []) for data in events)


def test_gc_keeps_empty_shard_directory(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path / "checkpoints")
    blob = store.install_bytes(b"orphan")
    path = store.blob_path(blob.sha256)
    old = time.time() - 3600
    os.utime(path, (old, old))

    removed = store.gc(force=True, grace_seconds=0)

    assert blob.sha256 in removed
    assert not path.exists()
    # §R12: removing the shard races a capture that is about to install into it.
    assert path.parent.is_dir()


def test_live_old_lock_is_not_taken_over(repo: Path, tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock = CheckoutLock(repo, lock_dir=lock_dir, timeout=0.2)
    # A live writer in *another* process: its PID is alive but is not ours.
    # (Our own PID with an unregistered token is an orphan by definition —
    # every acquire path registers its token — and is taken over on purpose.)
    lock.path.write_text(
        json.dumps(
            {
                "pid": _live_other_pid(),
                "host": socket.gethostname(),
                "created_at": time.time() - 7 * 3600,
                "token": "live",
            }
        ),
        encoding="utf-8",
    )

    async def scenario() -> None:
        with pytest.raises(CheckoutBusy):
            await lock.acquire()

    asyncio.run(scenario())


def test_manager_reconcile_false_leaves_missing_rows(
    repo: Path, tmp_path: Path
) -> None:
    config = WorktreeConfig(dir=tmp_path / "worktrees", lock_timeout_seconds=2)
    manager = WorktreeManager(repo, config=config)
    record = manager.create_swarm("sw_low_w12")
    task = manager.create_task(record.swarm_id, "0")
    shutil.rmtree(task.path)

    inspecting = WorktreeManager(repo, config=config, reconcile=False)
    loaded = inspecting.registry.load(record.swarm_id)
    assert loaded is not None and loaded.task("0") is not None

    manager.remove_swarm(record.swarm_id, force=True)


def test_manager_worktrees_default_to_config_dir(repo: Path, tmp_path: Path) -> None:
    settings = Settings(config_dir=tmp_path / "config", worktree=WorktreeConfig())
    manager = WorktreeManager(repo, settings=settings)

    assert manager.worktrees_dir == settings.config_dir / "worktrees"


def test_commit_preserves_configured_identity(repo: Path) -> None:
    (repo / "identity.txt").write_text("x\n", encoding="utf-8")
    run_git(repo, "add", "identity.txt")

    completed = _commit(repo, "identity")

    assert completed.returncode == 0, completed.stderr
    email = run_git(repo, "log", "-1", "--format=%ae").stdout.strip()
    assert email == "test@example.invalid"


def test_relative_paths_normalizes_absolute_and_relative(repo: Path) -> None:
    orchestrator = SwarmOrchestrator(repo, quiet=True)
    paths = orchestrator._relative_paths(
        [str(repo / "a.txt"), "sub/b.txt", "../escape.txt"], repo
    )

    assert paths == ["a.txt", "sub/b.txt"]


def test_checkouts_marks_integration_managed(repo: Path, tmp_path: Path) -> None:
    manager = WorktreeManager(
        repo, config=WorktreeConfig(dir=tmp_path / "worktrees", lock_timeout_seconds=2)
    )
    record = manager.create_swarm("sw_low_w16")
    try:
        checkouts = {
            Path(item.path).resolve(): item for item in manager.list_checkouts()
        }
        integration = checkouts[Path(record.integration_worktree).resolve()]
        assert integration.managed is True
    finally:
        manager.remove_swarm(record.swarm_id, force=True)


def test_final_merge_conflict_reports_code_and_paths(repo: Path) -> None:
    run_git(repo, "checkout", "-q", "-b", "integration")
    (repo / "README.md").write_text("integration\n", encoding="utf-8")
    run_git(repo, "add", "README.md")
    run_git(repo, "commit", "-q", "-m", "integration")
    run_git(repo, "checkout", "-q", "main")
    (repo / "README.md").write_text("main\n", encoding="utf-8")
    run_git(repo, "add", "README.md")
    run_git(repo, "commit", "-q", "-m", "main")

    orchestrator = SwarmOrchestrator(repo, quiet=True, merge_to_main=True)
    record = SimpleNamespace(
        checkout_path=str(repo),
        checkout_branch="main",
        integration_branch="integration",
        swarm_id="sw_low_w18",
    )

    state = orchestrator._merge_checkout(repo, record)

    assert state == "conflict"
    assert orchestrator._merge_code == "MAIN_MERGE_CONFLICT"
    assert "README.md" in orchestrator._merge_conflicts
    assert (repo / "README.md").read_text(encoding="utf-8") == "main\n"
    assert run_git(repo, "rev-parse", "-q", "--verify", "MERGE_HEAD", check=False).returncode != 0


def test_arcane_feedback_uses_conversation_id() -> None:
    seen: list[str] = []

    class Executor:
        def begin_turn(self, session_key: str = "") -> None:
            seen.append(session_key)

        def begin_batch(self) -> None:
            return None

        async def end_batch(self) -> None:
            return None

    agent = SimpleNamespace(
        conversation_id="conversation-42",
        tool_executor=Executor(),
    )
    # The constructor supplies a default command list; bypass it so the test
    # only exercises the feedback turn/checkpoint plumbing.
    mode = object.__new__(ArcaneMode)
    mode.agent = agent
    mode.feedback_commands = []

    asyncio.run(mode._run_feedback())

    assert seen == ["conversation-42"]


def test_subagent_error_keeps_checkpoint_ids(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§C18: checkpoints written before a subagent fails stay reportable."""
    import unboundcode.agent.loop as loop_module
    from unboundcode.agent.subagent import SubagentTool

    class Executor:
        checkpoint_ids = ["ckpt_error_1"]

    class Approval:
        auto_approve_ask = False
        auto_approve_tools: set[str] = set()

    class FailingAgent:
        def __init__(self, **kwargs: object) -> None:
            self.tool_executor = Executor()
            self.approval_context = Approval()

        async def run(self, task: str) -> str:
            raise RuntimeError("worker died")

    monkeypatch.setattr(loop_module, "AgentLoop", FailingAgent)
    result = asyncio.run(
        SubagentTool(project_path=repo).execute(
            template="reviewer", task="review the change"
        )
    )

    assert result.success is False
    assert result.metadata["checkpoint_ids"] == ["ckpt_error_1"]


@pytest.mark.asyncio
async def test_busy_workspace_setup_returns_worktree_busy(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W19: a busy serialized fallback returns a result, not a traceback."""
    orchestrator = SwarmOrchestrator(repo, quiet=True)

    async def plan(task: str) -> list[SwarmSubtask]:
        return [SwarmSubtask(subtask_id="0", description="write one.txt")]

    class BusyWorkspace:
        mode = "worktree"

        async def setup(self, swarm_id: str, base: str | None = None) -> None:
            raise CheckoutBusy(repo, {"pid": 123, "purpose": "test"}, 1)

        async def cleanup(
            self, remove_integration: bool = False, **kwargs: object
        ) -> None:
            return None

    async def make_workspace(swarm_id: str):
        return BusyWorkspace(), ""

    monkeypatch.setattr(orchestrator, "_plan", plan)
    monkeypatch.setattr(orchestrator, "_make_workspace", make_workspace)

    result = await orchestrator.execute("write one.txt")

    assert result.success is False
    assert result.error.startswith("WORKTREE_BUSY")


@pytest.mark.asyncio
async def test_merger_timeout_releases_the_lock(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W20: a hung merger agent is bounded and reports failure."""
    import unboundcode.agent.loop as loop_module

    class HangingAgent:
        def __init__(self, **kwargs: object) -> None:
            self.approval_context = SimpleNamespace(auto_approve_ask=False)

        async def run(self, prompt: str) -> str:
            await asyncio.sleep(60)
            return "done"

    monkeypatch.setattr(loop_module, "AgentLoop", HangingAgent)
    orchestrator = SwarmOrchestrator(
        repo, quiet=True, merge_timeout_seconds=0.05
    )

    resolved = await orchestrator._resolve_conflicts(repo, ["README.md"])

    assert resolved is False


def test_integration_cleanup_checks_the_swarm_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§W17: a linked-worktree swarm checks its branch against that checkout."""
    import unboundcode.autonomous.workspaces as workspaces_module

    linked = tmp_path / "linked"
    calls: list[tuple[Path, tuple[str, ...]]] = []

    class Registry:
        def load(self, swarm_id: str):
            return SimpleNamespace(task=lambda task_id: None)

    class Manager:
        checkout_path = linked
        registry = Registry()

        def remove_swarm(self, swarm_id: str, force: bool = False) -> None:
            return None

    def fake_git(cwd: Path, *args: str):
        calls.append((Path(cwd), args))
        if args[:2] == ("branch", "--merged"):
            return SimpleNamespace(
                returncode=0,
                stdout="  unboundcode/swarm/sw_linked/integration\n",
                stderr="",
            )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(workspaces_module, "_git", fake_git)
    spaces = object.__new__(WorktreeWorkspaces)
    spaces.manager = Manager()
    spaces.record = SimpleNamespace(swarm_id="sw_linked")
    spaces.integration_branch = "unboundcode/swarm/sw_linked/integration"
    spaces.swarm_id = "sw_linked"
    spaces.tasks = {}

    spaces._cleanup_sync(remove_integration=True, force_integration=True)

    assert calls
    assert all(cwd == linked for cwd, _args in calls)
    assert any(args[:2] == ("branch", "-D") for _cwd, args in calls)

"""Isolated hidden workspaces (UNBOUNDCODE-SESSION-WORKTREE-PLAN §6).

Provisioning (git + non-git), shared->isolated transfer, clean merge-back,
conflicted merge-back (main untouched), dirty-overlap refusal, and executor
root switching.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, init_repo, run_git
from unboundcode.config import Settings
from unboundcode.tools.execution import ToolExecutor
from unboundcode.workspaces.manager import WorkspaceManager

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


def _settings(tmp_path: Path) -> Settings:
    return Settings(config_dir=tmp_path / "config")


def _manager(tmp_path: Path) -> WorkspaceManager:
    return WorkspaceManager(_settings(tmp_path))


# ── Provisioning ─────────────────────────────────────────────────────────────


def test_provision_git_repo_with_dirty_tree(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    (main / "a.txt").write_text("one dirty\n", encoding="utf-8")
    (main / "new.txt").write_text("untracked\n", encoding="utf-8")

    workspace = _manager(tmp_path).provision(main, "sess-1")

    assert workspace.is_git_main is True
    assert workspace.branch == "unboundcode/session-sess-1"
    # Base snapshot includes the dirty state.
    assert (workspace.repo / "a.txt").read_text(encoding="utf-8") == "one dirty\n"
    assert (workspace.repo / "new.txt").read_text(encoding="utf-8") == "untracked\n"
    # The branch exists only inside the hidden repo.
    branches = run_git(main, "branch", "--list", "unboundcode/*").stdout
    assert "unboundcode/session-sess-1" not in branches
    assert (workspace.root / "meta.json").exists()


def test_provision_non_git_directory(tmp_path: Path):
    main = tmp_path / "plain"
    main.mkdir()
    (main / "x.txt").write_text("x\n", encoding="utf-8")
    (main / "node_modules").mkdir()
    (main / "node_modules" / "junk.js").write_text("junk\n", encoding="utf-8")
    (main / ".unboundcode").mkdir()
    (main / ".unboundcode" / "memory.db").write_text("hidden\n", encoding="utf-8")
    (main / ".env").write_text("SECRET=1\n", encoding="utf-8")

    workspace = _manager(tmp_path).provision(main, "sess-2")

    assert workspace.is_git_main is False
    assert (workspace.repo / "x.txt").read_text(encoding="utf-8") == "x\n"
    # Excludes honored: ignored dirs, .unboundcode internals, secret patterns.
    assert not (workspace.repo / "node_modules").exists()
    assert not (workspace.repo / ".unboundcode").exists()
    assert not (workspace.repo / ".env").exists()


def test_provision_oversize_refused(tmp_path: Path):
    main = tmp_path / "plain"
    main.mkdir()
    (main / "big.bin").write_bytes(b"x" * 4096)
    settings = _settings(tmp_path)
    settings.workspace.max_snapshot_bytes = 1024
    manager = WorkspaceManager(settings)

    with pytest.raises(Exception) as excinfo:
        manager.provision(main, "sess-big")
    assert getattr(excinfo.value, "code", "") == "SNAPSHOT_TOO_LARGE"
    # Partial workspace cleaned up.
    assert not (tmp_path / "config" / "workspaces" / "sess-big").exists()


# ── Merge-back ───────────────────────────────────────────────────────────────


def test_clean_merge_back_applies_session_changes(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n", "b.txt": "keep\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-3")

    (workspace.repo / "a.txt").write_text("session change\n", encoding="utf-8")
    (workspace.repo / "c.txt").write_text("new in session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "turn work")

    result = manager.merge_back(workspace)

    assert result.outcome == "merged", result.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "session change\n"
    assert (main / "c.txt").read_text(encoding="utf-8") == "new in session\n"
    assert (main / "b.txt").read_text(encoding="utf-8") == "keep\n"


def test_merge_back_no_changes(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-4")

    result = manager.merge_back(workspace)

    assert result.outcome == "no_changes"
    assert workspace.state == "merged"


def test_conflicting_merge_back_leaves_main_untouched(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-5")

    (workspace.repo / "a.txt").write_text("session version\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    # Main moves independently (another agent / the user).
    (main / "a.txt").write_text("main version\n", encoding="utf-8")

    result = manager.merge_back(workspace)

    assert result.outcome == "conflict", result.message
    assert [c.path for c in result.conflicts] == ["a.txt"]
    conflict = result.conflicts[0]
    assert conflict.base == "base\n"
    assert conflict.main == "main version\n"
    assert conflict.session == "session version\n"
    # Main is exactly as it was; session work preserved.
    assert (main / "a.txt").read_text(encoding="utf-8") == "main version\n"
    assert workspace.state == "conflict"
    assert (workspace.repo / "a.txt").read_text(encoding="utf-8") == "session version\n"


def test_merge_back_refuses_overlapping_dirty_main(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-6")

    (workspace.repo / "a.txt").write_text("session version\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    # Main has an uncommitted change to the same file, but a *different*
    # line region would still conflict; use a clean-merge case instead:
    # session changes b.txt, main dirty-touches b.txt identically to base
    # is impossible — so make main dirty on the session-changed file with
    # content that merges cleanly is not constructible; instead verify the
    # refusal path with a dirty touch on the changed file.
    (main / "a.txt").write_text("base\nplus main dirty line\n", encoding="utf-8")

    result = manager.merge_back(workspace)

    # Either a conflict (divergent edits) or a dirty-overlap refusal —
    # in both cases main's dirty content must survive untouched.
    assert result.outcome in ("conflict", "refused")
    assert (main / "a.txt").read_text(encoding="utf-8") == "base\nplus main dirty line\n"


def test_conflict_report_contains_three_versions(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-7")

    (workspace.repo / "a.txt").write_text("session version\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main version\n", encoding="utf-8")

    report = manager.conflict_report(workspace)

    assert "## a.txt" in report
    assert "base\n" in report
    assert "main version\n" in report
    assert "session version\n" in report
    assert "nothing was applied" in report


# ── Executor integration ─────────────────────────────────────────────────────


def _executor(repo: Path, tmp_path: Path) -> ToolExecutor:
    return ToolExecutor(
        _settings(tmp_path), roots=[repo], log_dir=tmp_path / "logs"
    )


def test_executor_enter_isolated_and_merge_back(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-8")
        assert executor.workspace_mode == "isolated"
        assert executor.working == workspace.repo
        # Write inside the workspace through the normal tool path.
        read = await executor.call_for_tool(
            "file_read", {"path": str(workspace.repo / "a.txt")}
        )
        assert read.success, read.error
        written = await executor.call_for_tool(
            "file_write",
            {"path": str(workspace.repo / "a.txt"), "content": "isolated edit\n"},
        )
        assert written.success, written.error
        assert await executor.commit_workspace_turn()
        result = await executor.merge_back_workspace()
        assert result.outcome == "merged", result.message
        assert executor.workspace_mode == "shared"
        assert executor.working == main.resolve()

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "isolated edit\n"
    # Workspace discarded after merge (keep_after_merge defaults false).
    assert not (tmp_path / "config" / "workspaces" / "sess-8").exists()


def test_executor_enter_isolated_transfers_shared_changes(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        # Work in shared mode first.
        read = await executor.call_for_tool(
            "file_read", {"path": str(main / "a.txt")}
        )
        assert read.success, read.error
        written = await executor.call_for_tool(
            "file_write",
            {"path": str(main / "a.txt"), "content": "shared edit\n"},
        )
        assert written.success, written.error
        # Toggle: the shared edit must transfer into the workspace.
        workspace = await executor.enter_isolated_workspace("sess-9")
        assert (workspace.repo / "a.txt").read_text(
            encoding="utf-8"
        ) == "shared edit\n"
        result = await executor.merge_back_workspace()
        assert result.outcome in ("merged", "no_changes"), result.message

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "shared edit\n"


def test_executor_abort_workspace_returns_to_shared(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-10")
        (workspace.repo / "a.txt").write_text("discard me\n", encoding="utf-8")
        await executor.abort_workspace()
        assert executor.workspace_mode == "shared"
        assert executor.working == main.resolve()
        assert executor.workspace is None

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert not (tmp_path / "config" / "workspaces" / "sess-10").exists()


def test_discard_all_changes_stays_isolated_and_resets_to_base(tmp_path: Path):
    """discard-all: committed + uncommitted + untracked all go, still isolated."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n", "b.txt": "two\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-discard")
        # Committed turn work.
        (workspace.repo / "a.txt").write_text("committed edit\n", encoding="utf-8")
        assert await executor.commit_workspace_turn("turn one")
        # Uncommitted edit + a brand-new untracked file.
        (workspace.repo / "b.txt").write_text("uncommitted edit\n", encoding="utf-8")
        (workspace.repo / "new.txt").write_text("brand new\n", encoding="utf-8")

        discarded = await executor.discard_all_workspace_changes()

        assert set(discarded) == {"a.txt", "b.txt", "new.txt"}
        # Still isolated in the same workspace; only the changes are gone.
        assert executor.workspace_mode == "isolated"
        assert executor.workspace is workspace
        assert (workspace.repo / "a.txt").read_text(encoding="utf-8") == "one\n"
        assert (workspace.repo / "b.txt").read_text(encoding="utf-8") == "two\n"
        assert not (workspace.repo / "new.txt").exists()
        assert executor.workspace_status()["changed_files"] == []
        await executor.abort_workspace()

    asyncio.run(scenario())
    # Main was never touched.
    assert (main / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert (main / "b.txt").read_text(encoding="utf-8") == "two\n"


def test_discard_all_clears_conflict_state(tmp_path: Path):
    """discard-all after a conflict: decisions cleared, state back to active."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-discard-conflict")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    assert manager.merge_back(workspace).outcome == "conflict"
    assert workspace.state == "conflict"
    manager.decide_all_resolutions(workspace, "reject")
    assert workspace.resolution_decisions == {"a.txt": "reject"}

    discarded = manager.discard_all_changes(workspace)

    assert discarded == ["a.txt"]
    assert workspace.state == "active"
    assert workspace.resolution_decisions == {}
    # Back at the base snapshot (not main's version — that is reject+resolve).
    assert (workspace.repo / "a.txt").read_text(encoding="utf-8") == "base\n"
    assert manager.changed_files(workspace) == []
    assert (main / "a.txt").read_text(encoding="utf-8") == "main\n"


def test_sync_advances_base_when_non_overlapping(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n", "b.txt": "two\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-sync")

    # Main moves on b.txt; session edits a.txt — no overlap.
    (main / "b.txt").write_text("two main\n", encoding="utf-8")
    (workspace.repo / "a.txt").write_text("one session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")

    result = manager.sync(workspace)

    assert result.outcome == "merged", result.message
    assert workspace.previous_base_sha  # audit trail recorded
    # Merge-back now applies only the session change, cleanly.
    merged = manager.merge_back(workspace)
    assert merged.outcome == "merged", merged.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "one session\n"
    assert (main / "b.txt").read_text(encoding="utf-8") == "two main\n"


def test_sync_refuses_overlapping_changes(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-sync2")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")

    result = manager.sync(workspace)

    assert result.outcome == "refused"
    assert "a.txt" in result.changed_files


def test_merge_back_refuses_while_main_lock_held(tmp_path: Path):
    """§6.5 step 1: merge-back takes the main checkout lock briefly; a
    held lock refuses the merge instead of interleaving writes."""
    import threading

    from unboundcode.worktrees.lock import CheckoutLock

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    settings = _settings(tmp_path)
    settings.worktree.lock_timeout_seconds = 2
    manager = WorkspaceManager(settings)
    workspace = manager.provision(main, "sess-lock")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")

    lock_dir = tmp_path / "config" / "locks"
    holder = CheckoutLock(main, timeout=1, lock_dir=lock_dir, purpose="test holder")
    acquired = threading.Event()
    release = threading.Event()

    def hold() -> None:
        if holder.acquire_sync(timeout=5):
            acquired.set()
            release.wait(timeout=30)
            holder.release_sync()

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    try:
        assert acquired.wait(timeout=10)
        result = manager.merge_back(workspace)
    finally:
        release.set()
        thread.join(timeout=10)

    assert result.outcome == "refused"
    assert "busy" in result.message.lower()
    assert (main / "a.txt").read_text(encoding="utf-8") == "one\n"


def test_merge_back_binary_file_round_trips(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-bin")

    payload = bytes(range(256)) * 4
    (workspace.repo / "blob.bin").write_bytes(payload)
    assert manager.commit_turn(workspace, "add binary")

    result = manager.merge_back(workspace)

    assert result.outcome == "merged", result.message
    assert (main / "blob.bin").read_bytes() == payload


def test_checkpoint_inside_isolated_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """§11: checkpoint create/restore works against the workspace root."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    # The restore tool reads process settings; point it at the test config.
    import unboundcode.tools.checkpoint as checkpoint_module

    monkeypatch.setattr(checkpoint_module, "get_settings", lambda: executor.settings)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-ckpt")
        read = await executor.call_for_tool(
            "file_read", {"path": str(workspace.repo / "a.txt")}
        )
        assert read.success, read.error
        # A checkpoint is only persisted when its batch closes.
        executor.begin_batch()
        written = await executor.call_for_tool(
            "file_write",
            {"path": str(workspace.repo / "a.txt"), "content": "checkpointed\n"},
            capture=True,
        )
        assert written.success, written.error
        summary = await executor.end_batch()
        assert summary is not None
        checkpoint_id = summary.checkpoint_id
        # The checkpoint record keeps the canonical project root, not the
        # hidden workspace repo path.
        assert executor.checkpoint_recorder().project == Path(workspace.project_root)
        # Restore the checkpoint inside the workspace. checkpoint_restore
        # is a native tool (not a runtime op), so call it directly with
        # cwd pinned to the workspace repo.
        from unboundcode.tools.checkpoint import CheckpointRestoreTool

        restored = await CheckpointRestoreTool().execute(
            id=checkpoint_id, cwd=str(workspace.repo)
        )
        assert restored.success, restored.error
        content = (workspace.repo / "a.txt").read_text(encoding="utf-8")
        assert content == "one\n", content
        await executor.abort_workspace()

    asyncio.run(scenario())
    # Main was never touched.
    assert (main / "a.txt").read_text(encoding="utf-8") == "one\n"


def test_merge_back_identical_both_side_change_is_clean(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-same")

    (workspace.repo / "a.txt").write_text("same new\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("same new\n", encoding="utf-8")

    result = manager.merge_back(workspace)
    assert result.outcome in ("merged", "no_changes"), result.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "same new\n"


def test_merge_back_session_rename_applies(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"old.txt": "content\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-rename")

    (workspace.repo / "old.txt").rename(workspace.repo / "new.txt")
    assert manager.commit_turn(workspace, "rename")

    result = manager.merge_back(workspace)
    assert result.outcome == "merged", result.message
    assert (main / "new.txt").read_text(encoding="utf-8") == "content\n"
    assert not (main / "old.txt").exists()


def test_subagent_inherits_workspace_root_and_mode(tmp_path: Path):
    """§8: providers resolve at spawn time, so a subagent spawned after
    /worktree on inherits the isolated root + mode."""
    from unboundcode.agent.subagent import SubagentTool

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    tool = SubagentTool(project_path=main)

    async def scenario():
        await executor.enter_isolated_workspace("sess-sub")
        tool._project_path_provider = lambda: executor.working
        tool._workspace_mode_provider = lambda: executor.workspace_mode
        assert tool._resolve_project_path() == executor.working
        assert tool._resolve_workspace_mode() == "isolated"
        await executor.abort_workspace()
        # Providers track the toggle back to shared.
        assert tool._resolve_project_path() == main.resolve()
        assert tool._resolve_workspace_mode() == "shared"

    asyncio.run(scenario())


def test_orphan_workspace_recovery_by_id(tmp_path: Path):
    """§12 crash recovery: a workspace left by a dead session can be
    listed, merged, and aborted by a later session via session id."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "dead-session")
    (workspace.repo / "a.txt").write_text("recovered\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "orphan work")

    # A fresh executor (the "later session") discovers and merges it.
    executor = _executor(main, tmp_path)
    orphans = executor.list_orphan_workspaces()
    assert [o["session_id"] for o in orphans] == ["dead-session"]
    assert orphans[0]["changed_files"] == ["a.txt"]

    async def scenario():
        result = await executor.merge_back_workspace_by_id("dead-session")
        assert result.outcome == "merged", result.message

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "recovered\n"
    assert executor.list_orphan_workspaces() == []


def test_orphan_abort_by_id(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "dead-2")
    (workspace.repo / "a.txt").write_text("discard\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "orphan work")

    executor = _executor(main, tmp_path)

    async def scenario():
        await executor.abort_workspace_by_id("dead-2")

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert executor.list_orphan_workspaces() == []


def test_session_id_sanitization(tmp_path: Path):
    from unboundcode.workspaces.manager import WorkspaceManager

    sanitize = WorkspaceManager.sanitize_session_id
    assert sanitize("abc-123") == "abc-123"
    assert sanitize("conv:2026/01/01 x") == "conv-2026-01-01-x"
    assert sanitize("") == "session"
    assert sanitize("..") == "session"
    assert sanitize("../escape") == "escape"
    assert "/" not in sanitize("a/b/c")
    assert "\\" not in sanitize("a\\b")
    # Provisioning with a hostile id stays inside the workspaces root.
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    workspace = _manager(tmp_path).provision(main, "evil/../../escape")
    assert workspace.root.parent.name == "workspaces"
    assert workspace.root.is_relative_to(tmp_path / "config" / "workspaces")


def test_submodule_paths_recorded(tmp_path: Path):
    """Gitlink entries are recorded at provisioning (contents opaque)."""
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(main, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "vendor/sub")
    run_git(main, "commit", "-q", "-m", "add submodule")

    workspace = _manager(tmp_path).provision(main, "sess-submod")

    assert workspace.submodule_paths == ["vendor/sub"]


def test_non_git_main_now_manifest_cache_correct(tmp_path: Path):
    """The manifest cache must never change merge outcomes: a second
    merge-back after an external edit sees the new content."""
    main = tmp_path / "plain"
    main.mkdir()
    (main / "a.txt").write_text("v1\n", encoding="utf-8")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-cache")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    # First merge attempt: main unchanged since base → clean apply would
    # succeed, so instead move main to force the cache path to re-hash.
    (main / "a.txt").write_text("main v2\n", encoding="utf-8")
    first = manager.merge_back(workspace)
    assert first.outcome == "conflict", first.message

    # Resolve on the session side to main's version, commit, merge again:
    # the cached manifest must not resurrect stale main content.
    (workspace.repo / "a.txt").write_text("main v2\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "accept main")
    second = manager.merge_back(workspace)
    assert second.outcome in ("merged", "no_changes"), second.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "main v2\n"
    # Cache file exists and is well-formed.
    manifest = workspace.repo / ".git" / "uc-main-manifest.json"
    assert manifest.exists()


def test_resolution_apply_flow(tmp_path: Path):
    """§6.6 system-side contract: conflict_report renders the three
    versions; after the session adopts a resolution and commits, the
    next merge-back applies exactly that resolution."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-res")

    (workspace.repo / "a.txt").write_text("session line\nbase\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    # Main's conflicting change arrives as a commit (another agent's work),
    # not as dirty state — dirty overlap is a separate refusal path.
    (main / "a.txt").write_text("main line\nbase\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    report = manager.conflict_report(workspace)
    assert "## a.txt" in report
    assert "session line" in report and "main line" in report

    # Agent-side resolution: keep both lines, commit. A plain re-merge
    # still conflicts (both sides diverge from base); the approved
    # resolution is applied via apply_resolution after an explicit
    # per-file approve decision.
    (workspace.repo / "a.txt").write_text(
        "main line\nsession line\nbase\n", encoding="utf-8"
    )
    assert manager.commit_turn(workspace, "resolution: keep both")
    # Undecided: apply refuses and lists the path.
    blocked = manager.apply_resolution(workspace)
    assert blocked.outcome == "refused"
    assert "a.txt" in blocked.changed_files
    manager.decide_resolution(workspace, "a.txt", "approve")
    result = manager.apply_resolution(workspace)
    assert result.outcome == "merged", result.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "main line\nsession line\nbase\n"


def test_main_changes_investigation(tmp_path: Path):
    """Item 4: the isolated agent investigates main's movement through a
    diff-shaped report (status), without direct read access to main."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n", "b.txt": "two\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-inv")

    before = manager.main_changes(workspace)
    assert before["moved"] is False
    assert before["files"] == []

    (main / "b.txt").write_text("two changed\n", encoding="utf-8")
    (main / "c.txt").write_text("new in main\n", encoding="utf-8")

    after = manager.main_changes(workspace)
    assert after["moved"] is True
    by_path = {f["path"]: f["status"] for f in after["files"]}
    assert by_path == {"b.txt": "M", "c.txt": "A"}
    assert "2 files changed" in after["shortstat"] or "2 files" in after["shortstat"]

    status = manager.status(workspace)
    assert status["main_moved"] is True
    assert status["main_changed_files"] == ["b.txt", "c.txt"]


def test_submodule_contents_provisioned(tmp_path: Path):
    """Item 2: submodule contents are present in the hidden workspace."""
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub content\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(main, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "vendor/sub")
    run_git(main, "commit", "-q", "-m", "add submodule")

    workspace = _manager(tmp_path).provision(main, "sess-subcontent")

    assert workspace.submodule_paths == ["vendor/sub"]
    assert (workspace.repo / "vendor" / "sub" / "s.txt").read_text(
        encoding="utf-8"
    ) == "sub content\n"


def test_conflict_report_includes_unified_diffs(tmp_path: Path):
    """Item 3: the proposal material carries ready-made unified diffs."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-diffs")

    (workspace.repo / "a.txt").write_text("session line\nbase\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main line\nbase\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    report = manager.conflict_report(workspace)

    assert "--- diff base->main ---" in report
    assert "--- diff base->session ---" in report
    assert "+main line" in report
    assert "+session line" in report
    assert "--- a.txt (base)" in report


def test_conflict_diff_on_demand(tmp_path: Path):
    """Item 1: per-path diff paging for the conflict review panel."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n", "b.txt": "keep\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-page")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    diff = manager.conflict_diff(workspace, "a.txt")
    assert "## a.txt" in diff
    assert "+main" in diff
    assert "+session" in diff

    clean = manager.conflict_diff(workspace, "b.txt")
    assert "(no change)" in clean

    missing = manager.conflict_diff(workspace, "nope.txt")
    assert "No such path" in missing


def test_per_turn_auto_merge_stays_isolated(tmp_path: Path):
    """End-of-turn auto-merge: clean merge applies to main, base advances,
    session remains isolated for the next prompt."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-turn")
        base_before = workspace.base_sha
        (workspace.repo / "a.txt").write_text("turn one\n", encoding="utf-8")

        result = await executor.auto_merge_workspace_turn()

        assert result is not None and result.outcome == "merged", result
        assert executor.workspace_mode == "isolated"
        assert executor.working == workspace.repo
        assert workspace.base_sha != base_before  # base advanced
        assert workspace.state == "active"
        # Second turn: another edit merges cleanly against the new base.
        (workspace.repo / "a.txt").write_text("turn two\n", encoding="utf-8")
        second = await executor.auto_merge_workspace_turn()
        assert second is not None and second.outcome == "merged", second
        await executor.abort_workspace()

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "turn two\n"


def test_per_turn_auto_merge_conflict_stays_isolated(tmp_path: Path):
    """Conflicting turn work: nothing applied, workspace stays isolated
    in conflict state for per-file decisions."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-turnconf")
        (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
        (main / "a.txt").write_text("main\n", encoding="utf-8")
        run_git(main, "add", "-A")
        run_git(main, "commit", "-q", "-m", "main edit")

        result = await executor.auto_merge_workspace_turn()

        assert result is not None and result.outcome == "conflict", result
        assert executor.workspace_mode == "isolated"
        assert workspace.state == "conflict"
        await executor.abort_workspace()

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "main\n"


def test_per_file_reject_keeps_main_version(tmp_path: Path):
    """Reject: main's version wins for that path; approve takes session's."""
    main = init_repo(
        tmp_path / "repo", files={"a.txt": "base a\n", "b.txt": "base b\n"}
    )
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-decide")

    (workspace.repo / "a.txt").write_text("session a\n", encoding="utf-8")
    (workspace.repo / "b.txt").write_text("session b\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edits")
    (main / "a.txt").write_text("main a\n", encoding="utf-8")
    (main / "b.txt").write_text("main b\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edits")

    conflicted = manager.merge_back(workspace)
    assert conflicted.outcome == "conflict"

    manager.decide_resolution(workspace, "a.txt", "approve")
    manager.decide_resolution(workspace, "b.txt", "reject")
    result = manager.apply_resolution(workspace)

    assert result.outcome == "merged", result.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "session a\n"
    assert (main / "b.txt").read_text(encoding="utf-8") == "main b\n"
    assert workspace.resolution_decisions == {}  # cleared on apply


def test_decide_all_approve_then_resolve(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-all")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    assert manager.merge_back(workspace).outcome == "conflict"
    paths = manager.decide_all_resolutions(workspace, "approve")
    assert paths == ["a.txt"]
    result = manager.apply_resolution(workspace)
    assert result.outcome == "merged", result.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "session\n"


def test_unprovisioned_submodule_recorded_and_skipped(tmp_path: Path):
    """Unreachable remote submodule: recorded as unprovisioned; its path
    is skipped at apply time so main's contents are never clobbered."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    # A submodule pointing at a nonexistent remote.
    run_git(main, "config", "protocol.file.allow", "always")
    (main / ".gitmodules").write_text(
        '[submodule "vendor/gone"]\n\tpath = vendor/gone\n'
        "\turl = https://invalid.example.invalid/gone.git\n",
        encoding="utf-8",
    )
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "broken submodule")
    # Register the gitlink so ls-files sees mode 160000.
    sub_head = run_git(main, "rev-parse", "HEAD").stdout.strip()
    run_git(main, "update-index", "--add", "--cacheinfo", f"160000,{sub_head},vendor/gone")
    run_git(main, "commit", "-q", "-m", "gitlink")

    workspace = _manager(tmp_path).provision(main, "sess-gone")

    assert workspace.submodule_paths == ["vendor/gone"]
    assert workspace.unprovisioned_submodules == ["vendor/gone"]


def test_conflict_report_shows_decision_state(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-decstate")

    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")

    undecided = manager.conflict_report(workspace)
    assert "[decision: undecided]" in undecided

    manager.decide_resolution(workspace, "a.txt", "reject")
    decided = manager.conflict_report(workspace)
    assert "[decision: reject]" in decided


def test_resolve_refusal_message_lists_decisions(tmp_path: Path):
    """The refusal itself names the undecided files and the exact
    commands to decide them (user-facing contract)."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n", "b.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-refuse")

    (workspace.repo / "a.txt").write_text("session a\n", encoding="utf-8")
    (workspace.repo / "b.txt").write_text("session b\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edits")
    (main / "a.txt").write_text("main a\n", encoding="utf-8")
    (main / "b.txt").write_text("main b\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edits")

    assert manager.merge_back(workspace).outcome == "conflict"
    manager.decide_resolution(workspace, "a.txt", "approve")
    refused = manager.apply_resolution(workspace)

    assert refused.outcome == "refused"
    assert refused.changed_files == ["b.txt"]
    assert "b.txt" in refused.message
    assert "/worktree diff <path>" in refused.message
    assert "approve-all" in refused.message


def test_submodule_edit_round_trips_to_main(tmp_path: Path):
    """Provisioned submodule: agent edits inside it, commit_turn commits
    there and captures the new pointer, merge-back fetches the new
    commit into main's submodule and checks it out."""
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub v1\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(main, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub), "vendor/sub")
    run_git(main, "commit", "-q", "-m", "add submodule")

    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-subedit")
    assert workspace.submodule_paths == ["vendor/sub"]
    assert workspace.unprovisioned_submodules == []

    # Agent edits inside the submodule.
    (workspace.repo / "vendor" / "sub" / "s.txt").write_text(
        "sub v2\n", encoding="utf-8"
    )
    assert manager.commit_turn(workspace, "edit submodule")

    result = manager.merge_back(workspace)

    assert result.outcome == "merged", result.message
    # Main's submodule now has the new content checked out.
    assert (main / "vendor" / "sub" / "s.txt").read_text(
        encoding="utf-8"
    ) == "sub v2\n"
    # And the superproject pointer in main moved.
    pointer = run_git(main, "ls-files", "-s", "--", "vendor/sub").stdout
    assert "160000" in pointer


def test_diff_menu_suspends_dock_guard(monkeypatch: pytest.MonkeyPatch):
    """The diff picker suspends the input guard (dock) around the menu,
    exactly like permission prompts, and resumes it afterwards."""
    from types import SimpleNamespace

    import unboundcode.cli as cli_module

    calls: list[str] = []

    class FakeGuard:
        def suspend(self) -> None:
            calls.append("suspend")

        def resume(self) -> None:
            calls.append("resume")

    class FakeExecutor:
        def workspace_conflict_diff(self, path: str) -> str:
            return "diff"

        def decide_workspace_resolution(self, path: str, decision: str) -> None:
            calls.append(f"decide:{decision}")

    def fake_pick(console, title, items, **kwargs):
        calls.append("pick")
        return "approve"

    monkeypatch.setattr("unboundcode.terminal_menu.pick", fake_pick)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)

    import io

    from rich.console import Console

    agent = SimpleNamespace(input_guard=FakeGuard())
    cli_module._diff_menu(Console(file=io.StringIO()), FakeExecutor(), "a.txt", agent)

    assert calls == ["suspend", "pick", "decide:approve", "resume"]


def test_colorize_diff_escapes_and_colors():
    from unboundcode.cli import _colorize_diff

    raw = "## a.txt\n--- a.txt (base)\n+++ a.txt (main)\n@@ -1 +1 @@\n-old\n+new [red]x[/red]"
    colored = _colorize_diff(raw)
    assert "[green]+new" in colored
    assert "[red]-old" in colored
    assert "[cyan]@@" in colored
    # File content cannot inject markup: brackets are escaped.
    assert "\\[red]" in colored


def test_worktree_toggle_persists_and_restores(tmp_path: Path):
    """Bare /worktree toggles; the state persists on the session and a
    resumed session re-enters isolated mode on its first turn."""
    import io
    from types import SimpleNamespace

    from rich.console import Console

    from unboundcode.cli import _handle_worktree_command
    from unboundcode.sessions.manager import WORKSPACE_ISOLATED_STATE

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    persisted: dict[str, bool] = {}

    class FakeStore:
        def append_state(self, key, state):
            persisted.update(state)
            return True

    agent = SimpleNamespace(
        tool_executor=executor,
        conversation_id="sess-toggle",
        session_store=FakeStore(),
        session_key="k",
    )
    console = Console(file=io.StringIO())

    async def scenario():
        # Bare /worktree toggles ON (default off → isolated).
        await _handle_worktree_command("/worktree", agent, console)
        assert executor.workspace_mode == "isolated"
        assert persisted.get(WORKSPACE_ISOLATED_STATE) is True
        # Toggle again → merge back to shared, persisted off.
        await _handle_worktree_command("/worktree", agent, console)
        assert executor.workspace_mode == "shared"
        assert persisted.get(WORKSPACE_ISOLATED_STATE) is False
        # Explicit on still works and persists.
        await _handle_worktree_command("/worktree on", agent, console)
        assert executor.workspace_mode == "isolated"
        assert persisted.get(WORKSPACE_ISOLATED_STATE) is True
        await executor.abort_workspace()

    asyncio.run(scenario())


def test_resume_restores_isolated_mode(tmp_path: Path):
    """A loop constructed with workspace_isolated session metadata
    re-enters the workspace on its first turn."""
    from types import SimpleNamespace

    from unboundcode.agent.loop import AgentLoop

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-resume")

    # Minimal stand-in loop object exercising the restore helper.
    import io

    from rich.console import Console

    loop = SimpleNamespace(
        _workspace_restore_pending=True,
        conversation_id="sess-resume",
        tool_executor=_executor(main, tmp_path),
        console=Console(file=io.StringIO()),
    )

    async def scenario():
        await AgentLoop._restore_isolated_workspace(loop)
        assert loop.tool_executor.workspace_mode == "isolated"
        assert loop.tool_executor.working == workspace.repo
        # Second call is a no-op (pending flag consumed).
        await AgentLoop._restore_isolated_workspace(loop)
        await loop.tool_executor.abort_workspace()

    asyncio.run(scenario())


def test_worktree_busy_refusal_reason(tmp_path: Path):
    """Mid-turn /worktree refuses with a clear reason, not the generic
    unknown-command fallback."""
    from unboundcode.cli_busy_commands import busy_disposition

    allowed, reason = busy_disposition("/worktree")
    assert allowed is False
    assert "wait for the turn" in reason


def test_worktree_badge_reflects_isolated_state(tmp_path: Path):
    """The suggestion badge mirrors the session state for /worktree, like
    /auto-approve's ON/OFF badge."""
    from types import SimpleNamespace

    from unboundcode.workspace_state import worktree_command_state

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    session = SimpleNamespace(metadata={})
    agent = SimpleNamespace(
        tool_executor=executor,
        conv_session=session,
        _workspace_restore_pending=False,
    )

    assert worktree_command_state(agent, "/worktree") == "OFF"

    async def scenario():
        await executor.enter_isolated_workspace("sess-badge")
        assert worktree_command_state(agent, "/worktree") == "ON"
        await executor.abort_workspace()
        assert worktree_command_state(agent, "/worktree") == "OFF"

    asyncio.run(scenario())

    # A resumed session shows ON before its first turn re-enters the workspace.
    session.metadata["workspace_isolated"] = True
    agent._workspace_restore_pending = True
    assert worktree_command_state(agent, "/worktree") == "ON"


def test_resumed_worktree_toggle_turns_off_and_merges(tmp_path: Path):
    """After a resume the saved ON state restores the workspace before the
    bare /worktree toggle merges it back and saves OFF."""
    import io
    from types import SimpleNamespace

    from rich.console import Console

    from unboundcode.cli import _handle_worktree_command
    from unboundcode.sessions.manager import WORKSPACE_ISOLATED_STATE

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    persisted: dict[str, bool] = {}

    class FakeStore:
        def append_state(self, key, state):
            persisted.update(state)
            return True

    async def provision():
        workspace = await executor.enter_isolated_workspace("sess-resume-toggle")
        (workspace.repo / "a.txt").write_text("changed\n", encoding="utf-8")
        assert await executor.commit_workspace_turn()
        executor.detach_isolated_workspace()

    asyncio.run(provision())
    agent = SimpleNamespace(
        tool_executor=executor,
        conversation_id="sess-resume-toggle",
        session_store=FakeStore(),
        session_key="k",
        conv_session=SimpleNamespace(metadata={WORKSPACE_ISOLATED_STATE: True}),
        _workspace_restore_pending=True,
    )
    console = Console(file=io.StringIO())

    asyncio.run(_handle_worktree_command("/worktree", agent, console))

    assert executor.workspace is None
    assert executor.workspace_mode == "shared"
    assert persisted.get(WORKSPACE_ISOLATED_STATE) is False
    assert (main / "a.txt").read_text(encoding="utf-8") == "changed\n"


def test_switch_session_tracks_each_sessions_worktree_state(tmp_path: Path):
    """Switching sessions leaves the old workspace on disk and marks whether
    the target session must re-enter isolated mode."""
    from types import SimpleNamespace

    from unboundcode.sessions.manager import (
        WORKSPACE_ISOLATED_STATE,
        SessionStore,
    )
    from unboundcode.sessions.open_lock import (
        acquire_session_open,
        release_session_open,
    )
    from unboundcode.sessions.resume import switch_session

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    store = SessionStore(tmp_path / "sessions")
    isolated = store.create(agent_id="unboundcode", session_id="iso00001")
    shared = store.create(agent_id="unboundcode", session_id="shr00001")
    store.append_state(isolated.key, {WORKSPACE_ISOLATED_STATE: True})
    store.append_state(shared.key, {WORKSPACE_ISOLATED_STATE: False})
    isolated = store.reload(isolated.key)
    shared = store.reload(shared.key)

    async def enter():
        await executor.enter_isolated_workspace("iso00001")

    asyncio.run(enter())
    assert executor.workspace is not None
    workspace_repo = executor.workspace.repo

    acquire_session_open(store.sessions_dir, isolated.key)
    agent = SimpleNamespace(
        session_store=store,
        conv_session=isolated,
        session_key=isolated.key,
        conversation_id=isolated.key.session_id,
        tool_executor=executor,
        reset=lambda: None,
        approval_context=SimpleNamespace(auto_approve_ask=False),
        provider=SimpleNamespace(
            config=SimpleNamespace(model="m1"),
            provider_name="openai",
            reasoning_effort="",
        ),
        router=None,
        _workspace_restore_pending=False,
    )
    try:
        assert switch_session(agent, str(shared.key)) == shared.key.session_id
        assert executor.workspace is None
        assert executor.workspace_mode == "shared"
        assert workspace_repo.exists()
        assert agent._workspace_restore_pending is False

        assert switch_session(agent, str(isolated.key)) == isolated.key.session_id
        assert agent._workspace_restore_pending is True
    finally:
        release_session_open(shared.key)
        release_session_open(isolated.key)


def test_worktree_on_badge_is_green_even_when_selected():
    """The ON text stays green when its /worktree row is highlighted."""
    from types import SimpleNamespace

    from rich.console import Console

    from unboundcode.agent import chat_prompt
    from unboundcode.workspace_state import worktree_command_state

    agent = SimpleNamespace(
        tool_executor=SimpleNamespace(workspace=None),
        _workspace_restore_pending=True,
    )
    chat_prompt.set_command_state_provider(
        lambda name: worktree_command_state(agent, name)
    )
    try:
        console = Console(
            record=True,
            width=100,
            force_terminal=True,
            color_system="standard",
        )
        console.print(
            chat_prompt.render_prompt(chat_prompt.PromptState(text="/worktree"))
        )
        styled = console.export_text(styles=True)
    finally:
        chat_prompt.set_command_state_provider(None)

    assert "\x1b[1;32m● ON" in styled


def test_isolated_policy_blocks_main_tree_writes(tmp_path: Path):
    """In isolated mode the allowed roots are the workspace, not main (§6.3)."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-11")
        policy = executor._policy(executor.working)
        assert policy["allowed_roots"] == [str(workspace.repo.resolve())]
        # A write addressed at the main tree must be refused by the runtime.
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(main / "escape.txt"), "content": "nope\n"},
        )
        assert result.success is False
        await executor.abort_workspace()

    asyncio.run(scenario())
    assert not (main / "escape.txt").exists()


# ── Audit-pass coverage: delete-vs-edit, swarm composition, memory keying ────


def test_merge_back_delete_vs_edit_is_conflict(tmp_path: Path):
    """Session deletes a file main edited: conflict, main untouched."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n", "keep.txt": "k\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-del")

    (workspace.repo / "a.txt").unlink()
    assert manager.commit_turn(workspace, "session deletes a")
    (main / "a.txt").write_text("main edits a\n", encoding="utf-8")

    result = manager.merge_back(workspace)

    assert result.outcome == "conflict", result.message
    by_path = {c.path: c for c in result.conflicts}
    assert "a.txt" in by_path
    assert by_path["a.txt"].kind == "modify/delete"
    assert by_path["a.txt"].session is None  # deleted on the session side
    assert by_path["a.txt"].main == "main edits a\n"
    # Main untouched; session deletion preserved in the workspace.
    assert (main / "a.txt").read_text(encoding="utf-8") == "main edits a\n"
    assert not (workspace.repo / "a.txt").exists()


def test_merge_back_edit_vs_delete_is_conflict(tmp_path: Path):
    """Session edits a file main deleted: conflict, nothing resurrected."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-del2")

    (workspace.repo / "a.txt").write_text("session edits a\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").unlink()

    result = manager.merge_back(workspace)

    assert result.outcome == "conflict", result.message
    by_path = {c.path: c for c in result.conflicts}
    assert "a.txt" in by_path
    assert by_path["a.txt"].main is None  # deleted on the main side
    assert by_path["a.txt"].session == "session edits a\n"
    assert not (main / "a.txt").exists()


def test_merge_back_binary_both_changed_is_binary_conflict(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    (main / "blob.bin").write_bytes(b"\x00base")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "add blob")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-binconf")

    (workspace.repo / "blob.bin").write_bytes(b"\x00session")
    assert manager.commit_turn(workspace, "session binary")
    (main / "blob.bin").write_bytes(b"\x00main")

    result = manager.merge_back(workspace)

    assert result.outcome == "conflict", result.message
    by_path = {c.path: c for c in result.conflicts}
    assert by_path["blob.bin"].kind == "binary"
    assert (main / "blob.bin").read_bytes() == b"\x00main"


def test_symlink_preserved_through_provision_and_merge(tmp_path: Path):
    import os

    main = init_repo(tmp_path / "repo", files={"real.txt": "payload\n"})
    os.symlink("real.txt", main / "link.txt")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "add link")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-link")

    # Provisioning preserves the link itself, not its target content.
    assert (workspace.repo / "link.txt").is_symlink()
    assert os.readlink(workspace.repo / "link.txt") == "real.txt"

    # Session retargets the link; merge-back recreates it in main.
    (workspace.repo / "link.txt").unlink()
    os.symlink("other.txt", workspace.repo / "link.txt")
    (workspace.repo / "other.txt").write_text("other\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "retarget link")

    result = manager.merge_back(workspace)

    assert result.outcome == "merged", result.message
    assert (main / "link.txt").is_symlink()
    assert os.readlink(main / "link.txt") == "other.txt"
    assert (main / "other.txt").read_text(encoding="utf-8") == "other\n"


def test_swarm_task_merges_into_session_branch_not_main(tmp_path: Path):
    """Stage 5 composition: a swarm based on the isolated workspace merges
    task work into the session branch; main changes only at merge-back."""
    from unboundcode.autonomous.workspaces import WorktreeWorkspaces
    from unboundcode.worktrees.manager import WorktreeManager

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    settings = _settings(tmp_path)
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-swarm")

    # Swarm machinery rooted at the hidden workspace repo (as /swarm does
    # via executor.working in isolated mode).
    swarm_manager = WorktreeManager(
        workspace.repo,
        config=settings.worktree,
        settings=settings,
    )
    workspaces = WorktreeWorkspaces(swarm_manager)

    async def scenario():
        await workspaces.setup("swarm-test")
        task_path = workspaces.create_task("0")
        (task_path / "swarm.txt").write_text("from swarm task\n", encoding="utf-8")
        head = workspaces.commit_task("0", "swarm task work")
        assert head
        outcome = workspaces.merge_task("0", head, "merge task 0")
        assert outcome.success, outcome
        # Fold the integration branch into the session branch (what the
        # orchestrator's final merge instruction does against the
        # session checkout, whose HEAD is the session branch).
        run_git(workspace.repo, "merge", "--no-ff", "-q", "-m", "swarm integration", workspaces.integration_branch)
        await workspaces.cleanup(remove_integration=True)

    asyncio.run(scenario())

    # Session branch has the swarm work; main does not — yet.
    assert (workspace.repo / "swarm.txt").read_text(encoding="utf-8") == "from swarm task\n"
    assert not (main / "swarm.txt").exists()

    result = manager.merge_back(workspace)
    assert result.outcome == "merged", result.message
    assert (main / "swarm.txt").read_text(encoding="utf-8") == "from swarm task\n"


def test_memory_keying_stable_across_toggle(tmp_path: Path):
    """§8: memory is keyed by the canonical project root, built once at
    session construction — toggling /worktree never re-keys it. Pins both
    halves: (a) the hazard (workspace repo canonicalizes to itself), and
    (b) the invariant (a service built from the canonical main root sees
    facts regardless of executor root)."""
    from unboundcode.config import MemoryConfig
    from unboundcode.memstore.service import MemoryService
    from unboundcode.worktrees.paths import canonical_project_root, project_id

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-mem")

    # (a) The hazard: the hidden repo is its own clone's main worktree, so
    # canonicalizing IT would fork the memory namespace. The runtime must
    # never rebuild memory from the executor root after a toggle.
    assert canonical_project_root(workspace.repo) == workspace.repo.resolve()
    assert project_id(workspace.repo) != project_id(main)

    # (b) The invariant: the service is built once from the canonical main
    # root (build_agent_runtime) and shared across modes.
    cfg = MemoryConfig(
        db_path=tmp_path / "mem.db",
        storage="hybrid",
        max_items=8,
        max_context_tokens=700,
        max_session_memory_tokens=4000,
    )
    canonical_main = canonical_project_root(main)
    service = MemoryService(
        cfg, project_path=canonical_main, worktree_path=main
    )
    try:
        service.save(
            "checkout lock wedge: when 'Checkout is busy' names a dead pid, "
            "the lock self-heals via live-token tracking",
            subject="checkout lock wedge",
            tags=["checkout-lock"],
        )
        hits = service.search("checkout lock busy", limit=3)
        assert hits, "fact saved under canonical main key not found"
        assert any("checkout lock" in (h.fact.content or "").lower() for h in hits)
        # The workspace's recorded project_root matches the canonical key.
        assert workspace.project_root == str(canonical_main)
    finally:
        service.close()


# ── Automatic main-change monitoring and snapshot edge cases ────────────────


def test_workspace_main_update_notice_reports_each_new_main_tree(tmp_path: Path):
    """Automatic check: one notice per new main tree, throttled between
    checks, with changed paths/statuses and shortstat."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    settings = _settings(tmp_path)
    settings.workspace.main_check_interval_seconds = 30.0
    executor = ToolExecutor(settings, roots=[main], log_dir=tmp_path / "logs")

    async def scenario():
        await executor.enter_isolated_workspace("sess-watch")
        # Nothing has changed in main yet: no notice.
        assert await executor.workspace_main_update(force=True) is None
        # Main moves. A throttled check waits; a forced check reports it.
        (main / "b.txt").write_text("new in main\n", encoding="utf-8")
        assert await executor.workspace_main_update() is None
        notice = await executor.workspace_main_update(force=True)
        assert notice is not None
        assert "Changed in main:" in notice
        assert "A b.txt" in notice
        assert "Summary:" in notice and "1 file" in notice
        assert "cannot read the main checkout" in notice
        # Same main tree does not notify twice, even when forced.
        assert await executor.workspace_main_update(force=True) is None
        # A new main content change notifies again; interval=0 checks every call.
        settings.workspace.main_check_interval_seconds = 0.0
        (main / "b.txt").write_text("newer in main\n", encoding="utf-8")
        second = await executor.workspace_main_update()
        assert second is not None
        assert "b.txt" in second
        await executor.abort_workspace()

    asyncio.run(scenario())


def test_workspace_main_update_injects_synthetic_context_message(tmp_path: Path):
    import io

    from rich.console import Console

    from unboundcode.agent.events import AgentEvents

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    class DummyAgent(AgentEvents):
        def __init__(self, active_executor):
            self.tool_executor = active_executor
            self.messages = []
            self.console = Console(file=io.StringIO())

    async def scenario():
        await executor.enter_isolated_workspace("sess-inject")
        agent = DummyAgent(executor)
        assert await agent._check_workspace_main_changes(force=True) is None
        (main / "c.txt").write_text("main change\n", encoding="utf-8")
        notice = await agent._check_workspace_main_changes(force=True)
        assert notice is not None
        assert len(agent.messages) == 1
        message = agent.messages[0]
        assert message.role == "user"
        assert message.seq is None  # synthetic, never persisted
        assert "[SYSTEM] Main checkout update" in (message.content or "")
        assert "A c.txt" in (message.content or "")
        await executor.abort_workspace()

    asyncio.run(scenario())


def test_after_turn_compaction_hook_does_not_auto_merge():
    """The before_compaction extraction hook must not commit/merge partial
    turn work just because compaction fired mid-turn."""
    from types import SimpleNamespace

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    calls: list[str] = []

    async def auto_merge():
        calls.append("merge")
        return None

    loop = SimpleNamespace(
        tool_executor=SimpleNamespace(auto_merge_workspace_turn=auto_merge),
        memory_read_only=True,
        memory_service=None,
        session_key=None,
        _announce_workspace_merge=lambda result: None,
    )
    asyncio.run(
        EnhancedAgentLoop._after_turn(
            loop, "continue", before_compaction=True, count_tokens=False
        )
    )
    assert calls == []
    asyncio.run(EnhancedAgentLoop._after_turn(loop, "continue"))
    assert calls == ["merge"]


def test_provision_git_repo_staged_rename_drops_old_path(tmp_path: Path):
    main = init_repo(tmp_path / "repo", files={"old.txt": "old\n"})
    run_git(main, "mv", "old.txt", "new.txt")

    workspace = _manager(tmp_path).provision(main, "sess-ren")

    assert not (workspace.repo / "old.txt").exists()
    assert (workspace.repo / "new.txt").read_text(encoding="utf-8") == "old\n"


def test_dirty_submodule_does_not_look_deleted_in_main_snapshot(tmp_path: Path):
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub content\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(
        main,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "vendor/sub",
    )
    run_git(main, "commit", "-q", "-m", "add submodule")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-dirtysub")
    (main / "vendor" / "sub" / "s.txt").write_text("dirty sub\n", encoding="utf-8")

    changes = manager.main_changes(workspace)

    assert changes["moved"] is False, changes


def test_extractive_summary_ignores_synthetic_workspace_notice():
    from unboundcode.context_engine.checkpoint import extractive_summary
    from unboundcode.providers.llm import Message

    messages = [
        Message(
            role="user",
            content="[SYSTEM] Main checkout update: main changed since base.",
        ),
        Message(role="user", content="Fix the login bug", seq=1),
    ]

    summary = extractive_summary(messages)

    assert "Fix the login bug" in summary
    assert "Main checkout update" not in summary


def test_conflict_report_applies_clean_merge_automatically(tmp_path: Path):
    """A clean merge in the review path applies automatically."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-report")
    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")

    report = manager.conflict_report(workspace)

    assert "Merged 1 file(s) into main." in report
    assert (main / "a.txt").read_text(encoding="utf-8") == "session\n"
    assert workspace.state == "merged"


def test_enter_isolated_keeps_dirty_submodule_contents(tmp_path: Path):
    """Shared->isolated transfer must not delete a dirty submodule dir."""
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub content\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(
        main,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "vendor/sub",
    )
    run_git(main, "commit", "-q", "-m", "add submodule")
    (main / "vendor" / "sub" / "s.txt").write_text(
        "dirty in main\n", encoding="utf-8"
    )
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-submove")
        assert (workspace.repo / "vendor" / "sub" / "s.txt").read_text(
            encoding="utf-8"
        ) == "sub content\n"
        await executor.abort_workspace()

    asyncio.run(scenario())


def test_apply_resolution_keeps_conflicted_submodule_pointer(tmp_path: Path):
    """Approving a gitlink conflict takes the session pointer, not a delete."""
    sub = init_repo(tmp_path / "sub", files={"s.txt": "sub v1\n"})
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    run_git(
        main,
        "-c",
        "protocol.file.allow=always",
        "submodule",
        "add",
        "-q",
        str(sub),
        "vendor/sub",
    )
    run_git(main, "commit", "-q", "-m", "add submodule")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-subconf")

    (workspace.repo / "vendor" / "sub" / "s.txt").write_text(
        "sub session\n", encoding="utf-8"
    )
    assert manager.commit_turn(workspace, "session sub edit")
    main_sub = main / "vendor" / "sub"
    (main_sub / "s.txt").write_text("sub main\n", encoding="utf-8")
    run_git(main_sub, "add", "-A")
    run_git(main_sub, "commit", "-q", "-m", "main sub edit")
    run_git(main, "add", "vendor/sub")
    run_git(main, "commit", "-q", "-m", "main pointer")

    result = manager.merge_back(workspace)
    assert result.outcome == "conflict", result.message
    assert "vendor/sub" in {c.path for c in result.conflicts}

    manager.decide_resolution(workspace, "vendor/sub", "approve")
    applied = manager.apply_resolution(workspace)

    assert applied.outcome == "merged", applied.message
    assert (main / "vendor" / "sub" / "s.txt").read_text(
        encoding="utf-8"
    ) == "sub session\n"
    assert "160000" in run_git(main, "ls-files", "-s", "--", "vendor/sub").stdout


def test_non_git_merge_refuses_post_snapshot_main_change(tmp_path: Path):
    """Non-git main: a change after the merge snapshot blocks the apply."""
    main = tmp_path / "plain"
    main.mkdir()
    (main / "a.txt").write_text("base\n", encoding="utf-8")
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-plain-race")
    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")

    main_now = manager._main_now_commit(workspace)
    # The user edits main after the snapshot used for merge computation.
    (main / "a.txt").write_text("user race\n", encoding="utf-8")
    merged_tree = run_git(
        workspace.repo, "rev-parse", f"{workspace.branch}^{{tree}}"
    ).stdout.strip()
    refused = manager._apply_tree_to_main(
        workspace, workspace.repo, merged_tree, ["a.txt"], main_now=main_now
    )

    assert refused is not None and refused.outcome == "refused"
    assert "a.txt" in refused.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "user race\n"


# ── Final-pass fixes: reattach, git race, stale decisions, conflict parsing ──


def test_git_merge_refuses_post_snapshot_main_commit(tmp_path: Path):
    """Git main: a commit after the merge snapshot blocks the apply.

    A clean committed change is absent from the dirty set; checking only
    dirty overlap would overwrite that commit's working-tree change.
    """
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-git-race")
    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")

    main_now = manager._main_now_commit(workspace)
    (main / "a.txt").write_text("main committed race\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main race commit")
    merged_tree = run_git(
        workspace.repo, "rev-parse", f"{workspace.branch}^{{tree}}"
    ).stdout.strip()
    refused = manager._apply_tree_to_main(
        workspace, workspace.repo, merged_tree, ["a.txt"], main_now=main_now
    )

    assert refused is not None and refused.outcome == "refused"
    assert "a.txt" in refused.message
    assert (main / "a.txt").read_text(encoding="utf-8") == "main committed race\n"


def test_reattach_existing_workspace_skips_shared_transfer(tmp_path: Path):
    """Resume/reattach must not copy main's dirty tree over session work."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-reattach")
        (workspace.repo / "a.txt").write_text("session work\n", encoding="utf-8")
        assert await executor.commit_workspace_turn()
        branch_head = run_git(
            workspace.repo, "rev-parse", workspace.branch
        ).stdout.strip()
        executor.detach_isolated_workspace()
        assert executor.workspace_mode == "shared"
        # Main changes while the session is detached (another session or user).
        (main / "a.txt").write_text("main moved\n", encoding="utf-8")

        again = await executor.enter_isolated_workspace("sess-reattach")

        assert (again.repo / "a.txt").read_text(encoding="utf-8") == "session work\n"
        assert (
            run_git(again.repo, "rev-parse", again.branch).stdout.strip()
            == branch_head
        )
        await executor.abort_workspace()

    asyncio.run(scenario())
    assert (main / "a.txt").read_text(encoding="utf-8") == "main moved\n"


def test_clean_merge_clears_stale_resolution_decisions(tmp_path: Path):
    """A clean merge ends the conflict round; an old approval must not
    auto-apply to a later conflict on the same path."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-stale-dec")
    (workspace.repo / "a.txt").write_text("session1\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session1")
    (main / "a.txt").write_text("main1\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main1")
    assert manager.merge_back(workspace).outcome == "conflict"
    manager.decide_resolution(workspace, "a.txt", "approve")
    assert workspace.resolution_decisions == {"a.txt": "approve"}

    # The session adopts main's content, so the next merge ends the round cleanly.
    (workspace.repo / "a.txt").write_text("main1\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "adopt main")
    clean = manager.merge_back(workspace, keep_isolated=True)
    assert clean.outcome in ("merged", "no_changes"), clean.message
    assert workspace.resolution_decisions == {}
    assert workspace.state == "active"

    # A new conflict on the same path must require a fresh decision.
    (workspace.repo / "a.txt").write_text("session2\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session2")
    (main / "a.txt").write_text("main2\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main2")
    assert manager.merge_back(workspace).outcome == "conflict"
    assert workspace.resolution_decisions == {}
    blocked = manager.apply_resolution(workspace)
    assert blocked.outcome == "refused"
    assert "a.txt" in blocked.changed_files
    assert (main / "a.txt").read_text(encoding="utf-8") == "main2\n"


def test_sync_clears_stale_conflict_state_and_decisions(tmp_path: Path):
    """A successful sync settles the old conflict round."""
    main = init_repo(
        tmp_path / "repo", files={"a.txt": "base a\n", "b.txt": "base b\n"}
    )
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-sync-clear")
    (workspace.repo / "a.txt").write_text("session a\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main a\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main a")
    conflict = manager.merge_back(workspace)
    assert conflict.outcome == "conflict"
    manager.decide_resolution(workspace, "a.txt", "approve")

    # Main reverts the overlapping path and moves on a non-overlapping one.
    (main / "a.txt").write_text("base a\n", encoding="utf-8")
    (main / "b.txt").write_text("main b\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main moves")

    result = manager.sync(workspace)

    assert result.outcome == "merged", result.message
    assert workspace.state == "active"
    assert workspace.resolution_decisions == {}


def test_parse_merge_conflicts_accepts_sha256_object_ids(tmp_path: Path):
    """Conflict parsing accepts 64-hex object ids (SHA-256 repositories)."""
    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-sha256")
    main_now = manager._main_now_commit(workspace)
    lines = [
        "100644 " + "a" * 64 + " 1\ta.txt",
        "100644 " + "b" * 64 + " 2\ta.txt",
        "100644 " + "c" * 64 + " 3\ta.txt",
    ]

    conflicts = manager._parse_merge_conflicts(
        workspace.repo, workspace, main_now, lines
    )

    assert [conflict.path for conflict in conflicts] == ["a.txt"]
    assert conflicts[0].kind == "content"


def test_unparseable_conflicts_refuse_to_apply(tmp_path: Path, monkeypatch):
    """Return code 1 with no parsed conflicts must never apply anything."""
    from unboundcode.workspaces.manager import WorkspaceError

    main = init_repo(tmp_path / "repo", files={"a.txt": "base\n"})
    manager = _manager(tmp_path)
    workspace = manager.provision(main, "sess-badparse")
    (workspace.repo / "a.txt").write_text("session\n", encoding="utf-8")
    assert manager.commit_turn(workspace, "session edit")
    (main / "a.txt").write_text("main\n", encoding="utf-8")
    run_git(main, "add", "-A")
    run_git(main, "commit", "-q", "-m", "main edit")
    monkeypatch.setattr(
        manager, "_parse_merge_conflicts", lambda *args, **kwargs: []
    )

    with pytest.raises(WorkspaceError) as caught:
        manager.merge_back(workspace)

    assert caught.value.code == "MERGE_FAILED"
    assert "could not be parsed" in str(caught.value)
    assert (main / "a.txt").read_text(encoding="utf-8") == "main\n"


def test_subagent_and_swarm_keep_canonical_project_key(tmp_path: Path):
    """Child agents in an isolated workspace keep the canonical main
    project root for memory and checkpoint identity (plan §8)."""
    from unboundcode.agent.subagent import SubagentTool
    from unboundcode.autonomous.swarm import SwarmOrchestrator
    from unboundcode.runtime import build_agent_runtime

    main = init_repo(tmp_path / "repo", files={"a.txt": "one\n"})
    executor = _executor(main, tmp_path)
    tool = SubagentTool(project_path=main)

    async def scenario():
        workspace = await executor.enter_isolated_workspace("sess-canon")
        expected = Path(workspace.project_root)
        tool._project_path_provider = lambda: executor.working
        tool._workspace_mode_provider = lambda: executor.workspace_mode
        tool._canonical_project_provider = lambda: expected

        assert Path(tool._resolve_canonical_project()) == expected
        runtime = build_agent_runtime(
            project_path=tool._resolve_canonical_project(),
            worktree_path=tool._resolve_project_path(),
            enable_memory=False,
            persist_sessions=False,
            settings=_settings(tmp_path),
        )
        assert runtime.canonical_project_path == expected
        assert runtime.project_path == workspace.repo.resolve()

        child_executor = ToolExecutor(
            _settings(tmp_path), roots=[workspace.repo], log_dir=tmp_path / "logs"
        )
        child_executor.project_root = str(expected)
        assert child_executor._project_root_path() == expected

        orchestrator = SwarmOrchestrator(
            project_path=workspace.repo,
            canonical_project_path=expected,
            settings=_settings(tmp_path),
        )
        assert orchestrator.canonical_project_path == expected
        await executor.abort_workspace()

    asyncio.run(scenario())

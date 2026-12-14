"""Phase 2C: shell and git capture through the executor batch path."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import simulate_process_crash
from tests.fixtures.git_repo import GIT, init_repo, run_git
from unboundcode.config import CheckpointConfig, Settings, WorktreeConfig
from unboundcode.providers.llm import ToolCall
from unboundcode.recovery.checkpoints import CheckpointStore
from unboundcode.recovery.recorder import CheckpointRecorder
from unboundcode.tools.base import ToolResult
from unboundcode.tools.execution import ToolExecutor
from unboundcode.tools.git import GitTool
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return init_repo(
        tmp_path / "repo",
        files={"README.md": "# Test\n", "src/app.py": "print('one')\n"},
    )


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


def _python_command(script: Path) -> str:
    return f'"{sys.executable}" "{script}"'


def _write_script(tmp_path: Path, body: str) -> Path:
    script = tmp_path / "mutate.py"
    script.write_text(body, encoding="utf-8")
    return script


def _run_bash(executor: ToolExecutor, command: str):
    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "bash_execute",
            {"command": command, "timeout": 30},
            capture=True,
        )
        assert result.success, result.error
        return await executor.end_batch()

    return asyncio.run(scenario())


def _store(executor: ToolExecutor) -> CheckpointStore:
    store = executor._checkpoint_store
    assert isinstance(store, CheckpointStore)
    return store


def test_shell_changes_clean_file_restores(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    before = target.read_bytes()
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).write_text('changed\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))
    assert summary is not None
    assert target.read_text(encoding="utf-8") == "changed\n"

    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    entry = next(item for item in manifest.entries if item.rel_path == "README.md")
    assert entry.kind == "modified"
    assert entry.before is not None

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True
    assert target.read_bytes() == before


def test_shell_creates_file_deleted_on_restore(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "new.txt"
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).write_text('new\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))
    assert summary is not None
    assert target.exists()

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True
    assert result.deleted == ["new.txt"]
    assert not target.exists()


def test_shell_deletes_clean_file_restores(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    before = target.read_bytes()
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).unlink()\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))
    assert summary is not None
    assert not target.exists()

    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    entry = next(item for item in manifest.entries if item.rel_path == "README.md")
    assert entry.kind == "deleted"

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True
    assert target.read_bytes() == before


def test_shell_dirty_file_restores_dirty_content(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    target.write_text("dirty before shell\n", encoding="utf-8")
    dirty = target.read_bytes()
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).write_text('shell changed\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))
    assert summary is not None
    assert target.read_text(encoding="utf-8") == "shell changed\n"

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True
    assert target.read_bytes() == dirty


def test_crashed_shell_batch_recovers_dirty_before(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    target.write_text("dirty before\n", encoding="utf-8")
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("crash-dirty")
    recorder.begin_batch()
    recorder.before_shell(cwd=repo, policy=_policy(repo))
    # Simulate the process dying in the middle of the shell command.
    target.write_text("shell changed\n", encoding="utf-8")
    simulate_process_crash(store)

    recovered = CheckpointStore(tmp_path / "checkpoints", config)
    manifests = recovered.list_manifests()
    assert len(manifests) == 1
    assert manifests[0].state == "interrupted"
    assert manifests[0].entries[0].rel_path == "README.md"

    result = recovered.restore(
        manifests[0].id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True, result.error
    assert target.read_text(encoding="utf-8") == "dirty before\n"


def test_crashed_shell_batch_recovers_clean_file_from_head(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    original = target.read_bytes()
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("crash-clean")
    recorder.begin_batch()
    recorder.before_shell(cwd=repo, policy=_policy(repo))
    # A clean file changed by the shell, then the process dies before close.
    target.write_text("shell changed\n", encoding="utf-8")
    simulate_process_crash(store)

    recovered = CheckpointStore(tmp_path / "checkpoints", config)
    manifests = recovered.list_manifests()
    assert len(manifests) == 1
    assert manifests[0].state == "interrupted"
    assert any(entry.rel_path == "README.md" for entry in manifests[0].entries)

    result = recovered.restore(
        manifests[0].id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True, result.error
    assert target.read_bytes() == original


def test_shell_snapshot_respects_file_cap(repo: Path, tmp_path: Path) -> None:
    (repo / "a.txt").write_text("a\n", encoding="utf-8")
    (repo / "b.txt").write_text("b\n", encoding="utf-8")
    config = CheckpointConfig(
        dir=tmp_path / "checkpoints",
        max_files_per_checkpoint=1,
        max_file_bytes=1024 * 1024,
    )
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("limits")
    recorder.begin_batch()
    recorder.before_shell(cwd=repo, policy=_policy(repo))
    # Simulate the shell changing one staged file so the batch has an entry;
    # a read-only batch writes no checkpoint (§C8).
    (repo / "a.txt").write_text("changed\n", encoding="utf-8")
    summary = recorder.end_batch()

    assert summary is not None
    assert summary.partial is True
    assert summary.files <= 1
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert len(manifest.entries) <= 1
    assert any(item.reason == "max_files" for item in manifest.skipped)


def test_shell_snapshot_skips_denied_paths(repo: Path, tmp_path: Path) -> None:
    secret = repo / "private" / "secret.txt"
    secret.parent.mkdir(parents=True)
    secret.write_text("TOKEN=must-not-be-copied\n", encoding="utf-8")
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("denied")
    recorder.begin_batch()
    recorder.before_shell(
        cwd=repo,
        policy={
            "allowed_roots": [str(repo)],
            "denied_globs": ["**/secret.txt"],
            "max_file_bytes": 1024 * 1024,
        },
    )
    # Change a tracked file so the batch has an entry; a skipped-only batch
    # writes no checkpoint (§C8).
    (repo / "README.md").write_text("# Changed\n", encoding="utf-8")
    summary = recorder.end_batch()

    assert summary is not None
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert all(entry.rel_path != "private/secret.txt" for entry in manifest.entries)
    assert any(
        item.rel_path == "private/secret.txt" and item.reason == "denied"
        for item in manifest.skipped
    )
    for blob in store.blobs_dir.rglob("*"):
        if blob.is_file():
            assert b"must-not-be-copied" not in blob.read_bytes()


def test_git_checkout_capture_restores_file(
    repo: Path, tmp_path: Path
) -> None:
    target = repo / "README.md"
    main_content = target.read_bytes()
    run_git(repo, "checkout", "-q", "-b", "other")
    target.write_text("other branch\n", encoding="utf-8")
    run_git(repo, "add", "README.md")
    run_git(repo, "commit", "-q", "-m", "other")
    run_git(repo, "checkout", "-q", "main")

    executor = _executor(repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        result = await executor.execute(
            GitTool(),
            ToolCall(
                id="call_git",
                name="git",
                arguments={"action": "checkout", "branch_name": "other"},
            ),
        )
        assert result.success, result.error
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    assert target.read_text(encoding="utf-8") == "other branch\n"

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True
    assert target.read_bytes() == main_content


def test_large_shell_change_never_marks_tracked_files_created(
    tmp_path: Path,
) -> None:
    """§C1: 450 long paths overflow the Windows command line in one chunk."""
    files = {
        f"deep/dir_{index:03d}/" + ("segment_" * 8) + f"file_{index:03d}.txt": f"v{index}\n"
        for index in range(450)
    }
    repo = init_repo(tmp_path / "repo", files=files)
    script = _write_script(
        tmp_path,
        "from pathlib import Path\n"
        f"root = Path({str(repo)!r})\n"
        "for path in sorted(root.glob('deep/**/*.txt')):\n"
        "    path.write_text(path.read_text() + 'changed\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))

    assert summary is not None
    assert summary.files == len(files)
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert not any(entry.kind == "created" for entry in manifest.entries)
    store = _store(executor)
    for entry in manifest.entries:
        assert entry.before is not None
        original = run_git(repo, "show", f"HEAD:{entry.rel_path}").stdout
        assert store.read_blob(entry.before).decode("utf-8") == original


def test_status_cap_never_promotes_unsnapshotted_paths(
    repo: Path, tmp_path: Path
) -> None:
    """§C2: paths past max_status_entries are never read from HEAD."""
    for name in ("one.txt", "two.txt", "three.txt"):
        (repo / name).write_text(f"{name}\n", encoding="utf-8")
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_status_entries=1,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(
        settings, roots=[repo], log_dir=tmp_path / "logs"
    )
    _run_bash(executor, f'"{sys.executable}" -c "pass"')

    store = _store(executor)
    assert not any(manifest.entries for manifest in store.list_manifests())


def test_file_deleted_before_batch_is_not_restored_from_head(
    repo: Path, tmp_path: Path
) -> None:
    """§C3: a snapshot path with no ref was absent before the batch."""
    (repo / "README.md").unlink()
    executor = _executor(repo, tmp_path)
    _run_bash(executor, f'"{sys.executable}" -c "pass"')
    store = _store(executor)
    assert not any(
        entry.rel_path == "README.md"
        for manifest in store.list_manifests()
        for entry in manifest.entries
    )

    # The same absent-before state, but the shell recreates the file: that is
    # a real `created` entry.
    second_repo = init_repo(
        tmp_path / "repo2", files={"README.md": "# Test\n"}
    )
    (second_repo / "README.md").unlink()
    (tmp_path / "second").mkdir()
    script = _write_script(
        tmp_path / "second",
        "from pathlib import Path\n"
        f"Path({str(second_repo / 'README.md')!r}).write_text('recreated' + chr(10))\n",
    )
    second = _executor(second_repo, tmp_path / "second")
    summary = _run_bash(second, _python_command(script))
    assert summary is not None
    manifest = _store(second).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    entry = next(
        item for item in manifest.entries if item.rel_path == "README.md"
    )
    assert entry.kind == "created"


def test_file_tool_after_shell_uses_pre_shell_before(
    repo: Path, tmp_path: Path
) -> None:
    """§C4: a file tool after the shell records the pre-shell before-image."""
    target = repo / "README.md"
    original = target.read_bytes()
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).write_text('shell\\n')\n",
    )
    executor = _executor(repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        shell = await executor.call_for_tool(
            "bash_execute",
            {"command": _python_command(script), "timeout": 30},
            capture=True,
        )
        assert shell.success, shell.error
        write = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "tool\n", "overwrite": True},
            capture=True,
        )
        assert write.success, write.error
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is not None
    store = _store(executor)
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    entry = next(item for item in manifest.entries if item.rel_path == "README.md")
    assert entry.before is not None
    assert store.read_blob(entry.before) == original


def test_unchanged_capture_leaves_no_journal(repo: Path, tmp_path: Path) -> None:
    """§C5: a capture that ends up unchanged deletes its journal."""
    executor = _executor(repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_edit",
            {
                "path": str(repo / "README.md"),
                "old_string": "not-present",
                "new_string": "x",
            },
            capture=True,
        )
        assert not result.success
        return await executor.end_batch()

    summary = asyncio.run(scenario())
    assert summary is None
    store = _store(executor)
    assert list(store.journal_dir.glob("*")) == []
    assert store.list_manifests() == []


def test_shell_change_to_tracked_secret_is_never_copied(tmp_path: Path) -> None:
    """§C6: a HEAD blob for an excluded path is never installed at close."""
    repo = init_repo(
        tmp_path / "repo",
        files={"a.txt": "a\n", "server.key": "OLD-SECRET\n"},
    )
    secret = repo / "server.key"
    script = _write_script(
        tmp_path,
        "from pathlib import Path\n"
        f"Path({str(secret)!r}).write_text('NEW-SECRET\\n')\n"
        f"Path({str(repo / 'a.txt')!r}).write_text('changed\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))
    assert summary is not None
    store = _store(executor)
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert any(
        item.rel_path == "server.key" and item.reason == "secret"
        for item in manifest.skipped
    )
    for blob in store.blobs_dir.rglob("*"):
        if blob.is_file():
            assert b"OLD-SECRET" not in blob.read_bytes()


def test_file_tool_first_then_shell_recovers_every_path(
    repo: Path, tmp_path: Path
) -> None:
    """§C10: the shell line recovers a batch whose header has no trigger."""
    app = repo / "src" / "app.py"
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("crash-order")
    recorder.begin_batch()
    assert recorder.before_call(
        "file_write", {"path": str(app)}, cwd=repo, policy=_policy(repo)
    )
    app.write_text("print('tool')\n", encoding="utf-8")
    # The shell stages its pre-snapshot after the file tool wrote the header.
    recorder.before_shell(cwd=repo, policy=_policy(repo))
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    (repo / "new.txt").write_text("created\n", encoding="utf-8")
    simulate_process_crash(store)

    recovered = CheckpointStore(tmp_path / "checkpoints", config)
    manifests = recovered.list_manifests()
    assert len(manifests) == 1
    paths = {entry.rel_path for entry in manifests[0].entries}
    assert {"README.md", "new.txt", "src/app.py"} <= paths


def test_head_before_image_respects_file_size_limit(tmp_path: Path) -> None:
    """§C12: an oversized committed blob is skipped, never read into memory."""
    repo = init_repo(
        tmp_path / "repo", files={"a.txt": "a\n", "big.bin": "x" * 4096}
    )
    script = _write_script(
        tmp_path,
        "from pathlib import Path\n"
        f"Path({str(repo / 'a.txt')!r}).write_text('changed\\n')\n"
        f"Path({str(repo / 'big.bin')!r}).write_text('y' * 4096)\n",
    )
    config = CheckpointConfig(
        dir=tmp_path / "checkpoints",
        max_file_bytes=1024,
        max_bytes_per_checkpoint=1024 * 1024,
    )
    store = CheckpointStore(tmp_path / "checkpoints", config)
    executor = ToolExecutor(
        Settings(
            config_dir=tmp_path / "config",
            checkpoint=config,
            worktree=WorktreeConfig(lock_timeout_seconds=2),
        ),
        roots=[repo],
        log_dir=tmp_path / "logs",
    )
    summary = _run_bash(executor, _python_command(script))

    assert summary is not None
    assert summary.partial is True
    manifest = store.load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert all(entry.rel_path != "big.bin" for entry in manifest.entries)
    assert any(
        item.rel_path == "big.bin" and item.reason == "too_large"
        for item in manifest.skipped
    )


def test_read_only_shells_do_not_use_up_retention(
    repo: Path, tmp_path: Path
) -> None:
    """§C8: empty batches must not push a real checkpoint out of retention."""
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_file_bytes=1024 * 1024,
            keep_per_session=3,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    script = _write_script(tmp_path, "pass\n")

    async def scenario():
        executor.begin_batch()
        write = await executor.call_for_tool(
            "file_write",
            {
                "path": str(repo / "src" / "app.py"),
                "content": "print('two')\n",
                "overwrite": True,
            },
            capture=True,
        )
        assert write.success, write.error
        real = await executor.end_batch()
        for _index in range(4):
            executor.begin_batch()
            result = await executor.call_for_tool(
                "bash_execute",
                {"command": _python_command(script), "timeout": 30},
                capture=True,
            )
            assert result.success, result.error
            assert await executor.end_batch() is None
        return real

    real = asyncio.run(scenario())
    assert real is not None
    store = _store(executor)
    assert store.load_manifest(real.checkpoint_id) is not None


def test_required_mode_refuses_a_write_when_over_quota(
    repo: Path, tmp_path: Path
) -> None:
    """§C9: the quota is checked before the tool mutates the worktree."""
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_store_bytes=1,
            keep_days=3650,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    executor.checkpoint_recorder()
    store = _store(executor)
    store.install_bytes(b"x" * 1024)
    target = repo / "README.md"
    before = target.read_bytes()

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "new\n", "overwrite": True},
            capture=True,
        )
        await executor.end_batch()
        return result

    result = asyncio.run(scenario())

    assert result.success is False
    assert result.metadata["code"] == "CHECKPOINT_QUOTA"
    assert target.read_bytes() == before


def test_unborn_repo_shell_file_is_captured(tmp_path: Path) -> None:
    """§N1: a repository with no commits has an empty tree, not no HEAD."""
    repo = tmp_path / "unborn"
    repo.mkdir()
    run_git(repo, "init", "-q")
    target = repo / "new.txt"
    script = _write_script(
        tmp_path,
        f"from pathlib import Path\nPath({str(target)!r}).write_text('new\\n')\n",
    )
    executor = _executor(repo, tmp_path)
    summary = _run_bash(executor, _python_command(script))

    assert summary is not None
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    entry = next(item for item in manifest.entries if item.rel_path == "new.txt")
    assert entry.kind == "created"

    result = _store(executor).restore(
        summary.checkpoint_id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True, result.error
    assert not target.exists()


def test_crashed_unborn_shell_batch_recovers_created_file(
    tmp_path: Path,
) -> None:
    """§N1: crash recovery in an unborn repository uses an empty tree."""
    repo = tmp_path / "unborn-crash"
    repo.mkdir()
    run_git(repo, "init", "-q")
    target = repo / "new.txt"
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=repo, project_path=repo, config=config
    )
    recorder.begin_turn("unborn-crash")
    recorder.begin_batch()
    recorder.before_shell(cwd=repo, policy=_policy(repo))
    target.write_text("new\n", encoding="utf-8")
    simulate_process_crash(store)

    recovered = CheckpointStore(tmp_path / "checkpoints", config)
    manifests = recovered.list_manifests()
    assert len(manifests) == 1
    assert manifests[0].entries[0].rel_path == "new.txt"

    result = recovered.restore(
        manifests[0].id, worktree_path=repo, policy=_policy(repo)
    )
    assert result.success is True, result.error
    assert not target.exists()


def test_nongit_shell_reports_skipped_directories(tmp_path: Path) -> None:
    """§N2: a change under build/ is uncovered, not silently complete."""
    root = tmp_path / "plain"
    (root / "build").mkdir(parents=True)
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    (root / "build" / "out.txt").write_text("old\n", encoding="utf-8")
    script = _write_script(
        tmp_path,
        "from pathlib import Path\n"
        f"root = Path({str(root)!r})\n"
        "(root / 'a.txt').write_text('changed\\n')\n"
        "(root / 'build' / 'out.txt').write_text('rebuilt\\n')\n"
        "(root / 'build' / 'new.txt').write_text('new\\n')\n",
    )
    executor = _executor(root, tmp_path)
    summary = _run_bash(executor, _python_command(script))

    assert summary is not None
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert manifest.partial is True
    assert "nongit_skipped:build" in manifest.uncovered
    assert any(entry.rel_path == "a.txt" for entry in manifest.entries)
    assert not any(
        entry.rel_path.startswith("build/") for entry in manifest.entries
    )


def test_shell_changes_filling_the_cap_are_all_kept(
    tmp_path: Path,
) -> None:
    """§N3: snapshot paths were admitted by the cap; reconcile keeps them."""
    repo = init_repo(
        tmp_path / "repo",
        files={"a.txt": "a\n", "b.txt": "b\n", "c.txt": "c\n"},
    )
    for name in ("a.txt", "b.txt", "c.txt"):
        (repo / name).write_text("dirty\n", encoding="utf-8")
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_files_per_checkpoint=2,
            max_file_bytes=1024 * 1024,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    script = _write_script(
        tmp_path,
        "from pathlib import Path\n"
        f"root = Path({str(repo)!r})\n"
        "for name in ('a.txt', 'b.txt', 'c.txt'):\n"
        "    (root / name).write_text('changed' + chr(10))\n",
    )
    summary = _run_bash(executor, _python_command(script))

    assert summary is not None
    manifest = _store(executor).load_manifest(summary.checkpoint_id)
    assert manifest is not None
    assert manifest.partial is True
    assert len(manifest.entries) == 2
    assert len({entry.rel_path for entry in manifest.entries}) == 2
    assert any(item.reason == "max_files" for item in manifest.skipped)


def test_nongit_shell_then_file_tool_keeps_a_skipped_file(
    tmp_path: Path,
) -> None:
    """§C4: a file under a skipped directory is never called created."""
    root = tmp_path / "plain"
    (root / "build").mkdir(parents=True)
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    target = root / "build" / "out.txt"
    target.write_text("keep\n", encoding="utf-8")
    script = _write_script(tmp_path, "pass\n")
    executor = _executor(root, tmp_path)

    async def scenario():
        executor.begin_batch()
        shell = await executor.call_for_tool(
            "bash_execute",
            {"command": _python_command(script), "timeout": 30},
            capture=True,
        )
        assert shell.success, shell.error
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "changed\n", "overwrite": True},
            capture=True,
        )
        summary = await executor.end_batch()
        return result, summary

    result, summary = asyncio.run(scenario())

    assert result.success is False
    assert result.metadata["code"] == "CHECKPOINT_FAILED"
    assert target.read_text(encoding="utf-8") == "keep\n"
    if summary is not None:
        manifest = _store(executor).load_manifest(summary.checkpoint_id)
        assert manifest is not None
        assert not any(
            entry.rel_path == "build/out.txt" and entry.kind == "created"
            for entry in manifest.entries
        )


def test_gitignored_file_after_shell_is_not_created(
    repo: Path, tmp_path: Path
) -> None:
    """§C4: a shell that leaves an ignored file alone must not make it new."""
    (repo / ".gitignore").write_text("local_settings.json\n", encoding="utf-8")
    run_git(repo, "add", ".gitignore")
    run_git(repo, "commit", "-q", "-m", "ignore local settings")
    target = repo / "local_settings.json"
    target.write_text("secret\n", encoding="utf-8")
    script = _write_script(tmp_path, "pass\n")
    executor = _executor(repo, tmp_path)

    async def scenario():
        executor.begin_batch()
        shell = await executor.call_for_tool(
            "bash_execute",
            {"command": _python_command(script), "timeout": 30},
            capture=True,
        )
        assert shell.success, shell.error
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "changed\n", "overwrite": True},
            capture=True,
        )
        await executor.end_batch()
        return result

    result = asyncio.run(scenario())

    assert result.success is False
    assert result.metadata["code"] == "CHECKPOINT_FAILED"
    assert target.read_text(encoding="utf-8") == "secret\n"


def test_nongit_shell_crash_recovers_created_and_edited_files(
    tmp_path: Path,
) -> None:
    """§C10: a non-git shell journal can rebuild a crashed batch."""
    root = tmp_path / "plain"
    root.mkdir()
    target = root / "a.txt"
    target.write_text("original\n", encoding="utf-8")
    config = CheckpointConfig(dir=tmp_path / "checkpoints")
    store = CheckpointStore(tmp_path / "checkpoints", config)
    recorder = CheckpointRecorder(
        store, worktree_path=root, project_path=root, config=config
    )
    recorder.begin_turn("nongit-crash")
    recorder.begin_batch()
    assert recorder.capture_path("a.txt", cwd=root, policy=_policy(root))
    recorder.before_shell(cwd=root, policy=_policy(root))
    target.write_text("changed\n", encoding="utf-8")
    (root / "new.txt").write_text("new\n", encoding="utf-8")
    simulate_process_crash(store)

    recovered = CheckpointStore(tmp_path / "checkpoints", config)
    manifests = recovered.list_manifests()
    assert len(manifests) == 1
    entries = {entry.rel_path: entry for entry in manifests[0].entries}
    assert entries["a.txt"].before is not None
    assert entries["new.txt"].kind == "created"

    result = recovered.restore(
        manifests[0].id, worktree_path=root, policy=_policy(root)
    )
    assert result.success is True, result.error
    assert target.read_text(encoding="utf-8") == "original\n"
    assert not (root / "new.txt").exists()


def test_over_quota_end_batch_reports_the_kept_checkpoint(
    repo: Path, tmp_path: Path
) -> None:
    """§C9: the kept manifest's id survives the over-quota close error."""
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_store_bytes=1,
            keep_days=3650,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    target = repo / "README.md"

    async def scenario():
        executor.begin_batch()
        result = await executor.call_for_tool(
            "file_write",
            {"path": str(target), "content": "changed\n", "overwrite": True},
            capture=True,
        )
        summary = await executor.end_batch()
        return result, summary

    result, summary = asyncio.run(scenario())

    assert result.success is True, result.error
    assert summary is not None
    assert summary.checkpoint_id in executor.checkpoint_ids
    assert executor.checkpoint_quota_exceeded is True
    assert _store(executor).load_manifest(summary.checkpoint_id) is not None


def test_cancelled_shell_keeps_the_lock_until_the_snapshot_ends(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§C11: cancel during the pre-snapshot; the lock outlives the thread.

    Isolated mode keeps the per-call checkout lock, so the deferred
    release must hold it until the snapshot thread finishes writing.
    """
    settings = _settings(tmp_path)
    settings.workspace.default_mode = "isolated"
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    executor.begin_turn("cancel")
    recorder = executor.checkpoint_recorder()
    real = recorder.before_call
    finished: list[bool] = []

    def slow(*args, **kwargs):
        time.sleep(0.6)
        finished.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(recorder, "before_call", slow)
    script = _write_script(tmp_path, "pass\n")
    lock_dir = Path(settings.config_dir) / "locks"

    async def scenario():
        executor.begin_batch()
        task = asyncio.create_task(
            executor.call_for_tool(
                "bash_execute",
                {"command": _python_command(script), "timeout": 30},
                capture=True,
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        busy = CheckoutLock(repo, timeout=0.2, lock_dir=lock_dir)
        with pytest.raises(CheckoutBusy):
            await busy.acquire()
        for _ in range(40):
            if finished:
                break
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.2)
        acquired = CheckoutLock(repo, timeout=2.0, lock_dir=lock_dir)
        await acquired.acquire()
        await acquired.release()

    asyncio.run(scenario())
    recorder.discard()


def test_cancelled_shell_shared_mode_leaves_batch_intact(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§C11 in shared mode: no per-call lock exists to outlive the thread,
    but the snapshot thread must still finish writing undisturbed and the
    batch must remain discardable/closable afterwards."""
    settings = _settings(tmp_path)
    assert settings.workspace.default_mode == "shared"
    executor = ToolExecutor(settings, roots=[repo], log_dir=tmp_path / "logs")
    executor.begin_turn("cancel-shared")
    recorder = executor.checkpoint_recorder()
    real = recorder.before_call
    finished: list[bool] = []

    def slow(*args, **kwargs):
        time.sleep(0.6)
        finished.append(True)
        return real(*args, **kwargs)

    monkeypatch.setattr(recorder, "before_call", slow)
    script = _write_script(tmp_path, "pass\n")

    async def scenario():
        executor.begin_batch()
        task = asyncio.create_task(
            executor.call_for_tool(
                "bash_execute",
                {"command": _python_command(script), "timeout": 30},
                capture=True,
            )
        )
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # The snapshot thread is still running; wait for it to finish.
        for _ in range(40):
            if finished:
                break
            await asyncio.sleep(0.05)
        assert finished, "snapshot thread never finished after cancellation"

    asyncio.run(scenario())
    # Batch is still coherent: discard works and a fresh batch opens.
    recorder.discard()
    executor.begin_batch()
    recorder.discard()


def test_git_capture_stays_off_the_event_loop(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """§C11: a mutating git action's pre-snapshot runs in a thread."""
    executor = _executor(repo, tmp_path)
    executor.begin_turn("git-loop")
    recorder = executor.checkpoint_recorder()
    real = recorder.before_git

    def slow(**kwargs):
        time.sleep(0.6)
        return real(**kwargs)

    monkeypatch.setattr(recorder, "before_git", slow)

    async def fake_native(tool, args):
        return ToolResult(success=True, output="ok")

    monkeypatch.setattr(executor, "_execute_native", fake_native)
    ticks = 0
    stop = asyncio.Event()

    async def scenario() -> ToolResult:
        nonlocal ticks

        async def ticker() -> None:
            nonlocal ticks
            while not stop.is_set():
                ticks += 1
                await asyncio.sleep(0.02)

        tick_task = asyncio.create_task(ticker())
        executor.begin_batch()
        result = await executor.execute(
            GitTool(),
            SimpleNamespace(
                arguments={"action": "add", "files": "README.md"},
                id="call_git",
            ),
        )
        await executor.end_batch()
        stop.set()
        await tick_task
        return result

    result = asyncio.run(scenario())

    assert result.success is True, result.error
    assert ticks >= 5

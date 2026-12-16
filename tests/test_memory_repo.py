"""Repository fact files: format, sync, presence, and checkpointed writes."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, add_worktree, run_git
from tests.fixtures.git_repo import init_repo as init_git
from unboundcode.config import CheckpointConfig, MemoryConfig, Settings, WorktreeConfig
from unboundcode.memstore import MemoryError, MemoryService, repo
from unboundcode.memstore.repo_sync import init_repo
from unboundcode.memstore.util import utcnow_iso
from unboundcode.recovery.checkpoints import CheckpointStore
from unboundcode.tools.execution import ToolExecutor

pytestmark = pytest.mark.skipif(GIT is None, reason="git is required")


@pytest.fixture(autouse=True)
def _trust_test_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("UNBOUNDCODE_TRUST_FOLDER", "1")


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(
        db_path=tmp_path / "memory_v3.db",
        storage="repo",
        allow_hard_delete=False,
    )


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return init_git(
        tmp_path / "project",
        files={"src/a.py": "VALUE = 1\n"},
    )


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(config, project_path=project, worktree_path=project)
    instance.init_repo()
    run_git(project, "add", "-A")
    run_git(project, "commit", "-q", "-m", "memory init")
    yield instance
    instance.close()


def _load(path: Path) -> repo.RepoFact:
    return repo.parse(path.read_bytes(), path=str(path))


def test_confirm_pending_writes_its_repo_file(service, project: Path) -> None:
    pending = service.save(
        "Approve this candidate into the repository.",
        status="pending",
        subject="approval",
        sources=["src/a.py"],
    )
    confirmed = asyncio.run(service.confirm_locked(pending.fact.uid))

    assert confirmed.origin == "repo"
    assert confirmed.status == "active"
    assert confirmed.repo_path
    assert (project / str(confirmed.repo_path)).is_file()
    row = service.store.fetchone(
        "SELECT status, superseded_by FROM memory WHERE id = ?",
        (pending.fact.id,),
    )
    assert row["status"] == "superseded"
    assert row["superseded_by"] == confirmed.id


def test_fact_file_round_trip(project: Path) -> None:
    fact = repo.RepoFact(
        uid="0192f0c4-7a1e-7c3b-9f10-2d6a8e4b1c55",
        type="convention",
        scope="project",
        subject="imports",
        predicate="absolute",
        content="Use absolute imports in this package",
        rationale="Relative imports break when run as a module",
        tags=["Python", "imports"],
        sources=["src/a.py"],
        links=[{"rel": "depends_on", "uid": "0192f0d1-3b8a-7f20-8c41-6e9d2a7b5f03"}],
        importance=4,
        confidence=0.9,
        created_by="user",
        created_at="2026-11-29T10:12:00Z",
        updated_at="2026-11-29T10:12:00Z",
        valid_from="2026-11-29T10:12:00Z",
    )
    data = repo.render_bytes(fact)
    assert b"\r" not in data
    parsed = repo.parse(data)

    assert parsed.uid == fact.uid
    assert parsed.content == fact.content
    assert parsed.rationale == fact.rationale
    assert parsed.tags == ["imports", "python"]
    assert parsed.sources == ["src/a.py"]
    assert parsed.links == fact.links
    assert parsed.version_hash == fact.version_hash


def test_file_scope_keeps_its_file_path(project: Path) -> None:
    fact = repo.RepoFact(
        uid="uid-file",
        type="gotcha",
        scope="file",
        file_path="src/a.py",
        subject="a.py",
        content="This module must stay importable without side effects",
        sources=["src/a.py"],
        created_at="2026-11-29T10:12:00Z",
        updated_at="2026-11-29T10:12:00Z",
        valid_from="2026-11-29T10:12:00Z",
    )
    rendered = repo.render(fact)
    parsed = repo.parse(rendered)
    assert parsed.file_path == "src/a.py"
    assert parsed.version_hash == fact.version_hash


def test_repo_format_rejects_unsafe_files() -> None:
    base = repo.RepoFact(
        uid="uid",
        type="fact",
        scope="project",
        subject="subject",
        content="content",
        sources=["src/a.py"],
    )
    with pytest.raises(MemoryError) as exc:
        repo.render(base.with_changes(scope="global"))
    assert exc.value.code == "REPO_FORMAT"

    with pytest.raises(MemoryError):
        repo.render(base.with_changes(sources=["C:/absolute/a.py"]))

    with pytest.raises(MemoryError):
        repo.render(base.with_changes(sources=["../escape.py"]))

    with pytest.raises(MemoryError):
        repo.render(base.with_changes(content="text\n## Rationale\nother"))


def test_init_creates_config_and_ignores_only_tmp_files(project: Path) -> None:
    result = init_repo(project)

    assert result["created"] is True
    assert (project / ".unboundcode/memory/config.toml").exists()
    assert (project / ".unboundcode/memory/facts").is_dir()
    assert not (project / ".unboundcode/memory/memory_v3.db").exists()
    text = (project / ".unboundcode/memory/config.toml").read_text(encoding="utf-8")
    assert "require_sources = true" in text
    assert git_ignored(project, ".unboundcode/memory/facts/x.md.tmp") is True


def git_ignored(root: Path, relative: str) -> bool:
    from unboundcode.memstore.repo_sync import git_ignored as ignored

    return relative in ignored(root, [relative])


def test_init_detects_and_fixes_a_directory_ignore_rule(project: Path) -> None:
    (project / ".gitignore").write_text(".unboundcode/\n", encoding="utf-8")
    run_git(project, "add", ".gitignore")
    run_git(project, "commit", "-q", "-m", "ignore state")

    with pytest.raises(MemoryError) as exc:
        init_repo(project)
    assert exc.value.code == "REPO_IGNORED"
    assert not (project / ".unboundcode/memory/config.toml").exists()

    result = init_repo(project, fix_ignore=True)
    assert result["gitignore_changed"] is True
    lines = (project / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".unboundcode/*" in lines
    assert "!.unboundcode/memory/" in lines
    assert not git_ignored(project, ".unboundcode/memory/config.toml")
    assert git_ignored(project, ".unboundcode/tasks/task.json")


def test_repo_save_writes_a_tracked_style_file_before_the_index(
    service: MemoryService, project: Path
) -> None:
    result = service.save(
        "Use absolute imports in this package",
        type="convention",
        subject="imports",
        predicate="absolute",
        sources=["src/a.py"],
        tags=["python"],
    )

    assert result.created is True
    assert result.fact.origin == "repo"
    path = project / result.fact.repo_path
    assert path.exists()
    text = path.read_text(encoding="utf-8")
    assert str(project) not in text
    assert "blob_hash" not in text
    assert "use_count" not in text
    assert "needs_review" not in text

    stored = service.get(result.fact.uid)
    assert stored.origin == "repo"
    assert stored.repo_path == f".unboundcode/memory/facts/{result.fact.uid}.md"
    assert service.search("absolute imports")


def test_repo_save_requires_sources_when_configured(
    service: MemoryService,
) -> None:
    with pytest.raises(MemoryError) as exc:
        service.save("A fact without a source")
    assert exc.value.code == "SOURCES_REQUIRED"


def test_global_save_never_creates_a_repo_file(
    service: MemoryService, project: Path
) -> None:
    result = service.save(
        "Prefer short commit subjects",
        type="preference",
        scope="global",
    )
    assert result.fact.origin == "user"
    assert list((project / ".unboundcode/memory/facts").glob("*.md")) == []


def test_uninitialized_repo_mode_refuses_to_write(
    config: MemoryConfig, project: Path
) -> None:
    service = MemoryService(config, project_path=project, worktree_path=project)
    try:
        with pytest.raises(MemoryError) as exc:
            service.save("A project fact", sources=["src/a.py"])
        assert exc.value.code == "REPO_NOT_INITIALIZED"
        assert service.stats()["total"] == 0
    finally:
        service.close()


def test_duplicate_save_rewrites_the_one_repo_file(
    service: MemoryService, project: Path
) -> None:
    first = service.save(
        "Use absolute imports in this package",
        subject="imports",
        tags=["python"],
        sources=["src/a.py"],
    )
    second = service.save(
        "Use absolute imports in this package",
        subject="imports",
        tags=["imports"],
        sources=["src/a.py"],
    )

    assert second.created is False and second.merged is True
    assert second.fact.uid == first.fact.uid
    files = list((project / ".unboundcode/memory/facts").glob("*.md"))
    assert len(files) == 1
    parsed = _load(files[0])
    assert parsed.tags == ["imports", "python"]
    assert service.stats()["total"] == 1


def test_supersession_updates_both_reviewable_files(
    service: MemoryService, project: Path
) -> None:
    old = service.save(
        "Use absolute imports in this package",
        type="convention",
        subject="imports",
        predicate="absolute",
        sources=["src/a.py"],
    )
    new = service.save(
        "Use relative imports in this package",
        type="convention",
        subject="imports",
        predicate="absolute",
        sources=["src/a.py"],
    )

    old_file = _load(project / old.fact.repo_path)
    new_file = _load(project / new.fact.repo_path)
    assert old_file.status == "superseded"
    assert old_file.valid_to is not None
    assert new_file.status == "active"
    assert service.get(old.fact.uid).status == "superseded"
    assert service.get(new.fact.uid).status == "active"


def test_sync_indexes_external_edit_as_a_new_version(
    service: MemoryService, project: Path
) -> None:
    result = service.save(
        "The first version of this fact",
        subject="versioning",
        sources=["src/a.py"],
    )
    path = project / result.fact.repo_path
    parsed = _load(path)
    path.write_bytes(
        repo.render_bytes(
            parsed.with_changes(
                content="The second version of this marker",
                updated_at=utcnow_iso(),
            )
        )
    )

    report = service.sync_repo()
    assert report["indexed"] == 1
    hits = service.search("marker")
    assert hits and hits[0].fact.content == "The second version of this marker"
    rows = service.store.fetchall(
        "SELECT COUNT(*) AS n FROM memory WHERE origin = 'repo' AND project_path = ?",
        (service.repo.project_path,),
    )
    assert rows[0]["n"] == 1


def test_absent_fact_archives_and_returns_by_uid(
    service: MemoryService, project: Path
) -> None:
    result = service.save(
        "A fact that will briefly disappear",
        subject="returning",
        sources=["src/a.py"],
    )
    path = project / result.fact.repo_path
    data = path.read_bytes()
    path.unlink()

    report = service.sync_repo()
    assert report["removed"] == 1
    assert report["archived"] == 1
    assert service.get(result.fact.uid).status == "archived"

    path.write_bytes(data)
    report = service.sync_repo()
    assert report["indexed"] == 1
    returned = service.get(result.fact.uid)
    assert returned.status == "active"
    assert returned.content == result.fact.content


def test_duplicate_uid_files_are_indexed_once_and_reported(
    service: MemoryService, project: Path
) -> None:
    result = service.save(
        "One uid in two files",
        subject="duplicate",
        sources=["src/a.py"],
    )
    original = project / result.fact.repo_path
    duplicate = original.with_name("zz-copy.md")
    duplicate.write_bytes(original.read_bytes())

    report = service.sync_repo()
    assert report["duplicates"] == [".unboundcode/memory/facts/zz-copy.md"]
    rows = service.store.fetchall(
        "SELECT COUNT(*) AS n FROM repo_file WHERE project_path = ? AND worktree_path = ?",
        (service.repo.project_path, service.repo.worktree_path),
    )
    assert rows[0]["n"] == 1
    from unboundcode.memstore.doctor import doctor

    report = doctor(service, repo=True)
    assert len(report["repo"]["duplicate_uids"]) == 1
    assert report["repo"]["duplicate_uids"][0]["uid"] == result.fact.uid


def test_doctor_reports_parse_errors(service: MemoryService, project: Path) -> None:
    (project / ".unboundcode/memory/facts/broken.md").write_text(
        "not a fact file\n", encoding="utf-8"
    )
    report = service.sync_repo()
    assert report["ok"] is False
    assert report["errors"][0]["code"] == "REPO_FORMAT"

    from unboundcode.memstore.doctor import doctor

    report = doctor(service, repo=True)
    assert report["ok"] is False
    assert report["repo"]["parse_errors"]


def test_worktree_fact_is_invisible_on_main_and_removal_archives_it(
    config: MemoryConfig, project: Path
) -> None:
    main = MemoryService(config, project_path=project, worktree_path=project)
    try:
        main.init_repo()
        run_git(project, "add", "-A")
        run_git(project, "commit", "-q", "-m", "memory init")
        worktree = add_worktree(project, project.parent / "wt-a", branch="wt-a")
        other = MemoryService(config, project_path=project, worktree_path=worktree)
        try:
            result = other.save(
                "Only the worktree sees this sprocket fact",
                subject="sprocket",
                sources=["src/a.py"],
            )
            assert other.search("sprocket")
            assert main.search("sprocket") == []

            main.repo.remove_worktree(worktree)
            assert other.search("sprocket") == []
            assert main.get(result.fact.uid).status == "archived"
        finally:
            other.close()
    finally:
        main.close()


def test_two_worktrees_recall_their_own_version_of_one_uid(
    config: MemoryConfig, project: Path
) -> None:
    main = MemoryService(config, project_path=project, worktree_path=project)
    try:
        main.init_repo()
        run_git(project, "add", "-A")
        run_git(project, "commit", "-q", "-m", "memory init")
        saved = main.save(
            "The original shared version",
            subject="shared",
            sources=["src/a.py"],
        )
        run_git(project, "add", "-A")
        run_git(project, "commit", "-q", "-m", "shared fact")
        one = add_worktree(project, project.parent / "wt-one", branch="wt-one")
        two = add_worktree(project, project.parent / "wt-two", branch="wt-two")
        # This test isolates checkout visibility, not semantic recall:
        # "alpha" and "beta" branch notes are otherwise near-duplicates to
        # the real embedder. FTS-only keeps the assertion about scope.
        scope_config = config.model_copy(update={"embedder": "none"})
        services = [
            MemoryService(scope_config, project_path=project, worktree_path=one),
            MemoryService(scope_config, project_path=project, worktree_path=two),
        ]
        try:
            for service, word in zip(services, ("alpha", "beta")):
                path = service.repo.root / saved.fact.repo_path
                parsed = _load(path)
                path.write_bytes(
                    repo.render_bytes(
                        parsed.with_changes(
                            content=f"The {word} branch version",
                            updated_at=utcnow_iso(),
                        )
                    )
                )
                service.sync_repo()

            assert services[0].search("alpha")
            assert services[0].search("beta") == []
            assert services[1].search("beta")
            assert services[1].search("alpha") == []
            ids = set()
            for service in services:
                row = service.store.fetchone(
                    "SELECT memory_id FROM repo_file WHERE project_path = ? AND worktree_path = ?",
                    (service.repo.project_path, service.repo.worktree_path),
                )
                ids.add(row["memory_id"])
            assert len(ids) == 2
        finally:
            for service in services:
                service.close()
    finally:
        main.close()


def test_write_memory_file_is_checkpointed_and_restorable(
    project: Path, tmp_path: Path
) -> None:
    settings = Settings(
        config_dir=tmp_path / "config",
        checkpoint=CheckpointConfig(
            dir=tmp_path / "checkpoints",
            mode="required",
            max_file_bytes=1024 * 1024,
        ),
        worktree=WorktreeConfig(lock_timeout_seconds=2),
    )
    executor = ToolExecutor(settings, roots=[project], log_dir=tmp_path / "logs")
    target = project / ".unboundcode/memory/facts/checkpointed.md"

    async def scenario():
        executor.begin_turn("memory-write")
        executor.begin_batch()
        result = await executor.write_memory_file(target, b"fact bytes\n")
        summary = await executor.end_batch()
        assert result["path"] == ".unboundcode/memory/facts/checkpointed.md"
        assert target.read_text(encoding="utf-8") == "fact bytes\n"
        assert summary is not None
        store = executor._checkpoint_store
        assert isinstance(store, CheckpointStore)
        manifest = store.load_manifest(summary.checkpoint_id)
        assert [entry.rel_path for entry in manifest.entries] == [
            ".unboundcode/memory/facts/checkpointed.md"
        ]
        assert manifest.entries[0].kind == "created"
        restore = await asyncio.to_thread(
            store.restore,
            [summary.checkpoint_id],
            worktree_path=project,
            force=True,
        )
        assert restore.success
        assert not target.exists()

    asyncio.run(scenario())

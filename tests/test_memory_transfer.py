"""Streaming transfer, repo export, and index rebuild tests."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from tests.fixtures.git_repo import GIT, run_git
from tests.fixtures.git_repo import init_repo as init_git
from unboundcode.config import MemoryConfig
from unboundcode.memstore import MemoryService
from unboundcode.memstore.migrate import (
    backup_database,
    import_stream,
    reindex_repo,
    to_repo,
    write_export,
)


@pytest.fixture
def config(tmp_path: Path) -> MemoryConfig:
    return MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid")


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


@pytest.fixture
def service(config: MemoryConfig, project: Path):
    instance = MemoryService(config, project_path=project, worktree_path=project)
    yield instance
    instance.close()


def test_backup_database_verifies_the_copy(service: MemoryService) -> None:
    service.save("A global fact.", scope="global", subject="backup")
    report = backup_database(service.db_path)
    assert report["created"] is True
    assert report["integrity"] == "ok"
    assert Path(report["path"]).stat().st_size > 0


def test_export_import_round_trip_is_streaming_and_idempotent(
    service: MemoryService, tmp_path: Path
) -> None:
    global_save = service.save("Prefer small commits.", scope="global", subject="process")
    project_save = service.save(
        "Keep the CLI thin.",
        scope="project",
        subject="architecture",
        storage="user",
        tags=["design"],
    )
    buffer = io.StringIO()
    summary = write_export(service, buffer)
    assert summary["facts"] == 2
    lines = buffer.getvalue().splitlines(keepends=True)
    header = json.loads(lines[0])
    assert header["record"] == "header"
    assert header["format"] == "unboundcode-memory"
    assert any(json.loads(line).get("record") == "fact" for line in lines[1:])

    imported_service = MemoryService(
        MemoryConfig(db_path=tmp_path / "imported.db", storage="hybrid"),
        project_path=service.project_path,
        worktree_path=service.project_path,
    )
    try:
        report = import_stream(imported_service, lines)
        assert report["imported"] == 2
        assert imported_service.get(global_save.fact.uid).content == "Prefer small commits"
        copied = imported_service.get(project_save.fact.uid)
        assert copied.scope == "project"
        assert copied.tags == ["design"]
        second = import_stream(imported_service, lines)
        assert second["imported"] == 0
        assert second["skipped"] == 2
    finally:
        imported_service.close()


def test_import_rejects_invalid_records(service: MemoryService) -> None:
    lines = [
        json.dumps(
            {
                "record": "header",
                "format": "unboundcode-memory",
                "version": 99,
            }
        ),
        "{not json",
        json.dumps({"record": "fact", "uid": "../escape", "type": "fact"}),
        json.dumps(
            {
                "record": "fact",
                "uid": "bad-type",
                "type": "unknown",
                "scope": "global",
                "content": "x",
            }
        ),
    ]
    report = import_stream(service, lines)
    assert report["imported"] == 0
    assert report["errors"]


def _git_service(tmp_path: Path) -> tuple[MemoryService, Path]:
    project = init_git(tmp_path / "project", files={"src/a.py": "VALUE = 1\n"})
    service = MemoryService(
        MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="repo"),
        project_path=project,
        worktree_path=project,
    )
    service.init_repo()
    run_git(project, "add", "-A")
    run_git(project, "commit", "-q", "-m", "memory init")
    return service, project


@pytest.mark.skipif(GIT is None, reason="git is required")
def test_to_repo_promotes_only_project_facts(tmp_path: Path) -> None:
    service, project = _git_service(tmp_path)
    try:
        project_save = service.save(
            "Use pnpm for installs.",
            scope="project",
            subject="tooling",
            storage="user",
        )
        global_save = service.save(
            "Keep responses short.", scope="global", subject="preference"
        )

        preview = to_repo(service, dry_run=True, backup=False)
        assert preview["candidates"] == 1
        assert preview["would_export"] == 1
        assert list((project / ".unboundcode/memory/facts").glob("*.md")) == []

        report = to_repo(service, backup=False)
        assert report["exported"] == 1
        row = service.store.fetchone(
            "SELECT * FROM memory WHERE uid = ?", (project_save.fact.uid,)
        )
        assert row is not None
        assert row["origin"] == "repo"
        assert row["repo_path"]
        presence = service.store.fetchone(
            "SELECT 1 FROM repo_file WHERE project_path = ? AND uid = ?",
            (service.project_path, project_save.fact.uid),
        )
        assert presence is not None
        assert not (
            project
            / ".unboundcode/memory/facts"
            / f"{global_save.fact.uid}.md"
        ).exists()
        text = (project / row["repo_path"]).read_text(encoding="utf-8")
        assert "Use pnpm for installs" in text
        assert str(project) not in text

        again = to_repo(service, backup=False)
        assert again["exported"] == 0
    finally:
        service.close()


@pytest.mark.skipif(GIT is None, reason="git is required")
def test_reindex_rebuilds_repo_rows_from_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNBOUNDCODE_TRUST_FOLDER", "1")
    service, _project = _git_service(tmp_path)
    try:
        saved = service.save(
            "Use pnpm for installs.",
            scope="project",
            subject="tooling",
            storage="user",
        )
        exported = to_repo(service, backup=False)
        assert exported["exported"] == 1

        report = reindex_repo(service, backup=False)
        assert report["ok"] is True, report["errors"]
        assert report["deleted"] >= 1
        assert report["indexed"] >= 1
        rebuilt = service.store.fetchone(
            "SELECT * FROM memory WHERE uid = ?", (saved.fact.uid,)
        )
        assert rebuilt is not None
        assert rebuilt["origin"] == "repo"
        assert rebuilt["status"] == "active"
        assert service.store.fetchone(
            "SELECT 1 FROM repo_file WHERE uid = ?", (saved.fact.uid,)
        )
        hits = service.search("pnpm")
        assert any(hit.fact.uid == saved.fact.uid for hit in hits)
    finally:
        service.close()

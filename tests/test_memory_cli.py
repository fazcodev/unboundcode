"""CLI parity checks for the dashboard memory commands."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from unboundcode.cli import app
from unboundcode.config import MemoryConfig, Settings
from unboundcode.memstore import MemoryService


@pytest.fixture
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    (project / "src" / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    config = MemoryConfig(db_path=tmp_path / "memory_v3.db", storage="hybrid")
    monkeypatch.setattr("unboundcode.config._settings", Settings(memory=config))
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.config_path",
        lambda: tmp_path / "config.yaml",
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.provider_ready", lambda provider: False
    )
    monkeypatch.chdir(project)
    service = MemoryService(config, project_path=project, worktree_path=project)
    saved = service.save("Use the CLI for memory status.", subject="cli")
    service.save(
        "Keep src/a.py importable.",
        scope="file",
        file_path="src/a.py",
        sources=["src/a.py"],
        subject="a.py",
    )
    service.close()
    return {
        "runner": CliRunner(),
        "uid": saved.fact.uid,
        "project": project,
        "config": config,
        "tmp_path": tmp_path,
    }


def invoke(cli, *args: str):
    return cli["runner"].invoke(app, ["memory", *args])


def test_status_and_facts_json(cli) -> None:
    status = invoke(cli, "status", "--json")
    assert status.exit_code == 0, status.output
    payload = json.loads(status.stdout)
    assert payload["project_counts"]["total"] == 2
    assert payload["extraction"]["mode"] in ("local", "off", "hosted")

    facts = invoke(cli, "facts", "--json")
    assert facts.exit_code == 0, facts.output
    rows = json.loads(facts.stdout)
    assert {row["subject"] for row in rows} >= {"cli", "a.py"}


def test_json_errors_have_a_stable_shape(cli) -> None:
    missing = invoke(cli, "show", "does-not-exist", "--json")
    assert missing.exit_code == 1
    payload = json.loads(missing.stdout)
    assert set(payload) == {"error", "code"}
    assert payload["code"] == "NOT_FOUND"


def test_show_confirm_forget_and_extraction(cli) -> None:
    shown = invoke(cli, "show", cli["uid"], "--json")
    assert shown.exit_code == 0, shown.output
    assert json.loads(shown.stdout)["uid"] == cli["uid"]

    confirmed = invoke(cli, "confirm", cli["uid"], "--json")
    assert confirmed.exit_code == 0, confirmed.output
    assert json.loads(confirmed.stdout)["status"] == "active"

    forgotten = invoke(cli, "forget", cli["uid"], "--json")
    assert forgotten.exit_code == 0, forgotten.output
    assert json.loads(forgotten.stdout)["status"] == "archived"

    local = invoke(cli, "extraction", "local", "--json")
    assert local.exit_code == 0, local.output
    assert json.loads(local.stdout)["mode"] == "local"

    config = cli["tmp_path"] / "config.yaml"
    assert "extraction: local" in config.read_text(encoding="utf-8")


def test_hosted_reuses_the_configured_model(cli, monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.provider_ready", lambda provider: True
    )
    monkeypatch.setattr(
        "unboundcode.memstore.extraction.known_models", lambda provider: {"pro"}
    )
    first = invoke(cli, "extraction", "hosted", "--model", "gemini/pro", "--yes", "--json")
    assert first.exit_code == 0, first.output
    assert json.loads(first.stdout)["mode"] == "hosted"

    reused = invoke(cli, "extraction", "hosted", "--yes", "--json")
    assert reused.exit_code == 0, reused.output
    payload = json.loads(reused.stdout)
    assert payload["mode"] == "hosted"
    assert payload["model"] == "gemini/pro"


def test_import_missing_file_is_json_with_exit_one(cli, tmp_path) -> None:
    result = invoke(cli, "import", str(tmp_path / "missing.jsonl"), "--json")
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert set(payload) == {"error", "code"}
    assert payload["code"] == "INTERNAL_ERROR"


def test_hosted_refusal_is_json_with_exit_one(cli) -> None:
    result = invoke(
        cli, "extraction", "hosted", "--model", "gemini/pro", "--yes", "--json"
    )
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert set(payload) == {"error", "code"}
    assert payload["code"] in {"HOSTED_UNAVAILABLE", "INVALID_MODEL"}


def test_hosted_without_yes_is_refused_non_interactively(cli) -> None:
    result = invoke(cli, "extraction", "hosted", "--model", "gemini/pro")
    assert result.exit_code == 1
    assert not (cli["tmp_path"] / "config.yaml").exists() or (
        "light-model" not in (cli["tmp_path"] / "config.yaml").read_text()
    )


def test_session_forget_archives_and_hard_deletes(cli, monkeypatch) -> None:
    from unboundcode.cli_memory import handle_forget_command

    assert asyncio.run(handle_forget_command("hello")) is False
    assert asyncio.run(handle_forget_command("/forget")) is True

    assert asyncio.run(handle_forget_command(f"/forget {cli['uid']}")) is True
    archived = json.loads(invoke(cli, "show", cli["uid"], "--json").stdout)
    assert archived["status"] == "archived"

    service = MemoryService(
        cli["config"], project_path=cli["project"], worktree_path=cli["project"]
    )
    try:
        shared = service.save("A shared preference.", scope="global")
    finally:
        service.close()

    cli["config"].allow_hard_delete = True
    monkeypatch.setattr("unboundcode.cli_memory.Confirm.ask", lambda *a, **k: True)

    refused = asyncio.run(
        handle_forget_command(f"/forget {shared.fact.uid} --hard")
    )
    assert refused is True
    assert invoke(cli, "show", shared.fact.uid, "--json").exit_code == 0

    deleted = asyncio.run(
        handle_forget_command(f"/forget {shared.fact.uid} --hard --global")
    )
    assert deleted is True
    missing = invoke(cli, "show", shared.fact.uid, "--json")
    assert missing.exit_code == 1
    assert json.loads(missing.stdout)["code"] == "NOT_FOUND"


def test_hard_delete_requires_config_and_confirmation(cli) -> None:
    refused = invoke(cli, "forget", cli["uid"], "--hard", "--yes", "--json")
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["code"] == "MEMORY_DELETE_FORBIDDEN"

    cli["config"].allow_hard_delete = True
    unconfirmed = invoke(cli, "forget", cli["uid"], "--hard", "--json")
    assert unconfirmed.exit_code == 1
    assert json.loads(unconfirmed.stdout)["code"] == "CONFIRMATION_REQUIRED"

    assert invoke(cli, "show", cli["uid"], "--json").exit_code == 0


def test_hard_delete_removes_a_project_fact(cli) -> None:
    cli["config"].allow_hard_delete = True
    deleted = invoke(cli, "forget", cli["uid"], "--hard", "--yes", "--json")
    assert deleted.exit_code == 0, deleted.output
    assert json.loads(deleted.stdout)["deleted"] is True

    missing = invoke(cli, "show", cli["uid"], "--json")
    assert missing.exit_code == 1
    assert json.loads(missing.stdout)["code"] == "NOT_FOUND"


def test_hard_delete_needs_global_flag_for_a_global_fact(cli) -> None:
    cli["config"].allow_hard_delete = True
    service = MemoryService(
        cli["config"], project_path=cli["project"], worktree_path=cli["project"]
    )
    try:
        saved = service.save("A global preference.", scope="global")
    finally:
        service.close()

    refused = invoke(cli, "forget", saved.fact.uid, "--hard", "--yes", "--json")
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["code"] == "NOT_FOUND"

    deleted = invoke(
        cli, "forget", saved.fact.uid, "--hard", "--global", "--yes", "--json"
    )
    assert deleted.exit_code == 0, deleted.output
    assert json.loads(deleted.stdout)["deleted"] is True


def test_export_and_import_accept_positional_file_and_yes(cli) -> None:
    target = cli["tmp_path"] / "export.jsonl"
    exported = invoke(cli, "export", str(target), "--yes")
    assert exported.exit_code == 0, exported.output
    assert target.is_file()
    exported_text = target.read_text(encoding="utf-8")
    assert '"record":"header"' in exported_text
    assert '"record":"fact"' in exported_text

    imported = invoke(cli, "import", str(target), "--yes", "--json")
    assert imported.exit_code == 0, imported.output
    payload = json.loads(imported.stdout)
    assert payload["dry_run"] is False


def test_import_without_yes_is_refused_before_writing(cli) -> None:
    target = cli["tmp_path"] / "import.jsonl"
    target.write_text("", encoding="utf-8")
    refused = invoke(cli, "import", str(target), "--apply", "--json")
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["code"] == "CONFIRMATION_REQUIRED"


def test_hard_delete_refuses_another_projects_fact(cli) -> None:
    cli["config"].allow_hard_delete = True
    other = cli["tmp_path"] / "other"
    other.mkdir()
    service = MemoryService(cli["config"], project_path=other, worktree_path=other)
    try:
        saved = service.save("Another project's fact.")
    finally:
        service.close()

    refused = invoke(
        cli,
        "forget",
        saved.fact.uid,
        "--hard",
        "--global",
        "--yes",
        "--json",
    )
    assert refused.exit_code == 1
    assert json.loads(refused.stdout)["code"] == "NOT_FOUND"

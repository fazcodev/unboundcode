"""Per-project path rules: config shape, policy merge, slash commands."""

from pathlib import Path

import pytest
from rich.console import Console

from unboundcode.auth.policy import SandboxPolicy
from unboundcode.cli_paths import handle_paths_command, is_paths_command
from unboundcode.config import (
    ProjectPathsConfig,
    Settings,
    WhitelistConfig,
    project_key,
    save_config,
)


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    s = Settings(config_dir=str(tmp_path))
    s.whitelist.paths = ["C:/global-root"]
    s.security.denied_paths = ["**/global-secret/**"]
    key = project_key(tmp_path)
    s.whitelist.projects[key] = ProjectPathsConfig(
        paths=["C:/project-root"], denied_paths=["**/project-secret/**"]
    )
    save_config(s, tmp_path / "config.yaml")  # never the real user config
    return s


def test_project_key_canonicalizes(tmp_path: Path) -> None:
    a = project_key(tmp_path)
    b = project_key(str(tmp_path) + "/")
    c = project_key(tmp_path / ".")
    assert a == b == c
    assert "\\" not in a


def test_policy_merges_global_and_project(settings: Settings, tmp_path: Path) -> None:
    policy = SandboxPolicy.from_settings(settings, project_path=tmp_path)
    assert "C:/global-root" in policy.allowed_paths
    assert "C:/project-root" in policy.allowed_paths
    assert "**/global-secret/**" in policy.denied_paths
    assert "**/project-secret/**" in policy.denied_paths


def test_policy_project_rules_do_not_leak(settings: Settings, tmp_path: Path) -> None:
    other = tmp_path / "elsewhere"
    other.mkdir()
    policy = SandboxPolicy.from_settings(settings, project_path=other)
    assert "C:/global-root" in policy.allowed_paths
    assert "C:/project-root" not in policy.allowed_paths
    assert "**/project-secret/**" not in policy.denied_paths


def test_policy_no_project_path_uses_global_only(settings: Settings) -> None:
    policy = SandboxPolicy.from_settings(settings)
    assert policy.allowed_paths == ["C:/global-root"]


def test_config_round_trip_preserves_projects(
    settings: Settings, tmp_path: Path
) -> None:
    import yaml

    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    key = project_key(tmp_path)
    assert data["whitelist"]["paths"] == ["C:/global-root"]
    assert data["whitelist"]["projects"][key]["paths"] == ["C:/project-root"]
    assert data["whitelist"]["projects"][key]["denied_paths"] == [
        "**/project-secret/**"
    ]
    # And it loads back into Settings cleanly.
    reloaded = Settings(**data)
    assert reloaded.whitelist.projects[key].paths == ["C:/project-root"]


class _FakePolicy:
    def __init__(self) -> None:
        self.allowed_paths: list[str] = []
        self.denied_paths: list[str] = []


class _FakeEngine:
    def __init__(self) -> None:
        self.policy = _FakePolicy()


class _FakeAgent:
    def __init__(self, project: Path) -> None:
        self.project_path = project
        self.policy_engine = _FakeEngine()


def test_is_paths_command() -> None:
    assert is_paths_command("/allow C:/x")
    assert is_paths_command("/deny **/*.pem")
    assert is_paths_command("/paths")
    assert not is_paths_command("/allowance")
    assert not is_paths_command("hello")


def _isolate_save(
    monkeypatch: pytest.MonkeyPatch, settings: Settings, tmp_path: Path
) -> None:
    """Point the handler's save at the tmp config, never the real one."""
    import unboundcode.cli_paths as cli_paths

    monkeypatch.setattr(cli_paths, "get_settings", lambda: settings)
    monkeypatch.setattr(
        cli_paths,
        "save_config",
        lambda s: save_config(s, tmp_path / "config.yaml"),
    )


def test_slash_allow_project_scope_persists_and_applies(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_save(monkeypatch, settings, tmp_path)
    agent = _FakeAgent(tmp_path)
    console = Console(record=True, width=120)

    target_dir = tmp_path / "shared"
    target_dir.mkdir()
    assert handle_paths_command(f"/allow {target_dir}", agent, console) is True

    key = project_key(tmp_path)
    resolved = str(target_dir.resolve())
    assert resolved in settings.whitelist.projects[key].paths
    # Applied live to the loop's cached policy object.
    assert resolved in agent.policy_engine.policy.allowed_paths
    # Persisted to disk.
    import yaml

    data = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))
    assert resolved in data["whitelist"]["projects"][key]["paths"]


def test_slash_deny_global_and_unallow(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_save(monkeypatch, settings, tmp_path)
    agent = _FakeAgent(tmp_path)
    console = Console(record=True, width=120)

    assert handle_paths_command("/deny **/keys/** --global", agent, console)
    assert "**/keys/**" in settings.security.denied_paths
    assert "**/keys/**" in agent.policy_engine.policy.denied_paths

    assert handle_paths_command("/unallow C:/global-root --global", agent, console)
    assert "C:/global-root" not in settings.whitelist.paths


def test_slash_missing_value_shows_usage(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolate_save(monkeypatch, settings, tmp_path)
    agent = _FakeAgent(tmp_path)
    console = Console(record=True, width=120)
    assert handle_paths_command("/allow", agent, console)
    assert "Usage" in console.export_text()

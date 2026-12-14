"""Configurable tool output limits: config, executor wiring, and CLI.

Covers ``tools.max_result_bytes`` (per-result cap, default 512 KiB),
``tools.max_turn_output_bytes`` (per-turn budget, default 5 MiB), and
``tools.max_turn_output_bytes_hard`` (per-turn hard maximum, default 10 MiB),
settable from outside a session via ``unboundcode config --set-...`` or the
``UNBOUNDCODE_TOOLS__*`` environment variables.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from unboundcode.cli import _parse_byte_size, app
from unboundcode.config import Settings, ToolsConfig
from unboundcode.tools import limits
from unboundcode.tools.execution import ToolExecutor

KiB = 1024
MiB = 1024 * 1024


# ── resolve_limits ──────────────────────────────────────────────────────────


def test_resolve_limits_defaults_are_consistent():
    result, turn, hard = limits.resolve_limits(256 * KiB, 512 * KiB, 1 * MiB)
    assert (result, turn, hard) == (256 * KiB, 512 * KiB, 1 * MiB)


def test_resolve_limits_clamps_hard_to_ceiling():
    _, _, hard = limits.resolve_limits(1, 1, 100 * MiB)
    assert hard == limits.MAX_TURN_OUTPUT_BYTES_CEILING


def test_resolve_limits_enforces_result_le_turn_le_hard():
    result, turn, hard = limits.resolve_limits(10 * MiB, 5 * MiB, 2 * MiB)
    assert result <= turn <= hard
    assert hard == 2 * MiB


def test_resolve_limits_floors_at_one():
    assert limits.resolve_limits(0, 0, 0) == (1, 1, 1)
    assert limits.resolve_limits(-5, -5, -5) == (1, 1, 1)


def test_tools_config_defaults():
    cfg = ToolsConfig()
    assert cfg.max_result_bytes == 512 * KiB
    assert cfg.max_turn_output_bytes == 5 * MiB
    assert cfg.max_turn_output_bytes_hard == 10 * MiB


# ── TurnBudget hard_max ─────────────────────────────────────────────────────


def test_turn_budget_defaults():
    budget = limits.TurnBudget()
    assert budget.hard_max == 10 * MiB
    assert budget.limit == 5 * MiB


def test_turn_budget_limit_never_exceeds_hard_max():
    budget = limits.TurnBudget(limit=4 * MiB, hard_max=2 * MiB)
    assert budget.limit == 2 * MiB


def test_turn_budget_hard_max_clamped_to_ceiling():
    budget = limits.TurnBudget(limit=1, hard_max=100 * MiB)
    assert budget.hard_max == limits.MAX_TURN_OUTPUT_BYTES_CEILING


# ── Executor wiring ─────────────────────────────────────────────────────────


def test_executor_uses_configured_limits(tmp_path: Path):
    settings = Settings(
        tools=ToolsConfig(
            max_result_bytes=64 * KiB,
            max_turn_output_bytes=128 * KiB,
            max_turn_output_bytes_hard=256 * KiB,
        )
    )
    executor = ToolExecutor(settings=settings, roots=[tmp_path])
    assert executor.result_cap == 64 * KiB
    assert executor.budget.limit == 128 * KiB
    assert executor.budget.hard_max == 256 * KiB


def test_executor_clamps_inconsistent_config(tmp_path: Path):
    settings = Settings(
        tools=ToolsConfig(
            max_result_bytes=4 * MiB,
            max_turn_output_bytes=2 * MiB,
            max_turn_output_bytes_hard=1 * MiB,
        )
    )
    executor = ToolExecutor(settings=settings, roots=[tmp_path])
    assert executor.result_cap == 1 * MiB
    assert executor.budget.limit == 1 * MiB
    assert executor.budget.hard_max == 1 * MiB


# ── Byte-size parsing ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1048576", 1048576),
        ("512KB", 512 * KiB),
        ("512kb", 512 * KiB),
        ("2MB", 2 * MiB),
        ("1.5MiB", int(1.5 * MiB)),
        ("256K", 256 * KiB),
        ("100B", 100),
        (" 1 MB ", 1 * MiB),
    ],
)
def test_parse_byte_size(value: str, expected: int):
    assert _parse_byte_size(value) == expected


@pytest.mark.parametrize("value", ["", "abc", "12XB", "-5MB", "MB"])
def test_parse_byte_size_rejects_garbage(value: str):
    with pytest.raises(Exception):
        _parse_byte_size(value)


# ── CLI ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "config.yaml"
    settings = Settings()
    monkeypatch.setattr("unboundcode.config._settings", settings)
    monkeypatch.setattr(
        "unboundcode.config.get_config_path", lambda: config_path
    )
    return {"runner": CliRunner(), "settings": settings, "path": config_path}


def invoke(cli_env, *args: str):
    return cli_env["runner"].invoke(app, ["config", *args])


def test_cli_show_limits_defaults(cli_env):
    result = invoke(cli_env, "--show-limits")
    assert result.exit_code == 0, result.output
    assert "524288" in result.output
    assert "5242880" in result.output
    assert "10485760" in result.output


def test_cli_set_result_cap_persists(cli_env):
    result = invoke(cli_env, "--set-max-result-bytes", "128KB")
    assert result.exit_code == 0, result.output
    assert cli_env["settings"].tools.max_result_bytes == 128 * KiB
    saved = yaml.safe_load(cli_env["path"].read_text(encoding="utf-8"))
    assert saved["tools"]["max_result_bytes"] == 128 * KiB


def test_cli_set_all_limits(cli_env):
    result = invoke(
        cli_env,
        "--set-max-turn-hard-bytes", "2MB",
        "--set-max-turn-output-bytes", "1MB",
        "--set-max-result-bytes", "512KB",
    )
    assert result.exit_code == 0, result.output
    tools = cli_env["settings"].tools
    assert tools.max_turn_output_bytes_hard == 2 * MiB
    assert tools.max_turn_output_bytes == 1 * MiB
    assert tools.max_result_bytes == 512 * KiB


def test_cli_rejects_turn_above_hard(cli_env):
    result = invoke(cli_env, "--set-max-turn-output-bytes", "11MB")
    assert result.exit_code != 0
    assert "hard maximum" in result.output
    # Nothing persisted.
    assert cli_env["settings"].tools.max_turn_output_bytes == 5 * MiB


def test_cli_rejects_result_above_turn(cli_env):
    result = invoke(cli_env, "--set-max-result-bytes", "8MB")
    assert result.exit_code != 0
    assert "Per-result cap" in result.output


def test_cli_rejects_hard_above_ceiling(cli_env):
    result = invoke(cli_env, "--set-max-turn-hard-bytes", "65MB")
    assert result.exit_code != 0
    assert "ceiling" in result.output


def test_cli_raises_hard_limit_above_the_old_ten_mib_cap(cli_env):
    result = invoke(cli_env, "--set-max-turn-hard-bytes", "32MB")
    assert result.exit_code == 0, result.output
    assert cli_env["settings"].tools.max_turn_output_bytes_hard == 32 * MiB


def test_env_vars_set_limits_from_outside_the_cli(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("UNBOUNDCODE_TOOLS__MAX_RESULT_BYTES", str(1 * MiB))
    monkeypatch.setenv("UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES", str(8 * MiB))
    monkeypatch.setenv(
        "UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES_HARD", str(16 * MiB)
    )
    cfg = Settings()
    assert cfg.tools.max_result_bytes == 1 * MiB
    assert cfg.tools.max_turn_output_bytes == 8 * MiB
    assert cfg.tools.max_turn_output_bytes_hard == 16 * MiB
    assert limits.resolve_limits(
        cfg.tools.max_result_bytes,
        cfg.tools.max_turn_output_bytes,
        cfg.tools.max_turn_output_bytes_hard,
    ) == (1 * MiB, 8 * MiB, 16 * MiB)


def test_env_var_hard_limit_still_clamped_to_ceiling(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(
        "UNBOUNDCODE_TOOLS__MAX_TURN_OUTPUT_BYTES_HARD", str(1024 * MiB)
    )
    budget = limits.TurnBudget(
        limit=1, hard_max=Settings().tools.max_turn_output_bytes_hard
    )
    assert budget.hard_max == limits.MAX_TURN_OUTPUT_BYTES_CEILING


def test_cli_rejects_malformed_size(cli_env):
    result = invoke(cli_env, "--set-max-result-bytes", "lots")
    assert result.exit_code != 0

"""Shared fixtures for the tool runtime tests."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from unboundcode.config import get_settings
from unboundcode.tools.execution import ToolExecutor, executor_scope


@pytest.fixture(autouse=True)
def _reset_decision_rerank_pauses():
    """Plan 6.4 pauses are process-wide, keyed by provider; each test starts with none."""

    from unboundcode.memstore import rerank

    rerank._PAUSES.clear()
    yield
    rerank._PAUSES.clear()


def simulate_process_crash(store) -> None:
    """Make this process's journals look like a dead process's journals.

    Recovery skips a journal whose owner is alive and runs once per process
    for each store root, so an in-process "crash" test must drop the owner and
    clear the once-per-process marker before expecting recovery.
    """
    from unboundcode.recovery import journal as journal_module

    journal_module.reset_recovery_cache()
    for path in store.journal_dir.glob("*.jsonl"):
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not lines:
            continue
        try:
            header = json.loads(lines[0])
        except ValueError:
            continue
        if not isinstance(header, dict) or "owner" not in header:
            continue
        header.pop("owner", None)
        lines[0] = json.dumps(header, separators=(",", ":"))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for path in store.journal_dir.glob("*.json"):
        data = journal_module.read_json(path)
        if not data or "owner" not in data:
            continue
        data.pop("owner", None)
        journal_module.write_json_atomic(path, data)


@pytest.fixture
def tool_repo(tmp_path: Path) -> Path:
    """A disposable copy of the parity fixture repository."""
    source = Path(__file__).parent / "fixtures" / "tools" / "repo"
    destination = tmp_path / "repo"
    shutil.copytree(source, destination)
    return destination


@pytest.fixture
def executor_for():
    """Install a ToolExecutor scoped to a root for the duration of a test."""
    contexts = []

    def _make(root: str | Path) -> ToolExecutor:
        executor = ToolExecutor(
            get_settings(),
            roots=[root],
            log_dir=Path(root).parent / "logs",
        )
        manager = executor_scope(executor)
        manager.__enter__()
        contexts.append(manager)
        return executor

    yield _make

    for manager in reversed(contexts):
        manager.__exit__(None, None, None)


@pytest.fixture
def backend():
    """The tool runtime is Python-only."""
    return "python"

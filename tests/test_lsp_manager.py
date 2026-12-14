"""Debounce, diagnostic cap, timeout, and missing-server behavior."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from unboundcode.lsp.client import LspError
from unboundcode.lsp.manager import (
    LspManager,
    detect_languages,
    format_note,
    normalize_diagnostics,
)


class FakeClient:
    instances: list["FakeClient"] = []

    def __init__(self, command, root, *, timeout=1.5) -> None:
        self.command = command
        self.root = root
        self.timeout = timeout
        self.changes = 0
        self.diagnostics: list[dict] = []
        self.delay = 0.0
        self.running = True
        FakeClient.instances.append(self)

    async def start(self) -> None:
        self.running = True

    async def collect(self, path, text, *, language_id="") -> list[dict]:
        self.changes += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return list(self.diagnostics)

    async def shutdown(self) -> None:
        self.running = False


@pytest.fixture(autouse=True)
def clear_fakes():
    FakeClient.instances.clear()


def _file(tmp_path: Path, name: str = "a.py") -> Path:
    path = tmp_path / name
    path.write_text("VALUE = 1\n", encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_debounce_coalesces_ten_edits(tmp_path: Path) -> None:
    path = _file(tmp_path)
    manager = LspManager(
        client_factory=FakeClient,
        command_resolver=lambda language: ["fake-lsp"],
        debounce=0.05,
        timeout=0.2,
    )
    for _ in range(10):
        manager.notify_changed(path, tmp_path)
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.3)
    assert len(FakeClient.instances) == 1
    assert FakeClient.instances[0].changes == 1
    await manager.shutdown()


def test_detect_languages_skips_vendor_directories(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    vendor = tmp_path / "node_modules"
    vendor.mkdir()
    (vendor / "b.ts").write_text("const x = 1\n", encoding="utf-8")
    assert detect_languages(tmp_path) == ["python"]


@pytest.mark.asyncio
async def test_warm_starts_servers_for_project_languages(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "b.go").write_text("package main\n", encoding="utf-8")
    manager = LspManager(
        client_factory=FakeClient,
        command_resolver=lambda language: ["fake-lsp"],
        timeout=0.2,
    )
    warmed = await manager.warm(tmp_path)
    assert warmed == ["python", "go"]
    assert len(FakeClient.instances) == 2
    assert {client.root for client in FakeClient.instances} == {
        str(tmp_path.resolve())
    }
    await manager.shutdown()


def test_diagnostics_cap_and_hints(tmp_path: Path) -> None:
    path = _file(tmp_path)
    diagnostics = [
        {
            "range": {"start": {"line": i, "character": 0}, "end": {"line": i, "character": 1}},
            "severity": 1,
            "code": f"E{i}",
            "message": f"error {i}",
        }
        for i in range(100)
    ]
    diagnostics.append(
        {
            "range": {"start": {"line": 0, "character": 0}, "end": {"line": 0, "character": 1}},
            "severity": 4,
            "code": "HINT",
            "message": "hint",
        }
    )
    kept = normalize_diagnostics(diagnostics, max_diagnostics=50)
    assert len(kept) == 50
    assert all(item["severity"] != 4 for item in kept)
    note = format_note(path, kept)
    assert note is not None
    assert "50 errors" in note


@pytest.mark.asyncio
async def test_timeout_returns_no_note(tmp_path: Path) -> None:
    path = _file(tmp_path)

    manager = LspManager(
        client_factory=FakeClient,
        command_resolver=lambda language: ["fake-lsp"],
        debounce=0.01,
        timeout=0.05,
    )

    def slow_client(command, root, *, timeout=1.5):
        client = FakeClient(command, root, timeout=timeout)
        client.delay = 2.0
        return client

    manager.client_factory = slow_client
    started = asyncio.get_running_loop().time()
    note = await manager.check_now(path, tmp_path)
    elapsed = asyncio.get_running_loop().time() - started
    assert note is None
    assert elapsed < 1.0
    assert manager.drain_notes() == []
    await manager.shutdown()


@pytest.mark.asyncio
async def test_missing_server_is_silent(tmp_path: Path) -> None:
    path = _file(tmp_path)
    manager = LspManager(
        client_factory=FakeClient,
        command_resolver=lambda language: None,
        debounce=0.01,
        timeout=0.1,
    )
    assert await manager.check_now(path, tmp_path) is None
    assert FakeClient.instances == []
    await manager.shutdown()


@pytest.mark.asyncio
async def test_crash_disables_language_after_three_restarts(tmp_path: Path) -> None:
    path = _file(tmp_path)

    class CrashingClient(FakeClient):
        async def collect(self, path, text, *, language_id=""):
            raise LspError("server crashed")

    manager = LspManager(
        client_factory=CrashingClient,
        command_resolver=lambda language: ["fake-lsp"],
        debounce=0.01,
        timeout=0.05,
    )
    for _ in range(4):
        assert await manager.check_now(path, tmp_path) is None
    assert (str(tmp_path.resolve()), "python") in manager._disabled
    await manager.shutdown()


@pytest.mark.asyncio
async def test_one_server_per_worktree(tmp_path: Path) -> None:
    first_dir = tmp_path / "one"
    first_dir.mkdir()
    first = first_dir / "a.py"
    first.write_text("VALUE = 1\n", encoding="utf-8")

    second_dir = tmp_path / "two"
    second_dir.mkdir()
    second = second_dir / "a.py"
    second.write_text("VALUE = 2\n", encoding="utf-8")

    manager = LspManager(
        client_factory=FakeClient,
        command_resolver=lambda language: ["fake-lsp"],
        debounce=0.01,
        timeout=0.2,
    )
    await manager.check_now(first, tmp_path / "one")
    await manager.check_now(second, second_dir)
    assert len(FakeClient.instances) == 2
    assert {client.root for client in FakeClient.instances} == {
        str((tmp_path / "one").resolve()),
        str(second_dir.resolve()),
    }
    await manager.shutdown()

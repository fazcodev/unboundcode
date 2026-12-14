"""Paging for tools whose output can exceed one result.

Every output-producing tool must let the model continue where a truncated
result stopped (offset/cursor/start_line) instead of returning the same
prefix on every repeat call.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from unboundcode.tools import limits
from unboundcode.tools.git import GitTool
from unboundcode.tools.memory import MemorySearchTool
from unboundcode.tools.pyops import process_logs
from unboundcode.tools.web import WebFetchTool


# ── web_fetch ────────────────────────────────────────────────────────────────


def test_web_fetch_pages_with_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    import unboundcode.tools.web as web_module

    body = b"x" * 250

    async def fake_resolve(hostname: str, port: int) -> str:
        return "93.184.216.34"  # example.com's public address

    async def fake_get(pinned_ip: str, hostname: str, port: int, url: str):
        return 200, {"content-type": "text/plain"}, body

    monkeypatch.setattr(web_module, "_resolve_validated", fake_resolve)
    monkeypatch.setattr(web_module, "_pinned_get", fake_get)
    tool = WebFetchTool()

    first = asyncio.run(tool.execute("https://example.test", max_length=100))
    assert first.success
    assert first.output.startswith("x" * 100)
    assert "call again with offset=100" in first.output
    assert first.metadata["next_offset"] == 100
    assert first.metadata["truncated"] is True

    second = asyncio.run(
        tool.execute("https://example.test", max_length=100, offset=100)
    )
    assert second.output.startswith("x" * 100)
    assert "call again with offset=200" in second.output

    third = asyncio.run(
        tool.execute("https://example.test", max_length=100, offset=200)
    )
    assert third.output == "x" * 50
    assert third.metadata["truncated"] is False


# ── git ──────────────────────────────────────────────────────────────────────


def test_git_result_pages_lines() -> None:
    out = "\n".join(f"line {i}" for i in range(10))
    first = GitTool._result(0, out, "", "git log", offset=0, max_lines=4)
    assert first.success
    assert "line 0" in first.output and "line 3" in first.output
    assert "line 4" not in first.output
    assert "call again with offset=4" in first.output
    assert first.metadata["next_offset"] == 4
    assert first.metadata["total_lines"] == 10

    second = GitTool._result(0, out, "", "git log", offset=4, max_lines=4)
    assert "line 4" in second.output and "line 7" in second.output
    assert "call again with offset=8" in second.output

    third = GitTool._result(0, out, "", "git log", offset=8, max_lines=4)
    assert third.output == "line 8\nline 9"
    assert third.metadata["truncated"] is False


def test_git_result_short_output_unchanged() -> None:
    result = GitTool._result(0, "ok\n", "", "git status")
    assert result.output == "ok"
    assert result.metadata["truncated"] is False


# ── process_logs ─────────────────────────────────────────────────────────────


def test_process_logs_offset_pages_forward(tmp_path: Path) -> None:
    log = tmp_path / "background-1.log"
    log.write_bytes(b"a" * 100 + b"b" * 100 + b"c" * 100)

    first, meta = process_logs(
        {"log_path": str(log), "offset": 0, "max_bytes": 100},
        caps={},
        log_dir=tmp_path,
    )
    assert first.startswith("a" * 100)
    assert "call again with offset=100" in first
    assert meta["next_offset"] == 100
    assert meta["truncated"] is True

    second, meta = process_logs(
        {"log_path": str(log), "offset": 100, "max_bytes": 100},
        caps={},
        log_dir=tmp_path,
    )
    assert second.startswith("b" * 100)
    assert meta["next_offset"] == 200

    third, meta = process_logs(
        {"log_path": str(log), "offset": 200, "max_bytes": 100},
        caps={},
        log_dir=tmp_path,
    )
    assert third == "c" * 100
    assert meta["truncated"] is False


def test_process_logs_default_tail_unchanged(tmp_path: Path) -> None:
    log = tmp_path / "background-2.log"
    log.write_bytes(b"a" * 50 + b"\n" + b"b" * 50)
    out, meta = process_logs(
        {"log_path": str(log), "max_bytes": 10}, caps={}, log_dir=tmp_path
    )
    assert out == "b" * 10
    assert meta["truncated"] is True


# ── memory_search ────────────────────────────────────────────────────────────


class _FakeFact:
    def __init__(self, i: int) -> None:
        self.id = i
        self.scope = "project"


class _FakeHit:
    def __init__(self, i: int) -> None:
        self.fact = _FakeFact(i)


class _FakeService:
    def __init__(self, hits: list[Any]) -> None:
        self._hits = hits
        self.requested_limits: list[int] = []

    def __enter__(self) -> "_FakeService":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def search(self, query: str, limit: int, include_global: bool) -> list[Any]:
        self.requested_limits.append(limit)
        return self._hits[:limit]


def _search_tool(
    monkeypatch: pytest.MonkeyPatch, hits: list[Any]
) -> tuple[MemorySearchTool, _FakeService]:
    tool = MemorySearchTool()
    service = _FakeService(hits)
    monkeypatch.setattr(tool, "service", lambda: service)
    # render_line needs a real fact shape; stub it to one line per hit.
    import unboundcode.tools.memory as memory_module

    monkeypatch.setattr(
        memory_module,
        "render_line",
        lambda fact, max_content_chars=240: f"[{fact.id}] fact {fact.id}",
    )
    return tool, service


def test_memory_search_offset_pages_hits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits = [_FakeHit(i) for i in range(1, 16)]
    tool, service = _search_tool(monkeypatch, hits)

    first = tool._execute("q", limit=10, scope="all", offset=0)
    assert first.success
    assert "[1]" in first.output and "[10]" in first.output
    assert "[11]" not in first.output

    second = tool._execute("q", limit=10, scope="all", offset=10)
    assert second.success
    assert "[11]" in second.output and "[15]" in second.output
    assert "[1]" not in second.output
    # The service was asked for offset+limit rows so page 2 is real hits.
    assert service.requested_limits[-1] == 20


def test_memory_search_byte_cap_trailer_has_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hits = [_FakeHit(i) for i in range(1, 31)]
    tool, _service = _search_tool(monkeypatch, hits)

    # Tiny byte budget via settings stub: patch get_settings in module.
    import unboundcode.tools.memory as memory_module

    fake_settings = SimpleNamespace(
        memory=SimpleNamespace(max_search_results=20, max_search_bytes=60)
    )
    monkeypatch.setattr(memory_module, "get_settings", lambda: fake_settings)

    result = tool._execute("q", limit=20, scope="all", offset=0)
    assert result.success
    assert result.metadata["truncated"] is True
    next_offset = result.metadata["next_offset"]
    assert next_offset is not None and next_offset >= 1
    assert f"call again with offset={next_offset}" in result.output


# ── limits marker ────────────────────────────────────────────────────────────


def test_truncate_marker_mentions_paging() -> None:
    text = "y" * 5000
    capped, dropped = limits.truncate_bytes(text, 1000)
    assert dropped > 0
    assert len(capped.encode("utf-8")) <= 1000
    assert "offset/cursor/start_line" in capped


def test_turn_budget_stub_mentions_paging() -> None:
    budget = limits.TurnBudget(limit=10)
    stub = budget._stub()
    assert "offset/cursor/start_line" in stub

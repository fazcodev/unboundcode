"""In-session ``/memory-models`` command (global memory stages/models)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from unboundcode.cli_memory import (
    handle_memory_models_command,
    is_memory_models_command,
)


class _Capture:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def print(self, *args: Any, **kwargs: Any) -> None:
        self.lines.append(" ".join(str(a) for a in args))


class _Agent:
    def __init__(self, service: Any = None) -> None:
        self.memory_service = service


class _Service:
    def __init__(self) -> None:
        self.calls: list[tuple[str, Any, bool]] = []

    def get_extraction(self) -> dict[str, Any]:
        return {"mode": "local", "model": None, "hosted_available": False}

    def set_extraction(
        self, mode: str, *, model: str | None = None, confirm_hosted: bool = False
    ) -> dict[str, Any]:
        self.calls.append((mode, model, confirm_hosted))
        return {"mode": mode, "model": model}


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the global config writer at a temp home."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    return tmp_path


def test_is_memory_models_command() -> None:
    assert is_memory_models_command("/memory-models")
    assert is_memory_models_command("/memory-models status")
    assert is_memory_models_command("/MEMORY-MODELS status")
    assert not is_memory_models_command("/memory")
    assert not is_memory_models_command("hello /memory-models")


def test_status_reports_floor_automatic(config_home: Path) -> None:
    out = _Capture()

    async def scenario() -> None:
        assert await handle_memory_models_command(
            "/memory-models status", agent=_Agent(), output=out  # type: ignore[arg-type]
        )

    asyncio.run(scenario())
    text = "\n".join(out.lines)
    assert "Decision model:" in text
    # No reranker configured on this machine: floor is the active fallback.
    assert "Relevance floor: active (fallback)" in text


def test_extraction_direct_form(config_home: Path) -> None:
    service = _Service()
    out = _Capture()

    async def scenario() -> None:
        assert await handle_memory_models_command(
            "/memory-models extraction off",
            agent=_Agent(service),
            output=out,  # type: ignore[arg-type]
        )

    asyncio.run(scenario())
    assert service.calls == [("off", None, False)]


def test_opening_picker_clears_previous_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: a confirmation must not survive into the next menu.

    Pickers suspend/resume the frame; resume() repaints any notice rows
    still set. Opening a picker must clear the previous notice first —
    the idle-prompt keypress clear never runs inside a menu.
    """
    import unboundcode.cli_memory as cli_memory

    cleared: list[bool] = []

    class _Frame:
        active = True

        def clear_notice(self) -> None:
            cleared.append(True)

    monkeypatch.setattr(
        "unboundcode.agent.terminal_frame.get_frame", lambda: _Frame()
    )

    def fake_pick(console: Any, title: str, items: Any, default: Any = None) -> str:
        return "embedder"

    monkeypatch.setattr("unboundcode.terminal_menu.pick", fake_pick)

    class _Console:
        width = 80

        def print(self, *args: Any, **kwargs: Any) -> None:
            pass

    result = cli_memory._pick_memory_option(_Console(), "t", [("embedder", "E", "")], "")  # type: ignore[arg-type]
    assert result == "embedder"
    assert cleared, "picker open must clear the previous notice"


def test_status_notice_replaces_instead_of_printing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: framed status must use the notice slot, never print.

    While the frame is active, console.print is captured into the
    transcript and stacks permanently. Status must go through
    set_notice (wholesale replacement) so re-showing it overwrites
    instead of appending lines.
    """
    import unboundcode.cli_memory as cli_memory

    set_calls: list[Any] = []

    class _Frame:
        active = True

        def _render_rows(self, renderable: Any, width: int) -> list[Any]:
            return [renderable]

        def set_notice(self, rows: Any) -> None:
            set_calls.append(rows)

    monkeypatch.setattr(
        "unboundcode.agent.terminal_frame.get_frame", lambda: _Frame()
    )

    class _Console:
        width = 80

        def print(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("framed status must not print to transcript")

    cli_memory._memory_status_notice(_Console())  # type: ignore[arg-type]
    assert len(set_calls) == 1


def test_non_command_returns_false() -> None:
    out = _Capture()

    async def scenario() -> bool:
        return await handle_memory_models_command(
            "what is memory", agent=_Agent(), output=out  # type: ignore[arg-type]
        )

    assert asyncio.run(scenario()) is False
    assert out.lines == []

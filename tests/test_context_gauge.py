"""Context gauge: formatting, colors, and both chat surfaces."""

from __future__ import annotations

from io import StringIO

from rich.console import Console

from unboundcode.agent.chat_prompt import PromptState, render_prompt
from unboundcode.agent.context_gauge import (
    context_gauge,
    format_context_gauge,
    set_context_provider,
)
from unboundcode.agent.prompt_queue import PromptQueue
from unboundcode.agent.queue_dock import QueueUIState, render_dock


def _status(**overrides: object) -> dict[str, object]:
    status: dict[str, object] = {
        "tokens": 50_000,
        "window": 200_000,
        "window_assumed": False,
        "trigger_pct": 0.80,
    }
    status.update(overrides)
    return status


def _styles(text: object) -> set[str]:
    return {span.style for span in text.spans}  # type: ignore[attr-defined]


def _render(renderable: object) -> str:
    stream = StringIO()
    Console(file=stream, width=80, no_color=True).print(renderable)
    return stream.getvalue()


def test_gauge_uses_the_metered_tokens_and_the_real_window() -> None:
    text = format_context_gauge(_status())
    assert text is not None
    assert text.plain == "Context ◔ 25% · 50k/200k"


def test_gauge_fills_quarter_by_quarter() -> None:
    cases = {0: "○", 20: "◔", 40: "◑", 70: "◕", 100: "●"}
    for percent, glyph in cases.items():
        text = format_context_gauge(_status(tokens=percent * 2_000))
        assert text is not None
        assert glyph in text.plain, (percent, text.plain)


def test_gauge_colors_track_the_compaction_trigger() -> None:
    green = format_context_gauge(_status(tokens=50_000))
    yellow = format_context_gauge(_status(tokens=100_000))
    red = format_context_gauge(_status(tokens=170_000))
    assert green is not None and yellow is not None and red is not None
    assert "green" in _styles(green)
    assert "yellow" in _styles(yellow)
    assert "red" in _styles(red)

    # A configured trigger moves the red band with it, not a fixed 80%.
    earlier = format_context_gauge(
        _status(tokens=110_000, trigger_pct=0.50)
    )
    assert earlier is not None
    assert "red" in _styles(earlier)

    # A capped trigger fires earlier than trigger_pct * window; the color
    # follows the real trigger token count when it is supplied.
    capped = format_context_gauge(
        _status(tokens=100_000, trigger=100_000, trigger_pct=0.80)
    )
    assert capped is not None
    assert "red" in _styles(capped)


def test_an_unresolved_window_is_marked_as_assumed() -> None:
    text = format_context_gauge(
        _status(tokens=12_345, window=128_000, window_assumed=True)
    )
    assert text is not None
    assert "~128k" in text.plain
    assert "12.3k/~128k" in text.plain


def test_no_window_means_no_invented_percentage() -> None:
    assert format_context_gauge(_status(window=0)) is None
    assert format_context_gauge(None) is None


def test_the_idle_prompt_and_the_dock_both_show_the_gauge() -> None:
    set_context_provider(lambda: _status())
    try:
        prompt = _render(render_prompt(PromptState()))
        assert "Context ◔ 25% · 50k/200k" in prompt

        dock = _render(render_dock(QueueUIState(), PromptQueue(), width=80))
        assert "Context ◔ 25% · 50k/200k" in dock
    finally:
        set_context_provider(None)


def test_a_failing_status_provider_never_breaks_a_paint() -> None:
    def broken() -> dict[str, object]:
        raise RuntimeError("no meter")

    set_context_provider(broken)
    try:
        assert context_gauge() is None
        assert "Context" not in _render(render_prompt(PromptState()))
    finally:
        set_context_provider(None)
        assert context_gauge() is None

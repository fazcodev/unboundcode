"""Always-visible context gauge for the chat prompt and the queue dock.

The numbers are the session's own measurement, not a fresh guess: the caller
registers ``EnhancedAgentLoop.context_status``, whose ``tokens`` value comes
from the :class:`~unboundcode.context_engine.budget.TokenMeter` — anchored on
the provider-reported ``prompt_tokens`` of the last response, plus an estimate
for the messages added after it. ``window`` is the window resolved for the
model in use (override, LiteLLM, OpenRouter catalog, or router table).

The gauge is one cell wide and fills like a pie: ○ ◔ ◑ ◕ ●. Its color tracks
the model's real compaction trigger — green well below it, yellow past half,
red at the trigger where automatic compaction starts.

The provider is module-level because exactly one chat runs per process; tests
and non-interactive callers clear it with ``set_context_provider(None)``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from rich.text import Text

StatusProvider = Callable[[], Mapping[str, Any] | None]

_provider: StatusProvider | None = None

# Quarter-circle fill states, left to right.
_FILL_GLYPHS = ("○", "◔", "◑", "◕", "●")
_DEFAULT_TRIGGER_PCT = 0.80


def set_context_provider(provider: StatusProvider | None) -> None:
    """Register the live status source used by both chat surfaces."""

    global _provider
    _provider = provider


def _int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _short_tokens(value: int) -> str:
    """Compact token label: 950, 24.5k, 1.2M."""

    if value >= 1_000_000:
        text = f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{text}M"
    if value >= 1_000:
        text = f"{value / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{text}k"
    return str(value)


def _color(ratio: float, trigger: float) -> str:
    if ratio >= trigger:
        return "red"
    if ratio >= trigger * 0.5:
        return "yellow"
    return "green"


def format_context_gauge(status: Mapping[str, Any] | None) -> Text | None:
    """Render one dim status line, or ``None`` without a usable window."""

    if not status:
        return None
    window = _int(status.get("window"))
    if window <= 0:
        # A percentage without a denominator would be invented; show nothing.
        return None
    tokens = _int(status.get("tokens"))
    ratio = tokens / window
    percent = max(0, min(100, round(ratio * 100)))
    trigger = _DEFAULT_TRIGGER_PCT
    try:
        configured = float(status.get("trigger_pct") or _DEFAULT_TRIGGER_PCT)
        if 0 < configured <= 1:
            trigger = configured
    except (TypeError, ValueError):
        pass
    trigger_tokens = _int(status.get("trigger"))
    if trigger_tokens > 0:
        # A capped trigger fires below trigger_pct of the window; the color
        # must track where compaction actually starts, not the raw percent.
        trigger = trigger_tokens / window
    color = _color(ratio, trigger)
    glyph = _FILL_GLYPHS[min(4, int((percent + 12.5) // 25))]

    line = Text("Context ", style="dim")
    line.append(glyph, style=color)
    line.append(f" {percent}%", style=color)
    window_label = ("~" if status.get("window_assumed") else "") + _short_tokens(
        window
    )
    line.append(f" · {_short_tokens(tokens)}/{window_label}", style="dim")
    return line


def context_gauge() -> Text | None:
    """Ask the registered provider (if any) for the current gauge."""

    if _provider is None:
        return None
    try:
        return format_context_gauge(_provider())
    except Exception:  # noqa: BLE001 - a status line must never break the chat
        return None


__all__ = [
    "context_gauge",
    "format_context_gauge",
    "set_context_provider",
]

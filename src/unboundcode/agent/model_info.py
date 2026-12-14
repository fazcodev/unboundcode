"""One line under the prompt: the model in use and its reasoning effort.

The line reports two facts: the model id the provider will call, and the
effort level attached to this session. A model with no effort levels shows its
name alone, so the line never claims a choice that the model does not have.

The lookup is module-level because one chat runs per process; tests and
non-interactive callers clear it with ``set_model_info_provider(None)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from rich.text import Text

InfoProvider = Callable[[], Sequence[Any] | None]

_provider: InfoProvider | None = None


def set_model_info_provider(provider: InfoProvider | None) -> None:
    """Register the live source for the current model and effort."""

    global _provider
    _provider = provider


def format_model_info(
    model: str, provider: str = "", effort: str = ""
) -> Text | None:
    """Render the line, or ``None`` when there is no model to name."""

    name = str(model or "").strip()
    if not name:
        return None
    from unboundcode.reasoning import effort_label, effort_levels, normalize_effort

    line = Text("Model ", style="dim")
    line.append(name, style="cyan")
    levels = effort_levels(name, provider or "")
    if not levels:
        # Nothing to tune on this model, so the name is the whole line.
        return line
    level = normalize_effort(str(effort or "")) or ""
    if level and level not in levels:
        level = ""
    line.append(" · Effort ", style="dim")
    if level:
        line.append(effort_label(level), style="cyan")
    else:
        line.append("Model default", style="dim")
    return line


def model_info() -> Text | None:
    """Ask the registered provider for the line; never break a paint."""

    if _provider is None:
        return None
    try:
        info = _provider()
    except Exception:  # noqa: BLE001 - a status line must never break the chat
        return None
    if not info:
        return None
    model = str(info[0] or "")
    provider = str(info[1] or "") if len(info) > 1 else ""
    effort = str(info[2] or "") if len(info) > 2 else ""
    return format_model_info(model, provider, effort)


__all__ = [
    "format_model_info",
    "model_info",
    "set_model_info_provider",
]

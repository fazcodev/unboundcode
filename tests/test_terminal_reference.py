"""The Esc-stays help box used by the idle prompt."""

from __future__ import annotations

from io import StringIO

from rich.console import Console
from rich.text import Text

from unboundcode import terminal_reference


def test_non_interactive_show_prints_a_bordered_page(monkeypatch) -> None:
    monkeypatch.setattr(terminal_reference, "_interactive", lambda: False)
    stream = StringIO()
    console = Console(file=stream, width=70, no_color=True)

    terminal_reference.show_reference(
        console, "Session help", Text("first line\nsecond line")
    )

    text = stream.getvalue()
    assert "Session help" in text
    assert "first line" in text
    assert "second line" in text


def test_scroll_keeps_the_window_inside_the_page() -> None:
    assert terminal_reference._scroll("down", 0, 4, 10) == 1
    assert terminal_reference._scroll("end", 0, 4, 10) == 6
    assert terminal_reference._scroll("pgdn", 6, 4, 10) == 6
    assert terminal_reference._scroll("home", 6, 4, 10) == 0

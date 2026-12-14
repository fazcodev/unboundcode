"""Mouse selection over the terminal's visible text.

Once an application enables mouse reporting, the terminal stops doing its own
drag-selection. On Windows the console screen buffer can be read back, so a
drag over any printed text can still be copied automatically -- and, because the
buffer's attributes can be rewritten too, the selected cells are shown in
reverse video while the drag is in progress. Other platforms keep their native
selection on Shift+drag, which every mainstream terminal reserves for exactly
this purpose, so the overlay is a no-op there.

The buffer reader is deliberately narrow: it converts a 1-based rectangle into
plain text, trimming the trailing padding every console line carries.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

# Repainting the overlay on every motion report would hammer the console API;
# one frame per ~30 ms is smooth enough for a drag.
PAINT_SECONDS = 0.03


def normalize(
    anchor: tuple[int, int], current: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Order two 1-based cells in reading order (top-left first)."""

    ax, ay = anchor
    cx, cy = current
    if (cy, cx) < (ay, ax):
        return (cx, cy), (ax, ay)
    return (ax, ay), (cx, cy)


def selection_text(
    anchor: tuple[int, int],
    current: tuple[int, int],
    read_row: Callable[[int, int, int | None], str],
) -> str:
    """Read the selected rectangle and return clean text.

    ``read_row(row, start, end)`` takes 1-based columns and an inclusive end
    (``None`` means "to the end of the buffer line"). Rows are right-trimmed;
    interior indentation is preserved.
    """

    start, end = normalize(anchor, current)
    x1, y1 = start
    x2, y2 = end
    lines: list[str] = []
    for row in range(y1, y2 + 1):
        left = x1 if row == y1 else 1
        right = x2 if row == y2 else None
        lines.append(read_row(row, left, right).rstrip())
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


class _CellHighlight:
    """Reverse-video overlay painted over already-printed console cells.

    Rich has long since written the transcript; it cannot be redrawn to show a
    selection without scrolling it away. The Windows console buffer keeps the
    attributes of every cell, so the selected rectangle can be flipped in place
    and restored when the drag ends. Everything is best-effort: a console that
    refuses the calls simply leaves the selection unhighlighted.
    """

    def __init__(self) -> None:
        self._kernel32: Any = None
        self._ctypes: Any = None
        self._coord: Any = None
        self._info_type: Any = None
        self._word: Any = None
        self._dword: Any = None
        self._saved: list[tuple[int, int, list[int]]] = []
        self._last_paint = 0.0

    def _load(self) -> bool:
        if os.name != "nt":
            return False
        if self._kernel32 is not None:
            return True
        try:
            import ctypes
            from ctypes import wintypes

            class COORD(ctypes.Structure):
                _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

            class SMALL_RECT(ctypes.Structure):  # noqa: N801
                _fields_ = [
                    ("Left", wintypes.SHORT),
                    ("Top", wintypes.SHORT),
                    ("Right", wintypes.SHORT),
                    ("Bottom", wintypes.SHORT),
                ]

            class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):  # noqa: N801
                _fields_ = [
                    ("dwSize", COORD),
                    ("dwCursorPosition", COORD),
                    ("wAttributes", wintypes.WORD),
                    ("srWindow", SMALL_RECT),
                    ("dwMaximumWindowSize", COORD),
                ]

            kernel32 = ctypes.windll.kernel32
            kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
            kernel32.GetStdHandle.restype = wintypes.HANDLE
            kernel32.GetConsoleScreenBufferInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(CONSOLE_SCREEN_BUFFER_INFO),
            ]
            kernel32.GetConsoleScreenBufferInfo.restype = wintypes.BOOL
            kernel32.ReadConsoleOutputAttribute.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.WORD),
                wintypes.DWORD,
                COORD,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.ReadConsoleOutputAttribute.restype = wintypes.BOOL
            kernel32.WriteConsoleOutputAttribute.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(wintypes.WORD),
                wintypes.DWORD,
                COORD,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel32.WriteConsoleOutputAttribute.restype = wintypes.BOOL
            # A HANDLE is pointer-sized; without this ctypes truncates it.
            self._kernel32 = kernel32
            self._ctypes = ctypes
            self._coord = COORD
            self._info_type = CONSOLE_SCREEN_BUFFER_INFO
            self._word = wintypes.WORD
            self._dword = wintypes.DWORD
            return True
        except Exception:  # noqa: BLE001 - highlighting is optional
            return False

    def _screen(self) -> tuple[Any, Any] | None:
        if not self._load():
            return None
        try:
            handle = self._kernel32.GetStdHandle(-11)
            info = self._info_type()
            if not self._kernel32.GetConsoleScreenBufferInfo(
                handle, self._ctypes.byref(info)
            ):
                return None
            return handle, info
        except Exception:  # noqa: BLE001 - no console behind this stream
            return None

    def clear(self) -> None:
        """Restore every cell this overlay changed."""

        if not self._saved:
            return
        saved, self._saved = self._saved, []
        screen = self._screen()
        if screen is None:
            return
        handle, _info = screen
        try:
            for row, start, attributes in saved:
                if not attributes:
                    continue
                buffer = (self._word * len(attributes))(*attributes)
                written = self._dword()
                self._kernel32.WriteConsoleOutputAttribute(
                    handle,
                    buffer,
                    len(attributes),
                    self._coord(start, row),
                    self._ctypes.byref(written),
                )
        except Exception:  # noqa: BLE001 - restoring is best-effort
            pass

    def paint(self, anchor: tuple[int, int], current: tuple[int, int]) -> None:
        """Highlight the rectangle, restoring the previous one first."""

        now = time.monotonic()
        if now - self._last_paint < PAINT_SECONDS:
            return
        self._last_paint = now
        screen = self._screen()
        if screen is None:
            return
        handle, info = screen
        try:
            self.clear()
            ctypes = self._ctypes
            (x1, y1), (x2, y2) = normalize(anchor, current)
            width = max(1, int(info.dwSize.X))
            first = max(1, int(info.srWindow.Top) + 1)
            last = min(int(info.dwSize.Y), int(info.srWindow.Bottom) + 1)
            for row in range(max(y1, first), min(y2, last) + 1):
                start = x1 if row == y1 else 1
                end = x2 if row == y2 else width
                start = max(1, min(width, start))
                end = max(start, min(width, end))
                length = end - start + 1
                original = (self._word * length)()
                read = self._dword()
                if not self._kernel32.ReadConsoleOutputAttribute(
                    handle,
                    ctypes.byref(original),
                    length,
                    self._coord(start - 1, row - 1),
                    ctypes.byref(read),
                ):
                    continue
                attributes = [int(value) for value in original[: read.value]]
                if not attributes:
                    continue
                self._saved.append((row - 1, start - 1, attributes))
                swapped = (self._word * len(attributes))()
                for index, attribute in enumerate(attributes):
                    foreground = attribute & 0x0F
                    background = (attribute >> 4) & 0x0F
                    swapped[index] = (
                        (attribute & 0xFF00) | (foreground << 4) | background
                    )
                written = self._dword()
                self._kernel32.WriteConsoleOutputAttribute(
                    handle,
                    swapped,
                    len(attributes),
                    self._coord(start - 1, row - 1),
                    ctypes.byref(written),
                )
        except Exception:  # noqa: BLE001 - highlighting is best-effort
            # Keep whatever was saved: the next clear() can still restore the
            # cells that were already flipped before the failure.
            pass


@dataclass
class ScreenSelection:
    """Track a drag that starts outside the app's interactive widgets.

    ``paint_highlight`` is off when the surface draws the selection itself
    (the framed chat paints reverse-video cells from its own row model). The
    console-attribute overlay stays for surfaces with no such model, such as
    the arrow-key menus.
    """

    anchor: tuple[int, int] | None = None
    current: tuple[int, int] | None = None
    paint_highlight: bool = True
    _highlight: _CellHighlight = field(
        default_factory=_CellHighlight, repr=False, compare=False
    )

    def set_highlight(self, enabled: bool) -> None:
        """Turn the console overlay on or off, restoring painted cells."""

        if self.paint_highlight and not enabled:
            self._highlight.clear()
        self.paint_highlight = enabled

    def press(self, x: int, y: int) -> None:
        if self.paint_highlight:
            self._highlight.clear()
        self.anchor = (x, y)
        self.current = (x, y)

    def drag(self, x: int, y: int) -> None:
        if self.anchor is None:
            return
        self.current = (x, y)
        if self.paint_highlight:
            self._highlight.paint(self.anchor, self.current)

    def release(self, x: int, y: int) -> str | None:
        if self.paint_highlight:
            self._highlight.clear()
        if self.anchor is None:
            return None
        self.current = (x, y)
        anchor = self.anchor
        self.anchor = None
        if anchor == (x, y):
            return None
        text = selection_text(anchor, (x, y), _read_row)
        return text or None


# ── Windows screen buffer ───────────────────────────────────────────────────


def _read_row(row: int, start: int, end: int | None) -> str:
    """Read one buffer row on Windows; empty elsewhere."""

    if os.name != "nt":
        return ""
    try:
        import ctypes
        from ctypes import wintypes

        class COORD(ctypes.Structure):
            _fields_ = [("X", wintypes.SHORT), ("Y", wintypes.SHORT)]

        class SMALL_RECT(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("Left", wintypes.SHORT),
                ("Top", wintypes.SHORT),
                ("Right", wintypes.SHORT),
                ("Bottom", wintypes.SHORT),
            ]

        class CONSOLE_SCREEN_BUFFER_INFO(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("dwSize", COORD),
                ("dwCursorPosition", COORD),
                ("wAttributes", wintypes.WORD),
                ("srWindow", SMALL_RECT),
                ("dwMaximumWindowSize", COORD),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleScreenBufferInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(CONSOLE_SCREEN_BUFFER_INFO),
        ]
        kernel32.GetConsoleScreenBufferInfo.restype = wintypes.BOOL
        kernel32.ReadConsoleOutputCharacterW.argtypes = [
            wintypes.HANDLE,
            wintypes.LPWSTR,
            wintypes.DWORD,
            COORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.ReadConsoleOutputCharacterW.restype = wintypes.BOOL
        handle = kernel32.GetStdHandle(-11)
        info = CONSOLE_SCREEN_BUFFER_INFO()
        if not kernel32.GetConsoleScreenBufferInfo(handle, ctypes.byref(info)):
            return ""
        width = int(info.dwSize.X)
        right = width if end is None else min(width, end)
        if right < start:
            return ""
        length = right - start + 1
        buffer = ctypes.create_unicode_buffer(length + 1)
        read = wintypes.DWORD()
        origin = COORD(start - 1, row - 1)
        if not kernel32.ReadConsoleOutputCharacterW(
            handle, buffer, length, origin, ctypes.byref(read)
        ):
            return ""
        return buffer[: read.value].replace("\x00", "")
    except Exception:  # noqa: BLE001 - selection is best-effort
        return ""


__all__ = [
    "PAINT_SECONDS",
    "ScreenSelection",
    "normalize",
    "selection_text",
]

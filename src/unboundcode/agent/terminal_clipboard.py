"""Copy text to the user's clipboard from a terminal session.

The native Windows clipboard is used when available; otherwise the usual POSIX
helpers are tried. OSC 52 is the final fallback so a copy still works over SSH
or in a terminal that only exposes its clipboard through the escape sequence.
Copying is best-effort: a missing clipboard must never interrupt the UI.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from typing import IO


def _osc52(text: str, stream: IO[str]) -> bool:
    try:
        if not stream.isatty():
            return False
        payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
        stream.write(f"\x1b]52;c;{payload}\x07")
        stream.flush()
        return True
    except Exception:  # noqa: BLE001 - clipboard support is optional
        return False


def _windows(text: str) -> bool:
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        user32 = ctypes.windll.user32
        CF_UNICODETEXT = 13  # noqa: N806
        GMEM_MOVEABLE = 0x0002  # noqa: N806
        # 64-bit handles must not be truncated to c_int.
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.restype = wintypes.BOOL
        kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalFree.restype = wintypes.HANDLE
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.OpenClipboard.restype = wintypes.BOOL
        user32.EmptyClipboard.argtypes = []
        user32.EmptyClipboard.restype = wintypes.BOOL
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        user32.SetClipboardData.restype = wintypes.HANDLE
        user32.CloseClipboard.argtypes = []
        user32.CloseClipboard.restype = wintypes.BOOL
        data = text.encode("utf-16-le") + b"\x00\x00"
        if not user32.OpenClipboard(None):
            return False
        try:
            if not user32.EmptyClipboard():
                return False
            handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            if not handle:
                return False
            pointer = kernel32.GlobalLock(handle)
            if not pointer:
                kernel32.GlobalFree(handle)
                return False
            try:
                ctypes.memmove(pointer, data, len(data))
            finally:
                kernel32.GlobalUnlock(handle)
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                kernel32.GlobalFree(handle)
                return False
            # The clipboard owns the allocation now.
            return True
        finally:
            user32.CloseClipboard()
    except Exception:  # noqa: BLE001 - clipboard support is optional
        return False


def _posix_commands() -> list[list[str]]:
    commands: list[list[str]] = []
    for name, argv in (
        ("pbcopy", ["pbcopy"]),
        ("wl-copy", ["wl-copy"]),
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("xsel", ["xsel", "--clipboard", "--input"]),
    ):
        if shutil.which(name):
            commands.append(argv)
    return commands


def _run(argv: list[str], text: str) -> bool:
    try:
        completed = subprocess.run(
            argv,
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2,
            check=False,
        )
        return completed.returncode == 0
    except Exception:  # noqa: BLE001 - clipboard support is optional
        return False


def copy_text(text: str, *, stream: IO[str] | None = None) -> bool:
    """Copy ``text`` and return whether any method succeeded."""

    if not text:
        return False
    output = stream or sys.stdout
    if os.name == "nt":
        if _windows(text):
            return True
        return _osc52(text, output)
    for command in _posix_commands():
        if _run(command, text):
            return True
    return _osc52(text, output)


__all__ = ["copy_text"]

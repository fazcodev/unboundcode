"""Raw terminal key and mouse decoding shared by the chat surfaces.

The decoders are pure and unit-tested; :class:`KeyReader` owns the terminal
mode and is deliberately small. Windows switches the console to VT input and
reads characters with ``msvcrt``, falling back to the legacy console mouse
records where VT input is unavailable; POSIX uses ``termios`` in cbreak mode
with XON/XOFF disabled so ``Ctrl+S`` cannot pause the display.

Mouse reporting is enabled only while a reader owns the terminal. SGR mouse
sequences are decoded on both platforms, so clicks, drags, and the wheel arrive
as :class:`MouseEvent` values instead of being mistaken for typed text. Asking
for tracking is what takes the wheel away from the terminal's own scrollback:
without it, every repaint of the live prompt drags the viewport back down.

Bracketed paste is enabled as well, so a pasted block arrives as one
:class:`PasteEvent` with its line breaks intact instead of a stream of Enter
presses. Consoles that ignore bracketed paste are handled by coalescing an
already-buffered burst of characters into the same event.
"""

from __future__ import annotations

import atexit
import codecs
import ctypes
import os
import re
import select
import shutil
import sys
import time
from dataclasses import dataclass, replace
from typing import IO, Any

_WINDOWS_EXTENDED = {
    "H": "up",
    "P": "down",
    "K": "left",
    "M": "right",
    "S": "delete",
    "G": "home",
    "O": "end",
    "I": "pgup",
    "Q": "pgdn",
}

_POSIX_SEQUENCES = {
    "\x1b[A": "up",
    "\x1bOA": "up",
    "\x1b[B": "down",
    "\x1bOB": "down",
    "\x1b[C": "right",
    "\x1bOC": "right",
    "\x1b[D": "left",
    "\x1bOD": "left",
    "\x1b[1;2A": "shift_up",
    "\x1b[1;2B": "shift_down",
    "\x1b[1;5A": "ctrl_up",
    "\x1b[1;5B": "ctrl_down",
    "\x1b[1;5C": "ctrl_right",
    "\x1b[1;5D": "ctrl_left",
    "\x1b[1;3C": "alt_right",
    "\x1b[1;3D": "alt_left",
    "\x1b[3~": "delete",
    "\x1b[3;5~": "ctrl_delete",
    "\x1b[5~": "pgup",
    "\x1b[5;5~": "ctrl_pgup",
    "\x1b[6~": "pgdn",
    "\x1b[6;5~": "ctrl_pgdn",
    "\x1b[1~": "home",
    "\x1b[4~": "end",
    "\x1b[H": "home",
    "\x1b[F": "end",
    "\x1bOH": "home",
    "\x1bOF": "end",
    # Kitty reports Ctrl+Backspace as a CSI-u sequence; some xterm builds use
    # the modifyOtherKeys form. Both mean "delete the previous word".
    "\x1b[127;5u": "ctrl_backspace",
    "\x1b[27;5;127~": "ctrl_backspace",
}

_CONTROL_KEYS = {
    "\x01": "ctrl_a",
    "\x03": "interrupt",
    "\x05": "ctrl_e",
    "\x08": "ctrl_backspace",
    "\x0b": "ctrl_k",
    "\x15": "ctrl_u",
    "\x17": "ctrl_w",
}

_MOUSE_PREFIX = "\x1b[<"
_SGR_MOUSE = re.compile(r"^\x1b\[<(\d+);(\d+);(\d+)([Mm])$")

MOUSE_ENABLE = "\x1b[?1002h\x1b[?1006h"
MOUSE_DISABLE = "\x1b[?1006l\x1b[?1002l"
PASTE_ENABLE = "\x1b[?2004h"
PASTE_DISABLE = "\x1b[?2004l"

_PASTE_START = "\x1b[200~"
_PASTE_START_BYTES = _PASTE_START.encode("ascii")
_PASTE_END = "\x1b[201~"
# A paste is injected as one buffered burst. Keep reading while characters are
# already waiting, and stop once the buffer has been quiet this long.
_BURST_GAP_SECONDS = 0.02
_BURST_MAX_SECONDS = 10.0
# An unterminated bracketed paste (a truncated terminal handshake) must not
# block the reader forever.
_PASTE_IDLE_SECONDS = 0.5

# Windows console modes (wincon.h).
_ENABLE_MOUSE_INPUT = 0x0010
_ENABLE_EXTENDED_FLAGS = 0x0080
_ENABLE_QUICK_EDIT_MODE = 0x0040
_ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200
# An escape sequence arrives as separate characters; wait this long for the
# next one before treating a lone ESC as the Escape key.
_ESCAPE_GAP_SECONDS = 0.03
_MOUSE_MOVED = 0x0001
_MOUSE_DOUBLE_CLICK = 0x0002
_MOUSE_WHEELED = 0x0004
_FROM_LEFT_1ST_BUTTON_PRESSED = 0x0001
_RIGHTMOST_BUTTON_PRESSED = 0x0002
_FROM_LEFT_2ND_BUTTON_PRESSED = 0x0004
_KEY_EVENT = 0x0001
_MOUSE_EVENT = 0x0002
_VK_CONTROL = 0x11
_VK_MENU = 0x12

_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_VK_HOME = 0x24
_VK_END = 0x23
_VK_BACK = 0x08


@dataclass(frozen=True)
class MouseEvent:
    """One pointer event in console coordinates.

    ``x`` and ``y`` are 1-based. On Windows they are screen-buffer coordinates,
    which match the console cursor position used to anchor a rendered block; on
    POSIX they are viewport coordinates. ``button`` is 0 left, 1 middle, 2
    right. ``wheel`` is +1 for up and -1 for down. ``cursor_row`` is the row of
    the console cursor when the event was read: a live display leaves its
    cursor on the last rendered line, so ``cursor_row - height + 1`` is that
    block's first row.
    """

    action: str
    x: int
    y: int
    button: int = 0
    wheel: int = 0
    cursor_row: int | None = None


@dataclass(frozen=True)
class PasteEvent:
    """A block of pasted text, with its line breaks preserved as data.

    The reducers insert ``text`` literally; a line break inside a paste is not
    an Enter press, so a multi-line copy never submits or queues one prompt
    per line.
    """

    text: str


Key = str | MouseEvent | PasteEvent


def normalize_paste(text: str) -> str:
    """Collapse the platform line endings inside a paste to ``\\n``."""

    return text.replace("\r\n", "\n").replace("\r", "\n")


def _mouse_button(code: int) -> int:
    return 0 if code == 0 else (1 if code == 1 else 2)


def decode_mouse_sgr(sequence: str) -> MouseEvent | None:
    """Decode one SGR (1006) mouse report, or return ``None``."""

    match = _SGR_MOUSE.match(sequence)
    if match is None:
        return None
    code, x, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
    final = match.group(4)
    if code & 64:
        return MouseEvent("wheel", x, y, wheel=1 if (code & 1) == 0 else -1)
    button = _mouse_button(code & 3)
    if final == "m":
        return MouseEvent("release", x, y, button=button)
    if code & 32:
        return MouseEvent("drag", x, y, button=button)
    return MouseEvent("press", x, y, button=button)


def decode_windows_key(first: str, second: str = "") -> str:
    """Name one key from ``msvcrt.getwch()`` output."""

    if first in ("\x00", "\xe0"):
        return _WINDOWS_EXTENDED.get(second, "")
    if first in ("\x08", "\x7f"):
        return "backspace"
    if first in ("\r", "\n"):
        return "enter"
    if first == "\x1b":
        return "esc"
    if first == "\t":
        return "tab"
    if first in _CONTROL_KEYS:
        return _CONTROL_KEYS[first]
    return first


def decode_posix_key(sequence: str) -> Key:
    """Name one key, escape sequence, or mouse report read in cbreak mode."""

    if sequence.startswith(_MOUSE_PREFIX):
        return decode_mouse_sgr(sequence) or ""
    if sequence in _POSIX_SEQUENCES:
        return _POSIX_SEQUENCES[sequence]
    if sequence == "\x1b":
        return "esc"
    if sequence == "\t":
        return "tab"
    # Alt+letter arrives as ESC followed by the character on POSIX terminals.
    if len(sequence) == 2 and sequence[0] == "\x1b" and sequence[1].isprintable():
        return f"alt_{sequence[1].lower()}"
    if sequence in ("\r", "\n"):
        return "enter"
    if sequence == "\x7f":
        return "backspace"
    if sequence in _CONTROL_KEYS:
        return _CONTROL_KEYS[sequence]
    if len(sequence) == 1 and (sequence.isprintable() or sequence == " "):
        return sequence
    return ""


def mouse_from_console(
    button_state: int,
    event_flags: int,
    x: int,
    y: int,
    previous: int,
) -> tuple[MouseEvent | None, int]:
    """Translate one Windows ``MOUSE_EVENT_RECORD`` into a :class:`MouseEvent`.

    Returns the event (or ``None``) and the button mask to remember for the next
    record. The function is pure so the Windows state machine is testable off
    Windows.
    """

    buttons = button_state & 0x7
    if event_flags & _MOUSE_WHEELED:
        delta = ctypes.c_short((button_state >> 16) & 0xFFFF).value
        return MouseEvent("wheel", x, y, wheel=1 if delta > 0 else -1), previous
    if event_flags & _MOUSE_MOVED:
        if buttons:
            return MouseEvent("drag", x, y, button=_first_button(buttons)), buttons
        return None, buttons
    pressed = buttons & ~previous
    released = previous & ~buttons
    if pressed:
        return MouseEvent("press", x, y, button=_first_button(pressed)), buttons
    if released:
        return MouseEvent("release", x, y, button=_first_button(released)), buttons
    return None, buttons


def _first_button(mask: int) -> int:
    if mask & _FROM_LEFT_1ST_BUTTON_PRESSED:
        return 0
    if mask & _FROM_LEFT_2ND_BUTTON_PRESSED:
        return 1
    if mask & _RIGHTMOST_BUTTON_PRESSED:
        return 2
    return 0


def _terminal_output() -> IO[str]:
    """The real terminal stream, even while Rich's Live proxy owns stdout."""

    proxy = getattr(sys.stdout, "rich_proxied_file", None)
    return proxy or sys.__stdout__ or sys.stdout


def _windows_modifiers() -> tuple[bool, bool]:
    """Return (ctrl, alt) for the current Windows console key event."""

    try:
        user32 = ctypes.windll.user32
        ctrl = bool(user32.GetAsyncKeyState(_VK_CONTROL) & 0x8000)
        alt = bool(user32.GetAsyncKeyState(_VK_MENU) & 0x8000)
        return ctrl, alt
    except Exception:  # noqa: BLE001 - modifier detection is best-effort
        return False, False


class _WinStructures:
    """Lazily-built ctypes structures for the Windows console API."""

    _built = False

    @classmethod
    def build(cls) -> Any:
        if cls._built:
            return cls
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

        class MOUSE_EVENT_RECORD(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("dwMousePosition", COORD),
                ("dwButtonState", wintypes.DWORD),
                ("dwControlKeyState", wintypes.DWORD),
                ("dwEventFlags", wintypes.DWORD),
            ]

        class KEY_EVENT_RECORD(ctypes.Structure):  # noqa: N801
            _fields_ = [
                ("bKeyDown", wintypes.BOOL),
                ("wRepeatCount", wintypes.WORD),
                ("wVirtualKeyCode", wintypes.WORD),
                ("wVirtualScanCode", wintypes.WORD),
                ("uChar", ctypes.c_wchar),
                ("dwControlKeyState", wintypes.DWORD),
            ]

        class EVENT_UNION(ctypes.Union):  # noqa: N801
            _fields_ = [
                ("KeyEvent", KEY_EVENT_RECORD),
                ("MouseEvent", MOUSE_EVENT_RECORD),
            ]

        class INPUT_RECORD(ctypes.Structure):  # noqa: N801
            _fields_ = [("EventType", wintypes.WORD), ("Event", EVENT_UNION)]

        cls.COORD = COORD
        cls.SMALL_RECT = SMALL_RECT
        cls.CONSOLE_SCREEN_BUFFER_INFO = CONSOLE_SCREEN_BUFFER_INFO
        cls.MOUSE_EVENT_RECORD = MOUSE_EVENT_RECORD
        cls.KEY_EVENT_RECORD = KEY_EVENT_RECORD
        cls.INPUT_RECORD = INPUT_RECORD
        kernel32 = ctypes.windll.kernel32
        kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
        kernel32.GetStdHandle.restype = wintypes.HANDLE
        kernel32.GetConsoleMode.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.GetConsoleMode.restype = wintypes.BOOL
        kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetConsoleMode.restype = wintypes.BOOL
        kernel32.PeekConsoleInputW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(INPUT_RECORD),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.PeekConsoleInputW.restype = wintypes.BOOL
        kernel32.ReadConsoleInputW.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(INPUT_RECORD),
            wintypes.DWORD,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.ReadConsoleInputW.restype = wintypes.BOOL
        kernel32.GetConsoleScreenBufferInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(CONSOLE_SCREEN_BUFFER_INFO),
        ]
        kernel32.GetConsoleScreenBufferInfo.restype = wintypes.BOOL
        cls.wintypes = wintypes
        cls.kernel32 = kernel32
        cls._built = True
        return cls


class KeyReader:
    """Read named keys and mouse events from a terminal."""

    def __init__(
        self,
        stream: IO[str] | None = None,
        output: IO[str] | None = None,
        *,
        mouse: bool = True,
        paste: bool = True,
    ) -> None:
        self._stream = stream or sys.stdin
        self._output = output or _terminal_output()
        self._want_mouse = mouse
        # Coalescing an already-buffered burst assumes the input came from a
        # paste. A test that feeds buffered keystrokes can turn it off.
        self._want_paste = paste
        self._fd: int | None = None
        self._saved: Any = None
        self._mode: int | None = None
        self._decoder: Any = None
        self._closed = False
        # Last terminal size seen by read(); a change yields one "resize" key
        # so surfaces repaint instead of waiting for the next keypress.
        self._last_size: tuple[int, int] | None = None
        self._atexit_registered = False
        self._mouse_enabled = False
        self._paste_enabled = False
        self._win_mouse = False
        self._vt_input = False
        self._buttons = 0
        self._stash = b""
        self._structures: Any = None
        self._out_fd: int | None = None

    def __enter__(self) -> KeyReader:
        if os.name != "nt":
            import termios
            import tty

            self._fd = self._stream.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
            # Keep ISIG (Ctrl+C); only disable software flow control so Ctrl+S
            # cannot stop the display mid-turn.
            attrs = termios.tcgetattr(self._fd)
            attrs[0] &= ~(termios.IXON | termios.IXOFF)
            termios.tcsetattr(self._fd, termios.TCSADRAIN, attrs)
            self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
            try:
                self._out_fd = self._output.fileno()
            except Exception:  # noqa: BLE001 - output may not be a real file
                self._out_fd = None
        self._enable_mouse()
        self._enable_paste()
        if not self._atexit_registered:
            atexit.register(self.close)
            self._atexit_registered = True
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._atexit_registered:
            atexit.unregister(self.close)
            self._atexit_registered = False
        self._disable_mouse()
        self._disable_paste()
        if os.name == "nt" or self._saved is None or self._fd is None:
            return
        import termios

        try:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        except Exception:  # noqa: BLE001 - restoring the terminal is best-effort
            # termios.error is a direct Exception subclass on some supported
            # Python versions, not an OSError.
            pass

    # ── Mouse plumbing ──────────────────────────────────────────────────────

    def _terminal_pair(self) -> bool:
        try:
            return bool(self._stream.isatty() and self._output.isatty())
        except Exception:  # noqa: BLE001 - streams may not report a tty
            return False

    def _enable_mouse(self) -> None:
        if not self._want_mouse or not self._terminal_pair():
            return
        if os.name == "nt":
            self._win_mouse = self._enable_windows_mouse()
            if self._win_mouse and self._vt_input:
                # With VT input the console stops using the pointer for its own
                # selection and scrollback, so the app has to ask for tracking
                # explicitly and decode the reports itself. The legacy console
                # mode alone is not enough in Windows Terminal: the wheel keeps
                # scrolling the terminal buffer and every repaint snaps the
                # viewport back to the prompt.
                try:
                    self._output.write(MOUSE_ENABLE)
                    self._output.flush()
                    self._mouse_enabled = True
                except Exception:  # noqa: BLE001 - mouse is optional
                    self._mouse_enabled = False
            return
        try:
            self._output.write(MOUSE_ENABLE)
            self._output.flush()
            self._mouse_enabled = True
        except Exception:  # noqa: BLE001 - mouse is optional
            self._mouse_enabled = False

    # ── Paste plumbing ──────────────────────────────────────────────────────

    def _enable_paste(self) -> None:
        """Ask the terminal to mark pasted blocks with brackets.

        Without this, a multi-line paste reaches the app as individual Enter
        presses and is submitted line by line. The legacy Windows console has
        no bracketed paste; :meth:`_collect_windows_burst` covers that path.
        """

        if not self._want_paste or not self._terminal_pair():
            return
        if os.name == "nt" and not self._vt_input:
            return
        try:
            self._output.write(PASTE_ENABLE)
            self._output.flush()
            self._paste_enabled = True
        except Exception:  # noqa: BLE001 - paste is optional
            self._paste_enabled = False

    def _disable_paste(self) -> None:
        if not self._paste_enabled:
            return
        self._paste_enabled = False
        try:
            self._output.write(PASTE_DISABLE)
            self._output.flush()
        except Exception:  # noqa: BLE001 - the terminal may already be gone
            pass

    def release_mouse(self) -> bool:
        """Stop requesting mouse reports so the terminal handles the wheel.

        While the app has mouse tracking on, the terminal hands every wheel
        notch to the app and none to its own scrollback. Turning the tracking
        off restores the terminal's normal behaviour: the wheel scrolls the
        saved lines, exactly like dragging the scrollbar, and the chat UI is
        not repainted at all. :meth:`grab_mouse` turns tracking back on. On a
        legacy Windows console the saved input mode is restored instead, which
        gives the wheel back to the console's scrollback.

        Returns True when reports were being requested and are now off.
        """

        if os.name == "nt" and not self._vt_input:
            # A legacy console sends mouse records because the input mode asks
            # for them. Restoring the saved mode gives the wheel back to the
            # console, so its scrollback works there too.
            if not self._win_mouse or self._mode is None:
                return False
            try:
                handle = self._structures.kernel32.GetStdHandle(-10)
                if not self._structures.kernel32.SetConsoleMode(
                    handle, self._mode
                ):
                    return False
            except Exception:  # noqa: BLE001 - mouse is optional
                return False
            self._win_mouse = False
            return True
        if not self._mouse_enabled:
            return False
        try:
            self._output.write(MOUSE_DISABLE)
            self._output.flush()
        except Exception:  # noqa: BLE001 - the terminal may already be gone
            return False
        self._mouse_enabled = False
        return True

    def grab_mouse(self) -> bool:
        """Ask for mouse reports again after :meth:`release_mouse`."""

        if not self._want_mouse:
            return False
        if os.name == "nt" and not self._vt_input:
            if self._win_mouse or not self._terminal_pair():
                return False
            self._win_mouse = self._enable_windows_mouse()
            if self._win_mouse and self._vt_input:
                # The retry found VT input after all: ask for the reports on
                # the output stream, exactly as _enable_mouse() does.
                try:
                    self._output.write(MOUSE_ENABLE)
                    self._output.flush()
                except Exception:  # noqa: BLE001 - mouse is optional
                    self._win_mouse = False
                    return False
                self._mouse_enabled = True
            return self._win_mouse
        if self._mouse_enabled:
            return False
        if not self._terminal_pair():
            return False
        try:
            self._output.write(MOUSE_ENABLE)
            self._output.flush()
        except Exception:  # noqa: BLE001 - mouse is optional
            return False
        self._mouse_enabled = True
        return True

    def _disable_mouse(self) -> None:
        if self._mouse_enabled:
            try:
                self._output.write(MOUSE_DISABLE)
                self._output.flush()
            except Exception:  # noqa: BLE001 - restoring the terminal is best-effort
                pass
            self._mouse_enabled = False
        if self._win_mouse and self._mode is not None:
            try:
                structures = self._structures
                handle = structures.kernel32.GetStdHandle(-10)
                structures.kernel32.SetConsoleMode(handle, self._mode)
            except Exception:  # noqa: BLE001 - restoring the terminal is best-effort
                pass
            self._win_mouse = False
            self._mode = None

    def _enable_windows_mouse(self) -> bool:
        try:
            structures = _WinStructures.build()
            self._structures = structures
            handle = structures.kernel32.GetStdHandle(-10)
            mode = structures.wintypes.DWORD()
            if not structures.kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return False
            self._mode = int(mode.value)
            wanted = (
                self._mode | _ENABLE_MOUSE_INPUT | _ENABLE_EXTENDED_FLAGS
            ) & ~_ENABLE_QUICK_EDIT_MODE
            # VT input is the mouse path Windows Terminal implements: reports
            # arrive as SGR sequences and give the app the wheel and clicks.
            # Legacy mouse records are cleared so they cannot pile up unread
            # behind the character stream the VT reader consumes.
            if structures.kernel32.SetConsoleMode(
                handle,
                (wanted & ~_ENABLE_MOUSE_INPUT)
                | _ENABLE_VIRTUAL_TERMINAL_INPUT,
            ):
                self._vt_input = True
                return True
            self._vt_input = False
            return bool(structures.kernel32.SetConsoleMode(handle, wanted))
        except Exception:  # noqa: BLE001 - no console, or an unsupported one
            return False

    def _poll_windows_mouse(self, timeout: float) -> MouseEvent | None:
        """Consume one pending mouse record, leaving key records untouched."""

        structures = self._structures
        if structures is None:
            return None
        kernel32 = structures.kernel32
        handle = kernel32.GetStdHandle(-10)
        record = structures.INPUT_RECORD()
        count = structures.wintypes.DWORD()
        try:
            if not kernel32.PeekConsoleInputW(
                handle, ctypes.byref(record), 1, ctypes.byref(count)
            ):
                return None
            if count.value == 0:
                return None
            while record.EventType != _KEY_EVENT:
                # A mouse, focus, or resize record is removed from the queue.
                # Key records are left for msvcrt so typed characters keep
                # their existing decoding.
                if not kernel32.ReadConsoleInputW(
                    handle, ctypes.byref(record), 1, ctypes.byref(count)
                ):
                    return None
                if record.EventType == _MOUSE_EVENT:
                    mouse = record.Event.MouseEvent
                    event, self._buttons = mouse_from_console(
                        int(mouse.dwButtonState),
                        int(mouse.dwEventFlags),
                        int(mouse.dwMousePosition.X) + 1,
                        int(mouse.dwMousePosition.Y) + 1,
                        self._buttons,
                    )
                    if event is not None:
                        return replace(event, cursor_row=self._cursor_row())
                if not kernel32.PeekConsoleInputW(
                    handle, ctypes.byref(record), 1, ctypes.byref(count)
                ) or count.value == 0:
                    return None
        except Exception:  # noqa: BLE001 - never break typing on mouse errors
            self._win_mouse = False
        return None

    def _cursor_row(self) -> int | None:
        if os.name == "nt":
            try:
                structures = self._structures or _WinStructures.build()
                self._structures = structures
                handle = structures.kernel32.GetStdHandle(-11)
                info = structures.CONSOLE_SCREEN_BUFFER_INFO()
                if not structures.kernel32.GetConsoleScreenBufferInfo(
                    handle, ctypes.byref(info)
                ):
                    return None
                return int(info.dwCursorPosition.Y) + 1
            except Exception:  # noqa: BLE001 - geometry is optional
                return None
        if self._fd is None or self._out_fd is None:
            return None
        try:
            os.write(self._out_fd, b"\x1b[6n")
        except OSError:
            return None
        deadline = time.monotonic() + 0.2
        data = b""
        while time.monotonic() < deadline:
            ready = select.select([self._fd], [], [], 0.01)[0]
            if not ready:
                continue
            chunk = os.read(self._fd, 1)
            if not chunk:
                return None
            data += chunk
            match = re.search(rb"\x1b\[(\d+);(\d+)R", data)
            if match:
                self._stash = data[match.end() :] + self._stash
                return int(match.group(1))
        self._stash = data + self._stash
        return None

    # ── Reading ─────────────────────────────────────────────────────────────

    def read(self, timeout: float = 0.05) -> Key | None:
        """Return one key or mouse event, or ``None`` when the timeout expires.

        A terminal resize is reported once as ``"resize"`` (checked before
        input, so an idle surface repaints promptly instead of showing a
        stale layout until the next keypress).
        """

        if self._closed:
            return None
        if self._poll_resize():
            return "resize"
        if os.name == "nt":
            return self._read_windows(timeout)
        return self._read_posix(timeout)

    def _poll_resize(self) -> bool:
        try:
            size = shutil.get_terminal_size()
            current = (size.columns, size.lines)
        except Exception:  # noqa: BLE001 - geometry is optional
            return False
        previous = self._last_size
        self._last_size = current
        # The first read only sets the baseline; later changes report once.
        return previous is not None and previous != current

    def _read_windows(self, timeout: float) -> Key | None:
        if self._vt_input:
            return self._read_windows_vt(timeout)
        import msvcrt

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if self._win_mouse:
                event = self._poll_windows_mouse(timeout)
                if event is not None:
                    # The wheel is reported, never applied to the console here:
                    # moving the viewport behind Rich's live display makes the
                    # next repaint snap the screen back to the prompt.
                    return event
            if msvcrt.kbhit():
                first = msvcrt.getwch()
                second = msvcrt.getwch() if first in ("\x00", "\xe0") else ""
                key = decode_windows_key(first, second)
                ctrl, alt = _windows_modifiers()
                if key in ("left", "right") and (ctrl or alt):
                    return f"{'ctrl' if ctrl else 'alt'}_{key}"
                if key in ("up", "down", "home", "end") and ctrl:
                    return f"ctrl_{key}"
                if key == "backspace" and ctrl:
                    return "ctrl_backspace"
                if alt and not ctrl and len(key) == 1 and key.isprintable():
                    return f"alt_{key.lower()}"
                if (
                    self._want_paste
                    and not second
                    and not ctrl
                    and not alt
                    and (key == "enter" or (len(key) == 1 and key.isprintable()))
                    and msvcrt.kbhit()
                ):
                    # More characters are already buffered: this is a paste,
                    # so its line breaks must stay text, not become Enter.
                    return self._collect_windows_burst(first)
                return key or None
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)

    def _read_windows_vt(self, timeout: float) -> Key | None:
        """Read a key or SGR mouse report from a VT-input console."""

        import msvcrt

        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            if msvcrt.kbhit():
                first = msvcrt.getwch()
                break
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.005)
        if first == "\x03":
            return "interrupt"
        if first in ("\x00", "\xe0"):
            # Some hosts still prefix extended keys this way.
            second = msvcrt.getwch() if msvcrt.kbhit() else ""
            return decode_windows_key(first, second) or None
        if first != "\x1b":
            key = decode_windows_key(first)
            if self._want_paste and (
                key == "enter" or (len(key) == 1 and key.isprintable())
            ) and msvcrt.kbhit():
                return self._collect_windows_burst(first)
            return key or None
        sequence = first
        gap = time.monotonic() + _ESCAPE_GAP_SECONDS
        while len(sequence) < 32:
            if not msvcrt.kbhit():
                if time.monotonic() >= gap:
                    break
                time.sleep(0.002)
                continue
            following = msvcrt.getwch()
            if not following:
                break
            sequence += following
            gap = time.monotonic() + _ESCAPE_GAP_SECONDS
            if sequence.startswith(_MOUSE_PREFIX):
                if following in "Mm":
                    break
            elif len(sequence) > 2 and "\x40" <= following <= "\x7e":
                break
        if sequence == _PASTE_START:
            return self._read_bracketed_paste_windows()
        event = decode_posix_key(sequence)
        if isinstance(event, MouseEvent):
            return self._windows_mouse(event)
        return event or None

    def _collect_windows_burst(self, first: str) -> PasteEvent:
        """Drain one buffered paste into a single block of text."""

        import msvcrt

        chars = [first]
        deadline = time.monotonic() + _BURST_MAX_SECONDS
        idle = time.monotonic() + _BURST_GAP_SECONDS
        while time.monotonic() < deadline:
            if not msvcrt.kbhit():
                if time.monotonic() >= idle:
                    break
                time.sleep(0.001)
                continue
            chars.append(msvcrt.getwch())
            idle = time.monotonic() + _BURST_GAP_SECONDS
        return PasteEvent(normalize_paste("".join(chars)))

    def _read_bracketed_paste_windows(self) -> PasteEvent:
        """Read ``text\x1b[201~`` after a ``\\x1b[200~`` marker."""

        import msvcrt

        chars: list[str] = []
        tail = ""
        marker = _PASTE_END
        deadline = time.monotonic() + _BURST_MAX_SECONDS
        idle = time.monotonic() + _PASTE_IDLE_SECONDS
        while time.monotonic() < deadline:
            if not msvcrt.kbhit():
                if time.monotonic() >= idle:
                    break
                time.sleep(0.002)
                continue
            char = msvcrt.getwch()
            chars.append(char)
            tail = (tail + char)[-len(marker) :]
            idle = time.monotonic() + _PASTE_IDLE_SECONDS
            if tail == marker:
                del chars[-len(marker) :]
                break
        return PasteEvent(normalize_paste("".join(chars)))

    def _windows_mouse(self, event: MouseEvent) -> MouseEvent:
        """Move a VT report into the console cursor's buffer coordinates.

        VT reports count visible rows; the cursor row used to anchor a painted
        block counts the whole buffer. Both must be in one space for a click to
        land on the row the user pointed at.
        """

        return replace(
            event,
            y=event.y + self._viewport_top(),
            cursor_row=self._cursor_row(),
        )

    def _viewport_top(self) -> int:
        """First visible buffer row on Windows (0 elsewhere)."""

        if os.name != "nt":
            return 0
        try:
            structures = self._structures or _WinStructures.build()
            self._structures = structures
            handle = structures.kernel32.GetStdHandle(-11)
            info = structures.CONSOLE_SCREEN_BUFFER_INFO()
            if not structures.kernel32.GetConsoleScreenBufferInfo(
                handle, ctypes.byref(info)
            ):
                return 0
            return max(0, int(info.srWindow.Top))
        except Exception:  # noqa: BLE001 - geometry is optional
            return 0

    def _read_posix(self, timeout: float) -> Key | None:
        if self._fd is None:
            return None
        if self._stash:
            data = self._stash
            self._stash = b""
            text = self._decoder.decode(data)
            return decode_posix_key(text) or None
        if not select.select([self._fd], [], [], max(0.0, timeout))[0]:
            return None
        data = os.read(self._fd, 1)
        if not data:
            return "interrupt"
        if data == b"\x1b":
            sequence = data
            while len(sequence) < 32 and select.select([self._fd], [], [], 0.02)[0]:
                following = os.read(self._fd, 1)
                if not following:
                    break
                sequence += following
                if sequence.startswith(b"\x1b[<"):
                    if following in b"Mm":
                        break
                elif len(sequence) > 2 and 0x40 <= following[0] <= 0x7E:
                    break
            if sequence == _PASTE_START_BYTES:
                return self._read_bracketed_paste_posix()
            event = decode_posix_key(sequence.decode("utf-8", errors="replace"))
            if isinstance(event, MouseEvent) and event.action == "wheel":
                # Standard terminals scroll with Shift+wheel while an
                # application owns mouse reporting; nothing portable to do here.
                return event
            return event or None
        text = self._decoder.decode(data)
        while not text:
            # A multi-byte UTF-8 character arrived in pieces. Keep the decoder
            # state and wait for the remaining bytes.
            if not select.select([self._fd], [], [], 0.05)[0]:
                return None
            text = self._decoder.decode(os.read(self._fd, 1))
        key = decode_posix_key(text)
        if self._want_paste and (
            key == "enter" or (len(key) == 1 and key.isprintable())
        ) and select.select([self._fd], [], [], 0)[0]:
            # A terminal without bracketed paste injects the whole block at
            # once; take it together so its line breaks stay text.
            return self._collect_posix_burst(key)
        return key or None

    def _collect_posix_burst(self, first: str) -> PasteEvent:
        """Drain one buffered paste into a single block of text."""

        assert self._fd is not None
        data = first.encode("utf-8")
        deadline = time.monotonic() + _BURST_MAX_SECONDS
        idle = time.monotonic() + _BURST_GAP_SECONDS
        while time.monotonic() < deadline:
            wait = min(idle, deadline) - time.monotonic()
            if wait <= 0 or not select.select([self._fd], [], [], wait)[0]:
                break
            chunk = os.read(self._fd, 4096)
            if not chunk:
                break
            data += chunk
            idle = time.monotonic() + _BURST_GAP_SECONDS
        return PasteEvent(normalize_paste(data.decode("utf-8", errors="replace")))

    def _read_bracketed_paste_posix(self) -> PasteEvent:
        """Read ``text\\x1b[201~`` after a ``\\x1b[200~`` marker."""

        assert self._fd is not None
        data = b""
        marker = _PASTE_END.encode("ascii")
        deadline = time.monotonic() + _BURST_MAX_SECONDS
        idle = time.monotonic() + _PASTE_IDLE_SECONDS
        while time.monotonic() < deadline:
            wait = min(idle, deadline) - time.monotonic()
            if wait <= 0 or not select.select([self._fd], [], [], wait)[0]:
                break
            chunk = os.read(self._fd, 4096)
            if not chunk:
                break
            data += chunk
            idle = time.monotonic() + _PASTE_IDLE_SECONDS
            end = data.find(marker)
            if end >= 0:
                data = data[:end]
                break
        return PasteEvent(normalize_paste(data.decode("utf-8", errors="replace")))


__all__ = [
    "Key",
    "KeyReader",
    "MOUSE_DISABLE",
    "MOUSE_ENABLE",
    "MouseEvent",
    "PASTE_DISABLE",
    "PASTE_ENABLE",
    "PasteEvent",
    "decode_mouse_sgr",
    "decode_posix_key",
    "decode_windows_key",
    "mouse_from_console",
    "normalize_paste",
]

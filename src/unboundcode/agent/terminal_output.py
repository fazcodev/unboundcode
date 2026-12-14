"""Hold console output while a full-screen view borrows the terminal.

The history view paints on the alternate screen. Agent output produced while it
is open would be written into that screen and would either corrupt the view or,
once the view closes, disappear with the alternate buffer. Swapping the
console's file for a bounded buffer keeps the turn running (no deadlock, no
stalled event loop) and appends the output in order when the view closes.

The proxy is deliberately small: it implements the write/flush part of the file
protocol Rich uses and forwards everything else to the real stream.
"""

from __future__ import annotations

import threading
from typing import IO

DEFAULT_LIMIT = 2_000_000


class BufferedOutput:
    """A writable stream that keeps Rich output until :meth:`drain`."""

    def __init__(self, stream: IO[str], limit: int = DEFAULT_LIMIT) -> None:
        self._stream = stream
        self._limit = max(1, limit)
        self._parts: list[str] = []
        self._size = 0
        self._dropped = 0
        self._lock = threading.Lock()

    @property
    def pending(self) -> bool:
        with self._lock:
            return bool(self._parts)

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def write(self, text: str) -> int:
        if not text:
            return 0
        with self._lock:
            if len(text) >= self._limit:
                text = text[-self._limit :]
            overflow = self._size + len(text) - self._limit
            while overflow > 0 and self._parts:
                head = self._parts.pop(0)
                cut = min(len(head), overflow)
                if cut < len(head):
                    self._parts.insert(0, head[cut:])
                self._size -= cut
                overflow -= cut
                self._dropped += cut
            self._parts.append(text)
            self._size += len(text)
            return len(text)

    def flush(self) -> None:
        """Nothing to flush: the text is held until the view closes."""

    def drain(self) -> None:
        """Write everything held to the real stream, in order."""

        with self._lock:
            parts = self._parts
            dropped = self._dropped
            self._parts = []
            self._size = 0
            self._dropped = 0
        if not parts and not dropped:
            return
        if dropped:
            self._stream.write(
                f"\n[{dropped} characters of output were dropped while the "
                "history view was open]\n"
            )
        for part in parts:
            self._stream.write(part)
        try:
            self._stream.flush()
        except Exception:  # noqa: BLE001 - a closed stream must not raise
            pass

    # ── Stream protocol ─────────────────────────────────────────────────────

    def isatty(self) -> bool:
        try:
            return bool(self._stream.isatty())
        except Exception:  # noqa: BLE001 - optional on non-file streams
            return False

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._stream.fileno()

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")

    @property
    def errors(self) -> str:
        return getattr(self._stream, "errors", "replace")

    def __getattr__(self, name: str) -> object:
        # Console.pager, clipboard helpers, and plugins may probe the file for
        # attributes this proxy does not model; the real stream answers them.
        return getattr(self._stream, name)


__all__ = ["BufferedOutput", "DEFAULT_LIMIT"]

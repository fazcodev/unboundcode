"""Background job drain for CLI-only sessions.

A CLI user has no long-running web or daemon process, so queued hosted
extraction and maintenance would otherwise wait for one. A session drains
ready jobs on a background thread, so the prompt never waits for the queue.
The lease still guarantees that a concurrent worker cannot run the same job
twice. A job interrupted at exit stays leased until its lease expires, and a
later process reclaims it.
"""

from __future__ import annotations

import threading
import time
from typing import Any

from unboundcode.service.worker_lock import current_owner


def drain_due(
    service: Any,
    *,
    session_store: Any | None = None,
    seconds: float = 2.0,
    stop: threading.Event | None = None,
) -> int:
    """Run ready jobs until none remain, the budget is spent, or ``stop`` is set."""

    if service is None:
        return 0
    try:
        if current_owner() is not None:
            return 0
    except Exception:  # noqa: BLE001 - a broken lock must not block a session
        return 0

    from unboundcode.memstore.worker import JobWorker

    worker = JobWorker(service, session_store=session_store)
    deadline = time.monotonic() + max(0.0, float(seconds))
    processed = 0
    while time.monotonic() < deadline:
        if stop is not None and stop.is_set():
            break
        try:
            result = worker.run_once()
        except Exception:  # noqa: BLE001 - one bad job never blocks a session
            break
        if result is None:
            break
        processed += 1
    return processed


class BackgroundDrain:
    """Drain ready jobs on a daemon thread owned by one session."""

    def __init__(
        self,
        service: Any,
        *,
        session_store: Any | None = None,
        seconds: float = 120.0,
    ) -> None:
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            args=(service, session_store, seconds),
            name="unboundcode-drain",
            daemon=True,
        )

    def start(self) -> None:
        self._thread.start()

    def _run(self, service: Any, session_store: Any | None, seconds: float) -> None:
        try:
            drain_due(
                service,
                session_store=session_store,
                seconds=seconds,
                stop=self._stop,
            )
        except Exception:  # noqa: BLE001 - the drain is advisory
            pass

    def stop(self, timeout: float = 3.0) -> None:
        """Ask the drain to stop after its current job, and wait briefly for it."""

        self._stop.set()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)


def start_background_drain(
    service: Any,
    *,
    session_store: Any | None = None,
    seconds: float = 120.0,
) -> BackgroundDrain | None:
    """Start draining without waiting. Returns None when another process owns the worker."""

    if service is None:
        return None
    try:
        if current_owner() is not None:
            return None
    except Exception:  # noqa: BLE001
        return None
    handle = BackgroundDrain(service, session_store=session_store, seconds=seconds)
    handle.start()
    return handle


def stop_background_drain(handle: BackgroundDrain | None, timeout: float = 3.0) -> None:
    if handle is not None:
        handle.stop(timeout)

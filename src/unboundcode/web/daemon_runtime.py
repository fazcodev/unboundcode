"""In-process autonomous daemon used by the dashboard.

The web lifespan already owns the memory worker, so a daemon started from the
dashboard must not acquire ``worker.lock``, start a second worker, write the
standalone PID/state files, or install process signal handlers. This module
owns that task's lifetime, including the same bounded restart policy as the
standalone supervisor.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_task: asyncio.Task | None = None
_stop: asyncio.Event | None = None
_state = "stopped"
_restarts = 0
_last_error: str | None = None
_lock = asyncio.Lock()


def running() -> bool:
    return _task is not None and not _task.done()


def _consume_stop_request() -> bool:
    """Return True when a stop request file existed, and remove it."""

    from unboundcode.service.supervisor import STATE_DIR

    path = STATE_DIR / "stop"
    try:
        if not path.exists():
            return False
        path.unlink()
    except OSError:
        return False
    return True


def status() -> dict[str, Any]:
    return {
        "state": _state if running() else ("failed" if _state == "failed" else "stopped"),
        "running": running(),
        "pid": None,
        "inprocess": True,
        "restarts": _restarts,
        "last_error": _last_error,
    }


async def _supervise() -> None:
    global _state, _restarts, _last_error
    from rich.console import Console

    from unboundcode.autonomous import daemon as daemon_module
    from unboundcode.autonomous.daemon import AgentDaemon
    from unboundcode.service.supervisor import RestartPolicy

    # The server console may be a legacy Windows code page that cannot encode
    # the daemon's emoji; web logging is the operator's output path anyway.
    daemon_module.console = Console(quiet=True)
    policy = RestartPolicy()
    assert _stop is not None
    while not _stop.is_set():
        daemon = AgentDaemon(
            Path.cwd(),
            owns_worker=False,
            write_state=False,
        )
        _state = "running"
        try:
            await daemon.run()
        except asyncio.CancelledError:
            return
        except Exception as error:  # noqa: BLE001 - keep the dashboard alive
            _last_error = f"{type(error).__name__}: {error}"[:500]
            logger.exception("in-process daemon failed")
        if _stop.is_set():
            return
        if _consume_stop_request():
            # A local stop request (`agent stop` or the dashboard stop) ends
            # the daemon on purpose. Restarting here would undo that request.
            _state = "stopped"
            return
        _restarts = policy.restarts
        delay = policy.record_failure()
        if delay is None:
            _state = "failed"
            _last_error = "daemon exited 6 times in 10 minutes; restart stopped"
            logger.error(_last_error)
            return
        _state = "backoff"
        try:
            await asyncio.wait_for(_stop.wait(), timeout=delay)
            return
        except asyncio.TimeoutError:
            pass
        except asyncio.CancelledError:
            return


async def start() -> dict[str, Any]:
    """Start one supervised daemon task beside the web worker."""

    global _task, _stop, _state, _restarts, _last_error
    async with _lock:
        if running():
            return {**status(), "started": False}
        # A request left over from an earlier stop must not end a new daemon.
        _consume_stop_request()
        _stop = asyncio.Event()
        _state = "starting"
        _restarts = 0
        _last_error = None
        _task = asyncio.create_task(_supervise())
        return {**status(), "started": True, "state": "starting"}


async def stop(*, timeout: float | None = None) -> dict[str, Any]:
    """Cancel the in-process daemon and run its graceful shutdown."""

    global _task, _state
    async with _lock:
        if timeout is None:
            # Match the standalone supervisor: the grace is configurable.
            from unboundcode.service.supervisor import _stop_grace_seconds

            timeout = _stop_grace_seconds()
        task = _task
        if task is None:
            _state = "stopped"
            return {**status(), "stopped": True}
        if _stop is not None:
            _stop.set()
        # Ask the daemon to stop through the local stop file (the same file
        # `agent stop` writes; a remote chat /kill is refused under Plan D1),
        # then give it the full grace period. Only a task that misses that
        # deadline is cancelled; that cancellation is the force in-process.
        try:
            from unboundcode.service.supervisor import DaemonSupervisor

            DaemonSupervisor().request_stop()
        except Exception:  # noqa: BLE001 - cancellation below still stops it
            pass
        forced = False
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
        except asyncio.CancelledError:
            done = set()
        if not done:
            forced = True
            task.cancel()
            try:
                await asyncio.wait({task}, timeout=2.0)
            except asyncio.CancelledError:
                pass
        if not task.done():
            # Shutdown is still finishing in the background. Keep the handle
            # so a second in-process daemon cannot start beside it.
            _state = "stopping"
            return {**status(), "stopped": False, "forced": forced}
        _task = None
        _state = "stopped"
        return {**status(), "stopped": True, "forced": forced}

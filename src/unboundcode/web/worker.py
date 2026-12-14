"""The dashboard's handle on the one preferred memory worker.

The lease-based job queue is what prevents duplicate work. This module only
decides which process holds the preferred ``worker.lock``; a route may wake the
worker, never claim or run a job itself.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from unboundcode.service.worker_lock import (
    OWNER_WEB,
    WorkerAlreadyRunning,
    acquire_worker,
    current_owner,
    release_worker,
)

logger = logging.getLogger(__name__)

_worker: Any | None = None
_service: Any | None = None
_owner: dict[str, Any] | None = None


def start(owner: str = OWNER_WEB) -> bool:
    """Start the in-process worker; repeated calls are idempotent.

    Returns ``False`` when another live process owns the lock, which is not an
    error: that process runs the worker and this dashboard just reports it.
    """

    global _worker, _service, _owner
    if _worker is not None:
        return True
    try:
        record = acquire_worker(owner)
    except WorkerAlreadyRunning as busy:
        # Do not treat another process's owner record as our own; stop() must
        # never delete a lock this process did not acquire.
        _owner = None
        logger.info(
            "memory worker stays with %s (pid %s)",
            busy.owner.get("owner"),
            busy.owner.get("pid"),
        )
        return False
    except Exception as error:  # noqa: BLE001 - the dashboard still serves reads
        logger.warning("could not take the memory worker lock: %s", error)
        return False

    # Record ownership before constructing the worker. If construction or
    # start-up fails, stop() can release exactly this process's lock instead
    # of leaving a live PID owning a worker that does not exist.
    _owner = record
    try:
        from unboundcode.memstore.worker import JobWorker
        from unboundcode.runtime import build_memory_service
        from unboundcode.sessions.manager import SessionStore

        _service = build_memory_service(project_path=Path.cwd())
        _worker = JobWorker(_service, session_store=SessionStore())
        _worker.start()
        return True
    except Exception as error:  # noqa: BLE001 - the dashboard still serves reads
        logger.warning("memory worker did not start: %s", error)
        stop()
        return False


def stop() -> None:
    global _worker, _service, _owner
    if _worker is not None:
        try:
            _worker.stop()
        except Exception:  # noqa: BLE001 - shutdown is best-effort
            pass
        _worker = None
    if _service is not None:
        try:
            _service.close()
        except Exception:  # noqa: BLE001
            pass
        _service = None
    if _owner is not None:
        release_worker(
            str(_owner.get("owner") or OWNER_WEB),
            pid=int(_owner.get("pid") or 0),
        )
    _owner = None


def wake() -> bool:
    """Wake the worker if this process owns one."""

    if _worker is None:
        return False
    try:
        _worker.wake()
        return True
    except Exception:  # noqa: BLE001
        return False


def running() -> bool:
    return _worker is not None


def owner() -> dict[str, Any] | None:
    if _worker is not None and _owner is not None:
        return _owner
    return current_owner()


def owner_label() -> str:
    holder = owner()
    if not holder:
        return "none"
    return str(holder.get("owner") or "unknown")


def queue_depth() -> int:
    """Waiting and running jobs in the shared queue.

    The count is read from the database, so it is right even when another
    process owns the worker.
    """

    try:
        from unboundcode.config import get_settings
        from unboundcode.memstore.jobs import count_open_jobs

        return count_open_jobs(get_settings().memory.db_path)
    except Exception:  # noqa: BLE001 - a health check must not fail on a count
        return 0


def memory_ok() -> bool:
    return _service is not None

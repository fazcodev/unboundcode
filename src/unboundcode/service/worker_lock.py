"""One preferred memory-worker owner across processes.

The job queue is lease-based, so correctness does not depend on this lock: two
workers may run, but they can never own the same job. The lock exists so a
dashboard, daemon, and CLI session do not each start a long-lived worker.

Ownership is an operating-system lock on the lock file, held for as long as the
owning process runs. The operating system releases that lock when the process
exits or crashes, so no leftover file has to be guessed about or replaced. That
removes the old race between checking a dead owner and replacing its file.

The JSON in the file names the owner for display (`status`, the dashboard). It
is not what decides ownership. Only the OS lock does.
"""

from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.worktrees.lock import process_start_time

OWNER_WEB = "web"
OWNER_DAEMON = "daemon"
OWNER_CLI = "cli"

# Windows locks a byte far past the JSON text, so other programs can still read
# the owner record while the lock is held. POSIX locks are advisory and need no offset.
_WINDOWS_LOCK_OFFSET = 1 << 20

# Lock files this process holds, kept open so the OS keeps the lock.
_HELD: dict[str, int] = {}


class WorkerAlreadyRunning(RuntimeError):
    """Another live process already owns the preferred worker."""

    code = "WORKER_ALREADY_RUNNING"

    def __init__(self, owner: dict[str, Any] | None):
        self.owner = owner or {}
        label = self.owner.get("owner") or "another process"
        pid = self.owner.get("pid", "?")
        super().__init__(f"Memory worker is already owned by {label} (pid {pid})")


def default_path() -> Path:
    return Path.home() / ".unboundcode" / "worker.lock"


def _key(path: Path) -> str:
    return str(path.resolve())


def _read(path: Path) -> dict[str, Any] | None:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _try_os_lock(descriptor: int) -> bool:
    """Take the exclusive OS lock without waiting. True when it was taken."""

    if os.name == "nt":
        import msvcrt

        os.lseek(descriptor, _WINDOWS_LOCK_OFFSET, os.SEEK_SET)
        try:
            msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    import fcntl

    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _release_os_lock(descriptor: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(descriptor, _WINDOWS_LOCK_OFFSET, os.SEEK_SET)
            msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(descriptor, fcntl.LOCK_UN)
    except OSError:
        pass


def _open_lock_file(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


def read_owner(path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the recorded owner text. It may be stale; use current_owner for truth."""

    return _read(Path(path) if path else default_path())


def current_owner(path: str | Path | None = None) -> dict[str, Any] | None:
    """Return the live owner, or ``None`` when no process holds the lock.

    Asks the operating system directly, so a crashed owner never looks alive.
    """

    lock_path = Path(path) if path else default_path()
    if not lock_path.exists():
        return None
    try:
        descriptor = os.open(lock_path, os.O_RDWR)
    except OSError:
        return None
    try:
        if _try_os_lock(descriptor):
            _release_os_lock(descriptor)
            return None
        # Someone holds it. The record can be empty for a moment while the owner writes it.
        return _read(lock_path) or {}
    finally:
        os.close(descriptor)


def acquire_worker(
    owner: str,
    *,
    path: str | Path | None = None,
    pid: int | None = None,
) -> dict[str, Any]:
    """Take the preferred-worker lock or raise :class:`WorkerAlreadyRunning`."""

    lock_path = Path(path) if path else default_path()
    descriptor = _open_lock_file(lock_path)
    if not _try_os_lock(descriptor):
        os.close(descriptor)
        raise WorkerAlreadyRunning(_read(lock_path))

    proc = int(pid or os.getpid())
    body = {
        "owner": str(owner),
        "pid": proc,
        "host": socket.gethostname(),
        "process_started_at": process_start_time(proc),
        "acquired_at": time.time(),
    }
    os.ftruncate(descriptor, 0)
    os.lseek(descriptor, 0, os.SEEK_SET)
    os.write(descriptor, json.dumps(body, sort_keys=True).encode("utf-8"))
    restrict_to_owner(lock_path)
    _HELD[_key(lock_path)] = descriptor
    return body


def release_worker(
    owner: str | None = None,
    *,
    path: str | Path | None = None,
    pid: int | None = None,
) -> None:
    """Release the lock, but only if this process holds it.

    A process never releases a lock it did not take, so a stray call cannot
    free another program's worker.
    """

    lock_path = Path(path) if path else default_path()
    key = _key(lock_path)
    descriptor = _HELD.get(key)
    if descriptor is None:
        return
    holder = _read(lock_path) or {}
    if owner is not None and holder.get("owner") != owner:
        return
    if pid is not None and int(holder.get("pid") or -1) != int(pid):
        return
    _HELD.pop(key, None)
    try:
        os.ftruncate(descriptor, 0)
    except OSError:
        pass
    _release_os_lock(descriptor)
    os.close(descriptor)

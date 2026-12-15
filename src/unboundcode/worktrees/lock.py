"""Cross-process single-writer lock for one checkout.

The lock file lives outside the repository so it never pollutes ``git status``.
It is reentrant only along the same task/call chain; sibling asyncio tasks in
one process serialize on an in-process lock before touching the file.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import os
import socket
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.worktrees.paths import canonical_checkout_root, path_key, worktree_id

_WINDOWS = sys.platform == "win32"
_STALE_AFTER_SECONDS = 6 * 60 * 60

# key -> (owner task/thread token, nesting depth)
_OWNED: contextvars.ContextVar[dict[str, tuple[object, int]]] = contextvars.ContextVar(
    "unboundcode_checkout_lock_owned", default={}
)
_PROCESS_LOCKS: dict[int, dict[str, asyncio.Lock]] = {}
_PROCESS_LOCKS_GUARD = threading.Lock()

# Tokens of locks this process currently holds. A lock file on this host whose
# pid is ours but whose token is not in this set is an orphan: a previous
# release failed to unlink it (Windows handle lag) and the "live pid" rule
# would otherwise treat it as a live writer forever, wedging the checkout.
_LIVE_TOKENS: set[str] = set()
_LIVE_TOKENS_GUARD = threading.Lock()


def _register_token(token: str) -> None:
    with _LIVE_TOKENS_GUARD:
        _LIVE_TOKENS.add(token)


def _unregister_token(token: str) -> None:
    with _LIVE_TOKENS_GUARD:
        _LIVE_TOKENS.discard(token)


def _token_live(token: object) -> bool:
    if not isinstance(token, str):
        return False
    with _LIVE_TOKENS_GUARD:
        return token in _LIVE_TOKENS

# Checkout keys whose owner already holds the checkout lock for a longer
# operation (the serialized swarm fallback). This is deliberately a ContextVar
# so only child tasks spawned by the owner inherit the bypass.
_BYPASS: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "unboundcode_checkout_lock_bypass", default=frozenset()
)


def begin_checkout_bypass(checkout_root: str | Path) -> contextvars.Token:
    """Let the current context skip re-locking an already-held checkout."""
    key = path_key(canonical_checkout_root(checkout_root))
    return _BYPASS.set(_BYPASS.get() | {key})


def end_checkout_bypass(token: contextvars.Token) -> None:
    _BYPASS.reset(token)


class CheckoutBusy(RuntimeError):
    """The checkout is held by another writer."""

    code = "WORKTREE_BUSY"

    def __init__(self, root: Path, holder: dict[str, Any] | None, timeout: float):
        self.root = root
        self.holder = holder or {}
        self.timeout = timeout
        detail = ""
        hint = ""
        if self.holder:
            pid = self.holder.get("pid", "?")
            detail = (
                f" (pid {pid}, "
                f"purpose {self.holder.get('purpose', '?')})"
            )
            # A genuinely live holder cannot be taken over by design. The
            # common cause is a stuck leftover shell from a timed-out tool
            # call; say so in the error itself so the caller does not have
            # to search memory (or guess) for the recovery step.
            if isinstance(pid, int) and pid > 0 and _pid_alive(pid):
                if _WINDOWS:
                    hint = (
                        f" If pid {pid} is a stuck leftover shell, kill it "
                        f"from an outside terminal: taskkill /F /PID {pid}."
                    )
                else:
                    hint = (
                        f" If pid {pid} is a stuck leftover shell, kill it "
                        f"from an outside terminal: kill -9 {pid}."
                    )
        super().__init__(f"Checkout is busy after {timeout:g}s{detail}.{hint}")


def _event_loop() -> asyncio.AbstractEventLoop:
    return asyncio.get_running_loop()


def _process_lock(key: str) -> asyncio.Lock:
    loop = _event_loop()
    loop_id = id(loop)
    with _PROCESS_LOCKS_GUARD:
        locks = _PROCESS_LOCKS.setdefault(loop_id, {})
        return locks.setdefault(key, asyncio.Lock())


def _read_holder(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if _WINDOWS:
        return _windows_pid_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def pid_alive(pid: int) -> bool:
    """Public cross-platform liveness check.

    On Windows this uses OpenProcess/GetExitCodeProcess; ``os.kill(pid, 0)``
    terminates the target process there and must never be used for a check.
    """

    return _pid_alive(pid)


def process_start_time(pid: int) -> float | None:
    """Return the target process start time (epoch seconds), if available.

    A PID alone is not a stable identity: Windows and POSIX both reuse PIDs.
    Recording the start time lets a lock or PID file detect that the recorded
    PID now belongs to a different process.
    """

    if pid <= 0:
        return None
    if _WINDOWS:
        return _windows_process_start_time(pid)
    if sys.platform == "darwin":
        return _darwin_process_start_time(pid)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return None
    # Field 22 is starttime in clock ticks after the executable name, which may
    # contain spaces and parentheses.
    try:
        fields = stat[stat.rindex(")") + 2 :].split()
        ticks = float(fields[19])
        hertz = float(os.sysconf("SC_CLK_TCK"))
        boot_time = None
        try:
            for line in Path("/proc/stat").read_text(encoding="utf-8").splitlines():
                if line.startswith("btime "):
                    boot_time = float(line.split()[1])
                    break
        except (OSError, ValueError):
            boot_time = None
        if boot_time is None:
            return None
        return boot_time + ticks / hertz
    except (ValueError, IndexError, OSError, AttributeError):
        return None


def _darwin_process_start_time(pid: int) -> float | None:
    """Process start time on macOS via `ps` (no /proc there).

    `ps -o lstart=` prints e.g. "Mon Dec 15 04:00:00 2026" in local time.
    Returns epoch seconds, or None when unavailable — callers treat None
    as "no start-time identity", never as proof of death.
    """
    import subprocess
    from datetime import datetime

    try:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    text = (completed.stdout or "").strip()
    if completed.returncode != 0 or not text:
        return None
    for fmt in ("%a %b %d %H:%M:%S %Y", "%a %b %e %H:%M:%S %Y"):
        try:
            return datetime.strptime(text, fmt).timestamp()
        except ValueError:
            continue
    return None


if _WINDOWS:  # pragma: no cover - exercised on Windows
    import ctypes
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    _kernel32.GetProcessTimes.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME),
    ]
    _kernel32.GetProcessTimes.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _STILL_ACTIVE = 259

    def _windows_process_start_time(pid: int) -> float | None:
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            created = wintypes.FILETIME()
            exited = wintypes.FILETIME()
            kernel = wintypes.FILETIME()
            user = wintypes.FILETIME()
            if not _kernel32.GetProcessTimes(
                handle,
                ctypes.byref(created),
                ctypes.byref(exited),
                ctypes.byref(kernel),
                ctypes.byref(user),
            ):
                return None
            ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
            # FILETIME is 100-ns intervals since 1601-01-01.
            return ticks / 10_000_000 - 11_644_473_600
        finally:
            _kernel32.CloseHandle(handle)

    def _windows_pid_alive(pid: int) -> bool:
        handle = _kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            # Access denied means the process exists but we cannot inspect it.
            return ctypes.get_last_error() == 5
        try:
            code = wintypes.DWORD()
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == _STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)

else:  # pragma: no cover - POSIX
    def _windows_pid_alive(pid: int) -> bool:
        return False

    def _windows_process_start_time(pid: int) -> float | None:
        return None


def _is_stale(holder: dict[str, Any] | None, *, path: Path | None = None) -> bool:
    if holder is None:
        # A partially written or truncated lock file is stale.
        try:
            return path is not None and time.time() - path.stat().st_mtime > 30
        except OSError:
            return True
    created = holder.get("created_at")
    try:
        age = time.time() - float(created)
    except (TypeError, ValueError):
        age = _STALE_AFTER_SECONDS + 1
    host = holder.get("host")
    pid = holder.get("pid")
    if host == socket.gethostname() and isinstance(pid, int):
        # Orphan from this process: the pid is us, but no live lock in this
        # process carries that token. A previous release failed to unlink
        # the file (Windows handle lag) — without this check the wedged
        # file blocks the checkout until the process exits.
        if pid == os.getpid() and not _token_live(holder.get("token")):
            return True
        # PID reuse: the recorded start time no longer matches the process
        # now owning this pid, so the original writer is gone.
        started = holder.get("started_at")
        if isinstance(started, (int, float)):
            current = process_start_time(pid)
            if current is not None and abs(current - float(started)) > 2.0:
                return True
        # A live PID on this host is a live writer regardless of age. The age
        # rule is only a fallback when liveness cannot be checked (another
        # host, missing pid, or an unreadable body), or when the pid is dead.
        return not _pid_alive(pid)
    if age > _STALE_AFTER_SECONDS:
        return True
    return False


def _same_holder(
    current: dict[str, Any] | None, expected: dict[str, Any] | None
) -> bool:
    """True when *current* is still the body that was judged stale."""
    if expected is None:
        return current is None
    if current is None:
        return False
    return all(
        current.get(key) == expected.get(key)
        for key in ("token", "pid", "created_at")
    )


def _takeover(path: Path, expected: dict[str, Any] | None) -> bool:
    """Delete a stale lock only when it is still the body we judged stale.

    Two waiters can read the same dead holder. A plain unlink lets the second
    waiter delete the first waiter's fresh lock, after which both hold it. The
    O_EXCL guard file serializes the read-compare-delete sequence, and the
    identity check makes a waiter that lost the race leave the new lock alone.
    """
    guard = path.with_name(path.name + ".takeover")
    try:
        fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
            # A crash while holding the guard must not block takeover forever.
            if time.time() - guard.stat().st_mtime > 30:
                guard.unlink(missing_ok=True)
        except OSError:
            pass
        return False
    except OSError:
        return False
    try:
        current = _read_holder(path)
        if not _same_holder(current, expected):
            return False
        # §W3: an empty lock just created by the winning waiter is fresh, not
        # stale. Re-check before deleting it, not only the body identity.
        if not _is_stale(current, path=path):
            return False
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            return False
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass
        try:
            guard.unlink(missing_ok=True)
        except OSError:
            pass


class CheckoutLock:
    """Serialize writers to one checkout root.

    Usage::

        async with CheckoutLock(checkout):
            await do_write()
    """

    def __init__(
        self,
        checkout_root: str | Path,
        *,
        timeout: float = 30.0,
        lock_dir: str | Path | None = None,
        purpose: str = "",
        poll_interval: float = 0.05,
    ) -> None:
        self.root = canonical_checkout_root(checkout_root)
        self.timeout = max(0.0, float(timeout))
        self.poll_interval = max(0.01, float(poll_interval))
        self.purpose = purpose
        self.id = worktree_id(self.root)
        base = Path(lock_dir) if lock_dir is not None else Path.home() / ".unboundcode" / "locks"
        self.lock_dir = Path(base)
        self.path = self.lock_dir / f"{self.id}.lock"
        self._token = uuid.uuid4().hex
        self._depth = 0
        self._file_owned = False
        self._process_lock: asyncio.Lock | None = None

    @property
    def held(self) -> bool:
        return self._depth > 0

    async def acquire(self) -> "CheckoutLock":
        if self._depth:
            self._depth += 1
            return self

        key = path_key(self.root)
        if key in _BYPASS.get():
            self._depth = 1
            return self
        owned = _OWNED.get()
        current = asyncio.current_task()
        entry = owned.get(key)
        if entry is not None and entry[0] is current:
            updated = dict(owned)
            updated[key] = (entry[0], entry[1] + 1)
            _OWNED.set(updated)
            self._depth = 1
            return self

        process_lock = _process_lock(key)
        # asyncio.timeout (not wait_for): on 3.11 wait_for can swallow an
        # external cancellation when the inner acquire finishes at the same
        # moment, letting a cancelled caller proceed as if it held the lock.
        try:
            async with asyncio.timeout(self.timeout):
                await process_lock.acquire()
        except TimeoutError as error:
            raise CheckoutBusy(self.root, _read_holder(self.path), self.timeout) from error

        try:
            await self._acquire_file()
        except BaseException:
            process_lock.release()
            raise

        self._process_lock = process_lock
        updated = dict(_OWNED.get())
        updated[key] = (current, 1)
        _OWNED.set(updated)
        self._depth = 1
        return self

    async def _acquire_file(self) -> None:
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.lock_dir)

        deadline = time.monotonic() + self.timeout
        while True:
            try:
                handle = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                holder = _read_holder(self.path)
                if _is_stale(holder, path=self.path) and _takeover(
                    self.path, holder
                ):
                    continue
                if time.monotonic() >= deadline:
                    raise CheckoutBusy(self.root, holder, self.timeout)
                await asyncio.sleep(self.poll_interval)
                continue

            body = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_at": time.time(),
                "started_at": process_start_time(os.getpid()),
                "purpose": self.purpose,
                "root": str(self.root),
                "token": self._token,
            }
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump(body, stream, separators=(",", ":"))
                    stream.flush()
                    os.fsync(stream.fileno())
                restrict_to_owner(self.path)
            except BaseException:
                _takeover(self.path, body)
                raise
            _register_token(self._token)
            self._file_owned = True
            return

    def acquire_sync(self, timeout: float | None = None) -> bool:
        """Blocking acquisition for startup recovery, which has no event loop.

        Returns ``False`` when the checkout is held by another writer. The file
        lock is the cross-process guard; the asyncio process lock is not used
        here because recovery runs synchronously from a store constructor.
        """
        if self._depth:
            self._depth += 1
            return True
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.lock_dir)
        deadline = time.monotonic() + (
            self.timeout if timeout is None else max(0.0, float(timeout))
        )
        while True:
            try:
                handle = os.open(
                    self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
                )
            except FileExistsError:
                holder = _read_holder(self.path)
                if _is_stale(holder, path=self.path) and _takeover(
                    self.path, holder
                ):
                    continue
                if time.monotonic() >= deadline:
                    return False
                time.sleep(self.poll_interval)
                continue
            except OSError:
                return False
            body = {
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "created_at": time.time(),
                "started_at": process_start_time(os.getpid()),
                "purpose": self.purpose,
                "root": str(self.root),
                "token": self._token,
            }
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as stream:
                    json.dump(body, stream, separators=(",", ":"))
                    stream.flush()
                    os.fsync(stream.fileno())
                restrict_to_owner(self.path)
            except BaseException:
                _takeover(self.path, body)
                return False
            _register_token(self._token)
            self._file_owned = True
            self._depth = 1
            return True

    def release_sync(self) -> None:
        """Release a lock taken with :meth:`acquire_sync`."""
        if self._depth > 1:
            self._depth -= 1
            return
        self._depth = 0
        if self._file_owned:
            self._remove_own_file()
            self._file_owned = False
        _unregister_token(self._token)

    async def release(self) -> None:
        if self._depth <= 0:
            return
        self._depth -= 1
        if self._depth:
            return

        key = path_key(self.root)
        owned = dict(_OWNED.get())
        entry = owned.get(key)
        if entry is not None:
            if entry[1] > 1:
                owned[key] = (entry[0], entry[1] - 1)
            else:
                owned.pop(key, None)
            _OWNED.set(owned)

        if self._file_owned:
            self._remove_own_file()
            self._file_owned = False
        _unregister_token(self._token)
        if self._process_lock is not None:
            if self._process_lock.locked():
                self._process_lock.release()
            self._process_lock = None

    def _remove_own_file(self) -> None:
        holder = _read_holder(self.path)
        if holder is not None and holder.get("token") != self._token:
            # Somebody took over after a long stall; never remove their lock.
            return
        # §W3: Windows keeps a handle open briefly after a reader closes;
        # retry the unlink instead of leaving a live lock file that blocks
        # this checkout until the process exits. 0.5s proved too short under
        # load (antivirus/indexer handles), so retry for up to 5s. If the
        # unlink still fails, the orphan self-heal in _is_stale (token not
        # live in this process) lets the next acquirer take over.
        deadline = time.monotonic() + 5.0
        while True:
            try:
                self.path.unlink()
                break
            except FileNotFoundError:
                break
            except OSError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.05)

    async def __aenter__(self) -> "CheckoutLock":
        return await self.acquire()

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()

"""Single-process open lock for one saved session.

A session transcript is append-only JSONL, which tolerates concurrent
writers at the byte level — but two live agents on one session diverge
their in-memory caches (seq anchors, compaction cuts) and interleave
turns confusingly. This lock refuses to open a session that another
live process already has open, through either entry point: ``--session``
at startup and ``/sessions`` inside a running chat.

Protocol mirrors ``worktrees.lock``: an O_EXCL lock file beside the
session JSONL carrying pid + process start time + a random token.
Stale holders (dead pid, reused pid, orphaned token from this process)
are taken over under a guard file; release only ever removes our own
token's file. Locks are released at process exit via ``atexit``.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_to_owner
from unboundcode.sessions.manager import SessionKey
from unboundcode.worktrees.lock import pid_alive, process_start_time

_HELD: dict[str, "SessionOpenHandle"] = {}
_HELD_GUARD = threading.Lock()
_ATEXIT_REGISTERED = False


class SessionBusy(RuntimeError):
    """The session is already open in another live process."""

    def __init__(self, key: SessionKey, holder: dict[str, Any] | None):
        self.key = key
        self.holder = holder or {}
        pid = self.holder.get("pid", "?")
        super().__init__(
            f"Session {key.session_id} is already open in another terminal "
            f"(pid {pid}). Close that terminal first, or start a new session."
        )


def _register(handle: "SessionOpenHandle") -> None:
    global _ATEXIT_REGISTERED
    with _HELD_GUARD:
        _HELD[str(handle.key)] = handle
        if not _ATEXIT_REGISTERED:
            atexit.register(_release_all)
            _ATEXIT_REGISTERED = True


def _unregister(key_str: str) -> None:
    with _HELD_GUARD:
        _HELD.pop(key_str, None)


def _release_all() -> None:
    with _HELD_GUARD:
        handles = list(_HELD.values())
    for handle in handles:
        handle.release()


def _read_holder(path: Path) -> dict[str, Any] | None:
    try:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _is_stale(holder: dict[str, Any] | None, path: Path) -> bool:
    if holder is None:
        # Partially written file: stale only once it stops changing.
        try:
            return time.time() - path.stat().st_mtime > 30
        except OSError:
            return True
    pid = holder.get("pid")
    if holder.get("host") == socket.gethostname() and isinstance(pid, int):
        # Orphan from this process: our pid but no live handle carries
        # this token (a previous release failed to unlink).
        if pid == os.getpid():
            with _HELD_GUARD:
                ours = _HELD.get(str(holder.get("key") or ""))
            if ours is None or ours.token != holder.get("token"):
                return True
            return False
        started = holder.get("started_at")
        if isinstance(started, (int, float)):
            current = process_start_time(pid)
            if current is not None and abs(current - float(started)) > 2.0:
                return True  # pid reused by an unrelated process
        return not pid_alive(pid)
    # Another host (shared sessions dir) or unreadable identity: age rule.
    try:
        return time.time() - float(holder.get("created_at")) > 6 * 60 * 60
    except (TypeError, ValueError):
        return True


def _same_holder(current: dict[str, Any] | None, expected: dict[str, Any] | None) -> bool:
    if expected is None:
        return current is None
    if current is None:
        return False
    return all(
        current.get(field) == expected.get(field)
        for field in ("token", "pid", "created_at")
    )


def _takeover(path: Path, expected: dict[str, Any] | None) -> bool:
    """Delete a stale lock only if it is still the body judged stale."""
    guard = path.with_name(path.name + ".takeover")
    try:
        fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        try:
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
        if not _is_stale(current, path):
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


class SessionOpenHandle:
    """One process's open claim on a session. Release is idempotent."""

    def __init__(self, key: SessionKey, path: Path, token: str):
        self.key = key
        self.path = path
        self.token = token
        self._released = False

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        _unregister(str(self.key))
        holder = _read_holder(self.path)
        if holder is not None and holder.get("token") != self.token:
            return  # taken over by someone else; never remove theirs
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


def lock_path_for(sessions_dir: Path, key: SessionKey) -> Path:
    return sessions_dir / f"{key.filename}.open.lock"


def open_holder(sessions_dir: Path, key: SessionKey) -> dict[str, Any] | None:
    """The live holder body for ``key``, or None when free/stale.

    Used by the session browser to annotate busy sessions; never raises.
    """

    path = lock_path_for(sessions_dir, _normalize_key(sessions_dir, key))
    holder = _read_holder(path)
    if holder is None or _is_stale(holder, path):
        return None
    return holder


def _normalize_key(sessions_dir: Path, key: SessionKey) -> SessionKey:
    """Resolve the shorthand agent id to the agent that owns the file.

    ``SessionKey.parse`` defaults a bare id to agent ``main``, but chat
    sessions live under ``unboundcode`` — claiming ``main_<id>`` would
    lock a phantom file while the real ``unboundcode_<id>`` lock stays
    free for a second terminal. When the unboundcode session file exists,
    it is the real owner.
    """

    if key.agent_id == "main":
        real = SessionKey(agent_id="unboundcode", session_id=key.session_id)
        if (sessions_dir / real.filename).exists():
            return real
    return key


def acquire_session_open(sessions_dir: Path, key: SessionKey) -> SessionOpenHandle:
    """Claim ``key`` for this process, or raise :class:`SessionBusy`.

    Re-entry in the same process (a switch back, subagents sharing the
    store) returns the existing handle.
    """

    key = _normalize_key(sessions_dir, key)
    key_str = str(key)
    with _HELD_GUARD:
        existing = _HELD.get(key_str)
    if existing is not None and not existing._released:
        return existing

    path = lock_path_for(sessions_dir, key)
    sessions_dir.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex
    deadline = time.monotonic() + 5.0
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            holder = _read_holder(path)
            if _is_stale(holder, path) and _takeover(path, holder):
                continue
            raise SessionBusy(key, holder)
        except OSError:
            # Lock dir unwritable etc.: fail open rather than block chat.
            handle = SessionOpenHandle(key, path, token)
            handle._released = True
            return handle
        body = {
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "created_at": time.time(),
            "started_at": process_start_time(os.getpid()),
            "token": token,
            "key": key_str,
        }
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(body, stream, separators=(",", ":"))
                stream.flush()
                os.fsync(stream.fileno())
            restrict_to_owner(path)
        except BaseException:
            _takeover(path, body)
            raise
        handle = SessionOpenHandle(key, path, token)
        _register(handle)
        return handle


def release_session_open(key: SessionKey, sessions_dir: Path | None = None) -> None:
    """Release this process's claim on ``key`` if it holds one."""
    if sessions_dir is not None:
        key = _normalize_key(sessions_dir, key)
    with _HELD_GUARD:
        handle = _HELD.get(str(key))
    if handle is not None:
        handle.release()


__all__ = [
    "SessionBusy",
    "SessionOpenHandle",
    "acquire_session_open",
    "lock_path_for",
    "open_holder",
    "release_session_open",
]

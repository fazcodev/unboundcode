"""Per-project JSON registry of managed worktrees.

One file per swarm under ``~/.unboundcode/worktrees/<project_id>/``. Git stays
the source of truth; this registry is an index that step 3 can query. Removing a
worktree emits an event so step 3 can delete its memory presence rows.
"""

from __future__ import annotations

import json
import os
import socket
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Callable

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.worktrees.paths import (
    WorktreeEntry,
    path_key,
    worktree_entries,
)

_REMOVAL_HOOKS: list[Callable[..., None]] = []
_HOOKS_GUARD = threading.Lock()
_REGISTRY_STALE_SECONDS = 60.0


class RegistryError(RuntimeError):
    """The registry file could not be read or written safely."""


@dataclass
class WorktreeRecord:
    task_id: str
    path: str
    branch: str
    base_sha: str = ""
    state: str = "active"
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorktreeRecord":
        known = {item.name for item in fields(cls)}
        return cls(**{key: data[key] for key in known if key in data})


@dataclass
class SwarmRecord:
    project_path: str
    checkout_path: str
    project_id: str
    swarm_id: str
    base_sha: str
    checkout_branch: str | None
    integration_branch: str
    integration_worktree: str
    created_at: float = field(default_factory=time.time)
    state: str = "active"
    worktrees: list[WorktreeRecord] = field(default_factory=list)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["worktrees"] = [item.to_dict() for item in self.worktrees]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SwarmRecord":
        payload = dict(data)
        payload["worktrees"] = [
            WorktreeRecord.from_dict(item)
            for item in payload.get("worktrees", [])
            if isinstance(item, dict)
        ]
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    def task(self, task_id: str) -> WorktreeRecord | None:
        for record in self.worktrees:
            if record.task_id == task_id:
                return record
        return None


@dataclass
class Checkout:
    path: str
    branch: str | None
    head: str | None
    managed: bool
    state: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _FileLock:
    """Small synchronous lock for registry mutations."""

    def __init__(self, path: Path, timeout: float = 10.0) -> None:
        self.path = path
        self.timeout = timeout
        # §W9: re-entry is per thread. A swarm worker thread and the event-loop
        # thread share one registry object; a shared counter let the second
        # caller skip the file lock, so both rewrote the record and a row was
        # lost. The RLock serializes threads on the same object.
        self._local = threading.local()
        self._mutex = threading.RLock()

    def _read_body(self) -> dict[str, Any] | None:
        try:
            body = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return body if isinstance(body, dict) else None

    def _takeover(self, expected: dict[str, Any] | None) -> bool:
        """Delete the stale lock only if it is still the body we judged.

        Without the O_EXCL guard two waiters can both take over: the second
        deletes the first waiter's fresh lock and both hold it at once.
        """
        guard = self.path.with_name(self.path.name + ".takeover")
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
            current = self._read_body()
            if expected is None:
                if current is not None:
                    return False
            else:
                if current is None or any(
                    current.get(key) != expected.get(key)
                    for key in ("pid", "host", "created_at")
                ):
                    return False
            # §W3: do not delete a fresh empty lock created by the winner.
            if not self._stale(current):
                return False
            try:
                self.path.unlink()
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

    def __enter__(self) -> "_FileLock":
        depth = getattr(self._local, "depth", 0)
        if depth:
            # §W9: same-thread re-entry only bumps the depth. Acquiring the
            # RLock here without a matching release would leak one hold per
            # nested `with`, and the next thread would block forever.
            self._local.depth = depth + 1
            return self
        self._mutex.acquire()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            restrict_dir_to_owner(self.path.parent)
            deadline = time.monotonic() + self.timeout
            while True:
                try:
                    fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                except FileExistsError:
                    body = self._read_body()
                    if self._stale(body) and self._takeover(body):
                        continue
                    if time.monotonic() >= deadline:
                        raise RegistryError(f"Registry is busy: {self.path}")
                    time.sleep(0.02)
                    continue
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        json.dump(
                            {
                                "pid": os.getpid(),
                                "host": socket.gethostname(),
                                "created_at": time.time(),
                            },
                            handle,
                        )
                        handle.flush()
                        os.fsync(handle.fileno())
                    restrict_to_owner(self.path)
                except BaseException:
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    raise
                self._local.depth = 1
                return self
        except BaseException:
            self._mutex.release()
            raise

    def _stale(self, body: dict[str, Any] | None) -> bool:
        try:
            age = time.time() - self.path.stat().st_mtime
        except OSError:
            return True
        if body is None:
            # A truncated or partially written file is stale after a short wait.
            return age > 2.0
        return age > _REGISTRY_STALE_SECONDS

    def __exit__(self, exc_type, exc, tb) -> None:
        depth = getattr(self._local, "depth", 0)
        if depth <= 0:
            return
        depth -= 1
        self._local.depth = depth
        if depth:
            # The nested __enter__ only bumped the depth; the outer call owns
            # the single RLock acquisition.
            return
        deadline = time.monotonic() + 0.5
        while True:
            try:
                self.path.unlink()
                break
            except FileNotFoundError:
                break
            except PermissionError:
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.02)
            except OSError:
                break
        self._mutex.release()


class WorktreeRegistry:
    """Read and write one project's swarm registry."""

    def __init__(
        self,
        project: str,
        *,
        root: str | Path | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.project_id = project
        self.root = Path(root) if root is not None else Path.home() / ".unboundcode" / "worktrees"
        self.directory = self.root / project
        self.directory.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.directory)
        self.lock = _FileLock(self.directory / ".lock", timeout=timeout)

    # ── Persistence ─────────────────────────────────────────────────────────

    def _path(self, swarm_id: str) -> Path:
        if not swarm_id or "/" in swarm_id or "\\" in swarm_id or ".." in swarm_id:
            raise RegistryError("Invalid swarm id")
        return self.directory / f"{swarm_id}.json"

    def _read(self, path: Path) -> SwarmRecord | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError) as error:
            raise RegistryError(f"Corrupt registry file {path}: {error}") from error
        if not isinstance(data, dict):
            raise RegistryError(f"Corrupt registry file {path}: expected an object")
        try:
            return SwarmRecord.from_dict(data)
        except (TypeError, ValueError) as error:
            raise RegistryError(f"Invalid registry record {path}: {error}") from error

    def _write(self, record: SwarmRecord) -> None:
        path = self._path(record.swarm_id)
        payload = json.dumps(record.to_dict(), indent=2, sort_keys=False)
        fd, temporary = tempfile.mkstemp(
            prefix=f".{record.swarm_id}.", suffix=".tmp", dir=self.directory
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            restrict_to_owner(temporary)
            for attempt in range(4):
                try:
                    os.replace(temporary, path)
                    return
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        finally:
            try:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            except OSError:
                pass

    # ── Public API ──────────────────────────────────────────────────────────

    def register(self, record: SwarmRecord) -> None:
        if record.project_id != self.project_id:
            record = SwarmRecord.from_dict(record.to_dict())
            record.project_id = self.project_id
        with self.lock:
            self._write(record)

    def load(self, swarm_id: str) -> SwarmRecord | None:
        return self._read(self._path(swarm_id))

    def list(self) -> list[SwarmRecord]:
        records: list[SwarmRecord] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                record = self._read(path)
            except RegistryError:
                continue
            if record is not None:
                records.append(record)
        return records

    def add_task(self, swarm_id: str, task: WorktreeRecord) -> WorktreeRecord:
        with self.lock:
            record = self._read(self._path(swarm_id))
            if record is None:
                raise RegistryError(f"Unknown swarm {swarm_id}")
            record.worktrees = [
                item for item in record.worktrees if item.task_id != task.task_id
            ]
            record.worktrees.append(task)
            self._write(record)
            return task

    def update_swarm(self, swarm_id: str, **fields: Any) -> SwarmRecord:
        with self.lock:
            record = self._read(self._path(swarm_id))
            if record is None:
                raise RegistryError(f"Unknown swarm {swarm_id}")
            for key, value in fields.items():
                if hasattr(record, key):
                    setattr(record, key, value)
            self._write(record)
            return record

    def update_task(self, swarm_id: str, task_id: str, **fields: Any) -> WorktreeRecord:
        with self.lock:
            record = self._read(self._path(swarm_id))
            if record is None:
                raise RegistryError(f"Unknown swarm {swarm_id}")
            target = record.task(task_id)
            if target is None:
                raise RegistryError(f"Unknown task {task_id} in {swarm_id}")
            for key, value in fields.items():
                if hasattr(target, key):
                    setattr(target, key, value)
            self._write(record)
            return target

    def unregister(self, swarm_id: str, task_id: str | None = None) -> WorktreeRecord | None:
        """Remove one task row (or the whole swarm) and emit removal events."""
        with self.lock:
            record = self._read(self._path(swarm_id))
            if record is None:
                return None
            removed: WorktreeRecord | None = None
            if task_id is not None:
                removed = record.task(task_id)
                record.worktrees = [
                    item for item in record.worktrees if item.task_id != task_id
                ]
                self._write(record)
            else:
                self._path(swarm_id).unlink(missing_ok=True)
        if removed is not None:
            self._emit(record.project_path, removed)
        return removed

    def unregister_swarm(self, swarm_id: str) -> list[WorktreeRecord]:
        with self.lock:
            record = self._read(self._path(swarm_id))
            if record is None:
                return []
            self._path(swarm_id).unlink(missing_ok=True)
        integration = WorktreeRecord(
            task_id="integration",
            path=record.integration_worktree,
            branch=record.integration_branch,
            base_sha=record.base_sha,
        )
        # The integration worktree is not stored in `worktrees`, but step 3
        # needs the same removal event for every checkout the swarm owned.
        for item in (*record.worktrees, integration):
            self._emit(record.project_path, item)
        return list(record.worktrees)

    def checkouts(self, project_path: str | Path | None = None) -> list[Checkout]:
        """Return managed and unmanaged checkouts known to git."""
        base = Path(project_path) if project_path is not None else None
        entries = worktree_entries(base or self.directory)
        records = {record.swarm_id: record for record in self.list()}
        managed: dict[str, WorktreeRecord] = {}
        for record in records.values():
            # The integration checkout is a registered swarm worktree too, but
            # it is not stored in `worktrees`; mark it managed explicitly.
            managed[path_key(record.integration_worktree)] = WorktreeRecord(
                task_id="integration",
                path=record.integration_worktree,
                branch=record.integration_branch,
                base_sha=record.base_sha,
                state=record.state,
            )
            for item in record.worktrees:
                managed[path_key(item.path)] = item
        result: list[Checkout] = []
        for entry in entries:
            item = managed.get(path_key(entry.path))
            result.append(
                Checkout(
                    path=str(entry.path),
                    branch=_branch_name(entry),
                    head=entry.head,
                    managed=item is not None,
                    state=item.state if item is not None else "unmanaged",
                )
            )
        return result

    @classmethod
    def list_all(cls, *, root: str | Path | None = None) -> list[SwarmRecord]:
        base = Path(root) if root is not None else Path.home() / ".unboundcode" / "worktrees"
        records: list[SwarmRecord] = []
        if not base.exists():
            return records
        for directory in sorted(base.iterdir()):
            if not directory.is_dir():
                continue
            try:
                registry = cls(directory.name, root=base)
                records.extend(registry.list())
            except (OSError, RegistryError):
                continue
        return records

    @classmethod
    def on_worktree_removed(cls, callback: Callable[..., None]) -> None:
        with _HOOKS_GUARD:
            if callback not in _REMOVAL_HOOKS:
                _REMOVAL_HOOKS.append(callback)

    @classmethod
    def clear_removal_hooks(cls) -> None:
        """Test helper; production callbacks stay registered for the process."""
        with _HOOKS_GUARD:
            _REMOVAL_HOOKS.clear()

    def _emit(self, project_path: str, record: WorktreeRecord) -> None:
        with _HOOKS_GUARD:
            hooks = list(_REMOVAL_HOOKS)
        for callback in hooks:
            try:
                callback(project_path, record.path, record.branch, record.state)
            except Exception:
                # A memory hook must never make removal fail.
                continue


def _branch_name(entry: WorktreeEntry) -> str | None:
    if not entry.branch:
        return None
    prefix = "refs/heads/"
    return entry.branch[len(prefix) :] if entry.branch.startswith(prefix) else entry.branch

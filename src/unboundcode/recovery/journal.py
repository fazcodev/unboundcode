"""Append-only batch intent journals and restore transaction journals."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.worktrees.lock import (
    CheckoutLock,
    pid_alive,
    process_start_time,
)

_REMOTE_JOURNAL_GRACE_SECONDS = 6 * 60 * 60
_RECOVERY_LOCK = threading.Lock()
_RECOVERED_ROOTS: set[str] = set()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON document through a same-directory temp file."""
    parent_existed = path.parent.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        restrict_dir_to_owner(path.parent)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        restrict_to_owner(temporary)
        for attempt in range(4):
            try:
                os.replace(temporary, path)
                # The temp file is already owner-only and os.replace retains
                # its security descriptor/mode; re-applying it on every write
                # is a measurable DACL cost on Windows.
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


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def append_json_lines(path: Path, payloads: list[dict[str, Any]]) -> None:
    """Append durable JSON lines to an open batch journal in one fsync."""
    parent_existed = path.parent.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        restrict_dir_to_owner(path.parent)
    file_existed = path.exists()
    with open(path, "a", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    if not file_existed:
        restrict_to_owner(path)


def append_json_line(path: Path, payload: dict[str, Any]) -> None:
    """Append one durable JSON line to an open batch journal."""
    append_json_lines(path, [payload])


def journal_owner() -> dict[str, Any]:
    """Identify the process that owns a journal.

    A PID alone is not stable (both Windows and POSIX reuse them), so the
    process start time is recorded as well. A stale journal from a reused PID
    is therefore still treated as dead.
    """
    pid = os.getpid()
    return {
        "pid": pid,
        "host": socket.gethostname(),
        "process_start": process_start_time(pid),
        "created_at": time.time(),
    }


def owner_blocks_recovery(
    owner: Any, *, path: Path, grace_seconds: int = _REMOTE_JOURNAL_GRACE_SECONDS
) -> bool:
    """True when a journal may belong to a process that is still running.

    A journal written before this field existed has no ``owner`` and is treated
    as dead, so an existing store still recovers.
    """
    if not isinstance(owner, dict):
        return False
    host = owner.get("host")
    pid = owner.get("pid")
    if host != socket.gethostname():
        # A live process on another host cannot be probed; give it a grace
        # window before another machine takes over its journal.
        created = owner.get("created_at")
        try:
            age = time.time() - float(created)
        except (TypeError, ValueError):
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                return False
        return age < grace_seconds
    if not isinstance(pid, int) or pid <= 0 or not pid_alive(pid):
        return False
    recorded = owner.get("process_start")
    if isinstance(recorded, (int, float)):
        current = process_start_time(pid)
        if current is not None and abs(current - float(recorded)) > 1.0:
            # The pid was reused by a different process.
            return False
    return True


def parse_batch_journal(
    path: Path,
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """Parse a batch journal, ignoring a truncated final line.

    Returns ``(header, entries, owner, shell)``. ``shell`` is the separate
    pre-snapshot line a shell batch appends even when a file tool wrote the
    header first.
    """
    header: dict[str, Any] | None = None
    entries: list[dict[str, Any]] = []
    owner: dict[str, Any] | None = None
    shell: dict[str, Any] | None = None
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None, [], None, None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            # A crash can leave the last append half-written. Earlier lines are
            # complete by construction.
            continue
        if not isinstance(item, dict):
            continue
        if index == 0 and item.get("type") == "header" and isinstance(item.get("manifest"), dict):
            header = item["manifest"]
            if isinstance(item.get("owner"), dict):
                owner = item["owner"]
        elif item.get("type") == "shell":
            shell = item
        elif isinstance(item.get("entry"), dict):
            entries.append(item["entry"])
    return header, entries, owner, shell


def _git(
    root: Path, args: list[str], *, binary: bool = False
) -> bytes | str | None:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=root)
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(root), *args],
            capture_output=True,
            text=not binary,
            encoding=None if binary else "utf-8",
            errors=None if binary else "replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _status_paths(root: Path) -> set[str]:
    output = _git(root, ["status", "--porcelain=v1", "-z", "-uall"], binary=True)
    if not isinstance(output, bytes):
        return set()
    items = output.decode("utf-8", "replace").split("\0")
    result: set[str] = set()
    index = 0
    while index < len(items):
        item = items[index]
        index += 1
        if len(item) < 4:
            continue
        code = item[:2]
        path = item[3:]
        result.add(path)
        if ("R" in code or "C" in code) and index < len(items) and items[index]:
            result.add(items[index])
            index += 1
    return result


def _diff_paths(root: Path, old: str, new: str) -> set[str]:
    output = _git(
        root,
        ["diff", "--name-status", "-z", "--find-renames", old, new],
        binary=True,
    )
    if not isinstance(output, bytes):
        return set()
    items = output.decode("utf-8", "replace").split("\0")
    result: set[str] = set()
    index = 0
    while index < len(items):
        status = items[index]
        index += 1
        if not status:
            continue
        if status.startswith(("R", "C")):
            if index + 1 < len(items):
                result.add(items[index])
                result.add(items[index + 1])
                index += 2
            continue
        if index < len(items) and items[index]:
            result.add(items[index])
            index += 1
    return result


_HEAD_FAILED = object()


def _head_blob(root: Path, head: str, rel: str) -> Any:
    """Return ``(bytes, mode)``, ``None`` when absent, or ``_HEAD_FAILED``.

    Recovery must distinguish "not in HEAD" from "could not read HEAD", or a
    failed git call turns every tracked path in the batch into a new file.
    """
    tree = _git(
        root,
        ["ls-tree", "-z", head, "--", f":(literal){rel}"],
        binary=True,
    )
    if not isinstance(tree, bytes):
        return _HEAD_FAILED
    found = False
    for record in tree.decode("utf-8", "replace").split("\0"):
        if not record or "\t" not in record:
            continue
        meta, _path = record.split("\t", 1)
        parts = meta.split()
        if len(parts) != 3:
            return _HEAD_FAILED
        found = True
        mode, kind, sha = parts
        if kind != "blob" or mode in ("120000", "160000"):
            return _HEAD_FAILED
        data = _git(root, ["cat-file", "blob", sha], binary=True)
        if not isinstance(data, bytes):
            return _HEAD_FAILED
        return data, (0o755 if mode == "100755" else 0o644)
    return None if not found else _HEAD_FAILED


def _recover_shell_entries(header: dict[str, Any], store: Any) -> list[dict[str, Any]]:
    """Reconstruct a crashed shell/git batch from the recorded HEAD.

    The header is written after the pre-snapshot staged every dirty path, so
    any current status path not already journaled was clean before the command
    (or was created by it). Hydrating those from the old HEAD is therefore the
    correct before-image and cannot discard a pre-existing dirty edit.
    """
    trigger = header.get("trigger") or {}
    git = header.get("git") or {}
    head = git.get("head")
    worktree = Path(str(header.get("worktree_path") or ""))
    if not trigger.get("shell") or not worktree.is_dir():
        return []
    existing = {
        str(item.get("rel_path"))
        for item in header.get("entries", [])
        if isinstance(item, dict)
    }
    skipped = {
        str(item.get("rel_path"))
        for item in header.get("skipped", [])
        if isinstance(item, dict)
    }
    # §C2: paths the pre-snapshot omitted were dirty before the batch, so a
    # current status entry for them says nothing about this command.
    omitted = {
        str(item)
        for item in (header.get("trigger", {}) or {}).get("omitted", []) or []
    }
    if not head and _git(worktree, ["rev-parse", "--git-dir"]) is None:
        # §C10: outside git there is no HEAD to diff after a crash. Recover
        # the files the command created from the bounded pre-shell walk that
        # the shell journal line recorded.
        return _recover_nongit_entries(header, store, existing, skipped, omitted)
    paths = _status_paths(worktree)
    current = _git(worktree, ["rev-parse", "HEAD"])
    if (
        head
        and isinstance(current, str)
        and current.strip()
        and current.strip() != head
    ):
        paths |= _diff_paths(worktree, head, current.strip())

    from unboundcode.recovery.recorder import _denied_match, _matches
    from unboundcode.worktrees.paths import is_within, safe_rel_path

    # §C6: the sandbox denials that applied when the shell ran are recorded in
    # the trigger; recovery must never promote those paths either.
    denied = [
        str(item)
        for item in (trigger.get("denied_globs") or [])
        if str(item).strip()
    ]
    entries: list[dict[str, Any]] = []
    for raw in sorted(paths):
        try:
            rel = safe_rel_path(raw)
        except ValueError:
            continue
        if rel in existing or rel in skipped or rel in omitted:
            continue
        full = worktree / rel
        if full.is_symlink():
            continue
        if any(_matches(pattern, rel) for pattern in store.config.exclude):
            continue
        if any(_denied_match(pattern, rel, full) for pattern in denied):
            continue
        try:
            if is_within(full, store.root):
                continue
        except OSError:
            pass
        if head:
            blob = _head_blob(worktree, head, rel)
            if blob is _HEAD_FAILED:
                # §C1: an unreadable HEAD entry is not proof of a new file.
                continue
        else:
            # §N1: the unborn tree is empty, but a gitignored path may have
            # existed before the shell; its before-image is still unknown.
            if _git(worktree, ["check-ignore", "-q", "--", rel]) is not None:
                continue
            blob = None
        exists = full.exists()
        if blob is not None:
            try:
                ref = store.install_bytes(blob[0], blob[1])
            except Exception:
                continue
            entries.append(
                {
                    "rel_path": rel,
                    "kind": "modified" if exists else "deleted",
                    "source": "shell_git",
                    "before": ref.to_dict(),
                    "after_sha256": None,
                }
            )
        elif exists:
            entries.append(
                {
                    "rel_path": rel,
                    "kind": "created",
                    "source": "shell_git",
                    "before": None,
                    "after_sha256": None,
                }
            )
    return entries


def _recover_nongit_entries(
    header: dict[str, Any],
    store: Any,
    existing: set[str],
    skipped: set[str],
    omitted: set[str],
) -> list[dict[str, Any]]:
    """Recover files a shell created in a non-git tree (§C10).

    The pre-shell walk recorded which paths existed before the command. Any
    path on disk now that was not in that set was created by the command. The
    walk is only used when it was complete: a capped walk cannot prove a path
    was absent before the command.
    """
    nongit = header.get("nongit")
    if not isinstance(nongit, dict) or not nongit.get("complete"):
        return []
    worktree = Path(str(header.get("worktree_path") or ""))
    if not worktree.is_dir():
        return []
    before_paths = {
        str(item) for item in nongit.get("paths") or [] if str(item)
    }
    skipped_dirs = {
        str(item) for item in nongit.get("skipped_dirs") or [] if str(item)
    }
    from unboundcode.recovery.recorder import (
        _denied_match,
        _matches,
        _walk_nongit,
    )
    from unboundcode.worktrees.paths import is_within, safe_rel_path

    trigger = header.get("trigger") or {}
    denied = [
        str(item)
        for item in (trigger.get("denied_globs") or [])
        if str(item).strip()
    ]
    paths, _partial, _skipped = _walk_nongit(worktree, store.config)
    entries: list[dict[str, Any]] = []
    for raw in sorted(paths):
        try:
            rel = safe_rel_path(raw)
        except ValueError:
            continue
        if rel in existing or rel in skipped or rel in omitted or rel in before_paths:
            continue
        if any(
            rel == directory or rel.startswith(directory + "/")
            for directory in skipped_dirs
        ):
            continue
        full = worktree / rel
        if full.is_symlink():
            continue
        if any(_matches(pattern, rel) for pattern in store.config.exclude):
            continue
        if any(_denied_match(pattern, rel, full) for pattern in denied):
            continue
        try:
            if is_within(full, store.root):
                continue
        except OSError:
            pass
        entries.append(
            {
                "rel_path": rel,
                "kind": "created",
                "source": "shell_nongit",
                "before": None,
                "after_sha256": None,
            }
        )
    return entries


def _root_key(root: Any) -> str:
    try:
        text = str(Path(root).resolve())
    except OSError:
        text = str(root)
    return text.lower() if os.name == "nt" else text


def reset_recovery_cache() -> None:
    """Test helper: forget which store roots were already recovered."""
    with _RECOVERY_LOCK:
        _RECOVERED_ROOTS.clear()


def recover_startup(store: Any) -> list[str]:
    """Recover interrupted batches and restore journals before the next use.

    ``store`` is a :class:`CheckpointStore`. Recovery is intentionally
    idempotent: a closed manifest wins over a leftover journal, and a restore
    journal that never reported success is rolled back. It runs once per
    process for each store root: every executor, tool call, CLI command, and
    worktree manager builds a store, and re-running recovery in each one can
    seize a journal that belongs to a live process.
    """
    key = _root_key(store.root)
    with _RECOVERY_LOCK:
        if key in _RECOVERED_ROOTS:
            return []
        _RECOVERED_ROOTS.add(key)
    try:
        return _recover_startup(store)
    except BaseException:
        # Recovery is idempotent; a later store may retry after a failure.
        with _RECOVERY_LOCK:
            _RECOVERED_ROOTS.discard(key)
        raise


def _recover_startup(store: Any) -> list[str]:
    recovered: list[str] = []
    journal_dir = store.journal_dir

    for path in sorted(journal_dir.glob("*.jsonl")):
        header, entries, owner, shell = parse_batch_journal(path)
        if not header:
            path.unlink(missing_ok=True)
            continue
        checkpoint_id = str(header.get("id") or "")
        if not checkpoint_id:
            path.unlink(missing_ok=True)
            continue
        if store.manifest_path(checkpoint_id).exists():
            # The manifest was committed; only the journal deletion was lost.
            path.unlink(missing_ok=True)
            continue
        if owner_blocks_recovery(owner, path=path):
            # §R3: another live process owns this batch. If it crashes later,
            # the journal is still here for the next recovery.
            continue
        header = dict(header)
        if shell:
            # §C10: a file tool can write the header before the shell stages
            # its snapshot; the separate shell line carries the real HEAD,
            # omitted paths, and skipped set for recovery.
            merged_git = dict(header.get("git") or {})
            merged_git.update(shell.get("git") or {})
            header["git"] = merged_git
            merged_trigger = dict(header.get("trigger") or {})
            merged_trigger.update(shell.get("trigger") or {})
            header["trigger"] = merged_trigger
            if shell.get("skipped"):
                header["skipped"] = list(header.get("skipped") or []) + list(
                    shell.get("skipped") or []
                )
            if shell.get("nongit"):
                header["nongit"] = shell["nongit"]
        header["entries"] = list(entries)
        try:
            header["entries"].extend(_recover_shell_entries(header, store))
        except Exception:
            pass
        if not header["entries"]:
            path.unlink(missing_ok=True)
            continue
        header["state"] = "interrupted"
        header["closed_at"] = time.time()
        header["partial"] = True
        for entry in header["entries"]:
            if isinstance(entry, dict):
                entry["after_sha256"] = None
        try:
            store.write_manifest(store.manifest_from_dict(header))
        except Exception:
            continue
        store.audit(
            "checkpoint:create",
            {
                "checkpoint_id": checkpoint_id,
                "recovered": True,
                "state": "interrupted",
                "rel_paths": [
                    str(item.get("rel_path"))
                    for item in header["entries"]
                    if isinstance(item, dict)
                ][:2000],
                "partial": True,
            },
            session_id=str(header.get("session_key", "")),
        )
        path.unlink(missing_ok=True)
        recovered.append(checkpoint_id)

    for path in sorted(journal_dir.glob("*.json")):
        journal = read_json(path)
        if journal is None:
            path.unlink(missing_ok=True)
            continue
        state = str(journal.get("state", ""))
        if state in ("done", "rolled_back"):
            # §R4: the transaction is finished; the journal no longer pins
            # checkpoints or blobs and must not accumulate.
            path.unlink(missing_ok=True)
            continue
        if state not in ("prepared", "applied", "rollback_failed"):
            continue
        if owner_blocks_recovery(journal.get("owner"), path=path):
            continue
        savepoint_id = str(journal.get("savepoint_id") or "")
        if not savepoint_id:
            path.unlink(missing_ok=True)
            continue
        savepoint = store.load_manifest(savepoint_id)
        if savepoint is None:
            path.unlink(missing_ok=True)
            continue
        worktree = Path(
            str(journal.get("worktree_path") or savepoint.worktree_path)
        )
        # §R3: two writers must never race on the same files. If the lock is
        # busy, leave the journal for the next start instead of rolling back
        # underneath the process that may still be restoring.
        try:
            lock = CheckoutLock(
                worktree,
                timeout=2.0,
                lock_dir=(
                    Path(store.lock_dir)
                    if getattr(store, "lock_dir", None) is not None
                    else Path(store.root).parent / "locks"
                ),
                purpose="checkpoint recovery",
            )
        except (OSError, ValueError):
            # The worktree path can no longer be canonicalized; nothing to
            # lock, and overwriting files there cannot succeed either.
            continue
        # §R3: recovery must not stall a store constructor behind a live
        # writer; try once and leave the journal for the next start.
        if not lock.acquire_sync(timeout=0.0):
            continue
        blocked: list[str] = []
        try:
            blocked = list(store.rollback_from_savepoint(savepoint, journal) or [])
        except Exception:
            # Keep the journal so the next startup can retry.
            continue
        finally:
            lock.release_sync()
        if blocked:
            # §R4: a file another writer changed is left in place. Keep the
            # journal in `rollback_failed` so `checkpoint list/show` keep
            # warning and a later startup retries it, instead of silently
            # dropping the only record that the tree is half-restored.
            journal["state"] = "rollback_failed"
            journal["blocked"] = blocked[:200]
            try:
                write_json_atomic(path, journal)
            except OSError:
                pass
            store.audit(
                "checkpoint:restore",
                {
                    "restore_id": str(journal.get("restore_id") or path.stem),
                    "savepoint_id": savepoint_id,
                    "code": "RESTORE_ROLLBACK_BLOCKED",
                    "blocked": blocked[:200],
                    "recovered": True,
                },
                success=False,
                error="Recovery left files changed by another writer in place",
            )
            continue
        path.unlink(missing_ok=True)
        recovered.append(savepoint_id)

    return recovered

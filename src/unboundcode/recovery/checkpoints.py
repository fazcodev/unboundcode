"""Content-addressed checkpoint store and file-level rewind.

The store lives outside the repository. A manifest records the *before* image of
each covered path; restoring it writes those before images back. Blobs are named
by the SHA-256 of their bytes, so repeated edits of one file share storage only
when the bytes are identical (there is no delta compression).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from unboundcode.auth.file_security import (
    restrict_dir_to_owner,
)
from unboundcode.config import CheckpointConfig
from unboundcode.recovery.journal import (
    journal_owner,
    read_json,
    recover_startup,
    write_json_atomic,
)
from unboundcode.worktrees.paths import path_key, safe_rel_path

_CHECKPOINT_ID_RE = re.compile(r"^ckpt_[A-Za-z0-9_]+$")
_MAX_MANIFEST_BYTES = 8 * 1024 * 1024
_READ_CHUNK = 1024 * 1024
_WINDOWS = sys.platform == "win32"


class CheckpointError(RuntimeError):
    """A checkpoint operation failed with a stable code."""

    def __init__(self, code: str, message: str, *, paths: Iterable[str] | None = None):
        self.code = code
        self.paths = list(paths or [])
        super().__init__(message)


@dataclass
class BlobRef:
    sha256: str
    bytes: int
    mode: int = 0o644

    def to_dict(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "bytes": self.bytes, "mode": self.mode}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BlobRef":
        return cls(
            sha256=str(data["sha256"]),
            bytes=int(data.get("bytes", 0)),
            mode=int(data.get("mode", 0o644)) & 0o777,
        )


@dataclass
class Entry:
    rel_path: str
    kind: str
    source: str
    before: BlobRef | None = None
    after_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rel_path": self.rel_path,
            "kind": self.kind,
            "source": self.source,
            "before": self.before.to_dict() if self.before else None,
            "after_sha256": self.after_sha256,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Entry":
        before = data.get("before")
        return cls(
            rel_path=str(data["rel_path"]),
            kind=str(data.get("kind", "modified")),
            source=str(data.get("source", "file_tool")),
            before=BlobRef.from_dict(before) if isinstance(before, dict) else None,
            after_sha256=(
                str(data["after_sha256"])
                if isinstance(data.get("after_sha256"), str)
                else None
            ),
        )


@dataclass
class SkippedPath:
    rel_path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {"rel_path": self.rel_path, "reason": self.reason}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkippedPath":
        return cls(rel_path=str(data.get("rel_path", "")), reason=str(data.get("reason", "")))


@dataclass
class CheckpointManifest:
    id: str
    state: str = "closed"
    created_at: float = field(default_factory=time.time)
    closed_at: float | None = None
    label: str = ""
    session_key: str = ""
    turn_id: str = ""
    batch_id: str = ""
    project_path: str = ""
    worktree_path: str = ""
    git: dict[str, Any] = field(default_factory=dict)
    trigger: dict[str, Any] = field(default_factory=dict)
    entries: list[Entry] = field(default_factory=list)
    skipped: list[SkippedPath] = field(default_factory=list)
    uncovered: list[str] = field(default_factory=list)
    partial: bool = False
    bytes: int = 0
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "id": self.id,
            "state": self.state,
            "created_at": self.created_at,
            "closed_at": self.closed_at,
            "label": self.label.replace("\r", " ").replace("\n", " ")[:200],
            "session_key": self.session_key,
            "turn_id": self.turn_id,
            "batch_id": self.batch_id,
            "project_path": self.project_path,
            "worktree_path": self.worktree_path,
            "git": self.git,
            "trigger": self.trigger,
            "entries": [entry.to_dict() for entry in self.entries],
            "skipped": [item.to_dict() for item in self.skipped],
            "uncovered": list(self.uncovered),
            "partial": self.partial,
            "bytes": self.bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointManifest":
        entries = [
            Entry.from_dict(item)
            for item in data.get("entries", [])
            if isinstance(item, dict)
        ]
        skipped = [
            SkippedPath.from_dict(item)
            for item in data.get("skipped", [])
            if isinstance(item, dict)
        ]
        return cls(
            id=str(data["id"]),
            state=str(data.get("state", "closed")),
            created_at=float(data.get("created_at", 0.0)),
            closed_at=(
                float(data["closed_at"])
                if isinstance(data.get("closed_at"), (int, float))
                else None
            ),
            label=str(data.get("label", "")),
            session_key=str(data.get("session_key", "")),
            turn_id=str(data.get("turn_id", "")),
            batch_id=str(data.get("batch_id", "")),
            project_path=str(data.get("project_path", "")),
            worktree_path=str(data.get("worktree_path", "")),
            git=dict(data.get("git") or {}),
            trigger=dict(data.get("trigger") or {}),
            entries=entries,
            skipped=skipped,
            uncovered=[str(item) for item in data.get("uncovered", [])],
            partial=bool(data.get("partial", False)),
            bytes=int(data.get("bytes", 0)),
            version=int(data.get("version", 1)),
        )


@dataclass
class RestoreOp:
    rel_path: str
    target: BlobRef | None
    current: BlobRef | None
    current_mode: int
    kind: str


@dataclass
class RestoreResult:
    success: bool
    restored: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    dry_run: bool = False
    savepoint_id: str | None = None
    bytes: int = 0
    code: str = ""
    error: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def rel_paths(self) -> list[str]:
        """Every path whose state changed or would change in this restore."""
        return self.restored + self.deleted


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_READ_CHUNK)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _mode(path: Path) -> int:
    try:
        return stat.S_IMODE(path.stat().st_mode) & 0o777
    except OSError:
        return 0o644


class _RestorePathValidator:
    """Validate restore targets with one symlink walk per path.

    ``is_within`` and ``pyops.resolve_path`` each canonicalize the target and
    the allowed roots. Running both per entry meant several realpath walks for
    every file in a large restore. Canonicalize the policy roots once here; a
    target then needs one realpath plus one lstat.
    """

    def __init__(self, worktree: Path, policy: dict[str, Any]) -> None:
        self.worktree = Path(os.path.realpath(worktree))
        roots = policy.get("allowed_roots") or [str(worktree)]
        self.roots = tuple(
            Path(os.path.realpath(os.path.expanduser(str(root))))
            for root in roots
        )
        self.denied = list(policy.get("denied_globs") or [])
        from unboundcode.tools import pyops

        self._matches_denied = pyops.matches_denied_globs

    @staticmethod
    def _within(path: Path, root: Path) -> bool:
        target = os.path.normcase(str(path))
        base = os.path.normcase(str(root))
        try:
            return os.path.commonpath([target, base]) == base
        except ValueError:
            return False

    def validate(self, full: Path) -> None:
        try:
            real = Path(os.path.realpath(full))
            if not self._within(real, self.worktree):
                raise CheckpointError(
                    "RESTORE_BLOCKED", f"Path escapes worktree: {full}"
                )
            if full.is_symlink():
                raise CheckpointError(
                    "SYMLINK_TARGET", f"Refusing symlink target: {full}"
                )
            if self.roots and not any(
                self._within(real, root) for root in self.roots
            ):
                raise CheckpointError(
                    "RESTORE_BLOCKED",
                    f"Path is outside the allowed roots: {full}",
                )
            candidates = [str(real).replace("\\", "/")]
            for root in self.roots:
                try:
                    candidates.append(
                        str(real.relative_to(root)).replace("\\", "/")
                    )
                except ValueError:
                    continue
            if self._matches_denied(candidates, self.denied):
                raise CheckpointError(
                    "RESTORE_BLOCKED",
                    f"Path is not allowed: {full} "
                    "(Path matches a denied pattern)",
                )
        except CheckpointError:
            raise
        except Exception as error:
            raise CheckpointError(
                "RESTORE_BLOCKED", f"Path is not allowed: {full} ({error})"
            ) from error


def _new_checkpoint_id() -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"ckpt_{stamp}_{secrets.token_hex(4)}"


def _current_head(worktree: Path) -> str | None:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=worktree)
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(worktree), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _current_branch(worktree: Path) -> str | None:
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=worktree)
    if git is None:
        return None
    try:
        completed = subprocess.run(
            [git, "-C", str(worktree), "symbolic-ref", "--short", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip() or None


def _clear_readonly(path: Path) -> None:
    if not _WINDOWS or not path.exists():
        return
    try:
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    except OSError:
        pass


def _write_atomic(path: Path, data: bytes, mode: int) -> None:
    """Write one restore target through a same-directory temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _clear_readonly(path)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".restore", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary, mode & 0o777)
        except OSError:
            pass
        # §3.11: three retries at 50/200/500 ms before rolling back.
        delays = (0.05, 0.2, 0.5)
        for attempt in range(4):
            try:
                os.replace(temporary, path)
                break
            except OSError:
                if attempt == 3:
                    raise
                _clear_readonly(path)
                time.sleep(delays[attempt])
        try:
            os.chmod(path, mode & 0o777)
        except OSError:
            pass
    finally:
        try:
            if os.path.exists(temporary):
                os.unlink(temporary)
        except OSError:
            pass


class CheckpointStore:
    """Owner-only, content-addressed checkpoint storage."""

    def __init__(
        self,
        root: str | Path | None = None,
        config: CheckpointConfig | None = None,
        *,
        audit_log: Any | None = None,
        lock_dir: str | Path | None = None,
    ) -> None:
        self.config = config or CheckpointConfig()
        self.audit_log = audit_log
        self.lock_dir = Path(lock_dir) if lock_dir is not None else None
        self.root = (
            Path(root)
            if root is not None
            else Path.home() / ".unboundcode" / "checkpoints"
        )
        self.blobs_dir = self.root / "blobs"
        self.manifests_dir = self.root / "manifests"
        self.journal_dir = self.root / "journal"
        for directory in (self.root, self.blobs_dir, self.manifests_dir, self.journal_dir):
            directory.mkdir(parents=True, exist_ok=True)
            restrict_dir_to_owner(directory)
        # Size is cached in gc.json and invalidated by every local mutation.
        # The cache avoids walking thousands of blobs three times per close.
        self._store_bytes: int | None = None
        self._size_dirty = False
        self._size_cache_stale = False
        self._size_lock = threading.Lock()
        # Startup recovery: an interrupted batch becomes an `interrupted`
        # manifest and an unfinished restore is rolled back before any caller
        # can act on a half-written state. Idempotent and never fatal.
        try:
            recover_startup(self)
        except Exception:
            pass

    # ── IDs and paths ───────────────────────────────────────────────────────

    @staticmethod
    def new_id() -> str:
        return _new_checkpoint_id()

    def manifest_path(self, checkpoint_id: str) -> Path:
        if not _CHECKPOINT_ID_RE.match(checkpoint_id):
            raise CheckpointError("INVALID_ID", f"Invalid checkpoint id: {checkpoint_id}")
        return self.manifests_dir / f"{checkpoint_id}.json"

    def blob_path(self, sha256: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise CheckpointError("BLOB_CORRUPT", "Invalid blob digest")
        return self.blobs_dir / sha256[:2] / sha256

    # ── Blob installation and reading ───────────────────────────────────────

    def install_blob(self, source: Path, *, max_bytes: int | None = None) -> BlobRef:
        """Stream *source* once into the store, deduplicating by digest."""
        source = Path(source)
        if source.is_symlink():
            raise CheckpointError("SYMLINK_TARGET", f"Refusing to snapshot symlink {source}")
        try:
            info = source.stat()
        except OSError as error:
            raise CheckpointError("CAPTURE_FAILED", f"Cannot stat {source}: {error}") from error
        if not stat.S_ISREG(info.st_mode):
            raise CheckpointError("CAPTURE_FAILED", f"Not a regular file: {source}")
        if max_bytes is not None and info.st_size > max_bytes:
            raise CheckpointError(
                "TOO_LARGE", f"File is larger than {max_bytes} bytes: {source}"
            )

        digest = hashlib.sha256()
        size = 0
        target: Path | None = None
        fd, temporary = tempfile.mkstemp(
            prefix=".blob-", suffix=".tmp", dir=self.blobs_dir
        )
        try:
            with os.fdopen(fd, "wb") as output:
                with open(source, "rb") as handle:
                    while True:
                        chunk = handle.read(_READ_CHUNK)
                        if not chunk:
                            break
                        size += len(chunk)
                        if max_bytes is not None and size > max_bytes:
                            raise CheckpointError(
                                "TOO_LARGE",
                                f"File grew beyond {max_bytes} bytes: {source}",
                            )
                        digest.update(chunk)
                        output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
            sha256 = digest.hexdigest()
            target = self.blob_path(sha256)
            created = not target.exists()
            shard_existed = target.parent.exists()
            target.parent.mkdir(parents=True, exist_ok=True)
            if not shard_existed:
                restrict_dir_to_owner(target.parent)
            installed = False
            if not created:
                # §R6: a re-used blob must stay inside the GC grace window, or
                # a concurrent force-GC can delete content this capture still
                # needs but has not journaled yet.
                try:
                    os.utime(target, None)
                except FileNotFoundError:
                    # GC removed the blob between the exists check and the
                    # timestamp refresh. The bytes are still in the temp
                    # file, so install them again rather than return a ref
                    # that read_blob would have to reject.
                    try:
                        os.replace(temporary, target)
                        installed = True
                    except OSError:
                        if not target.exists():
                            raise
                except OSError:
                    pass
                try:
                    os.unlink(temporary)
                except OSError:
                    pass
            else:
                try:
                    os.replace(temporary, target)
                    installed = True
                except OSError:
                    if target.exists():
                        try:
                            os.unlink(temporary)
                        except OSError:
                            pass
                    else:
                        raise
            # The temp file was created in the owner-only blobs directory, so
            # it already carries the inherited owner-only ACL (POSIX mkstemp
            # also creates it 0600). Re-applying a per-file DACL on every
            # capture is avoidable Windows overhead.
            if installed:
                self._bump_size(size)
            return BlobRef(sha256=sha256, bytes=size, mode=_mode(source))
        except CheckpointError:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        except OSError as error:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise CheckpointError("CAPTURE_FAILED", f"Cannot snapshot {source}: {error}") from error

    def install_bytes(self, data: bytes, mode: int = 0o644) -> BlobRef:
        """Install bytes already held in memory (git object hydration)."""
        sha256 = _hash_bytes(data)
        target = self.blob_path(sha256)
        created = not target.exists()
        shard_existed = target.parent.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not shard_existed:
            restrict_dir_to_owner(target.parent)
        installed = False
        if created:
            fd, temporary = tempfile.mkstemp(
                prefix=".blob-", suffix=".tmp", dir=self.blobs_dir
            )
            try:
                with os.fdopen(fd, "wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                try:
                    os.replace(temporary, target)
                    installed = True
                except OSError:
                    if not target.exists():
                        raise
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
            finally:
                try:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                except OSError:
                    pass
        else:
            # §R6: refresh the grace window for a blob that already exists.
            try:
                os.utime(target, None)
            except FileNotFoundError:
                # A concurrent GC removed the blob after the exists check.
                # Write the bytes again so the returned ref is readable.
                fd, temporary = tempfile.mkstemp(
                    prefix=".blob-", suffix=".tmp", dir=self.blobs_dir
                )
                try:
                    with os.fdopen(fd, "wb") as output:
                        output.write(data)
                        output.flush()
                        os.fsync(output.fileno())
                    try:
                        os.replace(temporary, target)
                        installed = True
                    except OSError:
                        if not target.exists():
                            raise
                finally:
                    try:
                        if os.path.exists(temporary):
                            os.unlink(temporary)
                    except OSError:
                        pass
            except OSError:
                pass
        if installed:
            self._bump_size(len(data))
        return BlobRef(sha256=sha256, bytes=len(data), mode=mode & 0o777)

    def read_blob(self, ref: BlobRef) -> bytes:
        path = self.blob_path(ref.sha256)
        try:
            data = path.read_bytes()
        except OSError as error:
            raise CheckpointError(
                "BLOB_CORRUPT", f"Blob {ref.sha256} is missing: {error}"
            ) from error
        if len(data) != ref.bytes or _hash_bytes(data) != ref.sha256:
            raise CheckpointError("BLOB_CORRUPT", f"Blob {ref.sha256} failed verification")
        return data

    def verify_blob(self, ref: BlobRef) -> None:
        self.read_blob(ref)

    # ── Audit ───────────────────────────────────────────────────────────────

    def audit(
        self,
        event_type: str,
        data: dict[str, Any],
        *,
        success: bool = True,
        error: str = "",
        session_id: str = "",
    ) -> None:
        """Write one checkpoint audit event; never fail the operation for it.

        Payloads contain ids, counts, and repo-relative paths only, never file
        content.
        """
        if self.audit_log is None:
            return
        try:
            from unboundcode.auth.audit import AuditEvent, AuditEventType

            kind = (
                event_type
                if isinstance(event_type, AuditEventType)
                else AuditEventType(str(event_type))
            )
            self.audit_log.log_now(
                AuditEvent(
                    event_type=kind,
                    session_id=session_id,
                    tool_name="checkpoint",
                    data=data,
                    success=success,
                    error_message=error,
                    risk_level="medium",
                )
            )
        except Exception:
            pass

    # ── Manifest I/O ────────────────────────────────────────────────────────

    def write_manifest(self, manifest: CheckpointManifest) -> None:
        payload = json.dumps(manifest.to_dict(), separators=(",", ":")).encode("utf-8")
        if len(payload) > _MAX_MANIFEST_BYTES:
            raise CheckpointError("CHECKPOINT_TOO_LARGE", "Manifest exceeds 8 MiB")
        path = self.manifest_path(manifest.id)
        old_size = self._size_of(manifest.id) if path.exists() else 0
        write_json_atomic(path, manifest.to_dict())
        self._bump_size(len(payload) - old_size)

    def manifest_from_dict(self, data: dict[str, Any]) -> CheckpointManifest:
        return CheckpointManifest.from_dict(data)

    def load_manifest(self, checkpoint_id: str) -> CheckpointManifest | None:
        path = self.manifest_path(checkpoint_id)
        data = read_json(path)
        if data is None:
            # §N7: a manifest that exists but cannot be decoded is corrupt,
            # not missing. The CLI maps the two to different exit codes.
            if path.exists():
                raise CheckpointError(
                    "CORRUPT_MANIFEST", f"Cannot read manifest {checkpoint_id}"
                )
            return None
        try:
            return CheckpointManifest.from_dict(data)
        except (KeyError, TypeError, ValueError) as error:
            raise CheckpointError("CORRUPT_MANIFEST", f"Invalid manifest {checkpoint_id}") from error

    def list_manifests(
        self,
        *,
        worktree_path: str | Path | None = None,
        session_key: str | None = None,
        limit: int | None = None,
    ) -> list[CheckpointManifest]:
        records: list[CheckpointManifest] = []
        target = path_key(worktree_path) if worktree_path is not None else None
        for path in self.manifests_dir.glob("ckpt_*.json"):
            try:
                manifest = self.load_manifest(path.stem)
            except CheckpointError:
                continue
            if manifest is None:
                continue
            if target is not None and path_key(manifest.worktree_path) != target:
                continue
            if session_key is not None and manifest.session_key != session_key:
                continue
            records.append(manifest)
        records.sort(key=lambda item: (item.created_at, item.id), reverse=True)
        if limit is not None:
            records = records[: max(0, limit)]
        return records

    def rollback_failures(self) -> list[str]:
        """Restore ids whose rollback could not complete.

        §R4: those journals stay pinned until a later startup retries them, so
        `checkpoint list` and `checkpoint show` must warn while one exists
        instead of hiding a half-applied restore.
        """
        failures: list[str] = []
        for path in sorted(self.journal_dir.glob("*.json")):
            data = read_json(path)
            if not data or str(data.get("state", "")) != "rollback_failed":
                continue
            failures.append(str(data.get("restore_id") or path.stem))
        return failures

    # ── Retention and GC ────────────────────────────────────────────────────

    def _journal_references(self) -> set[str]:
        """Checkpoint ids pinned by an open batch or restore journal."""
        referenced: set[str] = set()
        for path in self.journal_dir.glob("*.jsonl"):
            try:
                first = path.read_text(encoding="utf-8", errors="replace").splitlines()[0]
                data = json.loads(first)
            except (OSError, ValueError, IndexError):
                continue
            manifest = data.get("manifest") if isinstance(data, dict) else None
            if isinstance(manifest, dict) and manifest.get("id"):
                referenced.add(str(manifest["id"]))
        for path in self.journal_dir.glob("*.json"):
            data = read_json(path)
            if not data:
                continue
            # §R4: a finished transaction references nothing.
            if str(data.get("state", "")) in ("done", "rolled_back"):
                continue
            for key in ("savepoint_id", "checkpoint_id"):
                if data.get(key):
                    referenced.add(str(data[key]))
            for item in data.get("source_ids", []) or []:
                if item:
                    referenced.add(str(item))
        return referenced

    def _journal_blob_refs(self) -> set[str]:
        """Blob digests pinned by an open batch or an incomplete restore."""
        referenced: set[str] = set()

        def add_entry(entry: Any) -> None:
            if not isinstance(entry, dict):
                return
            before = entry.get("before")
            if isinstance(before, dict) and isinstance(before.get("sha256"), str):
                referenced.add(before["sha256"])

        for path in self.journal_dir.glob("*.jsonl"):
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            for line in lines:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(item, dict):
                    continue
                add_entry(item.get("entry"))
                manifest = item.get("manifest")
                if isinstance(manifest, dict):
                    for entry in manifest.get("entries", []):
                        add_entry(entry)

        for path in self.journal_dir.glob("*.json"):
            data = read_json(path) or {}
            if str(data.get("state", "")) in ("done", "rolled_back"):
                continue
            for operation in data.get("operations", []):
                if not isinstance(operation, dict):
                    continue
                for key in ("pre_sha256", "target_sha256"):
                    if isinstance(operation.get(key), str):
                        referenced.add(operation[key])
        return referenced

    def _walk_store_size(self) -> int:
        total = 0
        for directory in (self.blobs_dir, self.manifests_dir, self.journal_dir):
            for path in directory.rglob("*"):
                try:
                    if path.is_file():
                        total += path.stat().st_size
                except OSError:
                    continue
        return total

    def _cached_size(self) -> int | None:
        if self._store_bytes is not None:
            return self._store_bytes
        if self._size_dirty:
            return None
        try:
            state = read_json(self.root / "gc.json") or {}
            cached = state.get("store_bytes")
            if isinstance(cached, int) and cached >= 0:
                self._store_bytes = cached
                return cached
        except OSError:
            pass
        return None

    def _bump_size(self, delta: int) -> None:
        """Apply a known size delta without walking the whole store."""
        # Savepoint capture can install blobs from several threads at once.
        with self._size_lock:
            cached = self._cached_size()
            if cached is None:
                self._size_dirty = True
                return
            self._store_bytes = max(0, cached + delta)
            self._size_cache_stale = True

    def _write_size_cache(self, total: int) -> None:
        self._store_bytes = total
        self._size_dirty = False
        self._size_cache_stale = False
        path = self.root / "gc.json"
        try:
            state = read_json(path)
            if not isinstance(state, dict):
                state = {}
            state["store_bytes"] = total
            write_json_atomic(path, state)
        except OSError:
            pass

    def invalidate_size(self) -> None:
        """Mark the cached size stale after a manifest or blob is removed."""
        self._store_bytes = None
        self._size_dirty = True
        self._size_cache_stale = False

    def store_size(self) -> int:
        """Return the cached store size, computing it only when invalidated."""
        if self._store_bytes is not None:
            if self._size_cache_stale:
                self._write_size_cache(self._store_bytes)
            return self._store_bytes
        if not self._size_dirty:
            state = read_json(self.root / "gc.json") or {}
            cached = state.get("store_bytes")
            if isinstance(cached, int) and cached >= 0:
                self._store_bytes = cached
                return cached
        total = self._walk_store_size()
        self._write_size_cache(total)
        return total

    def prune(
        self,
        *,
        keep_per_session: int | None = None,
        keep_days: int | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Apply per-session, time, and quota retention."""
        keep = self.config.keep_per_session if keep_per_session is None else keep_per_session
        days = self.config.keep_days if keep_days is None else keep_days
        now = time.time()
        manifests = self.list_manifests()
        protected = self._journal_references()
        protected.update(
            manifest.id for manifest in manifests if manifest.state == "interrupted"
        )
        newest_by_session: dict[str, str] = {}
        for manifest in manifests:
            # §C8: an empty, uncovered-only manifest is not a real checkpoint;
            # it must not shadow the newest real one or count against
            # keep_per_session.
            if not manifest.entries and manifest.uncovered:
                continue
            newest_by_session.setdefault(manifest.session_key, manifest.id)

        counts: dict[str, int] = {}
        delete: set[str] = set()
        for manifest in manifests:
            session = manifest.session_key
            if manifest.id in protected:
                continue
            if not manifest.entries and manifest.uncovered:
                continue
            counts[session] = counts.get(session, 0) + 1
            if keep >= 0 and counts[session] > keep:
                delete.add(manifest.id)
            old = now - manifest.created_at > max(0, days) * 86_400
            if old and newest_by_session.get(session) != manifest.id:
                delete.add(manifest.id)

        # Quota: the newest and interrupted checkpoints are never sacrificed.
        # Deleting a manifest frees its blob only when no remaining manifest or
        # journal references the same content, so account for shared blobs.
        max_bytes = self.config.max_store_bytes
        if max_bytes > 0 and self.store_size() > max_bytes:
            # §R5: only bytes an actual GC can reclaim count toward the quota
            # calculation. A blob inside the five-minute grace window stays on
            # disk until a later GC, so deleting its manifest would not make
            # the store smaller now. Scan the blob directory once for sizes and
            # ages instead of trusting the manifest refs alone.
            cutoff = time.time() - 300
            blob_sizes: dict[str, int] = {}
            blob_old: dict[str, bool] = {}
            for shard in self.blobs_dir.iterdir():
                if not shard.is_dir():
                    continue
                for blob_path in shard.iterdir():
                    if not blob_path.is_file():
                        continue
                    try:
                        info = blob_path.stat()
                    except OSError:
                        continue
                    blob_sizes[blob_path.name] = info.st_size
                    blob_old[blob_path.name] = info.st_mtime <= cutoff
            by_id = {manifest.id: manifest for manifest in manifests}
            manifest_sizes = {
                manifest.id: self._size_of(manifest.id) for manifest in manifests
            }
            refs_by_blob: dict[str, set[str]] = {}
            for manifest in manifests:
                for entry in manifest.entries:
                    if entry.before is None:
                        continue
                    refs_by_blob.setdefault(entry.before.sha256, set()).add(
                        manifest.id
                    )
            journal_blobs = self._journal_blob_refs()

            def reclaimable(sha: str, deleting: set[str]) -> bool:
                return (
                    sha not in journal_blobs
                    and blob_old.get(sha, False)
                    and refs_by_blob.get(sha, set()) <= deleting
                )

            store_now = self.store_size()
            if store_now > max_bytes:
                if not dry_run:
                    # Reclaim unreferenced blobs before sacrificing any
                    # checkpoint. Otherwise a store pushed over quota by
                    # garbage deletes manifests that were never the problem.
                    try:
                        self.gc(force=True)
                    except Exception:
                        pass
                    store_now = self.store_size()
                else:
                    # §R5: a dry run must simulate the forced GC the real run
                    # performs, or it counts bytes that cannot be reclaimed.
                    orphan = sum(
                        size
                        for sha, size in blob_sizes.items()
                        if reclaimable(sha, set())
                    )
                    store_now = max(0, store_now - orphan)

            if store_now > max_bytes:
                target = int(max_bytes * 0.9)
                current = store_now
                counted: set[str] = set()
                # Retention deletions are already decided; subtract only the
                # bytes that deleting them and running GC can actually free.
                for checkpoint_id in delete:
                    current -= manifest_sizes.get(checkpoint_id, 0)
                    for entry in by_id[checkpoint_id].entries:
                        if entry.before is None:
                            continue
                        sha = entry.before.sha256
                        if sha in counted or not reclaimable(sha, delete):
                            continue
                        counted.add(sha)
                        current -= blob_sizes.get(sha, 0)
                candidates = [
                    manifest.id
                    for manifest in reversed(manifests)
                    if manifest.id not in protected
                    and manifest.id not in delete
                    and newest_by_session.get(manifest.session_key) != manifest.id
                ]
                for checkpoint_id in candidates:
                    if current <= target:
                        break
                    entry_blobs = [
                        entry.before.sha256
                        for entry in by_id[checkpoint_id].entries
                        if entry.before is not None
                    ]
                    # §R5: if every before-image is still inside the grace
                    # window, deleting this manifest cannot shrink the store
                    # now. Leave it for a later prune instead of destroying a
                    # checkpoint that would not solve the quota problem.
                    if entry_blobs and not any(
                        sha not in counted
                        and reclaimable(sha, delete | {checkpoint_id})
                        for sha in entry_blobs
                    ):
                        continue
                    delete.add(checkpoint_id)
                    current -= manifest_sizes.get(checkpoint_id, 0)
                    for sha in entry_blobs:
                        if sha in counted or not reclaimable(sha, delete):
                            continue
                        counted.add(sha)
                        current -= blob_sizes.get(sha, 0)

    # ── Restore ─────────────────────────────────────────────────────────────

        if dry_run:
            return sorted(delete)
        for checkpoint_id in delete:
            self.manifest_path(checkpoint_id).unlink(missing_ok=True)
        self._store_bytes = None
        self._size_dirty = True
        # §R5: reclaim what the just-deleted manifests referenced instead of
        # letting the 24-hour guard skip the second GC.
        self.gc(force=True)
        # GC may be skipped by its 24-hour guard; audit pruning itself so the
        # removed ids are never missing from the audit trail.
        self.audit(
            "checkpoint:gc",
            {
                "removed": len(delete),
                "removed_ids": sorted(delete),
                "trigger": "prune",
                "store_bytes": self.store_size(),
            },
        )
        return sorted(delete)

    def prune_worktree(
        self,
        worktree_path: str | Path,
        *,
        keep_days: int | None = None,
        dry_run: bool = False,
    ) -> list[str]:
        """Remove old manifests for one removed worktree (§4.8 step 7).

        Recent manifests stay readable for audit; blobs are reclaimed by GC
        only once no remaining manifest or journal references them.
        """
        days = self.config.keep_days if keep_days is None else keep_days
        cutoff = time.time() - max(0, days) * 86_400
        protected = self._journal_references()
        delete = [
            manifest.id
            for manifest in self.list_manifests(worktree_path=worktree_path)
            if manifest.created_at < cutoff
            and manifest.id not in protected
            and manifest.state != "interrupted"
        ]
        if dry_run:
            return sorted(delete)
        for checkpoint_id in delete:
            self.manifest_path(checkpoint_id).unlink(missing_ok=True)
        if delete:
            self._store_bytes = None
            self._size_dirty = True
            self.gc()
        self.audit(
            "checkpoint:gc",
            {
                "worktree": str(worktree_path),
                "removed": len(delete),
                "removed_ids": sorted(delete),
                "dry_run": False,
            },
        )
        return sorted(delete)

    def _size_of(self, checkpoint_id: str) -> int:
        try:
            return self.manifest_path(checkpoint_id).stat().st_size
        except OSError:
            return 0

    def gc(
        self,
        *,
        force: bool = False,
        grace_seconds: int = 300,
        dry_run: bool = False,
    ) -> list[str]:
        """Remove unreferenced blobs older than a safety grace window."""
        # §R6: the five-minute window is a correctness rule, not a default a
        # caller may shorten. An install writes a blob before it journals the
        # reference, so a shorter window can delete content that is still in
        # flight.
        grace_seconds = max(300, grace_seconds)
        gc_state = self.root / "gc.json"
        lock = self.root / "gc.lock"
        if not force:
            state = read_json(gc_state) or {}
            last = float(state.get("last_gc", 0) or 0)
            if time.time() - last < 86_400:
                return []
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 6 * 3600:
                    lock.unlink(missing_ok=True)
            except OSError:
                pass
            return []
        except OSError:
            return []
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(str(time.time()))
            referenced: set[str] = self._journal_blob_refs()
            for manifest in self.list_manifests():
                for entry in manifest.entries:
                    if entry.before is not None:
                        referenced.add(entry.before.sha256)
            removed: list[str] = []
            cutoff = time.time() - max(0, grace_seconds)
            for shard in self.blobs_dir.iterdir():
                if not shard.is_dir():
                    continue
                for blob in shard.iterdir():
                    if not blob.is_file() or blob.name in referenced:
                        continue
                    try:
                        if blob.stat().st_mtime > cutoff:
                            continue
                    except OSError:
                        continue
                    if not dry_run:
                        # §R6: re-check immediately before the unlink. An
                        # install may have refreshed the timestamp between
                        # the first stat and this point.
                        try:
                            if blob.stat().st_mtime > cutoff:
                                continue
                        except OSError:
                            continue
                        blob.unlink(missing_ok=True)
                    removed.append(blob.name)
                # Keep empty shard directories. Removing them races a capture
                # that has created a temp blob but not yet moved it into place.
            total = self._walk_store_size() if not dry_run else self.store_size()
            if not dry_run:
                self._store_bytes = total
                self._size_dirty = False
                self._size_cache_stale = False
                write_json_atomic(
                    gc_state,
                    {"last_gc": time.time(), "store_bytes": total},
                )
            self.audit(
                "checkpoint:gc",
                {
                    "removed": len(removed),
                    "dry_run": dry_run,
                    "store_bytes": total,
                },
            )
            return removed
        finally:
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                pass

    # ── Restore ─────────────────────────────────────────────────────────────

    def restore(
        self,
        ids: str | Iterable[str],
        *,
        worktree_path: str | Path | None = None,
        paths: Iterable[str] | None = None,
        dry_run: bool = False,
        force: bool = False,
        policy: dict[str, Any] | None = None,
    ) -> RestoreResult:
        """Run one restore transaction and audit every attempt."""
        selected = [ids] if isinstance(ids, str) else list(ids)
        try:
            result = self._restore(
                selected,
                worktree_path=worktree_path,
                paths=paths,
                dry_run=dry_run,
                force=force,
                policy=policy,
            )
        except Exception as error:
            self.audit(
                "checkpoint:restore",
                {
                    "ids": selected,
                    "dry_run": bool(dry_run),
                    "force": bool(force),
                    "code": getattr(error, "code", type(error).__name__),
                },
                success=False,
                error=str(error),
            )
            raise
        self.audit(
            "checkpoint:restore",
            {
                "ids": selected,
                "success": result.success,
                "dry_run": result.dry_run,
                "force": bool(force),
                "restored": result.restored,
                "deleted": result.deleted,
                "conflicts": result.conflicts,
                "savepoint_id": result.savepoint_id,
                "code": result.code,
            },
            success=result.success,
            error=result.error,
        )
        return result

    def _prepare_targets(
        self,
        targets: dict[str, dict[str, Any]],
        worktree: Path,
        policy: dict[str, Any],
    ) -> list[tuple[str, dict[str, Any], Path, BlobRef | None]]:
        """Validate and hash every restore target, hashing concurrently.

        §R4: a serial scan of 100 files is dominated by per-file open latency
        on Windows. Hashing releases the GIL, so a bounded pool keeps the
        target scan off the critical path without changing path validation.
        """
        items: list[tuple[str, dict[str, Any], Path]] = []
        for rel, target in sorted(targets.items()):
            try:
                checked = safe_rel_path(rel)
            except ValueError as error:
                raise CheckpointError(
                    "RESTORE_BLOCKED", str(error), paths=[rel]
                ) from error
            items.append((checked, target, worktree / checked))

        validator = _RestorePathValidator(worktree, policy)

        def check(
            item: tuple[str, dict[str, Any], Path],
        ) -> tuple[str, dict[str, Any], Path, BlobRef | None]:
            checked, target, full = item
            validator.validate(full)
            return checked, target, full, self._current_ref(full)

        if len(items) < 8:
            return [check(item) for item in items]
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(8, len(items))) as pool:
            return list(pool.map(check, items))

    def _restore(
        self,
        ids: str | Iterable[str],
        *,
        worktree_path: str | Path | None = None,
        paths: Iterable[str] | None = None,
        dry_run: bool = False,
        force: bool = False,
        policy: dict[str, Any] | None = None,
    ) -> RestoreResult:
        if isinstance(ids, str):
            selected = [ids]
        else:
            selected = list(ids)
        manifests: list[CheckpointManifest] = []
        for checkpoint_id in selected:
            manifest = self.load_manifest(checkpoint_id)
            if manifest is None:
                raise CheckpointError("CHECKPOINT_NOT_FOUND", f"Unknown checkpoint {checkpoint_id}")
            manifests.append(manifest)
        if not manifests:
            raise CheckpointError("CHECKPOINT_NOT_FOUND", "No checkpoint selected")
        manifests.sort(key=lambda item: (item.created_at, item.id))

        recorded = manifests[0].worktree_path
        if not recorded:
            raise CheckpointError("WORKTREE_MISSING", "Checkpoint has no worktree path")
        worktree = Path(os.path.realpath(str(worktree_path or recorded)))
        if not worktree.exists():
            raise CheckpointError("WORKTREE_MISSING", f"Worktree does not exist: {worktree}")
        for manifest in manifests:
            if manifest.worktree_path and path_key(manifest.worktree_path) != path_key(worktree):
                raise CheckpointError(
                    "WORKTREE_MISMATCH",
                    "A checkpoint can only be restored into the worktree that recorded it",
                )

        if policy is None:
            policy = {"allowed_roots": [str(worktree)], "denied_globs": []}
        else:
            policy = dict(policy)
            policy.setdefault("allowed_roots", [str(worktree)])

        if paths is not None:
            try:
                wanted = {safe_rel_path(item) for item in paths}
            except ValueError as error:
                # §R8: an invalid path is a refusal, not an internal error.
                raise CheckpointError("RESTORE_BLOCKED", str(error)) from error
        else:
            wanted = None
        targets = self._targets(manifests, wanted)
        if wanted:
            missing = sorted(wanted - set(targets))
            if missing:
                # §N5: a path that is not in the checkpoint is not a silent
                # success; the caller asked for something that does not exist.
                raise CheckpointError(
                    "CHECKPOINT_NOT_FOUND",
                    "Checkpoint has no entry for: " + ", ".join(missing),
                    paths=missing,
                )
        ops: list[RestoreOp] = []
        conflicts: list[str] = []
        warnings: list[str] = []
        skipped: list[str] = []

        branch_conflict = self._branch_conflict(manifests, worktree)
        if branch_conflict and not force:
            conflicts.append("<branch>")

        for checked, target, full, current in self._prepare_targets(
            targets, worktree, policy
        ):
            before = target["before"]
            latest_after = target["after"]
            kind = target.get("kind", "modified")
            interrupted = bool(target.get("interrupted"))

            if before is None:
                # The checkpoint recorded an absent file: restoring deletes it.
                if current is None:
                    skipped.append(checked)
                    continue
                if latest_after is None:
                    # §R2: only an interrupted batch may end with no after
                    # image. For a closed checkpoint the expected final state
                    # is "absent", so a present file is the user's own work.
                    if interrupted:
                        warnings.append(checked)
                    elif not force:
                        conflicts.append(checked)
                        continue
                    else:
                        warnings.append(checked)
                elif current.sha256 != latest_after and not force:
                    conflicts.append(checked)
                    continue
                ops.append(RestoreOp(checked, None, current, _mode(full), "delete"))
                continue

            if kind == "deleted":
                # The batch deleted this path. A still-absent path is the clean
                # case; restore recreates it from the recorded before image.
                if current is None:
                    ops.append(RestoreOp(checked, before, current, _mode(full), "restore"))
                    continue
                if not force:
                    conflicts.append(checked)
                    continue
                warnings.append(checked)
                ops.append(RestoreOp(checked, before, current, _mode(full), "restore"))
                continue

            if current is not None and current.sha256 == before.sha256:
                skipped.append(checked)
                continue
            if latest_after is None:
                # §R2: an interrupted checkpoint cannot prove who changed the
                # file, so it only warns. A closed checkpoint with no after
                # image is not a safe overwrite target either.
                if not interrupted and not force:
                    conflicts.append(checked)
                    continue
                warnings.append(checked)
                ops.append(RestoreOp(checked, before, current, _mode(full), "restore"))
                continue
            if current is None:
                if not force:
                    conflicts.append(checked)
                    continue
                warnings.append(checked)
                ops.append(RestoreOp(checked, before, current, _mode(full), "restore"))
                continue
            if current.sha256 != latest_after and not force:
                conflicts.append(checked)
                continue
            ops.append(RestoreOp(checked, before, current, _mode(full), "restore"))

        total_bytes = sum(op.target.bytes for op in ops if op.target is not None)
        if conflicts and not force:
            return RestoreResult(
                success=False,
                conflicts=sorted(set(conflicts)),
                warnings=warnings,
                dry_run=dry_run,
                # §R9: a dry run still reports the plan it would have applied.
                restored=(
                    [op.rel_path for op in ops if op.target is not None]
                    if dry_run
                    else []
                ),
                deleted=(
                    [op.rel_path for op in ops if op.target is None]
                    if dry_run
                    else []
                ),
                bytes=total_bytes,
                code="RESTORE_CONFLICT",
                error="Restore would overwrite changes made after the checkpoint",
            )

        if dry_run:
            return RestoreResult(
                success=True,
                restored=[op.rel_path for op in ops if op.target is not None],
                deleted=[op.rel_path for op in ops if op.target is None],
                skipped=skipped,
                warnings=warnings,
                dry_run=True,
                bytes=total_bytes,
            )

        if not ops:
            return RestoreResult(success=True, skipped=skipped, warnings=warnings)

        # §R4: read and verify every before-image before any file is touched,
        # and keep the bytes so `_apply_op` does not read the same blob again.
        # The cache is bounded by one checkpoint's byte cap; a larger combined
        # restore falls back to verify-only so memory stays bounded.
        prefetched: dict[str, bytes] = {}
        budget = max(0, int(self.config.max_bytes_per_checkpoint))
        cached = 0
        for op in ops:
            if op.target is None:
                continue
            if cached + op.target.bytes <= budget:
                data = self.read_blob(op.target)
                prefetched[op.rel_path] = data
                cached += len(data)
            else:
                self.verify_blob(op.target)

        try:
            savepoint = self._savepoint(worktree, ops, manifests[-1], policy)
        except CheckpointError as error:
            if error.code == "TOO_LARGE":
                # §N6: the undo savepoint is mandatory, so refuse before any
                # file changes and report a blocked restore (exit 3).
                raise CheckpointError(
                    "RESTORE_BLOCKED",
                    f"Cannot snapshot the current file for undo: {error}",
                    paths=error.paths,
                ) from error
            raise
        journal_id = "restore_" + secrets.token_hex(8)
        journal_path = self.journal_dir / f"{journal_id}.json"
        operations = [
            {
                "rel_path": op.rel_path,
                "target_sha256": op.target.sha256 if op.target else None,
                "target_mode": op.target.mode if op.target else None,
                "pre_sha256": op.current.sha256 if op.current else None,
                "pre_mode": op.current_mode,
            }
            for op in ops
        ]
        journal: dict[str, Any] = {
            "version": 1,
            "restore_id": journal_id,
            "state": "prepared",
            "savepoint_id": savepoint.id,
            "source_ids": [manifest.id for manifest in manifests],
            "project_path": manifests[-1].project_path,
            "worktree_path": str(worktree),
            "started_at": time.time(),
            "owner": journal_owner(),
            "operations": operations,
        }
        # §R4: two writes for the whole transaction. Per-file journal rewrites
        # made a 100-file restore do 100 fsync-and-replace cycles, and the
        # "applied" list could not represent the file being written when the
        # process died. Rollback now decides from the disk state instead.
        write_json_atomic(journal_path, journal)

        try:
            # §R4: independent files can be written concurrently; the pool
            # waits for every write before the journal is marked done.
            if len(ops) >= 8:
                from concurrent.futures import ThreadPoolExecutor

                with ThreadPoolExecutor(max_workers=min(8, len(ops))) as pool:
                    list(
                        pool.map(
                            lambda op: self._apply_op(
                                op, worktree, policy, prefetched
                            ),
                            ops,
                        )
                    )
            else:
                for op in ops:
                    self._apply_op(op, worktree, policy, prefetched)
        except Exception as error:  # noqa: BLE001 - rollback must cover every failure
            try:
                blocked = self._rollback_journal(
                    savepoint, operations, worktree, policy
                )
            except Exception as rollback_error:  # noqa: BLE001
                journal["state"] = "rollback_failed"
                journal["error"] = str(rollback_error)
                write_json_atomic(journal_path, journal)
                return RestoreResult(
                    success=False,
                    restored=[],
                    deleted=[],
                    conflicts=[],
                    savepoint_id=savepoint.id,
                    code="RESTORE_ROLLBACK_FAILED",
                    error=f"{type(error).__name__}: {error}; rollback: {rollback_error}",
                )
            if blocked:
                # §R4: rollback could not undo every file because a third
                # party changed it. Keep the journal as `rollback_failed` so
                # startup retries it and list/show keep warning.
                journal["state"] = "rollback_failed"
                journal["error"] = str(error)
                journal["blocked"] = blocked[:200]
                write_json_atomic(journal_path, journal)
                return RestoreResult(
                    success=False,
                    restored=[],
                    deleted=[],
                    conflicts=blocked,
                    savepoint_id=savepoint.id,
                    code="RESTORE_FAILED",
                    error=(
                        f"{type(error).__name__}: {error}; rollback blocked for "
                        f"{', '.join(blocked[:5])}"
                    ),
                )
            journal["state"] = "rolled_back"
            journal["error"] = str(error)
            write_json_atomic(journal_path, journal)
            journal_path.unlink(missing_ok=True)
            return RestoreResult(
                success=False,
                restored=[],
                deleted=[],
                conflicts=blocked,
                savepoint_id=savepoint.id,
                code="RESTORE_FAILED",
                error=f"{type(error).__name__}: {error}",
            )

        journal["state"] = "done"
        write_json_atomic(journal_path, journal)
        journal_path.unlink(missing_ok=True)
        return RestoreResult(
            success=True,
            restored=[op.rel_path for op in ops if op.target is not None],
            deleted=[op.rel_path for op in ops if op.target is None],
            skipped=skipped,
            warnings=warnings,
            savepoint_id=savepoint.id,
            bytes=total_bytes,
        )

    def _targets(
        self,
        manifests: list[CheckpointManifest],
        wanted: set[str] | None,
    ) -> dict[str, dict[str, Any]]:
        targets: dict[str, dict[str, Any]] = {}
        for manifest in manifests:
            for entry in manifest.entries:
                if wanted is not None and entry.rel_path not in wanted:
                    continue
                target = targets.get(entry.rel_path)
                if target is None:
                    # Manifests are sorted oldest first, so the first entry is
                    # the earliest before-image (or the earliest absence).
                    target = {
                        "before": entry.before,
                        "after": entry.after_sha256,
                        "kind": entry.kind,
                        "interrupted": manifest.state == "interrupted",
                    }
                    targets[entry.rel_path] = target
                else:
                    # §R2: the newest entry supplies the expected final state,
                    # and only that manifest's state may justify a warning-only
                    # delete. A closed manifest's "absent" is a real conflict.
                    target["after"] = entry.after_sha256
                    target["kind"] = entry.kind
                    target["interrupted"] = manifest.state == "interrupted"
        return targets

    def _branch_conflict(
        self, manifests: list[CheckpointManifest], worktree: Path
    ) -> bool:
        expected: str | None = None
        for manifest in reversed(manifests):
            expected = (
                manifest.git.get("after_branch")
                or manifest.git.get("branch")
                or expected
            )
            if expected:
                break
        if not expected:
            return False
        current = _current_branch(worktree)
        # A detached HEAD is not the recorded branch, so it must require force.
        return current != expected

    def _validate_target(
        self,
        full: Path,
        worktree: Path,
        policy: dict[str, Any],
    ) -> None:
        _RestorePathValidator(worktree, policy).validate(full)

    def _current_ref(self, path: Path) -> BlobRef | None:
        try:
            info = path.lstat()
        except OSError:
            return None
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        try:
            sha256, size = _hash_file(path)
        except OSError:
            return None
        return BlobRef(
            sha256=sha256,
            bytes=size,
            mode=stat.S_IMODE(info.st_mode) & 0o777,
        )

    def _savepoint(
        self,
        worktree: Path,
        ops: list[RestoreOp],
        source_manifest: CheckpointManifest,
        policy: dict[str, Any],
    ) -> CheckpointManifest:
        entries: list[Entry] = []
        total = 0
        # §R4: the savepoint must copy every current file into the store. On
        # Windows that is mostly per-file open latency, so capture the files
        # concurrently; install_blob is content-addressed and safe to call in
        # parallel for distinct files.
        installable = [op for op in ops if op.current is not None]
        refs: dict[str, BlobRef] = {}
        if len(installable) >= 8:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=min(8, len(installable))) as pool:
                installed = list(
                    pool.map(
                        lambda op: self.install_blob(
                            worktree / op.rel_path,
                            max_bytes=self.config.max_file_bytes,
                        ),
                        installable,
                    )
                )
            refs = {
                op.rel_path: ref for op, ref in zip(installable, installed)
            }
        else:
            for op in installable:
                refs[op.rel_path] = self.install_blob(
                    worktree / op.rel_path,
                    max_bytes=self.config.max_file_bytes,
                )
        for op in ops:
            if op.current is None:
                # The restore creates this file: undoing it deletes the file,
                # and only while it still matches what the restore wrote.
                entries.append(
                    Entry(
                        rel_path=op.rel_path,
                        kind="created",
                        source="restore_savepoint",
                        before=None,
                        after_sha256=(
                            op.target.sha256 if op.target is not None else None
                        ),
                    )
                )
                continue
            ref = refs[op.rel_path]
            total += ref.bytes
            if op.target is None:
                # The restore deletes this file: undoing it recreates the file.
                entries.append(
                    Entry(
                        rel_path=op.rel_path,
                        kind="deleted",
                        source="restore_savepoint",
                        before=ref,
                        after_sha256=None,
                    )
                )
                continue
            entries.append(
                Entry(
                    rel_path=op.rel_path,
                    kind="modified",
                    source="restore_savepoint",
                    before=ref,
                    # §R1: the after-image is the restored content, so undoing
                    # the restore matches the file that is actually on disk.
                    after_sha256=op.target.sha256,
                )
            )
        savepoint = CheckpointManifest(
            id=self.new_id(),
            state="closed",
            created_at=time.time(),
            closed_at=time.time(),
            label="restore savepoint",
            session_key=source_manifest.session_key,
            turn_id=source_manifest.turn_id,
            batch_id="",
            project_path=source_manifest.project_path,
            worktree_path=str(worktree),
            # §R1: the savepoint is a snapshot of *now*, not of the source
            # checkpoint's batch, so the undo branch check compares against the
            # branch and HEAD the restore actually ran on.
            git={
                "head": _current_head(worktree),
                "branch": _current_branch(worktree),
            },
            trigger={"tool": "checkpoint_restore", "source_ids": [source_manifest.id]},
            entries=entries,
            bytes=total,
        )
        self.write_manifest(savepoint)
        return savepoint

    def _apply_op(
        self,
        op: RestoreOp,
        worktree: Path,
        policy: dict[str, Any],
        prefetched: dict[str, bytes] | None = None,
    ) -> None:
        full = worktree / op.rel_path
        # The target was validated in _prepare_targets, before any file was
        # touched. Re-validating here repeated two realpath walks per path.
        if op.target is None:
            _clear_readonly(full)
            try:
                full.unlink()
            except FileNotFoundError:
                pass
            return
        # §R4: reuse the bytes the pre-flight read, so each blob is read once.
        data = (prefetched or {}).get(op.rel_path)
        if data is None:
            data = self.read_blob(op.target)
        _write_atomic(full, data, op.target.mode)

    def _rollback_ops(
        self,
        applied: list[RestoreOp],
        savepoint: CheckpointManifest,
        worktree: Path,
        policy: dict[str, Any],
    ) -> None:
        by_path = {entry.rel_path: entry for entry in savepoint.entries}
        for op in reversed(applied):
            entry = by_path.get(op.rel_path)
            if entry is None:
                continue
            full = worktree / op.rel_path
            self._validate_target(full, worktree, policy)
            if entry.before is None:
                _clear_readonly(full)
                try:
                    full.unlink()
                except FileNotFoundError:
                    pass
            else:
                data = self.read_blob(entry.before)
                _write_atomic(full, data, entry.before.mode)

    def rollback_from_savepoint(
        self, savepoint: CheckpointManifest, journal: dict[str, Any]
    ) -> list[str]:
        """Roll back one restore journal and return paths left alone."""
        worktree = Path(str(journal.get("worktree_path") or savepoint.worktree_path))
        operations = journal.get("operations")
        if not isinstance(operations, list) or not operations:
            # A journal from before the disk-state rollback only recorded which
            # paths had been applied; keep its old best-effort behavior.
            applied = {str(item) for item in journal.get("applied", [])}
            ops = [
                RestoreOp(
                    rel_path=entry.rel_path,
                    target=entry.before,
                    current=None,
                    current_mode=entry.before.mode if entry.before else 0o644,
                    kind="rollback",
                )
                for entry in savepoint.entries
                if entry.rel_path in applied
            ]
            policy = {"allowed_roots": [str(worktree)], "denied_globs": []}
            self._rollback_ops(ops, savepoint, worktree, policy)
            return []
        return self._rollback_journal(savepoint, operations, worktree)

    def _rollback_journal(
        self,
        savepoint: CheckpointManifest,
        operations: list[dict[str, Any]],
        worktree: Path,
        policy: dict[str, Any] | None = None,
    ) -> list[str]:
        """Undo a restore from what is on disk, leaving foreign changes alone.

        §R4: a file is undone only when it still matches the restore target.
        A file that already matches the pre-restore state needs nothing, and a
        file that matches neither was changed by someone else: report it rather
        than overwrite their work. This rule needs no "applied" bookkeeping, so
        a crash between writing a file and updating the journal is recoverable.
        """
        by_path = {entry.rel_path: entry for entry in savepoint.entries}
        blocked: list[str] = []
        if policy is None:
            policy = {"allowed_roots": [str(worktree)], "denied_globs": []}
        for operation in operations:
            if not isinstance(operation, dict):
                continue
            try:
                rel = safe_rel_path(str(operation.get("rel_path") or ""))
            except ValueError:
                blocked.append(str(operation.get("rel_path") or ""))
                continue
            if not rel:
                continue
            full = worktree / rel
            pre = operation.get("pre_sha256")
            target = operation.get("target_sha256")
            current = self._current_ref(full)
            current_sha = current.sha256 if current is not None else None
            if current_sha == pre:
                continue
            if current_sha != target:
                blocked.append(rel)
                continue
            entry = by_path.get(rel)
            if entry is None:
                blocked.append(rel)
                continue
            self._validate_target(full, worktree, policy)
            if entry.before is None:
                _clear_readonly(full)
                try:
                    full.unlink()
                except FileNotFoundError:
                    pass
            else:
                data = self.read_blob(entry.before)
                _write_atomic(full, data, entry.before.mode)
        return blocked

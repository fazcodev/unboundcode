"""Executor-facing checkpoint capture.

Only file tools are captured in phase 2B. Shell and git capture are layered on
the same recorder in phase 2C; the journal and manifest shapes are already
shared, so that addition does not change restore semantics.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from unboundcode.config import CheckpointConfig
from unboundcode.recovery.checkpoints import (
    BlobRef,
    CheckpointError,
    CheckpointManifest,
    CheckpointStore,
    Entry,
    SkippedPath,
)
from unboundcode.recovery.journal import (
    append_json_line,
    append_json_lines,
    journal_owner,
)
from unboundcode.tools import pyops
from unboundcode.worktrees.paths import is_within, rel_path, safe_rel_path


@dataclass
class CheckpointSummary:
    checkpoint_id: str
    files: int
    bytes: int
    skipped: list[str] = field(default_factory=list)
    partial: bool = False
    uncovered: list[str] = field(default_factory=list)


def _hash_file(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def _stat_mode(path: Path) -> int:
    try:
        return stat.S_IMODE(path.stat().st_mode) & 0o777
    except OSError:
        return 0o644


def _git_output(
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
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _git_head(root: Path) -> tuple[str | None, str | None]:
    head = _git_output(root, ["rev-parse", "HEAD"])
    branch = _git_output(root, ["symbolic-ref", "--short", "HEAD"])
    return (
        head.strip() if isinstance(head, str) and head.strip() else None,
        branch.strip() if isinstance(branch, str) and branch.strip() else None,
    )


def _git_status_paths(root: Path) -> list[tuple[str, str]] | None:
    output = _git_output(
        root, ["status", "--porcelain=v1", "-z", "-uall"]
    )
    if not isinstance(output, str):
        return None
    items = output.split("\0")
    result: list[tuple[str, str]] = []
    index = 0
    while index < len(items):
        item = items[index]
        index += 1
        if len(item) < 4:
            continue
        code = item[:2]
        path = item[3:]
        if "R" in code or "C" in code:
            if index < len(items) and items[index]:
                result.append((code, items[index]))
                index += 1
        result.append((code, path))
    return result


def _git_diff_paths(root: Path, old: str, new: str) -> set[str]:
    output = _git_output(
        root,
        ["diff", "--name-status", "-z", "--find-renames", old, new],
    )
    if not isinstance(output, str):
        return set()
    items = output.split("\0")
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


_WINDOWS = sys.platform == "win32"
# Windows caps a command line at 32,767 characters; leave room for the fixed
# arguments and for quoting. POSIX allows far more, so the cap is much higher.
_ARG_LIMIT = 24_000 if _WINDOWS else 128 * 1024


def _head_refs(
    store: CheckpointStore,
    root: Path,
    head: str | None,
    paths: set[str],
    *,
    reserve_files: int = 0,
    reserve_bytes: int = 0,
) -> tuple[dict[str, BlobRef], set[str], dict[str, str], bool]:
    """Hydrate before-images from one recorded HEAD.

    Returns ``(refs, failed, skipped, partial)``. A path is in ``failed`` when
    its before-image could not be established (a failed git call, an unusable
    tree entry, or a missing HEAD). Callers must mark those paths ``partial``
    and must never classify them as ``created``: the file may well be tracked
    and committed. ``skipped`` maps a path to the limit that excluded it
    (``too_large``, ``max_files``, ``max_bytes``) and sets ``partial``.
    ``reserve_files``/``reserve_bytes`` count what the batch already holds, so
    hydration obeys the same per-checkpoint caps as the pre-snapshot.
    """
    config = store.config
    if not paths:
        return {}, set(), {}, False
    if not head:
        # §N1: an unborn repository has no HEAD but is still a git checkout;
        # its tree is empty, so every path is genuinely new. Outside git the
        # before-image is unknown and must stay failed.
        if isinstance(_git_output(root, ["rev-parse", "--git-dir"]), str):
            return {}, set(), {}, False
        return {}, set(paths), {}, False
    wanted = set(paths)
    ordered = sorted(paths)
    tree: dict[str, tuple[str, int]] = {}
    failed: set[str] = set()

    def absorb(output: str, chunk: set[str]) -> None:
        for record in output.split("\0"):
            if not record or "\t" not in record:
                continue
            meta, path = record.split("\t", 1)
            if path not in chunk:
                continue
            parts = meta.split()
            if len(parts) != 3:
                failed.add(path)
                continue
            mode, kind, sha = parts
            if kind != "blob" or mode in ("120000", "160000"):
                # A symlink or submodule has no restorable blob here.
                failed.add(path)
                continue
            tree[path] = (sha, int(mode, 8) & 0o777)

    def list_chunk(chunk: list[str]) -> None:
        output = _git_output(
            root,
            [
                "ls-tree",
                "-z",
                "--full-tree",
                head,
                "--",
                *[f":(literal){path}" for path in chunk],
            ],
        )
        if not isinstance(output, str):
            failed.update(chunk)
            return
        absorb(output, set(chunk))

    # Chunk by total argument length: 400 long paths already overflow the
    # Windows command line, which made `ls-tree` fail and every path in the
    # chunk look like a new file to the restore. For a large set, one
    # full-tree listing without a pathspec is cheaper than many chunks.
    if sum(len(path) + len(":(literal)") + 1 for path in ordered) > _ARG_LIMIT:
        output = _git_output(root, ["ls-tree", "-r", "-z", "--full-tree", head])
        if not isinstance(output, str):
            failed.update(wanted)
        else:
            absorb(output, wanted)
    else:
        chunk: list[str] = []
        size = 0
        for path in ordered:
            cost = len(path) + len(":(literal)") + 1
            if chunk and size + cost > _ARG_LIMIT:
                list_chunk(chunk)
                chunk = []
                size = 0
            chunk.append(path)
            size += cost
        if chunk:
            list_chunk(chunk)

    if not tree:
        return {}, failed, {}, False

    shas = sorted({sha for sha, _mode in tree.values()})
    # §C12: size every object before reading any of it, so a `git checkout`
    # across large binaries or thousands of files obeys the same limits as a
    # capture instead of loading everything into memory.
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=root)
    if git is None:
        return {}, failed | set(tree), {}, False
    try:
        checked = subprocess.run(
            [git, "-C", str(root), "cat-file", "--batch-check"],
            input=("\n".join(shas) + "\n").encode("ascii"),
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}, failed | set(tree), {}, False
    if checked.returncode != 0:
        return {}, failed | set(tree), {}, False
    sizes: dict[str, int] = {}
    for line in checked.stdout.decode("utf-8", "replace").splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[1] != "blob":
            continue
        try:
            sizes[parts[0]] = int(parts[2])
        except ValueError:
            continue

    accepted: dict[str, tuple[str, int]] = {}
    skipped: dict[str, str] = {}
    partial = False
    total = 0
    for path in ordered:
        if path not in tree:
            continue
        sha, mode = tree[path]
        size = sizes.get(sha)
        if size is None:
            failed.add(path)
            continue
        if size > config.max_file_bytes:
            skipped[path] = "too_large"
            partial = True
            continue
        if reserve_files + len(accepted) >= config.max_files_per_checkpoint:
            skipped[path] = "max_files"
            partial = True
            continue
        if reserve_bytes + total + size > config.max_bytes_per_checkpoint:
            skipped[path] = "max_bytes"
            partial = True
            continue
        accepted[path] = (sha, mode)
        total += size
    if not accepted:
        return {}, failed, skipped, partial

    by_sha: dict[str, list[str]] = {}
    modes: dict[str, int] = {}
    for path, (sha, mode) in accepted.items():
        by_sha.setdefault(sha, []).append(path)
        modes[path] = mode
    shas = sorted(by_sha)
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=root)
    if git is None:
        return {}, failed | set(accepted), skipped, partial
    try:
        completed = subprocess.run(
            [git, "-C", str(root), "cat-file", "--batch"],
            input=("\n".join(shas) + "\n").encode("ascii"),
            capture_output=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}, failed | set(accepted), skipped, partial
    if completed.returncode != 0:
        return {}, failed | set(accepted), skipped, partial
    data = completed.stdout
    position = 0
    refs: dict[str, BlobRef] = {}
    for sha in shas:
        line_end = data.find(b"\n", position)
        if line_end < 0:
            failed.update(by_sha[sha])
            continue
        header = data[position:line_end].split()
        position = line_end + 1
        if len(header) < 3 or header[1] != b"blob":
            failed.update(by_sha[sha])
            continue
        try:
            size = int(header[2])
        except ValueError:
            failed.update(by_sha[sha])
            continue
        blob = data[position : position + size]
        position += size
        if data[position : position + 1] == b"\n":
            position += 1
        for path in by_sha[sha]:
            try:
                refs[path] = store.install_bytes(blob, modes.get(path, 0o644))
            except CheckpointError:
                failed.add(path)
    return refs, failed, skipped, partial


def _current_ref(path: Path) -> BlobRef | None:
    try:
        if path.is_symlink() or not path.is_file():
            return None
        sha256, size = _hash_file(path)
    except OSError:
        return None
    return BlobRef(sha256, size, _stat_mode(path))


def _walk_nongit(
    root: Path, config: CheckpointConfig
) -> tuple[list[str], bool, list[str]]:
    """Walk a non-git tree, reporting directories the ignore set skipped.

    §N2: those directories are never captured, so a shell that changes a file
    inside one is otherwise invisible. The caller reports them as uncovered
    instead of claiming a complete checkpoint.
    """
    ignored = {
        ".git",
        "node_modules",
        ".venv",
        "__pycache__",
        "dist",
        "build",
    }
    paths: list[str] = []
    skipped_dirs: list[str] = []
    for current, dirs, files in os.walk(root, topdown=True):
        kept: list[str] = []
        for name in sorted(dirs):
            full = Path(current) / name
            if full.is_symlink():
                continue
            if name in ignored:
                try:
                    with os.scandir(full) as entries:
                        nonempty = any(True for _ in entries)
                except OSError:
                    nonempty = False
                if nonempty:
                    try:
                        skipped_dirs.append(rel_path(full, root))
                    except ValueError:
                        pass
                continue
            kept.append(name)
        dirs[:] = kept
        for name in sorted(files):
            path = Path(current) / name
            if path.is_symlink() or not path.is_file():
                continue
            try:
                relative = rel_path(path, root)
            except ValueError:
                continue
            paths.append(relative)
            if len(paths) >= config.max_files_per_checkpoint:
                return paths, True, skipped_dirs
    return paths, False, skipped_dirs


def _git_info(worktree: Path) -> dict[str, Any]:
    info: dict[str, Any] = {}
    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=worktree)
    if git is None:
        return info
    try:
        # One subprocess instead of two: the second output line is the full
        # branch ref, or "HEAD" for a detached head. A full ref avoids the
        # shortened/ambiguous names `--abbrev-ref` can return.
        completed = subprocess.run(
            [git, "-C", str(worktree), "rev-parse", "HEAD", "--symbolic-full-name", "HEAD"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            check=False,
        )
        if completed.returncode == 0:
            lines = completed.stdout.splitlines()
            if lines and lines[0].strip():
                info["head"] = lines[0].strip()
            if len(lines) > 1:
                branch = lines[1].strip()
                if branch.startswith("refs/heads/"):
                    info["branch"] = branch[len("refs/heads/") :]
    except (OSError, subprocess.SubprocessError):
        pass
    return info


class CheckpointRecorder:
    """Capture before-images for the gated executor path."""

    def __init__(
        self,
        store: CheckpointStore,
        *,
        worktree_path: str | Path,
        project_path: str | Path,
        config: CheckpointConfig | None = None,
        session_key: str = "",
    ) -> None:
        self.store = store
        self.config = config or store.config
        self.worktree = Path(worktree_path)
        self.project = Path(project_path)
        self.session_key = session_key
        self.turn_id = ""
        self.batch_id = ""
        self.checkpoint_id = ""
        self._entries: dict[str, Entry] = {}
        self._skipped: list[SkippedPath] = []
        self._uncovered: list[str] = []
        self._partial = False
        self._bytes = 0
        self._journal_path: Path | None = None
        self._batch_started = 0.0
        self._last_trigger: dict[str, Any] = {}
        self._manual = False
        self._shell_started = False
        self._shell_snapshot: dict[str, dict[str, Any]] = {}
        self._shell_head: str | None = None
        self._shell_branch: str | None = None
        self._shell_has_git = False
        self._shell_policy: dict[str, Any] = {}
        self._shell_cwd: Path | None = None
        self._needs_git_refresh = False
        self._snapshot_bytes = 0
        self._omitted: set[str] = set()
        self._status_truncated = False
        self._journal_appended: set[str] = set()
        self._label = ""
        self._git_snapshot: dict[str, Any] = {}
        self._git_snapshot_ready = False
        self._quota_checked = False
        self._quota_refused = False
        self._nongit_skipped: set[str] = set()
        self._nongit_incomplete = False

    # ── Lifecycle ───────────────────────────────────────────────────────────

    def begin_turn(self, session_key: str = "") -> None:
        if session_key:
            self.session_key = session_key
        self.turn_id = "turn_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + os.urandom(3).hex()
        # One git snapshot per turn keeps the capture path free of subprocess
        # spawns; shell/git mutations refresh it when the batch closes.
        self._git_snapshot = _git_info(self.worktree)
        self._git_snapshot_ready = True

    def begin_batch(self) -> str:
        if self.batch_id and (self._entries or self._skipped or self._uncovered):
            raise CheckpointError("BATCH_OPEN", "A checkpoint batch is already open")
        if self.batch_id and self._journal_path is not None:
            # An empty but journaled shell pre-snapshot is safe to discard; no
            # mutation was recorded and no final manifest exists yet.
            self._journal_path.unlink(missing_ok=True)
            self.store.invalidate_size()
        self._reset_batch()
        self.batch_id = "batch_" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + os.urandom(4).hex()
        self.checkpoint_id = self.store.new_id()
        self._batch_started = time.time()
        return self.checkpoint_id

    def _reset_batch(self) -> None:
        self.batch_id = ""
        self.checkpoint_id = ""
        self._entries = {}
        self._skipped = []
        self._uncovered = []
        self._partial = False
        self._bytes = 0
        self._journal_path = None
        self._batch_started = 0.0
        self._last_trigger = {}
        self._manual = False
        self._shell_started = False
        self._shell_snapshot = {}
        self._shell_head = None
        self._shell_branch = None
        self._shell_has_git = False
        self._shell_policy = {}
        self._shell_cwd = None
        self._needs_git_refresh = False
        self._snapshot_bytes = 0
        self._omitted = set()
        self._status_truncated = False
        self._journal_appended = set()
        self._label = ""
        self._quota_checked = False
        self._quota_refused = False
        self._nongit_skipped = set()
        self._nongit_incomplete = False

    @property
    def open(self) -> bool:
        return bool(self.batch_id)

    @property
    def partial(self) -> bool:
        return self._partial

    @property
    def uncovered(self) -> list[str]:
        return list(self._uncovered)

    @property
    def skipped(self) -> list[str]:
        """Paths this batch refused to capture, for tool-result metadata."""
        return [item.rel_path for item in self._skipped]

    def set_label(self, label: str) -> None:
        """Set a single-line, bounded label for the next closed manifest."""
        self._label = " ".join(str(label or "").split())[:200]

    # ── Capture ─────────────────────────────────────────────────────────────

    def before_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        cwd: str | Path,
        policy: dict[str, Any],
        call_id: str | None = None,
    ) -> bool:
        """Capture a file target before the runtime mutates it."""
        if tool_name == "bash_execute":
            if not self.config.enabled or self.config.mode == "off":
                return False
            if not self.batch_id:
                self.begin_batch()
            self._last_trigger = {
                "tool": tool_name,
                "call_id": call_id or "",
            }
            if args.get("background"):
                self.mark_uncovered("bash_execute:background")
                return False
            return self.before_shell(cwd=cwd, policy=policy)
        if tool_name not in ("file_write", "file_edit", "file_delete", "file_move"):
            return False
        # file_move carries source/destination instead of path; capture both
        # endpoints so a move is reversible. file_delete uses path.
        raws: list[str] = []
        for key in ("path", "source", "destination"):
            value = args.get(key)
            if isinstance(value, str) and value:
                raws.append(value)
        if not raws:
            return False
        if not self.config.enabled or self.config.mode == "off":
            return False
        if not self.batch_id:
            self.begin_batch()
        self._last_trigger = {"tool": tool_name, "call_id": call_id or ""}
        # Capture every endpoint (a move must be reversible), but report
        # success if any endpoint landed: a brand-new destination has no
        # before-image to capture, and that must not mask the source.
        captured = False
        for raw in raws:
            if self._capture_path(raw, cwd=cwd, policy=policy, source="file_tool"):
                captured = True
        return captured

    def before_git(self, *, cwd: str | Path, policy: dict[str, Any]) -> bool:
        """Mutating git actions use the same dirty-set/HEAD snapshot."""
        return self.before_shell(cwd=cwd, policy=policy)

    def before_shell(self, *, cwd: str | Path, policy: dict[str, Any]) -> bool:
        """Stage the dirty set and recorded HEAD before a shell/git mutation."""
        if not self.config.enabled or self.config.mode == "off":
            return False
        if not self.batch_id:
            self.begin_batch()
        # §C9: the quota is checked before the command runs, not after it has
        # already changed the worktree.
        self._check_quota()
        if self._shell_started:
            return False
        self._shell_started = True
        self._needs_git_refresh = True
        self._shell_policy = policy
        self._shell_cwd = Path(cwd)
        status = _git_status_paths(self.worktree)
        if status is None:
            self._shell_has_git = False
            self._snapshot_nongit()
            self._append_shell_header()
            return True
        self._shell_has_git = True
        self._shell_head, self._shell_branch = _git_head(self.worktree)
        if len(status) > self.config.max_status_entries:
            self._partial = True
            self._status_truncated = True
            # §C2: a path left out of the pre-snapshot must never be promoted
            # at close. It was dirty before the batch, so its before-image is
            # the working tree, not HEAD, and reading HEAD would discard the
            # user's earlier edit on restore.
            for _code, raw_rel in status[self.config.max_status_entries :]:
                try:
                    self._omitted.add(safe_rel_path(raw_rel))
                except ValueError:
                    continue
                self._skip(raw_rel, "max_status_entries")
            status = status[: self.config.max_status_entries]
        pending: list[Entry] = []
        for _code, raw_rel in status:
            try:
                rel = safe_rel_path(raw_rel)
            except ValueError:
                continue
            if rel in self._entries or rel in self._omitted:
                continue
            full = self.worktree / rel
            reason = self._exclusion_reason(rel, full, policy)
            if reason:
                self._skip(rel, reason)
                continue
            if (
                len(self._shell_snapshot) + len(self._entries)
                >= self.config.max_files_per_checkpoint
            ):
                self._partial = True
                self._omitted.add(rel)
                self._skip(rel, "max_files")
                continue
            if full.exists() and not full.is_symlink():
                try:
                    size = full.stat().st_size
                except OSError:
                    # §C2: an unreadable dirty path is also unclassified; at
                    # close it must not be rewound to HEAD or called created.
                    self._skip(rel, "unreadable")
                    self._omitted.add(rel)
                    continue
                if size > self.config.max_file_bytes:
                    self._skip(rel, "too_large")
                    self._partial = True
                    self._omitted.add(rel)
                    continue
                if (
                    self._bytes + self._snapshot_bytes + size
                    > self.config.max_bytes_per_checkpoint
                ):
                    self._skip(rel, "max_bytes")
                    self._partial = True
                    self._omitted.add(rel)
                    continue
                try:
                    ref = self.store.install_blob(
                        full, max_bytes=self.config.max_file_bytes
                    )
                except CheckpointError as error:
                    self._skip(rel, error.code.lower())
                    self._partial = True
                    self._omitted.add(rel)
                    continue
                self._snapshot_bytes += ref.bytes
                self._shell_snapshot[rel] = {"ref": ref, "mode": ref.mode}
                pending.append(Entry(rel, "modified", "shell_dirty", ref, None))
            else:
                self._shell_snapshot[rel] = {"ref": None, "mode": 0o644}
                pending.append(Entry(rel, "created", "shell_dirty", None, None))
        # §3.5: journal the staged pre-snapshot only after every dirty path is
        # recorded, so recovery never mistakes an unstaged dirty file for a
        # clean one and rewinds it to HEAD. It is promoted to the final
        # manifest only if the file actually changed.
        self._append_many(pending)
        self._ensure_journal()
        # §C10: a file tool may have written the header first, so the shell
        # pre-snapshot records its own line (HEAD, omitted paths) instead of
        # relying on a header that never saw a shell trigger.
        self._append_shell_header()
        return True

    def _snapshot_nongit(self) -> None:
        paths, partial, skipped_dirs = _walk_nongit(self.worktree, self.config)
        self._partial = self._partial or partial
        # §C4: remember what the bounded walk did not cover. A file tool that
        # targets a skipped directory or a path past the walk limit cannot
        # prove the file is new, so its before-image must stay unknown.
        self._nongit_skipped.update(skipped_dirs)
        self._nongit_incomplete = self._nongit_incomplete or partial
        # §N2: a shell may change a file inside an ignored directory; say so
        # instead of writing a checkpoint that looks complete.
        for directory in skipped_dirs:
            self._partial = True
            self.mark_uncovered(f"nongit_skipped:{directory}")
        pending: list[Entry] = []
        for rel in paths:
            if rel in self._entries or rel in self._omitted:
                continue
            full = self.worktree / rel
            reason = self._exclusion_reason(rel, full, self._shell_policy)
            if reason:
                self._skip(rel, reason)
                continue
            if (
                len(self._shell_snapshot) + len(self._entries)
                >= self.config.max_files_per_checkpoint
            ):
                self._partial = True
                self._omitted.add(rel)
                self._skip(rel, "max_files")
                continue
            try:
                size = full.stat().st_size
            except OSError:
                self._skip(rel, "unreadable")
                self._omitted.add(rel)
                continue
            if size > self.config.max_file_bytes:
                self._skip(rel, "too_large")
                self._partial = True
                self._omitted.add(rel)
                continue
            if (
                self._bytes + self._snapshot_bytes + size
                > self.config.max_bytes_per_checkpoint
            ):
                self._skip(rel, "max_bytes")
                self._partial = True
                self._omitted.add(rel)
                continue
            try:
                ref = self.store.install_blob(full, max_bytes=self.config.max_file_bytes)
            except CheckpointError as error:
                self._skip(rel, error.code.lower())
                self._partial = True
                self._omitted.add(rel)
                continue
            self._snapshot_bytes += ref.bytes
            self._shell_snapshot[rel] = {"ref": ref, "mode": ref.mode}
            pending.append(Entry(rel, "modified", "shell_dirty", ref, None))
        self._append_many(pending)
        self._ensure_journal()

    def _reconcile_shell(self) -> None:
        if not self._shell_started:
            return
        try:
            if not self._shell_has_git:
                self._reconcile_nongit()
                return
            status_after = _git_status_paths(self.worktree) or []
            head_after, _branch_after = _git_head(self.worktree)
            if head_after and head_after != self._git_snapshot.get("head"):
                # The manifest keeps the pre-batch HEAD as `git.head`; the
                # post-batch HEAD is filled as `after_head` by `_manifest`.
                self._needs_git_refresh = True
            changed = {rel for _code, rel in status_after}
            git_changed: set[str] = set()
            if (
                self._shell_head
                and head_after
                and self._shell_head != head_after
            ):
                git_changed = _git_diff_paths(
                    self.worktree, self._shell_head, head_after
                )
                changed.update(git_changed)

            candidates: set[str] = set(self._shell_snapshot) | changed
            clean: set[str] = set()
            for raw_rel in candidates:
                try:
                    clean.add(safe_rel_path(raw_rel))
                except ValueError:
                    continue
            clean -= set(self._entries)
            clean -= self._omitted
            if self._status_truncated:
                # The pre-snapshot did not see every dirty path, so a path that
                # appeared in neither the snapshot nor a HEAD move cannot be
                # classified safely. Omitted paths were added above.
                clean = (clean & set(self._shell_snapshot)) | (
                    git_changed - self._omitted
                )
            # §C3: a snapshot path with `ref: None` was absent before the
            # batch. Only paths outside the snapshot may come from HEAD, or a
            # file the user had already deleted would be recreated.
            need_head: set[str] = set()
            for rel in clean:
                if rel in self._shell_snapshot:
                    continue
                full = self.worktree / rel
                reason = self._exclusion_reason(rel, full, self._shell_policy)
                if reason:
                    # §C6: never install a HEAD blob for a secret or denied
                    # path just because a shell changed it.
                    self._skip(rel, reason)
                    continue
                need_head.add(rel)
            refs, failed, skipped_head, head_partial = _head_refs(
                self.store,
                self.worktree,
                self._shell_head,
                need_head,
                # §C12: HEAD hydration is part of the same checkpoint, so the
                # staged snapshot and captured entries count against its caps.
                reserve_files=len(self._entries) + len(self._shell_snapshot),
                reserve_bytes=self._bytes + self._snapshot_bytes,
            )
            if head_partial:
                self._partial = True
            for rel, reason in skipped_head.items():
                self._skip(rel, reason)
            if failed:
                self._partial = True
                for rel in sorted(failed):
                    self._skip(rel, "before_unavailable")
                    self.mark_uncovered(f"before_image_unavailable:{rel}")
            for rel in sorted(clean):
                if rel in failed or rel in skipped_head:
                    # §C1: a failed HEAD read is never proof of a new file.
                    continue
                # §N3: the shell pre-snapshot counts against the same cap as
                # captured entries, so a large shell change cannot bypass it.
                # A path already in the snapshot was counted and admitted when
                # the snapshot was taken; only new paths need the check.
                if (
                    rel not in self._shell_snapshot
                    and len(self._entries) + len(self._shell_snapshot)
                    >= self.config.max_files_per_checkpoint
                ):
                    self._partial = True
                    self._omitted.add(rel)
                    self._skip(rel, "max_files")
                    continue
                full = self.worktree / rel
                if self._exclusion_reason(rel, full, self._shell_policy):
                    continue
                current = _current_ref(full)
                snapshot = self._shell_snapshot.get(rel)
                if snapshot is not None:
                    before = snapshot["ref"]
                else:
                    before = refs.get(rel)
                if before is None:
                    if current is None:
                        continue
                    entry = Entry(rel, "created", "shell_git" if rel in git_changed else "shell_dirty", None)
                elif current is None:
                    entry = Entry(rel, "deleted", "shell_git" if rel in git_changed else "shell_dirty", before)
                elif (
                    current.sha256 == before.sha256
                    and current.mode == before.mode
                ):
                    continue
                else:
                    entry = Entry(rel, "modified", "shell_git" if rel in git_changed else "shell_dirty", before)
                self._entries[rel] = entry
                self._bytes += before.bytes if before else 0
                self._append(entry)
        except Exception:  # noqa: BLE001 - shell capture is best effort
            self._partial = True
            self.mark_uncovered("shell_capture_failed")

    def _reconcile_nongit(self) -> None:
        current_paths, partial, skipped_dirs = _walk_nongit(
            self.worktree, self.config
        )
        self._partial = self._partial or partial
        for directory in skipped_dirs:
            self._partial = True
            self.mark_uncovered(f"nongit_skipped:{directory}")
        candidates = (set(self._shell_snapshot) | set(current_paths)) - self._omitted
        for rel in sorted(candidates):
            if rel in self._entries:
                continue
            if (
                rel not in self._shell_snapshot
                and len(self._entries) + len(self._shell_snapshot)
                >= self.config.max_files_per_checkpoint
            ):
                self._partial = True
                self._omitted.add(rel)
                self._skip(rel, "max_files")
                continue
            full = self.worktree / rel
            if self._exclusion_reason(rel, full, self._shell_policy):
                continue
            current = _current_ref(full)
            snapshot = self._shell_snapshot.get(rel)
            before = snapshot["ref"] if snapshot else None
            if before is None:
                if current is None:
                    continue
                entry = Entry(rel, "created", "shell_dirty", None)
            elif current is None:
                entry = Entry(rel, "deleted", "shell_dirty", before)
            elif (
                current.sha256 == before.sha256
                and current.mode == before.mode
            ):
                continue
            else:
                entry = Entry(rel, "modified", "shell_dirty", before)
            self._entries[rel] = entry
            self._bytes += before.bytes if before else 0
            self._append(entry)

    def capture_path(
        self,
        raw: str,
        *,
        cwd: str | Path,
        policy: dict[str, Any],
        source: str = "manual",
    ) -> bool:
        """Capture one path for a user-invoked checkpoint."""
        if not self.config.enabled or self.config.mode == "off":
            return False
        if not self.batch_id:
            self.begin_batch()
        self._manual = True
        self._last_trigger = {"tool": "checkpoint_create", "call_id": ""}
        # A human-invoked checkpoint is never refused for store quota.
        return self._capture_path(
            raw, cwd=cwd, policy=policy, source=source, check_quota=False
        )

    def _capture_path(
        self,
        raw: str,
        *,
        cwd: str | Path,
        policy: dict[str, Any],
        source: str,
        check_quota: bool = True,
    ) -> bool:
        if check_quota:
            self._check_quota()
        try:
            resolved = pyops.resolve_path(raw, cwd, policy)
        except Exception:
            # The operation will surface its own denial; a checkpoint must not
            # turn a policy denial into a capture error.
            return False
        full = Path(resolved)
        try:
            if not is_within(full, self.worktree):
                self._skip(full.name, "outside_worktree")
                return False
            rel = rel_path(full, self.worktree)
            rel = safe_rel_path(rel)
        except ValueError:
            self._skip(full.name, "outside_worktree")
            return False
        if not rel or rel in self._entries:
            return rel in self._entries
        reason = self._exclusion_reason(rel, full, policy)
        if reason:
            self._skip(rel, reason)
            return False
        used = len(self._entries)
        if self._shell_started:
            used += len(self._shell_snapshot)
        if (
            rel not in self._shell_snapshot
            and used >= self.config.max_files_per_checkpoint
        ):
            self._partial = True
            self._skip(rel, "max_files")
            return False

        if self._shell_started:
            # §C4: a shell already ran in this batch, so the bytes on disk are
            # the post-shell state. The before-image is the pre-shell snapshot
            # (or HEAD); a path in neither was created by the batch, unless it
            # was omitted from the snapshot as unclassifiable (§C2).
            known, before = self._shell_before(rel)
            if not known:
                self._partial = True
                self._skip(rel, "before_unavailable")
                if self.config.mode == "required" and source != "manual":
                    # §3.4: a required-mode file tool must not run when its
                    # before-image cannot be captured; returning False would
                    # let the write proceed with no rewind point. The tool is
                    # refused, so no `uncovered` write is recorded.
                    raise CheckpointError(
                        "CHECKPOINT_FAILED",
                        f"Cannot capture the before-image for {rel}; the change "
                        "was refused because checkpoint mode is 'required'",
                        paths=[rel],
                    )
                self.mark_uncovered(f"before_image_unavailable:{rel}")
                return False
            entry = Entry(
                rel_path=rel,
                kind="created" if before is None else "modified",
                source=source,
                before=before,
                after_sha256=None,
            )
            self._bytes += before.bytes if before else 0
            self._entries[rel] = entry
            self._append(entry)
            return True

        if full.exists():
            if full.is_symlink():
                self._skip(rel, "symlink")
                return False
            try:
                size = full.stat().st_size
            except OSError:
                self._skip(rel, "unreadable")
                return False
            if size > self.config.max_file_bytes:
                self._skip(rel, "too_large")
                if self.config.mode == "required":
                    raise CheckpointError(
                        "CHECKPOINT_FAILED",
                        f"File exceeds checkpoint max_file_bytes: {rel}",
                        paths=[rel],
                    )
                return False
            if self._bytes + size > self.config.max_bytes_per_checkpoint:
                self._partial = True
                self._skip(rel, "max_bytes")
                return False
            try:
                ref = self.store.install_blob(
                    full, max_bytes=self.config.max_file_bytes
                )
            except CheckpointError as error:
                self._skip(rel, error.code.lower())
                if self.config.mode == "required":
                    raise CheckpointError(
                        "CHECKPOINT_FAILED",
                        f"Could not snapshot {rel}: {error}",
                        paths=[rel],
                    ) from error
                return False
            self._bytes += ref.bytes
            entry = Entry(
                rel_path=rel,
                kind="modified",
                source=source,
                before=ref,
                after_sha256=None,
            )
        else:
            # A manual checkpoint may be taken after a file was deleted. The
            # working tree has no bytes to copy, but the recorded HEAD still
            # has the content, so hydrate it from the object store.
            before = None
            if source == "manual":
                head, _branch = _git_head(self.worktree)
                refs, failed, skipped_head, head_partial = _head_refs(
                    self.store,
                    self.worktree,
                    head,
                    {rel},
                    reserve_files=len(self._entries),
                    reserve_bytes=self._bytes,
                )
                if head_partial:
                    self._partial = True
                if rel in skipped_head:
                    self._skip(rel, skipped_head[rel])
                    return False
                if rel in failed:
                    # An unreadable HEAD entry is not proof the file was new.
                    self._partial = True
                    self._skip(rel, "before_unavailable")
                    self.mark_uncovered(f"before_image_unavailable:{rel}")
                    return False
                before = refs.get(rel)
            if before is not None:
                self._bytes += before.bytes
                entry = Entry(
                    rel_path=rel,
                    kind="modified",
                    source=source,
                    before=before,
                    after_sha256=None,
                )
            else:
                entry = Entry(
                    rel_path=rel,
                    kind="created",
                    source=source,
                    before=None,
                    after_sha256=None,
                )

        self._entries[rel] = entry
        self._append(entry)
        return True

    def _shell_before(self, rel: str) -> tuple[bool, BlobRef | None]:
        """Return ``(known, before)`` for a path captured after a shell stage.

        ``known`` is false when HEAD could not be read or the pre-snapshot
        omitted the path, so the caller must not guess ``created``. A path in
        neither the pre-snapshot nor HEAD was created by the batch, and its
        before-image is ``None``.
        """
        if rel in self._shell_snapshot:
            return True, self._shell_snapshot[rel]["ref"]
        if rel in self._omitted:
            # §C2/§C4: the pre-snapshot left this path out as unclassifiable
            # (it was dirty before the batch), so neither the snapshot nor
            # HEAD is its before-image. Never call it new.
            return False, None
        if not self._shell_head:
            # No recorded HEAD. In a non-git tree the snapshot covers every
            # file, so anything outside it was created by the batch. In an
            # unborn repository (§N1) the tree is empty, but a gitignored file
            # is still not proof of a new file: a restore must not delete it.
            if self._shell_has_git:
                ignored = _git_output(
                    self.worktree, ["check-ignore", "-q", "--", rel]
                )
                if isinstance(ignored, str):
                    return False, None
            elif self._nongit_incomplete or any(
                rel == directory or rel.startswith(directory + "/")
                for directory in self._nongit_skipped
            ):
                # §C4: the non-git walker skipped this directory or stopped
                # at the file cap, so an on-disk path outside the snapshot may
                # predate the shell. Its before-image is unknown, not "new".
                return False, None
            return True, None
        refs, failed, skipped, _partial = _head_refs(
            self.store,
            self.worktree,
            self._shell_head,
            {rel},
            reserve_files=len(self._entries) + len(self._shell_snapshot),
            reserve_bytes=self._bytes + self._snapshot_bytes,
        )
        if rel in failed or rel in skipped:
            return False, None
        if refs.get(rel) is None:
            # §C4: a gitignored file that existed before the shell is not in
            # HEAD and not in the git-status snapshot. Its before-image is
            # unknown, not "created"; a restore must not delete it.
            ignored = _git_output(
                self.worktree, ["check-ignore", "-q", "--", rel]
            )
            if isinstance(ignored, str):
                return False, None
        return True, refs.get(rel)

    def _check_quota(self) -> None:
        """Refuse a required-mode capture before it mutates the worktree.

        §C9: the quota used to be checked only at close, after the tool had
        already changed files. One check per batch is enough; recovery never
        runs inside a batch.
        """
        if self._quota_refused:
            raise CheckpointError(
                "CHECKPOINT_QUOTA",
                "The checkpoint store is over quota; the change was refused",
            )
        if self._quota_checked:
            return
        self._quota_checked = True
        limit = int(getattr(self.config, "max_store_bytes", 0) or 0)
        if limit <= 0 or self.store.store_size() <= limit:
            return
        try:
            self.store.gc(force=True)
        except Exception:
            pass
        if self.store.store_size() > limit and self.config.mode == "required":
            self._quota_refused = True
            raise CheckpointError(
                "CHECKPOINT_QUOTA",
                f"Checkpoint store exceeds its {limit}-byte quota after GC; "
                "the change was refused because checkpoint mode is 'required'",
            )

    def _shell_trigger(self) -> dict[str, Any]:
        trigger: dict[str, Any] = {"shell": True}
        # §C2: recovery must apply the same rule as the close path. Paths the
        # pre-snapshot could not classify are never promoted.
        if self._omitted:
            trigger["omitted"] = sorted(self._omitted)[: self.config.max_status_entries]
        if self._status_truncated:
            trigger["truncated"] = True
        denied = list((self._shell_policy or {}).get("denied_globs") or [])
        if denied:
            # §C6: startup recovery applies the same denied globs as the close.
            trigger["denied_globs"] = denied[:200]
        return trigger

    def _append_shell_header(self) -> None:
        """Record the shell pre-snapshot as its own journal line (§C10)."""
        if not self.batch_id:
            return
        if self._journal_path is None:
            self._ensure_journal()
        if self._journal_path is None:
            return
        payload: dict[str, Any] = {
            "type": "shell",
            "git": {"head": self._shell_head, "branch": self._shell_branch},
            "trigger": self._shell_trigger(),
            "skipped": [item.to_dict() for item in self._skipped],
        }
        if not self._shell_has_git:
            # §C10: there is no HEAD to diff against after a crash. Record the
            # bounded pre-shell file set so recovery can tell a file the
            # command created from one the walker never visited.
            payload["nongit"] = {
                "paths": sorted(self._shell_snapshot),
                "skipped_dirs": sorted(self._nongit_skipped),
                "complete": not self._nongit_incomplete,
            }
        append_json_line(self._journal_path, payload)
        self.store.invalidate_size()

    def _ensure_journal(self) -> None:
        """Create the intent journal header before the first mutation."""
        if not self.batch_id:
            self.begin_batch()
        if self._journal_path is not None:
            return
        self._journal_path = self.store.journal_dir / f"{self.batch_id}.jsonl"
        append_json_line(
            self._journal_path,
            {
                "type": "header",
                "manifest": self._manifest(entries=[]).to_dict(),
                "owner": journal_owner(),
            },
        )
        self.store.invalidate_size()

    def _append(self, entry: Entry) -> None:
        self._append_many([entry])

    def _append_many(self, entries: list[Entry]) -> None:
        """Append entries with at most one journal open/fsync for the batch."""
        if not entries:
            return
        if not self.batch_id:
            self.begin_batch()
        fresh = [
            entry for entry in entries if entry.rel_path not in self._journal_appended
        ]
        if not fresh:
            return
        for entry in fresh:
            self._journal_appended.add(entry.rel_path)
        if self._journal_path is None:
            self._journal_path = self.store.journal_dir / f"{self.batch_id}.jsonl"
            payloads = [
                {
                    "type": "header",
                    "manifest": self._manifest(entries=[]).to_dict(),
                    "owner": journal_owner(),
                },
                *({"type": "entry", "entry": entry.to_dict()} for entry in fresh),
            ]
        else:
            payloads = [
                {"type": "entry", "entry": entry.to_dict()} for entry in fresh
            ]
        append_json_lines(self._journal_path, payloads)
        self.store.invalidate_size()

    def _skip(self, rel: str, reason: str) -> None:
        if not rel:
            return
        if any(item.rel_path == rel for item in self._skipped):
            return
        self._skipped.append(SkippedPath(rel_path=rel, reason=reason))

    def mark_uncovered(self, name: str) -> None:
        if name not in self._uncovered:
            self._uncovered.append(name)

    def after_native(
        self, tool_name: str, touched_paths: list[str] | None = None
    ) -> bool:
        """Record a native tool that may have written outside the captured paths.

        Native tools cannot provide a before-image, so their declared paths are
        reporting-only `uncovered` entries. A tool that declares no paths is
        recorded by name. This never fails the tool call.
        """
        if not self.config.enabled or self.config.mode == "off":
            return False
        if not self.batch_id:
            self.begin_batch()
        paths = [
            str(item).replace("\\", "/").strip()
            for item in (touched_paths or [])
            if str(item).strip()
        ]
        note = tool_name if not paths else f"{tool_name}:{','.join(paths)}"
        self.mark_uncovered(note[:500])
        self._last_trigger = {"tool": tool_name, "call_id": ""}
        if tool_name == "git":
            # A mutating git action can move HEAD even when it is not routed
            # through the shell capture path.
            self._needs_git_refresh = True
        return True

    def _exclusion_reason(
        self,
        rel: str,
        full: Path,
        policy: dict[str, Any] | None = None,
    ) -> str | None:
        """Return why a path must never be copied, or ``None``."""
        if rel == ".git" or rel.startswith(".git/"):
            return "internal"
        if is_within(full, self.store.root):
            return "internal"
        if is_within(full, self.store.journal_dir):
            return "internal"
        # The registry and lock directories live under the config directory.
        config_root = Path(self.config.dir).parent if self.config.dir else Path.home() / ".unboundcode"
        try:
            if is_within(full, config_root / "worktrees") or is_within(
                full, config_root / "locks"
            ):
                return "internal"
        except OSError:
            pass
        for pattern in self.config.exclude:
            if _matches(pattern, rel):
                return "secret"
        # §3.9: a path the active sandbox denies is never copied into the
        # store, even when a shell command dirties it outside the file tools.
        for pattern in (policy or {}).get("denied_globs") or []:
            if _denied_match(pattern, rel, full):
                return "denied"
        return None

    def _excluded(
        self,
        rel: str,
        full: Path,
        policy: dict[str, Any] | None = None,
    ) -> bool:
        return self._exclusion_reason(rel, full, policy) is not None

    def _manifest(
        self, *, entries: list[Entry], refresh: bool = False
    ) -> CheckpointManifest:
        if not self._git_snapshot_ready:
            self._git_snapshot = _git_info(self.worktree)
            self._git_snapshot_ready = True
        git = dict(self._git_snapshot)
        # A shell/git batch may move HEAD. The manifest's base head and branch
        # describe the state before the batch; the post-batch values only go in
        # after_head/after_branch. Keep the turn snapshot at the pre-batch state
        # until the manifest is built, then advance it for the next batch.
        if self._shell_started and self._shell_has_git:
            if self._shell_head:
                git["head"] = self._shell_head
            if self._shell_branch:
                git["branch"] = self._shell_branch
            else:
                git.pop("branch", None)
        after = _git_info(self.worktree) if refresh else git
        if after.get("head"):
            git["after_head"] = after["head"]
        if after.get("branch"):
            git["after_branch"] = after["branch"]
        trigger = dict(self._last_trigger)
        if self._shell_started:
            # Startup recovery uses this marker to reconstruct a shell batch
            # from the recorded HEAD. File-only batches must never trigger it.
            trigger.update(self._shell_trigger())
        manifest = CheckpointManifest(
            id=self.checkpoint_id,
            state="open",
            created_at=self._batch_started or time.time(),
            label=self._label
            or f"{self.turn_id or 'turn'} / {self._last_trigger.get('tool', 'file_tool')}",
            session_key=self.session_key,
            turn_id=self.turn_id,
            batch_id=self.batch_id,
            project_path=str(self.project),
            worktree_path=str(self.worktree),
            git=git,
            trigger=trigger,
            entries=entries,
            skipped=list(self._skipped),
            uncovered=list(self._uncovered),
            partial=self._partial,
            bytes=self._bytes,
        )
        if after.get("head"):
            self._git_snapshot = {"head": after["head"]}
            if after.get("branch"):
                self._git_snapshot["branch"] = after["branch"]
            self._git_snapshot_ready = True
        return manifest

    # ── Close ───────────────────────────────────────────────────────────────

    def end_batch(self) -> CheckpointSummary | None:
        if not self.batch_id:
            return None
        try:
            self._reconcile_shell()
            if not self._entries and not self._skipped and not self._uncovered:
                # A read-only shell command staged the dirty set but changed
                # nothing: discard the intent journal with the empty batch.
                if self._journal_path is not None:
                    self._journal_path.unlink(missing_ok=True)
                    self.store.invalidate_size()
                return None
            reconciled: list[Entry] = []
            for entry in list(self._entries.values()):
                full = self.worktree / entry.rel_path
                current: BlobRef | None = None
                if full.exists() and not full.is_symlink():
                    try:
                        sha256, size = _hash_file(full)
                        current = BlobRef(sha256, size, _stat_mode(full))
                    except OSError:
                        current = None
                if entry.before is None:
                    if current is None:
                        continue
                    entry.kind = "created"
                    entry.after_sha256 = current.sha256
                    reconciled.append(entry)
                elif current is None:
                    entry.kind = "deleted"
                    entry.after_sha256 = None
                    reconciled.append(entry)
                elif (
                    current.sha256 == entry.before.sha256
                    and current.mode == entry.before.mode
                ):
                    # A manual checkpoint is a point in time, not a batch that
                    # must have changed something. Keep its before image even
                    # when the file is still unchanged at close.
                    if self._manual and entry.source == "manual":
                        entry.kind = "modified"
                        entry.after_sha256 = current.sha256
                        reconciled.append(entry)
                    continue
                else:
                    entry.kind = "modified"
                    entry.after_sha256 = current.sha256
                    reconciled.append(entry)
            if not reconciled:
                # §C5/§C8: entries that ended up unchanged leave no manifest,
                # and the journal must go with them or the next startup turns
                # it into an `interrupted` checkpoint. A manual checkpoint and
                # an uncovered tool still deserve a record.
                if not self._manual and not self._uncovered:
                    if self._journal_path is not None:
                        self._journal_path.unlink(missing_ok=True)
                        self.store.invalidate_size()
                    return None
            manifest = self._manifest(
                entries=reconciled,
                refresh=self._needs_git_refresh or self._shell_started,
            )
            manifest.state = "closed"
            manifest.closed_at = time.time()
            manifest.partial = self._partial
            self.store.write_manifest(manifest)
            self.store.audit(
                "checkpoint:create",
                {
                    "checkpoint_id": manifest.id,
                    "turn_id": manifest.turn_id,
                    "worktree_path": manifest.worktree_path,
                    "files": len(reconciled),
                    "bytes": manifest.bytes,
                    "rel_paths": [entry.rel_path for entry in reconciled][:2000],
                    "skipped": len(manifest.skipped),
                    "uncovered": list(manifest.uncovered)[:100],
                    "partial": manifest.partial,
                },
                session_id=manifest.session_key,
            )
            if self._journal_path is not None:
                self._journal_path.unlink(missing_ok=True)
                self.store.invalidate_size()
            # Per-session/time/quota retention runs at batch close. Store GC is
            # separately rate-limited to once a day unless forced by the CLI.
            try:
                self.store.prune()
            except Exception:
                pass
            summary = CheckpointSummary(
                checkpoint_id=manifest.id,
                files=len(reconciled),
                bytes=manifest.bytes,
                skipped=[item.rel_path for item in manifest.skipped],
                partial=manifest.partial,
                uncovered=list(manifest.uncovered),
            )
            try:
                self._reject_if_over_quota(manifest)
            except CheckpointError as error:
                # §C9: the manifest is already written and kept. Attach the
                # summary so the executor can still report the checkpoint id
                # before the over-quota refusal reaches the caller.
                error.summary = summary
                raise
            return summary
        finally:
            self._reset_batch()

    def _reject_if_over_quota(self, manifest: CheckpointManifest) -> None:
        """GC once, then refuse further required writes.

        §C9: the manifest is kept because the tools already ran; deleting it
        would make a completed change impossible to restore. §R6: GC never
        runs with a grace window under five minutes, or it could delete a blob
        another capture has installed but not journaled yet.
        """
        limit = int(getattr(self.config, "max_store_bytes", 0) or 0)
        if limit <= 0 or self.store.store_size() <= limit:
            return
        try:
            self.store.gc(force=True)
        except Exception:
            pass
        if self.store.store_size() <= limit:
            return
        if self.config.mode != "required":
            return
        raise CheckpointError(
            "CHECKPOINT_QUOTA",
            f"Checkpoint store exceeds its {limit}-byte quota after GC; "
            f"checkpoint {manifest.id} was kept but further required writes "
            "are refused",
        )

    def discard(self) -> None:
        if self._journal_path is not None:
            self._journal_path.unlink(missing_ok=True)
            self.store.invalidate_size()
        self._reset_batch()


def _denied_match(pattern: str, rel: str, full: Path) -> bool:
    """Match a sandbox denied glob against the absolute and relative path."""
    expanded = os.path.expanduser(str(pattern)).replace("\\", "/")
    if not expanded:
        return False
    candidates = [str(full).replace("\\", "/"), rel.replace("\\", "/")]
    return any(
        fnmatch.fnmatch(candidate, expanded)
        or fnmatch.fnmatch(candidate.lower(), expanded.lower())
        for candidate in candidates
    )


def _matches(pattern: str, rel: str) -> bool:
    """Match a secret pattern against a repo-relative path.

    Slash-free patterns match the basename at any depth; ``**/`` patterns match
    the suffix at any depth. This keeps nested ``api/.env`` covered.
    """
    rel = rel.replace("\\", "/")
    pattern = pattern.replace("\\", "/")
    if not pattern:
        return False
    if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel.lower(), pattern.lower()):
        return True
    if pattern.startswith("**/"):
        suffix = pattern[3:]
        return fnmatch.fnmatch(rel, f"*{suffix}") or fnmatch.fnmatch(
            Path(rel).name, suffix
        )
    if "/" not in pattern:
        return fnmatch.fnmatch(Path(rel).name, pattern)
    if pattern.startswith("/"):
        return False
    # §C7: a directory pattern such as `.aws/**` or `.ssh/config` also covers
    # the same path at any depth, not only at the repository root.
    at_depth = f"*/{pattern}"
    return fnmatch.fnmatch(rel, at_depth) or fnmatch.fnmatch(
        rel.lower(), at_depth.lower()
    )

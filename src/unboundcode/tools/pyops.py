"""Tool runtime implementations.

This module owns the file, search, and shell operations. It enforces the hard
caps, ignore rules, atomic writes, read hashes, and process-tree cleanup. The
agent loop keeps the permission decision, the model-facing schemas, and the
repair/retry policy.
"""

from __future__ import annotations

import asyncio
import codecs
import difflib
import fnmatch
import hashlib
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator

from unboundcode.provider_env import scrubbed_env
from unboundcode.tools import limits

GENERATED_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "target",
    "dist",
    "build",
    ".next",
    "out",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "coverage",
}


class ToolOpError(RuntimeError):
    """A structured runtime failure with a contract error code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details or {}


def _posix_process_table() -> dict[int, int]:
    """Return ``{pid: ppid}`` for the visible processes on this machine."""
    table: dict[int, int] = {}
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            entries = list(proc_root.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text(
                    encoding="utf-8", errors="replace"
                )
                # Fields after the closing parenthesis: state, ppid, ...
                rest = stat.rsplit(")", 1)[1].split()
                table[int(entry.name)] = int(rest[1])
            except (OSError, ValueError, IndexError):
                continue
        if table:
            return table
    try:
        completed = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return table
    for line in completed.stdout.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            table[int(parts[0])] = int(parts[1])
        except ValueError:
            continue
    return table


def _descendant_pids(pid: int) -> set[int]:
    """Return every live descendant of *pid*, not including *pid*."""
    children: dict[int, list[int]] = {}
    for child, parent in _posix_process_table().items():
        children.setdefault(parent, []).append(child)
    found: set[int] = set()
    stack = [pid]
    while stack:
        current = stack.pop()
        for child in children.get(current, ()):
            if child == pid or child in found:
                continue
            found.add(child)
            stack.append(child)
    return found


def kill_tree(pid: int) -> None:
    """Kill a process and its descendants."""
    if pid <= 0:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            capture_output=True,
            check=False,
        )
        return
    # Collect descendants before the first signal. A sandboxed command
    # (bwrap --new-session) or one that calls setsid runs in another process
    # group; killing only the root group leaves that tree alive, and the
    # parent exits as soon as it is signalled.
    descendants = _descendant_pids(pid)
    own_pid = os.getpid()
    try:
        own_group = os.getpgrp()
    except OSError:
        own_group = -1

    def _targets() -> tuple[set[int], set[int]]:
        pids = {pid, *descendants}
        pids.discard(own_pid)
        groups: set[int] = set()
        for target in pids:
            try:
                group = os.getpgid(target)
            except OSError:
                continue
            if group > 0 and group != own_group:
                groups.add(group)
        return pids, groups

    def _send(sig: signal.Signals) -> None:
        pids, groups = _targets()
        for group in groups:
            try:
                os.killpg(group, sig)
            except OSError:
                pass
        for target in pids:
            try:
                os.kill(target, sig)
            except OSError:
                pass

    # Ask politely first so processes can clean up, then force the whole tree.
    _send(signal.SIGTERM)
    time.sleep(0.15)
    _send(signal.SIGKILL)


# ── Path and encoding helpers ────────────────────────────────────────────────


def _resolve(raw: str, cwd: str | Path, policy: dict[str, Any]) -> Path:
    # L3: resolution uses realpath (symlinks and junctions) then opens by path.
    # A concurrent same-user process could swap a symlink between those steps;
    # that attacker already runs code as this user, so this race is documented,
    # not treated as a boundary.
    path = Path(os.path.expanduser(str(raw)))
    if not path.is_absolute():
        path = Path(cwd) / path
    path = Path(os.path.realpath(path))

    roots = policy.get("allowed_roots") or []
    resolved_roots = [Path(os.path.realpath(os.path.expanduser(str(root)))) for root in roots]
    if resolved_roots and not any(path == root or root in path.parents for root in resolved_roots):
        raise ToolOpError(
            "OUTSIDE_ALLOWED_ROOTS",
            f"Path is outside the allowed roots: {path}",
        )

    candidates = [str(path).replace("\\", "/")]
    for root in resolved_roots:
        try:
            candidates.append(str(path.relative_to(root)).replace("\\", "/"))
        except ValueError:
            continue

    approved = {
        os.path.normcase(os.path.realpath(os.path.expanduser(str(item))))
        for item in (policy.get("approved_denied_paths") or [])
        if item
    }
    if os.path.normcase(str(path)) not in approved and matches_denied_globs(
        candidates, policy.get("denied_globs") or []
    ):
        raise ToolOpError(
            "PERMISSION_DENIED",
            f"Path matches a denied pattern: {path}",
        )
    return path


def matches_denied_globs(candidates: list[str], patterns: list[Any]) -> bool:
    """Shared denied-glob matcher for the sandbox and the swarm commit guard."""
    for pattern in patterns:
        expanded = os.path.expanduser(str(pattern)).replace("\\", "/")
        if not expanded:
            continue
        for candidate in candidates:
            if fnmatch.fnmatch(candidate, expanded) or fnmatch.fnmatch(
                candidate.lower(), expanded.lower()
            ):
                return True
            # N11: a protected directory itself (for ~/.ssh/*) is not a match
            # for the wildcard, so probe it as a directory.
            if expanded.endswith("/*") and fnmatch.fnmatch(
                candidate.rstrip("/") + "/x", expanded
            ):
                return True
            # Check ancestors as well, so a protected nested file is not
            # reachable by resolving its parent directory.
            parent = candidate.rstrip("/")
            while "/" in parent:
                parent = parent.rsplit("/", 1)[0]
                if fnmatch.fnmatch(parent, expanded) or fnmatch.fnmatch(
                    parent.lower(), expanded.lower()
                ):
                    return True
    return False


def resolve_path(raw: str, cwd: str | Path, policy: dict[str, Any]) -> Path:
    """Public wrapper for the policy-checked path resolver."""
    return _resolve(raw, cwd, policy)


def _hash(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _max_file_bytes(caps: dict[str, Any], policy: dict[str, Any]) -> int:
    """The effective per-file cap: the runtime limit and the policy snapshot."""
    return min(
        int(caps.get("max_file_bytes", limits.MAX_FILE_BYTES)),
        int(policy.get("max_file_bytes", limits.MAX_FILE_BYTES)),
        limits.MAX_FILE_BYTES,
    )


def _check_path_policy(path: Path, policy: dict[str, Any]) -> bool:
    """Apply the policy to a path discovered by a search or listing."""
    try:
        _resolve(str(path), path.parent, policy)
    except ToolOpError:
        return False
    return True


def _decode(raw: bytes) -> str:
    if raw.startswith(codecs.BOM_UTF8):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ToolOpError("BINARY_FILE", "File has a UTF-8 BOM but is not valid UTF-8") from error
    if raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        try:
            return raw.decode("utf-16")
        except UnicodeDecodeError as error:
            raise ToolOpError("BINARY_FILE", "File has a UTF-16 BOM but is not valid UTF-16") from error
    if b"\x00" in raw:
        raise ToolOpError("BINARY_FILE", "File is binary")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ToolOpError("BINARY_FILE", "File is not valid UTF-8") from error


def _split_inclusive_newline(text: str) -> list[str]:
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _line_slices(text: str) -> list[dict[str, Any]]:
    lines = []
    start = 0
    for chunk in _split_inclusive_newline(text):
        end = start + len(chunk)
        content_end = end
        if chunk.endswith("\n"):
            content_end -= 1
            if content_end > start and text[content_end - 1] == "\r":
                content_end -= 1
        lines.append(
            {
                "text": text[start:content_end],
                "start": start,
                "content_end": content_end,
            }
        )
        start += len(chunk)
    return lines


def _normalize_eol(text: str, crlf: bool) -> str:
    normalized = text.replace("\r\n", "\n")
    return normalized.replace("\n", "\r\n") if crlf else normalized


# ── Ignore rules ────────────────────────────────────────────────────────────


def _parse_ignore_lines(content: str, base: str) -> list[tuple[str, bool, str]]:
    rules: list[tuple[str, bool, str]] = []
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        rules.append((line[1:] if negated else line, negated, base))
    return rules


def _parse_ignore_file(path: Path, base: str = "") -> list[tuple[str, bool, str]]:
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return _parse_ignore_lines(content, base)


def _load_ignore_rules(
    directory: Path, base: str
) -> list[tuple[str, bool, str]]:
    rules: list[tuple[str, bool, str]] = []
    for name in (".gitignore", ".ignore"):
        rules.extend(_parse_ignore_file(directory / name, base))
    return rules


def _git_repo_root(start: Path) -> Path | None:
    """The nearest directory at or above ``start`` that contains ``.git``."""
    current = start if start.is_dir() else start.parent
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_global_ignore_path() -> Path:
    """Git's ``core.excludesFile``, or its default XDG location."""
    try:
        from unboundcode.binaries import resolve_binary

        git = resolve_binary("git", workspace=Path.cwd())
        if git is None:
            raise OSError("git unavailable")
        completed = subprocess.run(
            [git, "config", "--get", "core.excludesFile"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        value = completed.stdout.strip()
        if completed.returncode == 0 and value:
            return Path(os.path.expanduser(value))
    except (OSError, subprocess.SubprocessError):
        pass
    config_home = os.environ.get("XDG_CONFIG_HOME")
    base = Path(config_home) if config_home else Path.home() / ".config"
    return base / "git" / "ignore"


def _repo_level_ignore_rules(root: Path) -> list[tuple[str, bool, str]]:
    """Git's global excludes and ``.git/info/exclude``, inside a repository.

    Both are relative to the repository root. When the walk starts in a
    subdirectory, only basename patterns are safe to apply; a path pattern is
    skipped rather than matched against the wrong prefix.
    """
    repo = _git_repo_root(root)
    if repo is None:
        return []

    rules = _parse_ignore_file(_git_global_ignore_path())
    rules.extend(_parse_ignore_file(repo / ".git" / "info" / "exclude"))

    if repo != root:
        rules = [
            rule
            for rule in rules
            if "/" not in rule[0].lstrip("/").rstrip("/")
        ]
    return rules


def _is_ignored(
    relative: str, name: str, rules: list[tuple[str, bool, str]]
) -> bool:
    ignored = False
    relative = relative.replace("\\", "/")
    for pattern, negated, base in rules:
        local = relative
        if base:
            prefix = base + "/"
            if not relative.startswith(prefix):
                continue
            local = relative[len(prefix) :]
        cleaned = pattern.lstrip("/").rstrip("/")
        target = local if ("/" in cleaned or cleaned.startswith("**")) else name
        stripped = cleaned[3:] if cleaned.startswith("**/") else cleaned
        if (
            fnmatch.fnmatch(target, cleaned)
            or fnmatch.fnmatch(local, cleaned)
            or fnmatch.fnmatch(local, stripped)
            or fnmatch.fnmatch(name, stripped)
        ):
            ignored = not negated
    return ignored


def _walk_project(
    root: Path,
    *,
    include_ignored: bool = False,
    show_hidden: bool = False,
) -> Iterator[tuple[Path, str, bool]]:
    """Yield ``(path, relative, is_dir)`` under *root*.

    Ignore files, generated directories, and hidden names are applied exactly
    as the file tools apply them, so path completion never offers a vendored
    or ignored file.
    """

    root_rules = (
        []
        if include_ignored
        else _repo_level_ignore_rules(root) + _load_ignore_rules(root, "")
    )
    rules_by_dir: dict[Path, list[tuple[str, bool, str]]] = {root: root_rules}
    for current, dirs, files in os.walk(root, topdown=True):
        current_path = Path(current)
        rules = rules_by_dir.get(current_path, root_rules)
        if current_path != root and not include_ignored:
            base = str(current_path.relative_to(root)).replace("\\", "/")
            rules = rules + _load_ignore_rules(current_path, base)
        kept_dirs = []
        for name in sorted(dirs):
            if name in GENERATED_DIRS:
                continue
            if not show_hidden and name.startswith("."):
                continue
            relative = str(current_path.joinpath(name).relative_to(root)).replace("\\", "/")
            if not include_ignored and _is_ignored(relative, name, rules):
                continue
            kept_dirs.append(name)
            rules_by_dir[current_path / name] = rules
            yield current_path / name, relative, True
        dirs[:] = kept_dirs
        for name in sorted(files):
            if not show_hidden and name.startswith("."):
                continue
            if name in (".gitignore", ".ignore"):
                continue
            path = current_path / name
            relative = str(path.relative_to(root)).replace("\\", "/")
            if not include_ignored and _is_ignored(relative, name, rules):
                continue
            yield path, relative, False


def _iter_files(
    root: Path,
    *,
    include_ignored: bool = False,
    show_hidden: bool = False,
) -> Iterator[tuple[Path, str]]:
    for path, relative, is_dir in _walk_project(
        root, include_ignored=include_ignored, show_hidden=show_hidden
    ):
        if not is_dir:
            yield path, relative


def iter_project_paths(root: Path) -> Iterator[tuple[str, bool]]:
    """Relative paths and directory flags for ``@`` completion.

    The palette lists the real workspace tree, so it is independent of git:
    untracked, ignored, and hidden files all appear. Only ``.git`` metadata is
    skipped. A fast ``os.scandir`` walk keeps the full index cheap.
    """

    root_path = Path(root)
    stack: list[tuple[str, str]] = [("", os.fspath(root_path))]
    while stack:
        relative_dir, absolute_dir = stack.pop()
        try:
            with os.scandir(absolute_dir) as scan:
                entries = list(scan)
        except OSError:
            continue
        for entry in entries:
            if entry.name == ".git":
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                is_dir = False
            relative = (
                f"{relative_dir}/{entry.name}" if relative_dir else entry.name
            )
            yield relative, is_dir
            if is_dir:
                stack.append((relative, entry.path))


# ── Operations ──────────────────────────────────────────────────────────────


def read(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_path = str(args.get("path") or "")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    path = _resolve(raw_path, cwd, policy)
    if not path.exists():
        raise ToolOpError("NOT_FOUND", f"File not found: {raw_path}")
    if not path.is_file():
        raise ToolOpError("NOT_A_FILE", f"Not a file: {raw_path}")

    max_file_bytes = _max_file_bytes(caps, policy)
    size = path.stat().st_size
    if size > max_file_bytes:
        raise ToolOpError(
            "FILE_TOO_LARGE",
            f"File is {size} bytes; the limit is {max_file_bytes} bytes",
        )
    raw = path.read_bytes()
    digest = _hash(raw)
    content = _decode(raw)
    lines = _split_inclusive_newline(content)
    total = len(lines)

    start = int(args.get("start_line") or 1)
    if start < 1:
        raise ToolOpError("INVALID_ARGUMENT", "start_line is 1-indexed and must be >= 1")
    end_arg = args.get("end_line")
    if end_arg is not None and int(end_arg) < start:
        raise ToolOpError("INVALID_ARGUMENT", "end_line must be greater than or equal to start_line")
    if total and start > total:
        raise ToolOpError(
            "INVALID_ARGUMENT",
            f"start_line {start} is beyond the end of the file ({total} lines)",
        )
    if total == 0:
        if start > 1:
            raise ToolOpError(
                "INVALID_ARGUMENT",
                f"start_line {start} is beyond the end of the file (0 lines)",
            )
        # An empty file is a successful, empty read; it still has a hash.
        return "", {
            "bytes": 0,
            "lines": 0,
            "truncated": False,
            "hash": digest,
            "touched_paths": [str(path)],
        }
    end = int(end_arg or total)
    end = min(end, total)

    requested_bytes = int(args.get("max_bytes") or caps.get("max_bytes", limits.READ_BYTES))
    requested_bytes = max(
        1,
        min(
            requested_bytes,
            int(caps.get("max_bytes", limits.READ_BYTES)),
            limits.READ_BYTES_MAX,
        ),
    )
    requested_lines = max(
        1,
        min(int(caps.get("max_lines", limits.READ_LINES)), limits.READ_LINES_MAX),
    )
    numbered = bool(args.get("numbered", False))

    output = ""
    kept = 0
    truncated = False
    next_start_line: int | None = None

    for offset, line in enumerate(lines[start - 1 : end]):
        if kept >= requested_lines:
            truncated = True
            next_start_line = start + offset
            break
        rendered = f"{start + offset}\t{line}" if numbered else line
        if len((output + rendered).encode("utf-8")) > requested_bytes:
            if not output:
                output, _ = limits.truncate_bytes(rendered, requested_bytes)
                truncated = True
                next_start_line = start + offset + 1
            else:
                truncated = True
                next_start_line = start + offset
            break
        output += rendered
        kept += 1

    meta = {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "next_start_line": next_start_line,
        "hash": digest,
        "touched_paths": [str(path)],
    }
    return output, meta


def list_dir(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_path = str(args.get("path") or "")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    path = _resolve(raw_path, cwd, policy)
    if not path.exists():
        raise ToolOpError("NOT_FOUND", f"Directory not found: {raw_path}")
    if not path.is_dir():
        raise ToolOpError("NOT_A_DIR", f"Not a directory: {raw_path}")

    show_hidden = bool(args.get("show_hidden", False))
    max_entries = max(
        1,
        min(
            int(args.get("max_entries") or caps.get("max_entries", limits.LIST_ENTRIES)),
            int(caps.get("max_entries", limits.LIST_ENTRIES)),
            limits.LIST_ENTRIES_MAX,
        ),
    )
    entries: list[str] = []
    for entry in sorted(path.iterdir(), key=lambda item: item.name):
        name = entry.name
        if name in GENERATED_DIRS:
            continue
        if not show_hidden and name.startswith("."):
            continue
        if not _check_path_policy(entry, policy):
            continue
        try:
            if entry.is_dir():
                entries.append(f"📁 {name}/")
            elif entry.is_file():
                entries.append(f"📄 {name} ({entry.stat().st_size} bytes)")
        except OSError:
            continue

    offset = max(0, int(args.get("offset") or 0))
    total = len(entries)
    truncated = total > offset + max_entries
    entries = entries[offset : offset + max_entries]
    next_offset = offset + max_entries if truncated else None
    output = "\n".join(entries) if entries else "Directory is empty."
    if truncated:
        output += f"\n[... {total - (offset + max_entries)} more; call again with offset={next_offset}]"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "next_offset": next_offset,
        "touched_paths": [str(path)],
    }


def glob(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        raise ToolOpError("INVALID_ARGUMENT", "'pattern' is required")
    directory = str(args.get("directory") or ".")
    root = _resolve(directory, cwd, policy)
    if not root.is_dir():
        raise ToolOpError("NOT_A_DIR", f"Directory not found: {directory}")

    max_results = max(
        1,
        min(
            int(args.get("max_results") or caps.get("max_results", limits.GLOB_RESULTS)),
            int(caps.get("max_results", limits.GLOB_RESULTS)),
            limits.GLOB_RESULTS_MAX,
        ),
    )
    include_ignored = bool(args.get("include_ignored", False))
    names_only = "/" not in pattern and "\\" not in pattern

    patterns = [pattern]
    if pattern.startswith("**/"):
        patterns.append(pattern[3:])

    matches: list[Path] = []
    truncated = False
    for path, relative in _iter_files(root, include_ignored=include_ignored, show_hidden=True):
        if not _check_path_policy(path, policy):
            continue
        target = path.name if names_only else relative
        if any(
            fnmatch.fnmatch(target, candidate) or fnmatch.fnmatch(relative, candidate)
            for candidate in patterns
        ):
            matches.append(path)
            if len(matches) > max_results:
                truncated = True
                break

    matches = sorted(set(matches))
    offset = max(0, int(args.get("offset") or 0))
    total = len(matches)
    if total > offset + max_results:
        truncated = True
    page = matches[offset : offset + max_results]
    next_offset = offset + max_results if truncated else None

    output = (
        "No files found matching the pattern."
        if not page
        else "\n".join(str(path) for path in page)
    )
    if truncated:
        output += f"\n[... {total - (offset + max_results)} more; call again with offset={next_offset}]"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "next_offset": next_offset,
        "touched_paths": [str(path) for path in page],
    }


def grep(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    pattern = str(args.get("pattern") or "")
    raw_path = str(args.get("path") or "")
    if not pattern:
        raise ToolOpError("INVALID_ARGUMENT", "'pattern' is required")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    root = _resolve(raw_path, cwd, policy)
    if not root.exists():
        raise ToolOpError("NOT_FOUND", f"Not found: {raw_path}")

    ignore_case = bool(args.get("ignore_case", False))
    include_ignored = bool(args.get("include_ignored", False))
    max_results = max(
        1,
        min(
            int(args.get("max_results") or caps.get("max_matches", limits.GREP_MATCHES)),
            int(caps.get("max_matches", limits.GREP_MATCHES)),
            limits.GREP_MATCHES_MAX,
        ),
    )
    max_files = max(
        1,
        min(int(caps.get("max_files", limits.GREP_FILES)), limits.GREP_FILES_MAX),
    )
    context = min(5, int(args.get("context") or 0))
    file_pattern = str(args.get("file_pattern") or "*")

    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = re.compile(pattern, flags)
        pattern_mode = "regex"
    except re.error:
        regex = re.compile(re.escape(pattern), flags)
        pattern_mode = "literal"

    if root.is_file():
        files: Iterable[tuple[Path, str]] = [(root, root.name)]
    else:
        files = _iter_files(root, include_ignored=include_ignored, show_hidden=False)

    # Resume cursor: "path:line" of the first match not yet returned. Matches
    # before it are skipped so a truncated search can continue where it left
    # off instead of re-scanning from the top.
    cursor_path: str | None = None
    cursor_line = 0
    raw_cursor = str(args.get("cursor") or "")
    if raw_cursor:
        cursor_path, _, cursor_tail = raw_cursor.rpartition(":")
        try:
            cursor_line = int(cursor_tail)
        except ValueError:
            cursor_path, cursor_line = None, 0

    lines_out: list[str] = []
    touched: list[str] = []
    match_count = 0
    truncated = False
    next_cursor: str | None = None
    deadline = time.monotonic() + limits.GREP_TIME_SECONDS
    files_scanned = 0

    for path, relative in files:
        if match_count >= max_results or time.monotonic() > deadline:
            truncated = True
            break
        if cursor_path and str(path) < cursor_path:
            continue
        if not (
            fnmatch.fnmatch(path.name, file_pattern)
            or fnmatch.fnmatch(relative, file_pattern)
        ):
            continue
        if not _check_path_policy(path, policy):
            continue
        files_scanned += 1
        if files_scanned > max_files:
            truncated = True
            break
        try:
            if path.stat().st_size > _max_file_bytes(caps, policy):
                continue
            raw = path.read_bytes()
            text = _decode(raw)
        except (OSError, ToolOpError):
            continue

        file_lines = text.splitlines()
        matched_here = False
        emitted: list[tuple[int, str, bool]] = []
        for index, line in enumerate(file_lines, 1):
            if not regex.search(line):
                continue
            if cursor_path and str(path) == cursor_path and index < cursor_line:
                # Already returned by the previous page; context lines around
                # it belong to that page too.
                continue
            matched_here = True
            start = max(1, index - context)
            finish = min(len(file_lines), index + context)
            for context_line in range(start, finish + 1):
                is_match = context_line == index
                if any(existing[0] == context_line for existing in emitted):
                    if is_match:
                        emitted = [
                            (number, rendered, True)
                            if number == context_line
                            else (number, rendered, flag)
                            for number, rendered, flag in emitted
                        ]
                    continue
                rendered_line, _ = limits.truncate_bytes(
                    file_lines[context_line - 1].rstrip("\r\n"), 500
                )
                # Context lines use the same `path:line: text` form as matches;
                # the `--` separator distinguishes blocks.
                rendered = f"{path}:{context_line}: {rendered_line}"
                emitted.append((context_line, rendered, is_match))
            if len([item for item in emitted if item[2]]) >= max_results:
                break

        if not matched_here:
            continue

        emitted.sort(key=lambda item: item[0])
        previous: int | None = None
        for number, rendered, is_match in emitted:
            if context and previous is not None and number - previous > 1:
                lines_out.append("--")
            if is_match:
                if match_count >= max_results:
                    truncated = True
                    next_cursor = f"{path}:{number}"
                    break
                match_count += 1
            lines_out.append(rendered)
            previous = number
        if matched_here:
            touched.append(str(path))
        if match_count >= max_results:
            truncated = True
            break

    output = "No matches found." if match_count == 0 else "\n".join(lines_out)
    if truncated and next_cursor:
        output += f"\n[... more matches; call again with cursor={next_cursor}]"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "next_cursor": next_cursor,
        "pattern_mode": pattern_mode,
        "touched_paths": touched,
    }


def _secret_rules() -> list[tuple[str, re.Pattern[str]]]:
    definitions = [
        ("aws_access_key", r"\bAKIA[0-9A-Z]{16}\b"),
        ("github_token", r"\b(?:ghp_|gho_|ghs_|github_pat_)[A-Za-z0-9_]{20,}\b"),
        ("openai_key", r"\bsk-[A-Za-z0-9]{20,}\b"),
        ("anthropic_key", r"\bsk-ant-[A-Za-z0-9\-_]{20,}\b"),
        ("google_api_key", r"\bAIza[0-9A-Za-z\-_]{35}\b"),
        ("slack_token", r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
        ("stripe_key", r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
        ("private_key", r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        (
            "generic_secret",
            r"\b[\w.-]*(?:api[_-]?key|secret|token|password|passwd|pwd)[\w.-]*\s*[:=]\s*[\"']?[A-Za-z0-9_\-+/=]{20,}",
        ),
    ]
    return [(name, re.compile(pattern, re.IGNORECASE)) for name, pattern in definitions]


_SECRET_RULES = _secret_rules()


def scan_secrets(text: str, *, start_line: int = 1) -> list[dict[str, Any]]:
    findings = []
    for offset, line in enumerate(text.splitlines()):
        for rule, regex in _SECRET_RULES:
            if regex.search(line):
                findings.append({"line": start_line + offset, "rule": rule})
    return findings


def _added_text(old: str | None, new: str) -> str:
    """Lines inserted or changed by an edit (whole content for a new file)."""

    if old is None:
        return new or ""
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    added: list[str] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            added.extend(new_lines[j1:j2])
    return "\n".join(added)


def _reject_redacted_copy(old: str | None, new: str) -> None:
    """H6 write guard: refuse added lines copying a [REDACTED] placeholder."""

    if "[REDACTED]" in _added_text(old, new):
        raise ToolOpError(
            "REDACTED_PLACEHOLDER",
            "The new content contains [REDACTED]. Use the real value instead of copying the redaction marker, then retry.",
        )


def _scan_added(old: str | None, new: str) -> list[dict[str, Any]]:
    if old is None:
        return scan_secrets(new)
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines)
    findings: list[dict[str, Any]] = []
    for tag, _i1, _i2, j1, j2 in matcher.get_opcodes():
        if tag in ("insert", "replace"):
            findings.extend(scan_secrets("\n".join(new_lines[j1:j2]), start_line=j1 + 1))
    return findings


def _prepare_content(existing: bytes | None, old_text: str | None, content: str) -> tuple[bytes, str]:
    if existing is None:
        return content.encode("utf-8"), content
    crlf = "\r\n" in (old_text or "") or b"\r\n" in existing
    prepared = content.replace("\n", "\r\n") if crlf and "\r\n" not in content else content
    bom = existing.startswith(codecs.BOM_UTF8)
    if bom and prepared.startswith("\ufeff"):
        # The BOM is written once, below.
        prepared = prepared.lstrip("\ufeff")
    raw = prepared.encode("utf-8")
    if bom and not raw.startswith(codecs.BOM_UTF8):
        raw = codecs.BOM_UTF8 + raw
    return raw, prepared


def _atomic_write(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".unboundcode-")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            try:
                shutil.copymode(path, temp_name)
            except OSError:
                pass
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _unified_diff(old: str, new: str) -> str:
    rendered = "".join(
        difflib.unified_diff(
            _split_inclusive_newline(old),
            _split_inclusive_newline(new),
            fromfile="before",
            tofile="after",
        )
    )
    if len(rendered.encode("utf-8")) > limits.DIFF_BYTES:
        return limits.truncate_bytes(rendered, limits.DIFF_BYTES)[0]
    return rendered


def _stale_error(path: Path, expected_hash: Any, actual_hash: str) -> ToolOpError:
    """The shared-mode stale-edit error (plan §5.2).

    In shared mode another agent or the user may have rewritten the file
    after this session read it. Fail loudly with the recovery step instead
    of silently overwriting their newer content.
    """

    return ToolOpError(
        "FILE_CHANGED_SINCE_READ",
        f"{path} was modified after you read it (likely by the user or "
        "another agent). Re-read the file and re-apply your change against "
        "the current content.",
        retryable=True,
        details={
            "path": str(path),
            "expected_hash": expected_hash,
            "actual_hash": actual_hash,
        },
    )


def write(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_path = str(args.get("path") or "")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolOpError("INVALID_ARGUMENT", "'content' is required")

    path = _resolve(raw_path, cwd, policy)
    overwrite = bool(args.get("overwrite", False))
    allow_secret = bool(args.get("allow_secret", False))
    create_dirs = bool(args.get("create_dirs", True))
    expected_hash = args.get("expected_hash")

    if path.is_dir():
        raise ToolOpError("NOT_A_FILE", f"Not a file: {path}")
    max_file_bytes = _max_file_bytes(caps, policy)
    if len(content.encode("utf-8")) > max_file_bytes:
        raise ToolOpError("FILE_TOO_LARGE", "Content exceeds the maximum file size")

    existing = None
    if path.exists():
        size = path.stat().st_size
        if size > max_file_bytes:
            raise ToolOpError(
                "FILE_TOO_LARGE",
                f"File is {size} bytes; the limit is {max_file_bytes} bytes",
            )
        existing = path.read_bytes()
    old_text = None
    if existing is not None:
        try:
            old_text = _decode(existing)
        except ToolOpError:
            old_text = None

    if existing is not None and not overwrite:
        actual = _hash(existing)
        if expected_hash is None:
            raise ToolOpError(
                "READ_REQUIRED",
                "Read the file before writing it, or pass overwrite=true",
                details={"path": str(path)},
            )
        if expected_hash != actual:
            raise _stale_error(path, expected_hash, actual)

    _reject_redacted_copy(old_text, content)
    findings = _scan_added(old_text, content)
    if findings and not allow_secret:
        raise ToolOpError(
            "SECRET_DETECTED",
            "The new content contains what looks like a secret",
            details={"path": str(path), "findings": findings},
        )

    raw, prepared = _prepare_content(existing, old_text, content)
    if len(raw) > max_file_bytes:
        raise ToolOpError(
            "FILE_TOO_LARGE",
            f"Content is {len(raw)} bytes after EOL conversion; the limit is {max_file_bytes} bytes",
        )
    if not create_dirs and not path.parent.exists():
        raise ToolOpError("NOT_FOUND", f"Parent directory does not exist: {path.parent}")
    _atomic_write(path, raw)

    output = f"Successfully wrote {len(raw)} bytes to {path}"
    meta = {
        "bytes": len(raw),
        "lines": len(_split_inclusive_newline(prepared)),
        "truncated": False,
        "hash": _hash(raw),
        "touched_paths": [str(path)],
    }
    if old_text is not None:
        diff_text = _unified_diff(old_text, prepared)
        if diff_text:
            meta["diff"] = diff_text
    return output, meta


def _strip_common_indent(lines: list[str]) -> list[str]:
    indents = [len(line) - len(line.lstrip()) for line in lines if line.strip()]
    common = min(indents) if indents else 0
    return ["" if not line.strip() else line[common:] for line in lines]


def _find_matches(file_lines: list[str], old_lines: list[str], strategy: str) -> list[int]:
    if not old_lines or len(old_lines) > len(file_lines):
        return []

    if strategy == "indent":
        old_core = _strip_common_indent(old_lines)
        matches = []
        for start in range(0, len(file_lines) - len(old_lines) + 1):
            candidate = _strip_common_indent(file_lines[start : start + len(old_lines)])
            if all(a.rstrip() == b.rstrip() for a, b in zip(old_core, candidate)):
                matches.append(start)
        return matches

    def normalize(line: str) -> str:
        if strategy == "exact":
            return line
        if strategy == "trailing":
            return line.rstrip(" \t")
        if strategy == "whitespace":
            return " ".join(line.split())
        return line

    normalized_old = [normalize(line) for line in old_lines]
    normalized_file = [normalize(line) for line in file_lines]
    return [
        start
        for start in range(0, len(normalized_file) - len(normalized_old) + 1)
        if normalized_file[start : start + len(normalized_old)] == normalized_old
    ]


def _prepare_replacement(new_content: str, file_text: str, block_end: int) -> str:
    followed_by_newline = file_text[block_end : block_end + 2].startswith("\n") or file_text[
        block_end : block_end + 2
    ] == "\r\n"
    if followed_by_newline and new_content.endswith("\n"):
        if new_content.endswith("\r\n"):
            return new_content[:-2]
        return new_content[:-1]
    return new_content


def edit(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_path = str(args.get("path") or "")
    old_content = args.get("old_content")
    new_content = args.get("new_content")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    if not isinstance(old_content, str) or not old_content:
        raise ToolOpError("INVALID_ARGUMENT", "'old_content' is required")
    if not isinstance(new_content, str):
        raise ToolOpError("INVALID_ARGUMENT", "'new_content' is required")

    path = _resolve(raw_path, cwd, policy)
    if not path.exists():
        raise ToolOpError("NOT_FOUND", f"File not found: {raw_path}")
    if path.is_dir():
        raise ToolOpError("NOT_A_FILE", f"Not a file: {raw_path}")

    max_file_bytes = _max_file_bytes(caps, policy)
    if (
        len(old_content.encode("utf-8")) > max_file_bytes
        or len(new_content.encode("utf-8")) > max_file_bytes
    ):
        raise ToolOpError(
            "FILE_TOO_LARGE",
            "Replacement content exceeds the maximum file size",
        )
    size = path.stat().st_size
    if size > max_file_bytes:
        raise ToolOpError(
            "FILE_TOO_LARGE",
            f"File is {size} bytes; the limit is {max_file_bytes} bytes",
        )
    raw = path.read_bytes()
    actual_hash = _hash(raw)
    expected_hash = args.get("expected_hash")
    if expected_hash is None:
        raise ToolOpError(
            "READ_REQUIRED",
            "Read the file before editing it",
            details={"path": str(path)},
        )
    if expected_hash != actual_hash:
        raise _stale_error(path, expected_hash, actual_hash)

    content = _decode(raw)
    crlf = "\r\n" in content
    old_normalized = _normalize_eol(old_content, crlf)
    new_normalized = _normalize_eol(new_content, crlf)

    lines = _line_slices(content)
    file_lines = [line["text"] for line in lines]
    # The file lines have their CRLF terminator removed, so strip the CR from
    # the normalized request too; otherwise an exact CRLF edit is misreported
    # as an indentation match.
    old_lines = [
        line[:-1] if line.endswith("\r") else line
        for line in old_normalized.split("\n")
    ]
    if old_lines and old_lines[-1] == "":
        old_lines.pop()

    selected: tuple[str, list[int]] | None = None
    for strategy in ("exact", "trailing", "indent", "whitespace"):
        matches = _find_matches(file_lines, old_lines, strategy)
        if matches:
            selected = (strategy, matches)
            break

    if selected is None:
        token = ""
        if old_lines:
            words = [word for line in old_lines for word in line.split()]
            token = max(words, key=len) if words else ""
        candidates = [
            index + 1
            for index, line in enumerate(file_lines)
            if token and token in line
        ][:3] or list(range(1, min(len(file_lines), 3) + 1))
        raise ToolOpError(
            "MATCH_NOT_FOUND",
            "old_content was not found in the file",
            details={"path": str(path), "closest_lines": candidates},
        )

    strategy, matches = selected
    replace_all = bool(args.get("replace_all", False))
    if len(matches) > 1 and not replace_all:
        raise ToolOpError(
            "AMBIGUOUS_MATCH",
            f"old_content matched {len(matches)} times; make it more specific or use replace_all",
            details={"path": str(path), "candidate_lines": [start + 1 for start in matches]},
        )
    if replace_all:
        # Replacements are applied back to front, so overlapping starts ("aa"
        # inside "aaa") would corrupt each other. Keep the first of each run.
        non_overlapping: list[int] = []
        covered_until = -1
        for start in matches:
            if start < covered_until:
                continue
            non_overlapping.append(start)
            covered_until = start + len(old_lines)
        matches = non_overlapping

    updated = content
    for start in reversed(matches):
        first = lines[start]
        last = lines[start + len(old_lines) - 1]
        block_start = first["start"]
        block_end = last["content_end"]
        replacement = _prepare_replacement(new_normalized, content, block_end)
        updated = updated[:block_start] + replacement + updated[block_end:]

    raw_new = updated.encode("utf-8")
    if len(raw_new) > max_file_bytes:
        raise ToolOpError(
            "FILE_TOO_LARGE",
            f"Edited content is {len(raw_new)} bytes; the limit is {max_file_bytes} bytes",
        )

    _reject_redacted_copy(content, updated)
    findings = _scan_added(content, updated)
    if findings and not bool(args.get("allow_secret", False)):
        raise ToolOpError(
            "SECRET_DETECTED",
            "The edit adds what looks like a secret",
            details={"path": str(path), "findings": findings},
        )
    _atomic_write(path, raw_new)

    diff_text = _unified_diff(content, updated)
    output = ""
    if strategy != "exact":
        output += f"Note: matched with {strategy} normalization (not an exact byte match).\n"
    output += f"Successfully edited {path}\nmatch: {strategy}"
    if diff_text:
        output += f"\n\n{diff_text}"

    meta = {
        "bytes": len(raw_new),
        "lines": len(_split_inclusive_newline(updated)),
        "truncated": False,
        "hash": _hash(raw_new),
        "match": strategy,
        "touched_paths": [str(path)],
    }
    if diff_text:
        meta["diff"] = diff_text
    return output, meta


def stat(args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_path = str(args.get("path") or "")
    if not raw_path:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    path = _resolve(raw_path, cwd, policy)
    if not path.exists():
        raise ToolOpError("NOT_FOUND", f"Not found: {raw_path}")

    metadata = path.stat()
    if path.is_file():
        kind = "file"
    elif path.is_dir():
        kind = "directory"
    else:
        kind = "other"

    output = f"{path}\ntype: {kind}\nsize: {metadata.st_size} bytes"
    digest = None
    if path.is_file() and metadata.st_size <= _max_file_bytes(caps, policy):
        raw = path.read_bytes()
        digest = _hash(raw)
        output += f"\nhash: {digest}"
    output += f"\nmodified_ms: {int(metadata.st_mtime * 1000)}"

    meta: dict[str, Any] = {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "touched_paths": [str(path)],
    }
    if digest:
        meta["hash"] = digest
    return output, meta


_BACKGROUND_SUPERVISOR = r"""
import subprocess, sys

log_path, cap, cwd, command = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
with open(log_path, "wb") as log:
    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    written = 0
    while True:
        chunk = proc.stdout.read(65536)
        if not chunk:
            break
        if written < cap:
            take = min(cap - written, len(chunk))
            log.write(chunk[:take])
            log.flush()
            written += take
    proc.wait()
"""


async def _drain(
    stream: asyncio.StreamReader, cap: int, log: Any, log_cap: int
) -> tuple[bytes, bool]:
    kept = bytearray()
    dropped = False
    while True:
        chunk = await stream.read(16 * 1024)
        if not chunk:
            break
        if len(kept) < cap:
            room = cap - len(kept)
            kept.extend(chunk[:room])
            if len(chunk) > room:
                dropped = True
        else:
            dropped = True
        if log is not None:
            written = log.tell()
            if written < log_cap:
                log.write(chunk[: log_cap - written])
    return bytes(kept), dropped


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "", raw)[:64]
    return cleaned or uuid.uuid4().hex[:12]


async def shell(
    args: dict[str, Any],
    *,
    cwd: str | Path,
    caps: dict[str, Any],
    policy: dict[str, Any],
    log_dir: str | Path,
    call_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ToolOpError("INVALID_ARGUMENT", "'command' is required")

    working_directory = args.get("working_directory")
    working = _resolve(str(working_directory), cwd, policy) if working_directory else Path(cwd)
    if not working.is_dir():
        raise ToolOpError("NOT_A_DIR", f"Working directory not found: {working}")

    # C1: bind the session workspace root, never only a command's working
    # directory (a subdirectory or an outside allowed path).
    from unboundcode.sandbox import wrap_shell_command

    shell_command, sandbox_warning = wrap_shell_command(command, cwd)

    from unboundcode.provider_env import (
        is_secret_env_name,
        removed_secret_names,
        scrubbed_env,
    )

    raw_env = args.get("env")
    requested_env: list[str] = []
    if raw_env:
        if not isinstance(raw_env, list):
            raise ToolOpError("INVALID_ARGUMENT", "'env' must be a list of names")
        for item in raw_env:
            if not isinstance(item, str) or not re.match(
                r"^[A-Za-z_][A-Za-z0-9_]*$", item
            ):
                raise ToolOpError("INVALID_ARGUMENT", f"Invalid env name: {item!r}")
            if item not in requested_env:
                requested_env.append(item)
    approved_env = [name for name in requested_env if name in os.environ]
    child_env = scrubbed_env(allow=approved_env)
    removed_env = removed_secret_names(child_env)

    def _env_hint(exit_code: int | None) -> str:
        referenced = [
            name
            for name in removed_env
            if re.search(
                rf"\${re.escape(name)}\b|\$\{{{re.escape(name)}\}}|%{re.escape(name)}%",
                command,
            )
        ]
        if not referenced and not (exit_code not in (0, None) and removed_env):
            return ""
        names = (referenced or removed_env)[:3]
        return (
            "Not passed to the shell: "
            + ", ".join(names)
            + ". Use env: [...] in bash_execute to ask the user."
        )

    log_root = Path(log_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    call_id = _safe_id(str(args.get("id") or call_id or uuid.uuid4().hex[:12]))
    background = bool(args.get("background", False))

    if background:
        log_path = log_root / f"background-{call_id}.log"
        log_cap = min(
            int(caps.get("shell_log_bytes", limits.SHELL_LOG)), limits.SHELL_LOG_MAX
        )
        kwargs: dict[str, Any] = {}
        if os.name != "nt":
            kwargs["start_new_session"] = True
        else:
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        # A detached supervisor owns the command and copies at most log_cap
        # bytes into the log, even if the command writes far more.
        process = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _BACKGROUND_SUPERVISOR,
                str(log_path),
                str(log_cap),
                str(working),
                shell_command,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=child_env,
            **kwargs,
        )
        try:
            (log_root / f"background-{process.pid}.logpath").write_text(
                str(log_path), encoding="utf-8"
            )
        except OSError:
            pass
        output = f"Background process started (PID: {process.pid}). Log: {log_path}"
        if sandbox_warning:
            output = f"{sandbox_warning}\n{output}"
        hint = _env_hint(None)
        if hint:
            output += f"\n\n{hint}"
        return output, {
            "bytes": len(output.encode("utf-8")),
            "lines": 1,
            "status": {"started": True, "pid": process.pid, "log_path": str(log_path)},
            "log_path": str(log_path),
            "touched_paths": [],
        }

    # M7: the policy's exec_timeout_seconds is a real ceiling. An explicit
    # timeout may exceed the default, never the policy limit.
    requested_timeout = args.get("timeout")
    if requested_timeout is None:
        requested_timeout = caps.get("shell_timeout", limits.SHELL_TIMEOUT)
    try:
        timeout = int(requested_timeout)
    except (TypeError, ValueError):
        timeout = int(caps.get("shell_timeout", limits.SHELL_TIMEOUT))
    ceiling = min(
        max(1, int(caps.get("shell_timeout_limit", limits.SHELL_TIMEOUT_MAX))),
        limits.SHELL_TIMEOUT_MAX,
    )
    timeout = min(max(1, timeout), ceiling)
    combined_cap = min(
        int(args.get("max_output_bytes") or caps.get("shell_combined_bytes", limits.SHELL_COMBINED)),
        int(caps.get("shell_combined_bytes", limits.SHELL_COMBINED)),
        limits.SHELL_COMBINED_MAX,
    )
    stdout_cap = min(
        int(caps.get("shell_stdout_bytes", limits.SHELL_STDOUT)),
        limits.SHELL_STDOUT_MAX,
    )
    stderr_cap = min(
        int(caps.get("shell_stderr_bytes", limits.SHELL_STDERR)),
        limits.SHELL_STDERR_MAX,
    )
    log_cap = min(
        int(caps.get("shell_log_bytes", limits.SHELL_LOG)), limits.SHELL_LOG_MAX
    )

    log_path = log_root / f"tool-{call_id}.log"
    log_handle = open(log_path, "w+b")

    kwargs = {}
    if os.name != "nt":
        kwargs["start_new_session"] = True
    process = await asyncio.create_subprocess_shell(
        shell_command,
        cwd=str(working),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=child_env,
        **kwargs,
    )

    stdout_task = asyncio.create_task(_drain(process.stdout, stdout_cap, log_handle, log_cap))
    stderr_task = asyncio.create_task(_drain(process.stderr, stderr_cap, log_handle, log_cap))

    timed_out = False
    try:
        await asyncio.wait_for(process.wait(), timeout=timeout)
    except asyncio.CancelledError:
        kill_tree(process.pid)
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except Exception:
            pass
        log_handle.close()
        raise
    except asyncio.TimeoutError:
        timed_out = True
        kill_tree(process.pid)
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

    try:
        (stdout, stdout_dropped), (stderr, stderr_dropped) = await asyncio.wait_for(
            asyncio.gather(stdout_task, stderr_task), timeout=5
        )
    except asyncio.TimeoutError:
        stdout_task.cancel()
        stderr_task.cancel()
        stdout, stderr = b"", b""
        stdout_dropped = stderr_dropped = False
    log_handle.close()

    combined = stdout.decode("utf-8", errors="replace")
    stderr_text = stderr.decode("utf-8", errors="replace")
    if stderr_text:
        combined += ("\n\nSTDERR:\n" if combined else "STDERR:\n") + stderr_text
    output, dropped = limits.truncate_bytes(combined, combined_cap)
    truncated = dropped > 0 or stdout_dropped or stderr_dropped
    output = output.rstrip() or "(No output)"
    if sandbox_warning:
        output = f"{sandbox_warning}\n{output}"
    if (
        shell_command != command
        and process.returncode != 0
        and re.search(
            r"permission denied|operation not permitted|read-only file system",
            stderr_text,
            re.IGNORECASE,
        )
    ):
        output += (
            "\n\nThe OS sandbox may have blocked a path. Allow a path for this "
            "project with /sandbox allow <path> (read-write) or "
            "/sandbox allow-read <path>."
        )
    hint = _env_hint(None if timed_out else process.returncode)
    if hint:
        output = f"{output}\n\n{hint}"

    status = {
        # A timeout has no meaningful exit code: it was terminated.
        "exit_code": None if timed_out else process.returncode,
        "timed_out": timed_out,
        "cancelled": False,
    }

    if timed_out:
        raise ToolOpError(
            "TIMEOUT",
            f"Command timed out after {timeout} seconds and was terminated. "
            "For long-running commands, use background=true.",
            details={"timed_out": True, "log_path": str(log_path), "status": status, "output": output},
        )

    if process.returncode != 0:
        raise ToolOpError(
            "EXIT_CODE",
            f"Exit code: {process.returncode}",
            details={
                "exit_code": process.returncode,
                "log_path": str(log_path),
                "status": status,
                "output": output,
            },
        )

    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "status": status,
        "log_path": str(log_path),
        "touched_paths": [],
    }


def _pid_alive(pid: int) -> bool:
    """Whether a process is currently running (zombies count as dead)."""
    if os.name == "nt":
        completed = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            check=False,
        )
        return str(pid) in completed.stdout.decode("utf-8", errors="replace")
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    # A killed child whose parent has not reaped it yet is a zombie:
    # kill(pid, 0) still succeeds, but the process is not running. The
    # supervisor may not reap promptly on Linux or macOS, so check the state.
    try:
        completed = subprocess.run(
            ["ps", "-p", str(pid), "-o", "state="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return True
    state = (completed.stdout or "").strip()
    if completed.returncode != 0 or not state:
        return False
    return not state.startswith("Z")


def _recorded_background_log(pid: int, log_root: Path) -> Path | None:
    """The log path recorded when this runtime started a background process."""
    try:
        recorded = (
            log_root / f"background-{pid}.logpath"
        ).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    candidate = Path(os.path.realpath(os.path.expanduser(recorded)))
    if candidate == log_root or log_root in candidate.parents:
        return candidate
    return None


def process_status(
    args: dict[str, Any],
    *,
    caps: dict[str, Any],
    log_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    raw_pid = args.get("pid")
    if raw_pid is None:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' is required")
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError) as error:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' must be an integer") from error
    if pid <= 0:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' must be a positive integer")

    log_root = Path(os.path.realpath(log_dir))
    log_path: Path | None = None
    raw_log = args.get("log_path")
    if raw_log:
        candidate = Path(os.path.realpath(os.path.expanduser(str(raw_log))))
        if candidate == log_root or log_root in candidate.parents:
            log_path = candidate
    if log_path is None:
        log_path = _recorded_background_log(pid, log_root)
    if log_path is None:
        log_path = log_root / f"background-{pid}.log"

    alive = _pid_alive(pid)

    tail = ""
    try:
        raw = log_path.read_bytes()
        start = max(0, len(raw) - int(caps.get("shell_stdout_bytes", limits.SHELL_STDOUT)))
        tail = raw[start:].decode("utf-8", errors="replace")
        if start and "\n" in tail:
            tail = tail.split("\n", 1)[1]
    except OSError:
        pass

    state = "is running" if alive else "is not running"
    output = f"Process {pid} {state}.\nLog: {log_path}\n{tail}"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "status": {"alive": alive, "pid": pid, "log_path": str(log_path)},
        "log_path": str(log_path),
        "log_tail": tail,
        "touched_paths": [],
    }


def process_stop(
    args: dict[str, Any],
    *,
    caps: dict[str, Any],
    log_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    raw_pid = args.get("pid")
    if raw_pid is None:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' is required")
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError) as error:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' must be an integer") from error
    if pid <= 0:
        raise ToolOpError("INVALID_ARGUMENT", "'pid' must be a positive integer")

    log_root = Path(os.path.realpath(log_dir))
    # Only processes this runtime started may be stopped. The marker is
    # written on every background start and is keyed by the supervisor PID.
    if not (log_root / f"background-{pid}.logpath").exists():
        raise ToolOpError(
            "PERMISSION_DENIED",
            "Only background processes started by this tool runtime can be stopped",
            details={"pid": pid},
        )

    log_path = _recorded_background_log(pid, log_root) or (
        log_root / f"background-{pid}.log"
    )
    alive_before = _pid_alive(pid)
    if alive_before:
        kill_tree(pid)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if not _pid_alive(pid):
                break
            time.sleep(0.1)

    alive = _pid_alive(pid)
    status = {"alive": alive, "pid": pid, "log_path": str(log_path)}
    if alive:
        raise ToolOpError(
            "PROCESS_STILL_RUNNING",
            f"Process {pid} is still running after a kill request",
            details={"pid": pid, "status": status, "log_path": str(log_path)},
        )

    state = "stopped" if alive_before else "was not running"
    output = f"Process {pid} {state}.\nLog: {log_path}"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "status": status,
        "log_path": str(log_path),
        "touched_paths": [],
    }


def _trash_dir() -> Path:
    """Directory that deleted files are moved into (recoverable, not unlinked)."""
    return Path.home() / ".unboundcode" / "trash"


def _trash_name(path: Path) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{path.name}-{uuid.uuid4().hex[:8]}"


def _purge_old_trash(trash: Path, *, max_age_days: int = 30) -> int:
    """L4: remove trash entries older than max_age_days."""

    cutoff = time.time() - max_age_days * 86400
    removed = 0
    try:
        entries = list(trash.iterdir())
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.stat().st_mtime >= cutoff:
                continue
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed


def purge_old_trash(*, max_age_days: int = 30) -> int:
    """L4: purge old trash entries once at startup."""

    return _purge_old_trash(_trash_dir(), max_age_days=max_age_days)


def delete_file(
    args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Move a file or directory into the trash instead of unlinking it.

    Checkpoint capture runs before this op (see the executor), so a delete is
    recoverable two ways: the checkpoint before-image and the trash copy.
    """
    raw = str(args.get("path") or "")
    if not raw:
        raise ToolOpError("INVALID_ARGUMENT", "'path' is required")
    path = _resolve(raw, cwd, policy)
    if not path.exists() and not path.is_symlink():
        raise ToolOpError("NOT_FOUND", f"Not found: {raw}")
    if path.is_dir() and not path.is_symlink() and not args.get("recursive"):
        raise ToolOpError(
            "INVALID_ARGUMENT",
            f"'{raw}' is a directory; pass recursive=true to delete it",
        )
    roots = [Path(os.path.realpath(str(root))) for root in (policy.get("allowed_roots") or [])]
    if any(path == root for root in roots):
        raise ToolOpError(
            "INVALID_ARGUMENT", "Refusing to delete an allowed root itself"
        )

    # Shared-mode stale guard (plan §5.2): the executor injects the hash
    # this session last read; if the file changed since, deleting it would
    # destroy another writer's newer content. Directories skip the check
    # (no single hash; recursive delete is explicit intent).
    expected_hash = args.get("expected_hash")
    if expected_hash is not None and path.is_file() and not path.is_symlink():
        actual = _hash(path.read_bytes())
        if expected_hash != actual:
            raise _stale_error(path, expected_hash, actual)

    trash = _trash_dir()
    trash.mkdir(parents=True, exist_ok=True)
    purged = _purge_old_trash(trash)
    destination = trash / _trash_name(path)
    try:
        shutil.move(str(path), str(destination))
    except OSError as error:
        raise ToolOpError("DELETE_FAILED", f"Could not delete {raw}: {error}") from error

    output = f"Moved {path} to trash: {destination}"
    output += "\nTrash items older than 30 days are purged automatically."
    if purged:
        output += f"\nPurged {purged} old trash item(s) older than 30 days."
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": False,
        "touched_paths": [str(path)],
        "trash_path": str(destination),
    }


def move_file(
    args: dict[str, Any], *, cwd: str | Path, caps: dict[str, Any], policy: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Move or rename a file or directory within the allowed roots."""
    raw_source = str(args.get("source") or "")
    raw_destination = str(args.get("destination") or "")
    if not raw_source:
        raise ToolOpError("INVALID_ARGUMENT", "'source' is required")
    if not raw_destination:
        raise ToolOpError("INVALID_ARGUMENT", "'destination' is required")
    source = _resolve(raw_source, cwd, policy)
    destination = _resolve(raw_destination, cwd, policy)
    if not source.exists() and not source.is_symlink():
        raise ToolOpError("NOT_FOUND", f"Not found: {raw_source}")
    if destination.exists() and not args.get("overwrite"):
        raise ToolOpError(
            "ALREADY_EXISTS",
            f"Destination already exists: {raw_destination} (pass overwrite=true to replace it)",
        )
    if source == destination:
        raise ToolOpError("INVALID_ARGUMENT", "Source and destination are the same path")
    if source.is_dir() and not source.is_symlink() and (destination == source or source in destination.parents):
        raise ToolOpError(
            "INVALID_ARGUMENT", "Cannot move a directory into itself"
        )

    # Shared-mode stale guard (plan §5.2): same rationale as delete — do
    # not carry another writer's newer content to the destination.
    expected_hash = args.get("expected_hash")
    if expected_hash is not None and source.is_file() and not source.is_symlink():
        actual = _hash(source.read_bytes())
        if expected_hash != actual:
            raise _stale_error(source, expected_hash, actual)

    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if destination.exists() or destination.is_symlink():
            if destination.is_dir() and not destination.is_symlink():
                shutil.rmtree(destination)
            else:
                destination.unlink()
        shutil.move(str(source), str(destination))
    except OSError as error:
        raise ToolOpError(
            "MOVE_FAILED", f"Could not move {raw_source} to {raw_destination}: {error}"
        ) from error

    output = f"Moved {source} to {destination}"
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": False,
        "touched_paths": [str(source), str(destination)],
    }


def _background_marker_pids(log_root: Path) -> list[int]:
    pids: list[int] = []
    for marker in log_root.glob("background-*.logpath"):
        stem = marker.name.removeprefix("background-").removesuffix(".logpath")
        try:
            pids.append(int(stem))
        except ValueError:
            continue
    return pids


def process_list(
    args: dict[str, Any],
    *,
    caps: dict[str, Any],
    log_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    """List background processes this runtime started (marker files)."""
    log_root = Path(os.path.realpath(log_dir))
    rows: list[dict[str, Any]] = []
    for pid in sorted(_background_marker_pids(log_root)):
        alive = _pid_alive(pid)
        log_path = _recorded_background_log(pid, log_root)
        if log_path is None:
            log_path = log_root / f"background-{pid}.log"
        rows.append({"pid": pid, "alive": alive, "log_path": str(log_path)})

    if not rows:
        output = "No background processes have been started by this runtime."
    else:
        lines = [
            f"pid={row['pid']} {'running' if row['alive'] else 'exited'} log={row['log_path']}"
            for row in rows
        ]
        output = "\n".join(lines)
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": False,
        "processes": rows,
        "touched_paths": [],
    }


def process_logs(
    args: dict[str, Any],
    *,
    caps: dict[str, Any],
    log_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    """Read the tail of a background process log (by pid or explicit path)."""
    log_root = Path(os.path.realpath(log_dir))
    log_path: Path | None = None
    raw_log = args.get("log_path")
    if raw_log:
        candidate = Path(os.path.realpath(os.path.expanduser(str(raw_log))))
        if candidate == log_root or log_root in candidate.parents:
            log_path = candidate
    if log_path is None and args.get("pid") is not None:
        try:
            pid = int(args["pid"])
        except (TypeError, ValueError) as error:
            raise ToolOpError("INVALID_ARGUMENT", "'pid' must be an integer") from error
        log_path = _recorded_background_log(pid, log_root)
        if log_path is None:
            log_path = log_root / f"background-{pid}.log"
    if log_path is None:
        raise ToolOpError(
            "INVALID_ARGUMENT", "Pass 'pid' or a 'log_path' inside the runtime log directory"
        )

    max_bytes = max(
        1,
        min(
            int(args.get("max_bytes") or caps.get("shell_stdout_bytes", limits.SHELL_STDOUT)),
            limits.SHELL_STDOUT_MAX,
        ),
    )
    try:
        raw = log_path.read_bytes()
    except OSError as error:
        raise ToolOpError("NOT_FOUND", f"Log not found: {log_path}") from error

    # With an explicit byte offset, page forward through the log instead of
    # only ever returning the tail: [... more; call again with offset=N].
    raw_offset = args.get("offset")
    if raw_offset is not None:
        try:
            start = max(0, int(raw_offset))
        except (TypeError, ValueError) as error:
            raise ToolOpError("INVALID_ARGUMENT", "'offset' must be an integer") from error
        end = min(len(raw), start + max_bytes)
        chunk = raw[start:end].decode("utf-8", errors="replace")
        truncated = end < len(raw)
        if truncated:
            chunk += f"\n[... {len(raw) - end} more bytes; call again with offset={end}]"
        return chunk or "(log is empty)", {
            "bytes": len(chunk.encode("utf-8")),
            "lines": len(_split_inclusive_newline(chunk)),
            "truncated": truncated,
            "next_offset": end if truncated else None,
            "log_path": str(log_path),
            "touched_paths": [],
        }

    start = max(0, len(raw) - max_bytes)
    tail = raw[start:].decode("utf-8", errors="replace")
    if start and "\n" in tail:
        tail = tail.split("\n", 1)[1]
    return tail or "(log is empty)", {
        "bytes": len(tail.encode("utf-8")),
        "lines": len(_split_inclusive_newline(tail)),
        "truncated": start > 0,
        "log_path": str(log_path),
        "touched_paths": [],
    }


READ_ONLY_OPS = {"read", "list", "glob", "grep", "stat"}
_DISPATCH = {
    "read": read,
    "list": list_dir,
    "glob": glob,
    "grep": grep,
    "write": write,
    "edit": edit,
    "stat": stat,
    "delete": delete_file,
    "move": move_file,
}


async def run_python(
    op: str,
    args: dict[str, Any],
    *,
    cwd: str | Path,
    caps: dict[str, Any],
    policy: dict[str, Any],
    log_dir: str | Path,
    call_id: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Dispatch one tool operation."""
    if op == "shell":
        return await shell(
            args,
            cwd=cwd,
            caps=caps,
            policy=policy,
            log_dir=log_dir,
            call_id=call_id,
        )
    if op == "process_status":
        return process_status(args, caps=caps, log_dir=log_dir)
    if op == "process_stop":
        return process_stop(args, caps=caps, log_dir=log_dir)
    if op == "process_list":
        return process_list(args, caps=caps, log_dir=log_dir)
    if op == "process_logs":
        return process_logs(args, caps=caps, log_dir=log_dir)
    if op == "batch":
        return _batch(args, cwd=cwd, caps=caps, policy=policy, log_dir=log_dir)

    handler = _DISPATCH.get(op)
    if handler is None:
        raise ToolOpError("INVALID_ARGUMENT", f"Unknown op: {op}")
    return handler(args, cwd=cwd, caps=caps, policy=policy)


def _batch(
    args: dict[str, Any],
    *,
    cwd: str | Path,
    caps: dict[str, Any],
    policy: dict[str, Any],
    log_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    calls = args.get("calls")
    if not isinstance(calls, list) or not calls:
        raise ToolOpError("INVALID_ARGUMENT", "'calls' must be a non-empty array")
    max_calls = max(
        1,
        min(int(caps.get("max_calls", limits.BATCH_CALLS)), limits.BATCH_CALLS_MAX),
    )
    if len(calls) > max_calls:
        raise ToolOpError(
            "INVALID_ARGUMENT",
            f"Batch contains {len(calls)} calls; the limit is {max_calls}",
        )

    sections: list[str] = []
    touched: list[str] = []
    hashes: dict[str, str] = {}
    truncated = False
    bytes_used = 0
    lines_used = 0

    for index, call in enumerate(calls, 1):
        if not isinstance(call, dict):
            raise ToolOpError("INVALID_ARGUMENT", "Each batch call must be an object")
        op = str(call.get("op") or "")
        if op not in READ_ONLY_OPS:
            raise ToolOpError(
                "INVALID_ARGUMENT",
                f"Batch operations must be read-only; '{op}' is not allowed",
            )
        sub_args = call.get("args") or {}
        handler = _DISPATCH[op]
        try:
            output, meta = handler(sub_args, cwd=cwd, caps=caps, policy=policy)
            section = f"[{index}] {op} (ok)\n{output}\n"
            digest = meta.get("hash")
            for path in meta.get("touched_paths") or []:
                if path not in touched:
                    touched.append(path)
                if isinstance(digest, str):
                    hashes[path] = digest
        except ToolOpError as error:
            if error.code == "FILE_TOO_LARGE":
                truncated = True
            section = f"[{index}] {op} (error {error.code})\n{error.message}\n"

        section_lines = len(_split_inclusive_newline(section))
        if (
            bytes_used + len(section.encode("utf-8")) > limits.BATCH_BYTES
            or lines_used + section_lines > limits.BATCH_LINES
        ):
            truncated = True
            break
        sections.append(section)
        bytes_used += len(section.encode("utf-8"))
        lines_used += section_lines

    output = "".join(sections)
    return output, {
        "bytes": len(output.encode("utf-8")),
        "lines": len(_split_inclusive_newline(output)),
        "truncated": truncated,
        "touched_paths": touched,
        "hashes": hashes or None,
    }

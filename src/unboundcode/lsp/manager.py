"""LSP server discovery, lifecycle, debounce, and diagnostic notes.

One server per ``(worktree, language)``: a swarm worker's edit must be checked
against its own checkout, not the main one. Servers are lazy, idle out, and at
most four run at once. Diagnostics are advisory text attached to a later tool
result; they never edit a file or block a tool call.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from unboundcode.config import get_settings
from unboundcode.lsp.client import LspClient, LspError

logger = logging.getLogger(__name__)

SERVER_COMMANDS: dict[str, list[str]] = {
    "python": ["pyright-langserver", "--stdio"],
    "typescript": ["typescript-language-server", "--stdio"],
    "javascript": ["typescript-language-server", "--stdio"],
    "go": ["gopls", "serve"],
    "rust": ["rust-analyzer"],
}

_LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
}

_SEVERITY_ERROR = 1
_SEVERITY_WARNING = 2
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LANGUAGE_SCAN_SKIP = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".next",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "coverage",
        "dist",
        "env",
        "node_modules",
        "out",
        "target",
        "venv",
    }
)


def language_for(path: str | Path) -> str | None:
    return _LANGUAGE_BY_SUFFIX.get(Path(path).suffix.lower())


def detect_languages(root: str | Path, *, max_files: int = 400) -> list[str]:
    """Return the languages present in *root*, in server start order.

    The scan is bounded and skips generated/vendor directories, so warming a
    session stays cheap even in a large checkout.
    """

    found: set[str] = set()
    seen = 0
    try:
        for _dirpath, dirnames, filenames in os.walk(Path(root)):
            dirnames[:] = sorted(
                name for name in dirnames if name not in _LANGUAGE_SCAN_SKIP
            )
            for name in filenames:
                seen += 1
                language = language_for(name)
                if language is not None:
                    found.add(language)
                if seen >= max_files:
                    break
            if seen >= max_files or len(found) == len(SERVER_COMMANDS):
                break
    except OSError:
        pass
    order = {language: index for index, language in enumerate(SERVER_COMMANDS)}
    return sorted(found, key=lambda language: order.get(language, len(order)))


def _default_command(language: str) -> list[str] | None:
    from unboundcode.binaries import resolve_binary

    command = SERVER_COMMANDS.get(language)
    if not command:
        return None
    resolved = resolve_binary(command[0])
    if not resolved:
        return None
    return [resolved, *command[1:]]


def normalize_diagnostics(
    diagnostics: list[dict[str, Any]],
    *,
    max_diagnostics: int = 50,
) -> list[dict[str, Any]]:
    """Drop hints, dedupe by range+code, and cap the list."""

    seen: set[tuple[str, str]] = set()
    kept: list[dict[str, Any]] = []
    for diagnostic in diagnostics:
        if not isinstance(diagnostic, dict):
            continue
        if int(diagnostic.get("severity") or 0) == 4:
            continue
        range_ = diagnostic.get("range") or {}
        start = range_.get("start") or {}
        end = range_.get("end") or {}
        key = (
            f"{start.get('line')}:{start.get('character')}-"
            f"{end.get('line')}:{end.get('character')}",
            str(diagnostic.get("code") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        kept.append(diagnostic)
        if len(kept) >= max_diagnostics:
            break
    return kept


def format_note(
    path: str | Path,
    diagnostics: list[dict[str, Any]],
    *,
    root: str | Path | None = None,
) -> str | None:
    errors = sum(1 for d in diagnostics if int(d.get("severity") or 0) == _SEVERITY_ERROR)
    warnings = sum(
        1 for d in diagnostics if int(d.get("severity") or 0) == _SEVERITY_WARNING
    )
    if not errors and not warnings:
        return None
    first = next(
        (
            d
            for d in diagnostics
            if int(d.get("severity") or 0) in (_SEVERITY_ERROR, _SEVERITY_WARNING)
        ),
        diagnostics[0],
    )
    message = _CONTROL_CHARS.sub("", str(first.get("message") or ""))
    message = " ".join(message.split())[:160]
    label_path = Path(path)
    if root is not None:
        try:
            label_path = label_path.resolve().relative_to(Path(root).resolve())
        except (OSError, ValueError):
            pass
    label = label_path.as_posix()
    parts = []
    if errors:
        parts.append(f"{errors} error{'s' if errors != 1 else ''}")
    if warnings:
        parts.append(f"{warnings} warning{'s' if warnings != 1 else ''}")
    summary = ", ".join(parts)
    return f"LSP: {summary} in {label} (first: {message})" if message else (
        f"LSP: {summary} in {label}"
    )


@dataclass
class _Server:
    client: LspClient
    last_used: float
    restarts: int = 0
    diagnostics_seen: int = 0


@dataclass
class LspManager:
    """Debounced, capped diagnostics for files the agent just wrote."""

    enabled: bool = True
    timeout: float = 1.5
    max_diagnostics: int = 50
    idle_timeout: float = 600.0
    max_servers: int = 4
    max_restarts: int = 3
    debounce: float = 0.3
    client_factory: Callable[..., LspClient] = LspClient
    command_resolver: Callable[[str], list[str] | None] | None = None
    enforce_trust: bool = False
    _servers: dict[tuple[str, str], _Server] = field(default_factory=dict)
    _pending: dict[tuple[str, str], asyncio.Task] = field(default_factory=dict)
    _notes: list[str] = field(default_factory=list)
    # A broken checkout disables only that checkout's language, not every
    # project in the process. Keys are (resolved root, language).
    _disabled: set[tuple[str, str]] = field(default_factory=set)
    _missing_logged: set[str] = field(default_factory=set)
    _restarts: dict[tuple[str, str], int] = field(default_factory=dict)
    _idle_task: asyncio.Task | None = None
    _warm_task: asyncio.Task | None = None

    def __post_init__(self) -> None:
        if self.command_resolver is None:
            self.command_resolver = _default_command

    def _trusted(self, root: str) -> bool:
        if not self.enforce_trust:
            return True
        try:
            from unboundcode.folder_trust import is_folder_trusted

            return is_folder_trusted(root)
        except Exception:  # noqa: BLE001 - fail closed only when enforced
            return False

    def _safe_command(self, command: list[str], root: str) -> list[str] | None:
        from unboundcode.binaries import resolve_binary

        if not command:
            return None
        first = resolve_binary(command[0], workspace=root)
        if first is None:
            # Custom test resolvers may use synthetic names; production's
            # default resolver always returns a safe absolute path.
            if self.enforce_trust:
                return None
            return command
        return [first, *command[1:]]

    def notify_changed(self, path: str | Path, worktree: str | Path | None = None) -> None:
        """Queue a debounced diagnostic check. Never blocks the caller."""

        if not self.enabled:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        target = Path(path)
        language = language_for(target)
        root = str(Path(worktree or target.parent).resolve())
        if language is None or (root, language) in self._disabled:
            return
        key = (root, str(target.resolve()))
        previous = self._pending.pop(key, None)
        if previous is not None and not previous.done():
            previous.cancel()
        self._pending[key] = loop.create_task(
            self._debounced_check(target, root, language)
        )

    async def warm(
        self,
        worktree: str | Path,
        languages: list[str] | None = None,
    ) -> list[str]:
        """Start the project's language servers before the first edit.

        The per-check timeout still applies later; warming only removes the
        cold-start cost from the first check. Returns the languages started.
        """

        if not self.enabled:
            return []
        root = str(Path(worktree).resolve())
        if not self._trusted(root):
            return []
        candidates = (
            list(languages) if languages is not None else detect_languages(root)
        )
        warmed: list[str] = []
        for language in candidates[: self.max_servers]:
            if (root, language) in self._disabled:
                continue
            command = self.command_resolver(language)
            if command:
                command = self._safe_command(command, root)
            if not command:
                if language not in self._missing_logged:
                    self._missing_logged.add(language)
                    logger.info(
                        "LSP server for %s is not installed; disabled", language
                    )
                continue
            if await self._server(root, language, command) is not None:
                warmed.append(language)
        return warmed

    def start_warm(self, worktree: str | Path) -> None:
        """Warm in the background; session start must never wait for LSP."""

        if not self.enabled:
            return
        root = str(Path(worktree).resolve())
        if not self._trusted(root):
            return
        # Existing servers already cover this checkout. Warm again only after
        # the idle sweep has dropped them, so a per-turn call stays cheap.
        if any(key[0] == root for key in self._servers):
            return
        if self._warm_task is not None and not self._warm_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.warm(worktree))
        self._warm_task = task

        def _clear(done: asyncio.Task) -> None:
            if not done.cancelled():
                done.exception()  # mark retrieved; warming failures are optional
            if self._warm_task is done:
                self._warm_task = None

        task.add_done_callback(_clear)

    async def _debounced_check(self, path: Path, root: str, language: str) -> None:
        try:
            await asyncio.sleep(self.debounce)
        except asyncio.CancelledError:
            return
        try:
            await self.check_now(path, root, language)
        except asyncio.CancelledError:
            return
        except Exception:  # noqa: BLE001 - diagnostics never break a turn
            logger.debug("LSP check failed", exc_info=True)

    async def check_now(
        self, path: str | Path, worktree: str | Path, language: str | None = None
    ) -> str | None:
        """Run one check. Exposed for tests; production uses ``notify_changed``."""

        target = Path(path)
        language = language or language_for(target)
        root = str(Path(worktree).resolve())
        if not self.enabled or not language or (root, language) in self._disabled:
            return None
        if not self._trusted(root):
            return None
        if not target.is_file():
            return None
        command = self.command_resolver(language)
        if command:
            command = self._safe_command(command, root)
        if not command:
            if language not in self._missing_logged:
                self._missing_logged.add(language)
                logger.info("LSP server for %s is not installed; disabled", language)
            return None
        server = await self._server(root, language, command)
        if server is None:
            return None
        try:
            text = target.read_text(encoding="utf-8", errors="replace")[:1_048_576]
        except OSError:
            return None
        try:
            raw = await asyncio.wait_for(
                server.client.collect(target, text, language_id=language),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            # A slow check is not a crash. Keep the server and its crash
            # budget; the check is bounded and the next edit tries again.
            return None
        except (LspError, OSError):
            await self._restart_or_disable(server, language)
            return None
        server.last_used = time.time()
        self._schedule_idle_sweep()
        diagnostics = normalize_diagnostics(
            raw, max_diagnostics=self.max_diagnostics
        )
        note = format_note(target, diagnostics, root=root)
        if note:
            self._notes.append(note)
            del self._notes[:-50]
        return note

    async def _server(
        self, root: str, language: str, command: list[str]
    ) -> _Server | None:
        key = (root, language)
        existing = self._servers.get(key)
        if existing is not None and existing.client.running:
            return existing
        if existing is not None:
            await self._drop(key)

        self._evict_idle()
        if len(self._servers) >= self.max_servers:
            oldest = min(self._servers.items(), key=lambda item: item[1].last_used)
            await self._drop(oldest[0])

        client = self.client_factory(
            command,
            root,
            timeout=self.timeout,
        )
        try:
            await client.start()
        except (LspError, OSError):
            try:
                await client.shutdown()
            except Exception:  # noqa: BLE001
                pass
            self._disabled.add((root, language))
            logger.info(
                "LSP server for %s failed to start in %s; disabled there",
                language,
                root,
            )
            return None
        server = _Server(
            client=client,
            last_used=time.time(),
            restarts=self._restarts.get(key, 0),
        )
        self._servers[key] = server
        self._schedule_idle_sweep()
        return server

    async def _restart_or_disable(self, server: _Server, language: str) -> None:
        for key, candidate in list(self._servers.items()):
            if candidate is server:
                count = self._restarts.get(key, 0) + 1
                self._restarts[key] = count
                await self._drop(key)
                if count > self.max_restarts:
                    self._disabled.add((key[0], language))
                    logger.info(
                        "LSP server for %s crashed repeatedly; disabled in %s",
                        language,
                        key[0],
                    )
                return

    def _evict_idle(self) -> None:
        now = time.time()
        for key, server in list(self._servers.items()):
            if now - server.last_used > self.idle_timeout:
                task = asyncio.create_task(self._drop(key))
                task.add_done_callback(lambda _task: None)

    def _schedule_idle_sweep(self) -> None:
        if self.idle_timeout <= 0:
            return
        if self._idle_task is not None and not self._idle_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._idle_task = loop.create_task(self._idle_sweep())

    async def _idle_sweep(self) -> None:
        """Drop servers that have had no work for ``idle_timeout`` seconds."""

        interval = max(1.0, min(60.0, self.idle_timeout / 10))
        try:
            while self._servers:
                await asyncio.sleep(interval)
                now = time.time()
                for key, server in list(self._servers.items()):
                    if now - server.last_used >= self.idle_timeout:
                        await self._drop(key)
        except asyncio.CancelledError:
            return
        finally:
            self._idle_task = None

    async def _drop(self, key: tuple[str, str]) -> None:
        server = self._servers.pop(key, None)
        if server is not None:
            try:
                await server.client.shutdown()
            except Exception:  # noqa: BLE001
                pass

    def drain_notes(self) -> list[str]:
        """Return and clear pending diagnostic notes."""

        notes = self._notes[:]
        self._notes.clear()
        return notes

    async def shutdown(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            await asyncio.gather(self._warm_task, return_exceptions=True)
            self._warm_task = None
        if self._idle_task is not None:
            self._idle_task.cancel()
            await asyncio.gather(self._idle_task, return_exceptions=True)
            self._idle_task = None
        for task in self._pending.values():
            task.cancel()
        self._pending.clear()
        for key in list(self._servers):
            await self._drop(key)


_manager: LspManager | None = None


def get_manager() -> LspManager:
    global _manager
    if _manager is None:
        try:
            config = get_settings().service.lsp
            _manager = LspManager(
                enabled=config.enabled,
                timeout=config.timeout_ms / 1000,
                max_diagnostics=config.max_diagnostics,
                idle_timeout=float(config.idle_timeout_seconds),
                enforce_trust=True,
            )
        except Exception:  # noqa: BLE001 - diagnostics are optional
            _manager = LspManager(enforce_trust=True)
    return _manager


def set_manager(manager: LspManager | None) -> None:
    global _manager
    _manager = manager

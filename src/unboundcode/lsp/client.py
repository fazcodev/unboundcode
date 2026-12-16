"""Minimal JSON-RPC language-server client (diagnostics only).

Framing is LSP's ``Content-Length`` header on stdin/stdout. The client opens and
updates one document, waits for ``textDocument/publishDiagnostics``, and never
implements completions, hover, rename, or formatting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MAX_BODY_BYTES = 8 * 1024 * 1024
_MAX_OPEN_DOCUMENTS = 64


class LspError(RuntimeError):
    pass


def file_uri(path: str | Path) -> str:
    """Return an LSP URI, including Windows drive letters."""

    return Path(path).resolve().as_uri()


class LspClient:
    """One language-server process rooted at one checkout."""

    def __init__(
        self,
        command: list[str],
        root: str | Path,
        *,
        timeout: float = 1.5,
    ) -> None:
        self.command = list(command)
        self.root = Path(root)
        self.timeout = max(0.1, float(timeout))
        self._proc: asyncio.subprocess.Process | None = None
        self._reader: asyncio.Task | None = None
        self._stderr_reader: asyncio.Task | None = None
        self._next_id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._diagnostics: dict[str, list[dict[str, Any]]] = {}
        self._versions: dict[str, int] = {}
        self._opened: set[str] = set()
        self._open_order: list[str] = []
        self._events: dict[str, asyncio.Event] = {}
        self._write_lock = asyncio.Lock()
        self._started = False

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def start(self) -> None:
        if self._started and self.running:
            return
        try:
            from unboundcode.provider_env import process_env

            self._proc = await asyncio.create_subprocess_exec(
                *self.command,
                cwd=str(self.root),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=process_env(),
            )
        except (OSError, ValueError) as error:
            raise LspError(f"could not start {self.command[0]}: {error}") from error
        self._reader = asyncio.create_task(self._read_loop())
        self._stderr_reader = asyncio.create_task(self._drain_stderr())
        await self._initialize()
        self._started = True

    async def _initialize(self) -> None:
        root_uri = file_uri(self.root)
        response = await self._request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": root_uri,
                "workspaceFolders": [
                    {"uri": root_uri, "name": self.root.name or "worktree"}
                ],
                "capabilities": {
                    "textDocument": {
                        "publishDiagnostics": {
                            "relatedInformation": False,
                            "versionSupport": True,
                        }
                    }
                },
            },
            timeout=max(5.0, self.timeout * 3),
        )
        del response
        await self._notify("initialized", {})

    async def collect(
        self,
        path: str | Path,
        text: str,
        *,
        language_id: str = "",
    ) -> list[dict[str, Any]]:
        """Open/update one document and wait for its diagnostics."""

        if not self.running:
            await self.start()
        target = Path(path).resolve()
        uri = file_uri(target)
        version = self._versions.get(uri, 0) + 1
        self._versions[uri] = version
        event = self._events.setdefault(uri, asyncio.Event())
        event.clear()
        if uri in self._opened:
            self._open_order = [item for item in self._open_order if item != uri]
            self._open_order.append(uri)
            await self._notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": version},
                    "contentChanges": [{"text": text}],
                },
            )
        else:
            await self._notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": language_id or "plaintext",
                        "version": version,
                        "text": text,
                    }
                },
            )
            self._opened.add(uri)
            self._open_order.append(uri)
            while len(self._open_order) > _MAX_OPEN_DOCUMENTS:
                evicted = self._open_order.pop(0)
                if evicted == uri:
                    break
                try:
                    await self._notify(
                        "textDocument/didClose",
                        {"textDocument": {"uri": evicted}},
                    )
                except Exception:  # noqa: BLE001 - the server may be gone
                    pass
                self._opened.discard(evicted)
                self._versions.pop(evicted, None)
                self._events.pop(evicted, None)
                self._diagnostics.pop(evicted, None)
        try:
            await asyncio.wait_for(event.wait(), timeout=self.timeout)
        except asyncio.TimeoutError:
            return []
        return list(self._diagnostics.get(uri, []))

    async def _request(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> Any:
        self._next_id += 1
        request_id = self._next_id
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self._pending[request_id] = future
        await self._send(
            {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        )
        try:
            return await asyncio.wait_for(
                future, timeout=timeout or max(5.0, self.timeout * 3)
            )
        finally:
            self._pending.pop(request_id, None)

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _send(self, payload: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise LspError("language server is not running")
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        async with self._write_lock:
            self._proc.stdin.write(header + body)
            await self._proc.stdin.drain()

    async def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stream = self._proc.stdout
        try:
            while True:
                headers: dict[str, str] = {}
                while True:
                    line = await stream.readline()
                    if not line:
                        return
                    stripped = line.decode("ascii", "replace").strip()
                    if not stripped:
                        break
                    key, _, value = stripped.partition(":")
                    headers[key.strip().lower()] = value.strip()
                try:
                    length = int(headers.get("content-length", "0"))
                except ValueError:
                    return
                if length <= 0 or length > _MAX_BODY_BYTES:
                    return
                body = await stream.readexactly(length)
                self._dispatch(json.loads(body.decode("utf-8", "replace")))
        except (asyncio.CancelledError, asyncio.IncompleteReadError):
            return
        except Exception:  # noqa: BLE001 - a broken server must not crash the tool
            logger.debug("LSP reader stopped", exc_info=True)
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(LspError("language server exited"))

    def _dispatch(self, message: dict[str, Any]) -> None:
        if "id" in message and "method" in message:
            # Server-initiated request. Diagnostics-only clients answer empty.
            method = message.get("method")
            result: Any = [] if method == "workspace/configuration" else None
            asyncio.create_task(
                self._send(
                    {"jsonrpc": "2.0", "id": message["id"], "result": result}
                )
            )
            return
        if "id" in message:
            future = self._pending.get(int(message["id"]))
            if future is not None and not future.done():
                if "error" in message:
                    future.set_exception(LspError(str(message["error"])))
                else:
                    future.set_result(message.get("result"))
            return
        if message.get("method") == "textDocument/publishDiagnostics":
            params = message.get("params") or {}
            uri = str(params.get("uri") or "")
            self._diagnostics[uri] = list(params.get("diagnostics") or [])
            event = self._events.get(uri)
            if event is not None:
                event.set()

    async def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    return
                logger.debug("LSP stderr: %s", line.decode("utf-8", "replace").strip())
        except (asyncio.CancelledError, OSError):
            return

    async def shutdown(self) -> None:
        # Close every buffer we opened before the process disappears.
        for uri in list(self._opened):
            try:
                await asyncio.wait_for(
                    self._notify("textDocument/didClose", {"textDocument": {"uri": uri}}),
                    timeout=0.5,
                )
            except Exception:  # noqa: BLE001
                break
        self._opened.clear()
        self._open_order.clear()
        proc = self._proc
        self._proc = None
        self._started = False
        for task in (self._reader, self._stderr_reader):
            if task is not None:
                task.cancel()
        self._reader = None
        self._stderr_reader = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except (OSError, RuntimeError):
            pass
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2)
            except asyncio.TimeoutError:
                proc.kill()
                try:
                    await proc.wait()
                except Exception:  # noqa: BLE001
                    pass

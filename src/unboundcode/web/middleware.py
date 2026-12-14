"""Request caps, rate limits, timeouts, request ids, and typed errors.

This is the outer boundary for every HTTP route. It runs before authentication,
so an oversized body or a hot loop is rejected before a handler allocates or
parses it. WebSocket upgrades bypass this middleware; the chat route performs
the same Host/Origin/session checks itself.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from typing import Any, Awaitable, Callable

from unboundcode.config import get_settings, is_loopback_host

logger = logging.getLogger(__name__)

Scope = dict[str, Any]
Message = dict[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

_JSON_HEADERS = [(b"content-type", b"application/json")]


def error_body(message: str, code: str) -> bytes:
    return json.dumps({"error": message, "code": code}).encode("utf-8")


async def _send_error(
    send: Send,
    status: int,
    code: str,
    message: str,
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    request_id: str = "",
) -> None:
    body = error_body(message, code)
    response_headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode()),
    ]
    if request_id:
        response_headers.append((b"x-request-id", request_id.encode()))
    response_headers.extend(headers or [])
    await send(
        {"type": "http.response.start", "status": status, "headers": response_headers}
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class _RequestTooLarge(Exception):
    pass


class _ResponseTooLarge(Exception):
    pass


class RateLimiter:
    """In-memory fixed-window limiter keyed by bucket and identity."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._entries: dict[tuple[str, str], list[float]] = {}

    def check(self, bucket: str, identity: str, limit: int) -> int | None:
        """Return ``Retry-After`` seconds when limited, else ``None``."""

        if limit <= 0:
            return None
        now = time.monotonic()
        key = (bucket, identity)
        stamps = [
            stamp
            for stamp in self._entries.get(key, [])
            if now - stamp < self.window_seconds
        ]
        if len(stamps) >= limit:
            retry = max(1, int(self.window_seconds - (now - stamps[0])) + 1)
            self._entries[key] = stamps
            return retry
        stamps.append(now)
        self._entries[key] = stamps
        if len(self._entries) > 20_000:
            # Bound memory when a lot of distinct peers appear.
            self._entries = {
                entry: values
                for entry, values in self._entries.items()
                if values and now - values[-1] < self.window_seconds
            }
        return None


_LIMITER = RateLimiter()
_SYNC_PATHS = re.compile(r"^/api/memory/jobs/\d+/retry$")
_WEBHOOK_PATHS = (
    "/api/messaging/telegram/webhook",
    "/api/messaging/whatsapp/webhook",
    "/api/messaging/webhook/incoming",
)


def _bucket_for(method: str, path: str) -> tuple[str, int]:
    settings = get_settings().service
    if path == "/api/chat" and method == "POST":
        return "chat", settings.chat_limit_per_minute
    if _SYNC_PATHS.match(path) or path in (
        "/api/memory/jobs/tick",
        "/api/memory/repo/sync",
    ):
        return "sync", settings.sync_limit_per_minute
    if method in ("GET", "HEAD", "OPTIONS"):
        return "read", settings.rate_limit_per_minute
    return "mutation", settings.mutation_limit_per_minute


def _identity(scope: Scope) -> str:
    """Prefer an authenticated session id, then the peer address.

    A cookie that does not authenticate is ignored, so rotating a forged
    cookie cannot reset the limit. ``X-Forwarded-For`` is never trusted: the
    server is loopback-only.
    """

    headers = {key.lower(): value for key, value in scope.get("headers", [])}
    token = ""
    authorization = headers.get(b"authorization", b"").decode("latin-1")
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    if not token:
        cookie = headers.get(b"cookie", b"").decode("latin-1")
        for part in cookie.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "uc_dashboard" and value:
                token = value
                break
    if token:
        try:
            from unboundcode.web.auth import get_session_manager

            session = get_session_manager().authenticate(token)
            if session is not None:
                return f"session:{session.session_id}"
        except Exception:  # noqa: BLE001 - fall back to the peer address
            pass
    client = scope.get("client")
    return str(client[0]) if client else "unknown"


def _content_length(scope: Scope) -> int | None:
    for key, value in scope.get("headers", []):
        if key.lower() == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


class ServiceGuardMiddleware:
    """ASGI middleware for every HTTP request."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        settings = get_settings().service
        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()
        request_id = uuid.uuid4().hex[:12]
        scope.setdefault("state", {})["request_id"] = request_id

        # The CLI refuses a non-loopback bind, but the module-level app can
        # also be served programmatically. Reject it at the ASGI boundary when
        # the server address is visible, before any route code runs.
        server = scope.get("server")
        bind_host = str(server[0]) if server else ""
        if (
            bind_host
            and bind_host not in {"testclient", "testserver"}
            and not is_loopback_host(bind_host)
        ):
            await _send_error(
                send,
                403,
                "FORBIDDEN",
                "Local dashboard access only",
                request_id=request_id,
            )
            return

        if path.startswith("/api/") and path not in _WEBHOOK_PATHS:
            bucket, limit = _bucket_for(method, path)
            retry = _LIMITER.check(bucket, _identity(scope), limit)
            if retry is not None:
                await _send_error(
                    send,
                    429,
                    "RATE_LIMITED",
                    "Too many requests; retry shortly",
                    headers=[(b"retry-after", str(retry).encode())],
                    request_id=request_id,
                )
                return

        max_body = (
            settings.chat_max_request_bytes
            if path == "/api/chat"
            else settings.max_request_bytes
        )
        declared = _content_length(scope)
        if declared is not None and declared > max_body:
            await _send_error(
                send,
                413,
                "PAYLOAD_TOO_LARGE",
                "Request body is too large",
                request_id=request_id,
            )
            return

        total = 0
        body_rejected = False

        async def capped_receive() -> Message:
            nonlocal total, body_rejected
            message = await receive()
            if message.get("type") == "http.request":
                total += len(message.get("body", b"") or b"")
                if total > max_body:
                    body_rejected = True
                    raise _RequestTooLarge
            return message

        response_started = False
        buffered = path.startswith("/api/") or path.startswith("/v1/")
        response_buffer: list[bytes] = []
        response_headers: list[tuple[bytes, bytes]] = []
        response_status = 200
        response_buffering = False
        response_finished = False
        response_too_large = False
        response_bytes = 0

        async def guarded_send(message: Message) -> None:
            nonlocal response_started, response_status, response_headers
            nonlocal response_buffering, response_finished, response_too_large
            nonlocal response_bytes
            if response_finished:
                return
            kind = message.get("type")
            if kind == "http.response.start":
                response_started = True
                response_status = int(message.get("status", 200))
                response_headers = list(message.get("headers", []))
                content_type = b""
                length: int | None = None
                for key, value in response_headers:
                    lowered = key.lower()
                    if lowered == b"content-type":
                        content_type = value.lower()
                    elif lowered == b"content-length":
                        try:
                            length = int(value)
                        except ValueError:
                            length = None
                if buffered and b"application/json" in content_type:
                    if length is not None and length > settings.max_response_bytes:
                        response_too_large = True
                        await _send_error(
                            send,
                            413,
                            "RESPONSE_TOO_LARGE",
                            "Response exceeds the configured limit",
                            request_id=request_id,
                        )
                        response_finished = True
                        return
                    response_buffering = True
                    return
                await send(message)
                return

            if kind != "http.response.body":
                await send(message)
                return

            if response_too_large:
                return
            body = message.get("body", b"") or b""
            more = bool(message.get("more_body", False))
            if response_buffering:
                response_buffer.append(body)
                response_bytes += len(body)
                if response_bytes > settings.max_response_bytes:
                    response_too_large = True
                    await _send_error(
                        send,
                        413,
                        "RESPONSE_TOO_LARGE",
                        "Response exceeds the configured limit",
                        request_id=request_id,
                    )
                    response_finished = True
                    return
                if not more:
                    payload = b"".join(response_buffer)
                    headers = [
                        (key, value)
                        for key, value in response_headers
                        if key.lower() != b"content-length"
                    ]
                    headers.append((b"content-length", str(len(payload)).encode()))
                    headers.append((b"x-request-id", request_id.encode()))
                    await send(
                        {
                            "type": "http.response.start",
                            "status": response_status,
                            "headers": headers,
                        }
                    )
                    await send(
                        {
                            "type": "http.response.body",
                            "body": payload,
                            "more_body": False,
                        }
                    )
                    response_finished = True
                return

            await send(message)

        timeout = (
            settings.chat_timeout_seconds
            if path == "/api/chat"
            else settings.request_timeout_seconds
        )
        try:
            await asyncio.wait_for(
                self.app(scope, capped_receive, guarded_send),
                timeout=timeout,
            )
        except _RequestTooLarge:
            if not response_started:
                await _send_error(
                    send,
                    413,
                    "PAYLOAD_TOO_LARGE",
                    "Request body is too large",
                    request_id=request_id,
                )
        except asyncio.TimeoutError:
            if not response_started or (response_buffering and not response_finished):
                await _send_error(
                    send,
                    504,
                    "GATEWAY_TIMEOUT",
                    "Request timed out",
                    request_id=request_id,
                )
                response_finished = True
            else:
                logger.warning("request %s timed out after response start", request_id)
        except Exception:  # noqa: BLE001 - the error table owns the response
            logger.exception("unhandled request error (request_id=%s)", request_id)
            if not response_finished and (
                not response_started or response_buffering
            ):
                await _send_error(
                    send,
                    500,
                    "INTERNAL_ERROR",
                    "Internal server error",
                    request_id=request_id,
                )
                response_finished = True

"""Local dashboard session boundary for the memory and project routes.

The browser never carries a bearer token in JavaScript: ``unboundcode web``
mints a one-time nonce, the bootstrap route exchanges it for an HttpOnly
SameSite=Strict cookie, and every memory/project request authenticates that
cookie through ``auth.session.SessionManager``. A loopback client check makes
a remote bind useless even if one is attempted outside the CLI.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import secrets
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import HTTPException, Request, Response

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.auth.session import Session, SessionManager

COOKIE_NAME = "uc_dashboard"
CSRF_HEADER = "x-unboundcode-client"
SESSION_TTL_SECONDS = 12 * 60 * 60
_NONCE_TTL_SECONDS = 60
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient", "testserver"}

_manager = SessionManager()
_nonce_path = Path.home() / ".unboundcode" / "web" / "nonces.json"


def get_session_manager() -> SessionManager:
    return _manager


def _load_nonces() -> dict[str, float]:
    try:
        data = json.loads(_nonce_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    now = time.time()
    return {
        str(key): float(value)
        for key, value in data.items()
        if isinstance(value, (int, float)) and float(value) > now
    }


def _save_nonces(nonces: dict[str, float]) -> None:
    _nonce_path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(_nonce_path.parent)
    temporary = _nonce_path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(nonces), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, _nonce_path)


@contextmanager
def _nonce_lock():
    """M6: serialize nonce read-modify-write across processes."""

    from unboundcode.service import worker_lock

    lock_path = _nonce_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(lock_path.parent)
    descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + 5.0
    try:
        while not worker_lock._try_os_lock(descriptor):  # noqa: SLF001
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for the nonce lock")
            time.sleep(0.01)
        try:
            yield
        finally:
            worker_lock._release_os_lock(descriptor)  # noqa: SLF001
    finally:
        os.close(descriptor)


def mint_bootstrap_nonce() -> str:
    """Create a single-use nonce and persist only its SHA-256."""

    nonce = secrets.token_urlsafe(32)
    digest = hashlib.sha256(nonce.encode()).hexdigest()
    with _nonce_lock():
        nonces = _load_nonces()
        nonces[digest] = time.time() + _NONCE_TTL_SECONDS
        _save_nonces(nonces)
    return nonce


def consume_bootstrap_nonce(nonce: str) -> Session | None:
    if not nonce:
        return None
    digest = hashlib.sha256(nonce.encode()).hexdigest()
    with _nonce_lock():
        nonces = _load_nonces()
        expires = nonces.pop(digest, None)
        _save_nonces(nonces)
    if expires is None or expires < time.time():
        return None
    from unboundcode.config import get_settings

    try:
        ttl = int(get_settings().service.auth_ttl_hours) * 3600
    except Exception:
        ttl = SESSION_TTL_SECONDS
    session = _manager.create_session(
        name="dashboard",
        session_type="api",
        profile="readonly",
        ttl_seconds=max(60, ttl),
    )
    # H8: the dashboard session needs only config and memory capabilities.
    session.metadata["dashboard"] = True
    try:
        from unboundcode.auth.capabilities import Capability, CapabilitySet

        caps = CapabilitySet.empty()
        for capability in (
            Capability.SYSTEM_CONFIG,
            Capability.MEMORY_READ,
            Capability.MEMORY_WRITE,
            Capability.MEMORY_DELETE,
        ):
            caps.grant(
                capability,
                granted_by="local-dashboard",
                reason="loopback dashboard session",
            )
        session.capabilities = caps
    except Exception:
        pass
    return session


def set_session_cookie(response: Response, session: Session) -> None:
    max_age = SESSION_TTL_SECONDS
    if session.expires_at is not None:
        max_age = max(60, int(session.expires_at - time.time()))
    response.set_cookie(
        COOKIE_NAME,
        session.token,
        httponly=True,
        samesite="strict",
        secure=False,
        max_age=max_age,
        path="/",
    )


def _token(request: Request) -> str:
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return request.cookies.get(COOKIE_NAME, "")


def _loopback_hostname(host: str) -> bool:
    """True for localhost, 127.0.0.0/8, and ::1 (including mapped IPv4)."""

    value = (host or "").strip().strip("[]").lower()
    if not value:
        return False
    if value in _LOOPBACK_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


def is_loopback(request: Request) -> bool:
    client = request.client
    host = (client.host if client else "") or ""
    return _loopback_hostname(host)


def split_host(raw_host: str) -> tuple[str, int | None]:
    """Return the hostname and optional port from a Host header."""

    value = (raw_host or "").strip().lower()
    if not value:
        return "", None
    if value.startswith("["):
        end = value.find("]")
        if end == -1:
            return "", None
        host = value[1:end]
        remainder = value[end + 1 :]
        if remainder.startswith(":") and remainder[1:].isdigit():
            return host, int(remainder[1:])
        return host, None
    if value.count(":") == 1:
        name, _, port = value.partition(":")
        if port.isdigit():
            return name, int(port)
        # A malformed port is not a valid loopback host either.
        return value, None
    return value, None


def host_allowed(raw_host: str) -> bool:
    """Validate a Host header (including ``[::1]:port`` and ``name:port``)."""

    value = (raw_host or "").strip().lower()
    if not value:
        return True
    host, _ = split_host(value)
    return _loopback_hostname(host)


def require_dashboard_session(request: Request) -> Session:
    """FastAPI dependency: valid cookie/bearer plus the mutation header."""

    if not is_loopback(request):
        raise HTTPException(
            status_code=403,
            detail={"error": "Local dashboard access only", "code": "FORBIDDEN"},
        )
    session = _manager.authenticate(_token(request))
    if session is None:
        raise HTTPException(
            status_code=401,
            detail={
                "error": "Dashboard session required; run unboundcode web --print-url",
                "code": "UNAUTHORIZED",
            },
        )
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        if request.headers.get(CSRF_HEADER, "") != "dashboard":
            raise HTTPException(
                status_code=403,
                detail={
                    "error": "Missing dashboard request header",
                    "code": "FORBIDDEN",
                },
            )
    request.state.session = session
    request.state.session_key = session.session_id
    request.state.capabilities = session.capabilities
    return session


def authenticate_websocket(websocket: Any) -> Session | None:
    """Authenticate a same-origin WebSocket before it can run an agent."""

    client = getattr(websocket, "client", None)
    host = (getattr(client, "host", "") or "") if client else ""
    if not _loopback_hostname(host):
        return None
    headers = getattr(websocket, "headers", {}) or {}
    # N7: a forwarded/tunneled WebSocket must not reach the dashboard route.
    for name in (
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "forwarded",
        "cf-connecting-ip",
        "cf-ray",
        "true-client-ip",
    ):
        if headers.get(name):
            return None
    host_header = str(headers.get("host", "") or "").strip().lower()
    if not host_allowed(host_header):
        return None
    origin = str(headers.get("origin", "") or "").strip()
    authorization = str(headers.get("authorization", "") or "")
    # N5: accept only the exact canonical dashboard origin. The Next.js dev
    # origin is accepted only on an explicitly dev server.
    if origin:
        host_name, host_port = split_host(host_header)
        scope = getattr(websocket, "scope", {}) or {}
        server = scope.get("server")
        if host_port is None and server and len(server) > 1:
            host_port = int(server[1])
        expected = f"http://127.0.0.1:{host_port}" if host_port else ""
        normalized = origin.rstrip("/").lower()
        allowed = bool(
            expected
            and host_name == "127.0.0.1"
            and normalized == expected
        )
        if not allowed:
            app = getattr(websocket, "app", None)
            dev = bool(getattr(getattr(app, "state", None), "dev", False))
            allowed = dev and normalized == "http://localhost:3000"
        if not allowed:
            return None
    elif not authorization.lower().startswith("bearer "):
        return None
    token = websocket.cookies.get(COOKIE_NAME, "")
    if authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    return _manager.authenticate(token)


def require_system_config(session: Session, request: Request) -> None:
    """Administrative routes need SYSTEM_CONFIG and the mutation header."""

    from unboundcode.auth.capabilities import Capability

    if request.headers.get(CSRF_HEADER, "") != "dashboard":
        raise HTTPException(
            status_code=403,
            detail={"error": "Missing dashboard request header", "code": "FORBIDDEN"},
        )
    allowed, reason = session.capabilities.check(Capability.SYSTEM_CONFIG)
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail={"error": reason, "code": "FORBIDDEN"},
        )


def audit_service(
    action: str,
    session: Session | None = None,
    *,
    data: dict[str, Any] | None = None,
    success: bool = True,
) -> None:
    """Record an administrative action in the shared audit log."""

    from unboundcode.auth.audit import AuditEvent, AuditEventType

    try:
        _manager.audit.log_now(
            AuditEvent(
                event_type=AuditEventType.SERVICE_REQUEST,
                session_id=session.session_id if session else "",
                capability=action,
                data=data or {},
                success=success,
            )
        )
    except Exception:
        pass


def require_memory_write(session: Session, request: Request) -> None:
    from unboundcode.auth.capabilities import Capability

    allowed, reason = session.capabilities.check(Capability.MEMORY_WRITE)
    if not allowed:
        raise HTTPException(
            status_code=403,
            detail={"error": reason, "code": "FORBIDDEN"},
        )
    if request.headers.get(CSRF_HEADER, "") != "dashboard":
        raise HTTPException(
            status_code=403,
            detail={
                "error": "Missing dashboard request header",
                "code": "FORBIDDEN",
            },
        )


def safe_next(value: str | None) -> str:
    """Accept only a same-origin absolute path for post-bootstrap redirects."""

    if not value:
        return "/"
    parsed = urlparse(value)
    if parsed.scheme or parsed.netloc or not value.startswith("/"):
        return "/"
    if value.startswith("//"):
        return "/"
    return value


def bootstrap_redirect_url(request: Request) -> str:
    """Absolute URL used by the CLI when it opens the browser."""

    base = str(request.base_url).rstrip("/")
    return f"{base}/api/auth/bootstrap?nonce={mint_bootstrap_nonce()}"


def build_memory_service(project_path: str | Path | None = None):
    from unboundcode.runtime import build_memory_service as build_service

    return build_service(project_path=project_path or Path.cwd())


_ABSOLUTE_PATH = re.compile(
    r"(?:(?<![A-Za-z0-9])[A-Za-z]:[\\/]|(?<![\w:/])/(?![/]))"
    r"(?:[^\s:;,\"'<>|]+[\\/])*[^\s:;,\"'<>|]*"
)


def redact_paths(message: str) -> str:
    """Keep host filesystem paths out of HTTP error bodies."""

    return _ABSOLUTE_PATH.sub("<path>", message)


def error_detail(exc: Exception) -> dict[str, Any]:
    code = getattr(exc, "code", None) or "INTERNAL_ERROR"
    message = redact_paths(str(exc) or type(exc).__name__)
    return {"error": message[:500], "code": str(code)}

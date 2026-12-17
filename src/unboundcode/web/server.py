"""FastAPI server for the UnboundCode dashboard.

This is the only HTTP server. Every route group is registered with the
dashboard session dependency in ``create_app`` so a new route cannot become
unauthenticated by forgetting a decorator. The explicit exemptions are the
nonce bootstrap, health, signed messaging webhooks, and static assets.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from unboundcode.config import get_settings, is_loopback_host
from unboundcode.web.auth import (
    host_allowed,
    redact_paths,
    require_dashboard_session,
    split_host,
)
from unboundcode.web.middleware import ServiceGuardMiddleware
from unboundcode.web.routes import (
    arcane,
    chat,
    jobs,
    mcp,
    memory,
    messaging,
    plugins,
    settings,
    setup,
    skills,
    usage,
)

logger = logging.getLogger(__name__)

_LOOPBACK_CLIENTS = {"127.0.0.1", "::1", "localhost", "testclient", "testserver"}
_STATUS_CODES = {
    400: "INVALID_REQUEST",
    401: "UNAUTHORIZED",
    405: "INVALID_REQUEST",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    429: "RATE_LIMITED",
    500: "INTERNAL_ERROR",
    503: "SERVICE_UNAVAILABLE",
    504: "GATEWAY_TIMEOUT",
}


def _assert_cors_policy(app: FastAPI) -> None:
    """Never allow a wildcard origin together with credentials."""

    for middleware in app.user_middleware:
        if middleware.cls.__name__ != "CORSMiddleware":
            continue
        options = middleware.kwargs or {}
        if "*" in (options.get("allow_origins") or []) and options.get(
            "allow_credentials"
        ):
            raise RuntimeError(
                "CORS may not combine allow_origins=['*'] with credentials"
            )


def _argv_host() -> str:
    args = sys.argv[1:]
    for index, arg in enumerate(args):
        if arg == "--host" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("--host="):
            return arg.split("=", 1)[1]
    return ""


def _assert_loopback_bind() -> None:
    host = _argv_host() or os.environ.get("UVICORN_HOST", "")
    if host and not is_loopback_host(host):
        raise RuntimeError(
            "The dashboard only binds to loopback; non-loopback --host is refused"
        )


def _static_ok() -> bool:
    return (Path(__file__).parent / "static" / "index.html").is_file()


def _webhook_host_allowed(raw_host: str) -> bool:
    """Allow the configured public webhook hostname on signed ingress paths.

    A tunnel forwards the public Host header to the loopback server. The
    Host guard must still reject arbitrary hosts, but the exact host in
    service.public_base_url is expected and safe on the three webhook paths
    only (they verify signatures and never use a dashboard session).
    """

    try:
        public_url = get_settings().service.public_base_url
    except Exception:  # noqa: BLE001 - invalid settings are handled elsewhere
        return False
    if not public_url:
        return False
    parsed = urlparse(public_url)
    expected_host = (parsed.hostname or "").lower()
    if not expected_host:
        return False
    host, port = split_host(raw_host)
    if host.lower() != expected_host:
        return False
    expected_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return port in (None, expected_port)


def _package_version() -> str:
    try:
        from importlib.metadata import version

        return version("unboundcode")
    except Exception:
        return "0.0.0"


def _daemon_autostart_allowed() -> bool:
    """Autostart only when no separate daemon owns the worker."""

    try:
        from unboundcode.service.supervisor import DaemonSupervisor
        from unboundcode.service.worker_lock import current_owner

        owner = current_owner()
        if owner and owner.get("owner") == "daemon":
            return False
        status = DaemonSupervisor().status()
        # A supervisor in backoff (or one that reached `failed`) is still the
        # owner of daemon policy. Do not start an in-process daemon beside it;
        # the dashboard Start button resets that state explicitly.
        if status.get("supervisor_pid") or status.get("state") != "stopped":
            return False
        return True
    except Exception:  # noqa: BLE001 - autostart must never break web
        return False


@asynccontextmanager
async def _lifespan(app: FastAPI):
    _assert_loopback_bind()
    # Load the config once at startup: an invalid service.public_base_url or
    # bind must fail the server, not the first request.
    get_settings()
    app.state.started = False
    app.state.started_at = time.time()

    from unboundcode.web import worker as web_worker

    app.state.worker_started = await asyncio.to_thread(web_worker.start)
    app.state.started = True

    # Existing installations may still have a configured bot but no paired
    # chat after the auto-registration default changed. Point them at the
    # explicit pairing command instead of silently dropping messages.
    try:
        from unboundcode.messaging import get_messenger

        messaging_status = get_messenger().get_status()
        configured = any(
            bool(info.get("configured"))
            for info in messaging_status.get("platforms", {}).values()
        )
        paired = any(
            int(info.get("registered_chats") or 0) > 0
            for info in messaging_status.get("platforms", {}).values()
        )
        if configured and not paired:
            logger.warning(
                "Messaging is configured but no chat is paired; run "
                "`unboundcode messaging pair` and send /pair <code> from the chat"
            )
    except Exception:  # noqa: BLE001 - messaging is optional in web-only mode
        pass

    async def _tick_loop() -> None:
        interval = max(1, int(get_settings().service.tick_interval_seconds))
        while True:
            await asyncio.sleep(interval)
            await asyncio.to_thread(web_worker.wake)
            # Drain a burst, then return to the slow interval.
            await asyncio.sleep(1)
            await asyncio.to_thread(web_worker.wake)

    async def _replay_inbox() -> None:
        """Deliver messages a webhook already acknowledged before a crash."""

        try:
            from unboundcode.web.inbox import get_inbox
            from unboundcode.web.routes.messaging import replay_pending_inbox

            get_inbox().reset_stale()
            replayed = await replay_pending_inbox()
            if replayed:
                logger.info("Replayed %d persisted inbound message(s)", replayed)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - messaging is optional; web must start
            logger.exception("Inbound inbox replay failed")

    from unboundcode.web import daemon_runtime

    ticker = asyncio.create_task(_tick_loop())
    inbox_replay: asyncio.Task | None = None
    if bool(getattr(app.state, "replay_inbox", True)):
        inbox_replay = asyncio.create_task(_replay_inbox())
    if get_settings().service.daemon_autostart and await asyncio.to_thread(
        _daemon_autostart_allowed
    ):
        await daemon_runtime.start()

    try:
        yield
    finally:
        app.state.started = False
        ticker.cancel()
        if inbox_replay is not None:
            inbox_replay.cancel()
        await daemon_runtime.stop(timeout=5)
        try:
            from unboundcode.lsp.manager import get_manager as get_lsp_manager

            await get_lsp_manager().shutdown()
        except Exception:  # noqa: BLE001 - diagnostics are optional
            pass
        await asyncio.to_thread(web_worker.stop)


def create_app(*, dev: bool = False, replay_inbox: bool = True) -> FastAPI:
    """Create and configure the FastAPI application.

    ``dev`` allows the Next.js development origin (``localhost:3000``) to
    reach the proxied API. Production uses only the canonical loopback host.
    ``replay_inbox`` turns off startup delivery of persisted webhook messages,
    so tests never touch the user's real inbox.
    """

    # Startup replay reads the user's real inbox; tests turn it off.
    app = FastAPI(
        title="UnboundCode Dashboard",
        description="Local-first AI coding assistant dashboard",
        version="0.7.0",
        lifespan=_lifespan,
        # These framework routes would otherwise bypass the app-level session
        # dependency; the local dashboard does not need a public API explorer.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    # No CORSMiddleware: the UI is same-origin and the dev UI is proxied. If a
    # cross-origin client is ever added, use an exact list and keep this guard.
    app.state.replay_inbox = replay_inbox
    app.state.dev = bool(dev)

    _assert_cors_policy(app)

    # Installed first so it wraps the host guard and every route.
    app.add_middleware(ServiceGuardMiddleware)

    @app.middleware("http")
    async def loopback_and_host_guard(request: Request, call_next):
        """Reject DNS-rebinding Host headers before any route runs."""

        # N7: a public tunnel should only reach webhook ingress, never the
        # loopback dashboard. Forwarding headers on any other path mean a
        # proxy or tunnel is in front of the server.
        path = request.url.path
        webhook_paths = {
            "/api/messaging/telegram/webhook",
            "/api/messaging/whatsapp/webhook",
            "/api/messaging/webhook/incoming",
        }
        forwarding_headers = (
            "x-forwarded-for",
            "x-forwarded-host",
            "x-forwarded-proto",
            "forwarded",
            "cf-connecting-ip",
            "cf-ray",
            "true-client-ip",
        )
        if path not in webhook_paths and any(
            request.headers.get(name) for name in forwarding_headers
        ):
            return JSONResponse(
                status_code=403,
                content={
                    "error": "Proxy access is allowed only on webhook paths",
                    "code": "FORBIDDEN",
                },
            )

        raw_host = (request.headers.get("host") or "").strip()
        if raw_host and not host_allowed(raw_host):
            # N57: a tunnel forwards the public Host header. The exact
            # configured public webhook host is valid on webhook ingress only;
            # every dashboard/API path and every other Host stays rejected.
            if not (path in webhook_paths and _webhook_host_allowed(raw_host)):
                return JSONResponse(
                    status_code=403,
                    content={"error": "Untrusted Host header", "code": "FORBIDDEN"},
                )
        # The CLI and cookie names use 127.0.0.1 as the stable origin. Only
        # canonicalize when the Host port is this server's own port, so the
        # Next.js dev proxy (localhost:3000 -> 127.0.0.1:8765) keeps working.
        host, host_port = split_host(raw_host)
        if not dev and host in {"localhost", "::1"} and host_port == 3000:
            return JSONResponse(
                status_code=403,
                content={"error": "Untrusted Host header", "code": "FORBIDDEN"},
            )
        server = request.scope.get("server")
        server_port = int(server[1]) if server and server[1] else request.url.port
        if host in {"localhost", "::1"} and host_port and host_port == server_port:
            path = request.url.path
            wants_html = "text/html" in request.headers.get("accept", "")
            if request.method in {"GET", "HEAD"} and (
                path in {"/", "/index.html", "/api/auth/bootstrap"}
                or (not path.startswith("/api/") and wants_html)
            ):
                query = f"?{request.url.query}" if request.url.query else ""
                return RedirectResponse(
                    f"http://127.0.0.1:{host_port}{path}{query}",
                    status_code=307,
                )
            if path.startswith("/api/"):
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": (
                            "Open the dashboard at http://127.0.0.1 "
                            "to reuse the canonical session"
                        ),
                        "code": "UNAUTHORIZED",
                    },
                )
        client = request.client
        client_host = (client.host if client else "") or ""
        if (
            client_host
            and client_host not in _LOOPBACK_CLIENTS
            and not client_host.startswith("127.")
        ):
            return JSONResponse(
                status_code=403,
                content={"error": "Local dashboard access only", "code": "FORBIDDEN"},
            )
        response = await call_next(request)
        # L1: security headers and no remote images in dashboard pages.
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault(
            "Content-Security-Policy",
            "img-src 'self' data:; frame-ancestors 'self'",
        )
        return response

    @app.exception_handler(StarletteHTTPException)
    @app.exception_handler(HTTPException)
    async def typed_http_error(request: Request, exc: HTTPException):
        detail = exc.detail
        if isinstance(detail, dict) and "error" in detail:
            content = dict(detail)
        else:
            content = {"error": str(detail)}
        content.setdefault(
            "code", _STATUS_CODES.get(exc.status_code, "INTERNAL_ERROR")
        )
        if isinstance(content.get("error"), str):
            content["error"] = redact_paths(content["error"])
        headers = dict(exc.headers or {})
        request_id = str(getattr(request.state, "request_id", "") or "")
        if request_id:
            headers.setdefault("x-request-id", request_id)
        return JSONResponse(status_code=exc.status_code, content=content, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        del exc
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid request", "code": "INVALID_REQUEST"},
        )

    @app.exception_handler(Exception)
    async def unhandled_error(request: Request, exc: Exception):
        request_id = str(getattr(request.state, "request_id", "") or "")
        logger.exception("unhandled route error (request_id=%s)", request_id)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "code": "INTERNAL_ERROR"},
            headers={"x-request-id": request_id} if request_id else None,
        )

    # Health is unauthenticated, loopback-only, and contains no paths/secrets.
    @app.get("/v1/health", include_in_schema=False)
    async def health(request: Request):
        from unboundcode.service.supervisor import DaemonSupervisor
        from unboundcode.web import daemon_runtime, worker

        started = bool(getattr(request.app.state, "started", False))
        static_ok = _static_ok()
        # Another process may own the worker; memory is still healthy there.
        memory_ok = worker.memory_ok() or worker.owner() is not None
        daemon_state = "stopped"
        try:
            runtime_state = daemon_runtime.status()
            if runtime_state.get("running") or runtime_state.get("state") == "failed":
                daemon_state = str(runtime_state.get("state") or "running")
            else:
                daemon_state = str(
                    DaemonSupervisor().status().get("state") or "stopped"
                )
        except Exception:  # noqa: BLE001
            pass
        if not started:
            status = "starting"
        elif memory_ok and static_ok:
            status = "ok"
        else:
            status = "degraded"
        payload = {
            "status": status,
            "version": _package_version(),
            "uptime": (
                int(time.time() - request.app.state.started_at)
                if getattr(request.app.state, "started_at", None)
                else 0
            ),
            "queue_depth": worker.queue_depth(),
            "memory_ok": memory_ok,
            "static_ok": static_ok,
            "worker_owner": worker.owner_label(),
            "daemon_state": daemon_state,
        }
        return JSONResponse(status_code=200 if started else 503, content=payload)

    # Authenticated route groups. The dependency is attached here, not route by
    # route, so a newly added router cannot quietly become public.
    auth_dependency = [Depends(require_dashboard_session)]
    for module in (jobs, settings, arcane, plugins, skills, mcp, usage, setup):
        app.include_router(
            module.router,
            prefix="/api",
            dependencies=auth_dependency,
        )
    # The chat HTTP routes use the app-level dependency; the WebSocket route is
    # separate because an HTTP dependency cannot run on an upgrade. The WS
    # performs the same cookie/bearer, Host, and Origin checks before accept().
    app.include_router(chat.router, prefix="/api", dependencies=auth_dependency)
    app.include_router(chat.websocket_router, prefix="/api")
    # Memory routes also carry a per-route dependency (idempotent).
    app.include_router(memory.router, prefix="/api", dependencies=auth_dependency)
    app.include_router(
        messaging.admin_router, prefix="/api", dependencies=auth_dependency
    )

    # Explicit exemptions: nonce exchange and signature-verified ingress.
    app.include_router(memory.bootstrap_router, prefix="/api")
    app.include_router(messaging.webhook_router, prefix="/api")

    @app.api_route(
        "/api/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        include_in_schema=False,
    )
    async def api_not_found(full_path: str):
        del full_path
        return JSONResponse(
            status_code=404,
            content={"error": "API route not found", "code": "NOT_FOUND"},
        )

    # Serve the built Next.js export. Static assets are not buffered through
    # the JSON response cap.
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists() and static_dir.is_dir():
        next_dir = static_dir / "_next"
        if next_dir.is_dir():
            app.mount("/_next", StaticFiles(directory=next_dir), name="next_static")

        if (static_dir / "favicon.ico").exists():

            @app.get("/favicon.ico")
            async def favicon():
                return FileResponse(static_dir / "favicon.ico")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            if full_path == "api" or full_path.startswith("api/"):
                return JSONResponse(
                    status_code=404,
                    content={"error": "API route not found", "code": "NOT_FOUND"},
                )
            root = static_dir.resolve()

            def inside(candidate: Path) -> bool:
                try:
                    candidate.resolve().relative_to(root)
                    return True
                except (OSError, ValueError):
                    return False

            candidates = [
                static_dir / full_path,
                static_dir / f"{full_path}.html",
                static_dir / full_path / "index.html",
            ]
            for candidate in candidates:
                if inside(candidate) and candidate.is_file():
                    return FileResponse(candidate)

            root_index = static_dir / "index.html"
            if root_index.is_file():
                return FileResponse(root_index)
            return JSONResponse(
                status_code=404,
                content={"error": "Not found", "code": "NOT_FOUND"},
            )

    return app


app = create_app()

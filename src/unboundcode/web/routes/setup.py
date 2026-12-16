"""Setup API routes — web-based onboarding for non-technical users.

Provides endpoints for the full setup flow:
- Setup status (what's configured)
- Soul generation (natural language → YAML)
- Soul management (save, load, preview)
- Daemon control (start, stop, status)
"""

import asyncio
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from unboundcode.auth.session import Session
from unboundcode.web.auth import (
    audit_service,
    require_dashboard_session,
    require_system_config,
)

router = APIRouter()


# ── Request/Response Models ────────────────────────────

class SoulGenerateRequest(BaseModel):
    """Request to generate a soul from natural language."""
    description: str
    agent_name: str = "UnboundCode"


class SoulSaveRequest(BaseModel):
    """Request to save soul YAML content."""
    content: str


class SoulPickListRequest(BaseModel):
    """Request to generate soul from preset behaviors."""
    agent_name: str = "UnboundCode"
    tagline: str = "Open-source AI agent that actually does things"
    behaviors: list[str]  # List of behavior keys to enable


# ── Setup Status ───────────────────────────────────────

@router.get("/setup/status")
def get_setup_status():
    """Get the full setup status — what's configured and what's missing."""
    import os

    from unboundcode.onboarding import (
        get_credentials_path,
        load_config,
        provider_info,
        soul_exists,
    )

    config = load_config()

    # Provider status — detect default provider or find first configured one
    provider_name = config.get("default_provider", "")
    if not provider_name:
        # Auto-detect: find first provider with api_key in config
        for pname in config.get("providers", {}):
            if config["providers"][pname].get("api_key"):
                provider_name = pname
                break

    info = provider_info(provider_name)
    provider_config = config.get("providers", {}).get(provider_name, {})
    provider_model = provider_config.get("model", "")

    # Check for API key in multiple locations
    credentials = {}
    creds_path = get_credentials_path()
    if creds_path.exists():
        import yaml
        with open(creds_path) as f:
            credentials = yaml.safe_load(f) or {}

    has_key = bool(
        provider_config.get("api_key") or
        credentials.get(provider_name) or
        (info.get("env_var") and os.environ.get(info["env_var"]))
    )

    # Messaging status
    messaging_configured = False
    try:
        from unboundcode.messaging import get_messenger
        messenger = get_messenger()
        status = messenger.get_status()
        platforms = status.get("platforms", {})
        messaging_configured = any(
            p.get("configured", False) for p in platforms.values()
        )
    except Exception:
        pass

    # Soul status
    has_soul = soul_exists()
    soul_summary = None
    if has_soul:
        try:
            import yaml
            soul_path = Path.home() / ".unboundcode" / "proactive.yaml"
            raw = soul_path.read_text()
            parsed = yaml.safe_load(raw)
            if isinstance(parsed, dict):
                identity = parsed.get("identity", {})
                behaviors = parsed.get("behaviors", [])
                active = [b for b in behaviors if b.get("enabled", False)]
                soul_summary = {
                    "name": identity.get("name", "UnboundCode"),
                    "tagline": identity.get("tagline", ""),
                    "behavior_count": len(active),
                    "behavior_names": [b.get("name", "?") for b in active],
                }
        except Exception:
            pass

    # Daemon status. The dashboard can own an in-process daemon, which does
    # not write the standalone PID/state files and would look stopped here.
    daemon_running = False
    try:
        from unboundcode.web import daemon_runtime

        runtime_state = daemon_runtime.status()
        if runtime_state.get("running") or runtime_state.get("state") == "failed":
            daemon_running = bool(runtime_state.get("running"))
        else:
            from unboundcode.service.supervisor import DaemonSupervisor

            daemon_running = bool(
                DaemonSupervisor(Path.cwd()).status().get("running")
            )
    except Exception:
        pass

    return {
        "provider": {
            "configured": bool(provider_name and has_key),
            "name": info.get("name", provider_name),
            "model": provider_model,
        },
        "messaging": {
            "configured": messaging_configured,
        },
        "soul": {
            "configured": has_soul,
            "summary": soul_summary,
        },
        "daemon": {
            "running": daemon_running,
        },
        "complete": bool(provider_name and has_key),  # Minimum requirement
        "fully_setup": bool(provider_name and has_key and has_soul),
    }


# ── Soul Endpoints ─────────────────────────────────────

@router.get("/setup/soul")
def get_soul():
    """Get the current soul file content."""
    soul_path = Path.home() / ".unboundcode" / "proactive.yaml"

    if not soul_path.exists():
        return {"exists": False, "content": None, "parsed": None}

    try:
        import yaml
        content = soul_path.read_text()
        parsed = yaml.safe_load(content)
        return {"exists": True, "content": content, "parsed": parsed}
    except Exception as e:
        return {"exists": True, "content": soul_path.read_text(), "parsed": None, "error": str(e)}


@router.post("/setup/soul/generate")
def generate_soul_from_description(req: SoulGenerateRequest):
    """Generate a soul YAML from a natural language description using the configured LLM."""
    if not req.description.strip():
        raise HTTPException(
            status_code=400, detail="Description cannot be empty")

    try:
        from unboundcode.onboarding import _generate_soul_from_description
        result = _generate_soul_from_description(
            req.description, req.agent_name)

        if not result:
            raise HTTPException(
                status_code=500, detail="Soul generation returned empty result")

        return {"success": True, "content": result}
    except ImportError as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=f"Missing dependency: {redact(str(e))}")
    except RuntimeError as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(e)))
    except Exception as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=f"Generation failed: {redact(str(e))}")


@router.post("/setup/soul/preset")
def generate_soul_from_presets(req: SoulPickListRequest):
    """Generate a soul from preset behavior selections."""
    from unboundcode.onboarding import generate_soul

    content = generate_soul(
        agent_name=req.agent_name,
        tagline=req.tagline,
        enabled_behaviors=req.behaviors,
    )

    return {"success": True, "content": content}


@router.post("/setup/soul/save")
def save_soul_content(
    req: SoulSaveRequest,
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Save soul YAML content to ~/.unboundcode/proactive.yaml."""
    require_system_config(session, request)
    import yaml

    # Validate it's parseable YAML
    try:
        parsed = yaml.safe_load(req.content)
        if not isinstance(parsed, dict):
            raise HTTPException(
                status_code=400, detail="Invalid YAML: must be a dictionary")
        if "behaviors" not in parsed:
            raise HTTPException(
                status_code=400, detail="Invalid soul: missing 'behaviors' section")
    except yaml.YAMLError as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(
            status_code=400, detail=f"Invalid YAML syntax: {redact(str(e))}")

    from unboundcode.onboarding import save_soul

    path = save_soul(req.content)
    audit_service(
        "soul.save",
        session,
        data={"path": str(path), "request_id": getattr(request.state, "request_id", "")},
    )

    return {"success": True, "path": str(path)}


@router.get("/setup/soul/behaviors")
def get_default_behaviors():
    """Get the list of default behaviors available for soul creation."""
    from unboundcode.onboarding import DEFAULT_BEHAVIORS

    return {
        "behaviors": [
            {
                "key": b["key"],
                "name": b["name"],
                "label": b["label"],
                "interval": b["interval"],
                "active_hours": b["active_hours"],
                "priority": b["priority"],
                "default": b["default"],
                "notify": b["notify"],
            }
            for b in DEFAULT_BEHAVIORS
        ]
    }


# ── Daemon Control ─────────────────────────────────────

@router.get("/setup/daemon/status")
def get_daemon_status():
    """Get daemon status from the supervisor, never by probing a raw PID."""

    try:
        from unboundcode.web import daemon_runtime

        runtime_state = daemon_runtime.status()
        if runtime_state.get("running") or runtime_state.get("state") == "failed":
            return runtime_state
        from unboundcode.service.supervisor import DaemonSupervisor

        return DaemonSupervisor(Path.cwd()).status()
    except Exception as error:  # noqa: BLE001 - status must not break the page
        return {"running": False, "pid": None, "state": "failed", "error": str(error)}


@router.post("/setup/daemon/start")
async def start_daemon(
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Start the daemon beside the web worker (explicit user action)."""

    from unboundcode.service.supervisor import DaemonAlreadyRunning, DaemonSupervisor
    from unboundcode.web import daemon_runtime, worker

    owner_label = worker.owner_label()
    if owner_label not in ("web", "none"):
        return {
            "success": True,
            "message": f"Daemon not started; the memory worker is owned by {owner_label}",
            "already_running": True,
            "worker_owner": owner_label,
        }

    if owner_label == "web":
        if daemon_runtime.running():
            return {
                "success": True,
                "message": "Daemon is already running",
                "already_running": True,
                **daemon_runtime.status(),
            }
        result = await daemon_runtime.start()
        audit_service(
            "daemon.start",
            session,
            data={
                "request_id": getattr(request.state, "request_id", ""),
                "inprocess": True,
            },
        )
        return {
            "success": True,
            "pid": result.get("pid"),
            "inprocess": True,
            "message": "Daemon starting beside the dashboard worker",
        }

    supervisor = DaemonSupervisor(Path.cwd())
    try:
        # Spawning is quick, but it is process work; never do it on the loop.
        result = await asyncio.to_thread(supervisor.start)
    except DaemonAlreadyRunning as error:
        return {
            "success": True,
            "message": "Daemon is already running",
            "already_running": True,
            **error.status,
        }
    except Exception as error:  # noqa: BLE001
        audit_service("daemon.start", session, success=False, data={"error": str(error)})
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to start daemon: {error}", "code": "INTERNAL_ERROR"},
        ) from error

    audit_service(
        "daemon.start",
        session,
        data={"request_id": getattr(request.state, "request_id", "")},
    )
    return {
        "success": True,
        "pid": result.get("supervisor_pid"),
        "message": f"Daemon starting (supervisor {result.get('supervisor_pid')})",
    }


@router.post("/setup/daemon/stop")
async def stop_daemon(
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Stop the in-process daemon or the supervised one."""

    from unboundcode.service.supervisor import DaemonSupervisor
    from unboundcode.web import daemon_runtime

    try:
        runtime_status = daemon_runtime.status()
        if runtime_status.get("running") or runtime_status.get("state") == "failed":
            result = await daemon_runtime.stop()
        else:
            # stop() waits for the daemon to exit; run it off the event loop.
            result = await asyncio.to_thread(DaemonSupervisor(Path.cwd()).stop)
    except Exception as error:  # noqa: BLE001
        audit_service("daemon.stop", session, success=False, data={"error": str(error)})
        raise HTTPException(
            status_code=500,
            detail={"error": f"Failed to stop daemon: {error}", "code": "INTERNAL_ERROR"},
        ) from error

    audit_service(
        "daemon.stop",
        session,
        data={"request_id": getattr(request.state, "request_id", "")},
    )
    if result.get("forced"):
        message = (
            "Daemon forced to stop"
            if result.get("stopped")
            else "Forced stop requested; the daemon is still finishing"
        )
    else:
        message = "Daemon stopped" if result.get("stopped") else "Stop requested"
    return {
        "success": bool(result.get("stopped")),
        "message": message,
        **result,
    }

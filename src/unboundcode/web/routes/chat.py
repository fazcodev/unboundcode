"""Chat WebSocket and API routes."""

import asyncio
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from unboundcode.auth.session import Session
from unboundcode.web.auth import authenticate_websocket, require_dashboard_session

router = APIRouter()
websocket_router = APIRouter()


class ChatMessage(BaseModel):
    """Chat message model."""

    message: str
    provider: str | None = None
    model: str | None = None
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    """Chat response model."""

    response: str
    success: bool
    conversation_id: str | None = None


class TrustRequest(BaseModel):
    """Dashboard folder trust toggle (C4)."""

    trusted: bool


@router.get("/project/trust")
async def get_project_trust() -> dict[str, Any]:
    from unboundcode.folder_trust import is_folder_trusted

    root = Path.cwd().resolve()
    return {
        "path": str(root),
        "trusted": is_folder_trusted(root),
        "loopback": True,
    }


@router.post("/project/trust")
async def set_project_trust(req: TrustRequest) -> dict[str, Any]:
    from unboundcode.folder_trust import set_folder_trust

    root = Path.cwd().resolve()
    set_folder_trust(root, bool(req.trusted))
    return {"path": str(root), "trusted": bool(req.trusted), "loopback": True}


def _provider_for(message_data: dict[str, Any]):
    from unboundcode.onboarding import get_provider_api_key, load_config
    from unboundcode.providers.llm import Provider

    provider_name = message_data.get("provider") or "gemini"
    api_key = get_provider_api_key(provider_name)
    config = load_config()
    model = message_data.get("model") or config.get("providers", {}).get(
        provider_name, {}
    ).get("model")
    provider = Provider(provider_name)
    # Pass the key in the request config. Writing it to os.environ made it
    # process-wide and inherited by every shell and MCP subprocess.
    if api_key:
        provider.config.api_key = api_key
    if model:
        provider.config.model = model
    return provider


def _role_models() -> dict[str, Any]:
    """Persisted /swarm-models pins, so dashboard delegations honour them."""

    try:
        from unboundcode.autonomous.swarm_models import load_persisted_role_models
        from unboundcode.config import load_config

        return load_persisted_role_models(load_config())
    except Exception:  # noqa: BLE001 - pins must never break chat construction
        return {}


async def _pump_events(
    websocket: WebSocket, events: "asyncio.Queue[dict[str, Any] | None]"
) -> None:
    """Send queued agent events until the turn closes the queue."""

    while True:
        event = await events.get()
        if event is None:
            return
        try:
            await websocket.send_json(event)
        except Exception:  # noqa: BLE001 - a closed socket ends the pump
            return


@websocket_router.websocket("/chat")
async def chat_websocket(websocket: WebSocket):
    """WebSocket endpoint for real-time chat streaming.

    One agent/session is reused for the connection and closed when the socket
    disconnects, so extraction is enqueued at session end rather than per
    reply. While a turn runs, thinking, tool calls, and permission requests
    are streamed to the dashboard; an approval reply resolves the prompt that
    the permission gate is waiting on.
    """

    session = authenticate_websocket(websocket)
    if session is None:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    from unboundcode.agent import AgentLoop
    from unboundcode.config import get_settings
    from unboundcode.web.middleware import _LIMITER

    service = get_settings().service
    agent = None
    # Set after a turn times out: the next message resumes this conversation.
    resume_id: str | None = None
    try:
        while True:
            data = await websocket.receive_text()
            if len(data.encode("utf-8")) > service.chat_max_request_bytes:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "PAYLOAD_TOO_LARGE",
                        "content": "Message is too large",
                    }
                )
                # The client already added a turn for this message; end it so
                # the composer does not stay disabled forever.
                await websocket.send_json({"type": "done"})
                continue
            message_data = json.loads(data)
            user_message = message_data.get("message", "")
            if not user_message:
                continue
            # New clients ask to stream and answer approvals. Older clients
            # receive an ASK they cannot answer; the gate denies it (N5).
            stream_events = bool(message_data.get("stream"))
            retry = _LIMITER.check(
                "chat",
                f"session:{session.session_id}",
                get_settings().service.chat_limit_per_minute,
            )
            if retry is not None:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "RATE_LIMITED",
                        "content": "Too many chat turns; retry shortly",
                        "retry_after": retry,
                    }
                )
                await websocket.send_json({"type": "done"})
                continue
            try:
                if agent is None:
                    provider = _provider_for(message_data)
                    agent = AgentLoop(
                        provider=provider,
                        interactive=False,
                        project_path=Path.cwd(),
                        conversation_id=resume_id or message_data.get("conversation_id"),
                        role_models=_role_models(),
                    )
                    # A websocket has no terminal prompt. Stream clients get
                    # approval cards; non-stream clients get a denial (N5).
                    agent.approval_timeout = max(
                        30.0, min(300.0, float(service.chat_timeout_seconds))
                    )
                    await websocket.send_json(
                        {
                            "type": "start",
                            "conversation_id": agent.conversation_id,
                        }
                    )
            except Exception as error:
                from unboundcode.memstore.secrets import redact

                await websocket.send_json(
                    {
                        "type": "error",
                        "content": "Provider error: " + redact(str(error)),
                    }
                )
                await websocket.send_json({"type": "done"})
                continue

            # The dashboard can switch provider or model between turns on the
            # same socket. Reuse the terminal's live-switch helpers so the pick
            # takes effect and the transcript survives.
            requested_provider = str(message_data.get("provider") or "").strip()
            requested_model = str(message_data.get("model") or "").strip()
            if agent is not None and (requested_provider or requested_model):
                try:
                    from unboundcode.session_models import (
                        apply_model,
                        current_choice,
                        switch_provider,
                    )

                    active_provider, active_model = current_choice(agent)
                    if requested_provider and requested_provider != active_provider:
                        switch_provider(agent, requested_provider)
                        active_provider, active_model = current_choice(agent)
                    if requested_model and requested_model != active_model:
                        apply_model(
                            agent,
                            requested_model,
                            provider=active_provider or requested_provider,
                        )
                except Exception as error:
                    from unboundcode.memstore.secrets import redact

                    await websocket.send_json(
                        {
                            "type": "error",
                            "content": "Provider error: " + redact(str(error)),
                        }
                    )
                    await websocket.send_json({"type": "done"})
                    continue

            # N5: never auto-approve just because the client skipped streaming.
            agent.approval_context.auto_approve_ask = False

            events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def on_event(event: dict[str, Any]) -> None:
                await events.put(event)

            # Only clients that opted into streaming receive events and
            # answer prompts; older clients get no auto-approval (N5).
            agent.set_event_handler(on_event if stream_events else None)
            sender = asyncio.create_task(_pump_events(websocket, events))
            run_task = asyncio.create_task(agent.run(user_message))
            receive_task = asyncio.create_task(websocket.receive_text())
            loop = asyncio.get_running_loop()
            deadline = loop.time() + service.chat_timeout_seconds
            timed_out = False
            cancelled = False
            try:
                while True:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        timed_out = True
                        break
                    done, _ = await asyncio.wait(
                        {run_task, receive_task},
                        timeout=remaining,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not done:
                        timed_out = True
                        break
                    if run_task in done:
                        break
                    try:
                        raw = receive_task.result()
                    except WebSocketDisconnect:
                        run_task.cancel()
                        await asyncio.gather(run_task, return_exceptions=True)
                        raise
                    receive_task = asyncio.create_task(websocket.receive_text())
                    try:
                        control = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if control.get("type") == "approval":
                        agent.resolve_approval(
                            str(control.get("id", "")),
                            bool(control.get("approved")),
                        )
                    elif control.get("type") == "cancel":
                        cancelled = True
                        agent.cancel_approvals()
                        run_task.cancel()
                        break

                if timed_out:
                    agent.cancel_approvals()
                    run_task.cancel()
                    await asyncio.gather(run_task, return_exceptions=True)
                    await events.put(
                        {
                            "type": "error",
                            "code": "GATEWAY_TIMEOUT",
                            "content": (
                                "This turn took too long and was stopped. Send your "
                                "next message to continue the same conversation."
                            ),
                        }
                    )
                    # A cancelled loop is not reused. The next message starts a
                    # new loop on the same conversation id.
                    resume_id = agent.conversation_id
                    agent.set_event_handler(None)
                    agent.close()
                    agent = None
                elif cancelled:
                    await asyncio.gather(run_task, return_exceptions=True)
                    # Keep the conversation valid for the next turn.
                    agent.repair_interrupted_turn()
                    await events.put(
                        {"type": "error", "content": "Turn cancelled."}
                    )
                else:
                    try:
                        response = run_task.result()
                        await events.put(
                            {
                                "type": "response",
                                "content": response,
                                "conversation_id": agent.conversation_id,
                            }
                        )
                    except Exception as error:
                        from unboundcode.memstore.secrets import redact

                        await events.put(
                            {"type": "error", "content": "LLM Error: " + redact(str(error))}
                        )
            finally:
                receive_task.cancel()
                await asyncio.gather(receive_task, return_exceptions=True)
                await events.put(None)
                await sender
                if agent is not None:
                    agent.set_event_handler(None)
            await websocket.send_json({"type": "done"})
    except WebSocketDisconnect:
        pass
    except Exception as error:
        try:
            from unboundcode.memstore.secrets import redact

            await websocket.send_json({"type": "error", "content": redact(str(error))})
        except Exception:
            pass
    finally:
        if agent is not None:
            agent.cancel_approvals()
            agent.close()


@router.post("/chat", response_model=ChatResponse)
async def chat_http(
    request: ChatMessage,
    session: Session = Depends(require_dashboard_session),
):
    """HTTP endpoint for single chat messages (non-streaming)."""

    del session
    from unboundcode.agent import AgentLoop

    agent = None
    try:
        provider = _provider_for(request.model_dump())
        agent = AgentLoop(
            provider=provider,
            interactive=False,
            project_path=Path.cwd(),
            conversation_id=request.conversation_id,
            role_models=_role_models(),
        )
        # N5: HTTP chat never auto-approves ASK decisions. With no prompt
        # available, the gate denies them instead of running unattended.
        agent.approval_context.auto_approve_ask = False
        response = await agent.run(request.message)
        return ChatResponse(
            response=response,
            success=True,
            conversation_id=agent.conversation_id,
        )
    except ValueError as error:
        if "invalid session id" in str(error).lower():
            raise HTTPException(
                status_code=400, detail="Invalid conversation id"
            ) from error
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(error))) from error
    except Exception as error:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(error))) from error
    finally:
        if agent is not None:
            agent.close()


@router.get("/conversations")
async def get_conversations(
    limit: int = 20,
    session: Session = Depends(require_dashboard_session),
):
    """List JSONL sessions; the v1 conversation SQLite store is gone."""

    del session

    from unboundcode.sessions.manager import SessionStore

    rows = [
        row
        for row in SessionStore().iter_session_meta(limit=max(1, min(limit, 100)))
        if row.get("agent_id") == "unboundcode"
    ]
    return {
        "conversations": [
            {
                "id": row["session_id"],
                "conversation_id": row["session_id"],
                "key": row["key"],
                "project_path": row.get("project_path", ""),
                "updated_at": row.get("updated_at"),
                "message_count": None,
            }
            for row in rows
        ]
    }


@router.get("/conversations/{conversation_id}/messages")
async def get_conversation_messages(
    conversation_id: str,
    session: Session = Depends(require_dashboard_session),
):
    """Load one session's messages from the JSONL store."""

    del session
    from unboundcode.sessions.manager import SessionStore

    try:
        session = SessionStore().load(conversation_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid conversation id")
    if session is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"messages": [message.to_dict() for message in session.messages]}

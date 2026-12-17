"""Messaging API: authenticated admin routes and signed ingress routes.

The webhook router is registered without a dashboard session dependency
because Telegram, Twilio, and generic senders cannot present one. Each route
verifies its signature *before* parsing the body, dedupes re-deliveries, then
acks and runs the adapter in a background task.
"""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
from typing import Any
from urllib.parse import parse_qsl

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from unboundcode.auth.session import Session
from unboundcode.web.auth import require_dashboard_session, require_system_config
from unboundcode.web.inbox import get_inbox
from unboundcode.web.ingress import (
    DEDUPE_CACHE,
    REPLAY_CACHE,
    replay_key,
    verify_generic,
    verify_telegram_secret,
    verify_twilio,
)

logger = logging.getLogger(__name__)

admin_router = APIRouter()
webhook_router = APIRouter()


# ── Request models ─────────────────────────────────────


class TelegramSetup(BaseModel):
    bot_token: str


class WhatsAppSetup(BaseModel):
    account_sid: str
    auth_token: str
    from_number: str = "whatsapp:+14155238886"


class WebhookSetup(BaseModel):
    webhook_url: str
    secret: str = ""


class TestMessage(BaseModel):
    platform: str  # telegram, whatsapp, webhook
    chat_id: str
    text: str


def _public_base_url() -> str:
    from unboundcode.config import get_settings

    return str(get_settings().service.public_base_url or "").strip().rstrip("/")


async def _process_async(
    messenger: Any,
    msg: Any,
    *,
    request_id: str,
    message_id: str,
) -> None:
    try:
        await messenger.process_and_reply(msg)
    except Exception:  # noqa: BLE001 - logged, never blindly retried
        logger.exception(
            "messaging delivery failed (request_id=%s message_id=%s)",
            request_id,
            message_id,
        )


def _twiml() -> Response:
    """An empty TwiML reply; the durable inbox owns delivery from here on."""

    return Response("<Response></Response>", media_type="application/xml")


async def _deliver_stored(
    messenger: Any,
    message_sid: str,
    platform: str,
    *,
    request_id: str,
) -> None:
    """Deliver one persisted row, then record the outcome for the next start."""

    from unboundcode.messaging import Platform

    try:
        adapter = messenger.adapters.get(Platform(platform))
    except ValueError:
        adapter = None
    if adapter is None:
        # Leave the row pending: a later start with the integration restored
        # can still deliver it.
        return

    inbox = get_inbox()
    if not inbox.claim(message_sid):
        return
    payload = inbox.payload(message_sid)
    if payload is None:
        inbox.mark_done(message_sid)
        return
    try:
        msg = await adapter.handle_webhook(payload)
        if msg is not None:
            await messenger.process_and_reply(msg)
    except Exception as error:  # noqa: BLE001 - recorded, replayed on restart
        inbox.mark_failed(message_sid, str(error))
        logger.exception(
            "messaging delivery failed (request_id=%s message_id=%s)",
            request_id,
            message_sid,
        )
        return
    inbox.mark_done(message_sid)


async def replay_pending_inbox(limit: int = 50) -> int:
    """Deliver rows left behind by a crash before this process started."""

    from unboundcode.messaging import get_messenger

    messenger = get_messenger()
    inbox = get_inbox()
    completed = 0
    for row in inbox.pending_rows(limit=limit):
        message_sid = str(row["message_sid"])
        await _deliver_stored(
            messenger,
            message_sid,
            str(row["platform"]),
            request_id="startup-replay",
        )
        current = inbox.get(message_sid)
        if current is not None and str(current["status"]) == "done":
            completed += 1
    return completed


def _too_many(retry: int) -> HTTPException:
    return HTTPException(
        status_code=429,
        detail={"error": "Too many messages", "code": "RATE_LIMITED"},
        headers={"Retry-After": str(retry)},
    )


def _request_id(request: Request) -> str:
    return str(getattr(request.state, "request_id", "") or "")


# ── Webhook ingress ────────────────────────────────────


@webhook_router.post("/messaging/telegram/webhook")
async def telegram_webhook(request: Request, background: BackgroundTasks):
    """Verify Telegram's secret token before parsing the update."""

    from unboundcode.messaging import Platform, get_messenger

    messenger = get_messenger()
    adapter = messenger.adapters.get(Platform.TELEGRAM)
    if not adapter:
        raise HTTPException(status_code=503, detail="Telegram not configured")
    # A configured webhook without a public URL is outside the supported
    # transport model; polling remains the only no-tunnel option.
    if not _public_base_url():
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Telegram webhooks require service.public_base_url",
                "code": "SERVICE_UNAVAILABLE",
            },
        )

    fresh = messenger.webhook_credentials(Platform.TELEGRAM)
    secret = fresh.get("webhook_secret") or str(
        getattr(adapter, "webhook_secret", "") or ""
    )
    if not verify_telegram_secret(request.headers, secret):
        raise HTTPException(
            status_code=401,
            detail={"error": "Invalid Telegram secret token", "code": "UNAUTHORIZED"},
        )

    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid update")

    update_id = str(payload.get("update_id") or "")
    key = f"telegram:{update_id}" if update_id else (
        "telegram:" + hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
    )
    outcome = messenger.dedupe.add(key)
    if outcome == "duplicate":
        return {"ok": True}
    if outcome == "full":
        raise _too_many(30)

    callback = payload.get("callback_query")
    if isinstance(callback, dict):
        # set_webhook() advertises callback_query, so webhook mode must handle
        # button presses the same way the poller does.
        handler = getattr(adapter, "_handle_callback", None)
        if handler is not None:
            background.add_task(handler, callback, messenger)
        return {"ok": True}

    try:
        msg = await adapter.handle_webhook(payload)
    except Exception:
        # A parse failure must not consume the update: the provider's retry
        # has to be able to process the same update again.
        messenger.dedupe.discard(key)
        raise
    if msg is None:
        return {"ok": True}

    background.add_task(
        _process_async,
        messenger,
        msg,
        request_id=_request_id(request),
        message_id=str(msg.message_id or update_id),
    )
    return {"ok": True}


@webhook_router.post("/messaging/whatsapp/webhook")
async def whatsapp_webhook(request: Request, background: BackgroundTasks):
    """Verify Twilio's signature over the public URL and form body."""

    from unboundcode.messaging import Platform, get_messenger

    messenger = get_messenger()
    adapter = messenger.adapters.get(Platform.WHATSAPP)
    if not adapter or not hasattr(adapter, "validate_signature"):
        raise HTTPException(status_code=503, detail="Twilio WhatsApp not configured")

    public_url = _public_base_url()
    if not public_url:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Twilio webhooks require service.public_base_url",
                "code": "SERVICE_UNAVAILABLE",
            },
        )

    # Twilio posts application/x-www-form-urlencoded. Parse the decoded form
    # pairs directly so this route does not require python-multipart; the
    # signature never includes URL query parameters.
    raw_form = (await request.body()).decode("utf-8", "replace")
    params = {str(key): str(value) for key, value in parse_qsl(raw_form, keep_blank_values=True)}
    fresh = messenger.webhook_credentials(Platform.WHATSAPP)
    signature = request.headers.get("X-Twilio-Signature", "")
    url = f"{public_url}/api/messaging/whatsapp/webhook"
    if not verify_twilio(
        url=url,
        params=params,
        signature=signature,
        auth_token=fresh.get("auth_token")
        or str(getattr(adapter, "auth_token", "") or ""),
        account_sid=params.get("AccountSid", ""),
        expected_account_sid=fresh.get("account_sid")
        or str(getattr(adapter, "account_sid", "") or ""),
    ):
        raise HTTPException(
            status_code=403,
            detail={"error": "Invalid Twilio signature", "code": "FORBIDDEN"},
        )

    message_sid = str(
        params.get("MessageSid")
        or params.get("SmsMessageSid")
        or hashlib.sha256(raw_form.encode("utf-8")).hexdigest()
    )
    # Persist before acknowledging: Twilio never re-sends a message it has
    # already been told was accepted. Delivery runs after this response, and a
    # crash leaves the row for the next start to replay.
    inserted, status = get_inbox().record(
        message_sid, platform=Platform.WHATSAPP.value, payload=params
    )
    if not inserted and status == "failed":
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Stored message could not be delivered",
                "code": "DELIVERY_FAILED",
            },
        )
    if inserted or status == "pending":
        # A pending duplicate means the first attempt never started; claiming
        # the row makes exactly one of the two attempts do the work.
        background.add_task(
            _deliver_stored,
            messenger,
            message_sid,
            Platform.WHATSAPP.value,
            request_id=_request_id(request),
        )
    return _twiml()


@webhook_router.post("/messaging/webhook/incoming")
async def generic_webhook(request: Request, background: BackgroundTasks):
    """Verify ``t=...,v1=...`` over the raw body before JSON decode."""

    from unboundcode.messaging import Platform, get_messenger

    messenger = get_messenger()
    adapter = messenger.adapters.get(Platform.WEBHOOK)
    if not adapter:
        raise HTTPException(status_code=503, detail="Webhook not configured")

    raw = await request.body()
    secret = messenger.webhook_credentials(Platform.WEBHOOK).get("secret") or str(
        getattr(adapter, "secret", "") or ""
    )
    ok, code = verify_generic(request.headers, raw, secret)
    if not ok:
        raise HTTPException(
            status_code=401,
            detail={"error": "Invalid webhook signature", "code": "UNAUTHORIZED"},
        )

    header = request.headers.get("X-UnboundCode-Signature", "")
    parts = dict(
        part.strip().split("=", 1)
        for part in header.split(",")
        if "=" in part
    )
    replay = replay_key("webhook", header, parts.get("t", ""))
    outcome = REPLAY_CACHE.add(replay)
    if outcome == "duplicate":
        return {"ok": True}
    if outcome == "full":
        raise _too_many(30)

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=400, detail="Invalid JSON") from error
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Invalid payload")

    message_id = str(
        payload.get("message_id")
        or payload.get("id")
        or hashlib.sha256(raw).hexdigest()
    )
    dedupe_key = f"webhook:{message_id}"
    outcome = DEDUPE_CACHE.add(dedupe_key)
    if outcome == "duplicate":
        return {"ok": True}
    if outcome == "full":
        REPLAY_CACHE.discard(replay)
        raise _too_many(30)

    try:
        msg = await adapter.handle_webhook(payload)
    except Exception:
        # Release both keys so the provider's retry is not mistaken for a
        # replay of the body that failed to parse.
        DEDUPE_CACHE.discard(dedupe_key)
        REPLAY_CACHE.discard(replay)
        raise
    if msg is None:
        return {"ok": True}

    background.add_task(
        _process_async,
        messenger,
        msg,
        request_id=_request_id(request),
        message_id=message_id,
    )
    return {"ok": True}


# ── Admin setup / status ───────────────────────────────


@admin_router.post("/messaging/telegram/setup")
async def setup_telegram(
    req: TelegramSetup,
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Configure Telegram; webhooks only when a public base URL exists."""
    require_system_config(session, request)

    from unboundcode.messaging import Platform, TelegramAdapter, get_messenger

    # Validate before persisting the token; a rejected token should not
    # replace a working configuration.
    probe = TelegramAdapter(req.bot_token.strip())
    try:
        bot_info = await probe.get_me()
    finally:
        await probe.close()
    if not bot_info:
        return {
            "ok": False,
            "error": "Invalid bot token — could not reach Telegram API",
        }

    messenger = get_messenger()
    messenger.configure_telegram(req.bot_token.strip())
    adapter = messenger.adapters.get(Platform.TELEGRAM)
    if not isinstance(adapter, TelegramAdapter):
        raise HTTPException(status_code=500, detail="Could not configure Telegram")

    public_url = _public_base_url()
    webhook_url = None
    webhook_set = False
    if public_url:
        webhook_url = f"{public_url}/api/messaging/telegram/webhook"
        webhook_set = await adapter.set_webhook(
            webhook_url, secret_token=adapter.webhook_secret
        )
        if not webhook_set:
            # A stale webhook and getUpdates are mutually exclusive; fall back
            # cleanly to the local poller if registration failed.
            await adapter.delete_webhook()
        transport = "webhook" if webhook_set else "polling"
    else:
        # A configured webhook and getUpdates are mutually exclusive; polling
        # is the local default and needs no public URL.
        await adapter.delete_webhook()
        transport = "polling"

    # Persist the selected transport so a daemon restart does not start
    # polling against an active webhook (Telegram returns 409 for that).
    messenger.set_transport(Platform.TELEGRAM, transport)

    return {
        "ok": True,
        "bot": {
            "username": bot_info.get("username", "unknown"),
            "name": bot_info.get("first_name", "unknown"),
        },
        "webhook_set": webhook_set,
        "webhook_url": webhook_url,
        "transport": transport,
        "note": (
            "Webhook registered."
            if webhook_set
            else "Polling enabled. Set service.public_base_url for webhooks."
        ),
    }


@admin_router.post("/messaging/whatsapp/setup")
async def setup_whatsapp(
    req: WhatsAppSetup,
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Twilio has no polling API, so a public base URL is required."""
    require_system_config(session, request)

    from unboundcode.messaging import Platform, WhatsAppAdapter, get_messenger

    public_url = _public_base_url()
    if not public_url:
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "Twilio WhatsApp requires service.public_base_url (an HTTPS "
                    "tunnel forwarding only /api/messaging/whatsapp/webhook)"
                ),
                "code": "INVALID_REQUEST",
            },
        )

    probe = WhatsAppAdapter(
        account_sid=req.account_sid,
        auth_token=req.auth_token,
        from_number=req.from_number,
    )
    try:
        account = await probe.get_account()
    finally:
        await probe.close()
    if not account:
        return {
            "ok": False,
            "error": "Invalid Twilio credentials — could not reach Twilio API",
        }

    messenger = get_messenger()
    messenger.configure_whatsapp(
        account_sid=probe.account_sid,
        auth_token=probe.auth_token,
        from_number=probe.from_number,
    )
    messenger.set_transport(Platform.WHATSAPP, "webhook")
    return {
        "ok": True,
        "from_number": probe.from_number,
        "transport": "webhook",
        "webhook_url": f"{public_url}/api/messaging/whatsapp/webhook",
    }


@admin_router.post("/messaging/webhook/setup")
async def setup_webhook(
    req: WebhookSetup,
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Configure the generic webhook; a signing secret is required."""
    require_system_config(session, request)

    from unboundcode.messaging import Platform, get_messenger, is_valid_webhook_url

    webhook_url = req.webhook_url.strip()
    if not is_valid_webhook_url(webhook_url):
        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "Webhook URL must be an absolute http:// or https:// URL"
                ),
                "code": "INVALID_REQUEST",
            },
        )
    generated_secret = not (req.secret or "").strip()
    secret = (req.secret or "").strip() or secrets.token_urlsafe(32)
    messenger = get_messenger()
    messenger.configure_webhook(webhook_url=webhook_url, secret=secret)
    messenger.set_transport(Platform.WEBHOOK, "webhook")
    return {
        "ok": True,
        "webhook_url": webhook_url,
        "secret": secret if generated_secret else None,
        "note": (
            "Send X-UnboundCode-Signature: t=<unix>,v1=<hex HMAC-SHA256(secret, "
            "t + '.' + raw_body)> to /api/messaging/webhook/incoming"
        ),
    }


@admin_router.get("/messaging/status")
async def messaging_status():
    """Sanitized status: no bot token, auth token, or webhook secret."""

    from unboundcode.messaging import get_messenger

    return get_messenger().get_status()


@admin_router.post("/messaging/test")
async def test_message(req: TestMessage):
    """Send a test message to verify the integration works."""

    from unboundcode.messaging import Platform, get_messenger

    messenger = get_messenger()

    try:
        platform = Platform(req.platform)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid platform: {req.platform}. Use: telegram, whatsapp, webhook",
        ) from error

    adapter = messenger.adapters.get(platform)
    if not adapter or not adapter.is_configured():
        raise HTTPException(
            status_code=400,
            detail=f"{req.platform} is not configured. Set it up first.",
        )

    # N58: use the Messenger choke point so the test message is secret-redacted
    # and has the same send policy as every other outbound message.
    success = await messenger.send(req.text, platform, req.chat_id)
    return {"ok": success, "platform": req.platform, "chat_id": req.chat_id}


@admin_router.delete("/messaging/{platform_name}")
async def remove_integration(
    platform_name: str,
    request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Remove a messaging integration."""
    require_system_config(session, request)

    from unboundcode.messaging import Platform, get_messenger

    messenger = get_messenger()
    try:
        platform = Platform(platform_name)
    except ValueError as error:
        raise HTTPException(
            status_code=400, detail=f"Invalid platform: {platform_name}"
        ) from error

    adapter = messenger.remove_platform(platform)
    if adapter is not None:
        if hasattr(adapter, "close"):
            await adapter.close()
        return {"ok": True, "removed": platform_name}

    return {"ok": False, "error": f"{platform_name} was not configured"}

"""Messaging integrations for UnboundCode.

Lets users interact with UnboundCode via Telegram and WhatsApp.
Messages come in -> get processed as tasks -> responses go back.
Task completions from the daemon also get forwarded.

Supports:
- Telegram Bot API (free, self-hosted, long-polling)
- WhatsApp via Twilio (paid API) or Green API (free, QR scan)
- Generic webhook (for Slack, Discord, etc.)

Dead-easy setup:
    unboundcode messaging setup telegram    # paste bot token, done
    unboundcode messaging setup whatsapp    # paste Green API creds, done

Usage:
    from unboundcode.messaging import get_messenger, TelegramAdapter
    messenger = get_messenger()
    await messenger.send("Task completed!", channel="telegram")
"""

import asyncio
import hashlib
import hmac
import json
import logging
import os
import secrets
import re
import socket
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable

import httpx

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.reasoning import (
    effort_choices,
    effort_label,
    effort_levels,
    normalize_effort,
    supports_effort_level,
)

logger = logging.getLogger(__name__)

PAIR_TTL_SECONDS = 10 * 60
DEDUPE_TTL_SECONDS = 10 * 60
DEDUPE_MAX_ENTRIES = 10_000
PAIR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


class ChatMessageRate:
    """Counts model-bound messages per chat in a sliding one-minute window.

    Only accepted messages are counted, so a refused message does not push
    back the time the chat must wait. Counts live in memory and reset on restart.
    """

    def __init__(self, limit: int, window_seconds: float = 60.0) -> None:
        self.limit = max(1, int(limit))
        self.window = float(window_seconds)
        self._stamps: dict[str, list[float]] = {}

    def peek(self, key: str, now: float | None = None) -> float | None:
        """Seconds to wait if one more message would go over the limit, else None.

        Counts nothing, so a message refused by one limit is not counted by another.
        """

        current = time.time() if now is None else now
        recent = self._recent(key, current)
        if len(recent) >= self.limit:
            return max(1.0, self.window - (current - recent[0]))
        return None

    def record(self, key: str, now: float | None = None) -> None:
        """Count one accepted message."""

        current = time.time() if now is None else now
        recent = self._recent(key, current)
        recent.append(current)

    def _recent(self, key: str, current: float) -> list[float]:
        recent = [stamp for stamp in self._stamps.get(key, []) if current - stamp < self.window]
        self._stamps[key] = recent
        return recent


class BoundedMessageCache:
    """Bounded ten-minute dedupe cache used by polling and webhook ingress."""

    def __init__(
        self,
        *,
        max_entries: int = DEDUPE_MAX_ENTRIES,
        ttl: float = DEDUPE_TTL_SECONDS,
    ) -> None:
        self.max_entries = max_entries
        self.ttl = ttl
        self._entries: dict[str, float] = {}

    def add(self, key: str) -> str:
        now = time.time()
        for stale in [k for k, expiry in self._entries.items() if expiry <= now]:
            self._entries.pop(stale, None)
        if key in self._entries:
            return "duplicate"
        if len(self._entries) >= self.max_entries:
            return "full"
        self._entries[key] = now + self.ttl
        return "new"

    def discard(self, key: str) -> None:
        """Forget an entry that was recorded but never accepted for work."""

        self._entries.pop(key, None)

    def clear(self) -> None:
        self._entries.clear()


def _pair_path() -> Path:
    return Path.home() / ".unboundcode" / "messaging_pair.json"


def _watermark_path() -> Path:
    return Path.home() / ".unboundcode" / "messaging_watermarks.json"


def load_poll_watermark(platform: "Platform") -> int:
    """Persisted poll offset for one platform (0 = none recorded yet).

    Telegram redelivers unacknowledged updates for 24h and Green API
    redelivers undeleted notifications, so a poller that always starts at 0
    replays the whole backlog after every restart (audit finding 4).
    """

    try:
        data = json.loads(_watermark_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict):
        return 0
    try:
        return max(0, int(data.get(platform.value) or 0))
    except (TypeError, ValueError):
        return 0


def save_poll_watermark(platform: "Platform", offset: int) -> None:
    """Advance one platform's persisted poll offset (best effort)."""

    path = _watermark_path()
    try:
        data: dict[str, Any] = {}
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except (OSError, ValueError):
            pass
        current = 0
        try:
            current = max(0, int(data.get(platform.value) or 0))
        except (TypeError, ValueError):
            pass
        if int(offset) <= current:
            return
        data[platform.value] = int(offset)
        path.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(path.parent)
        # R3: per-pid temp name so two pollers cannot clobber each other's
        # temp file mid-write (the read-modify-write itself is unlocked, but
        # a lost update only costs a replay; a torn file would lose both).
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        restrict_to_owner(temporary)
        os.replace(temporary, path)
    except OSError:
        # A lost watermark only costs a replay next restart; never crash poll.
        pass


def create_pair_code(ttl: int = PAIR_TTL_SECONDS) -> str:
    """Create one single-use pairing code and persist only its hash."""

    code = "".join(secrets.choice(PAIR_ALPHABET) for _ in range(8))
    path = _pair_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(
            {
                "digest": hashlib.sha256(code.encode()).hexdigest(),
                "expires_at": time.time() + max(30, ttl),
            }
        ),
        encoding="utf-8",
    )
    restrict_to_owner(temporary)
    os.replace(temporary, path)
    return code


def consume_pair_code(code: str) -> bool:
    """Validate and delete a pairing code. Expired or wrong codes fail."""

    path = _pair_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    try:
        expires = float(data.get("expires_at", 0))
    except (TypeError, ValueError):
        expires = 0
    provided = hashlib.sha256(code.strip().upper().encode()).hexdigest()
    expected = str(data.get("digest") or "")
    valid = bool(expected) and hmac.compare_digest(provided, expected)
    if not valid or expires < time.time():
        return False
    try:
        path.unlink()
    except OSError:
        pass
    return True


def available_chat_providers() -> list[str]:
    """Providers a default chat may use, i.e. those with a usable key.

    Ollama needs no key, so a configured entry is enough. The order follows
    ``PROVIDERS`` and is stable for the numbered /model choice.
    """

    from unboundcode.config import get_settings
    from unboundcode.onboarding import load_credential, provider_names

    settings = get_settings()
    names: list[str] = []
    for name in provider_names():
        configured = settings.providers.get(name)
        if configured is not None and configured.api_key:
            names.append(name)
        elif load_credential(name):
            names.append(name)
        elif name == "ollama" and configured is not None:
            names.append(name)
    return names


def chat_models_for(provider: str) -> list[str]:
    """The models offered for a provider, including configured custom ones."""

    from unboundcode.onboarding import get_models_for_provider

    try:
        return list(get_models_for_provider(provider))
    except Exception:  # noqa: BLE001 - /model must still answer
        return []


def available_chat_models() -> list[tuple[str, str]]:
    """Usable (provider, model) pairs for default chats, one per name.

    Providers are scanned in stable order. If two providers offer the same
    model name, the first one wins so the numbered list can show names only
    without the same entry appearing twice.
    """

    models: list[tuple[str, str]] = []
    seen: set[str] = set()
    for provider in available_chat_providers():
        for name in chat_models_for(provider):
            model = name.strip()
            if not model or model in seen:
                continue
            seen.add(model)
            models.append((provider, model))
    return models


def chat_model_choice(settings: Any | None = None) -> tuple[str, str]:
    """The provider and model a default (non-attached) chat will use."""

    from unboundcode.config import get_settings

    current = settings if settings is not None else get_settings()
    provider = (current.messaging.chat_provider or "").strip() or current.default_provider
    configured = current.providers.get(provider)
    model = (current.messaging.chat_model or "").strip()
    if not model and configured is not None:
        model = (configured.model or "").strip()
    if not model:
        from unboundcode.onboarding import provider_info

        model = str(provider_info(provider).get("default_model") or "")
    return provider, model


def _write_chat_model_setting(provider: str, model: str, effort: str = "") -> None:
    """Save or clear the chat model and effort in YAML, keeping other keys."""

    from unboundcode.onboarding import load_config, save_config

    data = load_config()
    section = data.get("messaging")
    if not isinstance(section, dict):
        section = {}
    if provider and model:
        section["chat_provider"] = provider
        section["chat_model"] = model
    else:
        section.pop("chat_provider", None)
        section.pop("chat_model", None)
    if effort:
        section["chat_effort"] = effort
    else:
        section.pop("chat_effort", None)
    if section:
        data["messaging"] = section
    else:
        data.pop("messaging", None)
    save_config(data)


def set_chat_model_choice(provider: str, model: str) -> None:
    """Persist a chat model choice and apply it without a restart.

    Switching to a different model clears the effort: the new model may not
    accept the old level. Re-selecting the same model keeps it.
    """

    from unboundcode.config import get_settings

    settings = get_settings()
    changed = (settings.messaging.chat_provider, settings.messaging.chat_model) != (
        provider,
        model,
    )
    effort = (
        ""
        if changed
        else (normalize_effort(settings.messaging.chat_effort) or "")
    )
    # Write first: a failed save leaves the running choice unchanged.
    _write_chat_model_setting(provider, model, effort)
    settings = get_settings()
    settings.messaging.chat_provider = provider
    settings.messaging.chat_model = model
    settings.messaging.chat_effort = effort


def clear_chat_model_choice() -> None:
    """Return default chats to the configured default provider and model."""

    from unboundcode.config import get_settings

    _write_chat_model_setting("", "", "")
    settings = get_settings()
    settings.messaging.chat_provider = ""
    settings.messaging.chat_model = ""
    settings.messaging.chat_effort = ""


def chat_effort_choice(settings: Any | None = None) -> str:
    """The reasoning effort a default (non-attached) chat will use."""

    from unboundcode.config import get_settings

    current = settings if settings is not None else get_settings()
    effort = normalize_effort(current.messaging.chat_effort) or ""
    if not effort:
        return ""
    provider, model = chat_model_choice(current)
    return effort if supports_effort_level(model, provider, effort) else ""


def set_chat_effort(effort: str) -> None:
    """Persist the chat reasoning effort and apply it without a restart."""

    from unboundcode.config import get_settings

    normalized = normalize_effort(effort)
    if normalized is None:
        raise ValueError(f"Unknown reasoning effort: {effort!r}")
    settings = get_settings()
    if normalized:
        provider, model = chat_model_choice(settings)
        if not supports_effort_level(model, provider, normalized):
            available = effort_levels(model, provider)
            shown = ", ".join(available) if available else "none"
            raise ValueError(
                f"Effort {normalized!r} is not available for {model}; "
                f"available: {shown}"
            )
    # Write first: a failed save leaves the running choice unchanged.
    _write_chat_model_setting(
        (settings.messaging.chat_provider or "").strip(),
        (settings.messaging.chat_model or "").strip(),
        normalized,
    )
    settings = get_settings()
    settings.messaging.chat_effort = normalized


# ── Data Types ──────────────────────────────────────────

class Platform(str, Enum):
    TELEGRAM = "telegram"
    WHATSAPP = "whatsapp"
    WEBHOOK = "webhook"


@dataclass
class IncomingMessage:
    """A message received from any platform."""
    platform: Platform
    chat_id: str           # platform-specific chat/conversation ID
    sender_id: str         # who sent it
    sender_name: str       # display name
    text: str              # the actual message
    timestamp: float = field(default_factory=time.time)
    raw: dict = field(default_factory=dict)  # original payload
    reply_to: str | None = None  # message ID being replied to
    message_id: str | None = None
    chat_type: str = ""    # Telegram: private, group, supergroup, channel


@dataclass
class OutgoingMessage:
    """A message to send to a platform."""
    platform: Platform
    chat_id: str
    text: str
    parse_mode: str | None = "Markdown"  # Markdown, HTML, or None
    reply_to_message_id: str | None = None


# ── Adapter Base ────────────────────────────────────────

MessageHandler = Callable[[IncomingMessage], Awaitable[str | None]]


class MessagingAdapter(ABC):
    """Base class for messaging platform adapters."""

    platform: Platform

    @abstractmethod
    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a message. Returns True on success."""
        ...

    @abstractmethod
    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse an incoming webhook payload into an IncomingMessage."""
        ...

    @abstractmethod
    def is_configured(self) -> bool:
        """Check if this adapter has the required credentials."""
        ...

    @abstractmethod
    def get_setup_instructions(self) -> str:
        """Return human-readable setup instructions."""
        ...


# ── Telegram Adapter ───────────────────────────────────

class TelegramAdapter(MessagingAdapter):
    """Telegram Bot API adapter.

    Setup:
    1. Message @ BotFather on Telegram -> /newbot
    2. Copy the bot token
    3. Run: unboundcode messaging setup telegram - -token YOUR_BOT_TOKEN
    4. Start the bot: it will set up a webhook automatically

    Or set env var: UNBOUNDCODE_TELEGRAM_BOT_TOKEN
    """

    platform = Platform.TELEGRAM
    API_BASE = "https://api.telegram.org/bot{token}"

    def __init__(self, bot_token: str | None = None, webhook_secret: str = ""):
        self.bot_token = bot_token or os.environ.get(
            "UNBOUNDCODE_TELEGRAM_BOT_TOKEN", "")
        self.webhook_secret = webhook_secret
        self._allowed_chat_ids: set[str] = set()
        self._http: httpx.AsyncClient | None = None
        self._last_error = ""
        # Polling dedupe lives on the adapter that polls (audit finding 1):
        # start_polling referenced self.dedupe, which only Messenger had, so
        # the first real update crashed the loop forever.
        self.dedupe = BoundedMessageCache()

    @property
    def api_url(self) -> str:
        return self.API_BASE.format(token=self.bot_token)

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return bool(self.bot_token)

    def get_setup_instructions(self) -> str:
        return """Telegram Bot Setup:
1. Open Telegram and search for @ BotFather
2. Send / newbot and follow the prompts
3. Copy the bot token(looks like 123456: ABC-DEF...)
4. Run: unboundcode messaging setup telegram
5. Paste the token when prompted

The bot will automatically:
- Accept / start to register your chat
- Accept / task < description > to submit tasks
- Accept / status to check daemon status
- Send you notifications when tasks complete"""

    def _safe_error(self, error: Any) -> str:
        """Never echo the bot token embedded in a Telegram API URL."""

        text = str(error)
        if self.bot_token:
            text = text.replace(self.bot_token, "<redacted>")
        return text

    async def _api_call(self, method: str, data: dict | None = None) -> dict:
        """Make a Telegram Bot API call."""
        client = await self._client()
        url = f"{self.api_url}/{method}"
        try:
            if data:
                resp = await client.post(url, json=data)
            else:
                resp = await client.get(url)
            resp.raise_for_status()
            result = resp.json()
            if not result.get("ok"):
                logger.error(f"Telegram API error: {self._safe_error(result)}")
            return result
        except Exception as e:
            safe = self._safe_error(e)
            logger.error(f"Telegram API call failed ({method}): {safe}")
            return {"ok": False, "error": safe}

    async def set_webhook(
        self, webhook_url: str, secret_token: str | None = None
    ) -> bool:
        """Register webhook URL, including the per-bot secret token."""
        payload: dict[str, Any] = {
            "url": webhook_url,
            "allowed_updates": ["message", "callback_query"],
            "drop_pending_updates": True,
        }
        secret = secret_token if secret_token is not None else self.webhook_secret
        if secret:
            payload["secret_token"] = secret
        result = await self._api_call("setWebhook", payload)
        return result.get("ok", False)

    async def delete_webhook(self) -> bool:
        """Remove webhook(for switching to polling)."""
        result = await self._api_call("deleteWebhook")
        return result.get("ok", False)

    async def get_me(self) -> dict:
        """Get bot info to verify token."""
        result = await self._api_call("getMe")
        return result.get("result", {})

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a message to a Telegram chat."""
        data: dict[str, Any] = {
            "chat_id": msg.chat_id,
            "text": msg.text,
        }
        if msg.parse_mode:
            data["parse_mode"] = msg.parse_mode
        if msg.reply_to_message_id:
            data["reply_to_message_id"] = msg.reply_to_message_id

        # Telegram has a 4096 char limit — split long messages
        if len(msg.text) > 4000:
            chunks = _split_message(msg.text, 4000)
            for chunk in chunks:
                data["text"] = chunk
                result = await self._api_call("sendMessage", data)
                if not result.get("ok"):
                    # Retry without parse_mode (bad Markdown is common)
                    if "parse_mode" in data:
                        plain = dict(data)
                        del plain["parse_mode"]
                        plain["text"] = chunk
                        result = await self._api_call("sendMessage", plain)
                    if not result.get("ok"):
                        return False
            return True

        result = await self._api_call("sendMessage", data)
        if not result.get("ok") and "parse_mode" in data:
            # Retry without parse_mode — bad Markdown causes 400
            plain = {k: v for k, v in data.items() if k != "parse_mode"}
            result = await self._api_call("sendMessage", plain)
        return result.get("ok", False)

    async def send_with_buttons(
        self, chat_id: str, text: str, buttons: list[list[dict[str, str]]],
        parse_mode: str = "Markdown",
    ) -> bool:
        """Send a message with inline keyboard buttons.

        Args:
            buttons: List of rows, each row is a list of {"text": ..., "callback_data": ...}
        """
        data: dict[str, Any] = {
            "chat_id": chat_id,
            "text": text,
            "reply_markup": {"inline_keyboard": buttons},
        }
        if parse_mode:
            data["parse_mode"] = parse_mode
        result = await self._api_call("sendMessage", data)
        return result.get("ok", False)

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse a Telegram webhook update."""
        message = payload.get("message")
        if not message:
            return None

        text = message.get("text", "")
        if not text:
            return None

        chat = message.get("chat", {})
        sender = message.get("from", {})

        return IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id=str(chat.get("id", "")),
            sender_id=str(sender.get("id", "")),
            sender_name=sender.get("first_name", "") +
            " " + sender.get("last_name", ""),
            text=text,
            timestamp=message.get("date", time.time()),
            raw=payload,
            message_id=str(message.get("message_id", "")),
            chat_type=str(chat.get("type", "") or ""),
        )

    # ── Long-Polling Mode ──────────────────────────

    async def get_updates(self, offset: int = 0, timeout: int = 30) -> list[dict]:
        """Fetch new updates via long-polling(no webhook needed).

        Args:
            offset: ID of the first update to return (use last update_id + 1)
            timeout: Long-poll timeout in seconds(Telegram holds connection open)

        Returns:
            List of update dicts from the Telegram API.
        """
        params: dict[str, Any] = {
            "timeout": timeout,
            "allowed_updates": ["message", "callback_query"],
        }
        if offset:
            params["offset"] = offset

        # Use a longer HTTP timeout than the long-poll timeout
        client = await self._client()
        try:
            resp = await client.get(
                f"{self.api_url}/getUpdates",
                params=params,
                timeout=timeout + 10,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("ok"):
                return data.get("result", [])
            logger.error(f"getUpdates error: {self._safe_error(data)}")
            return []
        except httpx.ReadTimeout:
            # Normal — long-poll expired with no updates
            return []
        except Exception as e:
            logger.error(f"getUpdates failed: {self._safe_error(e)}")
            return []

    async def start_polling(
        self,
        messenger: Any,
        interval: float = 1.0,
        shutdown_event: asyncio.Event | None = None,
    ) -> None:
        """Run continuous long-polling loop.

        This is the easiest way to receive messages — no public URL needed.
        Just start polling, open Telegram, message your bot.

        Args:
            messenger: Messenger instance(calls messenger.process_and_reply)
            interval: Seconds between polls when no updates(backoff)
            shutdown_event: Optional event to stop polling gracefully
        """
        _stop = shutdown_event or asyncio.Event()

        # Plan D1: only one process may poll this bot token at a time.
        # R4: identify as the daemon so refusal messages name the real holder.
        from unboundcode.messaging_attach import acquire_polling_lock

        lock = acquire_polling_lock(self.platform, owner="daemon")
        if lock is None:
            return

        # Must delete any active webhook — Telegram won't return updates
        # via getUpdates while a webhook is set
        try:
            await self.delete_webhook()
            bot_info = await self.get_me()
        except BaseException:
            # A failed startup must not strand the per-platform lock.
            lock.release()
            raise
        bot_name = bot_info.get("username", "unknown")
        logger.info(f"Telegram polling started for @{bot_name}")

        # Also accept callback_query updates (button presses)
        # added to allowed_updates in get_updates below

        # Resume from the persisted watermark (audit finding 4) so a restart
        # does not replay up to 24h of already-acknowledged updates. On the
        # first ever run there is no watermark: drain the backlog once
        # instead of processing messages sent before the bot was watched.
        offset = load_poll_watermark(self.platform)
        if not offset:
            try:
                for _ in range(20):
                    backlog = await self.get_updates(offset=0, timeout=0)
                    if not backlog:
                        break
                    offset = max(
                        int(u.get("update_id") or 0) for u in backlog
                    ) + 1
                if offset:
                    save_poll_watermark(self.platform, offset)
            except Exception:  # noqa: BLE001 - a failed drain must not block polling
                logger.warning("telegram backlog drain failed; polling from 0")
                offset = 0
        consecutive_errors = 0
        max_backoff = 30
        _pending_tasks: set[asyncio.Task] = set()

        while not _stop.is_set():
            try:
                updates = await self.get_updates(offset=offset, timeout=25)
                consecutive_errors = 0  # Reset on success

                for update in updates:
                    update_id = update.get("update_id", 0)
                    outcome = self.dedupe.add(f"telegram:{update_id}")
                    if outcome == "full":
                        # Do not advance the offset: Telegram must re-deliver
                        # once the cache has room instead of losing the update.
                        self._last_error = "telegram dedupe cache is full"
                        await asyncio.sleep(1.0)
                        break
                    if outcome == "duplicate":
                        offset = update_id + 1
                        continue

                    # Handle callback queries (inline button presses)
                    callback = update.get("callback_query")
                    if callback:
                        task = asyncio.create_task(
                            self._handle_callback(callback, messenger)
                        )
                        _pending_tasks.add(task)
                        task.add_done_callback(_pending_tasks.discard)
                        offset = update_id + 1
                        continue

                    try:
                        msg = await self.handle_webhook(update)
                    except Exception:
                        # Do not let the pre-recorded dedupe entry turn a
                        # parse failure into a permanently lost update.
                        self.dedupe.discard(f"telegram:{update_id}")
                        raise
                    if msg:
                        logger.info(
                            "[Telegram] message from %s",
                            msg.sender_name or msg.sender_id or "unknown",
                        )
                        # Process concurrently — don't block polling
                        # while the LLM is thinking
                        task = asyncio.create_task(
                            self._safe_process(messenger, msg)
                        )
                        _pending_tasks.add(task)
                        task.add_done_callback(_pending_tasks.discard)
                    # Acknowledge only after the update is recorded and the
                    # tracked task exists. A crash here re-delivers instead of
                    # losing the message; dedupe absorbs the re-delivery.
                    offset = update_id + 1

                # Persist the watermark after each batch so a restart resumes
                # here instead of replaying acknowledged updates (finding 4).
                save_poll_watermark(self.platform, offset)

                # Small sleep between polls to avoid hammering
                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                logger.info("Telegram polling cancelled")
                break
            except Exception as e:
                consecutive_errors += 1
                safe = self._safe_error(e)
                self._last_error = f"telegram polling: {safe}"
                backoff = min(2 ** consecutive_errors, max_backoff)
                logger.error(
                    f"Polling error (retry in {backoff}s): {safe}"
                )
                await asyncio.sleep(backoff)

        # Wait for any in-flight message processing to finish (R6: bounded,
        # so a stuck LLM reply cannot block lock release forever).
        try:
            if _pending_tasks:
                logger.info(
                    f"Waiting for {len(_pending_tasks)} pending messages...")
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*_pending_tasks, return_exceptions=True),
                        timeout=30,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "telegram drain timed out; cancelling %d tasks",
                        len(_pending_tasks),
                    )
                    for task in list(_pending_tasks):
                        task.cancel()
                    await asyncio.gather(*_pending_tasks, return_exceptions=True)
        finally:
            lock.release()
        logger.info("Telegram polling stopped")

    @staticmethod
    async def _safe_process(messenger: Any, msg: Any) -> None:
        """Process a message safely, catching all errors."""
        try:
            await messenger.process_and_reply(msg)
        except Exception as e:
            logger.error(
                f"Error processing message from {msg.sender_name}: {e}")

    async def _handle_callback(self, callback: dict, messenger: Any) -> None:
        """Handle an inline keyboard button press."""
        try:
            callback_id = callback.get("id", "")
            data = callback.get("data", "")
            chat = callback.get("message", {}).get("chat", {})
            chat_id = str(chat.get("id", ""))
            sender = callback.get("from", {})
            chat_type = str(chat.get("type", "") or "")

            # Answer the callback to remove "loading" animation
            await self._api_call("answerCallbackQuery", {
                "callback_query_id": callback_id,
            })

            if not data or not chat_id:
                return

            # Convert the callback data into a synthetic message
            msg = IncomingMessage(
                platform=Platform.TELEGRAM,
                chat_id=chat_id,
                sender_id=str(sender.get("id", "")),
                sender_name=sender.get("first_name", ""),
                text=data,  # The callback_data becomes the message text
                raw=callback,
            )
            await messenger.process_and_reply(msg)
        except Exception as e:
            logger.error(f"Callback handling error: {e}")

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()


# ── WhatsApp (Twilio) Adapter ──────────────────────────

class WhatsAppAdapter(MessagingAdapter):
    """WhatsApp adapter via Twilio API.

    Setup:
    1. Create a Twilio account at twilio.com
    2. Enable WhatsApp Sandbox (or get a production number)
    3. Get your Account SID and Auth Token
    4. Run: unboundcode messaging setup whatsapp

    Or set env vars:
        UNBOUNDCODE_TWILIO_ACCOUNT_SID
        UNBOUNDCODE_TWILIO_AUTH_TOKEN
        UNBOUNDCODE_TWILIO_WHATSAPP_FROM  (e.g., whatsapp:+14155238886)
    """

    platform = Platform.WHATSAPP
    TWILIO_API = "https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"

    def __init__(
        self,
        account_sid: str | None = None,
        auth_token: str | None = None,
        from_number: str | None = None,
    ):
        self.account_sid = account_sid or os.environ.get(
            "UNBOUNDCODE_TWILIO_ACCOUNT_SID", "")
        self.auth_token = auth_token or os.environ.get(
            "UNBOUNDCODE_TWILIO_AUTH_TOKEN", "")
        self.from_number = from_number or os.environ.get(
            "UNBOUNDCODE_TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886"
        )
        self._http: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return bool(self.account_sid and self.auth_token)

    def get_setup_instructions(self) -> str:
        return """WhatsApp (Twilio) Setup:
1. Sign up at https://www.twilio.com
2. Go to Console → Messaging → Try it out → Send a WhatsApp message
3. Follow the sandbox instructions to link your phone
4. Get your Account SID and Auth Token from the dashboard
5. Run: unboundcode messaging setup whatsapp
6. Enter your credentials when prompted

For production:
- Apply for a WhatsApp Business number through Twilio
- Set up a webhook URL for incoming messages"""

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a WhatsApp message via Twilio."""
        client = await self._client()
        url = self.TWILIO_API.format(sid=self.account_sid)

        # Ensure the 'to' number has the whatsapp: prefix
        to_number = msg.chat_id
        if not to_number.startswith("whatsapp:"):
            to_number = f"whatsapp:{to_number}"

        data = {
            "From": self.from_number,
            "To": to_number,
            "Body": msg.text,
        }

        try:
            resp = await client.post(
                url,
                data=data,
                auth=(self.account_sid, self.auth_token),
            )
            if resp.status_code in (200, 201):
                return True
            logger.error(f"Twilio API error: {resp.status_code} {resp.text}")
            return False
        except Exception as e:
            logger.error(f"WhatsApp send failed: {e}")
            return False

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse a Twilio WhatsApp webhook."""
        body = payload.get("Body", "")
        from_number = payload.get("From", "")

        if not body or not from_number:
            return None

        # Extract name from profile if available
        sender_name = payload.get("ProfileName", from_number)

        return IncomingMessage(
            platform=Platform.WHATSAPP,
            chat_id=from_number,  # We reply to this number
            sender_id=from_number,
            sender_name=sender_name,
            text=body,
            raw=payload,
            message_id=payload.get("MessageSid"),
        )

    def validate_signature(self, url: str, params: dict, signature: str) -> bool:
        """Validate Twilio webhook signature for security."""
        # Build the validation string
        combined = url + "".join(f"{k}{v}" for k, v in sorted(params.items()))
        expected = hmac.new(
            self.auth_token.encode(),
            combined.encode(),
            hashlib.sha1,
        ).digest()
        import base64
        expected_b64 = base64.b64encode(expected).decode()
        return hmac.compare_digest(expected_b64, signature)

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()


# ── WhatsApp (Green API) Adapter ───────────────────────

class WhatsAppGreenAPIAdapter(MessagingAdapter):
    """WhatsApp adapter via Green API — FREE, no Twilio needed.

    Dead-easy setup:
    1. Go to https://green-api.com → Sign up (free tier: 1 instance)
    2. Create an instance → Scan QR code with your WhatsApp
    3. Copy Instance ID + API Token
    4. Run: unboundcode messaging setup whatsapp
    5. Done! Your personal WhatsApp number is now the bot.

    How it works:
    - Green API bridges your WhatsApp account via their servers
    - You scan a QR code (like WhatsApp Web)
    - UnboundCode can then send/receive messages as you
    - Free tier: 1 instance, sufficient for personal use

    Or set env vars:
        UNBOUNDCODE_GREEN_API_INSTANCE_ID
        UNBOUNDCODE_GREEN_API_TOKEN
    """

    platform = Platform.WHATSAPP
    API_BASE = "https://api.green-api.com/waInstance{instance_id}"

    def __init__(
        self,
        instance_id: str | None = None,
        api_token: str | None = None,
        owner_phone: str | None = None,
    ):
        self.instance_id = instance_id or os.environ.get(
            "UNBOUNDCODE_GREEN_API_INSTANCE_ID", "")
        self.api_token = api_token or os.environ.get(
            "UNBOUNDCODE_GREEN_API_TOKEN", "")
        # phone number of the owner (for auto-registration)
        self.owner_phone = owner_phone or ""
        self._http: httpx.AsyncClient | None = None
        self._polling = False
        # Same fix as TelegramAdapter (audit finding 1): the polling loop
        # dedupes on this adapter-owned cache.
        self.dedupe = BoundedMessageCache()

    @property
    def api_url(self) -> str:
        return self.API_BASE.format(instance_id=self.instance_id)

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return bool(self.instance_id and self.api_token)

    def get_setup_instructions(self) -> str:
        return """WhatsApp (Green API) Setup — FREE, 3 steps:

1. Go to https://green-api.com → Sign up (free tier works!)
2. Create an instance → Settings → Scan QR code with your WhatsApp
3. Copy your Instance ID and API Token from the dashboard
4. Run: unboundcode messaging setup whatsapp
5. Done! Send "hello" to any chat from your WhatsApp.

Your personal WhatsApp number becomes the bot.
No Twilio, no business account, no monthly fees."""

    def _safe_error(self, error: Any) -> str:
        """The Green API token is part of the URL; never echo it."""

        text = str(error)
        if self.api_token:
            text = text.replace(self.api_token, "<redacted>")
        return text

    async def _api_call(self, method: str, data: dict | None = None) -> dict:
        """Make a Green API call."""
        client = await self._client()
        url = f"{self.api_url}/{method}/{self.api_token}"
        try:
            if data:
                resp = await client.post(url, json=data)
            else:
                resp = await client.get(url)
            resp.raise_for_status()
            return resp.json()
        except Exception as e:
            safe = self._safe_error(e)
            logger.error(f"Green API call failed ({method}): {safe}")
            return {"error": safe}

    async def get_state(self) -> dict:
        """Check if the WhatsApp instance is connected."""
        return await self._api_call("getStateInstance")

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a WhatsApp message via Green API."""
        # Green API wants chatId like: 1234567890@c.us (personal) or ...@g.us (group)
        chat_id = msg.chat_id
        if "@" not in chat_id:
            # Strip any non-digit chars and add @c.us
            digits = "".join(c for c in chat_id if c.isdigit())
            chat_id = f"{digits}@c.us"

        result = await self._api_call("sendMessage", {
            "chatId": chat_id,
            "message": msg.text,
        })
        return "idMessage" in result

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse a Green API webhook/notification."""
        # H5: ignore outgoing/state notifications; only user messages are input.
        if str(payload.get("typeWebhook", "") or "") != "incomingMessageReceived":
            return None
        body = payload.get("body", {})
        msg_data = body.get("messageData", {})

        # Only handle text messages
        type_msg = msg_data.get("typeMessage", "")
        if type_msg != "textMessage":
            return None

        text = msg_data.get("textMessageData", {}).get("textMessage", "")
        sender_data = body.get("senderData", {})
        chat_id = str(sender_data.get("chatId", "") or "")
        sender_id = str(sender_data.get("sender", "") or "")
        sender_name = sender_data.get("senderName", sender_id)

        # H5: the sender must be this private chat; bot replies never parse.
        if not text or not sender_id or sender_id != chat_id:
            return None

        # Audit finding 8: pairing registers a *chat*, so a group chat would
        # authorize every member. Default chats are private-only, matching
        # the attached path's is_private_chat rule. Group messages are
        # ignored here; the poller still deletes the receipt.
        if str(chat_id).endswith("@g.us"):
            return None

        return IncomingMessage(
            platform=Platform.WHATSAPP,
            chat_id=chat_id,
            sender_id=sender_id,
            sender_name=sender_name,
            text=text,
            raw=payload,
            message_id=body.get("idMessage"),
        )

    async def receive_notification(self) -> dict | None:
        """Receive a single notification from Green API (polling mode)."""
        result = await self._api_call("receiveNotification")
        if result and "body" in result:
            return result
        return None

    async def delete_notification(self, receipt_id: int) -> None:
        """Acknowledge a notification so it's not returned again."""
        await self._api_call(f"deleteNotification/{receipt_id}")

    async def start_polling(
        self,
        messenger: Any,
        interval: float = 2.0,
        shutdown_event: asyncio.Event | None = None,
    ) -> None:
        """Poll Green API for incoming WhatsApp messages."""
        _stop = shutdown_event or asyncio.Event()

        # Plan D1: only one process may poll this instance at a time.
        # R4: identify as the daemon so refusal messages name the real holder.
        from unboundcode.messaging_attach import acquire_polling_lock

        lock = acquire_polling_lock(self.platform, owner="daemon")
        if lock is None:
            return
        self._polling = True
        logger.info("WhatsApp (Green API) polling started")

        # Audit findings 4 + 11: Green API has no offset, so on the first run
        # drain whatever is already queued instead of processing stale
        # messages, and afterwards delete each receipt as soon as the message
        # is accepted (at-most-once, matching Telegram) rather than after the
        # reply finishes. Receipt ids are monotonic per instance, so the
        # persisted watermark is the last receipt id seen.
        watermark = load_poll_watermark(self.platform)
        if not watermark:
            try:
                for _ in range(20):
                    stale = await self.receive_notification()
                    if not stale:
                        break
                    receipt = stale.get("receiptId")
                    if receipt:
                        watermark = max(watermark, int(receipt))
                        await self.delete_notification(receipt)
                if watermark:
                    save_poll_watermark(self.platform, watermark)
            except Exception:  # noqa: BLE001 - a failed drain must not block polling
                logger.warning("whatsapp backlog drain failed; polling live")

        _pending_tasks: set[asyncio.Task] = set()
        consecutive_errors = 0
        while not _stop.is_set() and self._polling:
            try:
                notification = await self.receive_notification()
                if notification:
                    receipt_id = notification.get("receiptId")
                    msg = await self.handle_webhook(notification)
                    key = (
                        f"whatsapp:{msg.message_id}"
                        if msg and msg.message_id
                        else f"whatsapp-receipt:{receipt_id}"
                    )
                    outcome = self.dedupe.add(key)
                    if outcome == "full":
                        self._last_error = "whatsapp dedupe cache is full"
                        await asyncio.sleep(1.0)
                        continue
                    if outcome == "new" and msg:
                        logger.info(
                            "[WhatsApp] message from %s",
                            msg.sender_name or msg.sender_id or "unknown",
                        )
                        # Dispatch concurrently like Telegram (finding 11):
                        # polling must not block on an LLM reply.
                        task = asyncio.create_task(
                            self._safe_process(messenger, msg)
                        )
                        _pending_tasks.add(task)
                        task.add_done_callback(_pending_tasks.discard)
                    # Delete as soon as the message is accepted or duplicate;
                    # a full cache leaves it for a later poll.
                    if receipt_id:
                        await self.delete_notification(receipt_id)
                        watermark = max(watermark, int(receipt_id))
                        save_poll_watermark(self.platform, watermark)
                    consecutive_errors = 0
                    self._last_error = ""
                else:
                    await asyncio.sleep(interval)
                    consecutive_errors = 0
            except asyncio.CancelledError:
                break
            except Exception as e:
                consecutive_errors += 1
                safe = self._safe_error(e)
                self._last_error = f"whatsapp polling: {safe}"
                backoff = min(2 ** consecutive_errors, 30)
                logger.error(
                    f"WhatsApp polling error (retry in {backoff}s): {safe}"
                )
                await asyncio.sleep(backoff)

        # Drain in-flight replies before releasing the lock (finding 11, R6:
        # bounded so a stuck reply cannot block lock release forever).
        try:
            if _pending_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*_pending_tasks, return_exceptions=True),
                        timeout=30,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "whatsapp drain timed out; cancelling %d tasks",
                        len(_pending_tasks),
                    )
                    for task in list(_pending_tasks):
                        task.cancel()
                    await asyncio.gather(*_pending_tasks, return_exceptions=True)
        finally:
            lock.release()
        logger.info("WhatsApp polling stopped")

    @staticmethod
    async def _safe_process(messenger: Any, msg: Any) -> None:
        """Process a message safely, catching all errors."""

        try:
            await messenger.process_and_reply(msg)
        except Exception as e:
            logger.error(f"Error processing message from {msg.sender_name}: {e}")

    async def close(self) -> None:
        self._polling = False
        if self._http:
            await self._http.aclose()


# ── Generic Webhook Adapter ────────────────────────────

class WebhookAdapter(MessagingAdapter):
    """Generic webhook adapter for Slack, Discord, custom bots, etc.

    Sends outgoing messages to a configured webhook URL.
    Expects incoming webhooks to POST JSON with {text, sender, chat_id}.
    """

    platform = Platform.WEBHOOK

    def __init__(self, webhook_url: str | None = None, secret: str | None = None):
        self.webhook_url = webhook_url or os.environ.get(
            "UNBOUNDCODE_WEBHOOK_URL", "")
        self.secret = secret or os.environ.get("UNBOUNDCODE_WEBHOOK_SECRET", "")
        self._http: httpx.AsyncClient | None = None

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return bool(self.webhook_url)

    def get_setup_instructions(self) -> str:
        return """Webhook Setup:
1. Set up a webhook receiver (Slack, Discord, or custom)
2. Run: unboundcode messaging setup webhook
3. Enter the webhook URL when prompted

Outgoing format (POST to your URL):
    {"text": "...", "source": "unboundcode", "timestamp": "..."}

Incoming format (POST to /api/messaging/webhook):
    {"text": "...", "sender": "user", "chat_id": "channel"}"""

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a message to the webhook URL."""
        if not self.webhook_url:
            return False

        client = await self._client()
        data = {
            "text": msg.text,
            "source": "unboundcode",
            "chat_id": msg.chat_id,
            "timestamp": datetime.now().isoformat(),
        }

        headers = {}
        if self.secret:
            sig = hmac.new(
                self.secret.encode(),
                json.dumps(data).encode(),
                hashlib.sha256,
            ).hexdigest()
            headers["X-Webhook-Signature"] = sig

        try:
            resp = await client.post(self.webhook_url, json=data, headers=headers)
            return resp.status_code < 400
        except Exception as e:
            logger.error(f"Webhook send failed: {e}")
            return False

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse an incoming generic webhook."""
        text = payload.get("text", "")
        if not text:
            return None

        return IncomingMessage(
            platform=Platform.WEBHOOK,
            chat_id=payload.get("chat_id", "default"),
            sender_id=payload.get("sender", "unknown"),
            sender_name=payload.get(
                "sender_name", payload.get("sender", "unknown")),
            text=text,
            raw=payload,
        )

    async def close(self) -> None:
        if self._http:
            await self._http.aclose()


# ── Messenger (Unified Interface) ──────────────────────

class Messenger:
    """Unified messaging interface across all platforms.

    Handles:
    - Dispatching outgoing messages to the right adapter
    - Processing incoming messages (commands + task submission)
    - Auto-registering chats on first message
    - Notifying registered chats on task events
    - Startup/shutdown alive notifications
    - Periodic heartbeat status reports
    """

    def __init__(self, config_path: str | Path | None = None):
        self.adapters: dict[Platform, MessagingAdapter] = {}
        self._registered_chats: dict[Platform, set[str]] = {
            Platform.TELEGRAM: set(),
            Platform.WHATSAPP: set(),
            Platform.WEBHOOK: set(),
        }
        # primary owner per platform
        self._owner_chat_ids: dict[Platform, str] = {}
        # H5: per-chat allowed sender ids (group chats) and the pairer.
        self._allowed_senders: dict[str, set[str]] = {}
        self._chat_pairers: dict[str, str] = {}
        # The transport actually selected by setup. A configured bot token does
        # not imply webhooks; polling remains the local default.
        self._transports: dict[Platform, str] = {}
        self._message_handler: MessageHandler | None = None
        # Per-chat numbered /model choice: the usable (provider, model)
        # pairs shown by the last /model reply.
        self._model_pending: dict[str, list[tuple[str, str]]] = {}
        # M3: per-chat /pair attempt timestamps (10 attempts / 10 minutes).
        self._pair_attempts: dict[str, list[float]] = {}
        # C2: daemon ASK prompts waiting for a YES/NO reply in a paired chat.
        self._daemon_approvals: dict[str, dict[str, Any]] = {}
        self._config_path = (
            Path(config_path)
            if config_path is not None
            else Path.home() / ".unboundcode" / "messaging.json"
        )
        # A bot token is not proof of ownership: a stranger who finds the bot
        # must pair before it runs an agent. Existing registered chats stay
        # valid.
        self._auto_register = False
        # 6 hours between heartbeats (0 = disabled)
        self._heartbeat_interval = 3600 * 6
        self._last_heartbeat: float = 0
        self._last_error = ""
        self.dedupe = BoundedMessageCache()
        from unboundcode.config import get_settings as _settings

        self._chat_rate = ChatMessageRate(
            _settings().messaging.max_chat_messages_per_minute
        )
        self._total_rate = ChatMessageRate(
            _settings().messaging.max_total_chat_messages_per_minute
        )
        # Cap model-bound replies, not commands. Telegram can dispatch several
        # chats at once; messages beyond the cap wait here instead of failing.
        self._reply_slots = asyncio.Semaphore(
            max(1, int(_settings().messaging.max_concurrent_replies))
        )
        self._load_config()
        # Audit finding 2: the free-form chat handler used to be installed
        # only by the daemon's Telegram block and by `messaging listen`, so
        # WhatsApp-only daemons and web-process webhooks silently had no
        # handler. Install the default here; set_handler still overrides.
        self._message_handler = create_chat_handler()

    def _load_config(self) -> None:
        """Load registered chats and adapter config from disk."""
        if self._config_path.exists():
            try:
                # Older installs wrote this file with a plain open(); it holds
                # bot tokens and webhook secrets, so repair the mode on load.
                try:
                    restrict_to_owner(self._config_path)
                except Exception:  # noqa: BLE001 - load must still work
                    logger.warning("Could not restrict messaging config permissions")
                with open(self._config_path) as f:
                    data = json.load(f)
                for platform_str, chat_ids in data.get("registered_chats", {}).items():
                    try:
                        platform = Platform(platform_str)
                        self._registered_chats[platform] = set(chat_ids)
                    except ValueError:
                        pass

                # Load owner chat IDs
                for platform_str, chat_id in data.get("owner_chats", {}).items():
                    try:
                        self._owner_chat_ids[Platform(platform_str)] = chat_id
                    except ValueError:
                        pass

                # Load settings
                settings = data.get("settings", {})
                # Older files wrote auto_register=true because it was the old
                # default. A bot token is not ownership proof, so pairing is
                # now the only way a new chat is accepted.
                self._auto_register = False
                self._heartbeat_interval = settings.get(
                    "heartbeat_interval", 3600 * 6)

                # Initialize adapters from saved config
                adapters_data = data.get("adapters", {})

                if "telegram" in adapters_data:
                    tg = adapters_data["telegram"]
                    self.adapters[Platform.TELEGRAM] = TelegramAdapter(
                        bot_token=tg.get("bot_token", ""),
                        webhook_secret=tg.get("webhook_secret", ""),
                    )
                    transport = str(tg.get("transport") or "").lower()
                    if transport in {"polling", "webhook"}:
                        self._transports[Platform.TELEGRAM] = transport

                if "whatsapp" in adapters_data:
                    wa = adapters_data["whatsapp"]
                    # Check which WhatsApp backend is configured
                    if wa.get("backend") == "green_api" or wa.get("instance_id"):
                        self.adapters[Platform.WHATSAPP] = WhatsAppGreenAPIAdapter(
                            instance_id=wa.get("instance_id", ""),
                            api_token=wa.get("api_token", ""),
                            owner_phone=wa.get("owner_phone", ""),
                        )
                        self._transports[Platform.WHATSAPP] = "polling"
                    else:
                        self.adapters[Platform.WHATSAPP] = WhatsAppAdapter(
                            account_sid=wa.get("account_sid", ""),
                            auth_token=wa.get("auth_token", ""),
                            from_number=wa.get("from_number", ""),
                        )
                        self._transports[Platform.WHATSAPP] = "webhook"
                    transport = str(wa.get("transport") or "").lower()
                    if transport in {"polling", "webhook"}:
                        self._transports[Platform.WHATSAPP] = transport

                if "webhook" in adapters_data:
                    wh = adapters_data["webhook"]
                    self.adapters[Platform.WEBHOOK] = WebhookAdapter(
                        webhook_url=wh.get("webhook_url", ""),
                        secret=wh.get("secret", ""),
                    )
                    self._transports[Platform.WEBHOOK] = "webhook"

            except (json.JSONDecodeError, Exception) as e:
                logger.warning(f"Failed to load messaging config: {e}")

    def _reload_authorization(self) -> None:
        """Read the authorization lists fresh for every authorization check.

        Another process may pair or remove a chat, and filesystem mtimes are
        not precise enough to notice two writes in the same tick. The file is
        small; only adapters stay cached so a running poller is not replaced.
        """

        if not self._config_path.exists():
            self._registered_chats = {platform: set() for platform in Platform}
            self._owner_chat_ids = {}
            self._allowed_senders = {}
            self._chat_pairers = {}
            return
        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        registered = {platform: set() for platform in Platform}
        owners: dict[Platform, str] = {}
        for platform_str, chat_ids in (data.get("registered_chats") or {}).items():
            try:
                registered[Platform(platform_str)] = {
                    str(chat_id) for chat_id in chat_ids
                }
            except (ValueError, TypeError):
                continue
        for platform_str, chat_id in (data.get("owner_chats") or {}).items():
            try:
                owners[Platform(platform_str)] = str(chat_id)
            except ValueError:
                continue
        self._registered_chats = registered
        self._owner_chat_ids = owners
        allowed: dict[str, set[str]] = {}
        raw_allowed = data.get("allowed_senders") or {}
        if isinstance(raw_allowed, dict):
            for key, values in raw_allowed.items():
                if isinstance(values, list):
                    allowed[str(key)] = {str(value) for value in values}
        pairers: dict[str, str] = {}
        raw_pairers = data.get("pairers") or {}
        if isinstance(raw_pairers, dict):
            pairers = {str(k): str(v) for k, v in raw_pairers.items()}
        self._allowed_senders = allowed
        self._chat_pairers = pairers
        # Pairing remains the only way to add a chat, even if a legacy file
        # still says auto_register was true.
        self._auto_register = False

    def _save_config(self) -> None:
        """Persist messaging configuration."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)

        adapters_data: dict[str, Any] = {}
        for platform, adapter in self.adapters.items():
            if platform == Platform.TELEGRAM and isinstance(adapter, TelegramAdapter):
                adapters_data["telegram"] = {
                    "bot_token": adapter.bot_token,
                    "webhook_secret": adapter.webhook_secret,
                    "transport": self._transports.get(Platform.TELEGRAM, "polling"),
                }
            elif platform == Platform.WHATSAPP:
                if isinstance(adapter, WhatsAppGreenAPIAdapter):
                    adapters_data["whatsapp"] = {
                        "backend": "green_api",
                        "instance_id": adapter.instance_id,
                        "api_token": adapter.api_token,
                        "owner_phone": adapter.owner_phone,
                        "transport": self._transports.get(Platform.WHATSAPP, "polling"),
                    }
                elif isinstance(adapter, WhatsAppAdapter):
                    adapters_data["whatsapp"] = {
                        "backend": "twilio",
                        "account_sid": adapter.account_sid,
                        "auth_token": adapter.auth_token,
                        "from_number": adapter.from_number,
                        "transport": self._transports.get(Platform.WHATSAPP, "webhook"),
                    }
            elif platform == Platform.WEBHOOK and isinstance(adapter, WebhookAdapter):
                adapters_data["webhook"] = {
                    "webhook_url": adapter.webhook_url,
                    "secret": adapter.secret,
                    "transport": "webhook",
                }

        data = {
            "registered_chats": {
                p.value: list(ids) for p, ids in self._registered_chats.items()
            },
            "owner_chats": {
                p.value: cid for p, cid in self._owner_chat_ids.items()
            },
            "allowed_senders": {
                key: sorted(values) for key, values in self._allowed_senders.items()
            },
            "pairers": dict(self._chat_pairers),
            "settings": {
                "auto_register": self._auto_register,
                "heartbeat_interval": self._heartbeat_interval,
            },
            "adapters": adapters_data,
        }

        # This file holds a bot token, a Twilio auth token, and the webhook
        # secret. Write it atomically and make it owner-only.
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self._config_path.parent)
        temporary = self._config_path.with_name(f"{self._config_path.name}.tmp")
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        restrict_to_owner(temporary)
        os.replace(temporary, self._config_path)

    def configure_telegram(
        self, bot_token: str, webhook_secret: str | None = None
    ) -> None:
        """Set up the Telegram adapter, generating a webhook secret if absent."""
        adapter = self.adapters.get(Platform.TELEGRAM)
        existing = getattr(adapter, "webhook_secret", "") if adapter else ""
        secret = webhook_secret if webhook_secret is not None else existing
        secret = secret or secrets.token_urlsafe(32)
        self.adapters[Platform.TELEGRAM] = TelegramAdapter(
            bot_token=bot_token,
            webhook_secret=secret,
        )
        # Setup chooses the active transport; until then polling is the safe
        # default and never conflicts with a stale webhook.
        self._transports[Platform.TELEGRAM] = "polling"
        self._save_config()

    def configure_whatsapp(
        self, account_sid: str, auth_token: str, from_number: str
    ) -> None:
        """Set up the WhatsApp adapter (Twilio backend)."""
        self.adapters[Platform.WHATSAPP] = WhatsAppAdapter(
            account_sid=account_sid,
            auth_token=auth_token,
            from_number=from_number,
        )
        self._transports[Platform.WHATSAPP] = "webhook"
        self._save_config()

    def configure_whatsapp_green(
        self, instance_id: str, api_token: str, owner_phone: str = "",
    ) -> None:
        """Set up WhatsApp via Green API (free, QR scan). Dead easy."""
        adapter = WhatsAppGreenAPIAdapter(
            instance_id=instance_id,
            api_token=api_token,
            owner_phone=owner_phone,
        )
        self.adapters[Platform.WHATSAPP] = adapter
        self._transports[Platform.WHATSAPP] = "polling"
        # Auto-register the owner's chat if provided
        if owner_phone:
            digits = "".join(c for c in owner_phone if c.isdigit())
            chat_id = f"{digits}@c.us"
            self._registered_chats[Platform.WHATSAPP].add(chat_id)
            self._owner_chat_ids[Platform.WHATSAPP] = chat_id
        self._save_config()

    def configure_webhook(self, webhook_url: str, secret: str = "") -> None:
        """Set up the generic webhook adapter."""
        self.adapters[Platform.WEBHOOK] = WebhookAdapter(
            webhook_url=webhook_url, secret=secret,
        )
        self._transports[Platform.WEBHOOK] = "webhook"
        self._save_config()

    def set_transport(self, platform: Platform, transport: str) -> None:
        """Persist the transport selected by setup."""

        if transport not in {"polling", "webhook"}:
            raise ValueError(f"Unsupported transport: {transport}")
        self._transports[platform] = transport
        self._save_config()

    def get_transport(self, platform: Platform) -> str:
        """Return the persisted transport, or a conservative default."""

        if platform in self._transports:
            return self._transports[platform]
        if platform == Platform.WHATSAPP and isinstance(
            self.adapters.get(platform), WhatsAppAdapter
        ):
            return "webhook"
        if platform == Platform.WEBHOOK:
            return "webhook"
        return "polling"

    def webhook_credentials(self, platform: Platform) -> dict[str, str]:
        """Read webhook secrets from disk for every signature check.

        A long-running daemon keeps polling adapters cached, but rotating a
        webhook secret in ``messaging.json`` must take effect on the next
        request. Return an empty mapping when the file cannot be read so the
        caller can fall back to the adapter it already has.
        """

        try:
            data = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        adapters = data.get("adapters") or {}
        if not isinstance(adapters, dict):
            return {}
        body = adapters.get(platform.value) or {}
        if not isinstance(body, dict):
            return {}
        return {
            str(key): str(value)
            for key, value in body.items()
            if isinstance(key, str) and isinstance(value, (str, int, float))
        }

    def register_chat(self, platform: Platform, chat_id: str) -> None:
        """Register a chat to receive notifications."""
        # Audit finding 9: reload first so a save from this process cannot
        # clobber chats another process paired in the meantime.
        self._reload_authorization()
        self._registered_chats[platform].add(chat_id)
        # First chat registered on a platform becomes the owner
        if platform not in self._owner_chat_ids:
            self._owner_chat_ids[platform] = chat_id
        self._save_config()

    def unregister_chat(self, platform: Platform, chat_id: str) -> None:
        """Stop sending notifications to a chat."""
        # Audit finding 9: reload first, same reason as register_chat.
        self._reload_authorization()
        key = f"{platform.value}:{chat_id}"
        self._allowed_senders.pop(key, None)
        self._chat_pairers.pop(key, None)
        self._registered_chats[platform].discard(chat_id)
        if self._owner_chat_ids.get(platform) == chat_id:
            self._owner_chat_ids.pop(platform, None)
            replacement = sorted(self._registered_chats[platform])[:1]
            if replacement:
                self._owner_chat_ids[platform] = replacement[0]
        self._save_config()

    def is_registered(self, platform: Platform, chat_id: str) -> bool:
        self._reload_authorization()
        return chat_id in self._registered_chats.get(platform, set())

    def is_owner(self, platform: Platform, chat_id: str) -> bool:
        self._reload_authorization()
        owner = self._owner_chat_ids.get(platform)
        return bool(owner) and owner == chat_id

    def pairing_full(self, platform: Platform, chat_id: str) -> bool:
        """True when pairing this chat would go over the paired-chat limit."""

        from unboundcode.config import get_settings

        # Audit finding 9: count chats other processes paired, not just ours.
        self._reload_authorization()
        registered = self._registered_chats.get(platform, set())
        limit = int(get_settings().messaging.max_paired_chats)
        return chat_id not in registered and len(registered) >= limit

    def allowed_senders(self, platform: Platform, chat_id: str) -> set[str]:
        self._reload_authorization()
        return set(self._allowed_senders.get(f"{platform.value}:{chat_id}", set()))

    def add_allowed_sender(self, platform: Platform, chat_id: str, user_id: str) -> None:
        self._reload_authorization()
        key = f"{platform.value}:{chat_id}"
        self._allowed_senders.setdefault(key, set()).add(str(user_id))
        self._save_config()

    def remove_allowed_sender(self, platform: Platform, chat_id: str, user_id: str) -> bool:
        self._reload_authorization()
        key = f"{platform.value}:{chat_id}"
        allowed = self._allowed_senders.get(key, set())
        changed = str(user_id) in allowed
        allowed.discard(str(user_id))
        if changed:
            self._save_config()
        return changed

    def pair(
        self,
        platform: Platform,
        chat_id: str,
        code: str,
        *,
        sender_id: str = "",
        chat_type: str = "",
    ) -> bool:
        """Consume a pairing code and register the chat.

        The first paired chat on a platform becomes its primary owner.
        """

        is_group = chat_type in ("group", "supergroup") or (
            platform == Platform.TELEGRAM and str(chat_id).startswith("-")
        )
        # H5: Telegram and WhatsApp private chats require sender == chat;
        # a group pairing requires the pairer's exact sender id.
        if platform in (Platform.TELEGRAM, Platform.WHATSAPP):
            if not str(sender_id or ""):
                return False
            if not is_group and str(sender_id) != str(chat_id):
                return False
        elif sender_id and not is_group and str(sender_id) != str(chat_id):
            return False
        if self.pairing_full(platform, chat_id):
            return False
        if not consume_pair_code(code):
            return False
        self.register_chat(platform, chat_id)
        if is_group and sender_id:
            self._reload_authorization()
            key = f"{platform.value}:{chat_id}"
            self._allowed_senders.setdefault(key, set()).add(str(sender_id))
            self._chat_pairers[key] = str(sender_id)
            self._save_config()
        try:
            from unboundcode.auth.audit import AuditEvent, AuditEventType, AuditLog

            AuditLog().log_now(
                AuditEvent(
                    event_type=AuditEventType.MESSAGING_PAIR,
                    data={"platform": platform.value, "chat_id": chat_id},
                )
            )
        except Exception:
            pass
        return True

    def set_handler(self, handler: MessageHandler) -> None:
        """Set the handler for incoming messages (called by the daemon)."""
        self._message_handler = handler

    def _redact_secrets(self, value: Any) -> str:
        """Remove adapter credentials from an error before it leaves memory."""

        text = str(value or "")
        for adapter in self.adapters.values():
            for attribute in (
                "bot_token",
                "auth_token",
                "api_token",
                "secret",
                "webhook_secret",
            ):
                secret = str(getattr(adapter, attribute, "") or "")
                if secret:
                    text = text.replace(secret, "<redacted>")
        return text

    def get_status(self) -> dict[str, Any]:
        """Get sanitized status; never returns a token or webhook secret."""

        self._reload_authorization()
        from unboundcode.config import get_settings

        try:
            public_url = get_settings().service.public_base_url
        except Exception:
            public_url = ""
        last_error = self._last_error
        for adapter in self.adapters.values():
            adapter_error = str(getattr(adapter, "_last_error", "") or "")
            if adapter_error:
                last_error = adapter_error
        status: dict[str, Any] = {
            "platforms": {},
            "public_base_url": bool(public_url),
            "last_error": self._redact_secrets(last_error) or None,
        }
        for platform in Platform:
            adapter = self.adapters.get(platform)
            configured = bool(adapter and adapter.is_configured())
            transport = "unconfigured"
            if configured:
                transport = self.get_transport(platform)
                if transport == "webhook" and not public_url:
                    # A webhook transport has no reachable endpoint without a
                    # public URL. Keep the configured adapter visible, but do
                    # not claim an active webhook.
                    transport = "unconfigured"
            status["platforms"][platform.value] = {
                "configured": configured,
                "transport": transport,
                "registered_chats": len(self._registered_chats.get(platform, set())),
                "owner_set": platform in self._owner_chat_ids,
                "auto_register": self._auto_register,
            }
        return status

    # ── Lifecycle Notifications ──────────────────────────

    async def notify_alive(self) -> None:
        """Send 'I'm alive' notification to all registered chats on daemon startup."""
        now = datetime.now().strftime("%H:%M")
        hostname = socket.gethostname()

        # Gather system info for a rich startup message
        model_info = ""
        try:
            provider, model = chat_model_choice()
            if model:
                model_info = f"\n🧠 Chat model: {provider} / {model}"
        except Exception:
            pass

        budget_info = ""
        try:
            from unboundcode.usage import get_usage_tracker
            tracker = get_usage_tracker()
            budget = tracker.get_budget()
            if budget:
                spent = tracker.get_summary(period="today").total_cost_usd
                budget_info = f"\n💰 Budget: ${spent:.2f} / ${budget['limit']:.2f}"
        except Exception:
            pass

        text = (
            f"🟢 *UnboundCode is online!*\n\n"
            f"⏰ Started at {now}\n"
            f"🖥 Host: {hostname}"
            f"{model_info}"
            f"{budget_info}\n\n"
            f"Ready for tasks. Send /help for commands."
        )
        await self.send(text)
        logger.info("Sent alive notification to all registered chats")

    async def notify_shutdown(self) -> None:
        """Send 'going offline' notification to all registered chats."""
        now = datetime.now().strftime("%H:%M")

        # Gather session stats
        stats_info = ""
        try:
            from unboundcode.autonomous.daemon import AgentDaemon
            status = AgentDaemon.read_status()
            if status:
                uptime_sec = time.time() - status.get("started_at", time.time())
                hours = int(uptime_sec // 3600)
                mins = int((uptime_sec % 3600) // 60)
                stats_info = (
                    f"\n\n📊 Session stats:"
                    f"\n⏱ Uptime: {hours}h {mins}m"
                    f"\n✅ Tasks completed: {status.get('tasks_completed', 0)}"
                    f"\n💰 Cost: ${status.get('total_cost_usd', 0):.4f}"
                )
        except Exception:
            pass

        text = (
            f"🔴 *UnboundCode going offline*\n\n"
            f"⏰ Stopped at {now}"
            f"{stats_info}\n\n"
            f"Restart with `unboundcode agent start`"
        )
        await self.send(text)
        logger.info("Sent shutdown notification to all registered chats")

    async def send_heartbeat(self) -> None:
        """Send periodic heartbeat with stats to all registered chats."""
        if self._heartbeat_interval <= 0:
            return

        now = time.time()
        if now - self._last_heartbeat < self._heartbeat_interval:
            return  # Not time yet

        self._last_heartbeat = now

        # Gather stats
        try:
            from unboundcode.autonomous.daemon import AgentDaemon
            status = AgentDaemon.read_status()
            if not status:
                return

            uptime_sec = now - status.get("started_at", now)
            hours = int(uptime_sec // 3600)
            mins = int((uptime_sec % 3600) // 60)

            from unboundcode.usage import get_usage_tracker
            tracker = get_usage_tracker()
            today = tracker.get_summary(period="today")

            text = (
                f"💓 *Heartbeat*\n\n"
                f"🟢 Status: {status.get('status', 'unknown')}\n"
                f"⏱ Uptime: {hours}h {mins}m\n"
                f"✅ Tasks: {status.get('tasks_completed', 0)} done, "
                f"{status.get('queue_pending', 0)} pending\n"
                f"💰 Today: ${today.total_cost_usd:.4f} "
                f"({today.total_requests} requests)\n"
                f"🧠 Tokens: {today.total_tokens:,}"
            )
            await self.send(text)
            logger.info("Sent heartbeat to all registered chats")
        except Exception as e:
            logger.error(f"Heartbeat failed: {e}")

    # ── Sending ─────────────────────────────────────────

    async def send(
        self,
        text: str,
        platform: Platform | None = None,
        chat_id: str | None = None,
    ) -> bool:
        """Send a message. If no platform/chat_id, broadcasts to all registered chats."""
        from unboundcode.memstore.secrets import redact

        # M8/H6: one choke point redacts every outbound message.
        text = redact(text)
        if platform and chat_id:
            adapter = self.adapters.get(platform)
            if not adapter or not adapter.is_configured():
                logger.warning(f"Adapter {platform} not configured")
                return False
            return await adapter.send(OutgoingMessage(
                platform=platform,
                chat_id=chat_id,
                text=text,
            ))

        # Broadcast to all registered chats. Reload first (audit finding 9)
        # so chats paired by another process receive the broadcast too.
        self._reload_authorization()
        success = False
        for plat, chat_ids in self._registered_chats.items():
            adapter = self.adapters.get(plat)
            if not adapter or not adapter.is_configured():
                continue
            for cid in chat_ids:
                result = await adapter.send(OutgoingMessage(
                    platform=plat,
                    chat_id=cid,
                    text=text,
                ))
                success = success or result
        return success

    async def notify_task_complete(
        self, task_id: str, description: str, result: str, cost_usd: float
    ) -> None:
        """Notify all registered chats that a task completed.

        Sends the full result — long messages are auto-split into multiple
        Telegram/WhatsApp messages by the adapter's send() method.
        """
        result_text = result.strip() if result else "No output"

        header = (
            f"✅ *Task Completed*\n\n"
            f"*ID:* `{task_id}`\n"
            f"*Task:* {description[:200]}\n"
            f"*Cost:* ${cost_usd:.4f}\n\n"
            f"*Result:*\n"
        )

        # If total fits in one message, send as one
        full = header + result_text
        if len(full) <= 4000:
            await self.send(full)
        else:
            # Send header first, then full result (adapter will split)
            await self.send(header.rstrip())
            await self.send(result_text)

    async def notify_task_failed(
        self, task_id: str, description: str, error: str
    ) -> None:
        """Notify all registered chats that a task failed."""
        text = (
            f"❌ *Task Failed*\n\n"
            f"*ID:* `{task_id}`\n"
            f"*Task:* {description[:200]}\n\n"
            f"*Error:*\n{error}"
        )
        await self.send(text)

    async def notify_budget_warning(self, spend: float, limit: float, pct: float) -> None:
        """Notify about budget threshold."""
        text = (
            f"⚠️ *Budget Warning*\n\n"
            f"*Spent:* ${spend:.4f} / ${limit:.2f}\n"
            f"*Usage:* {pct:.0f}%\n\n"
            f"Set a higher limit or switch to a cheaper model."
        )
        await self.send(text)

    # ── Incoming Message Processing ─────────────────────

    def _provider_refusal(self, provider: str) -> str:
        names = available_chat_providers()
        if not names:
            return (
                f"⛔ `{provider}` has no API key, and no provider does yet.\n"
                "Add one with `unboundcode setup` or Settings → Providers, "
                "then send /model again."
            )
        shown = ", ".join(f"`{name}`" for name in names)
        return (
            f"⛔ `{provider}` is not available: it has no API key.\n"
            f"Providers with a key: {shown}.\n"
            "Send /model to choose from the list."
        )

    def _show_models(self, key: str) -> str:
        if not available_chat_providers():
            self._model_pending.pop(key, None)
            return (
                "🧠 No model provider has an API key yet.\n\n"
                "Add one with `unboundcode setup` or in the dashboard "
                "(Settings → Providers), then send /model again."
            )
        choices = available_chat_models()
        if not choices:
            self._model_pending.pop(key, None)
            return (
                "🧠 No models are listed for the providers with a key.\n\n"
                "Send /model <provider> <model> to type an exact model name."
            )
        self._model_pending[key] = choices
        active = chat_model_choice()
        effort = chat_effort_choice()
        lines = ["🧠 *Choose a chat model*\n"]
        for index, (provider, name) in enumerate(choices, 1):
            marker = " ← active" if (provider, name) == active else ""
            lines.append(f"{index}. `{name}`{marker}")
        current = f"\nCurrent: `{active[1]}`"
        if effort_levels(active[1], active[0]):
            current += f" · effort `{effort_label(effort)}`"
        else:
            current += " · effort unavailable"
        lines.append(current)
        lines.append("Reply /model <number>, or /model <model> to type a name.")
        return "\n".join(lines)

    def _apply_model(self, key: str, provider: str, model: str) -> str:
        self._model_pending.pop(key, None)
        try:
            set_chat_model_choice(provider, model)
        except OSError:
            logger.warning("Could not save the chat model choice", exc_info=True)
            return (
                "⛔ I could not save that model choice. "
                "The previous choice is still active."
            )
        if effort_levels(model, provider):
            effort_line = (
                f"🎚️ Reasoning effort: `{effort_label(chat_effort_choice())}`. "
                "Send /effort to change it."
            )
        else:
            effort_line = "🎚️ Effort selection is not available for this model."
        return (
            f"✅ Chat model set to `{model}`.\n"
            f"{effort_line}\n\n"
            "This applies to every default chat, not just this one. "
            "Attached sessions keep their own model.\n"
            "Send /model to change it, or /model reset for the default."
        )

    def _model_command(self, msg: IncomingMessage, text: str) -> str:
        """Choose a usable model for default chats, in chat.

        The list shows model names only, across providers with a usable key.
        The numbered reply keeps per-chat state; typing `/model <model>` or
        `/model <provider> <model>` skips it.
        """

        key = f"{msg.platform.value}:{msg.chat_id}"
        args = text.split()[1:]

        if not args:
            return self._show_models(key)

        choice = args[0].strip()
        if choice.lower() in {"reset", "default"}:
            self._model_pending.pop(key, None)
            try:
                clear_chat_model_choice()
            except OSError:
                logger.warning("Could not clear the chat model choice", exc_info=True)
                return (
                    "⛔ I could not save the default. "
                    "The previous choice is still active."
                )
            _, model = chat_model_choice()
            return (
                f"↩️ Chat model reset to the default: `{model}`.\n"
                "Reasoning effort reset to the model default."
            )

        pending = self._model_pending.get(key)
        if choice.isdigit():
            if not pending:
                return "Send /model first to see the models."
            index = int(choice)
            if not 1 <= index <= len(pending):
                return f"Choose a number from 1 to {len(pending)}."
            provider, model = pending[index - 1]
            return self._apply_model(key, provider, model)

        available = available_chat_providers()
        if len(args) >= 2:
            chosen_model = args[1].strip()
            if choice not in available:
                return self._provider_refusal(choice)
            if not chosen_model or len(chosen_model) > 128:
                return "That model name is not valid."
            return self._apply_model(key, choice, chosen_model)

        wanted = choice.casefold()
        for provider, model in available_chat_models():
            if model.casefold() == wanted:
                return self._apply_model(key, provider, model)

        return (
            "That model is not in the usable list. "
            "Send /model to see the models, or /model <provider> <model> "
            "to type one exactly."
        )

    def _effort_command(self, msg: IncomingMessage, text: str) -> str:
        """Show or change the reasoning effort for the default chat model."""

        provider, model = chat_model_choice()
        levels = effort_levels(model, provider)
        if not levels:
            return (
                f"🎚️ Effort selection is not available for `{model}`.\n\n"
                "Use /model to choose a model that supports reasoning effort."
            )

        choices = effort_choices(model, provider)
        current = chat_effort_choice()
        args = text.split()[1:]
        if not args:
            lines = [f"🎚️ *Reasoning effort* for `{model}`\n"]
            for index, (level, label) in enumerate(choices, 1):
                marker = " ← active" if level == current else ""
                lines.append(f"{index}. {label}{marker}")
            lines.append("\nReply /effort <number> or /effort <level>.")
            return "\n".join(lines)

        value = args[0].strip().lower()
        if value in {"reset", "default", "none", "off"}:
            level = ""
        elif value.isdigit() and 1 <= int(value) <= len(choices):
            level = choices[int(value) - 1][0]
        else:
            normalized = normalize_effort(value)
            if normalized is None:
                listed = ", ".join(levels)
                return (
                    f"Choose 1-{len(choices)}, or send /effort <level> "
                    f"({listed}), or /effort default."
                )
            if normalized and normalized not in levels:
                listed = ", ".join(levels)
                return (
                    f"`{normalized}` is not available for `{model}`. "
                    f"Available: {listed}."
                )
            level = normalized

        try:
            set_chat_effort(level)
        except (OSError, ValueError):
            logger.warning("Could not save the chat effort", exc_info=True)
            return (
                "⛔ I could not save that effort choice. "
                "The previous choice is still active."
            )
        if not level:
            return (
                f"↩️ Reasoning effort reset to the model default for `{model}`.\n"
                "This applies to every default chat."
            )
        return (
            f"✅ Reasoning effort set to `{level}` for `{model}`.\n\n"
            "This applies to every default chat, not just this one. "
            "Attached sessions keep their own effort."
        )

    def register_daemon_approval(
        self,
        platform: str,
        chat_id: str,
        *,
        timeout: float = 600.0,
    ) -> tuple[str, threading.Event, dict[str, Any]]:
        """C2: register one pending approval and return its code."""

        now = time.time()
        for key in list(self._daemon_approvals):
            if float(self._daemon_approvals[key].get("expires", 0)) <= now:
                self._daemon_approvals.pop(key, None)
        # Keep approval codes unique among still-pending prompts on this chat.
        code = secrets.token_hex(2)
        while code in self._daemon_approvals:
            code = secrets.token_hex(2)
        state: dict[str, Any] = {
            "platform": str(platform),
            "chat_id": str(chat_id),
            "approved": False,
            "expires": now + max(1.0, float(timeout)),
        }
        event = threading.Event()
        state["event"] = event
        self._daemon_approvals[code] = state
        return code, event, state

    def resolve_daemon_approval(
        self,
        platform: str,
        chat_id: str,
        approved: bool,
        code: str,
    ) -> bool | None:
        state = self._daemon_approvals.get(str(code).lower())
        if state is None:
            return None
        if time.time() > float(state.get("expires", 0)):
            self._daemon_approvals.pop(str(code).lower(), None)
            return None
        if (
            str(state.get("platform")) != str(platform)
            or str(state.get("chat_id")) != str(chat_id)
        ):
            return None
        state["approved"] = bool(approved)
        self._daemon_approvals.pop(str(code).lower(), None)
        event = state.get("event")
        if isinstance(event, threading.Event):
            event.set()
        return bool(approved)

    async def handle_incoming(self, msg: IncomingMessage) -> str | None:
        """Process an incoming message from any platform.

        Built-in commands:
            /start              - Register this chat for notifications
            /stop               - Unregister
            /status             - Daemon status
            /task <description> - Submit a task
            /usage              - Show usage stats
            /ping               - Quick alive check
            /models             - Show configured models
            /model              - Choose a chat model
            /effort             - Set the reasoning effort
            /budget             - Budget status
            /kill               - Refused: stopping is local-only (Plan D1)
            /help               - Show commands

        Everything else → forwarded to the message handler (LLM chat).
        """
        text = msg.text.strip()

        # Plan D1: an attached chat belongs to the terminal host. Old commands
        # must never reach it, and the host answers everything itself.
        from unboundcode.messaging_attach import attachment_for_chat

        if attachment_for_chat(msg.platform, msg.chat_id) is not None:
            return None

        from unboundcode.config import get_settings

        allow_task = bool(get_settings().messaging.allow_task_from_chat)

        # /help and /pair are the only commands an unpaired chat may use. Help
        # is answered locally and contains no project or memory data.
        if text == "/help":
            task_line = (
                "/task <desc> — Submit a task\n"
                if allow_task
                else "/task — Disabled; enable messaging.allow_task_from_chat\n"
            )
            return (
                "🤖 *UnboundCode Commands*\n\n"
                "🔐 *Pairing*\n"
                "/pair <code> — Pair this chat (run `unboundcode messaging pair`)\n\n"
                "📋 *Tasks & Status*\n"
                f"{task_line}"
                "/jobs — List recent tasks\n"
                "/status — Daemon status\n"
                "/ping — Quick alive check\n\n"
                "💰 *Usage & Budget*\n"
                "/usage — Today's token usage\n"
                "/budget — Budget status\n"
                "/models — Configured models\n"
                "/model — Choose a chat model\n"
                "/effort — Set reasoning effort for the chat model\n\n"
                "⚙️ *Control*\n"
                "/clear — Reset chat history\n"
                "/stop — Disable notifications"
            )

        if text == "/pair" or text.startswith("/pair "):
            code = text.partition(" ")[2].strip()
            # M3: limit pairing attempts per chat to stop spam and guessing.
            attempt_key = f"{msg.platform.value}:{msg.chat_id}"
            now = time.time()
            attempts = [
                stamp
                for stamp in self._pair_attempts.get(attempt_key, [])
                if now - stamp < 600
            ]
            if len(attempts) >= 10:
                return "⛔ Too many pairing attempts. Wait 10 minutes and try again."
            attempts.append(now)
            self._pair_attempts[attempt_key] = attempts
            if code and self.pairing_full(msg.platform, msg.chat_id):
                from unboundcode.config import get_settings

                limit = get_settings().messaging.max_paired_chats
                return (
                    f"This bot already has the maximum of {limit} paired chats. "
                    "Send /stop from a chat you no longer use to free a slot, "
                    "then send /pair again."
                )
            if code and self.pair(
                msg.platform,
                msg.chat_id,
                code,
                sender_id=msg.sender_id,
                chat_type=msg.chat_type,
            ):
                self._pair_attempts.pop(attempt_key, None)
                # H5: tell the existing owner about the new pairing.
                owner = self._owner_chat_ids.get(msg.platform)
                if owner and owner != msg.chat_id:
                    try:
                        await self.send(
                            f"🔔 New chat paired: {msg.chat_id} ({msg.sender_name or 'unknown'})",
                            platform=msg.platform,
                            chat_id=owner,
                        )
                    except Exception:
                        pass
                is_group_pair = msg.chat_type in ("group", "supergroup") or (
                    msg.platform == Platform.TELEGRAM
                    and str(msg.chat_id).startswith("-")
                )
                extra = (
                    "\n\nYou are this group's pairer. Add trusted members with "
                    "`/allow-user <user id>`."
                    if is_group_pair
                    else ""
                )
                return (
                    "✅ *Paired.* This chat can now use UnboundCode.\n\n"
                    "Send /help for commands, or /task <desc> to submit work."
                    + extra
                )
            return (
                "⛔ Pairing failed. The code is wrong, expired, or already used.\n"
                "Run `unboundcode messaging pair` for a fresh code."
            )

        if not self.is_registered(msg.platform, msg.chat_id):
            return (
                "🔒 This chat is not paired with UnboundCode.\n\n"
                "Run `unboundcode messaging pair` on the machine hosting the agent, "
                "then send `/pair <code>` here."
            )

        # H5: group chats accept only listed senders; private chats require
        # sender == chat on Telegram and WhatsApp.
        is_group = msg.chat_type in ("group", "supergroup") or (
            msg.platform == Platform.TELEGRAM and str(msg.chat_id).startswith("-")
        )
        if is_group:
            if msg.sender_id not in self.allowed_senders(msg.platform, msg.chat_id):
                return "⛔ You are not an allowed member of this group chat."
        elif msg.platform in (Platform.TELEGRAM, Platform.WHATSAPP):
            if not msg.sender_id or not msg.chat_id or msg.sender_id != msg.chat_id:
                return "⛔ Sender does not match this private chat."

        # C2: a reply to a daemon approval question stops here, after the chat
        # and sender checks, not before them. A group member outside the
        # allowlist can never approve a command.
        approval = re.fullmatch(r"(?i)(yes|no)\s+([0-9a-f]{4})", text)
        if approval:
            decided = self.resolve_daemon_approval(
                msg.platform.value,
                msg.chat_id,
                approval.group(1).upper() == "YES",
                approval.group(2).lower(),
            )
            if decided is not None:
                return "\u2705 Approved." if decided else "\u274c Denied."
            await self.send(
                "That approval code is unknown or already answered.",
                platform=msg.platform,
                chat_id=msg.chat_id,
            )
            return None

        if text.startswith("/allow-user") or text.startswith("/unallow-user"):
            if not is_group:
                return "This command is only for group chats."
            self._reload_authorization()
            key = f"{msg.platform.value}:{msg.chat_id}"
            if self._chat_pairers.get(key) != msg.sender_id:
                return "⛔ Only the person who paired this group can change allowed users."
            parts = text.split()
            if len(parts) != 2 or not parts[1].lstrip("-").isdigit():
                return "Usage: `/allow-user <user id>` or `/unallow-user <user id>`"
            target = parts[1]
            if text.startswith("/unallow-user"):
                changed = self.remove_allowed_sender(msg.platform, msg.chat_id, target)
                return (
                    f"✅ Removed user `{target}` from this group."
                    if changed
                    else f"User `{target}` was not in the allowed list."
                )
            self.add_allowed_sender(msg.platform, msg.chat_id, target)
            return f"✅ User `{target}` can now use this group chat."

        # ── Built-in commands ───────────────────────

        if text == "/start":
            self.register_chat(msg.platform, msg.chat_id)

            welcome = (
                "🤖 *UnboundCode connected!*\n\n"
                "You're set up to receive notifications and control the agent.\n\n"
                "Quick commands:\n"
                + (
                    "/task <desc> — Submit a task\n"
                    if allow_task
                    else ""
                )
                + "/status — Daemon status\n"
                "/ping — Am I alive?\n"
                "/help — All commands\n\n"
                "Or just send a message to chat with the AI."
            )

            # Send with inline buttons on Telegram
            if msg.platform == Platform.TELEGRAM:
                tg = self.adapters.get(Platform.TELEGRAM)
                if tg and hasattr(tg, "send_with_buttons"):
                    buttons = [
                        [{"text": "📊 Status", "callback_data": "/status"},
                         {"text": "💰 Usage", "callback_data": "/usage"}],
                        [{"text": "📋 Jobs", "callback_data": "/jobs"},
                         {"text": "🏓 Ping", "callback_data": "/ping"}],
                    ]
                    await tg.send_with_buttons(
                        chat_id=msg.chat_id, text=welcome, buttons=buttons,
                    )
                    return None  # Already sent
            return welcome

        if text == "/stop":
            self.unregister_chat(msg.platform, msg.chat_id)
            return "👋 Notifications disabled. Send /start to re-enable."

        if text == "/ping":
            uptime_str = ""
            try:
                from unboundcode.autonomous.daemon import AgentDaemon
                status = AgentDaemon.read_status()
                if status and status.get("started_at"):
                    uptime_sec = time.time() - status["started_at"]
                    hours = int(uptime_sec // 3600)
                    mins = int((uptime_sec % 3600) // 60)
                    uptime_str = f" | Up {hours}h {mins}m"
            except Exception:
                pass
            return f"🏓 *Pong!* I'm alive{uptime_str}"

        if text == "/models":
            try:
                from unboundcode.config import get_settings
                settings = get_settings()
                active_provider, active_model = chat_model_choice(settings)
                lines = ["🧠 *Configured models*\n"]
                for name, pconfig in settings.providers.items():
                    marker = " ← chat" if name == active_provider else ""
                    lines.append(f"• `{name}`: {pconfig.model}{marker}")
                if not settings.providers:
                    lines.append("No providers configured yet.")
                lines.append(
                    f"\n💬 Chat model: `{active_provider}` / `{active_model}`"
                )
                if effort_levels(active_model, active_provider):
                    lines.append(
                        f"🎚️ Reasoning effort: `{effort_label(chat_effort_choice())}`"
                    )
                    lines.append("Send /effort to change it.")
                else:
                    lines.append(
                        "🎚️ Effort selection is not available for this model."
                    )
                lines.append("Send /model to choose a chat model.")
                return "\n".join(lines)
            except Exception as e:
                return f"Could not load model config: {e}"

        if text == "/model" or text.startswith("/model "):
            return self._model_command(msg, text)

        if text == "/effort" or text.startswith("/effort "):
            return self._effort_command(msg, text)

        if text == "/budget":
            try:
                from unboundcode.usage import get_usage_tracker
                tracker = get_usage_tracker()
                budget = tracker.get_budget()
                summary = tracker.get_summary(period="today")
                if not budget:
                    return (
                        f"💰 *No budget set*\n\n"
                        f"Today's spend: ${summary.total_cost_usd:.4f}\n"
                        f"Set one with: `unboundcode usage budget --set 5.00`"
                    )
                pct = (summary.total_cost_usd /
                       budget["limit"]) * 100 if budget["limit"] > 0 else 0
                bar_filled = int(pct / 10)
                bar = "█" * bar_filled + "░" * (10 - bar_filled)
                return (
                    f"💰 *Budget Status*\n\n"
                    f"Spent: ${summary.total_cost_usd:.4f} / ${budget['limit']:.2f}\n"
                    f"[{bar}] {pct:.0f}%\n"
                    f"Requests today: {summary.total_requests}\n"
                    f"Action at limit: {budget.get('action', 'warn')}"
                )
            except Exception as e:
                return f"Could not load budget info: {e}"

        if text == "/kill":
            # Plan D1: the daemon is stopped only from the local machine.
            return "⛔ Stopping the daemon is available only on the local machine."

        if text == "/clear":
            if self._message_handler and hasattr(self._message_handler, "clear_history"):
                self._message_handler.clear_history(msg.chat_id)
            return "🧹 Chat history cleared. Fresh start!"

        if text == "/status":
            from unboundcode.autonomous.daemon import AgentDaemon
            status = AgentDaemon.read_status()
            if not status:
                return "⚪ Agent daemon is *not running*.\n\nStart it with `unboundcode agent start`"

            uptime_sec = time.time() - status.get("started_at", time.time())
            hours = int(uptime_sec // 3600)
            mins = int((uptime_sec % 3600) // 60)

            return (
                f"🟢 Agent daemon is *{status['status']}*\n\n"
                f"⏱ Uptime: {hours}h {mins}m\n"
                f"✅ Completed: {status.get('tasks_completed', 0)}\n"
                f"❌ Failed: {status.get('tasks_failed', 0)}\n"
                f"📋 Pending: {status.get('queue_pending', 0)}\n"
                f"💰 Total cost: ${status.get('total_cost_usd', 0):.4f}"
            )

        if text == "/usage":
            try:
                from unboundcode.usage import get_usage_tracker
                tracker = get_usage_tracker()
                summary = tracker.get_summary(period="today")
                return (
                    f"📊 *Usage Today*\n\n"
                    f"Requests: {summary.total_requests}\n"
                    f"Tokens: {summary.total_tokens:,}\n"
                    f"Cost: ${summary.total_cost_usd:.4f}\n"
                    f"Models: {summary.unique_models}"
                )
            except Exception:
                return "Could not load usage data."

        if text == "/jobs":
            from unboundcode.autonomous.daemon import TaskQueue
            queue = TaskQueue()
            tasks = queue.list_tasks(limit=5)
            if not tasks:
                return "📋 No tasks found."
            lines = ["📋 *Recent Tasks*\n"]
            for t in tasks:
                icon = {"completed": "✅", "failed": "❌", "running": "🔄", "queued": "⏳"}.get(
                    t.status.value, "❓"
                )
                lines.append(f"{icon} `{t.task_id}` {t.description[:60]}")
            return "\n".join(lines)

        if text.startswith("/task "):
            if not allow_task:
                return (
                    "⛔ Submitting tasks from a chat is disabled.\n\n"
                    "Set `messaging.allow_task_from_chat: true` on the local machine "
                    "if you want it."
                )
            task_desc = text[6:].strip()
            if not task_desc:
                return "Usage: /task <description>\n\nExample: /task Fix the login bug in auth.py"
            try:
                from unboundcode.autonomous.daemon import AgentDaemon
                status = AgentDaemon.read_status()
                if not status or status.get("status") == "stopped":
                    return (
                        "⚠️ Agent daemon is not running.\n"
                        "Start it with `unboundcode agent start` first."
                    )

                from unboundcode.autonomous.daemon import TaskQueue
                queue = TaskQueue()
                from unboundcode.autonomous.daemon import DaemonTask
                task = DaemonTask(
                    description=task_desc,
                    source=f"messaging:{msg.platform.value}:{msg.chat_id}",
                    project_path="",
                )
                task_id = queue.push(task)
                return (
                    f"📥 *Task submitted!*\n\n"
                    f"*ID:* `{task_id}`\n"
                    f"*Task:* {task_desc[:200]}\n\n"
                    f"I'll notify you when it's done."
                )
            except Exception as e:
                return f"❌ Failed to submit task: {e}"

        # ── Free-form chat ──────────────────────────

        if self._message_handler:
            key = f"{msg.platform.value}:{msg.chat_id}"
            chat_wait = self._chat_rate.peek(key)
            total_wait = self._total_rate.peek("all")
            if chat_wait is not None:
                return (
                    "Slow down. This chat can send "
                    f"{self._chat_rate.limit} messages per minute. "
                    f"Try again in about {int(chat_wait)} seconds."
                )
            if total_wait is not None:
                return (
                    "The bot is busy. All chats together can send "
                    f"{self._total_rate.limit} messages per minute. "
                    f"Try again in about {int(total_wait)} seconds."
                )
            self._chat_rate.record(key)
            self._total_rate.record("all")
            try:
                async with self._reply_slots:
                    response = await self._message_handler(msg)
                return response
            except Exception as e:
                logger.error(f"Message handler error: {e}")
                return f"Error processing your message: {e}"

        return (
            "I received your message but the AI chat handler isn't active.\n"
            "Use /help for commands, or attach this chat from a local session."
        )

    async def process_and_reply(self, msg: IncomingMessage) -> None:
        """Handle an incoming message and send the reply back (M8 redacted)."""
        from unboundcode.memstore.secrets import redact

        response = await self.handle_incoming(msg)
        if response:
            adapter = self.adapters.get(msg.platform)
            if adapter and adapter.is_configured():
                await adapter.send(OutgoingMessage(
                    platform=msg.platform,
                    chat_id=msg.chat_id,
                    text=redact(response),
                    reply_to_message_id=msg.message_id,
                ))

    async def close(self) -> None:
        """Close all adapter connections."""
        for adapter in self.adapters.values():
            if hasattr(adapter, "close"):
                await adapter.close()


# ── Helpers ─────────────────────────────────────────────

def _split_message(text: str, max_len: int = 4000) -> list[str]:
    """Split a long message into chunks, trying to break at newlines."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break

        # Try to find a good break point
        break_at = text.rfind("\n", 0, max_len)
        if break_at < max_len // 2:
            break_at = text.rfind(" ", 0, max_len)
        if break_at < max_len // 2:
            break_at = max_len

        chunks.append(text[:break_at])
        text = text[break_at:].lstrip()

    return chunks


# ── Built-in LLM Chat Handler ──────────────────────────

class TelegramChatHandler:
    """Handles free-form chat messages by calling the configured LLM.

    Keeps per-chat conversation history so the bot maintains context.
    History is capped to avoid token blowup.
    """

    SYSTEM_PROMPT = (
        "You are UnboundCode, an AI coding assistant available via Telegram. "
        "You help users with programming questions, code review, debugging, "
        "and general tech discussions. Keep responses concise and Telegram-friendly "
        "(use Markdown sparingly — bold with *, code with `backticks`). "
        "If the user wants you to perform a coding task on their project, "
        "suggest they use /task <description> to submit it to the agent daemon."
    )

    def __init__(self, max_history: int = 20):
        self._histories: dict[str, list[dict[str, str]]] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._max_history = max_history
        self._provider = None
        self._provider_choice: tuple[str, str, str] | None = None

    def _get_provider(self):
        """Lazy-load the provider for the saved chat model and effort.

        No model is substituted here: `/model` and `/effort` are the only ways
        to change it. A change takes effect on the next message, without a
        restart.
        """

        provider_name, model = chat_model_choice()
        effort = chat_effort_choice()
        # A saved effort from an older model must not reach a model that does
        # not accept it; the chat still works with the model default.
        if effort and not supports_effort_level(model, provider_name, effort):
            effort = ""
        choice = (provider_name, model, effort)
        if self._provider is None or self._provider_choice != choice:
            from unboundcode.config import ProviderConfig, get_settings
            from unboundcode.onboarding import load_credential
            from unboundcode.providers.llm import Provider

            configured = get_settings().providers.get(provider_name)
            api_key = configured.api_key if configured is not None else None
            provider = Provider(provider_name)
            provider.config = ProviderConfig(
                model=model,
                api_key=api_key or load_credential(provider_name),
                base_url=configured.base_url if configured is not None else None,
                provider=provider_name,
            )
            provider.reasoning_effort = effort or None
            provider._request_type = "telegram_chat"
            self._provider = provider
            self._provider_choice = choice
        return self._provider

    def _get_history(self, chat_id: str) -> list[dict[str, str]]:
        """Get or create conversation history for a chat."""
        if chat_id not in self._histories:
            self._histories[chat_id] = []
        return self._histories[chat_id]

    def _trim_history(self, history: list[dict[str, str]]) -> None:
        """Keep history under the max to avoid token blowup."""
        while len(history) > self._max_history * 2:
            # Remove oldest user+assistant pair
            history.pop(0)
            if history:
                history.pop(0)

    async def __call__(self, msg: IncomingMessage) -> str | None:
        """Handle a free-form message by chatting with the LLM.

        Audit finding 13: Telegram dispatches messages concurrently, so two
        messages from one chat could interleave the shared history list
        (user, user, assistant, assistant) and break pair-trimming. A
        per-chat lock serializes one chat's turns; different chats still run
        in parallel.
        """
        lock = self._chat_locks.setdefault(msg.chat_id, asyncio.Lock())
        async with lock:
            return await self._call_locked(msg)

    async def _call_locked(self, msg: IncomingMessage) -> str | None:
        provider = self._get_provider()
        history = self._get_history(msg.chat_id)

        # Add user message
        history.append({"role": "user", "content": msg.text})
        self._trim_history(history)

        # Build messages for the LLM
        from unboundcode.providers.llm import Message

        messages = [Message(role="system", content=self.SYSTEM_PROMPT)]
        for h in history:
            messages.append(Message(role=h["role"], content=h["content"]))

        try:
            from unboundcode.redaction import redact_messages_for_model

            response = await provider.chat(
                messages=redact_messages_for_model(messages),
                temperature=0.7,
            )
            reply = response.content or "I couldn't generate a response."

            # Save assistant reply to history
            history.append({"role": "assistant", "content": reply})
            self._trim_history(history)

            return reply
        except Exception as e:
            from unboundcode.memstore.secrets import redact

            safe_error = redact(str(e))
            logger.error(f"LLM chat error: {safe_error}")
            # Remove the failed user message from history
            if history and history[-1]["role"] == "user":
                history.pop()
            return f"⚠️ LLM error: {safe_error}\n\nYou can still use /task, /status, /help commands."

    def clear_history(self, chat_id: str) -> None:
        """Clear conversation history for a chat."""
        self._histories.pop(chat_id, None)


def create_chat_handler() -> TelegramChatHandler:
    """Create and return a chat handler instance."""
    return TelegramChatHandler()


# ── Singleton ───────────────────────────────────────────

_messenger: Messenger | None = None


def get_messenger() -> Messenger:
    """Get the global Messenger instance."""
    global _messenger
    if _messenger is None:
        _messenger = Messenger()
    return _messenger

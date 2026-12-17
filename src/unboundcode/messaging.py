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
import re
import secrets
import socket
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx

from unboundcode.auth.file_security import (
    replace_file,
    restrict_dir_to_owner,
    restrict_to_owner,
)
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
POLL_BACKOFF_BASE_SECONDS = 2.0
SEND_RETRY_DELAY_SECONDS = 1.0
PAIR_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _retryable_status(status: int) -> bool:
    """HTTP statuses where retrying a failed call is safe and useful."""

    return status == 429 or 500 <= status < 600


def _retryable_network_error(error: BaseException) -> bool:
    """Connection failures where the request never reached the server."""

    return isinstance(
        error,
        (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout),
    )


def _header_retry_after(response: Any) -> float | None:
    """Seconds requested by a provider's Retry-After response header."""

    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        raw = headers.get("Retry-After") or headers.get("retry-after")
    except Exception:  # noqa: BLE001 - a fake response may have odd headers
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def _retry_delay(base: float, retry_after: Any = None) -> float:
    """Keep retry stops short but honor a provider's longer delay up to 30s."""

    try:
        requested = float(retry_after or 0)
    except (TypeError, ValueError):
        requested = 0.0
    return max(base, min(requested, 30.0)) if requested > 0 else base


def is_valid_webhook_url(url: str | None) -> bool:
    """Generic webhooks must be an absolute http:// or https:// URL."""

    parsed = urlparse(str(url or "").strip())
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _is_discord_webhook_url(url: str | None) -> bool:
    host = (urlparse(str(url or "").strip()).hostname or "").lower()
    return (
        host == "discord.com"
        or host.endswith(".discord.com")
        or host == "discordapp.com"
        or host.endswith(".discordapp.com")
    )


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


def _approvals_path() -> Path:
    return Path.home() / ".unboundcode" / "messaging_approvals.json"


@contextmanager
def _file_lock(path: Path, timeout: float = 5.0):
    """Serialize a small read-modify-write across processes.

    The messaging config, poll watermarks, and pairing code are shared by the
    daemon, web process, and terminals. Reloading before a write is not enough
    when two processes interleave read and write; an OS lock makes the whole
    read-modify-write atomic. The lock file is separate from the data file so
    atomic replace never replaces the lock itself.
    """

    from unboundcode.service import worker_lock

    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        deadline = time.monotonic() + timeout
        while not worker_lock._try_os_lock(descriptor):  # noqa: SLF001
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for {path.name}")
            time.sleep(0.025)
        try:
            yield
        finally:
            worker_lock._release_os_lock(descriptor)  # noqa: SLF001
    finally:
        os.close(descriptor)


async def _wait_for_polling_lock(
    platform: "Platform", stop: asyncio.Event, adapter: Any
) -> Any | None:
    """Take the daemon polling lock, waiting out a temporary holder (N34).

    A refusal used to end the daemon poller permanently: after an attached
    terminal (or attach handshake) released the lock, default chats stayed
    deaf until the daemon restarted. Wait with backoff instead, and keep the
    holder named in the adapter status while waiting.
    """

    from unboundcode.messaging_attach import (
        acquire_polling_lock,
        last_polling_refusal,
    )

    while not stop.is_set():
        lock = acquire_polling_lock(platform, owner="daemon")
        if lock is not None:
            return lock
        try:
            adapter._last_error = last_polling_refusal(platform) or (
                f"{platform.value} polling refused: lock held"
            )
        except Exception:  # noqa: BLE001 - status is best effort
            adapter._last_error = f"{platform.value} polling refused"
        try:
            await asyncio.sleep(POLL_BACKOFF_BASE_SECONDS)
        except asyncio.CancelledError:
            return None
    return None


def _load_approval_entries(path: Path, now: float) -> dict[str, dict[str, Any]]:
    """Read live daemon approval entries from the shared file (unlocked)."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if not isinstance(value, dict):
            continue
        try:
            expires = float(value.get("expires") or 0)
        except (TypeError, ValueError):
            continue
        if expires <= now:
            continue
        approved = value.get("approved")
        entries[str(key).lower()] = {
            "platform": str(value.get("platform") or ""),
            "chat_id": str(value.get("chat_id") or ""),
            "approved": approved if isinstance(approved, bool) else None,
            "expires": expires,
        }
    return entries


def _save_approval_entries(
    path: Path, entries: dict[str, dict[str, Any]]
) -> None:
    """Write daemon approval entries atomically, owner-only (unlocked)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(entries), encoding="utf-8")
    restrict_to_owner(temporary)
    replace_file(temporary, path)


def _watermark_slots(value: Any) -> dict[str, int]:
    """Normalize one platform's stored watermark to per-credential slots.

    Older files store a bare integer. New files store a map of credential
    identity to offset, so an old poller that is still running after a token
    change cannot overwrite the watermark of the new token (N18).
    """

    slots: dict[str, int] = {}
    if isinstance(value, dict):
        for key, offset in value.items():
            try:
                slots[str(key)] = max(0, int(offset or 0))
            except (TypeError, ValueError):
                continue
        return slots
    try:
        if value is not None:
            slots[""] = max(0, int(value))
    except (TypeError, ValueError):
        pass
    return slots


def load_poll_watermark(platform: "Platform", *, identity: str = "") -> int:
    """Persisted poll offset for one platform (0 = none recorded yet).

    Telegram redelivers unacknowledged updates for 24h and Green API
    redelivers undeleted notifications, so a poller that always starts at 0
    replays the whole backlog after every restart (audit finding 4).

    When ``identity`` is given, only that credential's slot is read. A token
    or instance change therefore starts at 0 even if an old poller wrote its
    own slot after the reset (N18). Without ``identity`` the highest slot is
    returned for older callers and tests.
    """

    try:
        data = json.loads(_watermark_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict):
        return 0
    raw = data.get(platform.value)
    if isinstance(raw, dict):
        slots = _watermark_slots(raw)
        if identity:
            if identity in slots:
                return slots[identity]
            # A legacy slot written without an identity (old code/tests)
            # belongs to the current credential until an identity slot exists.
            return slots.get("", 0)
        return max(slots.values(), default=0)
    if identity:
        # A legacy bare integer predates credential identities. Treat it as
        # matching any identity; configure_* resets it when credentials change.
        slots = _watermark_slots(raw)
        return max(slots.values(), default=0)
    return _watermark_slots(raw).get("", 0)


def save_poll_watermark(
    platform: "Platform", offset: int, *, identity: str = ""
) -> None:
    """Advance one platform's persisted poll offset (best effort)."""

    path = _watermark_path()
    try:
        with _file_lock(path.with_name(path.name + ".lock")):
            data: dict[str, Any] = {}
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except (OSError, ValueError):
                pass
            raw = data.get(platform.value)
            if isinstance(raw, dict):
                slots = _watermark_slots(raw)
            else:
                legacy = _watermark_slots(raw)
                if legacy and not identity:
                    slots = legacy
                elif legacy:
                    # A legacy value has no credential identity. Let the
                    # current credential take it over, and keep the value
                    # visible to callers that do not pass an identity.
                    slots = {"": legacy.get("", 0)}
                else:
                    slots = {}
            slot = identity if identity else ""
            current = slots.get(slot, 0)
            # A different credential's slot is never modified here, so an old
            # poller cannot undo a reset for the new credential (N18).
            if int(offset) <= current:
                return
            slots[slot] = int(offset)
            # When taking over a legacy value for an identity, keep the legacy
            # value for no-identity readers only if it is the same stream.
            data[platform.value] = slots
            path.parent.mkdir(parents=True, exist_ok=True)
            restrict_dir_to_owner(path.parent)
            # R3: per-pid temp name so two pollers cannot clobber each other's
            # temp file mid-write. N5: the OS lock also makes the
            # read-modify-write atomic, so two platforms cannot lose each
            # other's watermark update.
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(data), encoding="utf-8")
            restrict_to_owner(temporary)
            replace_file(temporary, path)
    except (OSError, TimeoutError):
        # A lost watermark only costs a replay next restart; never crash poll.
        pass


def reset_poll_watermark(platform: "Platform") -> None:
    """Forget one platform's persisted offset (best effort).

    N3: a new Telegram bot token or Green API instance has a new update /
    receipt sequence. Keeping the old watermark would start the new poller
    past every new message.
    """

    path = _watermark_path()
    try:
        with _file_lock(path.with_name(path.name + ".lock")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return
            if not isinstance(data, dict) or platform.value not in data:
                return
            data.pop(platform.value, None)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps(data), encoding="utf-8")
            restrict_to_owner(temporary)
            replace_file(temporary, path)
    except (OSError, TimeoutError):
        pass


def create_pair_code(ttl: int = PAIR_TTL_SECONDS) -> str:
    """Create one single-use pairing code and persist only its hash."""

    code = "".join(secrets.choice(PAIR_ALPHABET) for _ in range(8))
    path = _pair_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    with _file_lock(path.with_name(path.name + ".lock")):
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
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
        replace_file(temporary, path)
    return code


def consume_pair_code(code: str) -> bool:
    """Validate and delete a pairing code. Expired or wrong codes fail."""

    path = _pair_path()
    try:
        with _file_lock(path.with_name(path.name + ".lock")):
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
    except (OSError, TimeoutError):
        return False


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

    from unboundcode.onboarding import get_config_path, load_config, save_config

    config_path = get_config_path()
    lock_path = config_path.with_name(config_path.name + ".lock")
    with _file_lock(lock_path):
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

    def poll_identity(self) -> str:
        """Stable ID for this adapter's poll stream (N18), never the secret."""

        return ""


# ── Telegram Adapter ───────────────────────────────────

class TelegramAdapter(MessagingAdapter):
    """Telegram Bot API adapter.

    Setup:
    1. Message @BotFather on Telegram -> /newbot
    2. Copy the bot token
    3. Run: unboundcode messaging setup telegram
    4. Run: unboundcode messaging pair and send /pair <code> to the bot

    Or set env var: UNBOUNDCODE_TELEGRAM_BOT_TOKEN
    """

    platform = Platform.TELEGRAM
    API_BASE = "https://api.telegram.org/bot{token}"

    def __init__(self, bot_token: str | None = None, webhook_secret: str = ""):
        self.bot_token = str(
            bot_token or os.environ.get("UNBOUNDCODE_TELEGRAM_BOT_TOKEN", "")
            or ""
        ).strip()
        self.webhook_secret = str(webhook_secret or "").strip()
        self._allowed_chat_ids: set[str] = set()
        self._http: httpx.AsyncClient | None = None
        self._last_error = ""
        self._last_api_error = ""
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

    def poll_identity(self) -> str:
        if not self.bot_token:
            return ""
        return hashlib.sha256(
            f"telegram:{self.bot_token}".encode()
        ).hexdigest()[:16]

    def get_setup_instructions(self) -> str:
        return """Telegram Bot Setup:
1. Open Telegram and search for @ BotFather
2. Send /newbot and follow the prompts
3. Copy the bot token (looks like 123456: ABC-DEF...)
4. Run: unboundcode messaging setup telegram
5. Run: unboundcode messaging pair, then send /pair <code> to the bot

The bot accepts:
- /pair <code> to pair your private chat
- /task <description> to submit tasks (when enabled)
- /status to check daemon status
- Free-form chat messages
- Notifications when tasks complete"""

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
            status = int(getattr(resp, "status_code", 200) or 200)
            try:
                result = resp.json()
            except ValueError:
                result = None
            if not 200 <= status < 300:
                detail: Any = None
                if isinstance(result, dict):
                    detail = result.get("description") or result
                if not detail:
                    detail = f"HTTP {status}"
                safe = self._safe_error(detail)
                self._last_api_error = safe
                logger.error(f"Telegram API call failed ({method}): {safe}")
                failure: dict[str, Any] = {
                    "ok": False,
                    "error": safe,
                    "http_status": status,
                    "description": str(detail),
                }
                if (
                    isinstance(result, dict)
                    and result.get("error_code") is not None
                ):
                    failure["error_code"] = result.get("error_code")
                if isinstance(result, dict):
                    parameters = result.get("parameters")
                    if isinstance(parameters, dict) and parameters.get(
                        "retry_after"
                    ) is not None:
                        failure["retry_after"] = parameters.get("retry_after")
                return failure
            if not isinstance(result, dict):
                raise ValueError("Telegram API returned an invalid response")
            if not result.get("ok"):
                self._last_api_error = self._safe_error(
                    result.get("description") or result
                )
                logger.error(f"Telegram API error: {self._safe_error(result)}")
            else:
                self._last_api_error = ""
            return result
        except Exception as e:
            safe = self._safe_error(e)
            self._last_api_error = safe
            logger.error(f"Telegram API call failed ({method}): {safe}")
            failure = {"ok": False, "error": safe}
            if _retryable_network_error(e):
                failure["retryable"] = True
            return failure

    @staticmethod
    def _parse_mode_error(result: dict[str, Any]) -> bool:
        if result.get("ok"):
            return False
        code = result.get("error_code", result.get("http_status", 0))
        try:
            code_int = int(code or 0)
        except (TypeError, ValueError):
            code_int = 0
        detail = str(
            result.get("description") or result.get("error") or ""
        ).lower()
        return code_int == 400 and any(
            marker in detail for marker in ("parse", "entities", "markup")
        )

    @staticmethod
    def _retryable_failure(result: dict[str, Any]) -> bool:
        if result.get("ok"):
            return False
        if result.get("retryable"):
            return True
        code = result.get("error_code", result.get("http_status", 0))
        try:
            code_int = int(code or 0)
        except (TypeError, ValueError):
            code_int = 0
        return _retryable_status(code_int)

    async def _send_message_request(self, data: dict[str, Any]) -> dict:
        """Send one message; retry transient faults and bad Markdown once."""
        current = dict(data)
        result: dict[str, Any] = {"ok": False}
        for attempt in range(2):
            result = await self._api_call("sendMessage", current)
            if (
                not result.get("ok")
                and "parse_mode" in current
                and self._parse_mode_error(result)
            ):
                current = {
                    key: value
                    for key, value in current.items()
                    if key != "parse_mode"
                }
                result = await self._api_call("sendMessage", current)
            if result.get("ok") or not self._retryable_failure(result):
                return result
            if attempt == 0:
                await asyncio.sleep(
                    _retry_delay(
                        SEND_RETRY_DELAY_SECONDS, result.get("retry_after")
                    )
                )
        return result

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

        # Telegram has a 4096 UTF-16-unit limit. Split on that measure; only
        # the first chunk quotes the triggering message (N60).
        chunks = _split_message(msg.text, 4000)
        for index, chunk in enumerate(chunks):
            chunk_data = dict(data)
            chunk_data["text"] = chunk
            if index > 0:
                chunk_data.pop("reply_to_message_id", None)
            result = await self._send_message_request(chunk_data)
            if not result.get("ok"):
                return False
        return True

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
        result = await self._send_message_request(data)
        return bool(result.get("ok", False))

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
        first_name = str(sender.get("first_name", "") or "")
        last_name = str(sender.get("last_name", "") or "")
        try:
            timestamp = float(message.get("date", time.time()))
        except (TypeError, ValueError):
            timestamp = time.time()

        return IncomingMessage(
            platform=Platform.TELEGRAM,
            chat_id=str(chat.get("id", "")),
            sender_id=str(sender.get("id", "")),
            sender_name=f"{first_name} {last_name}".strip(),
            text=text,
            timestamp=timestamp,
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
            # Telegram expects a JSON-serialized list. Passing a Python list
            # with httpx repeats the key and can filter out messages (N14).
            "allowed_updates": json.dumps(["message", "callback_query"]),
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
                self._last_api_error = ""
                return data.get("result", [])
            error = self._safe_error(data.get("description") or data)
            self._last_api_error = error
            logger.error(f"getUpdates error: {error}")
            return []
        except httpx.ReadTimeout:
            # Normal — long-poll expired with no updates
            self._last_api_error = ""
            return []
        except Exception as e:
            safe = self._safe_error(e)
            self._last_api_error = safe
            logger.error(f"getUpdates failed: {safe}")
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
        # N34: wait while an attached terminal holds the lock, then resume.
        lock = await _wait_for_polling_lock(self.platform, _stop, self)
        if lock is None:
            return
        self._last_error = ""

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
        identity = self.poll_identity()
        offset = load_poll_watermark(self.platform, identity=identity)
        if not offset:
            # First run: drain old updates before live processing. Retry a
            # failed drain instead of falling through, because falling through
            # would process the stale backlog as if it were new (N47 follow-up).
            drain_errors = 0
            try:
                while not _stop.is_set():
                    try:
                        offset = await self._drain_backlog(
                            offset, identity, _stop
                        )
                        self._last_error = ""
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:  # noqa: BLE001
                        drain_errors += 1
                        safe = self._safe_error(error)
                        logger.warning(
                            "telegram backlog drain failed: %s", safe
                        )
                        if "webhook" in safe.lower():
                            # A failed startup deleteWebhook left a webhook
                            # active; retry it or the drain retries 409 forever.
                            try:
                                await self.delete_webhook()
                            except Exception:  # noqa: BLE001
                                pass
                        recovered = load_poll_watermark(
                            self.platform, identity=identity
                        )
                        offset = max(offset, recovered)
                        self._last_error = f"telegram backlog drain: {safe}"
                        backoff = min(
                            POLL_BACKOFF_BASE_SECONDS ** drain_errors, 30
                        )
                        await asyncio.sleep(backoff)
            except asyncio.CancelledError:
                lock.release()
                raise
        consecutive_errors = 0
        max_backoff = 30
        _pending_tasks: set[asyncio.Task] = set()

        while not _stop.is_set():
            try:
                updates = await self.get_updates(offset=offset, timeout=25)
                if not updates and self._last_api_error:
                    # N15: getUpdates used to swallow API errors, so the
                    # backoff/status branch below was dead code.
                    raise RuntimeError(self._last_api_error)
                consecutive_errors = 0  # Reset on success
                self._last_error = ""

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
                save_poll_watermark(self.platform, offset, identity=identity)

                # Small sleep between polls to avoid hammering
                await asyncio.sleep(interval)

            except asyncio.CancelledError:
                logger.info("Telegram polling cancelled")
                break
            except Exception as e:
                consecutive_errors += 1
                safe = self._safe_error(e)
                self._last_error = f"telegram polling: {safe}"
                if "webhook" in safe.lower():
                    # A startup deleteWebhook can fail while the network is
                    # down. Retry it so a stale webhook does not cause 409
                    # conflicts forever after connectivity returns.
                    try:
                        await self.delete_webhook()
                    except Exception:  # noqa: BLE001 - retried on next error
                        pass
                backoff = min(
                    POLL_BACKOFF_BASE_SECONDS ** consecutive_errors, max_backoff
                )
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

    async def _drain_backlog(
        self, offset: int, identity: str, stop: asyncio.Event
    ) -> int:
        """Discard queued updates on a first run, persisting progress (N22).

        A network/API failure raises after saving the progress so start_polling
        can retry the drain without processing stale updates as live.
        """

        for _ in range(20):
            if stop.is_set():
                break
            try:
                backlog = await self.get_updates(offset=offset, timeout=0)
                if not backlog and self._last_api_error:
                    raise RuntimeError(self._last_api_error)
            except asyncio.CancelledError:
                raise
            except Exception:
                if offset:
                    save_poll_watermark(
                        self.platform, offset, identity=identity
                    )
                raise
            if not backlog:
                break
            offset = max(
                int(update.get("update_id") or 0) for update in backlog
            ) + 1
            save_poll_watermark(self.platform, offset, identity=identity)
        return offset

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
                chat_type=str(chat.get("type", "") or ""),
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
    TWILIO_ACCOUNT_API = "https://api.twilio.com/2010-04-01/Accounts/{sid}.json"

    def __init__(
        self,
        account_sid: str | None = None,
        auth_token: str | None = None,
        from_number: str | None = None,
    ):
        self.account_sid = str(
            account_sid or os.environ.get("UNBOUNDCODE_TWILIO_ACCOUNT_SID", "")
            or ""
        ).strip()
        self.auth_token = str(
            auth_token or os.environ.get("UNBOUNDCODE_TWILIO_AUTH_TOKEN", "")
            or ""
        ).strip()
        raw_from = str(
            from_number
            or os.environ.get("UNBOUNDCODE_TWILIO_WHATSAPP_FROM", "")
            or "+14155238886"
        ).strip()
        if raw_from.lower().startswith("whatsapp:"):
            raw_from = raw_from[len("whatsapp:"):].strip()
        self.from_number = f"whatsapp:{raw_from or '+14155238886'}"
        self._http: httpx.AsyncClient | None = None
        self._last_error = ""

    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return bool(self.account_sid and self.auth_token)

    def _safe_error(self, error: Any) -> str:
        """Never echo the Twilio auth token if it appears in an error."""

        text = str(error)
        if self.auth_token:
            text = text.replace(self.auth_token, "<redacted>")
        return text

    async def get_account(self) -> dict:
        """Verify the Account SID and Auth Token with Twilio."""

        client = await self._client()
        url = self.TWILIO_ACCOUNT_API.format(sid=self.account_sid)
        try:
            resp = await client.get(
                url, auth=(self.account_sid, self.auth_token)
            )
        except Exception as error:  # noqa: BLE001 - setup reports a safe message
            self._last_error = (
                f"Twilio API error: {type(error).__name__}"
            )
            logger.error(
                "Twilio account check failed: %s", self._safe_error(error)
            )
            return {}
        if int(getattr(resp, "status_code", 0) or 0) != 200:
            self._last_error = (
                f"Twilio API error: HTTP {getattr(resp, 'status_code', 0)}"
            )
            logger.error(self._last_error)
            return {}
        try:
            result = resp.json()
        except ValueError:
            result = None
        if not isinstance(result, dict):
            self._last_error = "Twilio API returned an invalid response"
            return {}
        self._last_error = ""
        return result

    def get_setup_instructions(self) -> str:
        return """WhatsApp (Twilio) Setup:
1. Sign up at https://www.twilio.com
2. Go to Console → Messaging → Try it out → Send a WhatsApp message
3. Follow the sandbox instructions to link your phone
4. Get your Account SID and Auth Token from the dashboard
5. Run: unboundcode messaging setup whatsapp
6. Set the Twilio webhook URL to /api/messaging/whatsapp/webhook
7. Run: unboundcode messaging pair, then send /pair <code> from WhatsApp

For production:
- Apply for a WhatsApp Business number through Twilio
- Set up a public HTTPS webhook URL"""

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a WhatsApp message via Twilio."""
        client = await self._client()
        url = self.TWILIO_API.format(sid=self.account_sid)

        # Ensure the 'to' number has the whatsapp: prefix
        to_number = str(msg.chat_id or "").strip()
        if not to_number.lower().startswith("whatsapp:"):
            to_number = f"whatsapp:{to_number}"

        # N23: Twilio WhatsApp rejects bodies over 1600 characters. Split so
        # long task results and replies arrive instead of failing the send.
        for chunk in _split_message(msg.text, 1500):
            data = {
                "From": self.from_number,
                "To": to_number,
                "Body": chunk,
            }
            resp = None
            for attempt in range(2):
                try:
                    resp = await client.post(
                        url,
                        data=data,
                        auth=(self.account_sid, self.auth_token),
                    )
                except Exception as e:
                    if attempt == 0 and _retryable_network_error(e):
                        await asyncio.sleep(SEND_RETRY_DELAY_SECONDS)
                        continue
                    logger.error("WhatsApp send failed: %s", self._safe_error(e))
                    self._last_error = (
                        f"WhatsApp send failed: {type(e).__name__}"
                    )
                    return False
                if attempt == 0 and _retryable_status(resp.status_code):
                    await asyncio.sleep(
                        _retry_delay(
                            SEND_RETRY_DELAY_SECONDS,
                            _header_retry_after(resp),
                        )
                    )
                    continue
                break
            if resp is None:
                self._last_error = "WhatsApp send failed"
                return False
            if resp.status_code not in (200, 201):
                logger.error(
                    "Twilio API error: %s %s",
                    resp.status_code,
                    self._safe_error(resp.text)[:300],
                )
                self._last_error = f"Twilio API error: HTTP {resp.status_code}"
                return False
            self._last_error = ""
        return True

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
        self.instance_id = str(
            instance_id
            or os.environ.get("UNBOUNDCODE_GREEN_API_INSTANCE_ID", "")
            or ""
        ).strip()
        self.api_token = str(
            api_token or os.environ.get("UNBOUNDCODE_GREEN_API_TOKEN", "")
            or ""
        ).strip()
        # phone number of the owner (for auto-registration)
        self.owner_phone = str(owner_phone or "").strip()
        self._http: httpx.AsyncClient | None = None
        self._polling = False
        self._last_error = ""
        self._last_api_error = ""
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

    def poll_identity(self) -> str:
        if not self.instance_id:
            return ""
        return hashlib.sha256(
            f"whatsapp-green:{self.instance_id}".encode()
        ).hexdigest()[:16]

    def get_setup_instructions(self) -> str:
        return """WhatsApp (Green API) Setup — FREE, 3 steps:

1. Go to https://green-api.com → Sign up (free tier works!)
2. Create an instance → Settings → Scan QR code with your WhatsApp
3. Copy your Instance ID and API Token from the dashboard
4. Run: unboundcode messaging setup whatsapp
5. Run: unboundcode messaging pair, then send /pair <code> from WhatsApp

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
        # N39: deleteNotification requires DELETE and puts the API token
        # before the receipt id. The generic GET URL put the receipt before
        # the token, so real receipts were never acknowledged.
        is_delete = method.startswith("deleteNotification/")
        if is_delete:
            receipt = method.split("/", 1)[1]
            url = f"{self.api_url}/deleteNotification/{self.api_token}/{receipt}"
        else:
            url = f"{self.api_url}/{method}/{self.api_token}"
        try:
            if is_delete:
                resp = await client.delete(url)
            elif data:
                resp = await client.post(url, json=data)
            else:
                resp = await client.get(url)
            resp.raise_for_status()
            status = int(getattr(resp, "status_code", 200) or 200)
            content = getattr(resp, "content", None)
            # N45: receiveNotification returns an empty response (or 204)
            # when the queue is empty. Parsing it as JSON raised and made a
            # healthy idle poll look like a network failure.
            if status == 204 or (
                content is not None and not content.strip()
            ):
                result: Any = {}
            else:
                result = resp.json()
            if result is None:
                result = {}
            if isinstance(result, dict) and "error" in result:
                self._last_api_error = self._safe_error(result.get("error"))
            else:
                self._last_api_error = ""
            return result
        except Exception as e:
            safe = self._safe_error(e)
            self._last_api_error = safe
            logger.error(f"Green API call failed ({method}): {safe}")
            failure: dict[str, Any] = {"error": safe}
            status_code = 0
            if isinstance(e, httpx.HTTPStatusError):
                response = getattr(e, "response", None)
                status_code = int(getattr(response, "status_code", 0) or 0)
            if _retryable_network_error(e) or _retryable_status(status_code):
                failure["retryable"] = True
            if isinstance(e, httpx.HTTPStatusError):
                retry_after = _header_retry_after(getattr(e, "response", None))
                if retry_after is not None:
                    failure["retry_after"] = retry_after
            return failure

    async def get_state(self) -> dict:
        """Check if the WhatsApp instance is connected."""
        return await self._api_call("getStateInstance")

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a WhatsApp message via Green API."""
        # Green API wants chatId like: 1234567890@c.us (personal) or ...@g.us (group)
        chat_id = msg.chat_id.strip()
        if "@" not in chat_id:
            # Strip any non-digit chars and add @c.us
            digits = "".join(c for c in chat_id if c.isdigit())
            if not digits:
                self._last_error = "WhatsApp chat ID is empty or invalid"
                return False
            chat_id = f"{digits}@c.us"

        # N23: split long replies so one oversized message does not fail the
        # whole delivery (Telegram already did this).
        for chunk in _split_message(msg.text, 4000):
            data = {"chatId": chat_id, "message": chunk}
            result = await self._api_call("sendMessage", data)
            if not (
                isinstance(result, dict) and "idMessage" in result
            ):
                if isinstance(result, dict) and result.get("retryable"):
                    await asyncio.sleep(
                        _retry_delay(
                            SEND_RETRY_DELAY_SECONDS,
                            result.get("retry_after"),
                        )
                    )
                    result = await self._api_call("sendMessage", data)
            if not isinstance(result, dict) or "idMessage" not in result:
                return False
        return True

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse a Green API webhook/notification."""
        # H5: ignore outgoing/state notifications; only user messages are input.
        if str(payload.get("typeWebhook", "") or "") != "incomingMessageReceived":
            return None
        body = payload.get("body", {})
        msg_data = body.get("messageData", {})

        # Only handle text messages; Green API uses extendedTextMessage for
        # links and quoted text.
        type_msg = msg_data.get("typeMessage", "")
        if type_msg == "textMessage":
            text = (msg_data.get("textMessageData") or {}).get(
                "textMessage", ""
            )
        elif type_msg == "extendedTextMessage":
            text = (msg_data.get("extendedTextMessageData") or {}).get(
                "text", ""
            )
        else:
            return None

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

        # N11: Green API includes the message timestamp in the body. Use it
        # so the attached path's pre-attach guard can reject old messages;
        # a missing timestamp is 0 ("no date"), never now().
        raw_stamp = body.get("timestamp")
        try:
            stamp = float(raw_stamp) if raw_stamp not in (None, "") else 0.0
        except (TypeError, ValueError):
            stamp = 0.0
        return IncomingMessage(
            platform=Platform.WHATSAPP,
            chat_id=chat_id,
            sender_id=sender_id,
            sender_name=sender_name,
            text=text,
            timestamp=stamp,
            raw=payload,
            message_id=body.get("idMessage"),
        )

    async def receive_notification(self) -> dict | None:
        """Receive a single notification from Green API (polling mode)."""
        result = await self._api_call("receiveNotification")
        if result and "body" in result:
            return result
        return None

    async def delete_notification(self, receipt_id: int) -> bool:
        """Acknowledge a notification so it's not returned again."""

        result = await self._api_call(f"deleteNotification/{receipt_id}")
        # N2: callers must not advance the watermark when the delete failed;
        # the notification is still queued and would be replayed after a
        # restart (the in-memory dedupe cache is empty then).
        if not isinstance(result, dict):
            return False
        return "error" not in result and result.get("result", True) is not False

    async def _drain_backlog(
        self, watermark: int, identity: str, stop: asyncio.Event
    ) -> int:
        """Delete queued notifications on a first run, persisting receipts."""

        for _ in range(20):
            if stop.is_set():
                break
            stale = await self.receive_notification()
            if not stale and self._last_api_error:
                raise RuntimeError(self._last_api_error)
            if not stale:
                break
            receipt = stale.get("receiptId")
            if receipt is None or receipt == "":
                break
            try:
                receipt_int = int(receipt)
            except (TypeError, ValueError):
                receipt_int = 0
            deleted = await self.delete_notification(receipt)
            if deleted is False:
                # The live loop retries the receipt; do not spin the drain.
                break
            if receipt_int:
                watermark = max(watermark, receipt_int)
                save_poll_watermark(
                    self.platform, watermark, identity=identity
                )
        return watermark

    async def start_polling(
        self,
        messenger: Any,
        interval: float = 2.0,
        shutdown_event: asyncio.Event | None = None,
    ) -> None:
        """Poll Green API for incoming WhatsApp messages."""
        _stop = shutdown_event or asyncio.Event()

        # Plan D1: only one process may poll this instance at a time.
        # N34: wait while an attached terminal holds the lock, then resume.
        lock = await _wait_for_polling_lock(self.platform, _stop, self)
        if lock is None:
            return
        self._last_error = ""
        self._polling = True
        logger.info("WhatsApp (Green API) polling started")

        # Audit findings 4 + 11: Green API has no offset, so on the first run
        # drain whatever is already queued instead of processing stale
        # messages, and afterwards delete each receipt as soon as the message
        # is accepted (at-most-once, matching Telegram) rather than after the
        # reply finishes. Receipt ids are monotonic per instance, so the
        # persisted watermark is the last receipt id seen.
        identity = self.poll_identity()
        watermark = load_poll_watermark(self.platform, identity=identity)
        if not watermark:
            # First run: drain old notifications before live processing. Retry
            # an API/network failure so the backlog is not dispatched as new;
            # a delete failure stops the drain and is retried by the live loop
            # (N13 keeps that retry path).
            drain_errors = 0
            try:
                while not _stop.is_set():
                    try:
                        watermark = await self._drain_backlog(
                            watermark, identity, _stop
                        )
                        if watermark:
                            save_poll_watermark(
                                self.platform, watermark, identity=identity
                            )
                        self._last_error = ""
                        break
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:  # noqa: BLE001
                        drain_errors += 1
                        safe = self._safe_error(error)
                        logger.warning(
                            "whatsapp backlog drain failed: %s", safe
                        )
                        recovered = load_poll_watermark(
                            self.platform, identity=identity
                        )
                        watermark = max(watermark, recovered)
                        self._last_error = f"whatsapp backlog drain: {safe}"
                        backoff = min(
                            POLL_BACKOFF_BASE_SECONDS ** drain_errors, 30
                        )
                        await asyncio.sleep(backoff)
            except asyncio.CancelledError:
                lock.release()
                raise

        _pending_tasks: set[asyncio.Task] = set()
        consecutive_errors = 0
        while not _stop.is_set() and self._polling:
            try:
                notification = await self.receive_notification()
                if not notification and self._last_api_error:
                    # N15: Green API errors used to look like an empty poll.
                    raise RuntimeError(self._last_api_error)
                self._last_error = ""
                if notification:
                    receipt_id = notification.get("receiptId")
                    try:
                        receipt_int = int(receipt_id) if receipt_id is not None else 0
                    except (TypeError, ValueError):
                        receipt_int = 0
                    # N2: a notification at or below the persisted watermark
                    # was already accepted. Delete it again if the previous
                    # delete failed, but never replay it after a restart.
                    if receipt_int and receipt_int <= watermark:
                        deleted = await self.delete_notification(receipt_id)
                        if deleted is False:
                            await asyncio.sleep(interval)
                        continue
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
                    # Delete before dispatch (finding 11): a failed delete
                    # leaves the notification queued for a retry instead of
                    # dispatching it twice after a restart. A crash after the
                    # delete is at-most-once, matching Telegram's offset.
                    if receipt_id:
                        deleted = await self.delete_notification(receipt_id)
                        if deleted is False:
                            # N13: the dedupe entry was added before the
                            # delete. Without discarding it, the retry of this
                            # same notification is treated as a duplicate and
                            # the message is never dispatched. A real duplicate
                            # keeps its entry so the retry cannot send twice.
                            if outcome == "new":
                                self.dedupe.discard(key)
                            await asyncio.sleep(interval)
                            continue
                        if receipt_int:
                            watermark = max(watermark, receipt_int)
                            save_poll_watermark(
                                self.platform, watermark, identity=identity
                            )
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
                    consecutive_errors = 0
                    self._last_error = ""
                else:
                    await asyncio.sleep(interval)
                    consecutive_errors = 0
                    self._last_error = ""
            except asyncio.CancelledError:
                break
            except Exception as e:
                consecutive_errors += 1
                safe = self._safe_error(e)
                self._last_error = f"whatsapp polling: {safe}"
                backoff = min(
                    POLL_BACKOFF_BASE_SECONDS ** consecutive_errors, 30
                )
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
            self._polling = False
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
        self.webhook_url = str(
            webhook_url or os.environ.get("UNBOUNDCODE_WEBHOOK_URL", "")
            or ""
        ).strip()
        self.secret = str(
            secret or os.environ.get("UNBOUNDCODE_WEBHOOK_SECRET", "") or ""
        ).strip()
        self._http: httpx.AsyncClient | None = None
        self._last_error = ""


    async def _client(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def is_configured(self) -> bool:
        return is_valid_webhook_url(self.webhook_url)

    def get_setup_instructions(self) -> str:
        return """Webhook Setup:
1. Set up a webhook receiver (Slack, Discord, or custom)
2. Run: unboundcode messaging setup webhook
3. Enter the webhook URL when prompted

Outgoing format (POST to your URL):
    {"text": "...", "source": "unboundcode", "timestamp": "..."}

Incoming format (POST to /api/messaging/webhook):
    {"text": "...", "sender": "user", "chat_id": "channel"}"""

    def _safe_error(self, error: Any) -> str:
        """Webhook URLs often embed a secret token (Slack, Discord)."""

        text = str(error)
        for value in (self.webhook_url, self.secret):
            if value:
                text = text.replace(value, "<redacted>")
        return text

    async def send(self, msg: OutgoingMessage) -> bool:
        """Send a message to the webhook URL."""
        if not is_valid_webhook_url(self.webhook_url):
            self._last_error = (
                "Webhook URL must be configured as an http:// or https:// URL"
            )
            return False

        client = await self._client()
        # N61: split long replies like every other adapter; each chunk gets its
        # own signature because its text and timestamp differ. Discord expects
        # "content" (max 2000 characters); Slack and custom hooks use "text".
        is_discord = _is_discord_webhook_url(self.webhook_url)
        for chunk in _split_message(msg.text, 2000):
            if is_discord:
                data = {"content": chunk}
            else:
                data = {
                    "text": chunk,
                    "source": "unboundcode",
                    "chat_id": msg.chat_id,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }

            headers = {}
            if self.secret:
                sig = hmac.new(
                    self.secret.encode(),
                    json.dumps(data).encode(),
                    hashlib.sha256,
                ).hexdigest()
                headers["X-Webhook-Signature"] = sig

            resp = None
            for attempt in range(2):
                try:
                    resp = await client.post(
                        self.webhook_url, json=data, headers=headers
                    )
                except Exception as e:
                    if attempt == 0 and _retryable_network_error(e):
                        await asyncio.sleep(SEND_RETRY_DELAY_SECONDS)
                        continue
                    # N56: never log the webhook URL or its embedded token.
                    logger.error(
                        "Webhook send failed: %s", self._safe_error(e)
                    )
                    self._last_error = (
                        f"Webhook send failed: {type(e).__name__}"
                    )
                    return False
                if attempt == 0 and _retryable_status(resp.status_code):
                    await asyncio.sleep(
                        _retry_delay(
                            SEND_RETRY_DELAY_SECONDS,
                            _header_retry_after(resp),
                        )
                    )
                    continue
                break
            if resp is None:
                self._last_error = "Webhook send failed"
                return False
            if not 200 <= resp.status_code < 300:
                logger.error(
                    "Webhook send failed: HTTP %s", resp.status_code
                )
                self._last_error = f"Webhook returned HTTP {resp.status_code}"
                return False
            self._last_error = ""
        return True

    async def handle_webhook(self, payload: dict) -> IncomingMessage | None:
        """Parse an incoming generic webhook."""
        text = payload.get("text", "")
        if not text:
            return None

        raw_chat = payload.get("chat_id")
        chat_id = str(raw_chat) if raw_chat not in (None, "") else "default"
        raw_sender = payload.get("sender")
        sender_id = (
            str(raw_sender) if raw_sender not in (None, "") else "unknown"
        )
        raw_name = payload.get("sender_name")
        sender_name = str(
            raw_name if raw_name not in (None, "") else sender_id
        )

        return IncomingMessage(
            platform=Platform.WEBHOOK,
            chat_id=chat_id,
            sender_id=sender_id,
            sender_name=sender_name,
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
        # N4: adapters/transports changed by this process. A registry-only
        # save must not overwrite config another process changed meanwhile.
        self._adapters_dirty: set[Platform] = set()
        self._transports_dirty: set[Platform] = set()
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
        # N10: keep default-chat history next to messaging.json so a daemon
        # restart does not wipe context.
        self._message_handler = create_chat_handler(
            history_path=self._config_path.with_name(
                "messaging_chat_history.json"
            )
        )

    def _read_config_data(self) -> tuple[dict[str, Any], bool]:
        """Read messaging.json fresh; return ({}, False) if it is unreadable."""

        if not self._config_path.exists():
            return {}, True
        try:
            loaded = json.loads(self._config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}, False
        if not isinstance(loaded, dict):
            return {}, False
        return loaded, True

    def _fresh_adapter_entry(self, platform: Platform) -> dict[str, Any]:
        """Disk adapter entry, or the cached entry when disk is unreadable.

        Configure commands use this to compare new credentials against the
        shared config, not a stale adapter held by this process.
        """

        data, ok = self._read_config_data()
        if ok:
            adapters = data.get("adapters")
            if isinstance(adapters, dict):
                entry = adapters.get(platform.value)
                if isinstance(entry, dict):
                    return entry
            return {}
        adapter = self.adapters.get(platform)
        if adapter is None:
            return {}
        return self._adapter_config_entry(platform, adapter) or {}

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
                with open(self._config_path, encoding="utf-8") as f:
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

    def _adapter_config_entry(
        self, platform: Platform, adapter: Any
    ) -> dict[str, Any] | None:
        if platform == Platform.TELEGRAM and isinstance(adapter, TelegramAdapter):
            return {
                "bot_token": adapter.bot_token,
                "webhook_secret": adapter.webhook_secret,
                "transport": self._transports.get(Platform.TELEGRAM, "polling"),
            }
        if platform == Platform.WHATSAPP:
            if isinstance(adapter, WhatsAppGreenAPIAdapter):
                return {
                    "backend": "green_api",
                    "instance_id": adapter.instance_id,
                    "api_token": adapter.api_token,
                    "owner_phone": adapter.owner_phone,
                    "transport": self._transports.get(Platform.WHATSAPP, "polling"),
                }
            if isinstance(adapter, WhatsAppAdapter):
                return {
                    "backend": "twilio",
                    "account_sid": adapter.account_sid,
                    "auth_token": adapter.auth_token,
                    "from_number": adapter.from_number,
                    "transport": self._transports.get(Platform.WHATSAPP, "webhook"),
                }
        if platform == Platform.WEBHOOK and isinstance(adapter, WebhookAdapter):
            return {
                "webhook_url": adapter.webhook_url,
                "secret": adapter.secret,
                "transport": "webhook",
            }
        return None

    def _save_config(self) -> None:
        """Persist messaging configuration."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)

        # N4: preserve adapters this process did not change. A daemon that
        # pairs a chat must not write its stale copy of an adapter the web
        # process configured in the meantime.
        existing, existing_ok = self._read_config_data()
        if self._config_path.exists() and not existing_ok:
            # Never replace a corrupt or transiently unreadable config with
            # an empty copy: that would silently erase tokens and pairings.
            raise RuntimeError(
                "messaging config is unreadable; refusing to overwrite it"
            )
        existing_adapters = existing.get("adapters")
        if not isinstance(existing_adapters, dict):
            existing_adapters = {}

        adapters_data: dict[str, Any] = {}
        for platform, adapter in self.adapters.items():
            existing_entry = existing_adapters.get(platform.value)
            if platform not in self._adapters_dirty:
                if isinstance(existing_entry, dict):
                    preserved = dict(existing_entry)
                    # N4: set_transport changes only the transport field; keep
                    # the other process's credentials and update the transport
                    # only when this process actually changed it.
                    if (
                        platform in self._transports_dirty
                        and platform in self._transports
                    ):
                        preserved["transport"] = self._transports[platform]
                    adapters_data[platform.value] = preserved
                    continue
                if existing_ok:
                    # N28: another process removed this integration. Keep the
                    # cached adapter in memory, but do not resurrect it on disk
                    # when this process next saves a registry change.
                    continue
            entry = self._adapter_config_entry(platform, adapter)
            if entry is not None:
                adapters_data[platform.value] = entry
        for platform_str, entry in existing_adapters.items():
            try:
                platform = Platform(platform_str)
            except ValueError:
                continue
            if platform in self._adapters_dirty or platform in self.adapters:
                continue
            if isinstance(entry, dict):
                preserved = dict(entry)
                if platform in self._transports_dirty and platform in self._transports:
                    preserved["transport"] = self._transports[platform]
                adapters_data[platform_str] = preserved

        # Preserve unknown keys (and unknown settings keys) another version or
        # process may have written; only the known fields are replaced.
        data: dict[str, Any] = dict(existing) if existing_ok else {}
        existing_settings = existing.get("settings")
        settings_data = (
            dict(existing_settings)
            if isinstance(existing_settings, dict)
            else {}
        )
        settings_data.update(
            {
                "auto_register": self._auto_register,
                "heartbeat_interval": self._heartbeat_interval,
            }
        )
        data.update(
            {
                "registered_chats": {
                    p.value: list(ids)
                    for p, ids in self._registered_chats.items()
                },
                "owner_chats": {
                    p.value: cid for p, cid in self._owner_chat_ids.items()
                },
                "allowed_senders": {
                    key: sorted(values)
                    for key, values in self._allowed_senders.items()
                },
                "pairers": dict(self._chat_pairers),
                "settings": settings_data,
                "adapters": adapters_data,
            }
        )

        # This file holds a bot token, a Twilio auth token, and the webhook
        # secret. Write it atomically and make it owner-only. N4: per-pid temp
        # name so two processes cannot clobber one shared temp file.
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self._config_path.parent)
        temporary = self._config_path.with_name(
            f"{self._config_path.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        restrict_to_owner(temporary)
        replace_file(temporary, self._config_path)
        # The saved adapters now match disk; later registry-only saves should
        # preserve whatever another process writes after this point.
        self._adapters_dirty.clear()
        self._transports_dirty.clear()

    def _update_config(self, mutate: Callable[[], Any]) -> Any:
        """Reload authorization, mutate, and save under one OS lock (N4)."""

        lock_path = self._config_path.with_name(self._config_path.name + ".lock")
        with _file_lock(lock_path):
            self._reload_authorization()
            if self._config_path.exists() and not self._read_config_data()[1]:
                raise RuntimeError(
                    "messaging config is unreadable; refusing to overwrite it"
                )
            result = mutate()
            self._save_config()
            return result

    def configure_telegram(
        self, bot_token: str, webhook_secret: str | None = None
    ) -> None:
        """Set up the Telegram adapter, generating a webhook secret if absent."""
        bot_token = str(bot_token or "").strip()
        old = self.adapters.get(Platform.TELEGRAM)
        existing = getattr(old, "webhook_secret", "") if old else ""
        secret = webhook_secret if webhook_secret is not None else existing
        secret = str(secret or "").strip() or secrets.token_urlsafe(32)
        previous: dict[str, Any] = {}

        def mutate() -> None:
            nonlocal previous
            previous = self._fresh_adapter_entry(Platform.TELEGRAM)
            self.adapters[Platform.TELEGRAM] = TelegramAdapter(
                bot_token=bot_token,
                webhook_secret=secret,
            )
            # Setup chooses the active transport; until then polling is the safe
            # default and never conflicts with a stale webhook.
            self._transports[Platform.TELEGRAM] = "polling"
            self._adapters_dirty.add(Platform.TELEGRAM)
            self._transports_dirty.add(Platform.TELEGRAM)

        self._update_config(mutate)
        # N3: a new bot token has a new update_id sequence. Compare with the
        # fresh disk value so a stale process re-saving the same token does not
        # reset the active poller's watermark.
        old_token = str(previous.get("bot_token") or "")
        if old_token != bot_token:
            reset_poll_watermark(Platform.TELEGRAM)

    def configure_whatsapp(
        self, account_sid: str, auth_token: str, from_number: str
    ) -> None:
        """Set up the WhatsApp adapter (Twilio backend)."""
        account_sid = str(account_sid or "").strip()
        auth_token = str(auth_token or "").strip()
        from_number = str(from_number or "").strip()
        previous: dict[str, Any] = {}

        def mutate() -> None:
            nonlocal previous
            previous = self._fresh_adapter_entry(Platform.WHATSAPP)
            self.adapters[Platform.WHATSAPP] = WhatsAppAdapter(
                account_sid=account_sid,
                auth_token=auth_token,
                from_number=from_number,
            )
            self._transports[Platform.WHATSAPP] = "webhook"
            self._adapters_dirty.add(Platform.WHATSAPP)
            self._transports_dirty.add(Platform.WHATSAPP)

        self._update_config(mutate)
        old_was_green = (
            previous.get("backend") == "green_api"
            or bool(previous.get("instance_id"))
        )
        if old_was_green:
            reset_poll_watermark(Platform.WHATSAPP)

    def configure_whatsapp_green(
        self, instance_id: str, api_token: str, owner_phone: str = "",
    ) -> None:
        """Set up WhatsApp via Green API (free, QR scan). Dead easy."""
        instance_id = str(instance_id or "").strip()
        api_token = str(api_token or "").strip()
        owner_phone = str(owner_phone or "").strip()
        previous: dict[str, Any] = {}

        def mutate() -> None:
            nonlocal previous
            previous = self._fresh_adapter_entry(Platform.WHATSAPP)
            adapter = WhatsAppGreenAPIAdapter(
                instance_id=instance_id,
                api_token=api_token,
                owner_phone=owner_phone,
            )
            self.adapters[Platform.WHATSAPP] = adapter
            self._transports[Platform.WHATSAPP] = "polling"
            self._adapters_dirty.add(Platform.WHATSAPP)
            self._transports_dirty.add(Platform.WHATSAPP)
            # Auto-register the owner's chat if provided. The config lock
            # already reloaded other processes' pairings.
            if owner_phone:
                digits = "".join(c for c in owner_phone if c.isdigit())
                chat_id = f"{digits}@c.us"
                self._registered_chats[Platform.WHATSAPP].add(chat_id)
                self._owner_chat_ids[Platform.WHATSAPP] = chat_id

        self._update_config(mutate)
        # N3: a new Green API instance has a new receipt_id sequence.
        old_instance = str(previous.get("instance_id") or "")
        if old_instance != instance_id:
            reset_poll_watermark(Platform.WHATSAPP)

    def configure_webhook(self, webhook_url: str, secret: str = "") -> None:
        """Set up the generic webhook adapter."""
        webhook_url = str(webhook_url or "").strip()
        secret = str(secret or "").strip()
        if not is_valid_webhook_url(webhook_url):
            raise ValueError(
                "Webhook URL must be an absolute http:// or https:// URL"
            )

        def mutate() -> None:
            self.adapters[Platform.WEBHOOK] = WebhookAdapter(
                webhook_url=webhook_url, secret=secret,
            )
            self._transports[Platform.WEBHOOK] = "webhook"
            self._adapters_dirty.add(Platform.WEBHOOK)
            self._transports_dirty.add(Platform.WEBHOOK)

        self._update_config(mutate)

    def set_transport(self, platform: Platform, transport: str) -> None:
        """Persist the transport selected by setup."""

        if transport not in {"polling", "webhook"}:
            raise ValueError(f"Unsupported transport: {transport}")

        def mutate() -> None:
            self._transports[platform] = transport
            self._transports_dirty.add(platform)

        self._update_config(mutate)

    def remove_platform(self, platform: Platform) -> Any | None:
        """Remove one integration and its registry entries atomically (N4)."""

        def mutate() -> Any | None:
            adapter = self.adapters.pop(platform, None)
            had_disk = False
            if adapter is None:
                try:
                    data = json.loads(
                        self._config_path.read_text(encoding="utf-8")
                    )
                    adapters = data.get("adapters") if isinstance(data, dict) else None
                    had_disk = isinstance(adapters, dict) and platform.value in adapters
                except (OSError, ValueError):
                    had_disk = False
            self._registered_chats[platform] = set()
            self._owner_chat_ids.pop(platform, None)
            prefix = f"{platform.value}:"
            self._allowed_senders = {
                key: value
                for key, value in self._allowed_senders.items()
                if not key.startswith(prefix)
            }
            self._chat_pairers = {
                key: value
                for key, value in self._chat_pairers.items()
                if not key.startswith(prefix)
            }
            self._model_pending = {
                key: value
                for key, value in self._model_pending.items()
                if not key.startswith(prefix)
            }
            self._transports.pop(platform, None)
            self._adapters_dirty.add(platform)
            self._transports_dirty.add(platform)
            return adapter if adapter is not None else (True if had_disk else None)

        return self._update_config(mutate)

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

        def mutate() -> None:
            self._registered_chats[platform].add(chat_id)
            # First chat registered on a platform becomes the owner
            if platform not in self._owner_chat_ids:
                self._owner_chat_ids[platform] = chat_id

        # Audit finding 9 + N4: reload and save under one lock so a save from
        # this process cannot clobber chats another process paired.
        self._update_config(mutate)

    def unregister_chat(self, platform: Platform, chat_id: str) -> None:
        """Stop sending notifications to a chat."""

        def mutate() -> None:
            key = f"{platform.value}:{chat_id}"
            self._allowed_senders.pop(key, None)
            self._chat_pairers.pop(key, None)
            self._registered_chats[platform].discard(chat_id)
            if self._owner_chat_ids.get(platform) == chat_id:
                self._owner_chat_ids.pop(platform, None)
                replacement = sorted(self._registered_chats[platform])[:1]
                if replacement:
                    self._owner_chat_ids[platform] = replacement[0]

        self._update_config(mutate)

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
        def mutate() -> None:
            key = f"{platform.value}:{chat_id}"
            self._allowed_senders.setdefault(key, set()).add(str(user_id))

        self._update_config(mutate)

    def remove_allowed_sender(self, platform: Platform, chat_id: str, user_id: str) -> bool:
        def mutate() -> bool:
            key = f"{platform.value}:{chat_id}"
            allowed = self._allowed_senders.get(key, set())
            changed = str(user_id) in allowed
            allowed.discard(str(user_id))
            return changed

        return bool(self._update_config(mutate))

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
        elif (
            platform != Platform.WEBHOOK
            and sender_id
            and not is_group
            and str(sender_id) != str(chat_id)
        ):
            # Generic webhooks are authenticated by their signature, not by a
            # sender id. Their documented payload has sender != chat_id, so
            # requiring equality here blocked pairing completely (N24).
            return False
        if self.pairing_full(platform, chat_id):
            return False
        if not consume_pair_code(code):
            return False
        self.register_chat(platform, chat_id)
        if is_group and sender_id:
            def mutate() -> None:
                key = f"{platform.value}:{chat_id}"
                self._allowed_senders.setdefault(key, set()).add(str(sender_id))
                self._chat_pairers[key] = str(sender_id)

            self._update_config(mutate)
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
                "webhook_url",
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
            if not adapter_error:
                adapter_error = str(
                    getattr(adapter, "_last_api_error", "") or ""
                )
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

    def _clear_shared_approval(self, code: str) -> None:
        path = _approvals_path()
        key = str(code).strip().lower()
        try:
            with _file_lock(path.with_name(path.name + ".lock")):
                data = _load_approval_entries(path, time.time())
                if key in data:
                    data.pop(key, None)
                    _save_approval_entries(path, data)
        except (OSError, TimeoutError):
            pass

    def cancel_daemon_approval(self, code: str) -> None:
        """Forget one pending approval locally and in the shared store."""

        key = str(code).strip().lower()
        self._daemon_approvals.pop(key, None)
        self._clear_shared_approval(key)

    def register_daemon_approval(
        self,
        platform: str,
        chat_id: str,
        *,
        timeout: float = 600.0,
    ) -> tuple[str, threading.Event, dict[str, Any]]:
        """C2: register one pending approval and return its code.

        N29: the approval reply may arrive in the web process (Telegram
        webhooks, Twilio WhatsApp) while the daemon waits for it. The pending
        entry is also stored in a shared owner-only file so the web process
        can record the decision and the daemon can wake and read it.
        """

        now = time.time()
        for key in list(self._daemon_approvals):
            if float(self._daemon_approvals[key].get("expires", 0)) <= now:
                self._daemon_approvals.pop(key, None)
        # Keep approval codes unique among pending prompts in all processes.
        code = secrets.token_hex(2)
        while code in self._daemon_approvals:
            code = secrets.token_hex(2)
        expires = now + max(1.0, float(timeout))
        path = _approvals_path()
        try:
            with _file_lock(path.with_name(path.name + ".lock")):
                data = _load_approval_entries(path, now)
                attempts = 0
                while (code in data or code in self._daemon_approvals) and attempts < 1000:
                    code = secrets.token_hex(2)
                    attempts += 1
                if code not in data:
                    data[code] = {
                        "platform": str(platform),
                        "chat_id": str(chat_id),
                        "approved": None,
                        "expires": expires,
                    }
                    _save_approval_entries(path, data)
        except (OSError, TimeoutError):
            pass
        state: dict[str, Any] = {
            "platform": str(platform),
            "chat_id": str(chat_id),
            "approved": False,
            "expires": expires,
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
        key = str(code).strip().lower()
        state = self._daemon_approvals.get(key)
        if state is not None:
            if time.time() > float(state.get("expires", 0)):
                self.cancel_daemon_approval(key)
                return None
            if (
                str(state.get("platform")) != str(platform)
                or str(state.get("chat_id")) != str(chat_id)
            ):
                return None
            state["approved"] = bool(approved)
            self._daemon_approvals.pop(key, None)
            self._clear_shared_approval(key)
            event = state.get("event")
            if isinstance(event, threading.Event):
                event.set()
            return bool(approved)
        # N29: approval was registered by the daemon process; record the
        # decision in the shared store for the waiting daemon to claim.
        path = _approvals_path()
        try:
            with _file_lock(path.with_name(path.name + ".lock")):
                data = _load_approval_entries(path, time.time())
                entry = data.get(key)
                if not isinstance(entry, dict):
                    return None
                if (
                    str(entry.get("platform")) != str(platform)
                    or str(entry.get("chat_id")) != str(chat_id)
                ):
                    return None
                if entry.get("approved") is not None:
                    return None
                entry["approved"] = bool(approved)
                data[key] = entry
                _save_approval_entries(path, data)
                return bool(approved)
        except (OSError, TimeoutError):
            return None

    def wait_daemon_approval(
        self,
        code: str,
        event: threading.Event,
        state: dict[str, Any],
        timeout: float,
    ) -> bool | None:
        """Wait for an approval: True yes, False no, None timeout."""

        key = str(code).strip().lower()
        deadline = time.time() + max(0.0, float(timeout))
        path = _approvals_path()
        while True:
            if event.is_set():
                self.cancel_daemon_approval(key)
                return bool(state.get("approved"))
            decision: bool | None = None
            try:
                with _file_lock(path.with_name(path.name + ".lock")):
                    data = _load_approval_entries(path, time.time())
                    entry = data.get(key)
                    if (
                        isinstance(entry, dict)
                        and entry.get("approved") is not None
                        and str(entry.get("platform")) == str(state.get("platform"))
                        and str(entry.get("chat_id")) == str(state.get("chat_id"))
                    ):
                        decision = bool(entry.get("approved"))
                        data.pop(key, None)
                        _save_approval_entries(path, data)
            except (OSError, TimeoutError):
                decision = None
            if decision is not None:
                state["approved"] = decision
                event.set()
                self._daemon_approvals.pop(key, None)
                return decision
            remaining = deadline - time.time()
            if remaining <= 0:
                self.cancel_daemon_approval(key)
                return None
            if event.wait(min(0.25, remaining)):
                self.cancel_daemon_approval(key)
                return bool(state.get("approved"))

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
                "/stop — Unpair this chat"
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
                    sent = await tg.send_with_buttons(
                        chat_id=msg.chat_id, text=welcome, buttons=buttons,
                    )
                    if sent:
                        return None  # Already sent
            return welcome

        if text == "/stop":
            self.unregister_chat(msg.platform, msg.chat_id)
            # N37: /start is refused for an unpaired chat (pairing is the only
            # way in), so do not tell the user to send it.
            return (
                "👋 This chat is no longer paired and will not receive "
                "notifications.\n\n"
                "To pair it again, run `unboundcode messaging pair` on the "
                "machine hosting the agent, then send `/pair <code>` here."
            )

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
                # N10: history is keyed by platform + chat so two platforms
                # with the same numeric chat id cannot share a transcript.
                self._message_handler.clear_history(
                    f"{msg.platform.value}:{msg.chat_id}"
                )
            return "🧹 Chat history cleared. Fresh start!"

        if text == "/status":
            from unboundcode.autonomous.daemon import AgentDaemon
            status = AgentDaemon.read_status()
            if not status:
                return (
                    "⚪ Agent daemon is *not running*.\n\n"
                    "Start it with `unboundcode agent start`"
                )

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

        if text == "/task" or text.startswith("/task "):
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

                # N55: /task starts a full agent run, so it shares the same
                # per-chat and total model-work rate limits as free-form chat.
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

def _utf16_length(text: str) -> int:
    """Length in UTF-16 code units, which is how Telegram counts characters."""

    return len(text.encode("utf-16-le")) // 2


def _split_message(text: str, max_len: int = 4000) -> list[str]:
    """Split a long message into chunks, trying to break at newlines.

    N59: the limit is measured in UTF-16 code units, so emoji pairs cannot
    make a Telegram chunk exceed its 4096 limit. Only the single break
    character is removed; indentation on the next line is kept so code blocks
    stay readable.
    """

    max_len = max(2, int(max_len))
    if _utf16_length(text) <= max_len:
        return [text]

    chunks: list[str] = []
    while text:
        if _utf16_length(text) <= max_len:
            chunks.append(text)
            break

        units = 0
        end = 0
        for char in text:
            width = 2 if ord(char) > 0xFFFF else 1
            if units + width > max_len:
                break
            units += width
            end += 1
        if end <= 0:
            end = 1

        candidate = text[:end]
        break_at = candidate.rfind("\n")
        if break_at <= 0 or break_at < end // 2:
            break_at = candidate.rfind(" ")
        if break_at <= 0 or break_at < end // 2:
            break_at = end

        chunks.append(text[:break_at])
        remainder = text[break_at:]
        if remainder.startswith("\r\n"):
            remainder = remainder[2:]
        elif remainder[:1] in ("\n", " "):
            remainder = remainder[1:]
        text = remainder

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

    def __init__(
        self,
        max_history: int = 20,
        history_path: str | Path | None = None,
    ):
        self._histories: dict[str, list[dict[str, str]]] = {}
        self._chat_locks: dict[str, asyncio.Lock] = {}
        self._max_history = max_history
        self._provider = None
        self._provider_choice: tuple[str, str, str] | None = None
        # N10: optional persistence. Direct handler users/tests keep the old
        # in-memory behavior; Messenger passes a path next to messaging.json.
        self._history_path = (
            Path(history_path).expanduser() if history_path is not None else None
        )
        self._dirty_history: set[str] = set()
        self._cleared_history: set[str] = set()
        if self._history_path is not None:
            self._load_histories()

    def _load_histories(self) -> None:
        if self._history_path is None:
            return
        try:
            data = json.loads(self._history_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        for key, messages in data.items():
            if not isinstance(key, str) or not isinstance(messages, list):
                continue
            clean: list[dict[str, str]] = []
            for item in messages:
                if not isinstance(item, dict):
                    continue
                role = item.get("role")
                content = item.get("content")
                if role in ("user", "assistant") and isinstance(content, str):
                    clean.append({"role": role, "content": content})
            if clean:
                self._histories[key] = clean[-self._max_history * 2 :]

    def _save_histories(self) -> None:
        if self._history_path is None:
            return
        if not self._dirty_history and not self._cleared_history:
            return
        path = self._history_path
        try:
            with _file_lock(path.with_name(path.name + ".lock")):
                existing: dict[str, Any] = {}
                try:
                    loaded = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        existing = loaded
                except (OSError, ValueError):
                    pass
                for key in self._cleared_history:
                    existing.pop(key, None)
                for key in self._dirty_history:
                    existing[key] = self._histories.get(key, [])
                path.parent.mkdir(parents=True, exist_ok=True)
                restrict_dir_to_owner(path.parent)
                temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
                temporary.write_text(json.dumps(existing), encoding="utf-8")
                restrict_to_owner(temporary)
                replace_file(temporary, path)
            self._dirty_history.clear()
            self._cleared_history.clear()
        except (OSError, TimeoutError):
            # History persistence is best effort; a failed write must not
            # break the chat turn.
            pass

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

    @staticmethod
    def _key(msg: IncomingMessage) -> str:
        # N10: platform + chat, not chat alone; two platforms can reuse an id.
        return f"{msg.platform.value}:{msg.chat_id}"

    async def __call__(self, msg: IncomingMessage) -> str | None:
        """Handle a free-form message by chatting with the LLM.

        Audit finding 13: Telegram dispatches messages concurrently, so two
        messages from one chat could interleave the shared history list
        (user, user, assistant, assistant) and break pair-trimming. A
        per-chat lock serializes one chat's turns; different chats still run
        in parallel.
        """
        key = self._key(msg)
        lock = self._chat_locks.setdefault(key, asyncio.Lock())
        async with lock:
            return await self._call_locked(msg, key)

    async def _call_locked(self, msg: IncomingMessage, key: str) -> str | None:
        provider = self._get_provider()
        history = self._get_history(key)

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
            self._dirty_history.add(key)
            self._save_histories()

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
        self._dirty_history.discard(chat_id)
        self._cleared_history.add(chat_id)
        self._save_histories()


def create_chat_handler(
    history_path: str | Path | None = None,
) -> TelegramChatHandler:
    """Create and return a chat handler instance."""
    return TelegramChatHandler(history_path=history_path)


# ── Singleton ───────────────────────────────────────────

_messenger: Messenger | None = None


def get_messenger() -> Messenger:
    """Get the global Messenger instance."""
    global _messenger
    if _messenger is None:
        _messenger = Messenger()
    return _messenger

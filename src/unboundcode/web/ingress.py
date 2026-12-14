"""Messaging webhook verification, replay protection, and dedupe.

Verification happens before a body is parsed. A signature is only trustworthy
against a configured public base URL, never against the request's ``Host``
header, so a spoofed Host cannot make a forged Twilio signature valid.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from typing import Any

REPLAY_TTL_SECONDS = 10 * 60
REPLAY_WINDOW_SECONDS = 300
CACHE_MAX_ENTRIES = 10_000


class BoundedCache:
    """A TTL cache with a hard entry cap.

    ``add`` reports ``full`` instead of evicting a live replay/dedupe entry.
    Callers turn that into a 429 rather than silently accepting unverifiable
    traffic or forgetting an entry that still protects against a replay.
    """

    def __init__(self, *, max_entries: int = CACHE_MAX_ENTRIES, ttl: float = REPLAY_TTL_SECONDS):
        self.max_entries = max_entries
        self.ttl = ttl
        self._entries: dict[str, float] = {}

    def _prune(self, now: float) -> None:
        expired = [key for key, expires in self._entries.items() if expires <= now]
        for key in expired:
            self._entries.pop(key, None)

    def add(self, key: str) -> str:
        now = time.time()
        self._prune(now)
        if key in self._entries:
            return "duplicate"
        if len(self._entries) >= self.max_entries:
            return "full"
        self._entries[key] = now + self.ttl
        return "new"

    def discard(self, key: str) -> None:
        self._entries.pop(key, None)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


REPLAY_CACHE = BoundedCache()
DEDUPE_CACHE = BoundedCache()


def _header(headers: Any, name: str) -> str:
    lowered = name.lower()
    try:
        value = headers.get(name) or headers.get(lowered)
    except AttributeError:
        value = None
    if value is None:
        return ""
    return str(value)


def constant_time_equal(left: str, right: str) -> bool:
    if not left or not right:
        return False
    return hmac.compare_digest(left.encode("utf-8"), right.encode("utf-8"))


def verify_telegram_secret(headers: Any, secret: str) -> bool:
    """Check Telegram's ``X-Telegram-Bot-Api-Secret-Token``."""

    if not secret:
        return False
    provided = _header(headers, "X-Telegram-Bot-Api-Secret-Token")
    return constant_time_equal(provided, secret)


def verify_twilio(
    *,
    url: str,
    params: dict[str, str],
    signature: str,
    auth_token: str,
    account_sid: str = "",
    expected_account_sid: str = "",
) -> bool:
    """Twilio's documented HMAC-SHA1 over the URL and sorted form pairs."""

    if not auth_token or not signature:
        return False
    if expected_account_sid and account_sid != expected_account_sid:
        return False
    combined = url + "".join(f"{key}{params[key]}" for key in sorted(params))
    digest = hmac.new(
        auth_token.encode("utf-8"),
        combined.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    import base64

    expected = base64.b64encode(digest).decode("ascii")
    return constant_time_equal(expected, signature)


def sign_generic(secret: str, timestamp: int, body: bytes) -> str:
    digest = hmac.new(
        secret.encode("utf-8"),
        str(timestamp).encode("ascii") + b"." + body,
        hashlib.sha256,
    ).hexdigest()
    return f"t={timestamp},v1={digest}"


def verify_generic(
    headers: Any,
    raw_body: bytes,
    secret: str,
    *,
    now: float | None = None,
) -> tuple[bool, str]:
    """Verify ``t=<unix>,v1=<hex>`` within a 300 s window."""

    if not secret:
        return False, "UNAUTHORIZED"
    header = _header(headers, "X-UnboundCode-Signature")
    if not header:
        return False, "UNAUTHORIZED"
    parts: dict[str, str] = {}
    for part in header.split(","):
        key, _, value = part.strip().partition("=")
        if key:
            parts[key.strip()] = value.strip()
    try:
        timestamp = int(parts.get("t", ""))
    except ValueError:
        return False, "UNAUTHORIZED"
    provided = parts.get("v1", "")
    if len(provided) != 64:
        return False, "UNAUTHORIZED"
    current = time.time() if now is None else now
    if abs(current - timestamp) > REPLAY_WINDOW_SECONDS:
        return False, "UNAUTHORIZED"
    expected = hmac.new(
        secret.encode("utf-8"),
        str(timestamp).encode("ascii") + b"." + raw_body,
        hashlib.sha256,
    ).hexdigest()
    if not constant_time_equal(expected, provided.lower()):
        return False, "UNAUTHORIZED"
    return True, ""


def replay_key(provider: str, signature: str, timestamp: str) -> str:
    return f"{provider}:{signature}:{timestamp}"


def reset_caches() -> None:
    """Test helper: clear replay, dedupe, and chat limits."""

    REPLAY_CACHE.clear()
    DEDUPE_CACHE.clear()

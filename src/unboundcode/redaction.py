"""Model-context secret redaction and the temporary reveal switch (H6)."""

from __future__ import annotations

import time

_reveal_until: float = 0.0


def reveal_secrets(seconds: int = 60) -> int:
    """Hide high-confidence redaction in model context for a short time."""

    global _reveal_until
    duration = max(1, min(int(seconds), 3600))
    _reveal_until = max(_reveal_until, time.time() + duration)
    return duration


def reveal_remaining() -> int:
    return max(0, int(_reveal_until - time.time()))


def redact_context(text: str) -> str:
    """Redact vendor keys unless the user temporarily revealed secrets."""

    if time.time() < _reveal_until:
        return text
    from unboundcode.memstore.secrets import redact_high_confidence

    return redact_high_confidence(text)

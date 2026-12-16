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


def _redact_value_high_confidence(value: object) -> object:
    if isinstance(value, str):
        return redact_context(value)
    if isinstance(value, list):
        return [_redact_value_high_confidence(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value_high_confidence(item) for item in value)
    if isinstance(value, dict):
        return {
            key: _redact_value_high_confidence(item) for key, item in value.items()
        }
    return value


def redact_messages_for_model(messages: list[object]) -> list[object]:
    """Copy messages with high-confidence vendor secrets removed (H6).

    Handles both provider Message objects and plain dict messages.
    """

    result: list[object] = []
    for message in messages:
        if isinstance(message, dict):
            updated = dict(message)
            if "content" in updated:
                updated["content"] = _redact_value_high_confidence(
                    updated["content"]
                )
            if updated.get("tool_calls"):
                updated["tool_calls"] = _redact_value_high_confidence(
                    updated["tool_calls"]
                )
            result.append(updated)
            continue
        content = getattr(message, "content", None)
        tool_calls = getattr(message, "tool_calls", None)
        updates: dict[str, object] = {}
        if isinstance(content, str):
            redacted = redact_context(content)
            if redacted != content:
                updates["content"] = redacted
        elif content is not None:
            redacted_content = _redact_value_high_confidence(content)
            if redacted_content != content:
                updates["content"] = redacted_content
        if tool_calls:
            redacted_calls = _redact_value_high_confidence(tool_calls)
            if redacted_calls != tool_calls:
                updates["tool_calls"] = redacted_calls
        if updates and hasattr(message, "model_copy"):
            result.append(message.model_copy(update=updates))
        else:
            result.append(message)
    return result

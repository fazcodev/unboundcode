"""Provider error handling: invalid-parameter retry and short messages."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from unboundcode.config import ProviderConfig
from unboundcode.providers.llm import (
    Message,
    Provider,
    describe_provider_error,
    is_invalid_parameter_error,
)

OPENROUTER_400 = (
    'litellm.BadRequestError: OpenrouterException - {"error":{"message":'
    '"Provider returned error","code":400,"metadata":{"raw":"{\\"error\\":'
    '{\\"code\\":null,\\"message\\":\\"The request contains invalid parameters.'
    ' Check the request body for any errors or inconsistencies.\\",'
    '\\"param\\":null,\\"type\\":\\"invalid_request_error\\"}}",'
    '"provider_name":"Meta","is_byok":false}},"user_id":"user_1"}'
)


def _answer() -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="ok", tool_calls=None),
                finish_reason="stop",
            )
        ],
        usage=None,
    )


@pytest.mark.asyncio
async def test_chat_retries_without_optional_parameters_on_invalid_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenRouter can route the same id to a stricter upstream on retry."""

    calls: list[dict[str, Any]] = []

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        calls.append(dict(kwargs))
        if len(calls) == 1:
            raise RuntimeError(OPENROUTER_400)
        return _answer()

    monkeypatch.setattr("litellm.acompletion", fake_acompletion)
    provider = Provider("openai")
    provider.config = ProviderConfig(model="gpt-5")
    provider.reasoning_effort = "high"

    response = await provider.chat([Message(role="user", content="hi")])

    assert response.content == "ok"
    assert len(calls) == 2
    assert calls[0]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in calls[1]
    assert "temperature" not in calls[1]
    # The user's question still reaches the model.
    assert calls[1]["messages"][0]["content"] == "hi"


def test_describe_provider_error_keeps_the_cause_and_hides_the_payload() -> None:
    error = RuntimeError(OPENROUTER_400)
    text = describe_provider_error(error)

    assert is_invalid_parameter_error(error)
    assert "HTTP 400" in text
    assert "request parameters" in text.lower()
    assert "user_id" not in text
    assert len(text) < 250


def test_describe_provider_error_names_a_rate_limit() -> None:
    error = RuntimeError(
        "litellm.RateLimitError: meta/muse-ember-1.1:free is temporarily "
        "rate-limited upstream. Please retry shortly, or add your own "
        "provider key to use your own limits."
    )
    text = describe_provider_error(error)

    assert "rate-limited" in text
    assert "retry" in text.lower()
    assert "provider key" in text


def test_describe_provider_error_keeps_a_short_plain_error() -> None:
    assert describe_provider_error(RuntimeError("connection reset")) == (
        "connection reset"
    )

"""Model provider abstraction using LiteLLM."""

import json
import uuid
from typing import Any, AsyncIterator

import litellm
from pydantic import BaseModel

from unboundcode.config import ProviderConfig, get_settings
from unboundcode.reasoning import supports_effort_level
from unboundcode.usage import get_usage_tracker

# LiteLLM prints a red "Provider List: ..." banner to stdout whenever it cannot
# map a model id to a provider, then raises. Every caller here treats an
# unresolved id as "no capability data", so the banner is noise that reads like
# a failure in the middle of a chat. Debug output stays off process-wide;
# UnboundCode does its own logging.
litellm.suppress_debug_info = True


class Message(BaseModel):
    """A message in the conversation."""

    role: str  # system, user, assistant, tool
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    # Internal marker for the turn whose memory part is embedded in content.
    # Provider.chat builds its own dicts and never serializes this field.
    memory_turn: int | None = None
    # Zero-based index in the persisted session, or None for a message that
    # exists only in memory. A compaction cut may only start at a message
    # with a seq. Provider.chat never serializes this field.
    seq: int | None = None


class ToolDefinition(BaseModel):
    """Definition of a tool that can be called by the LLM."""

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema


class ToolCall(BaseModel):
    """A tool call requested by the LLM."""

    id: str
    name: str
    arguments: dict[str, Any]


class LLMResponse(BaseModel):
    """Response from the LLM."""

    content: str | None = None
    # Provider-native reasoning/thinking text, when the model exposes it.
    reasoning: str | None = None
    tool_calls: list[ToolCall] = []
    finish_reason: str | None = None
    usage: dict[str, int] = {}


def is_invalid_parameter_error(error: BaseException) -> bool:
    """The provider rejected the request body itself (HTTP 400), not the model."""

    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "invalid parameters",
            "invalid_request_error",
            "invalid request parameters",
        )
    )


def _upstream_message(error: BaseException) -> str:
    """The provider's own ``message`` field, when the payload carries one."""

    text = str(error)
    start = text.find("{")
    if start < 0:
        return ""
    try:
        payload = json.loads(text[start:])
    except (TypeError, ValueError):
        return ""
    if not isinstance(payload, dict):
        return ""
    body = payload.get("error") if isinstance(payload.get("error"), dict) else payload
    message = body.get("message") if isinstance(body, dict) else None
    return " ".join(str(message).split()) if message else ""


def describe_provider_error(error: BaseException) -> str:
    """Short, actionable text for a provider failure.

    LiteLLM copies the entire upstream JSON into the exception text. Showing
    all of it buries the cause and fills the chat with a raw payload, so keep
    the cause and the next step.
    """

    text = " ".join(str(error).split())
    lowered = text.lower()
    if "rate-limited" in lowered or "rate limited" in lowered:
        return (
            "The model is rate-limited upstream. Retry shortly, pick another "
            "model, or add your own provider key."
        )
    if is_invalid_parameter_error(error):
        detail = _upstream_message(error)
        if detail:
            if len(detail) > 200:
                detail = detail[:197].rstrip() + "..."
            return (
                "The provider rejected the request parameters (HTTP 400): "
                f"{detail}"
            )
        return (
            "The provider rejected the request parameters (HTTP 400). Retry, "
            "or pick another model if it happens again."
        )
    if any(
        marker in lowered
        for marker in (
            "maximum context length",
            "context_length_exceeded",
            "prompt is too long",
            "too many tokens",
        )
    ):
        return "The request is larger than the model context window. Run /compaction."
    # LiteLLM puts a machine prefix before the first JSON object; that prefix
    # names the error class without repeating the payload.
    headline = text.split("{", 1)[0].strip(" -:")
    if headline:
        text = headline
    if len(text) > 300:
        text = text[:297].rstrip() + "..."
    return text


class Provider:
    """LLM provider abstraction using LiteLLM."""

    def __init__(self, provider_name: str | None = None):
        """Initialize the provider.

        Args:
            provider_name: Name of the provider to use. If None, uses default.
        """
        settings = get_settings()
        self.provider_name = provider_name or settings.default_provider

        if self.provider_name not in settings.providers:
            # A custom provider added this session is already in config.yaml but
            # not in the cached Settings; read its entry rather than silently
            # calling Gemini with the custom key.
            from unboundcode.onboarding import provider_info

            info = provider_info(self.provider_name)
            if info:
                self.config = ProviderConfig(
                    model=str(info.get("default_model") or ""),
                    base_url=info.get("base_url") or None,
                    provider="openai" if info.get("custom") else None,
                )
            else:
                # Create a default Gemini config if no providers configured
                self.config = ProviderConfig(
                    model="gemini/gemini-2.0-flash",
                    api_key=None,  # Will use GEMINI_API_KEY env var
                )
        else:
            # N4: keep the provider key off the shared settings object so a
            # later save_config() never writes it into config.yaml.
            self.config = settings.providers[self.provider_name].model_copy()

        # Usage tracking context (set by caller)
        self._session_id: str | None = None
        self._task_id: str | None = None
        self._request_type: str = "chat"
        # Set by a model picker or a chat command when the model accepts it.
        # Empty means "use the model default" and sends no parameter.
        self.reasoning_effort: str | None = None

    def _get_model_name(self) -> str:
        """Get the full model name for LiteLLM."""
        model = self.config.model
        route = str(self.config.provider or "").strip()

        # A custom endpoint names the LiteLLM route it speaks (normally
        # ``openai``) and supplies its own base_url. Prefix the id so LiteLLM
        # never guesses a different provider from the model name.
        if route and route != "ollama":
            return model if model.startswith(f"{route}/") else f"{route}/{model}"

        # LiteLLM requires provider prefix for some models
        if self.config.provider == "ollama" or self.provider_name == "ollama":
            return model if model.startswith("ollama/") else f"ollama/{model}"
        elif self.provider_name == "gemini" and not model.startswith("gemini/"):
            return f"gemini/{model}"
        elif self.provider_name == "anthropic" and not model.startswith("anthropic/"):
            return f"anthropic/{model}"
        elif self.provider_name == "openrouter" and not model.startswith("openrouter/"):
            # The model picker lists ids with the provider prefix stripped, so a
            # saved pick (or a typed custom id) arrives bare. LiteLLM routes on
            # the first path segment: without this it treats the id as OpenAI
            # and sends the OpenRouter key to the wrong endpoint.
            return f"openrouter/{model}"
        elif self.provider_name == "openai":
            return model  # OpenAI is the default

        # Everything else in the catalog declares its routing prefix (deepseek/,
        # groq/, together_ai/, fireworks_ai/, ...).
        from unboundcode.onboarding import provider_info

        prefix = str(provider_info(self.provider_name).get("prefix") or "")
        if prefix and not model.startswith(prefix):
            return f"{prefix}{model}"
        return model

    def _build_tools(self, tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        """Convert tool definitions to OpenAI-compatible format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in tools
        ]

    def _message_dicts(self, messages: list[Message]) -> list[dict[str, Any]]:
        """Convert messages to the OpenAI-compatible wire format."""

        message_dicts = []
        for msg in messages:
            msg_dict: dict[str, Any] = {"role": msg.role}

            # Always include content for assistant messages (even if empty)
            if msg.role == "assistant":
                msg_dict["content"] = msg.content or ""
            elif msg.content is not None:
                msg_dict["content"] = msg.content

            if msg.tool_calls:
                msg_dict["tool_calls"] = msg.tool_calls
            if msg.tool_call_id:
                msg_dict["tool_call_id"] = msg.tool_call_id
            if msg.name:
                msg_dict["name"] = msg.name
            message_dicts.append(msg_dict)
        return message_dicts

    def _request_kwargs(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None,
        temperature: float,
        reasoning_effort: str | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        """Build the LiteLLM request shared by chat and streaming.

        No ``max_tokens`` is ever sent: output length is the model's own
        concern (a cap starves reasoning models — their thinking counts
        against it — and trips affordability pre-flights that reserve
        ``price x cap`` upfront).
        """

        kwargs: dict[str, Any] = {
            "model": self._get_model_name(),
            "messages": self._message_dicts(messages),
            "temperature": temperature,
        }

        effort = (
            reasoning_effort if reasoning_effort is not None else self.reasoning_effort
        )
        # Smart routing can swap the model after the effort was chosen. Only
        # send the parameter when the model actually being called accepts it.
        if effort and supports_effort_level(
            self.config.model, self.provider_name, effort
        ):
            kwargs["reasoning_effort"] = effort
            if self.provider_name == "openrouter":
                # LiteLLM's installed table lists only a few OpenRouter ids, so
                # it rejects the parameter for the rest. OpenRouter itself
                # accepts reasoning_effort for every model that publishes it.
                kwargs["allowed_openai_params"] = ["reasoning_effort"]

        if tools:
            kwargs["tools"] = self._build_tools(tools)

        if self.config.api_key:
            kwargs["api_key"] = self.config.api_key

        if self.config.base_url:
            kwargs["base_url"] = self.config.base_url

        if stream:
            kwargs["stream"] = True
            if self.provider_name == "openai":
                # OpenAI only reports token usage on a stream when asked;
                # LiteLLM's other providers include it in their final chunk.
                kwargs["stream_options"] = {"include_usage": True}

        return kwargs

    def _record_usage(self, usage: dict[str, int]) -> None:
        """Record token usage without ever failing the request."""

        try:
            tracker = get_usage_tracker()
            tracker.record(
                model=self._get_model_name(),
                provider=self.provider_name,
                prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                total_tokens=int(usage.get("total_tokens", 0) or 0),
                session_id=self._session_id,
                task_id=self._task_id,
                request_type=self._request_type,
            )
        except Exception:
            pass  # Never let tracking break the agent

    @staticmethod
    def _reasoning_text(value: Any) -> str:
        """Extract reasoning text from a message/delta across providers."""

        if isinstance(value, str):
            return value
        for attribute in ("reasoning_content", "reasoning", "thinking"):
            text = getattr(value, attribute, None)
            if isinstance(text, str) and text:
                return text
        blocks = getattr(value, "thinking_blocks", None)
        if isinstance(blocks, list):
            parts = [
                block.get("thinking")
                for block in blocks
                if isinstance(block, dict) and isinstance(block.get("thinking"), str)
            ]
            return "".join(parts)
        # Some LiteLLM providers keep reasoning in an extra/specific field.
        for container in (
            getattr(value, "provider_specific_fields", None),
            getattr(value, "model_extra", None),
        ):
            if not isinstance(container, dict):
                continue
            for key in ("reasoning_content", "reasoning", "thinking"):
                text = container.get(key)
                if isinstance(text, str) and text:
                    return text
        return ""

    @staticmethod
    def _usage_dict(usage: Any) -> dict[str, int]:
        if usage is None:
            return {}
        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        """Send a chat request to the LLM.

        Args:
            messages: List of messages in the conversation.
            tools: Optional list of tools the LLM can call.
            temperature: Sampling temperature.
            reasoning_effort: Optional one-call effort override. Defaults to
                the provider's setting; an empty value sends no parameter.

        Returns:
            LLMResponse with content and/or tool calls.
        """
        from unboundcode.redaction import redact_messages_for_model

        messages = redact_messages_for_model(list(messages))
        kwargs = self._request_kwargs(
            messages,
            tools,
            temperature,
            reasoning_effort=reasoning_effort,
        )

        # Make the request using LiteLLM with retry for empty responses
        max_retries = 3
        minimal_body_retried = False

        for attempt in range(max_retries):
            try:
                response = await litellm.acompletion(**kwargs)

                # Parse the response
                choice = response.choices[0]
                message = choice.message

                tool_calls = []
                if message.tool_calls:
                    from unboundcode.tools.repair import (
                        InvalidToolArguments,
                        parse_arguments,
                    )

                    for tc in message.tool_calls:
                        try:
                            arguments = parse_arguments(tc.function.arguments)
                        except InvalidToolArguments as error:
                            # The loop reports this as a tool error and gives the model
                            # one corrected retry; a malformed call never aborts a turn.
                            arguments = {"__invalid_json__": str(error)}
                        tool_calls.append(
                            ToolCall(
                                id=tc.id,
                                name=tc.function.name,
                                arguments=arguments,
                            )
                        )

                usage = self._usage_dict(getattr(response, "usage", None))
                self._record_usage(usage)

                return LLMResponse(
                    content=message.content,
                    reasoning=self._reasoning_text(message) or None,
                    tool_calls=tool_calls,
                    finish_reason=choice.finish_reason,
                    usage=usage,
                )
            except Exception as e:
                error_msg = str(e).lower()

                if not minimal_body_retried and is_invalid_parameter_error(e):
                    # OpenRouter routes a free model id to different upstreams.
                    # One may reject optional knobs (temperature, reasoning
                    # effort) that the previous one accepted. Retry once with
                    # the smallest body that still asks for tools, then let the
                    # caller report a real failure.
                    minimal_body_retried = True
                    for key in (
                        "temperature",
                        "reasoning_effort",
                        "allowed_openai_params",
                        "stream_options",
                    ):
                        kwargs.pop(key, None)
                    continue

                # Check for known Gemini/LiteLLM errors
                is_empty_error = any(x in error_msg for x in [
                    "empty", "must contain", "cannot both be empty"
                ])

                if is_empty_error and attempt < max_retries - 1:
                    # Remove tools on retry - this often fixes Gemini issues
                    if "tools" in kwargs:
                        del kwargs["tools"]
                    # Add small delay
                    import asyncio
                    await asyncio.sleep(0.5)
                    continue
                elif is_empty_error:
                    # On final attempt for empty error, return graceful response
                    return LLMResponse(
                        content=(
                            "I received an incomplete response from the AI model. "
                            "This sometimes happens with complex tool interactions. "
                            "Please try rephrasing your request or breaking it into "
                            "smaller steps."
                        ),
                        tool_calls=[],
                        finish_reason="error",
                        usage={},
                    )
                else:
                    # For other errors, raise them
                    raise

        # If we get here, return placeholder
        return LLMResponse(
            content="I encountered an issue processing your request. Please try again.",
            tool_calls=[],
            finish_reason="error",
            usage={},
        )

    async def stream_chat_events(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream reasoning, content, and accumulated tool calls.

        Yields ``reasoning_delta`` and ``content_delta`` events as text arrives,
        then one ``done`` event carrying a complete :class:`LLMResponse`.
        If streaming cannot start at all, the request falls back to the
        non-streaming path so a provider that rejects streamed tool calls still
        produces a usable answer.
        """

        from unboundcode.redaction import redact_messages_for_model

        messages = redact_messages_for_model(list(messages))
        kwargs = self._request_kwargs(
            messages,
            tools,
            temperature,
            reasoning_effort=reasoning_effort,
            stream=True,
        )

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_parts: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: dict[str, int] = {}
        emitted = False

        try:
            response = await litellm.acompletion(**kwargs)
            async for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = self._usage_dict(chunk_usage)

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                reasoning = self._reasoning_text(delta)
                if reasoning:
                    emitted = True
                    reasoning_parts.append(reasoning)
                    yield {"type": "reasoning_delta", "text": reasoning}

                piece = getattr(delta, "content", None)
                if piece:
                    emitted = True
                    content_parts.append(piece)
                    yield {"type": "content_delta", "text": piece}

                for tool_call in getattr(delta, "tool_calls", None) or []:
                    emitted = True
                    index = getattr(tool_call, "index", 0)
                    part = tool_parts.setdefault(
                        int(index or 0),
                        {"id": "", "name": "", "arguments": ""},
                    )
                    call_id = getattr(tool_call, "id", None)
                    if call_id:
                        part["id"] = call_id
                    function = getattr(tool_call, "function", None)
                    if function is not None:
                        name = getattr(function, "name", None)
                        if name:
                            part["name"] += name
                        arguments = getattr(function, "arguments", None)
                        if arguments:
                            part["arguments"] += arguments
        except Exception:
            if emitted:
                raise
            # Nothing reached the screen yet; a normal request is safe.
            response = await self.chat(
                messages=messages,
                tools=tools,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            yield {"type": "done", "response": response, "fallback": True}
            return

        tool_calls: list[ToolCall] = []
        from unboundcode.tools.repair import InvalidToolArguments, parse_arguments

        for index in sorted(tool_parts):
            part = tool_parts[index]
            name = part["name"].strip()
            if not name:
                continue
            try:
                arguments = parse_arguments(part["arguments"])
            except InvalidToolArguments as error:
                arguments = {"__invalid_json__": str(error)}
            tool_calls.append(
                ToolCall(
                    # A provider that omits ids would otherwise repeat call_0
                    # in every iteration, making results ambiguous.
                    id=part["id"] or f"call_{uuid.uuid4().hex[:12]}",
                    name=name,
                    arguments=arguments,
                )
            )

        self._record_usage(usage)
        yield {
            "type": "done",
            "response": LLMResponse(
                content="".join(content_parts) or None,
                reasoning="".join(reasoning_parts) or None,
                tool_calls=tool_calls,
                finish_reason=finish_reason,
                usage=usage,
            ),
        }

    async def stream_chat(
        self,
        messages: list[Message],
        tools: list[ToolDefinition] | None = None,
        temperature: float = 0.7,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream only the answer text (kept for existing callers)."""

        async for event in self.stream_chat_events(
            messages=messages,
            tools=tools,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
        ):
            if event.get("type") == "content_delta":
                yield event.get("text", "")
            elif event.get("type") == "done" and event.get("fallback"):
                # Only the non-streaming path lacks content deltas.
                response = event.get("response")
                fallback = getattr(response, "content", None)
                if fallback:
                    yield fallback

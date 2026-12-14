"""A routed fallback must call its model on the active provider."""

from __future__ import annotations

import asyncio
import io

from rich.console import Console

from unboundcode.agent import enhanced_loop as loop_module
from unboundcode.config import ContextConfig, ProviderConfig, Settings
from unboundcode.providers import LLMResponse
from unboundcode.routing.router import RoutingDecision, RoutingProfile
from unboundcode.routing.scorer import RequestTier, ScoringResult


class _PrimaryProvider:
    provider_name = "openrouter"
    reasoning_effort = None
    _session_id = "session-1"
    _task_id = None
    _request_type = "chat"

    def __init__(self) -> None:
        self.config = ProviderConfig(
            model="meta/muse-ember-1.1:free", api_key="openrouter-key"
        )
        self.calls = 0

    async def chat(self, messages, tools):
        self.calls += 1
        raise RuntimeError("primary model is unavailable")


class _FallbackProvider:
    instances: list[_FallbackProvider] = []

    def __init__(self, name: str | None = None) -> None:
        self.provider_name = name or ""
        self.config = ProviderConfig(model="")
        self.reasoning_effort = "high"
        self.calls: list[str] = []
        type(self).instances.append(self)

    async def chat(self, messages, tools):
        self.calls.append(self.config.model)
        return LLMResponse(content="fallback answer")


class _Router:
    preferred_provider = "openrouter"

    def route(self, **kwargs):
        return RoutingDecision(
            model_id="meta/muse-ember-1.1:free",
            provider="openrouter",
            tier=RequestTier.SIMPLE,
            profile=RoutingProfile.AUTO,
            scoring=ScoringResult(tier=RequestTier.SIMPLE, confidence=1.0),
            estimated_cost_per_1k=0.0,
            fallback_models=["meta/backup-model"],
        )


def test_fallback_calls_its_model_on_the_active_provider(tmp_path, monkeypatch) -> None:
    _FallbackProvider.instances = []
    monkeypatch.setattr(loop_module, "Provider", _FallbackProvider)
    primary = _PrimaryProvider()

    async def scenario() -> str:
        agent = loop_module.EnhancedAgentLoop(
            provider=primary,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            enable_audit=False,
            enable_heartbeat=False,
            sessions_dir=tmp_path / "sessions",
            console=Console(file=io.StringIO(), no_color=True),
            settings=Settings(context=ContextConfig(auto_compact=False)),
        )
        agent.router = _Router()
        try:
            return await agent.run("hi")
        finally:
            agent.close()

    answer = asyncio.run(scenario())

    assert answer == "fallback answer"
    assert _FallbackProvider.instances, "no fallback provider was built"
    fallback = _FallbackProvider.instances[0]
    assert fallback.provider_name == "openrouter"
    assert fallback.calls == ["meta/backup-model"]
    assert fallback.config.api_key == "openrouter-key"
    assert fallback.reasoning_effort is None
    # A one-request fallback does not replace the session's model.
    assert primary.config.model == "meta/muse-ember-1.1:free"

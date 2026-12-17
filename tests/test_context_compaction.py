"""Tests for checkpoint-based context compaction.

No network is used: the fake providers return canned text and record the
prompt they were given.
"""

from __future__ import annotations

import asyncio
import io
import json
import random
from pathlib import Path

import pytest
from rich.console import Console

from unboundcode.config import ContextConfig, ProviderConfig, Settings
from unboundcode.context_engine.boundaries import (
    clear_stale_tool_results,
    plan_cut,
    validate_message_list,
)
from unboundcode.context_engine.budget import (
    Budget,
    TokenMeter,
    estimate_messages,
    estimate_text,
    resolve_window,
)
from unboundcode.context_engine.checkpoint import (
    Checkpoint,
    checkpoint_message,
    extract_state,
)
from unboundcode.context_engine.compaction import (
    CompactionResult,
    ContextCompactor,
)
from unboundcode.providers import LLMResponse, Message, ToolCall
from unboundcode.sessions.manager import (
    SessionMessage,
    SessionStore,
    restore_context,
)

VALID_SUMMARY = """## RULES
- Always run pytest before finishing
## GOAL
Fix the auth bug
## PROGRESS
- edited auth.py
## DECISIONS
unknown
## FINDINGS
unknown
## FAILED
unknown
## NEXT
Run pytest
"""

COMPACTION_PROMPT_MARKER = "You are compacting the working context"


class FakeProvider:
    """Canned summary or a canned failure; records every prompt."""

    def __init__(self, response: str = VALID_SUMMARY, error: Exception | None = None):
        self.response = response
        self.error = error
        self.prompts: list[str] = []

    async def chat(
        self,
        messages: list[Message],
        tools=None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        self.prompts.append(messages[0].content or "")
        if self.error is not None:
            raise self.error
        return LLMResponse(content=self.response, usage={"prompt_tokens": 10})


class CancellingProvider:
    async def chat(self, *args, **kwargs):
        raise asyncio.CancelledError()


class RecordingAuditLog:
    """AuditLog stand-in: records events instead of writing SQLite."""

    def __init__(self) -> None:
        self.events: list = []

    def log(self, event) -> None:
        self.events.append(event)

    def flush(self) -> None:
        pass


def tiny_budget(
    *,
    trigger: int = 1_000,
    target: int = 800,
    keep: int = 300,
    hard: int = 5_000,
    overhead: int = 0,
) -> Budget:
    return Budget(
        window=100_000,
        source="test",
        effective_window=100_000,
        trigger=trigger,
        target=target,
        hard=hard,
        overhead=overhead,
        keep_budget=keep,
    )


def _user(text: str, seq: int) -> Message:
    return Message(role="user", content=text, seq=seq)


def _assistant(text: str, seq: int) -> Message:
    return Message(role="assistant", content=text, seq=seq)


def _call(call_id: str, name: str, arguments: dict, seq: int) -> Message:
    return Message(
        role="assistant",
        content=None,
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
        seq=seq,
    )


def _result(call_id: str, name: str, content: str, seq: int) -> Message:
    return Message(
        role="tool", content=content, tool_call_id=call_id, name=name, seq=seq
    )


def conversation(turns: int = 8, chars: int = 200) -> list[Message]:
    messages = [Message(role="system", content="system prompt", seq=0)]
    seq = 1
    for index in range(turns):
        messages.append(_user(f"turn {index} " + "u" * chars, seq))
        seq += 1
        messages.append(_assistant(f"answer {index} " + "a" * chars, seq))
        seq += 1
    return messages


def _random_session(rng: random.Random) -> list[Message]:
    """A turn is user, zero or more tool groups, then at most one reply."""

    messages = [Message(role="system", content="sys", seq=0)]
    seq = 1
    for turn in range(rng.randint(1, 10)):
        messages.append(_user(f"user {turn}", seq))
        seq += 1
        groups = rng.randint(0, 3)
        for _ in range(groups):
            call_id = f"c{seq}"
            messages.append(_call(call_id, "file_read", {"path": f"a{seq}.py"}, seq))
            seq += 1
            messages.append(
                _result(call_id, "file_read", "content " * rng.randint(1, 20), seq)
            )
            seq += 1
        if groups == 0 or rng.random() < 0.7:
            messages.append(_assistant("reply " * rng.randint(1, 20), seq))
            seq += 1
    return messages


# 1 ────────────────────────────────────────────────────────────────────────


def test_forty_short_turns_compact_automatically() -> None:
    compactor = ContextCompactor(FakeProvider(), config=ContextConfig())
    budget = tiny_budget(trigger=400, target=300, keep=50)
    current = [Message(role="system", content="sys", seq=0)]
    seq = 1
    previous: Checkpoint | None = None
    compacted = False
    for turn in range(40):
        current.append(_user(f"short question {turn}", seq))
        seq += 1
        current.append(_assistant(f"short answer {turn} " * 5, seq))
        seq += 1
        result = asyncio.run(
            compactor.compact(
                current,
                trigger="auto",
                budget=budget,
                previous=previous,
            )
        )
        if result.checkpoint is not None:
            compacted = True
            previous = result.checkpoint
            current = result.messages
            seq = max(message.seq or 0 for message in current) + 1
    assert compacted
    assert (
        sum(
            1
            for message in current
            if (message.content or "").startswith("<unboundcode-checkpoint")
        )
        == 1
    )


def test_auto_compaction_fires_past_the_trigger_and_not_below_it() -> None:
    compactor = ContextCompactor(FakeProvider(), config=ContextConfig())
    messages = conversation(turns=8, chars=400)
    budget = tiny_budget(trigger=1_500, target=900, keep=400)
    assert estimate_messages(messages) > budget.trigger

    result = asyncio.run(compactor.compact(messages, trigger="auto", budget=budget))
    assert result.ok and result.checkpoint is not None
    assert result.tokens_after < result.tokens_before

    quiet = asyncio.run(
        compactor.compact(
            conversation(turns=1, chars=20),
            trigger="auto",
            budget=tiny_budget(trigger=10_000, keep=9_000),
        )
    )
    assert quiet.ok is False and quiet.messages is None
    assert quiet.reason == "under the trigger"


# 2 ────────────────────────────────────────────────────────────────────────


def test_window_resolution_order(monkeypatch) -> None:
    from unboundcode.context_engine import budget as budget_module

    assert resolve_window("gpt-4o", {"gpt-4o": 999}) == (999, "override")
    assert resolve_window("gpt-4o", {"openai/gpt-4o": 555}) == (555, "override")

    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 777)
    assert resolve_window("some-model") == (777, "litellm")

    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: None)
    assert resolve_window("gemini/gemini-2.5-pro") == (1_048_576, "router")
    assert resolve_window("who-knows-this-model") == (128_000, "default")


def test_bare_openrouter_variant_ids_resolve_to_the_real_window(monkeypatch) -> None:
    """A saved OpenRouter pick is bare, e.g. ``meta/muse-ember-1.1:free``.

    LiteLLM keys only ``openrouter/meta/muse-ember-1.1``, so the bare id must
    be tried with its routing prefix and without its variant suffix. Missing
    this used the 128k default and compaction fired at 80% of a window the
    model does not have.
    """

    import litellm

    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(
        litellm,
        "model_cost",
        {"openrouter/meta/muse-ember-1.1": {"max_input_tokens": 1_048_576}},
    )

    def unmapped(model: str) -> dict[str, object]:
        raise RuntimeError("not mapped")

    monkeypatch.setattr(litellm, "get_model_info", unmapped)
    assert budget_module._litellm_window("meta/muse-ember-1.1:free") == 1_048_576


def test_window_lookup_uses_the_active_provider_prefix(monkeypatch) -> None:
    """A bare id resolves through the window source once its route is added."""

    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: None)
    monkeypatch.setattr(
        budget_module,
        "_openrouter_window",
        lambda model: (
            2_000_000 if model == "openrouter/meta/crest-9:free" else None
        ),
    )
    monkeypatch.setattr(budget_module, "_router_window", lambda model: None)

    assert resolve_window("meta/crest-9:free", provider="openrouter") == (
        2_000_000,
        "openrouter",
    )
    # Without a provider there is no prefix to try; the default stays honest.
    assert resolve_window("meta/crest-9:free") == (128_000, "default")


def test_openrouter_catalog_wins_over_a_stale_litellm_window(monkeypatch) -> None:
    """The live catalog says gpt-5 has 400k; LiteLLM's table says 272k."""

    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 272_000)
    monkeypatch.setattr(budget_module, "_openrouter_window", lambda model: 400_000)

    assert resolve_window("openai/gpt-5", provider="openrouter") == (
        400_000,
        "openrouter",
    )


def test_local_models_use_the_router_window_not_the_litellm_placeholder(
    monkeypatch,
) -> None:
    """LiteLLM says llama3.1 has 8192 tokens; its real window is 131072."""

    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 8_192)
    monkeypatch.setattr(budget_module, "_openrouter_window", lambda model: None)
    monkeypatch.setattr(budget_module, "_ollama_window", lambda model: None)

    assert resolve_window("llama3.1", provider="ollama") == (131_072, "router")


def test_native_vendor_uses_the_catalog_window(monkeypatch) -> None:
    """A native OpenAI id gets the vendor's 400k window, not LiteLLM's 272k.

    LiteLLM subtracts the output budget from newer OpenAI windows, so using
    its value compacts at 80% of a limit the API does not enforce that way.
    """

    from unboundcode import onboarding
    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(onboarding, "_OPENROUTER_FETCHED", True)
    monkeypatch.setattr(
        onboarding,
        "_OPENROUTER_CONTEXT",
        {"openai/gpt-5.1": 400_000},
    )
    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 272_000)

    assert resolve_window("gpt-5.1-2025-11-13", provider="openai") == (
        400_000,
        "catalog",
    )


def test_vendor_catalog_follows_the_latest_alias(monkeypatch) -> None:
    """``claude-fable-latest`` is ``~anthropic/claude-fable-latest`` in the catalog."""

    from unboundcode import onboarding
    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(onboarding, "_OPENROUTER_FETCHED", True)
    monkeypatch.setattr(
        onboarding,
        "_OPENROUTER_CONTEXT",
        {"~anthropic/claude-fable-latest": 1_000_000},
    )
    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: None)

    assert resolve_window("claude-fable-latest", provider="anthropic") == (
        1_000_000,
        "catalog",
    )


def test_hosted_latest_alias_uses_the_catalog(monkeypatch) -> None:
    """A host can list ``deepseek-pro-latest`` before LiteLLM knows it."""

    from unboundcode import onboarding
    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(onboarding, "_OPENROUTER_FETCHED", True)
    monkeypatch.setattr(
        onboarding,
        "_OPENROUTER_CONTEXT",
        {"~deepseek/deepseek-pro-latest": 1_048_576},
    )
    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: None)

    assert resolve_window("deepseek-pro-latest", provider="together") == (
        1_048_576,
        "catalog",
    )


def test_hosted_provider_keeps_its_own_serving_limit(monkeypatch) -> None:
    """A third-party host may serve less than the model's own maximum."""

    from unboundcode import onboarding
    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(onboarding, "_OPENROUTER_FETCHED", True)
    monkeypatch.setattr(
        onboarding,
        "_OPENROUTER_CONTEXT",
        {"qwen/qwen3.8-27b": 1_024_000},
    )
    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 131_072)

    assert resolve_window("qwen/qwen3.8-27b", provider="groq") == (
        131_072,
        "litellm",
    )


def test_ollama_daemon_window_beats_the_router(monkeypatch) -> None:
    """The daemon knows every pulled model, not only the router's short list."""

    from unboundcode.context_engine import budget as budget_module

    monkeypatch.setattr(budget_module, "_ollama_window", lambda model: 32_768)
    monkeypatch.setattr(budget_module, "_litellm_window", lambda model: 8_192)

    assert resolve_window("qwen2.5", provider="ollama") == (32_768, "ollama")


def test_ollama_daemon_response_is_parsed(monkeypatch) -> None:
    """The window is the architecture length, or an explicit num_ctx."""

    import json
    import urllib.request

    from unboundcode.context_engine import budget as budget_module

    replies = {
        "llama3.1": {
            "parameters": "",
            "model_info": {"llama.context_length": 131_072},
        },
        "qwen2.5": {
            "parameters": "num_ctx 32768\nstop <|end|>",
            "model_info": {"qwen2.context_length": 131_072},
        },
    }

    class FakeResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return json.dumps(self.payload).encode("utf-8")

    def fake_urlopen(request, timeout):
        name = json.loads(request.data.decode("utf-8"))["model"]
        return FakeResponse(replies[name])

    monkeypatch.setattr(budget_module, "_OLLAMA_WINDOW_CACHE", {})
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    assert budget_module._ollama_window("llama3.1") == 131_072
    assert budget_module._ollama_window("qwen2.5") == 32_768


def test_unroutable_model_never_prints_the_litellm_banner(capsys, monkeypatch) -> None:
    """An id LiteLLM cannot route is "no data", not a user-visible error."""

    import litellm

    # Budget lookups run even when provider debug output is left on.
    monkeypatch.setattr(litellm, "suppress_debug_info", False)
    resolve_window("meta/muse-ember-1.1:free")
    captured = capsys.readouterr()
    assert "Provider List" not in captured.out
    assert litellm.suppress_debug_info is False


def test_window_lookup_never_probes_ollama_for_another_provider(
    monkeypatch,
) -> None:
    """A first prompt paint must not wait for a local Ollama daemon."""

    import litellm

    from unboundcode.context_engine import budget as budget_module

    calls: list[str] = []
    monkeypatch.setattr(litellm, "model_cost", {})

    def unmapped(model: str) -> dict[str, object]:
        calls.append(model)
        raise RuntimeError("not mapped")

    monkeypatch.setattr(litellm, "get_model_info", unmapped)

    assert budget_module._litellm_window("openrouter/custom/model") is None
    assert calls
    assert not any(name.startswith("ollama/") for name in calls)

    # A real Ollama entry still resolves from the table, without a probe.
    monkeypatch.setattr(
        litellm, "model_cost", {"ollama/llama3.1": {"max_input_tokens": 123}}
    )
    assert budget_module._litellm_window("ollama/llama3.1") == 123


# 3 ────────────────────────────────────────────────────────────────────────


def test_meter_anchors_on_real_usage_and_rejects_another_model() -> None:
    meter = TokenMeter()
    messages = [Message(role="user", content="x" * 350) for _ in range(4)]
    meter.observe({"prompt_tokens": 1_000}, 2, "gpt-4o")

    assert meter.anchored
    assert meter.current(messages, model="gpt-4o") == (
        1_000 + estimate_messages(messages[2:])
    )
    # A model switch invalidates the anchor: the whole list is re-estimated.
    assert meter.current(messages, model="other") == estimate_messages(messages)

    meter.invalidate()
    assert not meter.anchored
    assert meter.current(messages, overhead=50) == 50 + estimate_messages(messages)


# 4 ────────────────────────────────────────────────────────────────────────


def test_cut_safety_fuzz() -> None:
    rng = random.Random(1234)
    cuts = 0
    for _ in range(500):
        messages = _random_session(rng)
        cut = plan_cut(messages, rng.choice([0, 50, 200, 800, 3_000, 100_000]))
        if cut is None:
            continue
        cuts += 1
        tail = [message for message in messages[cut:] if message.role != "system"]
        assert tail and tail[0].role != "tool"
        checkpoint = Checkpoint(
            summary="## GOAL\nx", id="cp_test", through_seq=messages[cut].seq
        )
        rebuilt = [messages[0], checkpoint_message(checkpoint)]
        if tail[0].role == "user":
            rebuilt.append(Message(role="assistant", content="ack"))
        rebuilt.extend(tail)
        validate_message_list(rebuilt)
    assert cuts > 100


# 5 ────────────────────────────────────────────────────────────────────────


def test_mid_turn_cut_keeps_the_active_request() -> None:
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("Fix the failing auth test", 1),
    ]
    seq = 2
    for index in range(60):
        call_id = f"c{seq}"
        messages.append(_call(call_id, "file_read", {"path": f"file{index}.py"}, seq))
        seq += 1
        messages.append(_result(call_id, "file_read", "x" * 400, seq))
        seq += 1

    result = asyncio.run(
        ContextCompactor(FakeProvider(), config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=500, target=400, keep=300),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.checkpoint.active_request == "Fix the failing auth test"
    assert any(
        "## Active request (verbatim)" in (message.content or "")
        for message in result.messages
    )
    validate_message_list(result.messages)


# 6 ────────────────────────────────────────────────────────────────────────


def test_checkpoint_persists_and_resume_uses_it(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(
        agent_id="unboundcode", session_id="abc", project_path=str(tmp_path)
    )
    store.append(session.key, SessionMessage(role="system", content="sys"))
    for index in range(10):
        store.append(
            session.key,
            SessionMessage(role="user", content=f"q{index} " + "x" * 200),
        )
        store.append(
            session.key,
            SessionMessage(role="assistant", content=f"a{index} " + "y" * 200),
        )
    original = store.path_for(session.key).read_text(encoding="utf-8").splitlines()

    messages = restore_context(session)
    compactor = ContextCompactor(FakeProvider(), config=ContextConfig())

    def persist(checkpoint: Checkpoint) -> bool:
        store.append_checkpoint(session.key, checkpoint)
        return True

    result = asyncio.run(
        compactor.compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=100, target=300, keep=250),
            persist=persist,
        )
    )
    assert result.ok and result.saved and result.checkpoint is not None
    store.append(session.key, SessionMessage(role="user", content="after"))

    after = store.path_for(session.key).read_text(encoding="utf-8").splitlines()
    assert after[: len(original)] == original  # the file was never rewritten
    assert after[len(original) + 1]  # one compaction line, then the new message
    assert len(after) == len(original) + 2
    assert json.loads(after[len(original)])["_type"] == "compaction"

    reloaded = store.reload(session.key)
    restored = restore_context(reloaded)
    assert restored[0].content.startswith("<unboundcode-checkpoint")
    assert restored[-1].content == "after"
    validate_message_list(restored)


# 7 ────────────────────────────────────────────────────────────────────────


def test_compaction_adds_no_messages_so_the_memory_cursor_holds(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(
        agent_id="unboundcode", session_id="cur", project_path=str(tmp_path)
    )
    for index in range(8):
        store.append(session.key, SessionMessage(role="user", content=f"q{index}"))
        store.append(
            session.key, SessionMessage(role="assistant", content=f"a{index}")
        )
    before = len(session.messages)
    messages = restore_context(session)

    result = asyncio.run(
        ContextCompactor(FakeProvider(), config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=40, keep=10),
            persist=lambda checkpoint: (
                store.append_checkpoint(session.key, checkpoint),
                True,
            )[1],
        )
    )
    assert result.ok
    # The extraction cursor is a count into session.messages; a checkpoint
    # must not move it.
    assert len(session.messages) == before


# 8 ────────────────────────────────────────────────────────────────────────


def test_three_compactions_leave_one_checkpoint_and_fold_the_previous() -> None:
    provider = FakeProvider()
    compactor = ContextCompactor(provider, config=ContextConfig())
    budget = tiny_budget(trigger=100, target=500, keep=300)
    current = conversation(turns=4, chars=200)
    first = asyncio.run(
        compactor.compact(current, trigger="manual", force=True, budget=budget)
    )
    assert first.ok and first.checkpoint is not None
    previous = first.checkpoint
    current = first.messages

    for round_number in range(2):
        seq = max(message.seq or 0 for message in current) + 1
        current.append(_user(f"next {round_number} " + "z" * 200, seq))
        seq += 1
        current.append(_assistant(f"ok {round_number} " + "z" * 200, seq))
        result = asyncio.run(
            compactor.compact(
                current,
                trigger="manual",
                force=True,
                budget=budget,
                previous=previous,
            )
        )
        assert result.ok and result.checkpoint is not None
        previous = result.checkpoint
        current = result.messages
        assert (
            sum(
                1
                for message in current
                if (message.content or "").startswith("<unboundcode-checkpoint")
            )
            == 1
        )

    assert previous.n == 3
    # The second and third prompts carry the previous checkpoint, not a copy
    # appended beside it.
    assert any("<unboundcode-checkpoint" in prompt for prompt in provider.prompts[1:])


# 9 ────────────────────────────────────────────────────────────────────────


def test_pinned_rules_are_verbatim_user_quotes_and_survive_five_rounds() -> None:
    provider = FakeProvider(
        response="""## RULES
- Always run pytest before finishing
- Never use tabs
## GOAL
x
## NEXT
y
"""
    )
    messages = conversation(turns=3, chars=100)
    messages[1] = _user(
        "Please Always run pytest before finishing.", messages[1].seq or 1
    )
    compactor = ContextCompactor(provider, config=ContextConfig())
    result = asyncio.run(
        compactor.compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=50, target=300, keep=20),
        )
    )
    assert result.checkpoint is not None
    assert result.checkpoint.pinned_rules == ["Always run pytest before finishing"]
    assert result.rules_dropped == 1  # the paraphrased "Never use tabs"

    previous = result.checkpoint
    current = result.messages
    for round_number in range(4):
        seq = max(message.seq or 0 for message in current) + 1
        current = [*current, _user(f"more {round_number} " + "m" * 200, seq)]
        seq += 1
        current = [*current, _assistant(f"done {round_number} " + "m" * 200, seq)]
        next_result = asyncio.run(
            compactor.compact(
                current,
                trigger="manual",
                force=True,
                budget=tiny_budget(trigger=50, target=300, keep=20),
                previous=previous,
            )
        )
        assert next_result.ok and next_result.checkpoint is not None
        assert (
            "Always run pytest before finishing"
            in next_result.checkpoint.pinned_rules
        )
        previous = next_result.checkpoint
        current = next_result.messages


def test_rule_cap_keeps_the_newest_and_reports_the_drop() -> None:
    provider = FakeProvider(
        response="""## RULES
- always use uv
- never commit to main
- always run pytest
## GOAL
x
## NEXT
y
"""
    )
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("always use uv\nnever commit to main\nalways run pytest", 1),
        _assistant("ok", 2),
        _user("go on", 3),
        _assistant("sure", 4),
        _user("last", 5),
        _assistant("done", 6),
    ]
    context = ContextConfig(pinned_rules_max=2)
    result = asyncio.run(
        ContextCompactor(provider, config=context).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=1, target=100, keep=10),
        )
    )
    assert result.checkpoint is not None
    assert result.checkpoint.pinned_rules == [
        "never commit to main",
        "always run pytest",
    ]
    assert result.rules_dropped == 1


# 10 ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "response",
    ["", "not a checkpoint"],
)
def test_invalid_summary_keeps_everything_until_the_hard_limit(
    response: str,
) -> None:
    messages = conversation(turns=4, chars=200)
    before = [(message.role, message.content) for message in messages]
    compactor = ContextCompactor(FakeProvider(response=response), config=ContextConfig())

    manual = asyncio.run(
        compactor.compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=100, target=500, keep=300),
        )
    )
    assert manual.ok is False and manual.messages is None
    assert [(message.role, message.content) for message in messages] == before

    soft = asyncio.run(
        compactor.compact(
            messages,
            trigger="auto",
            budget=tiny_budget(trigger=100, target=500, keep=300, hard=100_000),
        )
    )
    assert soft.ok is False and soft.messages is None
    assert soft.reason and "summarizer failed" in soft.reason

    hard = asyncio.run(
        compactor.compact(
            messages,
            trigger="auto",
            budget=tiny_budget(trigger=100, target=500, keep=300, hard=10),
        )
    )
    assert hard.ok and hard.checkpoint is not None
    assert hard.checkpoint.kind == "extractive"
    assert hard.method == "extractive"
    assert any("extractive" in warning for warning in hard.warnings)


def test_summary_without_rules_heading_is_accepted_when_goal_present() -> None:
    """A structured checkpoint missing only the RULES heading is usable:
    rules come from the regex floor instead of discarding the summary."""
    messages = conversation(turns=4, chars=200)
    compactor = ContextCompactor(
        FakeProvider(response="## GOAL\nfix the bug\n## NEXT\nrun tests"),
        config=ContextConfig(),
    )
    result = asyncio.run(
        compactor.compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=100, target=500, keep=300),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert "## GOAL" in result.checkpoint.summary


def test_a_summary_exception_never_deletes_messages() -> None:
    messages = conversation(turns=4, chars=200)
    result = asyncio.run(
        ContextCompactor(
            FakeProvider(error=RuntimeError("provider down")), config=ContextConfig()
        ).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=100, target=500, keep=300),
        )
    )
    assert result.ok is False and result.messages is None
    assert result.reason and "provider down" in result.reason
    assert result.tokens_before > 0


# 11 ───────────────────────────────────────────────────────────────────────


def test_cancellation_leaves_the_session_untouched() -> None:
    messages = conversation(turns=4, chars=200)
    before = [(message.role, message.content, message.seq) for message in messages]
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            ContextCompactor(CancellingProvider(), config=ContextConfig()).compact(
                messages,
                trigger="manual",
                force=True,
                budget=tiny_budget(trigger=100, target=500, keep=300),
            )
        )
    assert [(m.role, m.content, m.seq) for m in messages] == before


# 12 ───────────────────────────────────────────────────────────────────────


def test_memory_text_never_reaches_the_summarizer_prompt() -> None:
    provider = FakeProvider()
    messages = conversation(turns=4, chars=150)
    messages[1] = _user(
        "question\n\n<unboundcode_memory turn=\"1\">\nsecret memory text\n"
        "</unboundcode_memory>",
        messages[1].seq or 1,
    )
    result = asyncio.run(
        ContextCompactor(provider, config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=50, target=300, keep=200),
        )
    )
    assert result.ok
    assert provider.prompts
    assert all("secret memory text" not in prompt for prompt in provider.prompts)
    assert all(
        "<unboundcode_memory" not in (message.content or "")
        for message in result.messages
    )


# 13 ───────────────────────────────────────────────────────────────────────


class OverflowProvider:
    """Overflows once, answers the summary, then recovers."""

    config = ProviderConfig(model="test/model")

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self.loop_calls: list[str] = []

    async def chat(
        self,
        messages: list[Message],
        tools=None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        prompt = messages[0].content or ""
        self.prompts.append(prompt)
        if COMPACTION_PROMPT_MARKER in prompt:
            return LLMResponse(content=VALID_SUMMARY, usage={"prompt_tokens": 10})
        self.loop_calls.append(prompt)
        if len(self.loop_calls) == 1:
            raise RuntimeError("maximum context length exceeded")
        return LLMResponse(
            content="recovered", usage={"prompt_tokens": 10, "completion_tokens": 2}
        )


def test_overflow_retries_once_after_one_forced_compaction(tmp_path: Path) -> None:
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 4_000})
    )
    provider = OverflowProvider()

    async def scenario() -> tuple[str, EnhancedAgentLoop]:
        agent = EnhancedAgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            enable_audit=False,
            enable_heartbeat=False,
            auto_route_model=False,
            sessions_dir=tmp_path / "sessions",
            console=Console(file=io.StringIO()),
            settings=settings,
        )
        agent._restored_messages = [
            Message(role="user", content="earlier question " + "x" * 4_000, seq=0),
            Message(role="assistant", content="earlier answer " + "y" * 4_000, seq=1),
        ]
        try:
            answer = await agent.run("now")
        finally:
            agent.close()
        return answer, agent

    answer, agent = asyncio.run(scenario())
    assert answer == "recovered"
    assert len(provider.loop_calls) == 2
    assert agent._checkpoint is not None
    assert agent._checkpoint.kind == "llm"
    assert any(COMPACTION_PROMPT_MARKER in prompt for prompt in provider.prompts)


# 14 ───────────────────────────────────────────────────────────────────────


def test_stage_a_clears_old_results_and_keeps_the_list_valid() -> None:
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("first question", 1),
        _call("c1", "file_read", {"path": "a.py"}, 2),
        _result("c1", "file_read", "old " * 1_000, 3),
        _assistant("read it", 4),
        _user("second question", 5),
        _call("c2", "bash_execute", {"command": "pytest"}, 6),
        _result("c2", "bash_execute", "fresh " * 1_000, 7),
    ]
    cleared = clear_stale_tool_results(messages, stop_tokens=1, keep_recent=1)
    assert cleared == 1
    assert messages[3].name == "file_read"
    assert messages[3].tool_call_id == "c1"
    assert "cleared to save context" in (messages[3].content or "")
    assert "4000 chars" in (messages[3].content or "")
    # The current turn is untouched.
    assert (messages[7].content or "").startswith("fresh")
    validate_message_list(messages)


# 15 ───────────────────────────────────────────────────────────────────────


def test_a_checkpoint_record_with_bad_rule_types_loads(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(agent_id="a", session_id="bad-rules")
    path = store.path_for(session.key)
    with open(path, "a") as handle:
        handle.write(
            json.dumps(
                {
                    "_type": "compaction",
                    "summary": "s",
                    "through_seq": 0,
                    "pinned_rules": "not-a-list",
                    "state": {"files_modified": "also-not-a-list"},
                }
            )
            + "\n"
        )
    reloaded = store.reload(session.key)
    assert reloaded is not None
    assert reloaded.checkpoints[0].pinned_rules == []
    assert reloaded.checkpoints[0].state == {}


def test_legacy_unknown_and_corrupt_records(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(
        agent_id="unboundcode", session_id="legacy", project_path=str(tmp_path)
    )
    path = store.path_for(session.key)
    with open(path, "a") as handle:
        handle.write(
            json.dumps(
                {
                    "_type": "compaction",
                    "summary": "old summary",
                    "compacted_count": 3,
                    "timestamp": 1.0,
                }
            )
            + "\n"
        )
        handle.write(json.dumps({"role": "user", "content": "legacy question"}) + "\n")
        handle.write(json.dumps({"_type": "future_record", "x": 1}) + "\n")
        handle.write(json.dumps({"role": "assistant", "content": "legacy answer"}) + "\n")

    reloaded = store.reload(session.key)
    assert reloaded is not None
    assert len(reloaded.checkpoints) == 1
    assert reloaded.checkpoints[0].through_seq == 0
    assert [message.content for message in reloaded.messages] == [
        "legacy question",
        "legacy answer",
    ]
    restored = restore_context(reloaded)
    assert restored[0].content.startswith("<unboundcode-checkpoint")
    validate_message_list(restored)


def test_a_checkpoint_past_the_file_clamps_and_warns(
    tmp_path: Path, caplog
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(
        agent_id="unboundcode", session_id="clamp", project_path=str(tmp_path)
    )
    store.append(session.key, SessionMessage(role="user", content="hello"))
    store.append(session.key, SessionMessage(role="assistant", content="hi"))
    store.append_checkpoint(
        session.key,
        Checkpoint(summary="## GOAL\nx", id="cp_far", n=1, through_seq=999),
    )
    reloaded = store.reload(session.key)
    with caplog.at_level("WARNING"):
        restored = restore_context(reloaded)
    assert "points past the session end" in caplog.text
    # The clamp keeps the checkpoint and warns instead of losing the session.
    assert restored[0].content.startswith("<unboundcode-checkpoint")
    validate_message_list(restored)


def test_a_corrupt_checkpoint_line_falls_back_to_full_history(
    tmp_path: Path, caplog
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(
        agent_id="unboundcode", session_id="corrupt", project_path=str(tmp_path)
    )
    store.append(session.key, SessionMessage(role="user", content="hello"))
    path = store.path_for(session.key)
    with open(path, "a") as handle:
        handle.write('{"_type": "compaction", broken\n')
    reloaded = store.reload(session.key)
    assert reloaded.checkpoints == []
    restored = restore_context(reloaded)
    assert [message.content for message in restored] == ["hello"]


# 16 ───────────────────────────────────────────────────────────────────────


# 17 ───────────────────────────────────────────────────────────────────────


def test_uncached_append_returns_the_index_without_duplicating(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(agent_id="a", session_id="append")
    store.append(session.key, SessionMessage(role="user", content="one"))

    # The path a fresh store or a cleared cache takes.
    store._sessions.clear()
    index = store.append(session.key, SessionMessage(role="user", content="two"))
    assert index == 1
    assert [m.content for m in store.load(session.key).messages] == ["one", "two"]

    store._sessions.clear()
    store.append_checkpoint(
        session.key, Checkpoint(summary="## GOAL\nx", id="cp_1", n=1)
    )
    assert len(store.load(session.key).checkpoints) == 1


def test_session_list_counts_messages_not_compaction_records(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(agent_id="a", session_id="count")
    store.append(session.key, SessionMessage(role="user", content="one"))
    store.append(session.key, SessionMessage(role="assistant", content="two"))
    store.append_checkpoint(
        session.key, Checkpoint(summary="## GOAL\nx", id="cp_1", n=1)
    )
    rows = store.list_sessions(agent_id="a")
    assert rows and rows[0]["message_count"] == 2


def test_validator_allows_user_after_user_and_rejects_a_repeated_reply() -> None:
    validate_message_list(
        [
            Message(role="system", content="sys"),
            _user("question one", 1),
            _user("cancelled turn, next question", 2),
            _assistant("answer", 3),
        ]
    )
    with pytest.raises(ValueError, match="two adjacent assistant"):
        validate_message_list(
            [_user("q", 1), _assistant("one", 2), _assistant("two", 3)]
        )


def test_compaction_keeps_a_cancelled_turn_pair_valid() -> None:
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("old question " + "x" * 800, 1),
        _assistant("old answer " + "y" * 800, 2),
        _user("cancelled " + "z" * 20, 3),
        _user("next question " + "z" * 20, 4),
        _assistant("next answer", 5),
    ]
    result = asyncio.run(
        ContextCompactor(FakeProvider(), config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=400, keep=120),
        )
    )
    assert result.ok and result.checkpoint is not None
    validate_message_list(result.messages)
    assert any((m.content or "").startswith("next question") for m in result.messages)


def test_restore_context_accepts_a_cancelled_turn_pair(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions")
    session = store.load_or_create(agent_id="a", session_id="cancel")
    for role, content in (
        ("user", "one"),
        ("assistant", "two"),
        ("user", "three"),
        ("user", "four"),
        ("assistant", "five"),
    ):
        store.append(session.key, SessionMessage(role=role, content=content))
    store.append_checkpoint(
        session.key,
        Checkpoint(summary="## GOAL\nx", id="cp_cancel", n=1, through_seq=2),
    )
    restored = restore_context(store.reload(session.key))
    assert [m.content for m in restored][-3:] == ["three", "four", "five"]
    validate_message_list(restored)


# 18 ───────────────────────────────────────────────────────────────────────


def test_the_previous_checkpoint_is_not_repeated_inside_the_span() -> None:
    previous = Checkpoint(
        summary="## GOAL\nUNIQUE-CHECKPOINT-TEXT",
        id="cp_prev",
        n=1,
        pinned_rules=["Always run pytest before finishing"],
    )
    messages = [
        Message(role="system", content="sys", seq=0),
        checkpoint_message(previous),
        _user("turn one " + "a" * 400, 1),
        _assistant("answer one " + "b" * 400, 2),
        _user("turn two " + "c" * 400, 3),
        _assistant("answer two " + "d" * 400, 4),
    ]
    provider = FakeProvider(
        response="## RULES\n- checkpoint-only rule\n## GOAL\nx\n## NEXT\ny\n"
    )
    result = asyncio.run(
        ContextCompactor(provider, config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=400, keep=400),
            previous=previous,
        )
    )
    assert result.ok and result.checkpoint is not None
    prompt = provider.prompts[0]
    span = prompt.split("CONVERSATION TO SUMMARIZE:", 1)[1]
    assert "UNIQUE-CHECKPOINT-TEXT" not in span
    # A rule that exists only in checkpoint text is not a user quote.
    assert "checkpoint-only rule" not in result.checkpoint.pinned_rules
    # The cut lands on a clean user boundary, so turn two is in the tail and
    # no older, completed request is labelled active.
    assert result.checkpoint.active_request == ""
    assert any(
        (message.content or "").startswith("turn two")
        for message in result.messages
    )


def test_a_chunked_fold_carries_rules_into_the_next_prompt() -> None:
    provider = FakeProvider()
    messages = conversation(turns=3, chars=100)
    messages[1] = _user(
        "Always run pytest before finishing. " + "e" * 200,
        messages[1].seq or 1,
    )
    result = asyncio.run(
        ContextCompactor(
            provider, config=ContextConfig(summarizer_input_cap_tokens=1)
        ).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=300, keep=10),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert len(provider.prompts) > 1
    previous = provider.prompts[1].split("CONVERSATION TO SUMMARIZE:", 1)[0]
    assert "Always run pytest before finishing" in previous
    assert "Always run pytest before finishing" in result.checkpoint.pinned_rules


def test_the_caller_token_count_wins_the_auto_trigger_decision() -> None:
    # The message estimate is far under the trigger, but the anchored count
    # from the provider is over it. The compactor must trust the caller.
    result = asyncio.run(
        ContextCompactor(FakeProvider(), config=ContextConfig()).compact(
            conversation(turns=2, chars=20),
            trigger="auto",
            budget=tiny_budget(trigger=10_000, target=300, keep=10),
            tokens_before=20_000,
        )
    )
    assert result.ok and result.checkpoint is not None


# 19 ───────────────────────────────────────────────────────────────────────


def test_the_shrink_pass_folds_the_skipped_span_instead_of_dropping_it() -> None:
    provider = FakeProvider(
        response="## RULES\nnone\n## GOAL\n" + "g" * 200 + "\n## NEXT\ny\n"
    )
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("old one " + "a" * 300, 1),
        _assistant("old answer " + "b" * 300, 2),
        _user("big retained request " + "c" * 1_100, 3),
        _assistant("big answer " + "d" * 10, 4),
        _user("later request", 5),
        _assistant("later answer", 6),
    ]
    result = asyncio.run(
        ContextCompactor(provider, config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            # keep_budget admits the big request, but the checkpoint pushes
            # the rebuilt list over target; a later boundary then fits.
            budget=tiny_budget(trigger=10, target=300, keep=400),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert len(provider.prompts) == 2
    # The dropped-from-tail message was summarized in the second call, not
    # silently discarded.
    second_span = provider.prompts[1].split("CONVERSATION TO SUMMARIZE:", 1)[1]
    assert "big retained request" in second_span
    # The latest request stays verbatim in the tail, so it is not duplicated
    # as an active request in the checkpoint.
    assert result.checkpoint.active_request == ""
    assert any(
        (message.content or "").startswith("later request")
        for message in result.messages
    )
    assert "later answer" in [m.content for m in result.messages]
    assert result.checkpoint.through_seq == 5


def test_stage_a_clears_the_current_turn_only_when_asked() -> None:
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("question", 1),
        _call("c1", "file_read", {"path": "a"}, 2),
        _result("c1", "file_read", "a" * 2_000, 3),
        _call("c2", "file_read", {"path": "b"}, 4),
        _result("c2", "file_read", "b" * 2_000, 5),
        _call("c3", "file_read", {"path": "c"}, 6),
        _result("c3", "file_read", "c" * 2_000, 7),
    ]
    # The current turn is untouched by default.
    assert clear_stale_tool_results(messages, stop_tokens=1, keep_recent=1) == 0
    # Above the hard limit the oldest results are clearable, but the newest
    # one still survives.
    assert (
        clear_stale_tool_results(
            messages, stop_tokens=1, keep_recent=1, include_current_turn=True
        )
        == 2
    )
    assert "cleared to save context" in (messages[3].content or "")
    assert (messages[7].content or "").startswith("c")
    validate_message_list(messages)


def test_compaction_command_parses_and_classic_refuses() -> None:
    from unboundcode.cli import _handle_compaction_command, parse_compaction_command

    assert parse_compaction_command("/compaction") == ("compact", None)
    assert parse_compaction_command("/compaction auth decisions") == (
        "compact",
        "auth decisions",
    )
    assert parse_compaction_command("/compaction status") == ("status", None)
    assert parse_compaction_command("/compaction auto on") == ("auto_on", None)
    assert parse_compaction_command("/compaction auto off") == ("auto_off", None)
    assert parse_compaction_command("/compaction auto 60%") == ("auto_pct", "60")
    assert parse_compaction_command("/compaction auto 500%")[0] == "auto_invalid"
    assert parse_compaction_command("/compaction status now") == (
        "compact",
        "status now",
    )
    # A trailing-space / whitespace-only argument is no argument at all: it
    # must parse to a None focus, never to "" or " " (which would render an
    # empty Focus line in the summarizer prompt).
    assert parse_compaction_command("/compaction ") == ("compact", None)
    assert parse_compaction_command("/compaction  ") == ("compact", None)
    assert parse_compaction_command("/compaction   \t ") == ("compact", None)
    assert parse_compaction_command("/compaction status ") == ("status", None)
    assert parse_compaction_command("/compaction   keep it  ") == (
        "compact",
        "keep it",
    )

    class FakeAgent:
        def __init__(self) -> None:
            self.focus: list[str | None] = []
            self.auto: list[bool] = []
            self.status_calls = 0

        async def compact_context(self, *, focus=None):
            self.focus.append(focus)
            return CompactionResult(
                ok=True,
                method="compact",
                tokens_before=100,
                tokens_after=40,
                checkpoint=Checkpoint(summary="s", n=1),
                kept_messages=3,
            )

        def context_status(self) -> dict:
            self.status_calls += 1
            return {"tokens": 10}

        def set_compaction_auto(self, *, enabled=None, trigger_pct=None) -> None:
            if enabled is not None:
                self.auto.append(enabled)

    console = Console(file=io.StringIO(), force_terminal=False)
    agent = FakeAgent()

    asyncio.run(
        _handle_compaction_command("/compaction focus", agent, console, classic=True)
    )
    assert agent.focus == []

    asyncio.run(
        _handle_compaction_command("/compaction focus", agent, console, classic=False)
    )
    assert agent.focus == ["focus"]
    asyncio.run(
        _handle_compaction_command("/compaction status", agent, console, classic=False)
    )
    assert agent.status_calls == 1
    asyncio.run(
        _handle_compaction_command("/compaction auto off", agent, console, classic=False)
    )
    assert agent.auto == [False]
    asyncio.run(
        _handle_compaction_command("/compaction auto 70%", agent, console, classic=False)
    )


def test_summary_prompt_never_renders_a_blank_focus() -> None:
    from unboundcode.context_engine.compaction import build_summary_prompt

    for blank in (None, "", "   ", "\t\n"):
        prompt = build_summary_prompt(span="SPAN", focus=blank)
        assert "Focus:" not in prompt
    prompt = build_summary_prompt(span="SPAN", focus="  keep auth  ")
    assert "- Focus: keep auth\n" in prompt


# 19 ── Gap-fix regressions (G2, G3, G4, G6, G11) ─────────────────────────


def test_extract_state_merge_keeps_newest_previous_entries() -> None:
    """G2: previous state is stored newest-first; merging must not reverse
    it again, or the oldest previous entries survive the cap instead."""
    previous = {
        "files_modified": [f"prev_{i}.py" for i in range(39, -1, -1)],
        "files_read": [],
        "commands": [],
        "errors": [],
    }
    messages = [
        _call("c1", "file_write", {"path": "newest.py"}, 1),
        _result("c1", "file_write", "ok", 2),
    ]
    state = extract_state(messages, previous)
    modified = state["files_modified"]
    assert modified[0] == "newest.py"
    # Cap is 40: newest.py plus the 39 newest previous entries survive;
    # the oldest previous entry (prev_0.py) is the one dropped.
    assert len(modified) == 40
    assert "prev_39.py" in modified
    assert "prev_0.py" not in modified


def test_stage_a_ignores_synthetic_user_messages_as_turn_boundary() -> None:
    """G3: the checkpoint message and memory-only nudges are user-role but
    not real user turns; they must not make the current turn's tool
    results clearable."""
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("question", 1),
        _call("c1", "file_read", {"path": "a"}, 2),
        _result("c1", "file_read", "a" * 2_000, 3),
        _call("c2", "file_read", {"path": "b"}, 4),
        _result("c2", "file_read", "b" * 2_000, 5),
        _call("c3", "file_read", {"path": "c"}, 6),
        _result("c3", "file_read", "c" * 2_000, 7),
        # Synthetic users appended mid-turn: a stuck-signal nudge (no seq)
        # and a checkpoint message (user role, carries a checkpoint).
        Message(role="user", content="[SYSTEM] you are stuck"),
        Message(
            role="user",
            content="<unboundcode-checkpoint id=\"cp_x\">\n## GOAL\nx\n</unboundcode-checkpoint>",
        ),
    ]
    # Only results before the real user message (index 1) are candidates;
    # there are none, so nothing is cleared even with a tiny stop budget.
    assert clear_stale_tool_results(messages, stop_tokens=1, keep_recent=1) == 0
    assert (messages[3].content or "").startswith("aaa")
    assert (messages[5].content or "").startswith("bbb")
    assert (messages[7].content or "").startswith("ccc")


def test_llm_summary_without_rules_section_uses_regex_floor() -> None:
    """G4: a tolerant parse (## GOAL present, ## RULES missing) returns no
    rule candidates; compaction must supplement them from the regex floor
    instead of silently losing the user's standing rules."""
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("Always run pytest before finishing. " + "x" * 600, 1),
        _assistant("will do " + "y" * 600, 2),
        _user("second question " + "z" * 600, 3),
        _assistant("second answer " + "w" * 600, 4),
    ]
    result = asyncio.run(
        ContextCompactor(
            FakeProvider(response="## GOAL\nfix the bug\n## NEXT\nrun tests"),
            config=ContextConfig(),
        ).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=100, target=500, keep=300),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.checkpoint.kind == "llm"
    assert any(
        "Always run pytest before finishing" in rule
        for rule in result.checkpoint.pinned_rules
    )


def test_reset_clears_session_compaction_state(tmp_path: Path) -> None:
    """G6: reset() must not leak learned windows, disabled models, or the
    spent back-off warning into the next conversation."""
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(context=ContextConfig(window_overrides={"test/model": 4_000}))
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        agent._session_windows["test/model"] = 123
        agent._auto_disabled_models.add("test/model")
        agent._backoff_warned = True
        agent._compact_counted_request = 7
        agent._auto_compact_skip = 2
        agent._thrash_pause = 3
        agent.reset()
        assert agent._session_windows == {}
        assert agent._auto_disabled_models == set()
        assert agent._backoff_warned is False
        assert agent._compact_counted_request is None
        assert agent._auto_compact_skip == 0
        assert agent._thrash_pause == 0
    finally:
        agent.close()


class TwiceOverflowProvider:
    """Overflows on the first request of iterations 1 and 2, then answers.

    Iteration 1 returns a tool call; iteration 2 (after the tool result)
    overflows again and must get its own learn + compact + retry.
    """

    config = ProviderConfig(model="test/model")

    def __init__(self) -> None:
        self.loop_calls = 0
        self.compaction_calls = 0

    async def chat(
        self,
        messages: list[Message],
        tools=None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        prompt = messages[0].content or ""
        if COMPACTION_PROMPT_MARKER in prompt:
            self.compaction_calls += 1
            return LLMResponse(content=VALID_SUMMARY, usage={"prompt_tokens": 10})
        self.loop_calls += 1
        if self.loop_calls == 1:
            raise RuntimeError("maximum context length exceeded")
        if self.loop_calls == 2:
            return LLMResponse(
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        name="file_stat",
                        arguments={"path": "."},
                    )
                ],
                usage={"prompt_tokens": 10, "completion_tokens": 2},
            )
        if self.loop_calls == 3:
            raise RuntimeError("maximum context length exceeded")
        return LLMResponse(
            content="recovered twice",
            usage={"prompt_tokens": 10, "completion_tokens": 2},
        )


def test_overflow_retry_is_per_iteration_not_per_turn(tmp_path: Path) -> None:
    """G11: a second overflow at a later iteration gets its own forced
    compaction and retry instead of falling through to fallback/error."""
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    provider = TwiceOverflowProvider()

    async def scenario() -> tuple[str, EnhancedAgentLoop]:
        agent = EnhancedAgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            enable_audit=False,
            enable_heartbeat=False,
            auto_route_model=False,
            sessions_dir=tmp_path / "sessions",
            console=Console(file=io.StringIO()),
            settings=settings,
        )
        # Enough history that the first forced compaction retains several
        # verbatim units: the second overflow compaction then has at least
        # two persisted units before its cut (plan_cut's min_old_units rule).
        agent._restored_messages = conversation(turns=16, chars=4_000)[1:]
        try:
            answer = await agent.run("now")
        finally:
            agent.close()
        return answer, agent

    answer, agent = asyncio.run(scenario())
    assert answer == "recovered twice"
    # 4 loop calls: overflow, tool call, overflow, final answer.
    assert provider.loop_calls == 4
    # One forced compaction per overflowing iteration. (The summarizer runs
    # on a shallow-copied provider, so compaction_calls stays 0; the
    # checkpoint number is the reliable evidence.)
    assert agent._checkpoint is not None
    assert agent._checkpoint.n == 2


# 20 ── Gap-fix regressions, round 2 (G5, G7, G9, G10, G12, G13, G14) ──────


def test_overlong_summary_is_capped_at_a_section_boundary() -> None:
    """G5: a summary far over summary_max_tokens is trimmed to whole
    sections so it cannot eat into the checkpoint reserve."""
    bloated = (
        "## RULES\n- Always run pytest before finishing\n"
        "## GOAL\n" + "g" * 20_000 + "\n"
        "## PROGRESS\n" + "p" * 20_000 + "\n"
        "## NEXT\nrun tests\n"
    )
    config = ContextConfig(summary_max_tokens=200)
    result = asyncio.run(
        ContextCompactor(FakeProvider(response=bloated), config=config).compact(
            conversation(turns=8, chars=400),
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=1_500, target=900, keep=400),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert estimate_text(result.checkpoint.summary) <= 200
    # The GOAL section alone blows the cap, so the hard cut keeps the head
    # of the summary rather than an empty string.
    assert "## GOAL" in result.checkpoint.summary


def test_summarizer_input_cap_holds_for_every_chunk() -> None:
    """G10 (prompt-level): with a tiny input cap, no summarizer prompt's
    conversation span exceeds the cap, even though that takes more than
    _MAX_CHUNKS folds."""
    provider = FakeProvider()
    config = ContextConfig(
        summarizer_input_cap_tokens=3_000,
        summary_max_tokens=1_500,
    )
    result = asyncio.run(
        ContextCompactor(provider, config=config).compact(
            conversation(turns=40, chars=2_000),
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=1_500, target=900, keep=400),
        )
    )
    assert result.ok
    assert len(provider.prompts) > 4
    for prompt in provider.prompts:
        span = prompt.split("CONVERSATION TO SUMMARIZE:", 1)[-1]
        assert estimate_text(span) <= config.summarizer_input_cap_tokens + 50


def test_validation_abort_is_audit_logged(tmp_path: Path) -> None:
    """G7: when the compacted list fails validation, _maybe_compact logs
    an aborted CONTEXT_COMPACTED audit event instead of staying silent."""
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
    from unboundcode.auth import AuditEventType

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    audit = RecordingAuditLog()
    agent.audit_log = audit  # type: ignore[assignment]
    try:
        agent.messages = [
            Message(role="system", content="sys", seq=0),
            _user("first question " + "x" * 2_000, 1),
            _assistant("first answer " + "y" * 2_000, 2),
            _user("second question " + "z" * 2_000, 3),
            _assistant("second answer " + "w" * 2_000, 4),
        ]

        async def broken_compact(*args, **kwargs):
            return CompactionResult(
                trigger="manual",
                reason="invalid compacted list: two adjacent assistant messages",
                tokens_before=9_999,
            )

        agent.context_compactor.compact = broken_compact  # type: ignore[method-assign]
        result = asyncio.run(agent._maybe_compact(trigger="manual", force=True))
        assert not result.ok
        aborted = [
            event
            for event in audit.events
            if event.event_type == AuditEventType.CONTEXT_COMPACTED
            and event.data.get("kind") == "aborted"
        ]
        assert len(aborted) == 1
        assert aborted[0].data["checkpoint"] is None
        assert "invalid compacted list" in aborted[0].data["reason"]
    finally:
        agent.close()


def test_ephemeral_loop_assigns_seqs_and_can_compact(tmp_path: Path) -> None:
    """G9: a loop with no session store hands out in-memory seqs, so
    plan_cut finds candidates and stage-B compaction works."""
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    # A small window keeps keep_budget below the conversation size, so a
    # cut exists even though every message only has an ephemeral seq.
    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 20_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        agent.session_key = None  # ephemeral: no store
        seqs = [agent._persist_message("user", f"q{i}") for i in range(3)]
        assert seqs == [1, 2, 3]
        agent.messages = conversation(turns=8, chars=400)
        for index, message in enumerate(agent.messages):
            if message.seq is None:
                message.seq = agent._persist_message(message.role, message.content or "")
        assert plan_cut(agent.messages, keep_budget=400) is not None
        result = asyncio.run(agent.compact_context())
        assert result.ok and result.checkpoint is not None
        assert agent._checkpoint is not None
    finally:
        agent.close()


def test_compaction_emits_live_progress_events(tmp_path: Path) -> None:
    """The status row can name the phase while the summarizer runs."""

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 20_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    events: list[dict] = []

    async def collect(event: dict) -> None:
        events.append(event)

    agent.set_event_handler(collect)
    try:
        agent.session_key = None  # ephemeral: no store
        agent.messages = conversation(turns=8, chars=400)
        for index, message in enumerate(agent.messages):
            if message.seq is None:
                message.seq = agent._persist_message(message.role, message.content or "")
        result = asyncio.run(agent.compact_context())
        assert result.ok and result.checkpoint is not None
        assert [event["type"] for event in events] == [
            "compaction_start",
            "compaction_end",
        ]
        assert events[0]["trigger"] == "manual"
    finally:
        agent.close()


def test_failed_compaction_still_emits_the_end_event(tmp_path: Path) -> None:
    """A summarizer failure must not leave the status row stuck on compacting."""

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    events: list[dict] = []

    async def collect(event: dict) -> None:
        events.append(event)

    async def broken_compact(*args, **kwargs):
        raise RuntimeError("summarizer unavailable")

    agent.set_event_handler(collect)
    try:
        agent.context_compactor.compact = broken_compact  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="summarizer unavailable"):
            asyncio.run(agent._maybe_compact(trigger="manual", force=True))
        assert [event["type"] for event in events] == [
            "compaction_start",
            "compaction_end",
        ]
    finally:
        agent.close()


def test_budget_and_overhead_are_cached(tmp_path: Path) -> None:
    """G12: repeated _budget()/_schema_overhead() calls hit the caches
    instead of re-resolving the window and re-dumping tool definitions."""
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        first = agent._budget()
        second = agent._budget()
        assert first.window == second.window == 40_000
        assert agent._window_cache
        overhead = agent._schema_overhead()
        assert overhead == agent._schema_overhead()
        assert agent._overhead_cache
        agent.reset()
        assert agent._window_cache == {}
        assert agent._overhead_cache == {}
    finally:
        agent.close()


def test_context_status_is_the_anchored_prompt_size(tmp_path: Path) -> None:
    """The context gauge reads the real prompt size, not a fresh estimate.

    ``context_status`` must return the meter's anchored count: the
    provider-reported prompt tokens of the last request plus only the
    messages appended after it. Re-estimating the whole list would drift
    with every large tool result and would be the "random approximation"
    the gauge is supposed to avoid.
    """

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(
            auto_compact=False, window_overrides={"test/model": 40_000}
        )
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        messages = [
            Message(role="system", content="system prompt"),
            Message(role="user", content="earlier request"),
            Message(role="assistant", content="x" * 700),
            Message(role="user", content="follow-up " + "y" * 700),
        ]
        agent.messages = messages
        # The provider reported the first two messages as a 30k prompt.
        agent._meter.observe({"prompt_tokens": 30_000}, 2, "test/model")

        status = agent.context_status()

        assert status["model"] == "test/model"
        assert status["window"] == 40_000
        assert status["window_source"] == "override"
        assert status["window_assumed"] is False
        assert status["tokens"] == 30_000 + estimate_messages(messages[2:])
        # Deliberately not the whole-list estimate.
        assert status["tokens"] != (
            estimate_messages(messages) + agent._schema_overhead()
        )
    finally:
        agent.close()


def test_fallback_usage_anchors_under_the_fallback_model() -> None:
    """G13: usage from a fallback model is anchored under that model's
    name, not the primary's, so the meter does not mix windows."""
    meter = TokenMeter()
    meter.observe({"prompt_tokens": 5_000}, sent_count=10, model="fallback/model")
    assert meter.model == "fallback/model"
    messages = [Message(role="user", content="hi")] * 12
    # Anchored for the fallback model...
    assert meter.current(messages, model="fallback/model") >= 5_000
    # ...but not usable for a different model: it falls back to estimating.
    assert meter.current(messages, model="primary/model") < 5_000


def test_cli_compaction_status_and_clamp_messages(tmp_path: Path) -> None:
    """G14: /compaction status prints a readable summary (not raw JSON),
    and auto 100% reports the 95% clamp instead of claiming 100%."""
    from unboundcode.cli import _handle_compaction_command

    class StubAgent:
        def __init__(self) -> None:
            self.trigger_pct: float | None = None

        def context_status(self) -> dict:
            return {
                "model": "test/model",
                "window": 40_000,
                "window_source": "override",
                "window_assumed": False,
                "tokens": 12_345,
                "trigger": 32_000,
                "target": 16_000,
                "hard_limit": 36_800,
                "auto": True,
                "trigger_pct": 0.80,
                "checkpoints": 2,
                "pinned_rules": 1,
                "last_checkpoint": {
                    "n": 2,
                    "kind": "llm",
                    "trigger": "auto",
                    "tokens_before": 35_000,
                    "tokens_after": 16_100,
                },
            }

        def set_compaction_auto(self, *, enabled=None, trigger_pct=None) -> None:
            if trigger_pct is not None:
                self.trigger_pct = max(0.05, min(0.95, float(trigger_pct)))

        def _trigger_pct(self) -> float:
            return self.trigger_pct if self.trigger_pct is not None else 0.80

    agent = StubAgent()
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)
    asyncio.run(
        _handle_compaction_command("/compaction status", agent, console, classic=False)
    )
    status_out = buffer.getvalue()
    assert "12,345" in status_out
    assert "30.9%" in status_out
    assert "Last checkpoint #2" in status_out
    assert '"tokens"' not in status_out

    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)
    asyncio.run(
        _handle_compaction_command("/compaction auto 100%", agent, console, classic=False)
    )
    clamp_out = buffer.getvalue()
    assert "clamped" in clamp_out
    assert "95%" in clamp_out


# 21 ── Plan-consistency regressions, round 3 (items 1, 2, 3, 5, 6) ────────


def test_cancelled_summary_is_not_swallowed_into_fallback() -> None:
    """Item 1 (plan 5.5): a CancelledError during the main summary call must
    propagate. It must not be converted into the extractive fallback even
    when the request is over the hard limit, and nothing is persisted."""
    persisted: list = []
    compactor = ContextCompactor(CancellingProvider())
    budget = tiny_budget(trigger=1_500, target=900, keep=400, hard=2_000)
    messages = conversation(turns=8, chars=400)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            compactor.compact(
                messages,
                trigger="overflow",
                force=True,
                budget=budget,
                persist=lambda checkpoint: persisted.append(checkpoint) or True,
                tokens_before=9_999,
            )
        )
    assert persisted == []
    # The input list is untouched: no checkpoint, no cleared markers.
    assert all(
        "tool result cleared" not in (message.content or "")
        for message in messages
    )


def test_looks_like_error_parses_exit_and_status_codes() -> None:
    """Item 2 (plan 5.4): exit codes count only when non-zero (negatives
    included); HTTP statuses count only at 400+."""
    from unboundcode.context_engine.checkpoint import looks_like_error

    assert not looks_like_error("status code 200")
    assert not looks_like_error("status code: 204 No Content")
    assert looks_like_error("status code 500")
    assert looks_like_error("HTTP 404: status code 404")
    assert looks_like_error("exit code -1")
    assert looks_like_error("exit code: 2")
    assert looks_like_error("exit status=3")
    assert not looks_like_error("exit code 0")
    assert not looks_like_error("exit code: 0, all tests passed")
    assert looks_like_error("Error: file not found")
    assert not looks_like_error("all good")


def test_validation_abort_keeps_original_including_stage_a() -> None:
    """Item 3 (plan 5.5/5.6): when the compacted list fails validation, the
    result carries no messages at all — stage-A clearing already applied is
    not swapped in either."""
    from unboundcode.context_engine import compaction as compaction_module

    messages = [Message(role="system", content="sys", seq=0)]
    seq = 1
    for index in range(3):
        messages.append(
            _call(f"call{index}", "file_read", {"path": f"f{index}.py"}, seq)
        )
        seq += 1
        messages.append(
            _result(f"call{index}", "file_read", "x" * 3_000, seq)
        )
        seq += 1
        messages.append(_assistant(f"answer {index}", seq))
        seq += 1
    messages.append(_user("latest question", seq))
    seq += 1
    messages.append(_assistant("latest answer", seq))

    original = compaction_module.validate_message_list

    def broken_validate(candidate):
        raise ValueError("two adjacent assistant messages")

    compaction_module.validate_message_list = broken_validate
    try:
        result = asyncio.run(
            ContextCompactor(FakeProvider()).compact(
                messages,
                trigger="manual",
                force=True,
                budget=tiny_budget(trigger=1_500, target=900, keep=400),
                tokens_before=9_999,
            )
        )
    finally:
        compaction_module.validate_message_list = original

    assert not result.ok
    assert result.method == "none"
    assert result.messages is None
    assert result.reason is not None
    assert result.reason.startswith("invalid compacted list")
    assert result.checkpoint is None


def test_parse_summary_without_goal_excludes_rule_lines_from_narrative() -> None:
    """Item 5 (plan 5.4): with RULES present but no GOAL, dash lines are
    rules and must not also appear inside the returned narrative."""
    from unboundcode.context_engine.compaction import parse_summary

    text = (
        "## RULES\n"
        "- Always run pytest before finishing\n"
        "- Never commit directly to main\n"
        "The task is to fix the auth bug.\n"
        "Progress so far: edited auth.py.\n"
    )
    summary, rules = parse_summary(text)
    assert rules == [
        "Always run pytest before finishing",
        "Never commit directly to main",
    ]
    assert "Always run pytest" not in summary
    assert "Never commit" not in summary
    assert "fix the auth bug" in summary
    assert "edited auth.py" in summary


def test_regex_rule_floor_honours_pinned_rules_max() -> None:
    """Item 6 (plan 9): the regex floor stops at the configured
    pinned_rules_max, not a hard-coded 25."""
    from unboundcode.context_engine.checkpoint import rules_regex_floor

    messages = [
        _user("\n".join(f"Always do thing number {i}" for i in range(40)), 1)
    ]
    assert len(rules_regex_floor(messages)) == 25
    assert len(rules_regex_floor(messages, max_items=40)) == 40
    assert len(rules_regex_floor(messages, max_items=5)) == 5


def test_compaction_floor_uses_configured_pinned_rules_max() -> None:
    """Item 6: with pinned_rules_max above 25, the extractive fallback
    keeps more than 25 floor rules (previously capped at 25)."""
    rules = [f"Always follow rule number {i}" for i in range(30)]
    messages = [Message(role="system", content="sys", seq=0)]
    seq = 1
    for index, rule in enumerate(rules):
        messages.append(_user(rule + " " + "u" * 200, seq))
        seq += 1
        messages.append(_assistant(f"answer {index} " + "a" * 200, seq))
        seq += 1
    config = ContextConfig(pinned_rules_max=30)
    result = asyncio.run(
        ContextCompactor(
            FakeProvider(error=RuntimeError("summarizer down")), config=config
        ).compact(
            messages,
            trigger="overflow",
            force=True,
            budget=tiny_budget(trigger=1_500, target=900, keep=400, hard=2_000),
            tokens_before=9_999,
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.checkpoint.kind == "extractive"
    assert len(result.checkpoint.pinned_rules) == 30


# 22 ── Final-pass regressions (summary cap, hard chunk cap) ────────────────


def test_cap_summary_caps_a_single_section_summary() -> None:
    """Final pass: a one-section summary with no ``##`` breaks that exceeds
    ``summary_max_tokens`` must still be hard-cut to the cap. The previous
    ``len(parts) > 1`` guard returned it uncapped, breaking the checkpoint
    reserve the budget assumes."""
    from unboundcode.context_engine.budget import estimate_text
    from unboundcode.context_engine.compaction import _cap_summary

    summary = "x" * 20_000
    capped = _cap_summary(summary, 1_500)
    assert estimate_text(capped) <= 1_500
    assert len(capped) < len(summary)


def test_chunk_span_splits_an_oversized_atomic_unit() -> None:
    """Final pass (plan 5.4): the summarizer input cap is hard. One atomic
    unit (assistant tool call + many results) larger than the cap must be
    split per message so no chunk exceeds the cap."""
    from unboundcode.context_engine.budget import estimate_text
    from unboundcode.context_engine.compaction import chunk_span, format_span

    messages = [Message(role="system", content="sys", seq=0)]
    calls = [
        {
            "id": f"c{i}",
            "type": "function",
            "function": {"name": "file_read", "arguments": "{}"},
        }
        for i in range(20)
    ]
    messages.append(
        Message(role="assistant", content="", tool_calls=calls, seq=1)
    )
    for i in range(20):
        messages.append(
            Message(
                role="tool",
                content="r" * 2_000,
                tool_call_id=f"c{i}",
                name="file_read",
                seq=2 + i,
            )
        )
    chunks = chunk_span(messages, cap_tokens=500)
    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_text(format_span(chunk)) <= 500


def test_manual_compaction_repairs_a_turn_cancelled_mid_tool(tmp_path: Path) -> None:
    """Esc during a tool call leaves an assistant call with no result.

    /compaction must close that call before planning the cut. Without the
    repair the validator rejects the tail and the command reports
    "invalid compacted list: tool calls [...] have no result".
    """

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        agent.messages = [
            Message(role="system", content="sys", seq=0),
            *conversation(turns=60, chars=3_000)[1:],
            _user("long task", 500),
            _call("call_1", "bash_execute", {"command": "sleep 30"}, 501),
        ]
        result = asyncio.run(agent.compact_context())
        assert result.ok, result.reason
        assert result.messages is not None
        validate_message_list(result.messages)
        assert any(
            message.role == "tool"
            and message.tool_call_id == "call_1"
            and "cancelled" in (message.content or "")
            for message in result.messages
        )
    finally:
        agent.close()


def test_auto_compaction_still_runs_at_the_hard_limit(tmp_path: Path) -> None:
    """A large fixed overhead must not disable the last-resort cut.

    The default tool schemas plus the system prompt use over half of a small
    model's trigger, so ``auto_helpful`` is false. Above the hard limit the
    next request cannot fit, and auto-compaction must run anyway instead of
    letting the gauge reach 100% while nothing happens.
    """

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=True, window_overrides={"test/model": 16_000})
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    try:
        agent.messages = [
            Message(role="system", content="sys", seq=0),
            *conversation(turns=40, chars=3_000)[1:],
        ]
        budget = agent._budget()
        assert budget.auto_helpful is False
        result = asyncio.run(agent._maybe_compact(trigger="auto"))
        assert result.ok, result.reason
        assert agent._checkpoint is not None
    finally:
        agent.close()


# 23 ── Review regressions: source fidelity, active requests, retry, parse ──


def test_stage_a_clear_keeps_original_content_for_summary_and_state() -> None:
    """Cleared tool results must still reach state extraction and the summary."""

    provider = FakeProvider()
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("old question " + "u" * 300, 1),
        _call("c1", "bash_execute", {"command": "pytest"}, 2),
        _result(
            "c1",
            "bash_execute",
            "Error: boom happened\nexit code 1\n" + "x" * 5_000,
            3,
        ),
        _assistant("old answer " + "a" * 300, 4),
        _user("new question " + "q" * 1_200, 5),
        _assistant("latest answer " + "z" * 1_200, 6),
    ]
    result = asyncio.run(
        ContextCompactor(
            provider,
            config=ContextConfig(keep_recent_tool_results=0),
        ).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=300, target=300, keep=100, hard=10_000),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.cleared_results == 1
    assert result.checkpoint.state["errors"]
    assert "boom happened" in result.checkpoint.state["errors"][0]
    assert result.checkpoint.state["commands"] == ["pytest (error)"]
    prompt = provider.prompts[0]
    assert "exit code 1" in prompt
    assert "cleared to save context" not in prompt


def test_stage_a_only_clear_keeps_memory_and_does_not_reset_context(
    tmp_path: Path,
) -> None:
    """A cleared-only in-memory result keeps the current turn's memory part."""

    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(
            auto_compact=True,
            window_overrides={"test/model": 40_000},
            keep_recent_tool_results=0,
        )
    )
    agent = EnhancedAgentLoop(
        provider=OverflowProvider(),
        tools=[],
        project_path=tmp_path,
        enable_memory=False,
        memory_read_only=True,
        enable_audit=False,
        enable_heartbeat=False,
        auto_route_model=False,
        sessions_dir=tmp_path / "sessions",
        console=Console(file=io.StringIO()),
        settings=settings,
    )
    stripped = 0
    briefs = 0

    class StubMemory:
        def strip_for_compaction(self, messages):
            nonlocal stripped
            stripped += 1
            return messages

        def request_brief(self) -> None:
            nonlocal briefs
            briefs += 1

    agent.memory_context = StubMemory()  # type: ignore[assignment]
    marker = (
        '\n\n<unboundcode_memory turn="1">\nPROJECT BRIEF\n'
        "</unboundcode_memory>"
    )
    agent.messages = [
        Message(role="system", content="sys", seq=0),
        _user("question", 1),
        _call("c1", "bash_execute", {"command": "pytest"}, 2),
        _result("c1", "bash_execute", "old " * 25_000, 3),
        _assistant("done", 4),
        _user("next question" + marker, 5),
        _assistant("ok", 6),
    ]
    try:
        result = asyncio.run(agent._maybe_compact(trigger="auto"))
        assert result.method == "cleared"
        assert result.ok
        assert result.checkpoint is None
        assert stripped == 0
        assert briefs == 0
        assert any(
            "<unboundcode_memory" in (message.content or "")
            for message in agent.messages
        )
    finally:
        agent.close()


def test_active_request_is_empty_when_the_tail_starts_with_a_user_turn() -> None:
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("old request " + "o" * 600, 1),
        _assistant("old answer " + "a" * 600, 2),
        _user("new request", 3),
        _assistant("new answer", 4),
    ]
    result = asyncio.run(
        ContextCompactor(FakeProvider(), config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=2_000, keep=100),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.messages is not None
    assert result.messages[-2].content == "new request"
    assert result.checkpoint.active_request == ""


def test_synthetic_user_messages_are_not_active_requests_or_pinned_rules() -> None:
    stuck = "[SYSTEM] You MUST stop using tools and provide your final answer NOW."
    provider = FakeProvider(
        response=f"## RULES\n- {stuck}\n## GOAL\nx\n## NEXT\ny\n"
    )
    messages = [
        Message(role="system", content="sys", seq=0),
        _user("Real task", 1),
        _call("c1", "bash_execute", {"command": "sleep 5"}, 2),
        _result("c1", "bash_execute", "r" * 1_000, 3),
        Message(role="user", content=stuck),
        _call("c2", "bash_execute", {"command": "echo ok"}, 4),
        _result("c2", "bash_execute", "ok", 5),
    ]
    result = asyncio.run(
        ContextCompactor(provider, config=ContextConfig()).compact(
            messages,
            trigger="manual",
            force=True,
            budget=tiny_budget(trigger=10, target=2_000, keep=100),
        )
    )
    assert result.ok and result.checkpoint is not None
    assert result.checkpoint.active_request == "Real task"
    assert result.checkpoint.pinned_rules == []
    assert result.rules_dropped >= 1


def test_parse_summary_accepts_reordered_sections() -> None:
    from unboundcode.context_engine.compaction import parse_summary

    text = (
        "## GOAL\nFix the auth bug\n"
        "## PROGRESS\nEdited auth.py\n"
        "## RULES\n- Always run pytest\n"
        "## NEXT\nRun tests\n"
    )
    summary, rules = parse_summary(text)
    assert rules == ["Always run pytest"]
    assert "Fix the auth bug" in summary
    assert "Edited auth.py" in summary
    assert "Run tests" in summary
    assert "Always run pytest" not in summary


class _AlwaysOverflowProvider:
    """Always overflows a normal request; answers compaction prompts."""

    config = ProviderConfig(model="test/model")

    def __init__(self) -> None:
        self.primary_calls = 0
        self.summary_prompts: list[str] = []

    async def chat(
        self,
        messages: list[Message],
        tools=None,
        temperature: float = 0.7,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMResponse:
        prompt = messages[0].content or ""
        if COMPACTION_PROMPT_MARKER in prompt:
            self.summary_prompts.append(prompt)
            return LLMResponse(content=VALID_SUMMARY, usage={"prompt_tokens": 10})
        self.primary_calls += 1
        raise RuntimeError("maximum context length exceeded")


def test_overflow_retry_compacts_only_once_per_request(tmp_path: Path) -> None:
    from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

    settings = Settings(
        context=ContextConfig(auto_compact=False, window_overrides={"test/model": 40_000})
    )
    provider = _AlwaysOverflowProvider()

    async def scenario() -> tuple[str, int]:
        agent = EnhancedAgentLoop(
            provider=provider,
            tools=[],
            project_path=tmp_path,
            enable_memory=False,
            memory_read_only=True,
            enable_audit=False,
            enable_heartbeat=False,
            auto_route_model=False,
            sessions_dir=tmp_path / "sessions",
            console=Console(file=io.StringIO()),
            settings=settings,
        )
        agent._restored_messages = conversation(turns=20, chars=2_000)[1:]
        attempts = 0
        original_compact = agent.context_compactor.compact

        async def counting_compact(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            return await original_compact(*args, **kwargs)

        agent.context_compactor.compact = counting_compact  # type: ignore[method-assign]
        try:
            answer = await agent.run("now")
        finally:
            agent.close()
        return answer, attempts

    answer, attempts = asyncio.run(scenario())
    assert provider.primary_calls == 2
    assert attempts == 1
    assert len(provider.summary_prompts) == 1
    assert answer.startswith("Error:")

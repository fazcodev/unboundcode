"""Window resolution, compaction thresholds, and token accounting.

Token counts decide when compaction runs. Message counts do not: a single
tool result can outweigh fifty short turns. The window comes from the model
used for the request, in this order: a configured override, the live catalog
for the model's vendor, LiteLLM's model table, the router's model spec, then a
conservative 128k default. Ollama asks the local daemon, because LiteLLM's
Ollama entries are placeholders.

Estimates drift, so the meter anchors on the provider's real
``usage.prompt_tokens`` after every response and only estimates the messages
added since. Code and JSON tokenize denser than prose, so the estimate uses
3.5 characters per token, which errs safe.
"""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Iterable

CHARS_PER_TOKEN = 3.5
DEFAULT_WINDOW = 128_000
# Rules, active request, summary, and state must fit inside this reserve.
CHECKPOINT_RESERVE = 6_000

# Every message carries role and framing overhead beyond its text.
_MESSAGE_OVERHEAD = 4

# LiteLLM's debug flag is process-wide, so silence it under one lock.
_LITELLM_PRINT_LOCK = threading.Lock()

# Providers that serve their own models. A model from one of these vendors has
# the vendor's window no matter which route reaches it, so the live OpenRouter
# catalog can correct a stale LiteLLM entry. Third-party hosts (Groq, Together,
# Fireworks, Cerebras) are excluded: their serving limits can be smaller than
# the model's own maximum, and LiteLLM already tracks each host.
_NATIVE_VENDORS = {
    "openai": "openai",
    "anthropic": "anthropic",
    "gemini": "google",
    "deepseek": "deepseek",
    "xai": "x-ai",
    "mistral": "mistralai",
}

# One daemon answer per pulled model; None means "asked, got nothing".
_OLLAMA_WINDOW_CACHE: dict[str, int | None] = {}


def message_role(message: Any) -> str:
    """Read the role from a Message object or a message dict."""

    if isinstance(message, dict):
        return str(message.get("role") or "")
    return str(getattr(message, "role", "") or "")


def message_content(message: Any) -> str | None:
    """Read text content, flattening multimodal parts to text."""

    value = (
        message.get("content")
        if isinstance(message, dict)
        else getattr(message, "content", None)
    )
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                parts.append("[non-text content]")
        return "".join(parts)
    return str(value)


def message_tool_calls(message: Any) -> list[Any]:
    value = (
        message.get("tool_calls")
        if isinstance(message, dict)
        else getattr(message, "tool_calls", None)
    )
    return list(value) if value else []


def estimate_text(text: str) -> int:
    """Estimated tokens for a string."""

    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_message(message: Any) -> int:
    """Estimated tokens for one message, including its tool call payload."""

    total = estimate_text(message_content(message) or "") + _MESSAGE_OVERHEAD
    tool_calls = message_tool_calls(message)
    if tool_calls:
        try:
            payload = json.dumps(tool_calls, default=str)
        except (TypeError, ValueError):
            payload = str(tool_calls)
        total += estimate_text(payload)
    return total


def estimate_messages(messages: Iterable[Any]) -> int:
    """Estimated tokens for a list of messages."""

    return sum(estimate_message(message) for message in messages)


def _bare(model: str) -> str:
    """Drop a LiteLLM provider prefix: ``gemini/gemini-2.5-pro`` -> ``gemini-2.5-pro``."""

    return (model or "").strip().rsplit("/", 1)[-1]


def _override(overrides: dict[str, int], model: str) -> int | None:
    if not overrides:
        return None
    if model in overrides:
        return int(overrides[model])
    wanted = _bare(model)
    for key, value in overrides.items():
        if _bare(key) == wanted:
            return int(value)
    return None


# Suffixes OpenRouter puts after a model id. Every variant serves the same
# context window, but LiteLLM's table usually keys only the undecorated id.
_OPENROUTER_VARIANTS = (
    ":free",
    ":nitro",
    ":floor",
    ":extended",
    ":online",
    ":thinking",
    ":beta",
)


def _litellm_candidates(model: str) -> list[str]:
    """Spelling variants to try against LiteLLM's table, most specific first.

    LiteLLM keys differ by provider: OpenAI models are bare (``gpt-4o``),
    Anthropic/Gemini/Ollama entries are prefixed (``anthropic/claude-...``,
    ``gemini/gemini-...``, ``ollama/llama3.1``), and OpenRouter entries keep
    the full ``openrouter/<vendor>/<model>`` path. Trying only the raw id
    and its bare tail misses most of those.
    """

    candidates: list[str] = []
    seen: set[str] = set()

    def add(value: str) -> None:
        value = (value or "").strip()
        if value and value not in seen:
            seen.add(value)
            candidates.append(value)

    add(model)
    bare = _bare(model)
    add(bare)
    # A saved OpenRouter pick is bare (``meta/muse-ember-1.1:free``), while
    # the table keys either that vendor path or the openrouter/ one. Both are
    # tried, then the same spellings without the variant suffix: a ``:free``
    # model has its base model's window, and the table often lists only that.
    openrouter_forms = [model]
    if model.startswith("openrouter/"):
        openrouter_forms.append(model[len("openrouter/") :])
    else:
        openrouter_forms.append(f"openrouter/{model}")
    for form in list(openrouter_forms):
        for suffix in _OPENROUTER_VARIANTS:
            if form.endswith(suffix):
                openrouter_forms.append(form[: -len(suffix)])
                break
    for form in openrouter_forms:
        add(form)
    # Strip a LiteLLM routing prefix, then re-add the canonical ones. Never
    # guess ollama/: LiteLLM's Ollama lookup contacts the local daemon, so a
    # model owned by another provider paid a multi-second refused connection
    # on the first prompt paint just to read a window it does not use here.
    for prefix in (
        "anthropic/",
        "gemini/",
        "openai/",
        "deepseek/",
        "xai/",
        "groq/",
        "mistral/",
        "together_ai/",
        "fireworks_ai/",
        "perplexity/",
        "cerebras/",
    ):
        add(f"{prefix}{bare}")
    return candidates


def _litellm_window(model: str) -> int | None:
    """Ask LiteLLM for the model's input window.

    It resolves OpenAI names but misses several Gemini, Claude, and Ollama
    spellings, so it cannot be the only source. An id whose first segment is
    not a known provider makes LiteLLM print its red provider banner before
    raising, so the lookup runs with debug output suppressed: a window check
    must never paint an error over the user's chat.
    """

    try:
        import litellm
    except Exception:  # noqa: BLE001 - resolution must never fail a turn
        return None
    candidates = _litellm_candidates(model)
    # Direct table lookup first: exact, cheap, and covers keys get_model_info
    # refuses (e.g. the openrouter/ entries LiteLLM ships).
    try:
        from litellm import model_cost

        for candidate in candidates:
            entry = model_cost.get(candidate)
            if entry:
                value = entry.get("max_input_tokens")
                if value:
                    try:
                        return int(value)
                    except (TypeError, ValueError):
                        continue
    except Exception:  # noqa: BLE001 - table shape is LiteLLM's business
        pass
    for candidate in candidates:
        if not candidate:
            continue
        if candidate.startswith("ollama/"):
            # get_model_info probes the local Ollama server for these ids.
            # The direct table lookup above already covers every id LiteLLM
            # knows; an unmapped one must fall through, not wait for a daemon.
            continue
        try:
            with _LITELLM_PRINT_LOCK:
                previous = litellm.suppress_debug_info
                litellm.suppress_debug_info = True
                try:
                    info = litellm.get_model_info(candidate)
                finally:
                    litellm.suppress_debug_info = previous
        except Exception:  # noqa: BLE001 - unknown ids are expected
            continue
        value = (info or {}).get("max_input_tokens")
        if value:
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
    return None


def _router_window(model: str) -> int | None:
    """Find the model's spec in the router's tiers and free list."""

    try:
        from unboundcode.routing.router import DEFAULT_MODEL_TIERS, FREE_MODELS
    except Exception:  # noqa: BLE001 - a broken import cannot block compaction
        return None
    wanted = _bare(model)
    specs = [spec for tier in DEFAULT_MODEL_TIERS.values() for spec in tier]
    specs.extend(FREE_MODELS)
    for spec in specs:
        if _bare(spec.model_id) == wanted:
            return int(spec.max_context)
    return None


def _openrouter_window(model: str) -> int | None:
    """OpenRouter catalog context_length (LiteLLM knows only ~21 of its ids)."""

    if not model.startswith("openrouter/"):
        return None
    try:
        from unboundcode.onboarding import openrouter_context_length
    except Exception:  # noqa: BLE001 - resolution must never fail a turn
        return None
    try:
        return openrouter_context_length(model)
    except Exception:  # noqa: BLE001
        return None


def _vendor_catalog_window(model: str, provider: str | None) -> int | None:
    """The vendor's own window from the live catalog, for a native route.

    A native id is bare (``gpt-5.1-2025-11-13``); the catalog keys it under
    ``openai/gpt-5.1``. LiteLLM lags behind vendor releases (272k for a 400k
    model), and the resulting early compaction is exactly what this fixes.
    """

    vendor = _NATIVE_VENDORS.get((provider or "").strip())
    if not vendor:
        return None
    bare = _bare(model)
    if bare.startswith(f"{vendor}/"):
        bare = bare[len(vendor) + 1 :]
    if not bare:
        return None
    try:
        from unboundcode.onboarding import openrouter_vendor_context_length
    except Exception:  # noqa: BLE001 - resolution must never fail a turn
        return None
    try:
        return openrouter_vendor_context_length(vendor, bare)
    except Exception:  # noqa: BLE001
        return None


def _ollama_window(model: str) -> int | None:
    """Ask a running Ollama daemon for the pulled model's real window.

    LiteLLM's ``ollama/`` table is a placeholder (8192 for llama3.1, whose
    real window is 131072), so it cannot be trusted for local models. The
    daemon reports the model's architecture length, or its explicit
    ``num_ctx`` when the Modelfile sets one. A missing daemon is normal and
    falls through to the router table.
    """

    name = (model or "").split("/", 1)[-1].strip()
    if not name:
        return None
    if name in _OLLAMA_WINDOW_CACHE:
        return _OLLAMA_WINDOW_CACHE[name]

    base = (
        os.environ.get("OLLAMA_API_BASE")
        or os.environ.get("OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    ).strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"

    window: int | None = None
    try:
        import urllib.request

        request = urllib.request.Request(
            f"{base}/api/show",
            data=json.dumps({"model": name}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=1.0) as response:
            payload = json.load(response)
        # An explicit num_ctx is the context the daemon actually serves.
        for line in str(payload.get("parameters") or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0] == "num_ctx":
                window = int(parts[1])
                break
        if not window:
            lengths = []
            for key, value in (payload.get("model_info") or {}).items():
                if str(key).endswith(".context_length"):
                    try:
                        lengths.append(int(value))
                    except (TypeError, ValueError):
                        continue
            window = max(lengths) if lengths else None
    except Exception:  # noqa: BLE001 - no daemon is a normal state
        window = None
    _OLLAMA_WINDOW_CACHE[name] = window
    return window


def _catalog_alias_window(model: str) -> int | None:
    """Window for a ``...-latest`` id the installed tables do not know.

    Used after LiteLLM fails: a host may list a model before LiteLLM adds an
    entry, while the catalog already knows the current version.
    """

    try:
        from unboundcode.onboarding import openrouter_alias_context_length
    except Exception:  # noqa: BLE001 - resolution must never fail a turn
        return None
    try:
        return openrouter_alias_context_length(model)
    except Exception:  # noqa: BLE001
        return None


def _provider_qualified(model: str, provider: str | None) -> str | None:
    """Routing-prefixed spelling of a stored id for the active provider.

    Saved picks keep the id bare (``meta/muse-ember-1.1:free``) so switching
    providers never doubles a prefix. A table lookup needs the route though:
    an OpenRouter vendor path means nothing to LiteLLM without
    ``openrouter/``, and it fell through to the 128k default.
    """

    provider = (provider or "").strip()
    if not model or not provider:
        return None
    try:
        from unboundcode.onboarding import provider_info

        prefix = str(provider_info(provider).get("prefix") or "")
    except Exception:  # noqa: BLE001 - a window check never fails a turn
        return None
    if prefix and not model.startswith(prefix):
        return f"{prefix}{model}"
    return None


def resolve_window(
    model: str,
    overrides: dict[str, int] | None = None,
    *,
    provider: str | None = None,
) -> tuple[int, str]:
    """Return ``(window, source)`` for the model used for this request.

    ``provider`` is the active transport's catalog name (``openrouter``,
    ``gemini``, ...). It supplies the routing prefix the table needs when the
    stored model id is bare.
    """

    model = (model or "").strip()
    configured = _override(overrides or {}, model)
    if configured:
        return configured, "override"
    if model:
        qualified = _provider_qualified(model, provider) or model
        # The OpenRouter catalog is live and authoritative for its own ids;
        # LiteLLM's copy lags by whole generations (gpt-5: 272k vs 400k), and
        # a stale small window compacts early at 80% of a limit that is wrong.
        for candidate in (qualified, model):
            if candidate.startswith("openrouter/"):
                window = _openrouter_window(candidate)
                if window:
                    return window, "openrouter"
        # A native vendor model has the vendor's window whichever native route
        # serves it, so the live catalog can correct a stale LiteLLM entry.
        for candidate in (qualified, model):
            window = _vendor_catalog_window(candidate, provider)
            if window:
                return window, "catalog"
        # LiteLLM's ollama/ entries are placeholders (8192 for llama3.1, whose
        # real window is 131072), so ask the daemon and the router, never the
        # table, for a local model.
        if qualified.startswith("ollama/"):
            window = _ollama_window(model)
            if window:
                return window, "ollama"
            window = _router_window(qualified)
            if window:
                return window, "router"
        else:
            for candidate in (qualified, model):
                window = _litellm_window(candidate)
                if window:
                    return window, "litellm"
            # A host may list a new model before LiteLLM does. The catalog's
            # ``~vendor/...-latest`` alias still names the current version.
            window = _catalog_alias_window(model)
            if window:
                return window, "catalog"
        for candidate in (qualified, model):
            window = _router_window(candidate)
            if window:
                return window, "router"
    return DEFAULT_WINDOW, "default"


@dataclass(frozen=True)
class Budget:
    """Thresholds derived from one model window."""

    window: int
    source: str = "default"
    assumed: bool = False
    effective_window: int = DEFAULT_WINDOW
    trigger: int = 0
    target: int = 0
    hard: int = 0
    overhead: int = 0
    keep_budget: int = 0

    @property
    def auto_helpful(self) -> bool:
        """False when system prompt and tool schemas eat half the trigger."""

        return self.trigger > 0 and self.overhead <= 0.5 * self.trigger


def compute_budget(
    window: int,
    *,
    source: str = "default",
    assumed: bool = False,
    trigger_pct: float = 0.80,
    trigger_cap_tokens: int | None = None,
    target_pct_of_trigger: float = 0.50,
    hard_limit_pct: float = 0.92,
    overhead: int = 0,
    checkpoint_reserve: int = CHECKPOINT_RESERVE,
) -> Budget:
    """Derive the trigger, target, hard limit, and verbatim-tail budget.

    The trigger is one global session percentage of the *current model's*
    window — the same rule for every model in the session, exactly like
    Claude Code / Command Code: fire when the provider-reported usage
    crosses ``trigger_pct`` of that model's real limit. There is no token
    cap and no reserve shrink by default (both made compaction fire far
    below the model's actual fill); the hard limit at ``hard_limit_pct``
    plus overflow-triggered window learning cover the safety margin a
    reserve used to provide. An explicit ``trigger_cap_tokens`` still
    works for users who want an absolute ceiling on huge windows.
    """

    window = max(1, int(window))
    effective = window
    trigger = max(1, int(trigger_pct * effective))
    if trigger_cap_tokens:
        trigger = min(trigger, int(trigger_cap_tokens))
    target = max(1, int(target_pct_of_trigger * trigger))
    hard = max(trigger, int(hard_limit_pct * effective))
    keep_budget = max(0, target - int(overhead) - int(checkpoint_reserve))
    return Budget(
        window=window,
        source=source,
        assumed=assumed,
        effective_window=effective,
        trigger=trigger,
        target=target,
        hard=hard,
        overhead=int(overhead),
        keep_budget=keep_budget,
    )


class TokenMeter:
    """Exact anchor plus an estimate for the delta.

    ``observe`` records real usage; ``current`` adds the estimate for messages
    sent after the anchored request. Without an anchor it estimates the whole
    list plus the request overhead (tool schemas).
    """

    def __init__(self) -> None:
        self.anchor_tokens = 0
        self.anchor_count = 0
        self.model: str | None = None

    @property
    def anchored(self) -> bool:
        return self.anchor_count > 0

    def invalidate(self) -> None:
        """Forget the anchor after the prefix changes or the model switches."""

        self.anchor_tokens = 0
        self.anchor_count = 0
        self.model = None

    def observe(
        self, usage: dict[str, int] | None, sent_count: int, model: str = ""
    ) -> None:
        """Anchor on a response's real prompt tokens."""

        prompt_tokens = int((usage or {}).get("prompt_tokens", 0) or 0)
        if prompt_tokens <= 0 or sent_count <= 0:
            return
        self.anchor_tokens = prompt_tokens
        self.anchor_count = sent_count
        self.model = model or None

    def current(
        self,
        messages: list[Any],
        *,
        overhead: int = 0,
        model: str | None = None,
    ) -> int:
        """Best token count for this exact message list."""

        usable_anchor = (
            self.anchored
            and (model is None or self.model is None or model == self.model)
            and len(messages) >= self.anchor_count
        )
        if usable_anchor:
            return self.anchor_tokens + estimate_messages(
                messages[self.anchor_count :]
            )
        return estimate_messages(messages) + int(overhead)

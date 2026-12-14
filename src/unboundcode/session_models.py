"""Provider and model switching for a live session.

The transcript lives on the agent, not on the provider, so switching swaps the
transport underneath the same ``messages`` list. That is the same approach
other terminal agents use for ``/model``: one canonical history, a new model
id, and a fresh token meter. The new model's window is checked afterwards; if
the history no longer fits, the caller can compact before the next turn.
"""

from __future__ import annotations

import logging
from typing import Any

from unboundcode.onboarding import (
    load_config,
    load_credential,
    provider_info,
    save_config,
)
from unboundcode.onboarding import (
    provider_names as catalog_provider_names,
)
from unboundcode.terminal_menu import MenuItem

logger = logging.getLogger(__name__)

# Session-state record keys. A session keeps the model and effort it was left
# with, so resuming it continues with the same setup instead of the default.
SESSION_PROVIDER_STATE = "model_provider"
SESSION_MODEL_STATE = "model"
SESSION_EFFORT_STATE = "reasoning_effort"


def provider_names() -> list[str]:
    return list(catalog_provider_names())


def provider_label(provider: str) -> str:
    return str(provider_info(provider).get("name") or provider)


def key_available(provider: str) -> bool:
    """Whether a key is stored or exported; never returns the key itself."""

    info = provider_info(provider)
    if info.get("custom"):
        # A local OpenAI-compatible server may accept no key at all.
        return True
    if info.get("env_var") is None:
        return True
    return bool(load_credential(provider))


def provider_items(*, only_configured: bool = False) -> list[MenuItem]:
    items: list[MenuItem] = []
    for name in provider_names():
        info = provider_info(name)
        if only_configured and not key_available(name):
            continue
        if info.get("custom"):
            note = "custom OpenAI-compatible endpoint"
        elif info.get("env_var") is None:
            note = "local, no key needed"
        elif key_available(name):
            note = "key available"
        else:
            note = "key needed; you can enter it next"
        items.append(MenuItem(name, provider_label(name), note))
    return items


def default_model_for(provider: str) -> str:
    configured = (load_config().get("providers") or {}).get(provider) or {}
    model = str(configured.get("model") or "").strip()
    if model:
        return model
    return str(provider_info(provider).get("default_model") or "")


def normalize_model(provider: str, model: str) -> str:
    """Keep stored ids bare so switching providers never doubles a prefix."""

    value = model.strip()
    prefix = str(provider_info(provider).get("prefix") or "")
    if prefix and value.startswith(prefix):
        return value[len(prefix) :]
    if provider == "openrouter" and value.startswith("openrouter/"):
        return value[len("openrouter/") :]
    return value


def current_choice(agent: Any) -> tuple[str, str]:
    provider = getattr(agent, "provider", None)
    name = str(getattr(provider, "provider_name", "") or "")
    config = getattr(provider, "config", None)
    model = str(getattr(config, "model", "") or "")
    return name, model


def _repoint_dependents(agent: Any, provider: Any) -> None:
    """Update every component that cached the old provider object."""

    if hasattr(agent, "_base_provider"):
        agent._base_provider = provider
    # A manual pick must stick: smart routing would otherwise replace the
    # chosen model on the very next turn.
    if hasattr(agent, "auto_route_model"):
        agent.auto_route_model = False
    router = getattr(agent, "router", None)
    if router is not None and hasattr(router, "preferred_provider"):
        router.preferred_provider = provider.provider_name
    compactor = getattr(agent, "context_compactor", None)
    if compactor is not None and hasattr(compactor, "provider"):
        compactor.provider = provider
    meter = getattr(agent, "_meter", None)
    invalidate = getattr(meter, "invalidate", None)
    if callable(invalidate):
        invalidate()


def switch_provider(
    agent: Any, provider_name: str, *, api_key: str | None = None
) -> tuple[str, str]:
    """Replace the agent's provider, keeping the transcript intact.

    Returns ``(provider, model)``. A missing key is not fatal here: the
    provider is still usable when the key is exported in the shell, and the
    caller can enter one afterwards.
    """

    if provider_name not in provider_names():
        raise ValueError(f"Unknown provider: {provider_name}")
    from unboundcode.providers.llm import Provider

    key = api_key if api_key is not None else load_credential(provider_name)
    model = default_model_for(provider_name)
    previous = getattr(agent, "provider", None)
    provider = Provider(provider_name)
    provider.provider_name = provider_name
    # Usage attribution lives on the provider object; a new transport must not
    # lose the session or task it is reporting for.
    for attr in ("_session_id", "_task_id", "_request_type"):
        if previous is not None and hasattr(previous, attr):
            setattr(provider, attr, getattr(previous, attr))
    # Keep a configured base_url (or a custom provider field) and only change
    # the two values this switch owns.
    updates: dict[str, Any] = {"model": model}
    if key is not None:
        updates["api_key"] = key
    if hasattr(provider.config, "model_copy"):
        provider.config = provider.config.model_copy(update=updates)
    else:
        for field, value in updates.items():
            setattr(provider.config, field, value)
    provider.reasoning_effort = None
    agent.provider = provider
    _repoint_dependents(agent, provider)
    return provider_name, model


def apply_model(agent: Any, model: str, *, provider: str | None = None) -> str:
    """Set the model on the live provider and keep the transcript."""

    value = model.strip()
    if not value:
        raise ValueError("Model id is empty")
    provider_name = provider or current_choice(agent)[0]
    value = normalize_model(provider_name, value)
    current = getattr(agent, "provider", None)
    if current is None or (
        provider_name and getattr(current, "provider_name", "") != provider_name
    ):
        switch_provider(agent, provider_name)
        current = agent.provider
    config = current.config
    if hasattr(config, "model_copy"):
        current.config = config.model_copy(update={"model": value})
    else:
        config.model = value
    current.reasoning_effort = None
    _repoint_dependents(agent, current)
    return value


def default_effort_for(provider: str, model: str) -> str:
    """The effort saved with the default model, when that model accepts it."""

    from unboundcode.reasoning import normalize_effort, supports_effort_level

    configured = (load_config().get("providers") or {}).get(provider) or {}
    level = normalize_effort(str(configured.get("effort") or "")) or ""
    if not level or not model:
        return ""
    return level if supports_effort_level(model, provider, level) else ""


def persist_choice(provider: str, model: str, effort: str = "") -> None:
    """Make the pick the default for new sessions without touching other keys.

    ``effort`` is saved with the model, so the next session starts with both.
    An empty effort clears the stored one: a different model may not accept
    the old level.
    """

    from unboundcode.reasoning import normalize_effort, supports_effort_level

    data = load_config()
    data["default_provider"] = provider
    providers = data.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        data["providers"] = providers
    entry = providers.get(provider)
    if not isinstance(entry, dict):
        entry = {}
        providers[provider] = entry
    normalized = normalize_model(provider, model)
    entry["model"] = normalized
    level = normalize_effort(str(effort or "")) or ""
    if level and supports_effort_level(normalized, provider, level):
        entry["effort"] = level
    else:
        entry.pop("effort", None)
    try:
        save_config(data)
    except Exception:  # noqa: BLE001 - the live switch already succeeded
        logger.warning("Could not save the model choice", exc_info=True)
    # Keep the process-wide settings in step for anything constructed later
    # (a swarm role, a background job) without waiting for a restart.
    try:
        from unboundcode.config import ProviderConfig, get_settings

        live = get_settings()
        live.default_provider = provider
        configured = live.providers.get(provider)
        if configured is not None:
            configured.model = normalized
        else:
            live.providers[provider] = ProviderConfig(model=normalized)
    except Exception:  # noqa: BLE001 - persistence already succeeded
        pass


def _session_handle(agent: Any) -> tuple[Any, Any]:
    """The agent's store and key, falling back to the loaded session."""

    store = getattr(agent, "session_store", None)
    key = getattr(agent, "session_key", None)
    if key is None:
        key = getattr(getattr(agent, "conv_session", None), "key", None)
    return store, key


def persist_session_choice(agent: Any, *, effort: str | None = None) -> bool:
    """Attach the model and effort to the agent's current session.

    Returns False when the session has no file yet; the live choice is
    already set, so the session just has nothing to remember.
    """

    store, key = _session_handle(agent)
    append = getattr(store, "append_state", None)
    if key is None or not callable(append):
        return False
    name, model = current_choice(agent)
    level = effort
    if level is None:
        level = str(
            getattr(getattr(agent, "provider", None), "reasoning_effort", "") or ""
        )
    state = {
        SESSION_PROVIDER_STATE: name,
        SESSION_MODEL_STATE: model,
        SESSION_EFFORT_STATE: str(level or ""),
    }
    try:
        return bool(append(key, state))
    except Exception:  # noqa: BLE001 - the live choice already changed
        logger.warning("Could not save the session model and effort", exc_info=True)
        return False


def restore_session_choice(
    agent: Any, session: Any = None, *, allow_model: bool = True
) -> bool:
    """Apply the model and effort stored on a session to the live agent.

    A stored model is only applied when the live provider can call it, so
    resuming never swaps the provider behind the user's back. A stored effort
    is dropped when the current model does not accept that level.

    Returns True when the live choice changed.
    """

    from unboundcode.reasoning import normalize_effort, supports_effort_level

    session = session if session is not None else getattr(agent, "conv_session", None)
    metadata = getattr(session, "metadata", None) or {}
    if not metadata:
        return False
    stored_provider = str(metadata.get(SESSION_PROVIDER_STATE) or "").strip()
    stored_model = str(metadata.get(SESSION_MODEL_STATE) or "").strip()
    stored_effort = (
        normalize_effort(str(metadata.get(SESSION_EFFORT_STATE) or "")) or ""
    )
    recorded = SESSION_EFFORT_STATE in metadata
    live_provider, live_model = current_choice(agent)
    changed = False
    if allow_model and stored_model and stored_model != live_model and (
        not stored_provider or stored_provider == live_provider
    ):
        try:
            apply_model(agent, stored_model, provider=stored_provider or live_provider)
            changed = True
        except Exception:  # noqa: BLE001 - keep the current model
            logger.warning("Could not restore the session model", exc_info=True)
    target_provider, target_model = current_choice(agent)
    # A session recorded on another provider describes a model this provider
    # cannot call, so its effort does not carry over either.
    same_provider = not stored_provider or stored_provider == target_provider
    level = ""
    if same_provider and stored_effort and supports_effort_level(
        target_model, target_provider, stored_effort
    ):
        level = stored_effort
    provider = getattr(agent, "provider", None)
    current = str(getattr(provider, "reasoning_effort", "") or "")
    if provider is not None and same_provider:
        if level and current != level:
            provider.reasoning_effort = level
            changed = True
        elif not level and recorded and current:
            # The user chose the model default for this session.
            provider.reasoning_effort = None
            changed = True
    return changed


def context_summary(agent: Any) -> dict[str, Any]:
    """Current token use and the new model's window, when available."""

    status = getattr(agent, "context_status", None)
    if not callable(status):
        return {}
    try:
        return dict(status())
    except Exception:  # noqa: BLE001 - a status check never blocks a switch
        return {}


def format_context(summary: dict[str, Any]) -> str:
    """One line that says the history survived and whether it still fits."""

    if not summary:
        return "Context kept; the conversation continues on the new model."
    tokens = int(summary.get("tokens") or 0)
    window = int(summary.get("window") or 0)
    trigger = int(summary.get("trigger") or 0)
    hard = int(summary.get("hard_limit") or 0)
    parts = [f"Context kept (~{tokens:,} tokens"]
    if window:
        parts.append(f" of a {window:,}-token window)")
    else:
        parts.append(")")
    line = "".join(parts)
    if hard and tokens >= hard:
        line += " — over this model's hard limit; run /compaction now."
    elif trigger and tokens >= trigger:
        line += " — above this model's compaction trigger; /compaction will fit it."
    return line


__all__ = [
    "SESSION_EFFORT_STATE",
    "SESSION_MODEL_STATE",
    "SESSION_PROVIDER_STATE",
    "apply_model",
    "context_summary",
    "current_choice",
    "default_effort_for",
    "default_model_for",
    "format_context",
    "key_available",
    "normalize_model",
    "persist_choice",
    "persist_session_choice",
    "provider_items",
    "provider_label",
    "provider_names",
    "restore_session_choice",
    "switch_provider",
]

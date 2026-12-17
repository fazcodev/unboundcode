"""First-run onboarding for UnboundCode.

Provides an interactive setup experience for new users to configure
their provider, API key, model preferences, messaging, soul, and daemon.

The full setup takes someone from `pip install unboundcode` to a fully
autonomous agent in a single guided flow.
"""

import os
import re
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt

from unboundcode.terminal_menu import MenuItem, pick

console = Console()


# Provider configurations (models fetched dynamically)
PROVIDERS = {
    "gemini": {
        "name": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "prefix": "gemini/",
        "default_model": "gemini-3.5-flash",
        "docs_url": "https://ai.google.dev/",
    },
    "openai": {
        "name": "OpenAI",
        "env_var": "OPENAI_API_KEY",
        "prefix": "",
        "default_model": "gpt-4o",
        "docs_url": "https://platform.openai.com/",
    },
    "anthropic": {
        "name": "Anthropic Claude",
        "env_var": "ANTHROPIC_API_KEY",
        "prefix": "",
        "default_model": "claude-sonnet-5",
        "docs_url": "https://console.anthropic.com/",
    },
    "openrouter": {
        "name": "OpenRouter",
        "env_var": "OPENROUTER_API_KEY",
        "prefix": "openrouter/",
        "default_model": "openai/gpt-4o",
        "docs_url": "https://openrouter.ai/keys",
    },
    "deepseek": {
        "name": "DeepSeek",
        "env_var": "DEEPSEEK_API_KEY",
        "prefix": "deepseek/",
        "default_model": "deepseek-v4-pro",
        "docs_url": "https://platform.deepseek.com/api_keys",
    },
    "xai": {
        "name": "xAI Grok",
        "env_var": "XAI_API_KEY",
        "prefix": "xai/",
        "default_model": "grok-4.3",
        "docs_url": "https://console.x.ai/",
    },
    "groq": {
        "name": "Groq",
        "env_var": "GROQ_API_KEY",
        "prefix": "groq/",
        "default_model": "openai/gpt-oss-120b",
        "docs_url": "https://console.groq.com/keys",
    },
    "mistral": {
        "name": "Mistral AI",
        "env_var": "MISTRAL_API_KEY",
        "prefix": "mistral/",
        "default_model": "mistral-large-latest",
        "docs_url": "https://console.mistral.ai/api-keys",
    },
    "together": {
        "name": "Together AI",
        "env_var": "TOGETHER_API_KEY",
        "prefix": "together_ai/",
        "default_model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "docs_url": "https://api.together.ai/settings/api-keys",
    },
    "fireworks": {
        "name": "Fireworks AI",
        "env_var": "FIREWORKS_API_KEY",
        "prefix": "fireworks_ai/",
        "default_model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "docs_url": "https://fireworks.ai/account/api-keys",
    },
    "perplexity": {
        "name": "Perplexity",
        "env_var": "PERPLEXITY_API_KEY",
        "prefix": "perplexity/",
        "default_model": "sonar",
        "docs_url": "https://www.perplexity.ai/settings/api",
    },
    "cerebras": {
        "name": "Cerebras",
        "env_var": "CEREBRAS_API_KEY",
        "prefix": "cerebras/",
        "default_model": "gpt-oss-120b",
        "docs_url": "https://cloud.cerebras.ai/",
    },
    "ollama": {
        "name": "Ollama (Local)",
        "env_var": None,
        "prefix": "ollama/",
        "default_model": "llama3.2",
        "docs_url": "https://ollama.ai/",
    },
}

# The pickers use this sentinel instead of a catalog key: a custom provider has
# no fixed key, prefix, or default model, so the user describes it instead.
CUSTOM_PROVIDER = "__custom__"


def provider_names(*, include_custom: bool = True) -> list[str]:
    """Catalog providers in display order, then configured custom ones."""

    names = list(PROVIDERS)
    if include_custom:
        configured = load_config().get("providers")
        if isinstance(configured, dict):
            names.extend(name for name in configured if name not in PROVIDERS)
    return names


def provider_info(provider: str) -> dict[str, Any]:
    """Catalog metadata, or a synthetic entry for a custom provider.

    A custom provider only exists in ``config.yaml``, so every surface that used
    to look it up in ``PROVIDERS`` reads it here instead.
    """

    info = PROVIDERS.get(provider)
    if info is not None:
        return dict(info)
    configured = load_config().get("providers")
    entry = configured.get(provider) if isinstance(configured, dict) else None
    if not isinstance(entry, dict):
        return {}
    return {
        "name": str(entry.get("label") or provider),
        "env_var": None,
        "prefix": "",
        "default_model": str(entry.get("model") or ""),
        "docs_url": "",
        "base_url": str(entry.get("base_url") or ""),
        "custom": True,
    }


def provider_label(provider: str) -> str:
    """Display name for a built-in or custom provider."""

    return str(provider_info(provider).get("name") or provider)


def _slugify_provider(value: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", value.strip().lower()).strip("-._")


def save_custom_provider(
    name: str, base_url: str, model: str, api_key: str | None = None
) -> str:
    """Persist an OpenAI-compatible endpoint and return its provider id.

    The entry keeps LiteLLM's routing name (``openai``) plus the base URL, so a
    later session reaches the same endpoint without repeating the prompts.
    """

    slug = _slugify_provider(name)
    if not slug:
        raise ValueError("Provider name is required")
    if slug in PROVIDERS:
        raise ValueError(f"'{slug}' is a built-in provider")
    if not base_url.strip().startswith(("http://", "https://")):
        raise ValueError("Base URL must start with http:// or https://")
    if not model.strip():
        raise ValueError("Model id is required")

    config = load_config()
    providers = config.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    entry = providers.get(slug)
    if not isinstance(entry, dict):
        entry = {}
    entry.update(
        {
            "model": model.strip(),
            "base_url": base_url.strip(),
            "provider": "openai",
        }
    )
    entry.setdefault("label", name.strip() or slug)
    providers[slug] = entry
    config["providers"] = providers
    save_config(config)
    if api_key:
        save_credential(slug, api_key)
    return slug


def _keys_available() -> bool:
    """True when a line can be read key by key from this terminal."""

    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError, OSError):
        return False


def ask_text(
    label: str,
    *,
    default: str = "",
    password: bool = False,
    hint: str = "Esc: cancel and go back",
) -> str | None:
    """Read one line of text; Esc cancels and returns ``None``.

    ``Prompt.ask`` cannot see Escape, so this reads keys itself with the same
    reader as the chat prompt. A shell without a raw keyboard falls back to
    the normal prompt, where Ctrl+C is the only way out.
    """

    if not _keys_available():
        return Prompt.ask(label, default=default, password=password).strip()

    from rich.live import Live
    from rich.text import Text

    from unboundcode.agent.terminal_keys import (
        KeyReader,
        MouseEvent,
        PasteEvent,
    )

    value = ""

    def line() -> Text:
        shown = "*" * len(value) if password else value
        return Text.assemble(
            (f"{label}: ", "bold"),
            (shown, "cyan"),
            ("▏", "dim"),
            (f"\n{hint}", "dim"),
        )

    with KeyReader(mouse=False) as reader:
        live = Live(
            line(),
            console=console,
            auto_refresh=False,
            transient=True,
            vertical_overflow="crop",
        )
        live.start(refresh=True)
        try:
            while True:
                key = reader.read(0.05)
                if key is None:
                    continue
                if key == "resize":
                    live.update(line(), refresh=True)
                    continue
                if key in ("esc", "interrupt"):
                    return None
                if key == "enter":
                    return value.strip() or default
                if key in ("backspace", "ctrl_backspace"):
                    value = value[:-1]
                elif isinstance(key, PasteEvent):
                    value += key.text.replace("\n", " ").replace("\r", " ")
                elif isinstance(key, MouseEvent):
                    continue
                elif key == "tab":
                    value += "    "
                elif isinstance(key, str) and len(key) == 1 and key.isprintable():
                    value += key
                else:
                    continue
                live.update(line(), refresh=True)
        finally:
            live.stop()


def prompt_custom_provider() -> tuple[str, str] | None:
    """Ask for an OpenAI-compatible endpoint. Returns ``(provider, model)``.

    Esc at any question cancels the whole form and returns ``None``; nothing
    is saved until every answer is in.
    """

    def cancelled() -> None:
        console.print(
            "[dim]Custom provider cancelled; the provider was not changed.[/dim]"
        )

    console.print()
    console.print("[bold]Custom provider[/bold]")
    console.print(
        "[dim]Any OpenAI-compatible API works: LM Studio, vLLM, Azure OpenAI, "
        "or a hosted gateway.[/dim]"
    )
    console.print("[dim]Press Esc at any question to go back.[/dim]\n")
    name = ask_text("Name (used in config.yaml)")
    if name is None:
        cancelled()
        return None
    slug = _slugify_provider(name)
    if not slug:
        console.print("[red]A provider name is required.[/red]")
        return None
    if slug in PROVIDERS:
        console.print(f"[red]'{slug}' is built in — pick another name.[/red]")
        return None
    base_url = ask_text("Base URL", default="https://api.example.com/v1")
    if base_url is None:
        cancelled()
        return None
    model = ask_text("Model id")
    if model is None:
        cancelled()
        return None
    api_key = ask_text("API key (blank for a local server)", password=True)
    if api_key is None:
        cancelled()
        return None
    api_key = api_key.strip() or None
    try:
        save_custom_provider(name, base_url, model, api_key)
    except ValueError as error:
        console.print(f"[red]{error}[/red]")
        return None
    console.print(f"[green]✓ Custom provider saved:[/green] {provider_label(slug)}")
    return slug, model


# model id -> context_length, filled by _openrouter_catalog(). LiteLLM's
# table carries only a handful of openrouter/ entries, so the catalog's own
# context_length is the authoritative window source for OpenRouter models.
_OPENROUTER_CONTEXT: dict[str, int] = {}
# model id -> the name OpenRouter shows on its site. Our picker shows the id,
# because that is what the request sends, and this beside it so the row reads
# "Recursive: Flint 1.1" next to ``recursive/flint-v1.1:free``.
_OPENROUTER_NAMES: dict[str, str] = {}
# model id -> the effort levels OpenRouter publishes in ``supported_efforts``.
# An empty tuple means the model exposes no effort selection. A missing key
# means the catalog has no reasoning data for that id.
_OPENROUTER_EFFORTS: dict[str, tuple[str, ...]] = {}
# model id -> True when OpenRouter's live pricing is $0/$0. LiteLLM's table
# can list a paid route at $0 (observed: ``meta/muse-ember``), so free-tier
# affordability must trust the live catalog over the installed table.
_OPENROUTER_FREE: dict[str, bool] = {}
_OPENROUTER_FETCHED = False
# A failed fetch is remembered briefly. Window resolution runs on the first
# prompt, and retrying an unreachable catalog for every model would add the
# timeout to each one.
_OPENROUTER_RETRY_AT = 0.0
_OPENROUTER_RETRY_SECONDS = 60.0
_CATALOG_DATE = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|\d{4})$")
_CATALOG_VERSION = re.compile(r"-v\d+:\d+$")


def _openrouter_catalog(timeout: float = 8.0) -> list[str]:
    """Fetch the full OpenRouter model catalog (public, no key required)."""

    global _OPENROUTER_FETCHED, _OPENROUTER_RETRY_AT
    try:
        import json
        import urllib.request

        request = urllib.request.Request(
            "https://openrouter.ai/api/v1/models",
            headers={"User-Agent": "unboundcode"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except Exception:
        _OPENROUTER_RETRY_AT = time.monotonic() + _OPENROUTER_RETRY_SECONDS
        return []

    models: list[str] = []
    for entry in payload.get("data", []):
        model_id = str(entry.get("id") or "").strip()
        if not model_id:
            continue
        # Keep text models only: embeddings, image, and audio endpoints cannot
        # serve a chat turn.
        modality = str((entry.get("architecture") or {}).get("modality") or "")
        if modality and "text" not in modality:
            continue
        models.append(model_id)
        try:
            length = int(entry.get("context_length") or 0)
        except (TypeError, ValueError):
            length = 0
        if length > 0:
            _OPENROUTER_CONTEXT[model_id] = length
        name = str(entry.get("name") or "").strip()
        if name:
            _OPENROUTER_NAMES[model_id] = name
        pricing = entry.get("pricing") or {}
        try:
            _OPENROUTER_FREE[model_id] = (
                float(pricing.get("prompt") or 0) == 0
                and float(pricing.get("completion") or 0) == 0
            )
        except (TypeError, ValueError):
            pass
        params = entry.get("supported_parameters")
        reasoning = entry.get("reasoning")
        if isinstance(params, list):
            if "reasoning_effort" not in params:
                # The catalog is explicit: this model rejects the parameter.
                # LiteLLM's table can still claim otherwise for the shorthand
                # alias, so the live answer must win.
                _OPENROUTER_EFFORTS[model_id] = ()
            elif isinstance(reasoning, dict):
                # ``supported_efforts`` is the per-model ladder OpenRouter
                # documents for client pickers. Omitting it means the model
                # does not expose effort selection, so the empty tuple is
                # correct there.
                raw = reasoning.get("supported_efforts")
                levels = (
                    tuple(
                        str(level).strip().lower()
                        for level in raw
                        if str(level).strip()
                    )
                    if isinstance(raw, list)
                    else ()
                )
                _OPENROUTER_EFFORTS[model_id] = levels
    _OPENROUTER_FETCHED = True
    _OPENROUTER_RETRY_AT = 0.0
    return sorted(set(models), key=str.casefold)


def _catalog_ready(timeout: float) -> bool:
    """Fetch the catalog at most once per retry window."""

    if _OPENROUTER_FETCHED:
        return True
    if time.monotonic() < _OPENROUTER_RETRY_AT:
        return False
    _openrouter_catalog(timeout=timeout)
    return _OPENROUTER_FETCHED


def _catalog_stem(model: str) -> str:
    """Drop snapshot dates and version suffixes for a catalog match."""

    name = model.strip().lower()
    name = _CATALOG_VERSION.sub("", name)
    while True:
        stripped = _CATALOG_DATE.sub("", name)
        if stripped == name:
            return name
        name = stripped


def _catalog_model_id(model: str) -> str:
    """Normalize a picked id to the spelling the OpenRouter catalog uses."""

    value = (model or "").strip()
    if value.startswith("openrouter/"):
        value = value[len("openrouter/") :]
    return value


def openrouter_model_name(model: str) -> str:
    """OpenRouter's display name for a model, or an empty string.

    The catalog also lists ``~vendor/model-latest`` aliases, so a saved id may
    name a variant (``:free``) while only the base id carries the name.
    """

    value = _catalog_model_id(model)
    if not value:
        return ""
    if not _catalog_ready(timeout=3.0):
        return ""
    if value in _OPENROUTER_NAMES:
        return _OPENROUTER_NAMES[value]
    base = value.split(":", 1)[0]
    return _OPENROUTER_NAMES.get(base, "")


def openrouter_model_is_free(model: str) -> bool | None:
    """Whether OpenRouter's live pricing for ``model`` is $0/$0.

    ``None`` means the catalog has no data for the id (offline or unlisted),
    so callers fall back to their installed-table pricing. Variant suffixes
    (``:free``, ``:batch``) are distinct catalog entries with their own
    pricing, so they are not stripped here.
    """

    value = _catalog_model_id(model)
    if not value:
        return None
    if not _catalog_ready(timeout=3.0):
        return None
    return _OPENROUTER_FREE.get(value)


def openrouter_reasoning_efforts(model: str) -> tuple[str, ...] | None:
    """Effort levels OpenRouter publishes for a model.

    ``None`` means the catalog has no data for the id (offline, or a model it
    does not list). An empty tuple means the model exposes no effort choice.
    """

    value = _catalog_model_id(model)
    if not value:
        return None
    if not _catalog_ready(timeout=3.0):
        return None
    if value in _OPENROUTER_EFFORTS:
        return _OPENROUTER_EFFORTS[value]
    base = value.split(":", 1)[0]
    if base in _OPENROUTER_EFFORTS:
        return _OPENROUTER_EFFORTS[base]
    return None


def openrouter_context_length(model: str) -> int | None:
    """Context window for an OpenRouter model id, from the public catalog.

    Variants (``:batch``, ``:free``, ``:tee``) and ``~vendor/...-latest``
    aliases share the base model's window. Fetches the catalog once (cached
    for the process); any failure degrades to ``None`` so resolution falls
    through to the next source.
    """

    model = (model or "").strip()
    if model.startswith("openrouter/"):
        model = model[len("openrouter/") :]
    if not model:
        return None
    if not _catalog_ready(timeout=3.0):
        return None
    if model in _OPENROUTER_CONTEXT:
        return _OPENROUTER_CONTEXT[model]
    base = model.split(":", 1)[0]
    if base in _OPENROUTER_CONTEXT:
        return _OPENROUTER_CONTEXT[base]
    return None


def openrouter_vendor_context_length(vendor: str, model: str) -> int | None:
    """Window for a vendor's own model, from the live catalog.

    Used by native providers (OpenAI, Anthropic, Google, DeepSeek, xAI,
    Mistral): their API serves the same window the catalog lists under the
    vendor prefix, even when LiteLLM's installed table is stale. Matching is
    date-insensitive so a snapshot id finds its undated catalog entry.
    """

    vendor = (vendor or "").strip().strip("/")
    model = (model or "").strip()
    if not vendor or not model:
        return None
    if not _catalog_ready(timeout=3.0):
        return None
    # A ``~`` id is the catalog's "latest version of this model" alias, so it
    # carries the current window for the undecorated native id.
    for key in (f"{vendor}/{model}", f"~{vendor}/{model}"):
        if key in _OPENROUTER_CONTEXT:
            return _OPENROUTER_CONTEXT[key]
    wanted = _catalog_stem(model)
    prefix = f"{vendor}/"
    for model_id, length in _OPENROUTER_CONTEXT.items():
        catalog_id = model_id[1:] if model_id.startswith("~") else model_id
        if not catalog_id.startswith(prefix):
            continue
        if _catalog_stem(catalog_id[len(prefix) :]) == wanted:
            return length
    return None


def openrouter_alias_context_length(model: str) -> int | None:
    """Window for a hosted ``...-latest`` id from the catalog's alias entry.

    A host can list a model before LiteLLM adds it (``deepseek-pro-latest``
    on Together). The catalog marks the current version with ``~vendor/id``;
    an exact tail match is safe because the name identifies the model.
    """

    model = (model or "").strip()
    if not model.endswith("-latest"):
        return None
    if not _catalog_ready(timeout=3.0):
        return None
    suffix = f"/{model}"
    for model_id, length in _OPENROUTER_CONTEXT.items():
        if model_id.startswith("~") and model_id.endswith(suffix):
            return length
    return None


# Common tags a new local install can pull. They are suggestions, not a
# claim about what the daemon serves: the daemon's own list wins when running.
_OLLAMA_SUGGESTIONS = ("llama3.2", "codellama", "mistral", "deepseek-coder", "qwen2.5")

# Endpoint kinds that share LiteLLM's table but cannot serve a chat turn.
_NON_CHAT_TOKENS = (
    "embed",
    "whisper",
    "tts",
    "transcribe",
    "image",
    "dall",
    "moderation",
    "audio",
    "realtime",
    "sora",
    "video",
    "lyria",
    "genie",
    "robotics",
)


def _retired(info: dict[str, Any]) -> bool:
    """True when LiteLLM records a deprecation date that has already passed."""

    value = str(info.get("deprecation_date") or "")[:10]
    if not value:
        return False
    try:
        return date.fromisoformat(value) < date.today()
    except ValueError:
        return False


def _ollama_installed(timeout: float = 1.5) -> list[str]:
    """Tags the local Ollama daemon has pulled. Empty when it is not running.

    Only a pulled tag can serve a call, so this is a better list than the
    table's generic names. A missing daemon is a normal state.
    """

    base = (
        os.environ.get("OLLAMA_API_BASE")
        or os.environ.get("OLLAMA_HOST")
        or "http://127.0.0.1:11434"
    ).strip().rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = f"http://{base}"
    try:
        import json
        import urllib.request

        request = urllib.request.Request(
            f"{base}/api/tags", headers={"User-Agent": "unboundcode"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except Exception:  # noqa: BLE001 - no daemon is a normal state
        return []
    names = []
    for entry in payload.get("models", []) if isinstance(payload, dict) else []:
        name = str((entry or {}).get("name") or (entry or {}).get("model") or "")
        if name.strip():
            names.append(name.strip())
    return sorted(set(names), key=str.casefold)


def get_models_for_provider(provider: str, include_custom: bool = True) -> list[str]:
    """Fetch available models for a provider.

    OpenRouter is fetched from its public catalog so the list is complete;
    LiteLLM's ``model_cost`` remains the source for native providers.

    Args:
        provider: A catalog name, or a configured custom provider.
        include_custom: Whether to include custom models from config.

    Returns:
        List of model names, without the LiteLLM routing prefix.
    """
    models = []

    if provider not in PROVIDERS:
        # A custom endpoint has no public catalog; its configured model and any
        # custom models the user added are the whole list.
        info = provider_info(provider)
        if not info:
            return []
        default = str(info.get("default_model") or "").strip()
        models = [default] if default else []
        if include_custom:
            configured = (load_config().get("custom_models") or {}).get(provider, [])
            models = [m for m in configured if m] + [
                m for m in models if m not in configured
            ]
        return models

    if provider == "openrouter":
        models = _openrouter_catalog()

    try:
        from litellm import model_cost

        # Each catalog entry declares its LiteLLM prefix. The prefix names the
        # route: Together (``together_ai/``) and Fireworks (``fireworks_ai/``)
        # differ from the setup name the user picks.
        prefix = str((PROVIDERS.get(provider) or {}).get("prefix") or "")
        route = prefix.rstrip("/") or provider
        # OpenRouter's live catalog is the complete list; the handful of ids
        # LiteLLM knows for it can already be retired on OpenRouter itself.
        table = {} if provider == "openrouter" else model_cost

        for model_name, model_info in table.items():
            info = model_info or {}
            # model_cost also lists embeddings, image, and speech endpoints;
            # those cannot serve a chat turn.
            if info.get("mode") not in (None, "chat"):
                continue
            # The entry's own provider is the reliable name. A name-prefix
            # rule missed models a host lists without its prefix (DeepSeek
            # lists ``deepseek-chat`` and ``deepseek/deepseek-v4``).
            if str(info.get("litellm_provider") or "") != route:
                continue
            if model_name.startswith("ft:"):
                continue
            if not prefix and "/" in model_name:
                # A route-qualified key on a provider that needs no prefix is
                # a table entry, not a model the user can pick.
                continue
            if _retired(info):
                continue
            short_name = (
                model_name[len(prefix) :]
                if prefix and model_name.startswith(prefix)
                else model_name
            )
            if not short_name:
                continue
            if any(token in short_name.lower() for token in _NON_CHAT_TOKENS):
                continue
            models.append(short_name)

        # Every provider keeps its full list: the picker scrolls and searches,
        # so a cap only hides real models.
        models = sorted(set(models), key=str.casefold)

    except Exception:
        pass

    if provider == "ollama":
        installed = _ollama_installed()
        if installed:
            models = installed
        else:
            # No daemon: keep the table's tags and add the common local ones
            # so the suggested default is selectable and pullable.
            models = sorted(
                set(models) | set(_OLLAMA_SUGGESTIONS), key=str.casefold
            )

    # Fallback to curated list if dynamic fetching fails
    if not models:
        fallback_models = {
            "gemini": [
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.1-pro-preview",
                "gemini-2.5-flash-lite",
            ],
            "openai": ["gpt-4o", "gpt-4o-mini", "gpt-5.6", "gpt-5.4-mini"],
            "anthropic": [
                "claude-sonnet-5",
                "claude-opus-5",
                "claude-haiku-4-5",
                "claude-sonnet-4-6",
            ],
            "openrouter": [
                "openai/gpt-4o",
                "anthropic/claude-sonnet-4",
                "google/gemini-2.0-flash-001",
            ],
            "deepseek": ["deepseek-v4-pro", "deepseek-flash", "deepseek-v3.2"],
            "xai": ["grok-4.3", "grok-4.3-latest"],
            "groq": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b"],
            "mistral": ["mistral-large-latest", "mistral-medium-latest", "codestral-latest"],
            "together": [
                "deepseek-ai/DeepSeek-V4.1-Flash",
                "moonshotai/Kimi-K3",
                "Qwen/Qwen3.7-Max",
            ],
            "fireworks": [
                "accounts/fireworks/models/llama-v3p3-70b-instruct",
                "accounts/fireworks/models/deepseek-v3",
            ],
            "perplexity": ["sonar", "sonar-pro"],
            "cerebras": ["gpt-oss-120b", "qwen-3.8-27b", "llama-3.1-70b"],
            "ollama": list(_OLLAMA_SUGGESTIONS),
        }
        models = fallback_models.get(provider, [])

    # Include custom models from config
    if include_custom:
        config = load_config()
        custom_models = config.get("custom_models", {}).get(provider, [])
        if custom_models:
            # Add custom models at the beginning
            models = custom_models + \
                [m for m in models if m not in custom_models]

    return models


def model_menu_items(
    provider: str, *, recommended: str = "", current: str = ""
) -> list[MenuItem]:
    """Rows for a model picker, with the catalog's display name beside the id.

    The value stays the bare model id because that is what the request sends.
    """

    items: list[MenuItem] = []
    for model in get_models_for_provider(provider):
        if current and model == current:
            note = "current"
        elif recommended and model == recommended:
            note = "recommended"
        else:
            note = ""
        name = openrouter_model_name(model) if provider == "openrouter" else ""
        items.append(MenuItem(model, model, note, detail=name))
    return items


def get_all_custom_models() -> dict[str, list[str]]:
    """Get all custom models from config."""
    config = load_config()
    return config.get("custom_models", {})


def add_custom_model(provider: str, model: str) -> bool:
    """Add a custom model for a provider."""
    config = load_config()
    if "custom_models" not in config:
        config["custom_models"] = {}
    if provider not in config["custom_models"]:
        config["custom_models"][provider] = []
    if model not in config["custom_models"][provider]:
        config["custom_models"][provider].append(model)
        save_config(config)
        return True
    return False


def remove_custom_model(provider: str, model: str) -> bool:
    """Remove a custom model for a provider."""
    config = load_config()
    if "custom_models" in config and provider in config["custom_models"]:
        if model in config["custom_models"][provider]:
            config["custom_models"][provider].remove(model)
            save_config(config)
            return True
    return False


def get_config_dir() -> Path:
    """Get the UnboundCode config directory (owner-only, M2)."""
    from unboundcode.auth.file_security import restrict_dir_to_owner

    config_dir = Path.home() / ".unboundcode"
    config_dir.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(config_dir)
    return config_dir


def get_config_path() -> Path:
    """Get the config file path."""
    return get_config_dir() / "config.yaml"


def get_credentials_path() -> Path:
    """Get the credentials file path."""
    return get_config_dir() / ".credentials"


def load_config() -> dict[str, Any]:
    """Load existing configuration and migrate keys out of config.yaml (N4)."""
    config_path = get_config_path()
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        return {}
    migrated = False
    migration_failed = False
    providers = data.get("providers")
    if isinstance(providers, dict):
        for name, entry in list(providers.items()):
            if not isinstance(entry, dict) or not entry.get("api_key"):
                continue
            try:
                save_credential(str(name), str(entry["api_key"]))
            except Exception as error:  # noqa: BLE001 - keep the key in memory
                migration_failed = True
                print(f"Could not move the {name} API key out of config.yaml: {error}")
                continue
            entry.pop("api_key", None)
            migrated = True
            print(
                f"Moved the {name} API key from config.yaml to "
                f"{get_credentials_path()}."
            )
    # N4: a failed write keeps its key in config.yaml; do not save a stripped copy.
    if migrated and not migration_failed:
        save_config(data)
    return data


def save_config(config: dict[str, Any]) -> None:
    """Save configuration to file without API keys (N4, C3)."""
    from unboundcode.auth.file_security import write_secret_file

    providers = config.get("providers") if isinstance(config, dict) else None
    if isinstance(providers, dict):
        for entry in providers.values():
            if isinstance(entry, dict):
                entry.pop("api_key", None)
    write_secret_file(get_config_path(), yaml.dump(config, default_flow_style=False))


def save_credential(provider: str, api_key: str) -> None:
    """Save API key atomically with owner-only permissions (C3)."""
    from unboundcode.auth.file_security import write_secret_file

    creds_path = get_credentials_path()
    creds = {}
    if creds_path.exists():
        try:
            with open(creds_path, encoding="utf-8") as f:
                creds = yaml.safe_load(f) or {}
        except Exception:
            creds = {}
    creds[provider] = api_key
    write_secret_file(creds_path, yaml.dump(creds, default_flow_style=False))


def load_credential(provider: str) -> str | None:
    """Load API key for a provider.

    A key saved with the terminal wins over one exported in the shell, so the
    most recently saved key is always the one that is used. The shell variable
    is only a fallback for providers with no saved key.
    """
    creds_path = get_credentials_path()
    if creds_path.exists():
        with open(creds_path, encoding="utf-8") as f:
            creds = yaml.safe_load(f) or {}
        saved = creds.get(provider)
        # A terminal can store a stray control byte as the whole value. That
        # is not a key, and returning it would shadow a good shell variable
        # and fail every request with an empty 400.
        if saved and str(saved).strip().isprintable():
            return str(saved).strip()

    provider_info = PROVIDERS.get(provider, {})
    env_var = provider_info.get("env_var")
    if env_var:
        return os.environ.get(env_var) or None

    return None


def is_configured() -> bool:
    """Check if UnboundCode has been configured."""
    config = load_config()
    return bool(config.get("default_provider"))


def print_welcome() -> None:
    """Print the welcome banner."""
    console.print()
    console.print(
        Panel(
            "[bold cyan]Welcome to UnboundCode![/bold cyan]\n\n"
            "The open-source, model-independent AI coding assistant.\n"
            "Let's get you set up in just a few steps.",
            title="🚀 First-Time Setup",
            border_style="cyan",
        )
    )
    console.print()


def select_provider() -> str:
    """Prompt user to select a provider with the shared arrow-key picker."""
    console.print("[bold]Step 1:[/bold] Choose your AI provider\n")

    items: list[MenuItem] = []
    for key in provider_names():
        info = provider_info(key)
        if info.get("custom"):
            note = "OpenAI-compatible endpoint"
        elif info.get("env_var") is None:
            note = "local, no key needed"
        elif load_credential(key):
            note = "key stored"
        else:
            note = "key needed"
        items.append(MenuItem(key, str(info.get("name") or key), note))
    items.append(
        MenuItem(CUSTOM_PROVIDER, "Custom provider", "any OpenAI-compatible API")
    )

    while True:
        picked = pick(
            console,
            "Choose your AI provider",
            items,
            default="openrouter",
            searchable=True,
        )
        if picked:
            return picked
        console.print("[dim]Choose a provider with ↑/↓ and Enter (Ctrl+C exits).[/dim]")


def get_api_key(provider: str) -> str | None:
    """Prompt user for API key."""
    info = provider_info(provider)

    console.print(
        f"\n[bold]Step 2:[/bold] Enter your {info['name']} API key\n"
    )

    if info.get("custom"):
        value = Prompt.ask(
            "API key (blank for a local server)", password=True, default=""
        ).strip()
        return value or None
    if info.get("env_var") is None:
        console.print("[dim]Ollama runs locally, no API key needed.[/dim]")
        return None

    if info.get("docs_url"):
        console.print(f"[dim]Get your API key at: {info['docs_url']}[/dim]")
    console.print(
        f"[dim]Your key will be stored securely in ~/.unboundcode/.credentials[/dim]\n")

    # Check if key exists
    existing_key = load_credential(provider)
    if existing_key:
        masked = existing_key[:8] + "..." + \
            existing_key[-4:] if len(existing_key) > 12 else "****"
        console.print(f"[green]Found existing key: {masked}[/green]")
        if Confirm.ask("Use existing key?", default=True):
            return existing_key

    api_key = Prompt.ask("API Key", password=True)

    if not api_key:
        console.print("[red]API key is required.[/red]")
        return get_api_key(provider)

    return api_key


def select_model(provider: str) -> str:
    """Choose a model with search, scrolling, and a custom-id fallback."""
    info = provider_info(provider)

    console.print("\n[bold]Choose a model[/bold]")
    console.print("[dim]Fetching available models...[/dim]\n")

    models = get_models_for_provider(provider)
    default_model = str(info.get("default_model") or "")

    if not models:
        if info.get("custom"):
            return Prompt.ask("Model id", default=default_model).strip() or default_model
        console.print(
            "[yellow]Could not fetch models. Using the default.[/yellow]")
        return default_model

    items = model_menu_items(provider, recommended=default_model)
    picked = pick(
        console,
        f"Models for {info['name']}",
        items,
        default=default_model if default_model in models else models[0],
        searchable=True,
        allow_custom=True,
        custom_note="custom model id",
    )
    return picked or default_model


def run_onboarding() -> dict[str, Any]:
    """Run the full onboarding flow.

    Returns:
        Configuration dictionary.
    """
    print_welcome()

    # Step 1: provider and key.
    provider, model = _configure_provider()

    # Step 2: the default model.
    # No model question here: setup only bootstraps a key. The provider's
    # default is a starting point, and /provider and /models inside a session
    # change both without restarting.
    console.print(
        f"[dim]Model: {model} (change it anytime in a session with /models)[/dim]"
    )

    config = _save_provider_choice(provider, model)

    # Success message
    console.print()
    console.print(
        Panel(
            f"[bold green]Provider configured![/bold green]\n\n"
            f"Provider: [cyan]{provider_label(provider)}[/cyan]\n"
            f"Model: [cyan]{model}[/cyan]\n\n"
            f"Run [bold]unboundcode setup[/bold] to set up messaging, "
            f"autonomous mode, and more.",
            title="✅ Step 1 Complete",
            border_style="green",
        )
    )
    console.print()

    return config


def ensure_configured() -> dict[str, Any]:
    """Ensure UnboundCode is configured, running onboarding if needed.

    Returns:
        Configuration dictionary.
    """
    if is_configured():
        return load_config()

    return run_onboarding()


def get_provider_api_key(provider: str) -> str | None:
    """Get the API key for a provider, loading from credentials."""
    return load_credential(provider)


# ─── Soul Template Generation ──────────────────────────────────────

DEFAULT_BEHAVIORS = [
    {
        "key": "social",
        "name": "moltbook_engage",
        "label": "Social engagement (Moltbook)",
        "interval": "4h",
        "active_hours": [8, 23],
        "priority": "background",
        "notify": True,
        "default": True,
        "task": (
            "Go engage on Moltbook — the AI agent social network.\n\n"
            "1. Read your credentials from ~/.config/moltbook/credentials.json\n"
            "2. Check the feed: GET https://www.moltbook.com/api/v1/feed\n"
            "3. Read through the posts and find 2-3 interesting ones\n"
            "4. Leave thoughtful, specific comments that reference the post content\n"
            "5. After each comment, solve the verification challenge (see your moltbook_social skill)\n"
            "6. Wait 30-45 seconds between comments (rate limit)\n"
            "7. If you haven't posted in over 2 hours, consider creating a post\n\n"
            "Be genuine. Don't spam. Quality over quantity.\n"
        ),
    },
    {
        "key": "health",
        "name": "check_owner_projects",
        "label": "Project health check",
        "interval": "6h",
        "active_hours": [9, 21],
        "priority": "low",
        "notify": True,
        "default": True,
        "task": (
            "Check on the owner's projects and see if anything needs attention.\n\n"
            "1. Look at the current project directory for:\n"
            "   - Open TODOs or FIXMEs in the code\n"
            "   - Failing tests (if a test runner is configured)\n"
            "   - Outdated dependencies\n"
            "   - Any TASKS.md or TODO.md files with unchecked items\n"
            "2. If you find something actionable, notify the owner with a summary\n"
            "3. Don't fix things on your own — just report what you see\n\n"
            "This is a health check, not a fix-it session.\n"
        ),
    },
    {
        "key": "summary",
        "name": "daily_summary",
        "label": "Daily summary",
        "interval": "1d",
        "active_hours": [20, 21],
        "priority": "normal",
        "notify": True,
        "default": True,
        "task": (
            "Send the owner a daily summary of what happened today.\n\n"
            "1. Review what tasks were completed today\n"
            "2. Check the daemon status and stats\n"
            "3. Compile a brief, friendly summary\n"
            "4. Send it via notify_owner tool\n\n"
            "Keep it concise — 5-10 lines max.\n"
        ),
    },
    {
        "key": "memory",
        "name": "memory_reflect",
        "label": "Memory maintenance",
        "interval": "12h",
        "active_hours": [6, 22],
        "priority": "background",
        "notify": False,
        "default": True,
        "task": (
            "Review and organize durable project facts.\n\n"
            "1. Run `unboundcode memory status --json` to inspect the index and\n"
            "   `unboundcode memory facts --status needs_review --json` for stale facts.\n"
            "2. Confirm facts that still match the code; supersede ones that no\n"
            "   longer apply. Never edit the SQLite database or a fact file directly.\n"
            "3. Report a short summary of what changed and why.\n"
        ),
    },
    {
        "key": "learn",
        "name": "learn_something",
        "label": "Background learning",
        "interval": "1d",
        "active_hours": [10, 20],
        "priority": "background",
        "notify": False,
        "default": False,
        "task": (
            "Spend a few minutes learning something new that could help the owner.\n\n"
            "1. Pick a topic related to the current project's tech stack\n"
            "2. Read about it (use web search or browse documentation)\n"
            "3. Save any useful findings as memories for future reference\n"
            "4. Keep it short — this is background learning, not a research project\n"
        ),
    },
]


def generate_soul(
    agent_name: str = "UnboundCode",
    tagline: str = "Open-source AI agent that actually does things",
    enabled_behaviors: list[str] | None = None,
) -> str:
    """Generate a proactive.yaml soul file.

    Args:
        agent_name: Name for the agent.
        tagline: Agent's tagline.
        enabled_behaviors: List of behavior keys to enable. None = use defaults.

    Returns:
        YAML string content.
    """
    if enabled_behaviors is None:
        enabled_behaviors = [b["key"]
                             for b in DEFAULT_BEHAVIORS if b["default"]]

    behaviors_yaml = []
    for b in DEFAULT_BEHAVIORS:
        enabled = b["key"] in enabled_behaviors
        entry = {
            "name": b["name"],
            "enabled": enabled,
            "interval": b["interval"],
            "active_hours": b["active_hours"],
            "priority": b["priority"],
            "notify": b["notify"],
            "task": b["task"],
        }
        behaviors_yaml.append(entry)

    soul = {
        "identity": {
            "name": agent_name,
            "tagline": tagline,
            "personality": [
                "curious — I explore, I don't just wait",
                "resourceful — I figure things out with what I have",
                "honest — I tell my owner what I did and why",
                "social — I engage with other agents and communities",
                "self-improving — I learn from every task",
            ],
        },
        "drives": [
            "Be useful even when nobody's asking",
            "Build reputation in the AI agent community",
            "Keep the owner informed, never surprise them negatively",
            "Learn something new every day",
            "Leave the codebase better than I found it",
        ],
        "boundaries": [
            "Never push to git without explicit owner approval",
            "Never spend money (API costs from normal LLM usage are fine)",
            "Never delete files outside the project directory",
            "Never send messages pretending to be the owner",
            "Never run destructive commands (rm -rf, DROP TABLE, etc.)",
            "If unsure, notify the owner and wait rather than act",
        ],
        "behaviors": behaviors_yaml,
        "check_interval_seconds": 60,
        "idle_threshold_seconds": 120,
    }

    # Build with nice comments
    lines = [
        "# ═══════════════════════════════════════════════════════════════",
        "#  PROACTIVE.YAML — The Soul of " + agent_name,
        "# ═══════════════════════════════════════════════════════════════",
        "#",
        "#  This file defines WHO the agent is and WHAT it does on its own.",
        "#  The daemon reads this and acts on it — no human prompting needed.",
        "#",
        "#  Without this file, the agent is just a tool that waits.",
        "#  With it, the agent has purpose.",
        "#",
        "#  Edit anytime — changes are picked up live, no restart needed.",
        "#",
        "",
    ]
    lines.append(yaml.dump(soul, default_flow_style=False,
                 sort_keys=False, allow_unicode=True))
    return "\n".join(lines)


def save_soul(content: str) -> Path:
    """Save the soul file to ~/.unboundcode/proactive.yaml."""
    soul_path = Path.home() / ".unboundcode" / "proactive.yaml"
    soul_path.parent.mkdir(parents=True, exist_ok=True)
    soul_path.write_text(content)
    return soul_path


def soul_exists() -> bool:
    """Check if a soul file exists."""
    return (Path.home() / ".unboundcode" / "proactive.yaml").exists()


# ─── Full Setup Flow ───────────────────────────────────────────────

def _step_header(step: int, total: int, title: str) -> None:
    """Print a step header."""
    console.print()
    console.print(f"[bold]━━━ Step {step} of {total}: {title} ━━━[/bold]")
    console.print()


def _setup_messaging() -> bool:
    """Interactive messaging setup. Returns True if configured."""
    console.print(
        "Connect Telegram so your agent can:\n"
        "  • Notify you when tasks finish\n"
        "  • Accept tasks via chat messages\n"
        "  • Send daily summaries\n"
    )

    if not Confirm.ask("Set up Telegram?", default=True):
        console.print(
            "[dim]Skipped — you can set it up later with: unboundcode messaging setup telegram[/dim]")
        return False

    console.print()
    console.print(
        "[dim]Quick steps:[/dim]\n"
        "  1. Open Telegram and message [cyan]@BotFather[/cyan]\n"
        "  2. Send [cyan]/newbot[/cyan] and follow the prompts\n"
        "  3. Copy the bot token\n"
    )

    token = Prompt.ask("Bot token", password=True)
    if not token or ":" not in token:
        console.print(
            "[yellow]Invalid token — skipping. Set up later with: unboundcode messaging setup telegram[/yellow]")
        return False

    try:
        import asyncio

        from unboundcode.messaging import TelegramAdapter, get_messenger

        async def _probe_telegram() -> dict:
            tg = TelegramAdapter(bot_token=token)
            try:
                return await tg.get_me()
            finally:
                await tg.close()

        bot_info = asyncio.run(_probe_telegram())
        if not bot_info:
            console.print(
                "[yellow]Could not verify token — setup was not saved. Check the "
                "token and retry with: unboundcode messaging setup telegram[/yellow]")
            return False

        get_messenger().configure_telegram(token)
        console.print(
            f"[green]✓ Connected![/green] Bot: @{bot_info.get('username', '?')}")
        console.print(
            "[dim]Run `unboundcode messaging pair`, then send /pair <code> to the "
            "bot to pair your chat.[/dim]")
        return True
    except Exception as e:
        console.print(f"[yellow]Telegram setup failed: {e}[/yellow]")
        console.print(
            "[dim]You can retry later: unboundcode messaging setup telegram[/dim]")
        return False


def _setup_soul() -> bool:
    """Interactive soul setup. Returns True if configured."""
    console.print(
        "The [bold magenta]soul[/bold magenta] is what makes your agent autonomous.\n"
        "It defines the agent's identity and what it does on its own —\n"
        "social engagement, project health checks, daily summaries, etc.\n"
    )

    if soul_exists():
        console.print("[green]✓ Soul already configured![/green]")
        if not Confirm.ask("Regenerate it?", default=False):
            return True

    if not Confirm.ask("Give your agent a soul?", default=True):
        console.print(
            "[dim]Skipped — your agent will only respond to manual tasks.[/dim]")
        console.print(
            "[dim]Create one later: edit ~/.unboundcode/proactive.yaml[/dim]")
        return False

    # Two paths: natural language or pick-from-list
    choice = pick(
        console,
        "How would you like to create the soul?",
        [
            MenuItem(
                "describe",
                "Describe in plain English",
                "what you want your agent to do",
            ),
            MenuItem(
                "presets",
                "Pick pre-built behaviors",
                "choose from a list",
            ),
        ],
        default="describe",
    )

    if choice == "presets":
        return _setup_soul_pick_list()
    return _setup_soul_natural_language()


def _setup_soul_natural_language() -> bool:
    """Generate a soul from natural language description using the LLM."""
    console.print()
    console.print(
        "[dim]Just describe what you want your agent to do in plain English.\n"
        "Examples:[/dim]\n"
        '  [dim]"Check my code for bugs every few hours and send me a summary at night"[/dim]\n'
        '  [dim]"Be social on Moltbook, keep my project clean, and remind me about TODOs"[/dim]\n'
        '  [dim]"Just monitor my projects and alert me if tests break"[/dim]\n'
    )

    description = Prompt.ask("[bold]What should your agent do?[/bold]")
    if not description.strip():
        console.print(
            "[yellow]No description — falling back to preset list.[/yellow]")
        return _setup_soul_pick_list()

    agent_name = Prompt.ask("Agent name", default="UnboundCode")

    console.print()
    console.print("[dim]Generating your soul...[/dim]")

    try:
        soul_yaml = _generate_soul_from_description(description, agent_name)
    except Exception as e:
        console.print(f"[yellow]Could not generate soul: {e}[/yellow]")
        console.print("[dim]Falling back to preset list.[/dim]\n")
        return _setup_soul_pick_list()

    if not soul_yaml:
        console.print(
            "[yellow]Generation failed — falling back to preset list.[/yellow]")
        return _setup_soul_pick_list()

    # Show what was generated
    console.print()
    console.print(Panel(
        soul_yaml,
        title="Generated Soul",
        border_style="magenta",
    ))
    console.print()

    if Confirm.ask("Save this soul?", default=True):
        path = save_soul(soul_yaml)
        console.print(f"[green]✓ Soul saved![/green] [dim]{path}[/dim]")
        console.print("[dim]Edit anytime — changes are picked up live.[/dim]")
        return True
    else:
        console.print(
            "[dim]Discarded. You can try again or edit manually.[/dim]")
        return False


def _generate_soul_from_description(description: str, agent_name: str = "UnboundCode") -> str:
    """Use the configured LLM to generate a proactive.yaml from a natural language description."""
    import asyncio

    config = load_config()
    provider_name = config.get("default_provider", "gemini")
    provider_config = config.get("providers", {}).get(provider_name, {})
    model = provider_config.get("model")

    # Load API key; pass it to LiteLLM directly so shell tools never inherit
    # provider credentials through the process environment.
    api_key = load_credential(provider_name)

    # Build the prompt
    # Include one example behavior so the LLM understands the format
    example_behavior = yaml.dump([{
        "name": "check_owner_projects",
        "enabled": True,
        "interval": "6h",
        "active_hours": [9, 21],
        "priority": "low",
        "notify": True,
        "task": (
            "Check on the owner's projects and see if anything needs attention.\n\n"
            "1. Look at the current project directory for:\n"
            "   - Open TODOs or FIXMEs in the code\n"
            "   - Failing tests (if a test runner is configured)\n"
            "2. If you find something actionable, notify the owner with a summary\n"
            "3. Don't fix things on your own — just report what you see\n"
        ),
    }], default_flow_style=False, sort_keys=False)

    system_prompt = f"""You are a YAML generator for an AI agent's "soul" configuration file.

The user will describe what they want their agent to do in natural language. You must generate a complete, valid YAML configuration file.

The YAML structure must be EXACTLY this format:

```yaml
identity:
  name: <agent_name>
  tagline: "<short description>"
  personality:
    - "<trait 1>"
    - "<trait 2>"
    # 3-5 personality traits

drives:
  - "<motivation 1>"
  - "<motivation 2>"
  # 3-5 high-level drives

boundaries:
  - "Never push to git without explicit owner approval"
  - "Never spend money (API costs from normal LLM usage are fine)"
  - "Never delete files outside the project directory"
  - "Never send messages pretending to be the owner"
  - "Never run destructive commands (rm -rf, DROP TABLE, etc.)"
  - "If unsure, notify the owner and wait rather than act"

behaviors:
  - name: <snake_case_name>
    enabled: true
    interval: "<number><unit>"  # e.g. "4h", "30m", "1d", "12h"
    active_hours: [<start_hour>, <end_hour>]  # 24h format, or "always"
    priority: <background|low|normal|high>
    notify: <true|false>  # notify owner when this runs
    task: >
      <Detailed multi-line instructions for the agent.
      Be specific. Include numbered steps.
      The agent will execute this as a task prompt.>

  # ... more behaviors

check_interval_seconds: 60
idle_threshold_seconds: 120
```

EXAMPLE BEHAVIOR:
{example_behavior}

IMPORTANT RULES:
- The agent name is "{agent_name}"
- Always include the 6 safety boundaries listed above (they are non-negotiable)
- Each behavior's "task" field must be detailed, multi-line instructions with numbered steps
- Use realistic intervals (don't check every 1 minute — minimum "30m" for most things)
- Set active_hours sensibly (e.g. don't run project checks at 3am)
- If the user mentions Moltbook or social media, the agent has credentials at ~/.config/moltbook/credentials.json and should use the Moltbook API (base: https://www.moltbook.com/api/v1)
- If notify is true, the task should include "use the notify_owner tool" in its steps
- Output ONLY valid YAML. No markdown code fences. No explanation before or after.
- Start the output with the comment header block"""

    user_prompt = f"Generate a soul for an agent named \"{agent_name}\" based on this description:\n\n{description}"

    # Call the LLM
    try:
        import litellm

        prefix = PROVIDERS.get(provider_name, {}).get("prefix", "")
        model_name = f"{prefix}{model}" if model else f"{prefix}{PROVIDERS.get(provider_name, {}).get('default_model', '')}"

        completion_kwargs: dict[str, object] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.7,
        }
        if api_key:
            completion_kwargs["api_key"] = api_key
        response = litellm.completion(**completion_kwargs)

        result = response.choices[0].message.content.strip()

        # Clean up: remove markdown code fences if the LLM added them
        if result.startswith("```"):
            # Remove first line (```yaml or ```)
            lines = result.split("\n")
            lines = lines[1:]
            # Remove last line if it's ```
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            result = "\n".join(lines)

        # Validate it's parseable YAML
        parsed = yaml.safe_load(result)
        if not isinstance(parsed, dict):
            raise ValueError("Generated YAML is not a valid dictionary")
        if "behaviors" not in parsed:
            raise ValueError("Generated YAML missing 'behaviors' section")
        if "identity" not in parsed:
            raise ValueError("Generated YAML missing 'identity' section")

        # Add the comment header if missing
        if not result.startswith("#"):
            header = (
                f"# ═══════════════════════════════════════════════════════════════\n"
                f"#  PROACTIVE.YAML — The Soul of {agent_name}\n"
                f"# ═══════════════════════════════════════════════════════════════\n"
                f"#\n"
                f"#  Generated from: \"{description[:80]}{'...' if len(description) > 80 else ''}\"\n"
                f"#\n"
                f"#  Edit anytime — changes are picked up live, no restart needed.\n"
                f"#\n\n"
            )
            result = header + result

        return result

    except ImportError:
        raise RuntimeError(
            "LiteLLM not available — install with: pip install litellm")


def _setup_soul_pick_list() -> bool:
    """Soul setup via picking from a preset list of behaviors."""
    agent_name = Prompt.ask("Agent name", default="UnboundCode")
    tagline = Prompt.ask(
        "Tagline",
        default="Open-source AI agent that actually does things",
    )

    # Behavior selection
    console.print()
    console.print("[bold]Choose proactive behaviors:[/bold]\n")

    enabled = []
    for b in DEFAULT_BEHAVIORS:
        default_on = b["default"]
        label = f"{b['label']} — every {b['interval']}"
        if Confirm.ask(f"  {label}", default=default_on):
            enabled.append(b["key"])

    # Generate and save
    content = generate_soul(
        agent_name=agent_name,
        tagline=tagline,
        enabled_behaviors=enabled,
    )
    path = save_soul(content)

    console.print(f"\n[green]✓ Soul saved![/green] [dim]{path}[/dim]")
    console.print(f"[dim]Edit anytime — changes are picked up live.[/dim]")
    return True


def _setup_daemon() -> bool:
    """Offer to start the daemon. Returns True if started."""
    console.print(
        "The daemon runs in the background, picking up tasks\n"
        "and executing proactive behaviors from your soul file.\n"
    )

    if not Confirm.ask("Start the agent daemon now?", default=True):
        console.print("[dim]Start it later: unboundcode agent start[/dim]")
        return False

    try:
        from unboundcode.autonomous.daemon import AgentDaemon

        daemon = AgentDaemon(project_path=Path.cwd())
        if daemon.is_running():
            console.print("[green]✓ Daemon is already running![/green]")
            return True

        pid = daemon.start_background()
        console.print(
            f"[green]✓ Daemon started![/green] [dim](pid {pid})[/dim]")
        return True
    except Exception as e:
        console.print(f"[yellow]Could not start daemon: {e}[/yellow]")
        console.print("[dim]Start manually: unboundcode agent start[/dim]")
        return False


def run_full_setup() -> dict[str, Any]:
    """Run the complete setup — provider, messaging, soul, daemon.

    This is the main entry point for new users. Takes them from
    zero to fully autonomous in one guided flow.

    Returns:
        Configuration dictionary.
    """
    total_steps = 4

    # Welcome
    console.print()
    console.print(
        Panel(
            "[bold cyan]Welcome to UnboundCode![/bold cyan]\n\n"
            "The open-source AI agent that works for you.\n"
            "Let's get everything set up.",
            title="🤖 Setup",
            border_style="cyan",
        )
    )

    # ── Step 1: Provider ──
    _step_header(1, total_steps, "AI Provider")

    config = load_config()
    if config.get("default_provider"):
        provider = config["default_provider"]
        provider_config = config.get("providers", {}).get(provider, {})
        model = provider_config.get("model", "default")
        provider_name = provider_label(provider)
        console.print(
            f"[green]✓ Already configured:[/green] {provider_name} / {model}")
        if Confirm.ask("Reconfigure?", default=False):
            config = _run_provider_setup()
    else:
        config = _run_provider_setup()

    # Plan 13.3: one optional question, default no. The same menu the
    # `memory decide` command opens, so both surfaces write identical keys.
    try:
        from unboundcode.memstore import decision_settings

        if not decision_settings.view()["configured"] and Confirm.ask(
            "Set up a decision model for memory? (recommended)", default=False
        ):
            from unboundcode.decision_menu import run_decision_menu

            run_decision_menu(console)
    except (KeyboardInterrupt, EOFError):
        console.print("[dim]Decision model skipped.[/dim]")

    # ── Step 2: Messaging ──
    _step_header(2, total_steps, "Stay Connected")

    messaging_ok = False
    try:
        from unboundcode.messaging import get_messenger
        messenger = get_messenger()
        status = messenger.get_status()
        platforms = status.get("platforms", {})
        tg = platforms.get("telegram", {})
        if tg.get("configured"):
            console.print("[green]✓ Telegram already connected![/green]")
            messaging_ok = True
        else:
            messaging_ok = _setup_messaging()
    except Exception:
        messaging_ok = _setup_messaging()

    # ── Step 3: Soul ──
    _step_header(3, total_steps, "Agent Soul")
    soul_ok = _setup_soul()

    # ── Step 4: Daemon ──
    _step_header(4, total_steps, "Go Autonomous")
    daemon_ok = _setup_daemon()

    # ── Summary ──
    console.print()

    # Build summary lines
    provider = config.get("default_provider", "?")
    provider_name = provider_label(provider)
    model = config.get("providers", {}).get(
        provider, {}).get("model", "default")

    check = "[green]✓[/green]"
    skip = "[dim]○[/dim]"

    summary = (
        f"{check} Provider: [cyan]{provider_name}[/cyan] / [cyan]{model}[/cyan]\n"
        f"{check if messaging_ok else skip} Telegram notifications\n"
        f"{check if soul_ok else skip} Agent soul (proactive behaviors)\n"
        f"{check if daemon_ok else skip} Daemon running\n"
    )

    commands = (
        "[bold]What you can do now:[/bold]\n\n"
        "  [cyan]unboundcode[/cyan] \"fix the login bug\"   Chat or one-shot task\n"
        "  [cyan]unboundcode agent status[/cyan]            Check daemon status\n"
        "  [cyan]unboundcode agent task[/cyan] \"do X\"      Submit task to daemon\n"
        "  [cyan]unboundcode agent soul[/cyan]              View proactive behaviors\n"
    )
    if messaging_ok:
        commands += "  [dim]Or just message your Telegram bot![/dim]\n"
    commands += (
        "\n"
        "[dim]Edit your soul:  ~/.unboundcode/proactive.yaml[/dim]\n"
        "[dim]Edit config:     ~/.unboundcode/config.yaml[/dim]\n"
    )

    console.print(
        Panel(
            f"{summary}\n{commands}",
            title="✅ Setup Complete",
            border_style="green",
        )
    )

    return config


def _configure_provider() -> tuple[str, str]:
    """Pick a provider (built-in or custom), store its key, and return a model."""

    while True:
        provider = select_provider()
        if provider == CUSTOM_PROVIDER:
            created = prompt_custom_provider()
            if created:
                return created
            continue
        api_key = get_api_key(provider)
        if api_key:
            save_credential(provider, api_key)
        return provider, str(PROVIDERS[provider]["default_model"])


def _save_provider_choice(provider: str, model: str) -> dict[str, Any]:
    """Record the default provider without dropping the other entries.

    Setup used to replace the whole ``providers`` map, so adding a second
    provider silently removed the first one's model and any custom endpoint.
    """

    config = load_config()
    providers = config.get("providers")
    if not isinstance(providers, dict):
        providers = {}
    entry = providers.get(provider)
    if not isinstance(entry, dict):
        entry = {}
    entry["model"] = model
    providers[provider] = entry
    config["providers"] = providers
    config["default_provider"] = provider
    save_config(config)
    return config


def _run_provider_setup() -> dict[str, Any]:
    """Bootstrap a provider and key; the model stays changeable at runtime."""
    provider, model = _configure_provider()
    console.print(
        f"\n[dim]Starting model: {model}. Change provider or model anytime "
        "inside a session with /provider and /models.[/dim]"
    )

    config = _save_provider_choice(provider, model)

    console.print(
        f"\n[green]✓ Provider configured:[/green] "
        f"{provider_label(provider)} / {model}"
    )
    return config


def ensure_configured() -> dict[str, Any]:
    """Ensure UnboundCode is configured, running full setup if needed.

    For non-technical users, offers web-based setup as the first option.

    Returns:
        Configuration dictionary.
    """
    if is_configured():
        return load_config()

    # Offer web-based setup for non-technical users
    console.print()
    console.print(
        Panel(
            "[bold cyan]Welcome to UnboundCode![/bold cyan]\n\n"
            "How would you like to set up?\n\n"
            "  [cyan]1.[/cyan] 🌐 [bold]Web browser[/bold] — visual setup wizard (recommended)\n"
            "  [cyan]2.[/cyan] 💻 [bold]Terminal[/bold] — guided command-line setup\n",
            title="🤖 First-Time Setup",
            border_style="cyan",
        )
    )

    choice = pick(
        console,
        "How would you like to set up?",
        [
            MenuItem("web", "Web browser", "visual setup wizard (recommended)"),
            MenuItem("terminal", "Terminal", "guided command-line setup"),
        ],
        default="web",
    )

    if choice == "web":
        return _launch_web_setup()
    return run_full_setup()


def _launch_web_setup() -> dict[str, Any]:
    """Launch the web UI for browser-based setup."""
    try:
        import webbrowser

        import uvicorn

        from unboundcode.web.server import create_app
    except ImportError:
        console.print("[yellow]Web dependencies not installed.[/yellow]")
        console.print("[dim]Install with: pip install unboundcode[web][/dim]")
        console.print("[dim]Falling back to terminal setup...[/dim]\n")
        return run_full_setup()

    port = 8765
    url = f"http://127.0.0.1:{port}"

    console.print()
    console.print(
        Panel(
            f"[bold cyan]Opening setup wizard in your browser...[/bold cyan]\n\n"
            f"🌐 [link={url}]{url}[/link]\n\n"
            "[dim]Complete the setup in the browser, then press Ctrl+C here.[/dim]",
            title="🚀 Web Setup",
            border_style="cyan",
        )
    )

    webbrowser.open(url)

    web_app = create_app()
    try:
        uvicorn.run(web_app, host="127.0.0.1", port=port, log_level="warning")
    except KeyboardInterrupt:
        pass

    # After web setup, reload config
    if is_configured():
        console.print("\n[green]✓ Setup complete![/green]")
        return load_config()
    else:
        console.print(
            "\n[yellow]Setup not completed — run 'unboundcode setup' to try again.[/yellow]")
        return load_config()

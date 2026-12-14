"""Child-process environment with provider credentials removed.

Shell tools, background commands, MCP servers, and anything else a model can
start through a tool receive a scrubbed copy of the environment. A provider key
exported in the user's shell, or saved through the dashboard, is therefore not
visible through ``env`` in a model-started process.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

# Names used by ``onboarding.PROVIDERS``, plus common providers a user may have
# exported. The onboarding table is read at call time as well, so a newly added
# provider is covered without a second list to edit.
KNOWN_PROVIDER_ENV_VARS = frozenset(
    {
        "ANTHROPIC_API_KEY",
        "AZURE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "CEREBRAS_API_KEY",
        "COHERE_API_KEY",
        "DEEPSEEK_API_KEY",
        "FIREWORKS_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "GROQ_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_API_KEY",
        "MISTRAL_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "PERPLEXITY_API_KEY",
        "REPLICATE_API_TOKEN",
        "TOGETHER_API_KEY",
        "VOYAGE_API_KEY",
        "XAI_API_KEY",
    }
)


def provider_env_vars() -> frozenset[str]:
    """Every environment variable that can hold a provider credential."""

    names = set(KNOWN_PROVIDER_ENV_VARS)
    try:
        from unboundcode.onboarding import PROVIDERS
    except Exception:  # noqa: BLE001 - the fixed list above is the floor
        return frozenset(names)
    for info in PROVIDERS.values():
        value = info.get("env_var") if isinstance(info, dict) else None
        if value:
            names.add(str(value))
    return frozenset(names)


_ENV_REFERENCE = re.compile(r"\$(\w+)|\$\{([^}]+)\}|%([^%]+)%")


def expand_env(value: str, env: Mapping[str, str]) -> str:
    """Expand ``$VAR``, ``${VAR}``, and ``%VAR%`` from ``env``.

    ``os.path.expandvars`` reads ``os.environ``, which still holds the
    user's provider keys in the parent process. MCP entries must expand
    against the scrubbed child environment instead, or an unrelated variable
    could be set to ``$OPENAI_API_KEY`` and carry the key past the scrubber.
    """

    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2) or match.group(3)
        return env.get(name, match.group(0))

    return _ENV_REFERENCE.sub(replace, value)


def scrubbed_env(
    base: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """A child environment without provider credentials.

    ``extra`` is applied after scrubbing, but provider names are still skipped:
    a command or MCP entry cannot reintroduce a key by naming it explicitly.
    """

    env = dict(os.environ if base is None else base)
    blocked = provider_env_vars()
    for name in blocked:
        env.pop(name, None)
    for key, value in (extra or {}).items():
        if key in blocked:
            continue
        env[key] = value
    return env

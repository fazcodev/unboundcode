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


# H7: child processes must not receive tokens, passwords, private keys, or
# credential URLs from the user's shell environment unless the user explicitly
# approves that exact name for one command.
SECRET_NAME_RE = re.compile(
    r"(^|_)(TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|PRIVATE_KEY|"
    r"CREDENTIALS?|SESSION_TOKEN)($|_)"
)
SECRET_ENV_NAMES = frozenset(
    {
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "AZURE_CLIENT_SECRET",
        "GITHUB_TOKEN",
        "GH_TOKEN",
        "GITLAB_TOKEN",
        "NPM_TOKEN",
        "NODE_AUTH_TOKEN",
        "TWINE_PASSWORD",
        "DOCKER_PASSWORD",
        "PGPASSWORD",
        "MYSQL_PWD",
        "VAULT_TOKEN",
        "SENTRY_AUTH_TOKEN",
        "SSH_AUTH_SOCK",
    }
)
_SECRET_URL_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@"
)

# Non-secret process environment passed to third-party LSP and MCP servers.
ALLOWED_PROCESS_ENV = (
    "PATH",
    "HOME",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "TMPDIR",
    "TERM",
    "LANG",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "SYSTEMDRIVE",
    "JAVA_HOME",
    "GOPATH",
    "GOROOT",
    "CARGO_HOME",
    "RUSTUP_HOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "PYTHONPATH",
    "NODE_PATH",
)


# Process-only trust switches must not be inherited by model-started children.
_NON_CHILD_ENV = frozenset({
    "UNBOUNDCODE_TRUST_FOLDER",
    "UNBOUNDCODE_TRUST_PROJECT_HOOKS",
})


def is_secret_env_name(name: str) -> bool:
    return name in provider_env_vars() or name in SECRET_ENV_NAMES or bool(
        SECRET_NAME_RE.search(name.upper())
    )


def _has_secret_url(value: str) -> bool:
    return bool(_SECRET_URL_RE.search(value))


def scrubbed_env(
    base: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
    *,
    allow: tuple[str, ...] | list[str] | frozenset[str] = (),
) -> dict[str, str]:
    """A child environment without provider or other secret values.

    ``extra`` is applied after scrubbing, but provider names are still skipped:
    a command or MCP entry cannot reintroduce a key by naming it explicitly.
    ``allow`` is only for an exact per-command user approval and copies those
    names from the parent environment (including provider keys, if approved).
    """

    source = dict(os.environ if base is None else base)
    env = dict(source)
    for name, value in list(env.items()):
        if (
            name in _NON_CHILD_ENV
            or is_secret_env_name(name)
            or (isinstance(value, str) and _has_secret_url(value))
        ):
            env.pop(name, None)
    blocked = provider_env_vars()
    for key, value in (extra or {}).items():
        if key in blocked or key in _NON_CHILD_ENV:
            continue
        env[key] = value
    for name in allow:
        if name in _NON_CHILD_ENV:
            continue
        if name in source and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", name):
            env[name] = source[name]
    return env


def removed_secret_names(
    env: Mapping[str, str], base: Mapping[str, str] | None = None
) -> list[str]:
    """Names present in the parent but dropped from *env*."""

    source = os.environ if base is None else base
    removed: list[str] = []
    for name, value in source.items():
        if name in env:
            continue
        if is_secret_env_name(name) or (
            isinstance(value, str) and _has_secret_url(value)
        ):
            removed.append(name)
    return removed


def process_env(
    base: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Strict non-secret environment for LSP and MCP child processes."""

    source = os.environ if base is None else base
    env: dict[str, str] = {}
    for name in ALLOWED_PROCESS_ENV:
        value = source.get(name)
        if value:
            env[name] = value
    for key, value in source.items():
        if key.startswith(("LC_", "XDG_")):
            env[key] = value
    blocked = provider_env_vars()
    for key, value in (extra or {}).items():
        if key in blocked or key in _NON_CHILD_ENV:
            continue
        env[key] = value
    return env

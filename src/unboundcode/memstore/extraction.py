"""Extraction-mode configuration shared by the dashboard and CLI.

The web routes and ``unboundcode memory extraction`` must make the same
decision from the same config file. Keeping the read-modify-write here also
means a settings change preserves every unrelated key in ``config.yaml``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

DEFAULT_MODE = "auto"


def config_path() -> Path:
    return Path.home() / ".unboundcode" / "config.yaml"


def read_config() -> dict[str, Any]:
    path = config_path()
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def write_config(data: dict[str, Any]) -> None:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=".config.", suffix=".yaml", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def provider_ready(provider: str) -> bool:
    from unboundcode.onboarding import PROVIDERS, get_provider_api_key

    info = PROVIDERS.get(provider)
    if info is None:
        return False
    env_var = info.get("env_var")
    if env_var is None:
        return True
    return bool(
        get_provider_api_key(provider) or os.environ.get(str(env_var), "")
    )


def provider_for(model: str | None) -> str | None:
    if not model:
        return None
    if "/" in model:
        return model.split("/", 1)[0]
    from unboundcode.config import get_settings

    return get_settings().default_provider


def any_provider_ready() -> bool:
    from unboundcode.onboarding import PROVIDERS

    return any(provider_ready(name) for name in PROVIDERS)


def known_models(provider: str) -> set[str]:
    """The same model catalog the dashboard and setup wizard expose."""

    from unboundcode.onboarding import PROVIDERS, get_models_for_provider

    models = set(get_models_for_provider(provider, include_custom=True))
    info = PROVIDERS.get(provider)
    if info and info.get("default_model"):
        models.add(str(info["default_model"]))
    return models


def normalize_model(model: str) -> str:
    from unboundcode.config import get_settings
    from unboundcode.onboarding import PROVIDERS

    model = model.strip()
    if not model:
        raise ValueError("A hosted model is required")
    if "/" in model:
        provider, bare_model = model.split("/", 1)
    else:
        bare_model = model
        provider = next(
            (
                name
                for name, info in PROVIDERS.items()
                if info.get("default_model") == model
            ),
            get_settings().default_provider,
        )
        model = f"{provider}/{model}" if provider else model
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider or model}")
    if bare_model not in known_models(provider):
        raise ValueError(f"Unknown model for {provider}: {bare_model}")
    if not provider_ready(provider):
        raise ValueError(f"No credentials are configured for {provider}")
    return model


def _mode_from_config(extraction: str, model: str) -> tuple[str, str | None]:
    if extraction == "light-model":
        if model:
            return "hosted", None
        return "local", "Hosted mode is selected but no model is configured"
    if extraction == "auto":
        return ("hosted" if model else "local"), None
    if extraction == "off":
        return "off", None
    return "local", None


def last_hosted_job_at(
    store: Any = None, *, project_id: str | None = None
) -> str | None:
    if store is None:
        return None
    if project_id is None:
        row = store.fetchone(
            "SELECT MAX(created_at) AS at FROM job_queue "
            "WHERE kind = 'extract_session' AND status = 'done' "
            "AND model IS NOT NULL"
        )
    else:
        row = store.fetchone(
            "SELECT MAX(created_at) AS at FROM job_queue "
            "WHERE kind = 'extract_session' AND status = 'done' "
            "AND model IS NOT NULL AND project_id = ?",
            (project_id,),
        )
    return row["at"] if row and row["at"] else None


def view(store: Any = None, *, project_id: str | None = None) -> dict[str, Any]:
    """Return the section 4.3 extraction shape without exposing a key."""

    from unboundcode.config import get_settings

    config = get_settings().memory
    stored_model = str(getattr(config, "light_model", "") or "")
    decision_model = str(getattr(config, "decision_model", "") or "")
    extraction = str(getattr(config, "extraction", DEFAULT_MODE))
    mode, reason = _mode_from_config(extraction, stored_model)
    provider = provider_for(stored_model)
    hosted_available = bool(
        stored_model and provider and provider_ready(provider)
    )
    any_ready = any_provider_ready()
    # Without any provider credentials there is nothing the user can select yet,
    # so that is the more useful reason on a fresh install (plan 4.3 example).
    if not any_ready:
        unavailable = "No provider credentials are configured"
    elif not stored_model:
        unavailable = "Select a hosted model first"
    elif not hosted_available:
        unavailable = f"No credentials are configured for {provider}"
    else:
        unavailable = None
    if mode == "hosted" and not hosted_available:
        reason = reason or unavailable
        mode = "local"
    return {
        "mode": mode,
        "model": stored_model or None,
        "provider": provider,
        "hosted_available": hosted_available,
        "any_provider_ready": any_ready,
        # Local mode can still be missing a model (the shipped auto + empty
        # default); the reason must explain that rather than disappear.
        "unavailable_reason": (reason or unavailable) if mode == "local" else unavailable,
        "last_hosted_job_at": last_hosted_job_at(store, project_id=project_id),
        "applies_to": "all_projects",
        # Plan 13.5: decisions may be made by a different model than the one
        # that produces candidates, and the output must say which.
        "decision_model": decision_model or None,
        "decision_note": (
            "Decisions use the decision model; the light model only produces "
            "candidates."
            if decision_model and stored_model
            else "Decisions use the decision model." if decision_model else None
        ),
    }


def update(
    mode: str,
    *,
    model: str | None = None,
    confirm_hosted: bool = False,
    store: Any = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Apply one Off/Local/Hosted choice atomically and return the new view."""

    if mode not in ("off", "local", "hosted"):
        raise ValueError("mode must be off, local, or hosted")
    current = view(store, project_id=project_id)
    data = read_config()
    memory = data.setdefault("memory", {})
    if not isinstance(memory, dict):
        memory = {}
        data["memory"] = memory

    new_model: str | None = None
    if mode == "hosted":
        if not model or not model.strip():
            raise ValueError("A hosted model is required")
        new_model = normalize_model(model)
        current_model = current["model"]
        if current_model and "/" not in current_model:
            # Older configs may store a bare model; compare it in the same
            # provider/model form as the normalized request.
            provider = new_model.split("/", 1)[0]
            current_model = f"{provider}/{current_model}"
        changing = current["mode"] != "hosted" or current_model != new_model
        if changing and not confirm_hosted:
            raise PermissionError(
                "Enabling Hosted or changing its model requires confirmation"
            )
        memory["extraction"] = "auto"
        memory["light_model"] = new_model
    elif mode == "off":
        memory["extraction"] = "off"
    else:
        memory["extraction"] = "local"

    write_config(data)
    try:
        from unboundcode.config import get_settings

        settings = get_settings().memory
        settings.extraction = str(memory["extraction"])
        if new_model is not None:
            settings.light_model = new_model
    except Exception:
        pass
    return view(store, project_id=project_id)


__all__ = [
    "any_provider_ready",
    "config_path",
    "known_models",
    "last_hosted_job_at",
    "normalize_model",
    "provider_for",
    "provider_ready",
    "read_config",
    "update",
    "view",
    "write_config",
]

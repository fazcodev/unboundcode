"""Settings API routes.

Reads ride the app-level dashboard session. Writes that persist provider
credentials or configuration additionally require ``SYSTEM_CONFIG`` (granted
only to the loopback bootstrap session) via :func:`require_system_config`,
so a script/bearer session cannot rewrite stored API keys.
"""

import os
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from unboundcode.auth.session import Session
from unboundcode.web.auth import require_dashboard_session, require_system_config

router = APIRouter()


class ProviderConfig(BaseModel):
    """Provider configuration."""
    name: str
    api_key: str | None = None
    model: str | None = None


class SettingsUpdate(BaseModel):
    """Settings update request."""
    default_provider: str | None = None
    provider_model: dict[str, str] | None = None  # {provider: model}
    api_key: dict[str, str] | None = None  # {provider: api_key}
    # {provider: base_url}; a name that is not in the catalog becomes a
    # custom OpenAI-compatible provider.
    provider_base_url: dict[str, str] | None = None


@router.get("/settings")
async def get_settings():
    """Get current settings."""
    from unboundcode.onboarding import (
        PROVIDERS,
        get_credentials_path,
        load_config,
        provider_info,
        provider_names,
    )

    config = load_config()

    # Load credentials to check which providers have keys
    credentials = {}
    creds_path = get_credentials_path()
    if creds_path.exists():
        import yaml
        with open(creds_path) as f:
            credentials = yaml.safe_load(f) or {}

    settings = {
        "default_provider": config.get("default_provider", "gemini"),
        "providers": {},
        "config_path": str(Path.home() / ".unboundcode" / "config.yaml"),
        "config_exists": (Path.home() / ".unboundcode" / "config.yaml").exists(),
    }

    # Build provider info with current model and key status
    for provider_name in provider_names():
        info = provider_info(provider_name)
        provider_config = config.get("providers", {}).get(provider_name, {})
        env_var = info.get("env_var")

        settings["providers"][provider_name] = {
            "display_name": info.get("name", provider_name),
            "model": provider_config.get("model", info.get("default_model", "")),
            "has_key": bool(
                provider_config.get("api_key")
                or credentials.get(provider_name)
                or (env_var and os.environ.get(env_var))
            ),
            "env_var": env_var,
            "base_url": provider_config.get("base_url"),
            "custom": provider_name not in PROVIDERS,
        }

    return settings


@router.get("/settings/providers")
async def get_available_providers():
    """Get list of available providers with dynamic model lists."""
    from unboundcode.onboarding import (
        PROVIDERS,
        get_models_for_provider,
        provider_info,
        provider_names,
    )

    providers = []
    for name in provider_names():
        info = provider_info(name)
        # Get dynamic model list
        models = get_models_for_provider(name)

        providers.append({
            "name": name,
            "display_name": info.get("name", name),
            "models": models,
            "default_model": info.get("default_model", ""),
            "env_var": info.get("env_var"),
            "docs_url": info.get("docs_url"),
            "base_url": info.get("base_url"),
            "custom": name not in PROVIDERS,
        })

    return {"providers": providers}


@router.get("/settings/models/{provider}")
async def get_provider_models(provider: str):
    """Get available models for a specific provider."""
    from unboundcode.onboarding import (
        get_all_custom_models,
        get_models_for_provider,
        provider_info,
    )

    info = provider_info(provider)
    if not info:
        raise HTTPException(
            status_code=404, detail=f"Provider '{provider}' not found")

    models = get_models_for_provider(provider)
    custom_models = get_all_custom_models().get(provider, [])

    return {
        "provider": provider,
        "models": models,
        "custom_models": custom_models,
        "default": info.get("default_model", ""),
    }


class CustomModelRequest(BaseModel):
    """Request to add a custom model."""
    provider: str
    model: str


@router.post("/settings/models/custom")
async def add_custom_model_endpoint(
    request: CustomModelRequest,
    http_request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Add a custom model that doesn't exist in LiteLLM mapping."""
    require_system_config(session, http_request)
    from unboundcode.onboarding import add_custom_model, provider_info

    if not provider_info(request.provider):
        raise HTTPException(
            status_code=404, detail=f"Provider '{request.provider}' not found")

    if not request.model or not request.model.strip():
        raise HTTPException(status_code=400, detail="Model name is required")

    success = add_custom_model(request.provider, request.model.strip())

    if success:
        return {
            "success": True,
            "message": f"Custom model '{request.model}' added for {request.provider}",
        }
    else:
        return {"success": False, "message": f"Model '{request.model}' already exists"}


@router.delete("/settings/models/custom/{provider}/{model}")
async def remove_custom_model_endpoint(
    provider: str,
    model: str,
    http_request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Remove a custom model."""
    require_system_config(session, http_request)
    from unboundcode.onboarding import provider_info, remove_custom_model

    if not provider_info(provider):
        raise HTTPException(
            status_code=404, detail=f"Provider '{provider}' not found")

    success = remove_custom_model(provider, model)

    if success:
        return {"success": True, "message": f"Custom model '{model}' removed from {provider}"}
    else:
        raise HTTPException(
            status_code=404, detail=f"Custom model '{model}' not found for {provider}")


@router.get("/settings/models/custom")
async def list_custom_models():
    """List all custom models."""
    from unboundcode.onboarding import get_all_custom_models
    return {"custom_models": get_all_custom_models()}


@router.post("/settings/models/refresh/{provider}")
async def refresh_models(provider: str):
    """Force refresh model list from LiteLLM (clears cache)."""
    from unboundcode.onboarding import get_models_for_provider, provider_info

    if not provider_info(provider):
        raise HTTPException(
            status_code=404, detail=f"Provider '{provider}' not found")

    # Get fresh models (include_custom=False to see base LiteLLM models)
    models = get_models_for_provider(provider, include_custom=False)

    return {
        "provider": provider,
        "models": models,
        "count": len(models),
    }


@router.post("/settings")
async def update_settings(
    request: SettingsUpdate,
    http_request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Update settings (default provider, models)."""
    require_system_config(session, http_request)
    import yaml

    from unboundcode.onboarding import (
        PROVIDERS,
        get_config_path,
        get_credentials_path,
        load_config,
    )

    config = load_config()
    changed = False

    # Update default provider
    if request.default_provider:
        config["default_provider"] = request.default_provider
        changed = True

    # Update provider models
    if request.provider_model:
        if "providers" not in config:
            config["providers"] = {}
        for provider_name, model in request.provider_model.items():
            if provider_name not in config["providers"]:
                config["providers"][provider_name] = {}
            config["providers"][provider_name]["model"] = model
            changed = True

    # A base URL turns an unknown name into a custom OpenAI-compatible provider
    # and overrides the endpoint of a known one (Azure OpenAI, a proxy, ...).
    if request.provider_base_url:
        if "providers" not in config:
            config["providers"] = {}
        for provider_name, base_url in request.provider_base_url.items():
            entry = config["providers"].get(provider_name)
            if not isinstance(entry, dict):
                entry = {}
            entry["base_url"] = base_url.strip()
            if provider_name not in PROVIDERS:
                entry.setdefault("provider", "openai")
                entry.setdefault("label", provider_name)
            config["providers"][provider_name] = entry
            changed = True

    # Update API keys (stored in credentials file)
    if request.api_key:
        creds_path = get_credentials_path()
        credentials = {}
        if creds_path.exists():
            with open(creds_path) as f:
                credentials = yaml.safe_load(f) or {}

        for provider_name, api_key in request.api_key.items():
            if api_key:  # Only update if key is provided
                credentials[provider_name] = api_key

        # Save credentials atomically with owner-only permissions (C3).
        from unboundcode.auth.file_security import write_secret_file

        write_secret_file(creds_path, yaml.dump(credentials, default_flow_style=False))
        changed = True

    # Save config (owner-only; never includes api_key fields).
    if changed:
        from unboundcode.auth.file_security import write_secret_file

        config_path = get_config_path()
        providers = config.get("providers") if isinstance(config, dict) else None
        if isinstance(providers, dict):
            for entry in providers.values():
                if isinstance(entry, dict):
                    entry.pop("api_key", None)
        write_secret_file(config_path, yaml.dump(config, default_flow_style=False))

        return {"success": True, "message": "Settings saved"}

    return {"success": True, "message": "No changes to save"}


@router.delete("/settings/api-key/{provider}")
async def delete_api_key(
    provider: str,
    http_request: Request,
    session: Session = Depends(require_dashboard_session),
):
    """Delete an API key for a provider."""
    require_system_config(session, http_request)
    import yaml

    from unboundcode.onboarding import get_credentials_path

    creds_path = get_credentials_path()
    if not creds_path.exists():
        raise HTTPException(status_code=404, detail="No credentials found")

    with open(creds_path) as f:
        credentials = yaml.safe_load(f) or {}

    if provider in credentials:
        del credentials[provider]
        from unboundcode.auth.file_security import write_secret_file

        write_secret_file(creds_path, yaml.dump(credentials, default_flow_style=False))
        return {"success": True, "message": f"API key for {provider} deleted"}

    raise HTTPException(
        status_code=404, detail=f"No API key found for {provider}")


@router.get("/settings/hooks")
async def get_hooks():
    """Get hooks configuration."""
    hooks_path = Path.cwd() / ".unboundcode" / "hooks.yaml"

    if not hooks_path.exists():
        return {"hooks": [], "path": str(hooks_path), "exists": False}

    try:
        import yaml
        with open(hooks_path) as f:
            data = yaml.safe_load(f) or {}
        return {
            "hooks": data.get("hooks", []),
            "path": str(hooks_path),
            "exists": True,
        }
    except Exception as e:
        from unboundcode.memstore.secrets import redact

        raise HTTPException(status_code=500, detail=redact(str(e)))


@router.get("/settings/skills")
async def get_skills():
    """Get available skills."""
    from unboundcode.skills import SkillsEngine

    engine = SkillsEngine()
    skills = engine.load_skills()

    return {
        "skills": [
            {
                "name": skill.name,
                "description": skill.description,
                "steps": len(skill.steps),
            }
            for skill in skills.values()
        ]
    }

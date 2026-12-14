from unboundcode import onboarding


def test_custom_provider_is_saved_and_listed(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(onboarding, "get_config_path", lambda: tmp_path / "config.yaml")
    monkeypatch.setattr(
        onboarding, "get_credentials_path", lambda: tmp_path / ".credentials"
    )

    slug = onboarding.save_custom_provider(
        "My Lab", "http://localhost:8000/v1", "llama-3.1-8b", "sk-test"
    )

    assert slug == "my-lab"
    assert "my-lab" in onboarding.provider_names()
    info = onboarding.provider_info("my-lab")
    assert info["base_url"] == "http://localhost:8000/v1"
    assert info["default_model"] == "llama-3.1-8b"
    assert onboarding.get_models_for_provider("my-lab") == ["llama-3.1-8b"]


def test_setup_keeps_previously_configured_providers(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(onboarding, "get_config_path", lambda: tmp_path / "config.yaml")

    onboarding._save_provider_choice("deepseek", "deepseek-chat")
    config = onboarding._save_provider_choice("groq", "openai/gpt-oss-120b")

    assert config["default_provider"] == "groq"
    assert set(config["providers"]) == {"deepseek", "groq"}
    assert config["providers"]["deepseek"]["model"] == "deepseek-chat"


def test_openrouter_uses_the_full_catalog_without_the_native_limit(
    monkeypatch,
) -> None:
    catalog = [f"vendor/model-{index:03d}:free" for index in range(40)]
    monkeypatch.setattr(onboarding, "_openrouter_catalog", lambda timeout=8.0: catalog)
    monkeypatch.setattr(onboarding, "load_config", lambda: {})

    models = onboarding.get_models_for_provider("openrouter")

    assert catalog[0] in models
    assert catalog[-1] in models
    assert len(models) >= 40


def test_custom_models_are_listed_first(monkeypatch) -> None:
    monkeypatch.setattr(
        onboarding, "_openrouter_catalog", lambda timeout=8.0: ["vendor/base"]
    )
    monkeypatch.setattr(
        onboarding,
        "load_config",
        lambda: {"custom_models": {"openrouter": ["my/private-model"]}},
    )

    models = onboarding.get_models_for_provider("openrouter")

    assert models[0] == "my/private-model"


def test_listing_follows_the_entry_provider_and_skips_retired_models(
    monkeypatch,
) -> None:
    import litellm

    table = {
        "gpt-5.6": {"mode": "chat", "litellm_provider": "openai"},
        "o4-mini": {"mode": "chat", "litellm_provider": "openai"},
        "gpt-retired": {
            "mode": "chat",
            "litellm_provider": "openai",
            "deprecation_date": "2020-01-01",
        },
        "gpt-image-1": {"mode": "image", "litellm_provider": "openai"},
        "ft:gpt-4o": {"mode": "chat", "litellm_provider": "openai"},
        "openai/container": {"mode": "chat", "litellm_provider": "openai"},
        "claude-sonnet-5": {"mode": "chat", "litellm_provider": "anthropic"},
    }
    monkeypatch.setattr(litellm, "model_cost", table)
    monkeypatch.setattr(onboarding, "load_config", lambda: {})

    models = onboarding.get_models_for_provider("openai")

    assert "gpt-5.6" in models
    assert "o4-mini" in models
    assert "gpt-retired" not in models
    assert "gpt-image-1" not in models
    assert "ft:gpt-4o" not in models
    assert "openai/container" not in models
    assert "claude-sonnet-5" not in models


def test_openrouter_rows_show_the_catalog_name(monkeypatch) -> None:
    monkeypatch.setattr(
        onboarding, "_openrouter_catalog", lambda timeout=8.0: ["recursive/flint-v1.1:free"]
    )
    monkeypatch.setattr(onboarding, "load_config", lambda: {})
    monkeypatch.setattr(onboarding, "_catalog_ready", lambda timeout: True)
    monkeypatch.setitem(
        onboarding._OPENROUTER_NAMES,
        "recursive/flint-v1.1:free",
        "Recursive: Flint 1.1 (free)",
    )

    items = onboarding.model_menu_items("openrouter")

    assert items[0].value == "recursive/flint-v1.1:free"
    assert items[0].detail == "Recursive: Flint 1.1 (free)"


def test_ollama_lists_the_pulled_tags(monkeypatch) -> None:
    monkeypatch.setattr(
        onboarding,
        "_ollama_installed",
        lambda timeout=1.5: ["llama3.2:3b", "qwen2.5-coder:7b"],
    )
    monkeypatch.setattr(onboarding, "load_config", lambda: {})

    models = onboarding.get_models_for_provider("ollama")

    assert set(models) == {"llama3.2:3b", "qwen2.5-coder:7b"}


def test_corrupt_saved_key_falls_back_to_the_environment(monkeypatch, tmp_path) -> None:
    import yaml

    creds = tmp_path / ".credentials"
    creds.write_text(yaml.safe_dump({"openrouter": chr(27)}), encoding="utf-8")
    monkeypatch.setattr(onboarding, "get_credentials_path", lambda: creds)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-good")

    assert onboarding.load_credential("openrouter") == "sk-or-v1-good"

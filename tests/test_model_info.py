"""The line under the prompt that names the model and its effort."""

from unboundcode.agent.model_info import (
    format_model_info,
    model_info,
    set_model_info_provider,
)


def _levels(*items: str):
    return lambda model, provider="": tuple(items)


def test_model_and_effort_are_on_one_line(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.effort_levels", _levels("low", "medium", "high")
    )

    line = format_model_info("meta/muse-ember-1.1:free", "openrouter", "low")

    assert line is not None
    assert line.plain == "Model meta/muse-ember-1.1:free · Effort low"


def test_the_effort_level_uses_its_exact_api_name(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.effort_levels",
        _levels("low", "medium", "high", "xhigh"),
    )

    line = format_model_info("meta/muse-ember-1.1:free", "openrouter", "xhigh")

    assert line is not None
    assert line.plain == "Model meta/muse-ember-1.1:free · Effort xhigh"


def test_no_effort_pick_shows_the_model_default(monkeypatch) -> None:
    monkeypatch.setattr(
        "unboundcode.reasoning.effort_levels", _levels("low", "medium")
    )

    line = format_model_info("meta/muse-ember-1.1:free", "openrouter", "")

    assert line is not None
    assert line.plain == "Model meta/muse-ember-1.1:free · Effort Model default"


def test_a_model_without_effort_levels_shows_only_its_name(monkeypatch) -> None:
    monkeypatch.setattr("unboundcode.reasoning.effort_levels", _levels())

    line = format_model_info("deepseek-v4-pro", "deepseek", "high")

    assert line is not None
    assert line.plain == "Model deepseek-v4-pro"


def test_a_stale_level_is_not_shown(monkeypatch) -> None:
    monkeypatch.setattr("unboundcode.reasoning.effort_levels", _levels("low"))

    line = format_model_info("old/model", "openrouter", "max")

    assert line is not None
    assert line.plain == "Model old/model · Effort Model default"


def test_no_model_means_no_line() -> None:
    assert format_model_info("") is None
    assert format_model_info("   ") is None


def test_the_registered_provider_supplies_the_line(monkeypatch) -> None:
    monkeypatch.setattr("unboundcode.reasoning.effort_levels", _levels("low"))
    set_model_info_provider(lambda: ("gpt-5", "openai", "low"))
    try:
        line = model_info()
        assert line is not None
        assert line.plain == "Model gpt-5 · Effort low"
    finally:
        set_model_info_provider(None)
        assert model_info() is None


def test_a_failing_provider_never_breaks_a_paint() -> None:
    def broken():
        raise RuntimeError("no provider")

    set_model_info_provider(broken)
    try:
        assert model_info() is None
    finally:
        set_model_info_provider(None)

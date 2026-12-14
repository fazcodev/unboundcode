"""Model choices for swarm agent roles.

Each swarm agent uses the model the user picked for its role, or the default
model when none was picked. A role can also be set to ``best``: no pin, and a
model is resolved when the swarm starts. This module holds the model catalog,
the per-role choices, and the picker's state logic. It has no terminal code, so
it can be tested directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Iterable

from unboundcode.config import ProviderConfig, get_settings
from unboundcode.model_tiers import (
    available_providers,
    canonical_id,
    choose_route,
    credential_for,
    get_catalog,
    provider_available,
    tier_for_choice,
)
from unboundcode.model_tiers.catalog import TierEntry
from unboundcode.providers import Provider
from unboundcode.reasoning import (
    effort_choices,
    effort_label,
    effort_levels,
    supports_effort_level,
)

if TYPE_CHECKING:
    from unboundcode.config import Settings

# Picker order. Each value matches an AgentRole value in autonomous/swarm.py.
AGENT_ROLES: tuple[str, ...] = (
    "coder",
    "tester",
    "reviewer",
    "debugger",
    "documenter",
    "devops",
    "researcher",
    "planner",
    "merger",
)

# Only the optional specialists can be turned off. The other roles carry the
# workflow the planner depends on, so the picker does not offer a disable row
# for them and the orchestrator ignores them if they arrive another way.
DISABLEABLE_ROLES: tuple[str, ...] = ("debugger", "devops", "merger")

ROLE_DESCRIPTIONS: dict[str, str] = {
    "coder": "writes the code changes",
    "tester": "writes and runs tests",
    "reviewer": "reviews the combined result",
    "debugger": "finds and fixes bugs",
    "documenter": "writes docs and docstrings",
    "devops": "build, CI, and config work",
    "researcher": "reads code and reports findings",
    "planner": "splits the task into subtasks",
    "merger": "resolves merge conflicts",
}

_KNOWN_PROVIDERS = (
    "anthropic",
    "deepseek",
    "fireworks_ai",
    "gemini",
    "groq",
    "mistral",
    "ollama",
    "openai",
    "openrouter",
    "together_ai",
    "xai",
)
_MAX_MODEL_ID_LENGTH = 200
_NAVIGATION = {"up": -1, "down": 1}


@dataclass(frozen=True)
class ModelChoice:
    """A model id, the provider settings it is sent with, and its effort.

    ``effort`` is the reasoning effort for this role only. Empty means the
    model default, so choices made before effort existed still compare equal.
    """

    model_id: str
    provider_name: str
    effort: str = ""


def same_model(first: ModelChoice | None, second: ModelChoice | None) -> bool:
    """True when two choices name the same model and provider, ignoring effort."""

    return (
        first is not None
        and second is not None
        and first.model_id == second.model_id
        and first.provider_name == second.provider_name
    )


@dataclass(frozen=True)
class ModelRow:
    """One browser row: a model the user can pick and how it is described."""

    choice: ModelChoice
    tier: int | None
    available: bool
    note: str = ""


@dataclass(frozen=True)
class BrowserRow:
    """A filtered browser row, or the escape hatch for a typed model id."""

    model: ModelRow | None = None
    use_text: str = ""


def _note(entry: TierEntry, provider: str) -> str:
    price = (
        f"${entry.input_usd_per_mtok:.2f}/Mtok"
        if entry.input_usd_per_mtok
        else "free"
    )
    context = f"{entry.context // 1000}k" if entry.context else "?"
    return f"{provider} · {context} · {price}"


def browser_models(
    settings: Settings,
    keep: Iterable[ModelChoice] = (),
    available: frozenset[str] | None = None,
    default: ModelChoice | None = None,
) -> list[ModelRow]:
    """Every model the user can call, ranked first, plus kept pins and the default."""

    catalog = get_catalog()
    keys = available if available is not None else available_providers(settings)
    rows: list[ModelRow] = []
    seen: set[ModelChoice] = set()
    for entry in catalog.entries:
        route = choose_route(entry, keys)
        if route is None:
            continue
        choice = ModelChoice(route.model_id, route.provider)
        seen.add(choice)
        rows.append(
            ModelRow(
                choice=choice,
                tier=entry.tier,
                available=True,
                note=_note(entry, route.provider),
            )
        )
    for choice in keep:
        if choice in seen:
            continue
        seen.add(choice)
        tier = _tier_for(choice)
        keyed = provider_available(settings, choice.provider_name)
        note = "pinned · custom id" if keyed else f"{choice.provider_name} · no key"
        rows.append(ModelRow(choice=choice, tier=tier, available=keyed, note=note))
    if default is not None and default not in seen:
        default_available = provider_available(settings, default.provider_name)
        rows.append(
            ModelRow(
                choice=default,
                tier=_tier_for(default),
                available=default_available,
                note="default" if default_available else "default · no key",
            )
        )
    # A model the user configured but LiteLLM has not listed yet is still
    # selectable, as an unranked row, without typing its id.
    canonical_seen = {
        (row.choice.provider_name, canonical_id(row.choice.model_id)) for row in rows
    }
    for choice in _configured_choices(settings):
        key = (choice.provider_name, canonical_id(choice.model_id))
        if key in canonical_seen:
            continue
        canonical_seen.add(key)
        rows.append(
            ModelRow(
                choice=choice,
                tier=_tier_for(choice),
                available=True,
                note=f"configured · {choice.provider_name}",
            )
        )
    # Ranked rows keep their catalog order. Unranked rows (including the
    # default and configured ids) read best by id, as the plan specifies.
    ranked = [row for row in rows if row.tier is not None]
    unranked = sorted(
        (row for row in rows if row.tier is None),
        key=lambda row: row.choice.model_id.lower(),
    )
    return ranked + unranked


def _configured_choices(settings: Settings) -> list[ModelChoice]:
    """Models named in settings for providers that have a key."""

    choices: list[ModelChoice] = []
    for provider_name, config in settings.providers.items():
        if not provider_available(settings, provider_name):
            continue
        model_id = (config.model or "").strip()
        if model_id:
            choices.append(ModelChoice(model_id, provider_name))
    for provider_name, model_ids in settings.custom_models.items():
        if not provider_available(settings, provider_name):
            continue
        for model_id in model_ids:
            text = str(model_id).strip()
            if text:
                choices.append(ModelChoice(text, provider_name))
    return choices


def _tier_for(choice: ModelChoice) -> int | None:
    """The tier of a pinned or configured model, when the catalog knows it."""

    return tier_for_choice(get_catalog(), choice.provider_name, choice.model_id)


def model_catalog(settings: Settings) -> list[ModelChoice]:
    """Every available model, ranked first. Kept for callers of the old API."""

    return [row.choice for row in browser_models(settings)]


def default_model_choice(settings: Settings) -> ModelChoice:
    """The default model together with the provider that serves it.

    Derived from settings first: ``settings.default_provider`` and its
    configured model are the one definition of "default" the picker, typed
    ids, and the orchestrator all share. ``Provider()`` is only the fallback
    for an env-only provider with no settings entry — asking it first could
    name a different provider's model than the settings default (the
    env-only Gemini fallback), so the picker would show one default while
    typed ids resolved against another.
    """

    config = settings.providers.get(settings.default_provider)
    model_id = (config.model or "").strip() if config is not None else ""
    if model_id:
        return ModelChoice(model_id, settings.default_provider)
    provider = Provider()
    return ModelChoice(provider.config.model, provider.provider_name)


def load_persisted_role_models(settings: Settings) -> dict[str, ModelChoice]:
    """Role pins saved by /swarm-models, for callers that never open the picker.

    The CLI seeds its session dicts from the same section; web routes use
    this so dashboard delegations honour the same pins. Unknown roles are
    dropped so a stale section cannot round-trip forever.
    """

    pins: dict[str, ModelChoice] = {}
    try:
        persisted = settings.swarm
    except Exception:  # noqa: BLE001 - a broken section must not break callers
        return pins
    known = set(AGENT_ROLES)
    for role_name, pin in (persisted.role_models or {}).items():
        if pin.model and pin.provider and str(role_name) in known:
            pins[str(role_name)] = ModelChoice(
                pin.model, pin.provider, pin.effort or ""
            )
    return pins


def build_provider(choice: ModelChoice) -> Provider:
    """A provider for one role.

    The config is a copy. It shares the api key with the settings provider, but
    writing the model into the shared object would change the default for every
    other agent in the process.

    An env-only provider has no settings entry, so ``Provider`` would hand back
    the Gemini fallback config. In that case build a fresh config with the real
    model id. A saved credential is copied into the config like the rest of the
    app does; otherwise LiteLLM reads the provider's environment key.
    """

    provider = Provider(choice.provider_name)
    settings = get_settings()
    if choice.provider_name not in settings.providers:
        provider.config = ProviderConfig(model=choice.model_id)
    else:
        provider.config = provider.config.model_copy(
            update={"model": choice.model_id}
        )

    # Provider._get_model_name() adds the ollama/ prefix when the settings
    # entry is marked as an Ollama provider. Catalog route ids already carry
    # it, so keep exactly one copy in the model id the provider sees.
    model_id = provider.config.model
    if provider.config.provider == "ollama":
        if model_id.startswith("ollama/"):
            provider.config = provider.config.model_copy(
                update={"model": model_id[len("ollama/"):]}
            )
    elif choice.provider_name == "ollama" and not model_id.startswith("ollama/"):
        provider.config = provider.config.model_copy(
            update={"model": f"ollama/{model_id}"}
        )

    # The rest of the app loads a saved credential into the request config
    # instead of exporting it, so shell tools cannot inherit it. Do the same
    # for a role provider; LiteLLM still falls back to its env var when this
    # returns None.
    api_key = credential_for(settings, choice.provider_name)
    if api_key and not provider.config.api_key:
        provider.config = provider.config.model_copy(update={"api_key": api_key})
    # A choice from an older caller, or one made before the model changed,
    # can carry an effort the model does not accept. Drop that rather than
    # failing the first request.
    if choice.effort and supports_effort_level(
        choice.model_id, choice.provider_name, choice.effort
    ):
        provider.reasoning_effort = choice.effort
    return provider


def custom_model_error(text: str) -> str:
    """Why a typed model id cannot be used, or an empty string when it is valid."""

    model_id = text.strip()
    if not model_id:
        return "no model id was entered"
    if len(model_id) > _MAX_MODEL_ID_LENGTH:
        return "the model id is too long"
    if any(ch.isspace() or not ch.isprintable() for ch in model_id):
        return "the model id must not contain spaces or control characters"
    return ""


def provider_for_model(text: str, default_provider: str) -> str:
    """Infer the provider for a typed model id from its prefix or name."""

    model_id = text.strip()
    lowered = model_id.lower()
    prefix = lowered.split("/", 1)[0] if "/" in lowered else ""
    if prefix and (prefix in _KNOWN_PROVIDERS or prefix in settings_provider_names()):
        return prefix
    if "claude" in lowered:
        return "anthropic"
    if lowered.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return default_provider


def settings_provider_names() -> tuple[str, ...]:
    """Names configured in settings, read at call time."""

    try:
        return tuple(get_settings().providers)
    except Exception:  # noqa: BLE001 - a broken config must not break typing
        return ()


def _custom_choice(
    text: str, available: Iterable[str], default_provider: str
) -> ModelChoice:
    """Resolve a typed id to the best catalog route when one is known."""

    model_id = text.strip()
    keys = frozenset(available)
    lowered = model_id.lower()
    for entry in get_catalog().entries:
        for route in entry.routes:
            if route.model_id.lower() == lowered:
                return ModelChoice(model_id, route.provider)
        if entry.id.lower() == lowered:
            route = choose_route(entry, keys)
            if route is not None:
                return ModelChoice(route.model_id, route.provider)
            if entry.routes:
                # Keep the model on its real provider even without a key; the
                # run then fails where the key check says it will.
                route = entry.routes[0]
                return ModelChoice(route.model_id, route.provider)
    return ModelChoice(model_id, provider_for_model(model_id, default_provider))


def choice_for_custom(text: str, settings: Settings) -> ModelChoice:
    """Build the choice for a typed model id, preferring a catalog route."""

    return _custom_choice(
        text, available_providers(settings), settings.default_provider
    )


@dataclass(frozen=True)
class Option:
    """One row in a role's menu.

    ``kind`` is "default", "best", "browse", "effort", "disable", or "enable".
    """

    kind: str
    choice: ModelChoice | None = None


@dataclass
class PickerState:
    """Everything the picker shows. ``reduce_key`` returns a new state for each key."""

    roles: list[str]
    models: list[ModelRow]
    default_model: str
    default_provider: str = "gemini"
    default_choice: ModelChoice | None = None
    assignments: dict[str, ModelChoice] = field(default_factory=dict)
    disabled_roles: set[str] = field(default_factory=set)
    auto_roles: set[str] = field(default_factory=set)
    available: tuple[str, ...] = ()
    agent_index: int = 0
    model_index: int = 0
    focus: str = "agents"  # "agents", "models", or "effort"
    browse_role: str | None = None
    browse_index: int = 0
    browse_filter: str = ""
    effort_role: str | None = None
    effort_index: int = 0
    done: bool = False
    message: str = ""

    @property
    def role(self) -> str:
        return self.roles[self.agent_index]


def new_picker_state(
    settings: Settings,
    assignments: dict[str, ModelChoice],
    disabled_roles: set[str] | None = None,
    auto_roles: set[str] | None = None,
) -> PickerState:
    keys = available_providers(settings)
    # The header and typed-id fallback also cover configured providers outside
    # the catalog allowlist, so the user can see and keep their pins.
    all_keys = set(keys)
    for provider_name in (*settings.providers, *settings.custom_models):
        if provider_available(settings, provider_name):
            all_keys.add(provider_name)
    choice = default_model_choice(settings)
    return PickerState(
        roles=list(AGENT_ROLES),
        models=browser_models(settings, available=keys, default=choice),
        default_model=choice.model_id,
        default_provider=settings.default_provider,
        default_choice=choice,
        assignments=dict(assignments),
        disabled_roles=set(disabled_roles or ()),
        auto_roles=set(auto_roles or ()),
        available=tuple(sorted(all_keys)),
    )


def options_for(state: PickerState, role: str) -> list[Option]:
    """The role menu: default, best, browse, effort after a pin, and disable/enable."""

    options = [Option("default"), Option("best"), Option("browse")]
    # Effort belongs to a chosen model, so the row appears only after a pin.
    if role in state.assignments and role not in state.disabled_roles:
        options.append(Option("effort"))
    # A stale disabled state is still offered an enable row, so the user can
    # always undo it even if the role is no longer disableable.
    if role in DISABLEABLE_ROLES or role in state.disabled_roles:
        options.append(
            Option("enable" if role in state.disabled_roles else "disable")
        )
    return options


def cursor_for(state: PickerState, role: str) -> int:
    """The row that shows the role's current state, so the cursor starts there."""

    kinds = [option.kind for option in options_for(state, role)]
    if role in state.disabled_roles:
        return kinds.index("enable")
    if role in state.auto_roles:
        return kinds.index("best")
    if role not in state.assignments:
        return kinds.index("default")
    return kinds.index("browse")


def browse_rows(state: PickerState) -> list[BrowserRow]:
    """The filtered browser rows, with a typed-id fallback when nothing matches."""

    models = list(state.models)
    role = state.browse_role or state.role
    pin = state.assignments.get(role)
    if pin is not None:
        keyed = pin.provider_name in state.available
        existing = next((row for row in models if same_model(row.choice, pin)), None)
        if existing is None:
            # A typed id is pinned after ``models`` was built. Keep the current
            # pin visible until the picker is reopened.
            note = "pinned · custom id" if keyed else f"{pin.provider_name} · no key"
            models.append(
                ModelRow(choice=pin, tier=_tier_for(pin), available=keyed, note=note)
            )
        elif not keyed:
            # The default/configured row for the same id can hide that this
            # pin's provider lost its key.
            models = [row for row in models if row is not existing]
            models.append(
                ModelRow(
                    choice=pin,
                    tier=_tier_for(pin),
                    available=False,
                    note=f"{pin.provider_name} · no key",
                )
            )

    text = state.browse_filter.strip()
    lowered = text.lower()
    rows = [
        BrowserRow(model=row)
        for row in models
        if not lowered or lowered in row.choice.model_id.lower()
    ]
    exact = any(
        row.model is not None and row.model.choice.model_id.lower() == lowered
        for row in rows
    )
    if text and not exact:
        rows.append(BrowserRow(use_text=text))
    return rows


def reduce_key(state: PickerState, key: str) -> PickerState:
    """Apply one key name and return the new state. The input state is not changed.

    Keys: up, down, left, right, enter, esc, q, backspace, interrupt, and any
    single printable character (used as filter text in the model browser).
    """

    new = replace(
        state,
        assignments=dict(state.assignments),
        disabled_roles=set(state.disabled_roles),
        auto_roles=set(state.auto_roles),
    )
    if key == "interrupt":
        new.done = True
    elif new.effort_role is not None:
        _reduce_effort(new, key)
    elif new.browse_role is not None:
        _reduce_browse(new, key)
    elif new.focus == "agents":
        _reduce_agents(new, key)
    else:
        _reduce_models(new, key)
    return new


def _reduce_agents(state: PickerState, key: str) -> None:
    if key in _NAVIGATION:
        state.agent_index = (state.agent_index + _NAVIGATION[key]) % len(state.roles)
        state.model_index = cursor_for(state, state.role)
    elif key in ("enter", "right"):
        state.focus = "models"
        state.model_index = cursor_for(state, state.role)
    elif key in ("esc", "left") or key.lower() == "q":
        state.done = True


def _reduce_models(state: PickerState, key: str) -> None:
    options = options_for(state, state.role)
    if key in _NAVIGATION:
        state.model_index = (state.model_index + _NAVIGATION[key]) % len(options)
    elif key == "enter":
        _choose(state, options[state.model_index])
    elif key in ("esc", "left") or key.lower() == "q":
        state.focus = "agents"


def _open_effort(
    state: PickerState, role: str, *, announce_unavailable: bool = True
) -> bool:
    """Open the effort menu for a pinned model. False leaves a message."""

    choice = state.assignments.get(role)
    if choice is None:
        state.message = f"Choose a model for {role} first."
        return False
    levels = effort_levels(choice.model_id, choice.provider_name)
    if not levels:
        if announce_unavailable:
            state.message = "Effort selection is not available for this model."
        return False
    state.effort_role = role
    state.effort_index = (
        levels.index(choice.effort) + 1 if choice.effort in levels else 0
    )
    state.focus = "effort"
    state.message = ""
    return True


def _reduce_effort(state: PickerState, key: str) -> None:
    """Choose the effort for the model that was just pinned."""

    role = state.effort_role or state.role
    current_choice = state.assignments.get(role)
    choices = (
        effort_choices(current_choice.model_id, current_choice.provider_name)
        if current_choice is not None
        else (("", "Model default"),)
    )
    state.effort_index = min(state.effort_index, len(choices) - 1)
    if key in _NAVIGATION:
        state.effort_index = (state.effort_index + _NAVIGATION[key]) % len(choices)
    elif key == "enter":
        level = choices[state.effort_index][0]
        current = state.assignments.get(role)
        if current is not None:
            state.assignments[role] = replace(current, effort=level)
        state.effort_role = None
        state.focus = "agents"
        if current is not None:
            state.message = (
                f"{role} uses {current.model_id} with {effort_label(level)} effort."
            )
    elif key in ("esc", "left"):
        # The model pick already stopped here, so keep whatever it carried
        # (the model default, or the effort of a re-picked model).
        current = state.assignments.get(role)
        state.effort_role = None
        state.focus = "agents"
        state.message = (
            f"Kept {effort_label(current.effort)} effort for {role}."
            if current is not None
            else "Kept the model-default effort."
        )


def _reduce_browse(state: PickerState, key: str) -> None:
    rows = browse_rows(state)
    if key in _NAVIGATION:
        if rows:
            state.browse_index = (state.browse_index + _NAVIGATION[key]) % len(rows)
    elif key == "enter":
        if not rows:
            return
        row = rows[min(state.browse_index, len(rows) - 1)]
        if row.use_text:
            _pick_custom(state, row.use_text)
        elif row.model is not None:
            _pick_model(state, row.model.choice)
    elif key in ("esc", "left"):
        state.browse_role = None
        state.browse_filter = ""
        state.browse_index = 0
        state.focus = "agents"
    elif key == "backspace":
        state.browse_filter = state.browse_filter[:-1]
        state.browse_index = 0
    elif len(key) == 1 and key.isprintable():
        state.browse_filter += key
        state.browse_index = 0


def _choose(state: PickerState, option: Option) -> None:
    role = state.role
    state.focus = "agents"
    if option.kind == "default":
        state.assignments.pop(role, None)
        state.auto_roles.discard(role)
        state.disabled_roles.discard(role)
        state.message = f"{role} uses the default model ({state.default_model})."
    elif option.kind == "best":
        state.assignments.pop(role, None)
        state.auto_roles.add(role)
        state.disabled_roles.discard(role)
        state.message = f"{role} will use the best available model at run time."
    elif option.kind == "browse":
        state.browse_role = role
        state.browse_index = 0
        state.browse_filter = ""
        state.focus = "models"
        state.message = ""
    elif option.kind == "effort":
        _open_effort(state, role)
    elif option.kind == "disable":
        if role not in DISABLEABLE_ROLES:
            state.message = f"{role} cannot be disabled for swarm tasks."
            return
        state.disabled_roles.add(role)
        state.auto_roles.discard(role)
        state.message = f"{role} is disabled for swarm tasks."
    else:
        state.disabled_roles.discard(role)
        state.message = f"{role} is enabled for swarm tasks."


def _pick_model(state: PickerState, choice: ModelChoice) -> None:
    role = state.browse_role or state.role
    # Re-picking the same model keeps a still-valid effort; a different model
    # (or a stale level) starts from the model default instead of inheriting
    # an incompatible level.
    previous = state.assignments.get(role)
    effort = (
        previous.effort
        if same_model(previous, choice)
        and supports_effort_level(
            choice.model_id, choice.provider_name, previous.effort
        )
        else ""
    )
    state.assignments[role] = replace(choice, effort=effort)
    state.auto_roles.discard(role)
    state.disabled_roles.discard(role)
    state.browse_role = None
    state.browse_filter = ""
    state.browse_index = 0
    state.focus = "agents"
    state.message = f"{role} uses {choice.model_id}."
    # A model that accepts effort opens the effort step now. One that does not
    # keeps the plain message; its effort row reads "not available" and opens
    # the explicit explanation if the user asks for it.
    _open_effort(state, role, announce_unavailable=False)


def _pick_custom(state: PickerState, text: str) -> None:
    role = state.browse_role or state.role
    error = custom_model_error(text)
    state.browse_role = None
    state.browse_filter = ""
    state.browse_index = 0
    state.focus = "agents"
    if error:
        state.message = f"{role} was not changed: {error}."
        return
    choice = _custom_choice(text, state.available, state.default_provider)
    previous = state.assignments.get(role)
    effort = (
        previous.effort
        if same_model(previous, choice)
        and supports_effort_level(
            choice.model_id, choice.provider_name, previous.effort
        )
        else ""
    )
    state.assignments[role] = replace(choice, effort=effort)
    state.auto_roles.discard(role)
    state.disabled_roles.discard(role)
    state.message = f"{role} uses {choice.model_id}."
    _open_effort(state, role, announce_unavailable=False)


def apply_custom_model(state: PickerState, text: str, settings: Settings) -> PickerState:
    """Store a typed model id for the role that opened the browser."""

    new = replace(
        state,
        assignments=dict(state.assignments),
        disabled_roles=set(state.disabled_roles),
        auto_roles=set(state.auto_roles),
        default_provider=settings.default_provider,
    )
    _pick_custom(new, text)
    return new

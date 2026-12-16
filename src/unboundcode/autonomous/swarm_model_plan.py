"""Resolve the models for roles set to Best before a swarm run starts.

Planner and researcher get one deterministic Tier 1 model. Every other Best
role is assigned by the planner model in one strict-JSON call, with a
deterministic fallback. Explicit picks are never changed.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from unboundcode.autonomous.swarm_models import ModelChoice, build_provider
from unboundcode.config import Settings
from unboundcode.model_tiers import (
    ROLE_NEEDS,
    TierCatalog,
    TierEntry,
    TierRoute,
    affordable_entries,
    available_providers,
    eligible_entries,
    free_tier_providers,
    get_catalog,
    provider_available,
    tier_for_choice,
)
from unboundcode.providers import Provider
from unboundcode.providers.llm import Message
from unboundcode.reasoning import (
    effort_levels,
    normalize_effort,
    supports_effort_level,
)

PLANNER_RESEARCHER: tuple[str, ...] = ("planner", "researcher")
WORKER_AUTO_ROLES: tuple[str, ...] = (
    "coder",
    "tester",
    "reviewer",
    "debugger",
    "documenter",
    "devops",
    "merger",
)
_MAX_SELECTOR_ENTRIES = 40
_SELECTOR_TIMEOUT = 45.0
_MAX_RESPONSE_CHARS = 20_000

MODEL_ASSIGNMENT_PROMPT = """You are assigning models to roles in a multi-agent coding swarm.

Assign exactly one eligible catalog id to each role listed in "roles to assign",
plus one effort level when the chosen model lists effort levels.
- Match the role's needs first: coder/tester/debugger/devops/merger need coding and
  tool use; reviewer needs reasoning and long context; documenter needs cheap long
  context.
- Prefer the most capable (lowest-numbered) tier that meets the need. Use a cheaper,
  higher-numbered tier only when the task is routine and the role is not critical.
- "efforts" lists the exact reasoning levels that model accepts. Ladders differ:
  some models stop at high, others add xhigh or max, and some start at minimal.
  For a priced model, pick the lowest level that fits the work. For a free
  model ($0 input and output), effort costs nothing extra, so pick its
  second-highest level. Use "none" when the list is empty.
- Use only ids from the eligible list. Never invent a model, never use an unranked
  model, and never assign a role listed as pinned.
- If two models are close, choose the cheaper one.
- Return ONLY a JSON object mapping role name to
  {"model": "<catalog id>", "effort": "<level from that model's efforts|none>"}.
  No prose, no fences."""


@dataclass(frozen=True)
class PlannedModel:
    """One row of the model plan shown before planning starts.

    The effort travels inside ``choice``, so every consumer reads one object.
    """

    role: str
    choice: ModelChoice
    tier: int | None
    source: str  # pinned | tier-1 | planner | fallback
    note: str = ""


@dataclass
class ModelPlan:
    """The assignments to run with, plus the audit rows and notes."""

    assignments: dict[str, ModelChoice] = field(default_factory=dict)
    planned: list[PlannedModel] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    used_selector: bool = False
    # True when any Best worker fell back to the deterministic pick. The
    # orchestrator surfaces this in the recorded swarm report, not only on
    # the console, so a degraded run is visible in the transcript.
    degraded: bool = False


def best_for_role(
    role: str, eligible: list[tuple[TierEntry, TierRoute]]
) -> TierEntry:
    """The deterministic fallback: match the role, then take the best tier."""

    need = set(ROLE_NEEDS.get(role, ()))
    return min(
        eligible,
        key=lambda item: (
            0 if need <= set(item[0].tags) else 1,
            item[0].tier if item[0].tier is not None else 99,
            item[0].rank,
            item[0].input_usd_per_mtok,
            item[0].id,
        ),
    )[0]


def pick_tier1(
    eligible: list[tuple[TierEntry, TierRoute]],
) -> tuple[TierEntry, TierRoute]:
    """The deterministic planner/researcher model.

    Prefer a Tier 1 entry that matches their reasoning and long-context needs.
    When no Tier 1 model has a key, take the best entry at the lowest tier.
    """

    need = set(ROLE_NEEDS["planner"])
    tier1 = [item for item in eligible if item[0].tier == 1]
    pool = tier1 or eligible
    return min(
        pool,
        key=lambda item: (
            item[0].tier if item[0].tier is not None else 99,
            0 if need <= set(item[0].tags) else 1,
            item[0].rank,
            item[0].input_usd_per_mtok,
            item[0].id,
        ),
    )


def selector_entries(
    eligible: list[tuple[TierEntry, TierRoute]],
) -> list[tuple[TierEntry, TierRoute]]:
    """Cap the selector input: every Tier 1-2 entry, then the best Tier 3-4."""

    high = [item for item in eligible if item[0].tier in (1, 2)]
    low = [item for item in eligible if item[0].tier not in (1, 2)]
    return (high + low)[:_MAX_SELECTOR_ENTRIES]


def _tier_for_choice(catalog: TierCatalog, choice: ModelChoice) -> int | None:
    return tier_for_choice(catalog, choice.provider_name, choice.model_id)


def _selector_request(
    task_description: str,
    roles: list[str],
    pinned: dict[str, ModelChoice],
    eligible: list[tuple[TierEntry, TierRoute]],
) -> str:
    models = [
        {
            "id": entry.id,
            "tier": entry.tier,
            "tags": list(entry.tags),
            "open_weights": entry.open_weights,
            "context": entry.context,
            "input_usd_per_mtok": round(entry.input_usd_per_mtok, 6),
            "output_usd_per_mtok": round(entry.output_usd_per_mtok, 6),
            "provider": route.provider,
            "efforts": list(effort_levels(route.model_id, route.provider)),
        }
        for entry, route in eligible
    ]
    pinned_text = ", ".join(
        f"{role}={choice.model_id}" for role, choice in sorted(pinned.items())
    ) or "none"
    return (
        f"Task: {task_description[:2_000]}\n\n"
        f"Pinned (do not change): {pinned_text}\n"
        f"Roles to assign: {', '.join(roles)}\n"
        f"Role needs: {json.dumps({role: list(ROLE_NEEDS.get(role, ())) for role in roles})}\n"
        f"Eligible models: {json.dumps(models, separators=(',', ':'))}\n\n"
        "Respond with ONLY the JSON object."
    )


async def _ask_selector(
    provider: Any,
    task_description: str,
    roles: list[str],
    pinned: dict[str, ModelChoice],
    eligible: list[tuple[TierEntry, TierRoute]],
) -> str:
    # No output cap: reasoning models spend the budget thinking and return
    # empty content under a small cap (observed live at 800 and 4096).
    from unboundcode.redaction import redact_messages_for_model

    messages = redact_messages_for_model(
        [
            Message(role="system", content=MODEL_ASSIGNMENT_PROMPT),
            Message(
                role="user",
                content=_selector_request(task_description, roles, pinned, eligible),
            ),
        ]
    )
    response = await asyncio.wait_for(
        provider.chat(messages, temperature=0.0),
        timeout=_SELECTOR_TIMEOUT,
    )
    return (getattr(response, "content", "") or "")[:_MAX_RESPONSE_CHARS]


def _parse_assignments(text: str, roles: list[str]) -> dict[str, tuple[str, str]]:
    """Parse role -> (model id, effort). Older string-only replies still work."""

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    parsed: dict[str, tuple[str, str]] = {}
    for role, value in data.items():
        if role not in roles:
            continue
        if isinstance(value, str):
            parsed[str(role)] = (value, "")
            continue
        if isinstance(value, dict):
            model_id = value.get("model")
            if not isinstance(model_id, str):
                continue
            raw_effort = (
                str(value.get("effort")).strip()
                if value.get("effort") is not None
                else ""
            )
            normalized = normalize_effort(raw_effort)
            # Keep an unknown value so the planner can report why it was
            # dropped; aliases like none/default still become model default.
            parsed[str(role)] = (
                model_id,
                normalized if normalized is not None else raw_effort.lower(),
            )
    return parsed


def _free_model_effort(model_id: str, provider: str, current: str) -> str:
    """Second-highest accepted effort for a $0 model, else ``current``.

    Effort on a free model costs nothing extra, so unconfigured Best roles
    run near-max. A single-level ladder uses that level; no levels keeps
    the model default.
    """

    levels = effort_levels(model_id, provider)
    if len(levels) >= 2:
        return levels[-2]
    if levels:
        return levels[-1]
    return current


def _entry_is_free(entry: TierEntry) -> bool:
    return entry.input_usd_per_mtok == 0 and entry.output_usd_per_mtok == 0


def _plan_from_choices(
    plan: ModelPlan,
    choices: dict[str, tuple[str, str]],
    eligible: list[tuple[TierEntry, TierRoute]],
    fallback_roles: set[str],
) -> None:
    by_id = {entry.id: (entry, route) for entry, route in eligible}
    for role, (model_id, effort) in choices.items():
        match = by_id.get(model_id)
        source = "fallback" if role in fallback_roles else "planner"
        if match is None:
            plan.notes.append(
                f"selector returned unknown id {model_id!r} for {role}; used fallback"
            )
            entry = best_for_role(role, eligible)
            match = (entry, _route_for(entry, eligible))
            source = "fallback"
            effort = ""
        entry, route = match
        if effort and not supports_effort_level(
            route.model_id, route.provider, effort
        ):
            available = effort_levels(route.model_id, route.provider)
            shown = ", ".join(available) if available else "none"
            plan.notes.append(
                f"{entry.id} does not accept effort {effort!r}; "
                f"available: {shown}; used its model default for {role}"
            )
            effort = ""
        # Effort policy for Best roles the user did not configure: a free
        # model costs nothing extra per token, so run it at the second-highest
        # level it accepts (near-max quality without the extreme tail). Paid
        # models keep the planner's task-based pick above.
        if _entry_is_free(entry):
            effort = _free_model_effort(route.model_id, route.provider, effort)
        plan.assignments[role] = ModelChoice(route.model_id, route.provider, effort)
        plan.planned.append(PlannedModel(role, plan.assignments[role], entry.tier, source))


def _route_for(entry: TierEntry, eligible: list[tuple[TierEntry, TierRoute]]) -> TierRoute:
    for candidate, route in eligible:
        if candidate.id == entry.id:
            return route
    return eligible[0][1]


async def resolve_model_plan(
    *,
    task_description: str,
    auto_roles: Iterable[str],
    pinned: dict[str, ModelChoice],
    disabled: Iterable[str],
    settings: Settings,
    catalog: TierCatalog | None = None,
    provider_factory: Callable[[], Any] | None = None,
) -> ModelPlan:
    """Resolve every Best role. Explicit picks pass through untouched."""

    catalog = catalog or get_catalog()
    available = available_providers(settings)
    disabled_set = set(disabled)
    active_pins = {
        role: choice for role, choice in pinned.items() if role not in disabled_set
    }
    # Assignments mean "roles that will run with these models", so a disabled
    # role's pin stays out even though the pin itself is untouched upstream.
    plan = ModelPlan(
        assignments={
            role: choice for role, choice in pinned.items() if role not in disabled_set
        }
    )
    for role, choice in pinned.items():
        if role in disabled_set:
            continue
        # Pinned choices can come from an older config or another caller.
        # Normalize aliases such as none/default before validating the level.
        normalized_effort = normalize_effort(choice.effort) if choice.effort else ""
        if (
            choice.effort
            and normalized_effort is not None
            and normalized_effort != choice.effort
        ):
            choice = ModelChoice(
                choice.model_id,
                choice.provider_name,
                normalized_effort or "",
            )
            plan.assignments[role] = choice
        note_parts: list[str] = []
        # Check the provider itself, not only the catalog allowlist: a pin may
        # point at a custom provider that is perfectly configured.
        if not provider_available(settings, choice.provider_name):
            note_parts.append(f"{choice.provider_name} · no key")
            plan.notes.append(
                f"pinned {role} model {choice.model_id} has no available key "
                f"for {choice.provider_name}"
            )
        if choice.effort and not supports_effort_level(
            choice.model_id, choice.provider_name, choice.effort
        ):
            levels = effort_levels(choice.model_id, choice.provider_name)
            shown = ", ".join(levels) if levels else "none"
            plan.notes.append(
                f"pinned {role} effort {choice.effort!r} is not available for "
                f"{choice.model_id} (available: {shown}); used model default"
            )
            choice = ModelChoice(choice.model_id, choice.provider_name)
            plan.assignments[role] = choice
            note_parts.append("effort unavailable")
        plan.planned.append(
            PlannedModel(
                role,
                choice,
                _tier_for_choice(catalog, choice),
                "pinned",
                "; ".join(note_parts),
            )
        )

    roles = sorted(
        {
            role
            for role in auto_roles
            if role in ROLE_NEEDS
            and role not in disabled_set
            and role not in pinned
        }
    )
    if not roles:
        return plan

    eligible = eligible_entries(catalog, available)
    if not eligible:
        plan.notes.append("NO_CATALOG_MODELS: no ranked model has an available key")
        return plan

    # A free-tier key (e.g. OpenRouter) cannot pay for priced models at swarm
    # request sizes: the provider rejects them on its affordability
    # pre-flight. Restrict Best resolution to models the key can actually
    # call, and say so in the plan notes.
    free_tier = free_tier_providers(settings)
    if free_tier:
        restricted = affordable_entries(eligible, free_tier)
        if len(restricted) < len(eligible):
            plan.notes.append(
                "free-tier key: Best roles restricted to free models "
                f"({len(restricted)} of {len(eligible)} eligible)"
            )
            eligible = restricted

    pr_roles = [role for role in roles if role in PLANNER_RESEARCHER]
    if pr_roles:
        entry, route = pick_tier1(eligible)
        # Same free-model effort policy as the workers: unconfigured Best
        # planner/researcher on a $0 model runs at its second-highest effort.
        pr_effort = (
            _free_model_effort(route.model_id, route.provider, "")
            if _entry_is_free(entry)
            else ""
        )
        choice = ModelChoice(route.model_id, route.provider, pr_effort)
        if entry.tier != 1:
            plan.notes.append(
                f"no tier 1 model available; used {entry.id} (T{entry.tier})"
            )
        source = "tier-1" if entry.tier == 1 else "fallback"
        for role in PLANNER_RESEARCHER:
            if role in pinned or role in disabled_set:
                continue
            # Either role on Best gives both the same Tier 1 model; a pin on
            # the other role still wins.
            plan.assignments[role] = choice
            plan.planned.append(PlannedModel(role, choice, entry.tier, source))

    workers = [role for role in roles if role in WORKER_AUTO_ROLES]
    if not workers:
        return plan

    planner_choice = plan.assignments.get("planner")
    plan.used_selector = True
    selected = selector_entries(eligible)
    fallback_roles: set[str] = set()
    # One retry: a transient provider hiccup (rate limit, dropped stream,
    # unparseable reply) must not downgrade every Best worker for the run.
    # The retry reuses the same provider and prompt; only a second failure
    # falls back, and that is recorded as degraded for the swarm report.
    text = ""
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            if provider_factory is not None:
                provider = provider_factory()
            elif planner_choice is not None:
                provider = build_provider(planner_choice)
            else:
                provider = Provider()
            text = await _ask_selector(
                provider, task_description, workers, active_pins, selected
            )
            if _parse_assignments(text, workers):
                break
            text = ""
        except Exception as error:  # noqa: BLE001 - selection must not fail the run
            last_error = error
            text = ""
    if not text:
        if last_error is not None:
            plan.notes.append(
                f"selector failed ({type(last_error).__name__}) after retry; "
                "used deterministic fallback"
            )
        else:
            plan.notes.append(
                "selector returned no usable assignments after retry; "
                "used deterministic fallback"
            )
        fallback_roles.update(workers)
    choices = _parse_assignments(text, workers)
    for role in workers:
        if role in choices:
            continue
        choices[role] = (best_for_role(role, eligible).id, "")
        fallback_roles.add(role)
        plan.notes.append(f"selector returned no model for {role}; used fallback")
    if fallback_roles:
        plan.degraded = True
        plan.notes.append(
            "MODEL_SELECTION_DEGRADED: "
            + ", ".join(sorted(fallback_roles))
            + " used deterministic fallback"
        )
    _plan_from_choices(plan, choices, eligible, fallback_roles)
    return plan

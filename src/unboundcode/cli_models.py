"""`unboundcode models` - inspect quality tiers and resolved role models."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

import typer
from rich.console import Console
from rich.table import Table

from unboundcode.config import get_settings
from unboundcode.model_tiers import (
    ROLE_NEEDS,
    available_providers,
    choose_route,
    eligible_entries,
    get_catalog,
)

models_app = typer.Typer(help="Inspect model quality tiers and availability")

console = Console()


@models_app.command("list")
def models_list(
    tier: int = typer.Option(None, "--tier", "-t", help="Only this quality tier"),
    available_only: bool = typer.Option(
        False, "--available", "-a", help="Only models with an available key"
    ),
    unmapped: bool = typer.Option(
        False, "--unmapped", "-u", help="Only models with no family rule"
    ),
) -> None:
    """Print the catalog: tier, id, provider route, context, and price."""

    catalog = get_catalog()
    keys = available_providers(get_settings())

    table = Table(title="Model catalog")
    table.add_column("Tier", style="cyan")
    table.add_column("Model")
    table.add_column("Provider", style="dim")
    table.add_column("Context", justify="right")
    table.add_column("Input $/Mtok", justify="right")
    table.add_column("Key", style="dim")
    count = 0
    for entry in catalog.entries:
        if unmapped and entry.tier is not None:
            continue
        if tier is not None and entry.tier != tier:
            continue
        route = choose_route(entry, keys)
        if available_only and route is None:
            continue
        shown = route or (entry.routes[0] if entry.routes else None)
        table.add_row(
            f"T{entry.tier}" if entry.tier is not None else "--",
            entry.id,
            shown.provider if shown is not None else "-",
            f"{entry.context // 1000}k" if entry.context else "-",
            f"${entry.input_usd_per_mtok:.2f}" if entry.input_usd_per_mtok else "free",
            "yes" if route is not None else "-",
        )
        count += 1
    console.print(table)
    try:
        litellm_version = version("litellm")
    except PackageNotFoundError:
        litellm_version = "unknown"
    console.print(
        f"[dim]{count} models; {len(catalog.ranked)} ranked, "
        f"{len(catalog.entries) - len(catalog.ranked)} unmapped; "
        f"LiteLLM {litellm_version} model_cost[/dim]"
    )


@models_app.command("explain")
def models_explain(role: str = typer.Argument(..., help="Swarm role to explain")) -> None:
    """Print the deterministic model and the candidates considered for a role."""

    from unboundcode.autonomous.swarm_model_plan import best_for_role, pick_tier1

    if role not in ROLE_NEEDS:
        console.print(f"[red]Unknown role: {role}[/red]")
        available = ", ".join(ROLE_NEEDS)
        console.print(f"[dim]Roles: {available}[/dim]")
        raise typer.Exit(1)

    settings = get_settings()
    keys = available_providers(settings)
    eligible = eligible_entries(get_catalog(), keys)
    if not eligible:
        console.print(
            "[yellow]No ranked model has an available key. "
            "Set a provider key and try again.[/yellow]"
        )
        raise typer.Exit(1)

    if role in ("planner", "researcher"):
        entry, route = pick_tier1(eligible)
        source = "tier-1" if entry.tier == 1 else "fallback (no Tier 1 key)"
    else:
        entry = best_for_role(role, eligible)
        route = next(item[1] for item in eligible if item[0].id == entry.id)
        source = "deterministic fallback (the planner model decides at run time)"

    table = Table(title=f"Best model for {role}")
    table.add_column("Model")
    table.add_column("Tier", style="cyan")
    table.add_column("Provider", style="dim")
    table.add_column("Why", style="dim")
    table.add_row(
        entry.id,
        f"T{entry.tier}" if entry.tier is not None else "--",
        route.provider,
        source,
    )
    console.print(table)
    console.print(
        f"[dim]Needs: {', '.join(ROLE_NEEDS[role])}; "
        f"keys: {', '.join(sorted(keys)) or 'none'}; "
        f"eligible: {len(eligible)}[/dim]"
    )

    need = set(ROLE_NEEDS.get(role, ()))
    candidates = sorted(
        eligible,
        key=lambda item: (
            0 if need <= set(item[0].tags) else 1,
            item[0].tier if item[0].tier is not None else 99,
            item[0].rank,
            item[0].input_usd_per_mtok,
            item[0].id,
        ),
    )
    candidates_table = Table(title="Candidates considered")
    candidates_table.add_column("Tier", style="cyan")
    candidates_table.add_column("Model")
    candidates_table.add_column("Provider", style="dim")
    for candidate, candidate_route in candidates[:20]:
        candidates_table.add_row(
            f"T{candidate.tier}" if candidate.tier is not None else "--",
            candidate.id,
            candidate_route.provider,
        )
    console.print(candidates_table)
    if len(candidates) > 20:
        console.print(
            f"[dim]showing 20 of {len(candidates)} eligible models[/dim]"
        )

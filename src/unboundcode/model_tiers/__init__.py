"""Quality tiers and availability for swarm model selection."""

from unboundcode.model_tiers.availability import (
    affordable_entries,
    available_providers,
    choose_route,
    credential_for,
    default_choice,
    eligible_entries,
    free_tier_providers,
    provider_available,
    reset_free_tier_cache,
)
from unboundcode.model_tiers.catalog import (
    TierCatalog,
    TierEntry,
    TierRoute,
    build_catalog,
    canonical_id,
    get_catalog,
    reset_catalog_cache,
    tier_for_choice,
)
from unboundcode.model_tiers.families import (
    FAMILIES,
    OVERRIDES,
    ROLE_NEEDS,
    FamilyRule,
    assign_tier,
)

__all__ = [
    "FAMILIES",
    "OVERRIDES",
    "ROLE_NEEDS",
    "FamilyRule",
    "TierCatalog",
    "TierEntry",
    "TierRoute",
    "affordable_entries",
    "assign_tier",
    "available_providers",
    "build_catalog",
    "canonical_id",
    "choose_route",
    "credential_for",
    "default_choice",
    "eligible_entries",
    "free_tier_providers",
    "get_catalog",
    "provider_available",
    "reset_catalog_cache",
    "reset_free_tier_cache",
    "tier_for_choice",
]

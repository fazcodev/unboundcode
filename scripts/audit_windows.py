"""Audit context-window values across providers.

Compaction fires at a share of the model window, so a window that is too
small compacts early. This prints every place where the value this app would
use disagrees with a second source:

1. LiteLLM's installed table for a native provider vs the live OpenRouter
   catalog entry for the same model (the catalog tracks vendor releases).
2. The router's hand-written ``ModelSpec.max_context`` vs LiteLLM.
3. The free/local list vs LiteLLM.

Run: ``python scripts/audit_windows.py``
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unboundcode.model_tiers.catalog import canonical_id  # noqa: E402

PROVIDERS = (
    "openai",
    "anthropic",
    "gemini",
    "deepseek",
    "xai",
    "groq",
    "mistral",
    "together_ai",
    "fireworks_ai",
    "perplexity",
    "cerebras",
    "ollama",
    "openrouter",
)


def fetch_openrouter() -> dict[str, tuple[str, int]]:
    """Return canonical model -> (openrouter id, context_length)."""

    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/models",
        headers={"User-Agent": "unboundcode-audit"},
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = json.load(response)
    table: dict[str, tuple[str, int]] = {}
    for entry in payload.get("data", []):
        model_id = str(entry.get("id") or "").split(":", 1)[0]
        try:
            length = int(entry.get("context_length") or 0)
        except (TypeError, ValueError):
            length = 0
        if not model_id or length <= 0:
            continue
        tail = model_id.split("/", 1)[1] if "/" in model_id else model_id
        table.setdefault(canonical_id(tail), (model_id, length))
        table.setdefault(canonical_id(model_id), (model_id, length))
    return table


def bare_litellm_id(raw_id: str, info: dict) -> str:
    """Drop the routing prefix LiteLLM keys a native model under."""

    provider = str(info.get("litellm_provider") or "")
    for prefix in (
        f"{provider}/",
        "gemini/",
        "anthropic/",
        "deepseek/",
        "xai/",
        "groq/",
        "mistral/",
        "together_ai/",
        "fireworks_ai/",
        "perplexity/",
        "cerebras/",
        "ollama/",
        "openai/",
    ):
        if raw_id.startswith(prefix):
            return raw_id[len(prefix) :]
    return raw_id


def main() -> int:
    from litellm import model_cost

    try:
        openrouter = fetch_openrouter()
    except Exception as error:  # noqa: BLE001 - audit still runs offline
        print(f"! OpenRouter catalog unavailable: {error}")
        openrouter = {}
    print(f"OpenRouter catalog: {len(openrouter)} canonical ids")

    rows: list[tuple[str, str, int, str, int]] = []
    per_provider: dict[str, list[tuple[str, int]]] = {}
    for raw_id, info in model_cost.items():
        info = info or {}
        if info.get("mode") != "chat":
            continue
        provider = str(info.get("litellm_provider") or "")
        if provider not in PROVIDERS:
            continue
        try:
            window = int(info.get("max_input_tokens") or 0)
        except (TypeError, ValueError):
            continue
        if window <= 0:
            continue
        bare = bare_litellm_id(raw_id, info)
        per_provider.setdefault(provider, []).append((raw_id, window))
        match = openrouter.get(canonical_id(bare))
        if not match:
            continue
        or_id, or_window = match
        if or_window != window:
            rows.append((provider, raw_id, window, or_id, or_window))

    print("\n== Under-reported vs OpenRouter (native providers) ==")
    under = [row for row in rows if row[4] > row[2]]
    over = [row for row in rows if row[4] < row[2]]
    for provider, raw_id, window, or_id, or_window in sorted(
        under, key=lambda row: (row[0], row[2] / row[4])
    ):
        print(
            f"{provider:13} {raw_id:58} {window:>9,}  <-  "
            f"{or_id:44} {or_window:>9,}"
        )
    print("\n== Over-reported vs OpenRouter (may overflow) ==")
    for provider, raw_id, window, or_id, or_window in sorted(over):
        print(
            f"{provider:13} {raw_id:58} {window:>9,}  ->  "
            f"{or_id:44} {or_window:>9,}"
        )
    for provider in PROVIDERS:
        entries = per_provider.get(provider, [])
        print(f"\n{provider:13} {len(entries)} chat entries with a window")

    print("\n== What the app resolves ==")
    from unboundcode.context_engine.budget import resolve_window

    samples = (
        ("gpt-5.1-2025-11-13", "openai"),
        ("claude-sonnet-4-20250514", "anthropic"),
        ("gemini-2.5-pro", "gemini"),
        ("deepseek-chat", "deepseek"),
        ("grok-4.20", "xai"),
        ("codestral-2508", "mistral"),
        ("qwen/qwen3.8-27b", "groq"),
        ("llama3.1", "ollama"),
        ("meta/muse-ember-1.1:free", "openrouter"),
    )
    for model, provider in samples:
        window, source = resolve_window(model, provider=provider)
        print(f"{provider:11} {model:32} {window:>9,}  {source}")

    print("\n== Router specs vs LiteLLM ==")
    from unboundcode.routing.router import DEFAULT_MODEL_TIERS, FREE_MODELS

    specs = [spec for tier in DEFAULT_MODEL_TIERS.values() for spec in tier]
    specs.extend(FREE_MODELS)
    for spec in specs:
        found = None
        for raw_id, info in model_cost.items():
            info = info or {}
            if canonical_id(raw_id) == canonical_id(spec.model_id):
                found = int(info.get("max_input_tokens") or 0)
                break
        print(
            f"{spec.model_id:44} router {spec.max_context:>9,}  "
            f"litellm {found if found else '-':>9}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Curated quality tiers for model families.

Tiers are editorial, not derived from price or context: Tier 1 is frontier
reasoning and hard coding, Tier 4 is small, local, or free. LiteLLM supplies
the concrete model ids; this table supplies the judgment. A new point release
inside a listed family inherits that family's tier with no code change.

Rules are ordered and first match wins, so a size-specific or variant rule
must sit above the broad family rule it would otherwise be shadowed by.
"""

from __future__ import annotations

from dataclasses import dataclass

REASONING = "reasoning"
CODING = "coding"
TOOLS = "tools"
LONG_CONTEXT = "long_context"
FAST = "fast"

_FULL = (REASONING, CODING, TOOLS, LONG_CONTEXT)
_CODING = (CODING, TOOLS)
_CHEAP = (FAST, LONG_CONTEXT)


@dataclass(frozen=True)
class FamilyRule:
    """One family of models, matched by canonical id prefix."""

    name: str
    patterns: tuple[str, ...]
    tier: int
    tags: tuple[str, ...]
    rank: int
    open_weights: bool = False


# Exact canonical id -> (tier, rank, tags, open_weights). Checked before the
# family rules, so an older frontier model can sit below its successors.
OVERRIDES: dict[str, tuple[int, int, tuple[str, ...], bool]] = {
    "claude-opus-4": (2, 5, _FULL, False),
    "claude-opus-4-5": (2, 5, _FULL, False),
    "gpt-5.5-cyber": (2, 30, _FULL, False),
    "deepseek-r1": (1, 61, _FULL, True),
}

# Ordered: first match wins. Specific rules for broad families come first so a
# 1.5B distill or a nano variant cannot inherit a frontier tier.
FAMILIES: tuple[FamilyRule, ...] = (
    # ── Tier 1: frontier ────────────────────────────────────────────────
    FamilyRule("anthropic-fable", ("claude-fable-",), 1, _FULL, 10),
    FamilyRule("anthropic-mythos", ("claude-mythos-",), 1, _FULL, 20),
    FamilyRule("anthropic-opus", ("claude-opus-",), 1, _FULL, 30),
    FamilyRule(
        "openai-astra",
        ("gpt-6-astra", "gpt-6.2-astra", "gpt-6.3-astra"),
        1,
        _FULL,
        40,
    ),
    FamilyRule("google-neon", ("gemini-4-neon",), 1, _FULL, 50),
    FamilyRule(
        "google-pro-frontier",
        ("gemini-4-pro", "gemini-4.1-pro", "gemini-3.1-pro", "gemini-3.2-pro"),
        1,
        _FULL,
        51,
    ),
    # Specific DeepSeek R1 distills are workhorses, not frontier models. These
    # sit above deepseek-reasoner so the "deepseek-r1" prefix cannot lift them.
    FamilyRule(
        "deepseek-r1-small",
        (
            "deepseek-r1-distill-qwen-1.5b",
            "deepseek-r1-distill-qwen-7b",
            "deepseek-r1-distill-llama-8b",
            "deepseek-r1-0528-distill-qwen3-8b",
        ),
        4,
        _CHEAP,
        531,
        open_weights=True,
    ),
    FamilyRule(
        "deepseek-r1-mid",
        (
            "deepseek-r1-distill-qwen-14b",
            "deepseek-r1-distill-qwen-32b",
            "deepseek-r1-distill-llama-70b",
        ),
        3,
        _CODING,
        431,
        open_weights=True,
    ),
    FamilyRule(
        "deepseek-pro",
        ("deepseek-v4-pro", "deepseek-v4.1-pro", "deepseek-v4-1-pro"),
        1,
        _FULL,
        60,
        open_weights=True,
    ),
    FamilyRule(
        "deepseek-reasoner",
        ("deepseek-reasoner",),
        1,
        _FULL,
        61,
        open_weights=True,
    ),
    FamilyRule("xai-frontier", ("grok-4.5", "grok-4.6", "grok-4.7"), 1, _FULL, 70),
    FamilyRule(
        "xai-reasoning",
        (
            "grok-4.20-reasoning",
            "grok-4.20-0309-reasoning",
            "grok-4.20-beta-reasoning",
            "grok-4.20-beta-0309-reasoning",
            "grok-4.20-beta-latest-reasoning",
            "grok-4.20-experimental-beta-reasoning",
            "grok-4.20-experimental-beta-0304-reasoning",
            "grok-4.20-experimental-beta-latest-reasoning",
        ),
        1,
        _FULL,
        71,
    ),
    FamilyRule(
        "qwen-max",
        (
            "qwen4-max",
            "qwen3.8-max",
            "qwen3.7-max",
            "qwen3.6-max",
            "qwen3.5-max",
            "qwen3-max",
            "qwen2.5-max",
            "qwen2-max",
            "qwen-max",
            "qwen3.8-2.4t",
            "qwen3.7-2.4t",
        ),
        1,
        _FULL,
        90,
        open_weights=True,
    ),
    # ── Tier 2: strong generalists ──────────────────────────────────────
    FamilyRule("anthropic-sonnet", ("claude-sonnet-",), 2, _FULL, 200),
    # Size-specific OpenAI rules precede the broad gpt-5/gpt-4 rules below.
    FamilyRule(
        "openai-gpt5-mini",
        (
            "gpt-5-mini",
            "gpt-5.1-mini",
            "gpt-5.2-mini",
            "gpt-5.4-mini",
            "gpt-5.5-mini",
            "gpt-5.6-mini",
        ),
        3,
        _CODING,
        410,
    ),
    FamilyRule("openai-gpt4-mini", ("gpt-4.1-mini", "gpt-4o-mini"), 3, _CODING, 411),
    FamilyRule(
        "openai-nano",
        (
            "gpt-5-nano",
            "gpt-5.1-nano",
            "gpt-5.2-nano",
            "gpt-5.4-nano",
            "gpt-5.5-nano",
            "gpt-5.6-nano",
            "gpt-4.1-nano",
            "gpt-4o-nano",
        ),
        4,
        _CHEAP,
        500,
    ),
    # Legacy reasoning generations. The small rules win on length tokens.
    FamilyRule("openai-o-mid", ("o3-mini", "o4-mini", "o4"), 3, _CODING, 412),
    FamilyRule("openai-o", ("o1", "o3"), 2, _FULL, 213),
    FamilyRule("openai-gpt35", ("gpt-3.5",), 4, _CHEAP, 502),
    FamilyRule("openai-chat-latest", ("chat-latest",), 2, _FULL, 214),
    FamilyRule("openai-daybreak", ("daybreak-",), 2, _FULL, 215),
    FamilyRule("openai-rosalind", ("gpt-rosalind-",), 2, _FULL, 216),
    FamilyRule("openai-audio", ("gpt-audio",), 3, _CHEAP, 413),
    FamilyRule("openai-computer-use", ("computer-use",), 3, _CODING, 414),
    FamilyRule("openai-gpt6", ("gpt-6",), 2, _FULL, 210),
    FamilyRule("openai-gpt5", ("gpt-5",), 2, _FULL, 211),
    FamilyRule("openai-gpt4", ("gpt-4.1", "gpt-4o", "gpt-4"), 2, _CODING, 212),
    FamilyRule("google-hydrogen", ("gemini-4-hydrogen",), 2, _FULL, 220),
    FamilyRule("google-argon", ("gemini-4-argon",), 2, _FULL, 221),
    FamilyRule("google-carbon", ("gemini-4-carbon",), 2, _FULL, 222),
    # Meta's own Muse Ember and Recursive's Flint reach users through
    # OpenRouter. Muse Ember sits beside Gemini Hydrogen, per the plan.
    FamilyRule("meta-ember", ("muse-ember", "meta/muse-ember"), 2, _FULL, 218),
    FamilyRule("recursive-flint", ("flint-", "recursive/flint-"), 2, _CODING, 219),
    FamilyRule("google-omni", ("gemini-omni",), 2, _FULL, 223),
    FamilyRule("google-genie", ("genie-",), 2, _FULL, 224),
    FamilyRule("google-deep-research", ("deep-research",), 2, _FULL, 225),
    FamilyRule("google-exp", ("gemini-exp",), 2, _FULL, 226),
    FamilyRule("google-learnlm", ("learnlm",), 3, _CODING, 423),
    FamilyRule("google-robotics", ("gemini-robotics",), 3, _CODING, 424),
    FamilyRule(
        "google-pro",
        ("gemini-pro", "gemini-3-pro", "gemini-2.5-pro"),
        2,
        _FULL,
        230,
    ),
    FamilyRule(
        "deepseek-v4-flash",
        ("deepseek-v4-flash", "deepseek-v4.1-flash", "deepseek-v4-1-flash"),
        2,
        _CODING,
        240,
        open_weights=True,
    ),
    # A new v4 point release still lands in Tier 2 unless a more specific rule
    # above claims it (v4-pro is Tier 1).
    FamilyRule("deepseek-v4", ("deepseek-v4",), 2, _CODING, 242, open_weights=True),
    FamilyRule("deepseek-v3", ("deepseek-v3",), 2, _CODING, 241, open_weights=True),
    FamilyRule("xai-grok4", ("grok-4", "grok-build", "grok-code"), 2, _FULL, 250),
    # Kimi is Tier 2 per the plan; K3 is newer but still a generalist here.
    FamilyRule("moonshot-k3", ("kimi-k3",), 2, _CODING, 250, open_weights=True),
    FamilyRule(
        "moonshot-k2", ("kimi-k2", "kimi-k1"), 2, _CODING, 260, open_weights=True
    ),
    # Future Kimi point releases stay in the generalist tier.
    FamilyRule("moonshot-kimi", ("kimi-",), 2, _CODING, 261, open_weights=True),
    FamilyRule("zai-glm5", ("glm-5",), 2, _CODING, 270, open_weights=True),
    FamilyRule("zai-glm4", ("glm-4",), 2, _CODING, 271, open_weights=True),
    FamilyRule(
        "qwen3-coder", ("qwen3-coder",), 2, _CODING, 280, open_weights=True
    ),
    # Qwen size rules must precede the broad qwen3-large rule.
    FamilyRule(
        "qwen3-small",
        (
            "qwen3-0.6b",
            "qwen3-1.7b",
            "qwen3-4b",
            "qwen3-8b",
            "qwen3.5-4b",
            "qwen3.5-7b",
            "qwen3.5-8b",
            "qwen3.5-9b",
            "qwen3.8-4b",
            "qwen3.8-7b",
            "qwen3.8-8b",
            "qwen3.8-9b",
        ),
        4,
        _CHEAP,
        530,
        open_weights=True,
    ),
    FamilyRule(
        "qwen3-mid",
        (
            "qwen3-14b",
            "qwen3-27b",
            "qwen3-30b",
            "qwen3-32b",
            "qwen3.5-14b",
            "qwen3.5-32b",
            "qwen3.8-14b",
            "qwen3.8-27b",
            "qwen3.8-32b",
        ),
        3,
        _CODING,
        430,
        open_weights=True,
    ),
    FamilyRule(
        "qwen3-large",
        ("qwen3.8", "qwen3.7", "qwen3.6", "qwen3.5", "qwen3-next", "qwen3-235b"),
        2,
        _CODING,
        281,
        open_weights=True,
    ),
    FamilyRule(
        "qwen-legacy-large",
        ("qwen2.5-72b", "qwen2-72b", "qwen1.5-72b"),
        2,
        _CODING,
        282,
        open_weights=True,
    ),
    FamilyRule(
        "qwen-legacy-mid",
        (
            "qwen2.5-14b",
            "qwen2.5-32b",
            "qwen2-32b",
            "qwen2.5-coder-14b",
            "qwen2.5-coder-32b",
        ),
        3,
        _CODING,
        432,
        open_weights=True,
    ),
    FamilyRule(
        "qwen-legacy-small",
        (
            "qwen2.5-0.5b",
            "qwen2.5-1.5b",
            "qwen2.5-3b",
            "qwen2.5-7b",
            "qwen2-1.5b",
            "qwen2-7b",
            "qwen-2-1.5b",
            "qwen-2-7b",
            "qwen1.5-7b",
            "qwen2.5-coder-0.5b",
            "qwen2.5-coder-1.5b",
            "qwen2.5-coder-3b",
            "qwen2.5-coder-7b",
        ),
        4,
        _CHEAP,
        532,
        open_weights=True,
    ),
    FamilyRule(
        "llama-4", ("llama-4", "llama4"), 2, _CODING, 290, open_weights=True
    ),
    FamilyRule(
        "llama-405b", ("llama-3.1-405b",), 2, _CODING, 291, open_weights=True
    ),
    FamilyRule("mistral-large", ("mistral-large",), 2, _FULL, 300, open_weights=True),
    FamilyRule(
        "mistral-medium", ("mistral-medium",), 2, _CODING, 301, open_weights=True
    ),
    FamilyRule("mistral-pixtral", ("pixtral-large",), 2, _FULL, 303, open_weights=True),
    FamilyRule("mistral-leanstral", ("labs-leanstral",), 2, _CODING, 304),
    FamilyRule(
        "mistral-vibe-fast", ("mistral-vibe-cli-fast",), 3, _CHEAP, 463
    ),
    FamilyRule("mistral-vibe", ("mistral-vibe-cli",), 2, _CODING, 305),
    # devstral-small is Tier 3 and must sit above the broad mistral-code rule.
    FamilyRule(
        "devstral-small", ("devstral-small",), 3, _CODING, 462, open_weights=True
    ),
    FamilyRule(
        "mistral-code",
        ("codestral", "magistral", "devstral", "mistral-code"),
        2,
        _CODING,
        302,
        open_weights=True,
    ),
    FamilyRule("minimax", ("minimax-m3", "minimax-m2"), 2, _CODING, 310, True),
    FamilyRule("nvidia-ultra", ("nemotron-3-ultra",), 2, _FULL, 320, True),
    FamilyRule("meta-spark", ("muse-spark", "muse-wonder"), 2, _FULL, 330),
    FamilyRule("step", ("step-5",), 2, _CODING, 340),
    FamilyRule("thinking-machines", ("inkling",), 2, _FULL, 350),
    # ── Tier 3: workhorses ──────────────────────────────────────────────
    FamilyRule("anthropic-haiku", ("claude-haiku-",), 3, _CHEAP, 400),
    FamilyRule(
        "google-flash-lite",
        (
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemini-flash-lite",
            "gemini-2.5-flash-lite",
        ),
        3,
        _CHEAP,
        420,
    ),
    # Top flash models are Tier 2; the lite rule above stays Tier 3.
    FamilyRule(
        "google-flash-top",
        (
            "gemini-4-flash",
            "gemini-3.5-flash",
            "gemini-3.6-flash",
            "gemini-3.7-flash",
            "gemini-3.8-flash",
        ),
        2,
        _FULL,
        231,
    ),
    FamilyRule(
        "google-flash",
        ("gemini-3", "gemini-flash", "gemini-2.5-flash", "gemini-2.0-flash"),
        3,
        _CHEAP,
        421,
    ),
    FamilyRule(
        "deepseek-chat", ("deepseek-chat", "deepseek-flash"), 3, _CHEAP, 430, True
    ),
    FamilyRule("openai-oss", ("gpt-oss-120b",), 3, _CODING, 440, True),
    # llama-70b is deliberately size-specific so llama-3.2-1b/3b stay Tier 4.
    FamilyRule(
        "llama-70b",
        ("llama-3.3-70b", "llama-3.1-70b", "llama-3-70b", "llama-3.2-90b"),
        3,
        _CODING,
        450,
        open_weights=True,
    ),
    FamilyRule("mistral-small", ("mistral-small",), 3, _CHEAP, 460, open_weights=True),
    FamilyRule(
        "ministral-mid",
        ("ministral-14b", "ministral-8b", "ministral-3-14b", "ministral-3-8b"),
        3,
        _CHEAP,
        461,
        open_weights=True,
    ),
    FamilyRule(
        "nvidia-nemotron", ("nemotron", "nvidia-nemotron"), 3, _CODING, 480, True
    ),
    FamilyRule("meta-glimmer", ("muse-glimmer",), 3, _CODING, 481),
    # ── Tier 4: small, local, free ──────────────────────────────────────
    FamilyRule("openai-oss-small", ("gpt-oss-20b", "gpt-oss"), 4, _CHEAP, 501, True),
    FamilyRule(
        "gemma",
        ("gemma-", "gemma2", "gemini-gemma", "codegemma"),
        4,
        _CHEAP,
        510,
        open_weights=True,
    ),
    FamilyRule(
        "ministral-small", ("ministral-3b", "ministral-3-3b"), 4, _CHEAP, 520, True
    ),
    FamilyRule(
        "mistral-small-legacy",
        ("mistral-7b", "mixtral", "mistral-tiny"),
        4,
        _CHEAP,
        521,
        open_weights=True,
    ),
    FamilyRule(
        "qwen-small",
        ("qwen3.5-9b", "qwen3-8b", "qwen2.5-7b", "qwen2.5-3b"),
        4,
        _CHEAP,
        533,
        open_weights=True,
    ),
    FamilyRule(
        "llama-small",
        (
            "llama3.2",
            "llama3:",
            "llama3",
            "llama2",
            "llama-3.2-1b",
            "llama-3.2-3b",
            "llama-3.1-8b",
            "llama-3-8b",
            "llama-2-7b",
            "llama-2-13b",
        ),
        4,
        _CHEAP,
        540,
        open_weights=True,
    ),
    FamilyRule(
        "code-llama", ("code-llama", "codellama"), 4, _CHEAP, 550, open_weights=True
    ),
    # ── Community and legacy hosted models ──────────────────────────────
    # Together and Fireworks still list these. They work, but the tier
    # reflects age and size rather than the vendor.
    FamilyRule(
        "perplexity-small",
        ("pplx-", "sonar-small", "sonar-medium"),
        3,
        (FAST,),
        470,
    ),
    FamilyRule("perplexity-sonar", ("sonar",), 2, _FULL, 233),
    FamilyRule(
        "deepseek-coder-small",
        ("deepseek-coder-1b", "deepseek-coder-7b", "deepseek-coder-v2-lite"),
        4,
        _CHEAP,
        534,
        open_weights=True,
    ),
    FamilyRule(
        "deepseek-coder", ("deepseek-coder",), 3, _CODING, 472, open_weights=True
    ),
    FamilyRule("deepseek-v2", ("deepseek-v2.5",), 3, _CODING, 473, True),
    FamilyRule("deepseek-prover", ("deepseek-prover",), 3, _CODING, 474, True),
    FamilyRule("qwen-qwq", ("qwq-", "qwen-qwq-"), 2, _FULL, 283, True),
    FamilyRule("qwen-math", ("qwen2.5-math",), 3, _CODING, 475, True),
    FamilyRule("qwen-vl-large", ("qwen3-vl-235b",), 3, _CODING, 476, True),
    FamilyRule(
        "qwen-vl", ("qwen3-vl", "qwen2-vl", "qwen2.5-vl"), 4, _CHEAP, 535, True
    ),
    FamilyRule("zai-glm-latest-fast", ("glm-flash", "glm-fast"), 3, _CHEAP, 477, True),
    FamilyRule("zai-glm-latest", ("glm-",), 2, _CODING, 284, open_weights=True),
    FamilyRule("minimax-m1", ("minimax-m1",), 3, _CODING, 478, True),
    FamilyRule("kat", ("kat-coder", "kat-dev"), 2, _CODING, 285, True),
    FamilyRule(
        "cogito-large",
        (
            "cogito-671b",
            "cogito-v1-preview-llama-70b",
            "cogito-v1-preview-qwen-32b",
            "cogito-v1-preview-qwen-14b",
        ),
        3,
        _CODING,
        479,
        True,
    ),
    FamilyRule("cogito", ("cogito",), 4, _CHEAP, 536, True),
    FamilyRule("dbrx", ("dbrx",), 3, _CODING, 480, True),
    FamilyRule("yi-large", ("yi-large", "yi-34b"), 3, _CODING, 482, True),
    FamilyRule("yi-small", ("yi-6b",), 4, _CHEAP, 537, True),
    FamilyRule("phi", ("phi-",), 4, _CHEAP, 538, True),
    FamilyRule("internvl", ("internvl",), 4, _CHEAP, 539, True),
    FamilyRule("llava", ("llava",), 4, _CHEAP, 541, True),
    FamilyRule("starcoder-mid", ("starcoder2-15b",), 3, _CODING, 483, True),
    FamilyRule("starcoder", ("starcoder", "stablecode"), 4, _CHEAP, 542, True),
    FamilyRule(
        "mistral-nemo", ("mistral-nemo", "open-mistral-nemo"), 4, _CHEAP, 543, True
    ),
    FamilyRule(
        "community-legacy",
        (
            "hermes-",
            "dolphin-",
            "nous-",
            "openchat",
            "openhermes",
            "openorca",
            "mythomax",
            "zephyr",
            "pythia",
            "snorkel",
            "toppy",
            "glimpse",
            "ripple",
            "beam-",
            "hy4",
            "ternary",
            "trinity",
            "tev1",
            "rnj-",
            "ultramarine",
            "dobby",
            "firerouter",
            "together-ai",
            "auto",
            "chronos",
            "firefunction",
            "firellava",
            "firesearch",
            "spot-",
            "ember-1",
            "llama-prompt-guard",
            "llama-guard",
            "llamaguard",
        ),
        4,
        _CHEAP,
        544,
    ),
)

# What each role needs from a model. Used by the deterministic fallback and
# shown to the selector model.
ROLE_NEEDS: dict[str, tuple[str, ...]] = {
    "planner": (REASONING, LONG_CONTEXT),
    "researcher": (REASONING, LONG_CONTEXT),
    "coder": (CODING, TOOLS),
    "tester": (CODING, TOOLS),
    "reviewer": (REASONING, LONG_CONTEXT),
    "debugger": (CODING, TOOLS),
    "documenter": (FAST, LONG_CONTEXT),
    "devops": (CODING, TOOLS),
    "merger": (CODING, TOOLS),
}


def _variant(
    canonical: str,
) -> tuple[str, int, int, tuple[str, ...], bool] | None:
    """Broad variant rules the prefix table cannot express.

    Families put the version in different positions (``gpt-6.4-astra`` has
    Astra in the middle, ``grok-5-reasoning`` has the tag at the end). These
    rules keep the plan's broad patterns working for future point releases
    without turning the table into a model dump.
    """

    if canonical.startswith("claude-opus-4-"):
        # Older Opus point releases are strong but no longer frontier; the
        # plan puts Opus 4-6 and later in Tier 1.
        minor = canonical.removeprefix("claude-opus-4-").split("-", 1)[0]
        if minor.isdigit() and int(minor) < 6:
            return "anthropic-opus-legacy", 2, 5, _FULL, False
    if canonical.startswith("gpt-"):
        # Small variants win over Astra so gpt-6.x-astra-mini stays a workhorse.
        if "-nano" in canonical:
            return "openai-nano", 4, 500, _CHEAP, False
        if "-mini" in canonical:
            return "openai-mini", 3, 410, _CODING, False
        if canonical.startswith("gpt-6") and "astra" in canonical:
            return "openai-astra", 1, 40, _FULL, False
    if canonical.startswith("gemini-") and "flash-lite" in canonical:
        return "google-flash-lite", 3, 420, _CHEAP, False
    # Gemini 3.x point releases keep the family tier: 3.1+ Pro is frontier,
    # 3.5+ Flash is the top Flash tier, and 3.0/older Flash stays a workhorse.
    if canonical.startswith("gemini-3.") and "-pro" in canonical:
        return "google-pro-frontier", 1, 51, _FULL, False
    if canonical.startswith("gemini-3.") and "-flash" in canonical:
        minor = canonical.removeprefix("gemini-3.").split("-", 1)[0]
        if minor.isdigit() and int(minor) >= 5:
            return "google-flash-top", 2, 231, _FULL, False
    if canonical.startswith(("gemini-4", "gemini-5")):
        if "-pro" in canonical:
            return "google-pro-frontier", 1, 51, _FULL, False
        if "flash-lite" in canonical:
            return "google-flash-lite", 3, 420, _CHEAP, False
        if "flash" in canonical:
            return "google-flash-top", 2, 231, _FULL, False
    if canonical.startswith("deepseek-") and "reasoner" in canonical:
        return "deepseek-reasoner", 1, 61, _FULL, True
    if (
        canonical.startswith("grok-")
        and "reasoning" in canonical
        and "non-reasoning" not in canonical
    ):
        return "xai-reasoning", 1, 71, _FULL, False
    if canonical.startswith("qwen") and "-max" in canonical:
        return "qwen-max", 1, 90, _FULL, True
    return None


def assign_tier(canonical: str) -> tuple[str, int, int, tuple[str, ...], bool] | None:
    """Return ``(family, tier, rank, tags, open_weights)`` for a canonical id."""

    override = OVERRIDES.get(canonical)
    if override is not None:
        tier, rank, tags, open_weights = override
        return "override", tier, rank, tags, open_weights
    variant = _variant(canonical)
    if variant is not None:
        return variant
    for rule in FAMILIES:
        for pattern in rule.patterns:
            if canonical.startswith(pattern):
                return rule.name, rule.tier, rule.rank, rule.tags, rule.open_weights
    # Every remaining chat model gets an explicit tier. An unranked row would
    # never be picked and would show as "--" in the model browser. Rank 900
    # keeps an unknown model below every known family.
    return "unclassified", 4, 900, _CHEAP, False

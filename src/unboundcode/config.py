"""Configuration management for UnboundCode."""

import ipaddress
import logging
import os
import warnings
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Plan M19: v2 keys are still reported so a user can delete them, but they
# change nothing in v3. The validator goes away after two releases.
RETIRED_MEMORY_KEYS = ("enable_hierarchical", "prune_stale_days", "auto_consolidate")
_RETIRED_WARNED = False


class ProviderConfig(BaseModel):
    """Configuration for a single LLM provider."""

    model: str
    api_key: str | None = None
    base_url: str | None = None
    provider: str | None = None  # For custom providers like ollama
    # User-declared free tier: swarm Best-resolution then only assigns this
    # provider's $0 models. Set this for custom/aggregator endpoints whose
    # tier cannot be probed (OpenRouter is detected automatically).
    free_tier: bool = False


class ArcaneConfig(BaseModel):
    """Configuration for Arcane autonomous mode."""

    enabled: bool = False
    max_iterations: int = 50
    max_cost: float = 10.0  # USD
    feedback_commands: list[str] = Field(default_factory=lambda: ["npm test"])
    stop_on_success: bool = True


class PermissionsConfig(BaseModel):
    """Permission settings for dangerous operations."""

    file_read: str = "auto"  # auto, ask, deny
    file_write: str = "ask"
    file_delete: str = "deny"
    bash_execute: str = "ask"
    web_fetch: str = "auto"
    mcp_tools: str = "ask"
    # Ordinary git actions. Push always asks unless this is "deny" (H4/N13).
    git: str = "auto"


def project_key(path: str | Path) -> str:
    """Canonical key for per-project path rules in the global config file.

    The key is the resolved absolute project path with forward slashes and
    OS case normalization, so the same directory always maps to the same
    entry regardless of how it was spelled (``~``, relative, trailing slash,
    different case on Windows).
    """
    resolved = Path(os.path.expanduser(str(path))).resolve()
    return os.path.normcase(str(resolved)).replace("\\", "/")


class ProjectPathsConfig(BaseModel):
    """Path and domain rules that apply only to sessions in one project."""

    paths: list[str] = Field(default_factory=list)
    denied_paths: list[str] = Field(default_factory=list)
    # Domain rules for this project only (see SecurityConfig for semantics).
    allowed_domains: list[str] = Field(default_factory=list)
    denied_domains: list[str] = Field(default_factory=list)


class WhitelistConfig(BaseModel):
    """Whitelisted commands and allowed path roots.

    ``paths`` are global: they apply to every session. ``projects`` maps a
    canonical project directory (see :func:`project_key`) to rules that
    apply only when a session is launched in that directory. Both are
    merged by ``SandboxPolicy.from_settings``.
    """

    bash: list[str] = Field(default_factory=list)
    paths: list[str] = Field(default_factory=list)
    projects: dict[str, ProjectPathsConfig] = Field(default_factory=dict)


class SecurityConfig(BaseModel):
    """Security and auth configuration for the enhanced agent."""

    profile: str = "developer"  # readonly, developer, full, autonomous, subagent
    enable_audit: bool = True
    audit_retention_days: int = 30
    denied_paths: list[str] = Field(default_factory=list)
    denied_commands: list[str] = Field(default_factory=list)
    denied_domains: list[str] = Field(default_factory=list)
    # Guest list for web_fetch/web_search/browser: when non-empty, only
    # matching hostnames (exact or *.suffix globs) may be fetched and every
    # other domain is refused. Empty = no restriction (deny-list still
    # applies). Managed in-session via /allow-domain and /deny-domain.
    allowed_domains: list[str] = Field(default_factory=list)
    # Exact hostnames (or *.suffix patterns) web_fetch may reach even when
    # they resolve to private/loopback addresses — for local dev servers.
    # Empty by default: private destinations stay blocked.
    allow_private_fetch_domains: list[str] = Field(default_factory=list)


class RoutingConfig(BaseModel):
    """Smart routing configuration."""

    profile: str = "auto"  # auto, eco, premium, free
    preferred_provider: str | None = None
    enable_cost_tracking: bool = True


class HeartbeatConfig(BaseModel):
    """Heartbeat / proactive agent configuration."""

    enabled: bool = False
    active_hours_start: int = 8
    active_hours_end: int = 22
    check_interval_seconds: float = 10.0


class PrivacyConfig(BaseModel):
    """Privacy controls for hosted memory work."""

    redact_secrets: bool = True
    send_code_for_summaries: bool = False


class MemoryConfig(BaseModel):
    """Memory system configuration.

    Every key is declared: a plain ``BaseModel`` silently drops unknown keys,
    so an undeclared setting in YAML would be ignored without a warning.
    """

    # v3 engine
    engine: str = "v3"  # v2 during rollback
    db_path: Path = Field(
        default_factory=lambda: Path.home() / ".unboundcode" / "memory_v3.db"
    )
    storage: str = "hybrid"  # repo | hybrid | global
    repo_memory_dir: str = ".unboundcode/memory"
    repo_sync_on_start: bool = True
    repo_max_file_bytes: int = 8_192
    auto_init_repo: bool = False
    include_global: bool = True
    include_other_worktrees: bool = False
    model_cache_dir: Path = Field(
        default_factory=lambda: Path.home() / ".cache" / "unboundcode" / "models"
    )
    batch_hosted_jobs: bool = True

    # Bounded context and tool output
    max_context_tokens: int = 700
    max_session_memory_tokens: int = 4_000
    max_items: int = 8
    max_search_results: int = 20
    max_search_bytes: int = 4_096
    max_get_ids: int = 5
    max_get_bytes: int = 16_384
    max_get_item_bytes: int = 4_096
    max_extract_input_tokens: int = 8_000
    # Plan D11/D12: incremental extraction cadence and per-pass ceiling.
    extract_every_turns: int = 10
    extract_min_tokens: int = 2_000
    hosted_extract_every_turns: int = 20
    max_candidates_per_pass: int = 40
    # Plan M15: a long hosted span is split, and at most this many chunks are
    # queued per pass; the rest continue at the next allowed pass.
    max_hosted_chunks_per_pass: int = 3

    # Extraction and retention
    extraction: str = "auto"  # off | local | light-model | auto
    light_model: str = ""  # empty = zero hosted calls
    # Decision-model plan 3.2: empty means off. The light model then decides,
    # or the deterministic gate does when no light model is set (R1).
    decision_model: str = ""  # <provider>:<model>, e.g. openrouter:typesafe/jev-1.14
    decision_stages: list[str] = Field(
        default_factory=lambda: ["candidate", "triage"]
    )
    decision_timeout_seconds: float = 8.0
    decision_rerank_timeout_ms: int = 400
    decision_max_calls_per_pass: int = 6
    decision_act_threshold: float = 0.85
    decision_review_threshold: float = 0.55
    decision_rerank_candidates: int = 15
    allow_hard_delete: bool = False
    embedder: str = "BAAI/bge-small-en-v1.5"
    reranker: str = "none"  # enable only after the eval set shows lift (plan 7.4)
    # `memory doctor --bench` peaks around 234 MiB in a real CLI process; 300 is that + 25%.
    min_free_mb_vectors: int = 300
    min_free_mb_rerank: int = 1_200
    merge_threshold: float = 0.92
    related_threshold: float = 0.75
    merge_threshold_fts: float = 0.80
    related_threshold_fts: float = 0.50
    prune_after_days: int = 90
    decay_after_sessions: int = 10
    archive_after_days: int = 365

    @model_validator(mode="before")
    @classmethod
    def _warn_retired_keys(cls, data):
        # Plan 12 and M19: the v2 keys are read only to warn, never to change
        # v3 behavior. The logger warning is the one users actually see.
        global _RETIRED_WARNED
        if isinstance(data, dict):
            retired = [key for key in RETIRED_MEMORY_KEYS if key in data]
            if retired:
                warnings.warn(
                    f"memory config keys {retired} are retired in v3 and ignored",
                    DeprecationWarning,
                    stacklevel=2,
                )
                if not _RETIRED_WARNED:
                    _RETIRED_WARNED = True
                    logger.warning(
                        "memory config keys %s are retired and ignored in v3; "
                        "remove them from the config (this check is removed "
                        "after two releases)",
                        ", ".join(retired),
                    )
        return data

    @field_validator("db_path", "model_cache_dir", mode="before")
    @classmethod
    def _expand_user_path(cls, value):
        if isinstance(value, str):
            return Path(value).expanduser()
        if isinstance(value, Path):
            return value.expanduser()
        return value


class MessagingConfig(BaseModel):
    """Messaging and attached-session settings (plan D1)."""

    attach_idle_minutes: int = 60
    attach_max_hours: int = 3
    attach_approval_seconds: int = 300
    # Plan M8: cap how long a detach waits for a running turn, so the terminal
    # can close; the chat is told when the turn was stopped.
    attach_detach_wait_seconds: int = 30
    # A chat may submit daemon tasks only when the operator opts in.
    allow_task_from_chat: bool = False
    # Default (non-attached) chats: each reply costs a model call, so both
    # limits are finite. Paired chats beyond the cap are refused.
    max_paired_chats: int = 10
    max_chat_messages_per_minute: int = 10
    # All default chats together: model-bound messages per minute.
    max_total_chat_messages_per_minute: int = 30
    # Default (non-attached) chat model. Empty means the default provider and
    # its configured model. A paired chat can change both with /model.
    chat_provider: str = ""
    chat_model: str = ""
    # Reasoning effort for the default chat model. Empty means the model
    # default. A paired chat changes it with /effort.
    chat_effort: str = ""
    # Model replies that may run at once. Later messages wait in memory.
    max_concurrent_replies: int = 3


class ToolsConfig(BaseModel):
    """Tool runtime configuration."""

    # Per-result cap: no single tool result may exceed this many bytes.
    max_result_bytes: int = 524_288
    # Per-turn budget across all tool results in one user turn.
    max_turn_output_bytes: int = 5_242_880
    # Hard maximum for the per-turn budget. The turn budget may be lowered
    # below this, never raised above it (absolute ceiling: 64 MiB, enforced
    # in tools.limits.resolve_limits).
    max_turn_output_bytes_hard: int = 10_485_760
    shell_timeout_default: int = 60
    # Default cap for native (non-runtime) tools that do not declare their
    # own timeout_seconds. Per-tool values always win.
    tool_timeout_seconds: int = 600


DEFAULT_CHECKPOINT_EXCLUDES = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "id_rsa*",
    "id_ed25519*",
    ".ssh/**",
    ".aws/**",
    ".gnupg/**",
]


class CheckpointConfig(BaseModel):
    """Checkpoint and rewind configuration."""

    enabled: bool = True
    mode: Literal["off", "best_effort", "required"] = "required"
    dir: Path | None = None  # defaults to settings.config_dir / "checkpoints"
    max_bytes_per_checkpoint: int = 64 * 1024 * 1024
    max_files_per_checkpoint: int = 2_000
    max_file_bytes: int = 10 * 1024 * 1024
    max_status_entries: int = 20_000
    max_store_bytes: int = 4 * 1024 * 1024 * 1024
    keep_per_session: int = 50
    keep_days: int = 14
    exclude: list[str] = Field(default_factory=lambda: list(DEFAULT_CHECKPOINT_EXCLUDES))


class ContextConfig(BaseModel):
    """Context compaction configuration.

    One global session rule for every model: auto-compaction fires when the
    provider-reported token usage crosses ``trigger_pct`` of the *current*
    model's window (resolved from the model registry / LiteLLM, not a
    per-model setting). ``trigger_cap_tokens`` is an optional absolute
    ceiling; ``None`` (the default) means the percentage alone decides.
    """

    auto_compact: bool = True
    trigger_pct: float = 0.80
    trigger_cap_tokens: int | None = None
    target_pct_of_trigger: float = 0.50
    hard_limit_pct: float = 0.92
    summary_max_tokens: int = 1_500
    summarizer_input_cap_tokens: int = 60_000
    pinned_rules_max: int = 25
    clear_tool_results: bool = True
    keep_recent_tool_results: int = 8
    protected_tools: list[str] = Field(default_factory=list)
    window_overrides: dict[str, int] = Field(default_factory=dict)


class SwarmRoleModel(BaseModel):
    """One persisted /swarm-models pin: a model, its provider, and its effort."""

    model: str = ""
    provider: str = ""
    effort: str = ""


# Older name for the same pin model; kept so persisted configs and imports
# written against SwarmRolePin keep working.
SwarmRolePin = SwarmRoleModel


class SwarmConfig(BaseModel):
    """Persisted /swarm-models choices.

    The picker edits in-memory dicts during a chat session; this section is
    the durable copy they are seeded from at startup and saved back to when
    the picker exits, so picks survive across sessions instead of being
    re-made every launch. Empty means no pins (every role uses the default).
    """

    role_models: dict[str, SwarmRoleModel] = Field(default_factory=dict)
    disabled_roles: list[str] = Field(default_factory=list)
    auto_roles: list[str] = Field(default_factory=list)


class WorktreeConfig(BaseModel):
    """Worktree isolation and merge configuration."""

    enabled: bool = True
    dir: Path | None = None  # defaults to settings.config_dir / "worktrees"
    max_parallel: int = 3
    keep_failed: bool = True
    merge_to_main: bool = True
    merger_agent: bool = True
    max_merge_files: int = 5
    max_merge_bytes: int = 256 * 1024
    lock_timeout_seconds: int = 30
    task_timeout_seconds: int = 3_600


class WorkspaceConfig(BaseModel):
    """Interactive-session workspace mode (UNBOUNDCODE-SESSION-WORKTREE-PLAN).

    ``shared`` (default) is the Claude-Code-style model: the session works
    directly in the user's checkout with no cross-session checkout lock;
    stale edits fail loudly via read-before-edit hash checks. ``isolated``
    provisions a hidden internal git workspace per session so parallel
    sessions never contend (see the plan, §6).
    """

    default_mode: Literal["shared", "isolated"] = "shared"
    # Provisioning guardrails for the isolated snapshot.
    max_snapshot_bytes: int = 2 * 1024 * 1024 * 1024
    max_snapshot_files: int = 200_000
    # Delete the hidden workspace after a successful merge-back.
    keep_after_merge: bool = False
    # How often (seconds) the agent checks main for new changes while it
    # works in an isolated workspace. 0 checks before every model request.
    main_check_interval_seconds: float = Field(default=10.0, ge=0.0)


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


def is_loopback_host(host: str) -> bool:
    """True when a bind address stays on this machine.

    The dashboard has no TLS and no user accounts, so a network bind is never a
    supported mode. IPv4 addresses in ``127.0.0.0/8`` are all loopback.
    """

    value = (host or "").strip().lower()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    if value in LOOPBACK_HOSTS:
        return True
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        return address.ipv4_mapped.is_loopback
    return address.is_loopback


class LspConfig(BaseModel):
    """Language-server diagnostics configuration."""

    enabled: bool = True
    timeout_ms: int = 1_500
    max_diagnostics: int = 50
    idle_timeout_seconds: int = 600


class ServiceConfig(BaseModel):
    """HTTP service boundary settings.

    Every cap in the service plan is a field here; the middleware has no hidden
    constants. ``public_base_url`` is only used to build signed messaging
    webhook URLs, never to change the bind address.
    """

    bind: str = "127.0.0.1"
    port: int = 8765
    public_base_url: str = ""
    auth_ttl_hours: int = 12
    max_request_bytes: int = 1_048_576
    chat_max_request_bytes: int = 262_144
    max_response_bytes: int = 8_388_608
    request_timeout_seconds: int = 120
    chat_timeout_seconds: int = 600
    rate_limit_per_minute: int = 120
    mutation_limit_per_minute: int = 30
    sync_limit_per_minute: int = 5
    chat_limit_per_minute: int = 10
    # How long a daemon gets to exit after a stop request before it is forced.
    stop_grace_seconds: int = 30
    tick_interval_seconds: int = 15
    daemon_autostart: bool = False
    lsp: LspConfig = Field(default_factory=LspConfig)

    @field_validator("bind")
    @classmethod
    def _loopback_bind(cls, value: str) -> str:
        if not is_loopback_host(value):
            raise ValueError(
                "service.bind must be a loopback address; the dashboard has no "
                "authentication for network clients"
            )
        return value

    @field_validator("public_base_url")
    @classmethod
    def _https_base_url(cls, value: str) -> str:
        from urllib.parse import urlparse

        value = (value or "").strip().rstrip("/")
        if not value:
            return value
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.netloc:
            raise ValueError("service.public_base_url must be a valid https:// URL")
        return value


class DaemonConfig(BaseModel):
    """Autonomous daemon safety settings (C2)."""

    watch_task_files: bool = False
    auto_approve_sources: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    """Main settings for UnboundCode."""

    model_config = SettingsConfigDict(
        env_prefix="UNBOUNDCODE_",
        env_nested_delimiter="__",
    )

    # Provider settings
    default_provider: str = "gemini"
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    custom_models: dict[str, list[str]] = Field(default_factory=dict)  # {provider: [models]}

    # Feature flags
    arcane: ArcaneConfig = Field(default_factory=ArcaneConfig)
    permissions: PermissionsConfig = Field(default_factory=PermissionsConfig)
    whitelist: WhitelistConfig = Field(default_factory=WhitelistConfig)

    # Architecture v2
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    heartbeat: HeartbeatConfig = Field(default_factory=HeartbeatConfig)
    messaging: MessagingConfig = Field(default_factory=MessagingConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    swarm: SwarmConfig = Field(default_factory=SwarmConfig)
    worktree: WorktreeConfig = Field(default_factory=WorktreeConfig)
    workspace: WorkspaceConfig = Field(default_factory=WorkspaceConfig)
    service: ServiceConfig = Field(default_factory=ServiceConfig)
    daemon: DaemonConfig = Field(default_factory=DaemonConfig)

    # Paths
    config_dir: Path = Field(default_factory=lambda: Path.home() / ".unboundcode")
    memory_dir: Path = Field(default_factory=lambda: Path.home() / ".unboundcode" / "memory")


def get_config_path() -> Path:
    """Get the path to the config file."""
    return Path.home() / ".unboundcode" / "config.yaml"


def load_config() -> Settings:
    """Load configuration from file and environment."""
    config_path = get_config_path()

    if config_path.exists():
        with open(config_path) as f:
            config_data = yaml.safe_load(f) or {}
        migrated = False
        migration_failed = False
        providers = config_data.get("providers")
        if isinstance(providers, dict):
            from unboundcode.onboarding import get_credentials_path, save_credential

            for name, entry in list(providers.items()):
                if not isinstance(entry, dict) or not entry.get("api_key"):
                    continue
                try:
                    save_credential(str(name), str(entry["api_key"]))
                except Exception as error:  # noqa: BLE001 - keep the key in memory
                    migration_failed = True
                    print(f"Could not move the {name} API key out of config.yaml: {error}")
                    continue
                entry.pop("api_key", None)
                migrated = True
                print(
                    f"Moved the {name} API key from config.yaml to "
                    f"{get_credentials_path()}."
                )
        settings = Settings(**config_data)
        # N4: if any credential write failed, never rewrite config.yaml: the
        # save strips api_key fields and would lose the key that stayed behind.
        if migrated and not migration_failed:
            try:
                save_config(settings)
            except Exception:  # noqa: BLE001 - migration still works in memory
                pass
        return settings

    return Settings()


def save_config(settings: Settings, path: Path | None = None) -> None:
    """Save configuration to file (``path`` overrides the default location).

    The config can hold provider settings and references to credentials, so
    it is written owner-only (0600 / owner-only DACL) like the auth blobs.
    """
    from unboundcode.auth.file_security import write_secret_file

    config_path = path or get_config_path()

    # Convert to dict, excluding defaults. mode="json" serializes Path
    # fields to strings; the default mode left raw WindowsPath objects that
    # yaml.dump tagged as !!python/object/apply, producing a config file
    # safe_load could not read back whenever config_dir was non-default.
    config_data = settings.model_dump(mode="json", exclude_defaults=True)
    providers = config_data.get("providers")
    if isinstance(providers, dict):
        for entry in providers.values():
            if isinstance(entry, dict):
                entry.pop("api_key", None)

    write_secret_file(config_path, yaml.dump(config_data, default_flow_style=False))


# Global settings instance
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get the global settings instance."""
    global _settings
    if _settings is None:
        _settings = load_config()
    return _settings

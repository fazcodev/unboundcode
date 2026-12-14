"""One construction path for agent sessions, memory, and budgets.

Every agent surface uses this module. It resolves the canonical project key,
loads or creates the JSONL session, builds the single v3 ``MemoryService``,
and supplies the capability set and usage ledger. A loop must not construct
its own memory store; the classic ``AgentLoop`` remains a transport adapter.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from unboundcode.auth.capabilities import CapabilitySet
from unboundcode.config import Settings, get_settings
from unboundcode.memstore.context import MemoryContextBuilder
from unboundcode.memstore.service import MemoryService
from unboundcode.sessions.manager import (
    ConversationSession,
    SessionKey,
    SessionStore,
)


@dataclass(slots=True)
class AgentRuntime:
    """Shared dependencies for one agent run."""

    settings: Settings
    project_path: Path
    worktree_path: Path
    canonical_project_path: Path
    project_id: str
    conversation_id: str
    session_store: SessionStore | None
    conv_session: ConversationSession | None
    session_key: SessionKey | None
    memory_service: MemoryService | None
    memory_context: MemoryContextBuilder | None
    capability_set: CapabilitySet
    usage_tracker: Any
    interactive: bool
    enable_memory: bool
    repo_conflicts: tuple[str, ...] = ()

    def prompt_session_id(self) -> str:
        """Stable session key string used by memory and extraction."""

        return str(self.session_key or self.conversation_id)

    def close(self) -> None:
        if self.memory_service is not None:
            try:
                self.memory_service.close()
            except Exception:  # noqa: BLE001 - shutdown is best-effort
                pass


def _session_id(value: str | None) -> str | None:
    if not value:
        return None
    if ":" in value:
        try:
            return SessionKey.parse(value).session_id
        except Exception:  # noqa: BLE001 - treat an odd id as opaque
            return value
    return value


def _canonical_paths(
    project_path: str | Path | None,
    worktree_path: str | Path | None,
) -> tuple[Path, Path]:
    """Return the working checkout and the canonical main checkout."""

    base = Path(project_path or Path.cwd())
    checkout = Path(worktree_path or base)
    try:
        from unboundcode.worktrees.paths import (
            canonical_checkout_root,
            canonical_project_root,
        )

        return canonical_checkout_root(checkout), canonical_project_root(base)
    except Exception:  # noqa: BLE001 - outside a usable git checkout
        return checkout.resolve(), base.resolve()


def build_memory_service(
    config: Any | None = None,
    *,
    project_path: str | Path | None = None,
    worktree_path: str | Path | None = None,
    db_path: str | Path | None = None,
    read_only: bool = False,
) -> MemoryService:
    """Build a ``MemoryService`` from the one configured database."""

    settings = get_settings()
    root = project_path or Path.cwd()
    return MemoryService(
        config or settings.memory,
        db_path=db_path,
        project_path=root,
        worktree_path=worktree_path or root,
        read_only=read_only,
    )


def build_agent_runtime(
    project_path: str | Path | None = None,
    *,
    worktree_path: str | Path | None = None,
    conversation_id: str | None = None,
    enable_memory: bool = True,
    persist_sessions: bool = True,
    memory_read_only: bool = False,
    security_profile: str | None = None,
    interactive: bool = False,
    settings: Settings | None = None,
    sessions_dir: str | Path | None = None,
) -> AgentRuntime:
    """Construct the shared runtime for every agent surface.

    ``interactive=False`` is the default and is the important safety property:
    a headless surface has no terminal prompter, so a never-auto-approve
    action is denied instead of blocking on ``input()``.
    """

    settings = settings or get_settings()
    checkout, canonical_project = _canonical_paths(project_path, worktree_path)
    profile = security_profile or settings.security.profile
    try:
        from unboundcode.worktrees.paths import project_id as canonical_project_id

        project_key = canonical_project_id(canonical_project)
    except Exception:  # noqa: BLE001
        project_key = ""
    session_store: SessionStore | None = None
    conv_session: ConversationSession | None = None
    session_key: SessionKey | None = None
    requested = _session_id(conversation_id)

    if persist_sessions:
        session_store = SessionStore(
            Path(sessions_dir).expanduser() if sessions_dir else None
        )
        conv_session = session_store.load_or_create(
            agent_id="unboundcode",
            session_id=requested,
            project_path=str(canonical_project),
            worktree_path=str(checkout),
        )
        session_key = conv_session.key
        session_id = session_key.session_id
    else:
        session_id = requested or uuid.uuid4().hex[:8]

    memory_service: MemoryService | None = None
    memory_context: MemoryContextBuilder | None = None
    repo_conflicts: tuple[str, ...] = ()
    if enable_memory:
        memory_service = build_memory_service(
            settings.memory,
            project_path=canonical_project,
            worktree_path=checkout,
            read_only=memory_read_only,
        )
        memory_context = MemoryContextBuilder(
            memory_service,
            session_id=str(session_key or session_id),
        )
        if memory_read_only:
            # Plan 10.6.6: a read-only session retrieves; it counts no session,
            # syncs nothing, and schedules no maintenance. Plan D11 also hides
            # another session's unconfirmed notes from it.
            memory_context.record_usage = False
            memory_context.allow_pending = False
        else:
            try:
                memory_service.note_session(str(session_key or session_id))
            except Exception:  # noqa: BLE001 - counting never blocks a session
                pass
            if getattr(settings.memory, "repo_sync_on_start", False):
                # Plan 8.1 and 12: scan changed fact files and recheck sources at
                # session start. A broken fact file must never block the session.
                try:
                    sync_report = memory_service.sync_repo()
                    repo_conflicts = tuple(sync_report.get("conflicts") or ())
                except Exception:  # noqa: BLE001
                    pass
            try:
                from unboundcode.memstore.worker import enqueue_maintenance

                enqueue_maintenance(memory_service)
            except Exception:  # noqa: BLE001 - scheduling never blocks a session
                pass

    from unboundcode.usage import get_usage_tracker

    return AgentRuntime(
        settings=settings,
        project_path=checkout,
        worktree_path=checkout,
        canonical_project_path=canonical_project,
        project_id=project_key,
        conversation_id=session_id,
        session_store=session_store,
        conv_session=conv_session,
        session_key=session_key,
        memory_service=memory_service,
        memory_context=memory_context,
        capability_set=CapabilitySet(profile),
        usage_tracker=get_usage_tracker(),
        interactive=bool(interactive),
        enable_memory=bool(enable_memory),
        repo_conflicts=repo_conflicts,
    )


__all__ = ["AgentRuntime", "build_agent_runtime", "build_memory_service"]

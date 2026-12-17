"""Multi-agent swarm orchestrator.

The planner decomposes a task. Independent ready subtasks run in separate
worktrees (or serially under one checkout lock when worktrees are unavailable),
and only the integration worktree receives merges. The user's checkout is not
touched until the optional final merge.
"""

from __future__ import annotations

import asyncio
import io
import json
import sys
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from unboundcode.autonomous.swarm_models import (
    DISABLEABLE_ROLES,
    ModelChoice,
    build_provider,
)
from unboundcode.autonomous.workspaces import (
    MergeOutcome,
    SerializedWorkspaces,
    WorkerReport,
    WorktreeWorkspaces,
)
from unboundcode.config import Settings, get_settings
from unboundcode.reasoning import (
    effort_label,
    normalize_effort,
    supports_effort_level,
)
from unboundcode.worktrees.lock import CheckoutBusy, CheckoutLock
from unboundcode.worktrees.manager import WorktreeError, WorktreeManager
from unboundcode.worktrees.paths import (
    canonical_checkout_root,
    canonical_project_root,
    is_within,
    path_key,
    rel_path,
    safe_rel_path,
)


def _console() -> Console:
    """Keep piped output from crashing on characters it cannot encode."""
    stream = sys.stdout
    if stream is None:
        return Console()
    encoding = (getattr(stream, "encoding", "") or "").replace("-", "").lower()
    if encoding in ("utf8", "utf_8"):
        return Console(file=stream)
    try:
        if stream.isatty():
            return Console()
        return Console(
            file=io.TextIOWrapper(
                stream.buffer,
                encoding="utf-8",
                errors="replace",
                line_buffering=True,
            )
        )
    except (AttributeError, OSError, ValueError):
        return Console()


console = _console()


class AgentRole(str, Enum):
    PLANNER = "planner"
    CODER = "coder"
    TESTER = "tester"
    REVIEWER = "reviewer"
    DEBUGGER = "debugger"
    DOCUMENTER = "documenter"
    DEVOPS = "devops"
    RESEARCHER = "researcher"
    MERGER = "merger"


class SubtaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    MERGE_FAILED = "merge_failed"


@dataclass
class SwarmSubtask:
    subtask_id: str = field(default_factory=lambda: str(uuid.uuid4())[:6])
    description: str = ""
    role: AgentRole = AgentRole.CODER
    status: SubtaskStatus = SubtaskStatus.PENDING
    depends_on: list[str] = field(default_factory=list)
    planner_repaired: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    failure_kind: str | None = None
    result: str | None = None
    error: str | None = None
    files_modified: list[str] = field(default_factory=list)
    worktree_path: str = ""
    branch: str = ""
    started_at: float | None = None
    completed_at: float | None = None

    def is_ready(self, completed_ids: set[str]) -> bool:
        return all(dep in completed_ids for dep in self.depends_on)


@dataclass
class SwarmTask:
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    subtasks: list[SwarmSubtask] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)


@dataclass
class SwarmResult:
    task_id: str
    success: bool
    summary: str
    subtask_results: list[dict[str, Any]] = field(default_factory=list)
    files_modified: list[str] = field(default_factory=list)
    total_time: float = 0.0
    total_cost: float = 0.0
    agents_used: int = 0
    worktrees: list[str] = field(default_factory=list)
    branches: list[str] = field(default_factory=list)
    merge_state: str = ""
    integration_branch: str = ""
    mode: str = ""
    error: str = ""
    merge_code: str = ""
    conflict_paths: list[str] = field(default_factory=list)
    merge_command: str = ""
    merge_order: list[str] = field(default_factory=list)
    model_plan: list[dict[str, Any]] = field(default_factory=list)
    model_plan_notes: list[str] = field(default_factory=list)


# Fixed prompts per role. The planner has no entry: its prompt is built per run
# by ``planner_prompt`` so it can name and reason about the enabled roles.
ROLE_PROMPTS: dict[AgentRole, str] = {
    AgentRole.CODER: """You are a focused Coding Agent in a multi-agent swarm.
Your job is to implement EXACTLY what is described in your task.
- Read existing code before writing
- Follow the project's existing style
- Write clean, well-documented code
- Don't over-engineer — do exactly what's asked""",
    AgentRole.TESTER: """You are a Testing Agent in a multi-agent swarm.
Your job is to write and run tests for the code.
- Write comprehensive unit tests (pytest style)
- Cover edge cases and error paths
- Run tests and report results
- If tests fail, report what failed and why""",
    AgentRole.REVIEWER: """You are a Code Review Agent in a multi-agent swarm.
Review the work done by other agents.
- Check for bugs, security issues, and performance problems
- Verify the implementation matches the requirements
- Check test coverage
- Suggest improvements (be specific)
If everything looks good, say APPROVED. If not, list specific issues.""",
    AgentRole.DEBUGGER: """You are a Debugger Agent in a multi-agent swarm.
Your job is to investigate and fix bugs.
- Be systematic in your investigation
- Check logs, traces, and error messages
- Fix the root cause, not just symptoms
- Verify your fix doesn't break other things""",
    AgentRole.DOCUMENTER: """You are a Documentation Agent in a multi-agent swarm.
Write clear, helpful documentation for the code.
- Add/update docstrings
- Update README if needed
- Document public APIs
- Include usage examples""",
    AgentRole.RESEARCHER: """You are a Research Agent in a multi-agent swarm.
Your job is to investigate and gather information.
- Read relevant code files
- Understand the codebase structure
- Find relevant patterns and conventions
- Report your findings clearly so other agents can use them""",
    AgentRole.MERGER: """You are a Merge Agent. Resolve only the listed conflicted files in the integration
worktree. Do not modify any other path. Remove conflict markers and preserve both sides' intent.""",
}


# Roles the planner may assign subtasks to. Planner and merger run as phases,
# so they are not in this list.
WORKER_ROLES: tuple[AgentRole, ...] = (
    AgentRole.CODER,
    AgentRole.TESTER,
    AgentRole.DEBUGGER,
    AgentRole.DOCUMENTER,
    AgentRole.DEVOPS,
    AgentRole.RESEARCHER,
    AgentRole.REVIEWER,
)


def planner_prompt(enabled_roles: list[AgentRole], max_parallel: int) -> str:
    """System prompt for the planner, limited to the roles enabled for this run.

    The planner decides the subtask graph; the orchestrator validates it and
    executes it. Naming only the enabled roles keeps a disabled specialist from
    appearing in the plan in the first place (the orchestrator still remaps it
    as a safety net).
    """
    roles = ", ".join(role.value for role in enabled_roles)
    return f"""You are a Task Planner Agent in a multi-agent swarm. Your ONLY job is
to decide the workflow: which subtasks exist, which available role performs
each one, and what must finish before what. Output a JSON array of subtasks.

Available roles for this run: {roles}
Up to {max_parallel} subtasks can run in parallel.

Each subtask has:
- "description": a self-contained instruction with file paths and acceptance criteria
- "role": exactly one of the available roles above
- "depends_on": array of earlier subtask indices (0-based) that must complete first

Rules:
- Use only the available roles. Never invent a role, never use planner or
  merger as a subtask role, and never use a role that is not listed above.
- Choose the smallest number of subtasks that still lets independent work run
  in parallel. Prefer 2-6 subtasks unless the task is clearly larger.
- Decide the flow yourself: research and reading before code changes;
  implementation before the tests that cover it; tests and implementation
  before review. Independent subtasks get "depends_on": [] so they can run at
  the same time.
- Only add a dependency when the later subtask genuinely needs the earlier
  result. Never create a cycle, never depend on yourself, and never depend on
  a later index.
- If a role is not in the available list, fold its work into the closest
  available role: missing debugger -> coder or tester fixes the bug; missing
  devops -> coder handles build and config changes; missing documenter ->
  coder updates the docs; missing researcher -> coder reads the code first.
- Workers cannot talk to each other. Each worker sees only its own subtask
  plus a short summary of completed dependencies, so include the context it
  needs in the description.
- Add a review subtask at the end when "reviewer" is available and the change
  is non-trivial.

Respond ONLY with the JSON array. No prose and no markdown fences."""


class PlanCycle(RuntimeError):
    pass


class SwarmOrchestrator:
    """Coordinate a swarm through isolated workspaces."""

    def __init__(
        self,
        project_path: Path | None = None,
        max_parallel: int = 3,
        enable_review: bool = True,
        max_subtask_iterations: int = 15,
        *,
        provider_factory: Callable[[], Any] | None = None,
        base: str | None = None,
        isolate: bool = True,
        merge_to_main: bool | None = None,
        quiet: bool = False,
        settings: Settings | None = None,
        worktree_config: Any | None = None,
        merge_timeout_seconds: float = 600.0,
        role_models: dict[str, ModelChoice] | None = None,
        disabled_roles: Iterable[str] | None = None,
        auto_roles: Iterable[str] | None = None,
        default_effort: str = "",
        canonical_project_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.project_path = Path(project_path or Path.cwd())
        # Memory/checkpoint identity of every worker. A swarm launched from
        # an isolated session runs in the hidden workspace repo, which
        # canonicalizes to itself; the caller passes the canonical main root
        # so workers still share the project's memory namespace.
        if canonical_project_path is not None:
            self.canonical_project_path = Path(canonical_project_path)
        else:
            try:
                self.canonical_project_path = canonical_project_root(self.project_path)
            except Exception:  # noqa: BLE001 - keep the invoked path as the key
                self.canonical_project_path = self.project_path
        self.max_parallel = max(1, int(max_parallel))
        self.enable_review = enable_review
        self.max_subtask_iterations = max(1, int(max_subtask_iterations))
        self.provider_factory = provider_factory
        self.base = base
        self.isolate = isolate
        self.config = worktree_config or self.settings.worktree
        self.merge_to_main = (
            bool(self.config.merge_to_main) if merge_to_main is None else merge_to_main
        )
        self.quiet = quiet
        self._manager: WorktreeManager | None = None
        self.workspace: Any | None = None
        self.workspace_reason = ""
        self.swarm_id = ""
        self._merge_lock = asyncio.Lock()
        self._worktree_lock = asyncio.Lock()
        self._merge_order: list[str] = []
        self.merge_timeout_seconds = max(0.01, float(merge_timeout_seconds))
        self._merge_code = ""
        self._merge_conflicts: list[str] = []
        # Role name -> model picked with /swarm-models. A role without a pick uses the
        # default model. provider_factory, when set, overrides these (tests, embedding).
        self.role_models: dict[str, ModelChoice] = dict(role_models or {})
        # Roles the user disabled with /swarm-models. Only DISABLEABLE_ROLES
        # can be turned off; a structural role that arrives here (programmatic
        # caller, stale state) is ignored so every plan keeps its core roles.
        self.disabled_roles: set[AgentRole] = set()
        for name in disabled_roles or ():
            try:
                role = AgentRole(str(name).lower())
            except ValueError:
                continue
            if role.value in DISABLEABLE_ROLES:
                self.disabled_roles.add(role)
        # Roles set to Best with /swarm-models. Resolved once at the start of
        # execute(); an explicit pick always wins over an auto role.
        self.auto_roles: set[AgentRole] = set()
        for name in auto_roles or ():
            try:
                role = AgentRole(str(name).lower())
            except ValueError:
                continue
            if role not in self.disabled_roles:
                self.auto_roles.add(role)
        self.auto_roles = {
            role for role in self.auto_roles if role.value not in self.role_models
        }
        # Resolved Best assignments for one run. Kept separate from
        # ``role_models`` (the user's pins) so a resolved Best model never
        # becomes a pin: reusing this orchestrator re-resolves Best roles
        # instead of treating last run's answer as an explicit pick.
        self._resolved_role_models: dict[str, Any] = {}
        self._model_plan_notes: list[str] = []
        self._model_plan_rows: list[dict[str, Any]] = []
        # Effort for roles that use the terminal's default model. Roles with a
        # pin or a Best resolution carry their own effort in the choice.
        self.default_effort = normalize_effort(default_effort) or ""

    # ── Public entry point ──────────────────────────────────────────────────

    async def execute(self, task_description: str) -> SwarmResult:
        start = time.time()
        self._resolved_role_models = {}
        self._model_plan_notes = []
        self._model_plan_rows = []
        self._merge_order = []
        self._merge_code = ""
        self._merge_conflicts = []
        swarm_id = "sw_" + uuid.uuid4().hex[:8]
        self.swarm_id = swarm_id
        task = SwarmTask(description=task_description)
        self._say(Panel(
            f"[bold cyan]Swarm Task:[/bold cyan] {task_description}",
            title="🐝 Swarm Orchestrator",
            border_style="cyan",
        ))

        # Resolve Best roles and audit pins even when no role is on Best: a
        # pinned model whose key disappeared must show its no-key warning.
        if self.auto_roles or self.role_models:
            await self._resolve_models(task_description)
        if self.disabled_roles:
            names = ", ".join(
                role.value for role in AgentRole if role in self.disabled_roles
            )
            self._say(f"[dim]Disabled roles: {names}[/dim]")
        if not self._enabled_worker_roles():
            return self._result(
                task,
                start,
                success=False,
                error=(
                    "NO_AGENTS_ENABLED: every worker role is disabled "
                    "for this swarm"
                ),
                agents_used=0,
            )

        self._say("\n[bold]Phase 1: Planning[/bold]")
        subtasks = await self._plan(task_description)
        task.subtasks = subtasks
        try:
            self._validate_plan(subtasks)
        except PlanCycle as error:
            return self._result(
                task, start, success=False, error=f"PLAN_CYCLE: {error}",
                agents_used=1,
            )

        table = Table(title="Execution Plan")
        table.add_column("#", style="dim")
        table.add_column("Role", style="cyan")
        table.add_column("Task")
        table.add_column("Depends On", style="dim")
        for st in subtasks:
            table.add_row(
                st.subtask_id, st.role.value, st.description[:70],
                ", ".join(st.depends_on) or "-",
            )
        self._say(table)

        self._say("\n[bold]Phase 2: Executing[/bold]")
        workspace, reason = await self._make_workspace(swarm_id)
        self.workspace = workspace
        self.workspace_reason = reason
        if workspace is None:
            return self._result(
                task, start, success=False,
                error=f"WORKTREES_UNAVAILABLE: {reason}",
                agents_used=1,
            )

        merge_state = "failed"
        try:
            try:
                await workspace.setup(swarm_id, base=self.base)
            except CheckoutBusy as error:
                # §W19: naming the holder is more useful than a traceback, and
                # no workspace was created.
                return self._result(
                    task,
                    start,
                    success=False,
                    error=f"WORKTREE_BUSY: {error}",
                    agents_used=1,
                )
            except Exception as error:  # noqa: BLE001
                code = str(getattr(error, "code", "") or "")
                if (
                    workspace.mode == "worktree"
                    and code in ("WORKTREE_CREATE_FAILED", "SUBMODULE_FAILED")
                ):
                    # §W1: serialized mode always refuses a base revision, so
                    # falling back here would raise instead of returning a
                    # result. The caller gets the worktree failure.
                    if self.base:
                        return self._result(
                            task,
                            start,
                            success=False,
                            error=f"WORKTREE_CREATE_FAILED: {error}",
                            agents_used=1,
                        )
                    await workspace.cleanup(remove_integration=True)
                    self._say(
                        "[yellow]Worktree creation failed; falling back to "
                        f"serialized mode: {error}[/yellow]"
                    )
                    workspace = SerializedWorkspaces(
                        self.project_path, self.settings,
                        keep_failed=bool(self.config.keep_failed),
                    )
                    self.workspace = workspace
                    try:
                        await workspace.setup(swarm_id, base=self.base)
                    except CheckoutBusy as busy:
                        return self._result(
                            task,
                            start,
                            success=False,
                            error=f"WORKTREE_BUSY: {busy}",
                            agents_used=1,
                        )
                    self.workspace_reason = f"worktree setup failed: {error}"
                elif workspace.mode == "worktree":
                    # §W1: a deliberate refusal (CHECKOUT_UNMERGED,
                    # REV_PARSE_FAILED, WORKTREES_UNAVAILABLE) must not fall
                    # back to writing inside the user's checkout.
                    return self._result(
                        task,
                        start,
                        success=False,
                        error=f"{code or 'WORKSPACE_SETUP_FAILED'}: {error}",
                        agents_used=1,
                    )
                else:
                    return self._result(
                        task,
                        start,
                        success=False,
                        error=f"{code or 'WORKSPACE_SETUP_FAILED'}: {error}",
                        agents_used=1,
                    )

            await self._run_loop(task, workspace, task_description)
            review = None
            if self._review_enabled() and any(
                st.status == SubtaskStatus.COMPLETED for st in subtasks
            ):
                self._say("\n[bold]Phase 3: Review[/bold]")
                review = await self._review(task_description, subtasks, workspace)
                self._say(f"  [dim]{(review or '')[:150]}[/dim]")

            merge_state = await self._finalize(task, workspace)
            result = self._result(
                task, start,
                success=all(st.status == SubtaskStatus.COMPLETED for st in subtasks)
                and merge_state not in ("conflict", "failed"),
                agents_used=sum(
                    1 for st in subtasks if st.started_at is not None
                ),
            )
            result.merge_state = merge_state
            result.mode = workspace.mode
            result.integration_branch = getattr(workspace, "integration_branch", "") or ""
            result.merge_code = self._merge_code
            result.conflict_paths = list(self._merge_conflicts)
            if self._merge_code == "MAIN_MERGE_CONFLICT":
                paths = ", ".join(self._merge_conflicts)
                result.error = "MAIN_MERGE_CONFLICT" + (f": {paths}" if paths else "")
            record = getattr(workspace, "record", None)
            if (
                result.integration_branch
                and merge_state != "clean"
                and record is not None
            ):
                result.merge_command = (
                    f'git -C "{record.checkout_path}" merge --no-ff '
                    f"{record.integration_branch}"
                )
            result.worktrees = self._workspace_paths(workspace)
            result.branches = self._workspace_branches(workspace)
            if review:
                result.summary += f"\nReview: {review[:500]}"
                result.subtask_results.append(
                    {"role": "reviewer", "description": "swarm review", "status": "completed",
                     "result": review[:1000], "error": None}
                )
            return result
        finally:
            try:
                all_completed = all(
                    st.status == SubtaskStatus.COMPLETED for st in subtasks
                )
                # §4.6: a clean final merge removes everything; `--no-merge`,
                # a dirty checkout, or a changed branch removes the worktrees
                # but keeps the integration branch for the documented merge
                # command. Conflicts and failures keep the integration
                # worktree for inspection.
                remove_integration = (
                    workspace.mode == "worktree"
                    and all_completed
                    and merge_state
                    in (
                        "clean",
                        "integration_only",
                        "checkout_dirty",
                        "checkout_changed",
                        "checkout_busy",
                    )
                )
                # §W7: a clean merge leaves excluded files (and submodules) in
                # the integration worktree, which git only removes with
                # --force; the content is already in the checkout.
                force_integration = remove_integration
                keep_tasks = (
                    {
                        st.subtask_id for st in subtasks
                        if st.status != SubtaskStatus.COMPLETED
                    }
                    if self.config.keep_failed else set()
                )
                await workspace.cleanup(
                    remove_integration=remove_integration,
                    keep_tasks=keep_tasks,
                    force_integration=force_integration,
                )
            except Exception:
                pass

    # ── Planning and validation ─────────────────────────────────────────────

    async def _resolve_models(self, task_description: str) -> None:
        """Resolve Best roles once, before any agent is built.

        Resolution failure is not a swarm failure: the existing role models
        stay in place and a note is printed.
        """
        from unboundcode.autonomous.swarm_model_plan import resolve_model_plan

        try:
            plan = await resolve_model_plan(
                task_description=task_description,
                auto_roles=[role.value for role in self.auto_roles],
                pinned=dict(self.role_models),
                disabled=[role.value for role in self.disabled_roles],
                settings=self.settings,
                provider_factory=self.provider_factory,
            )
        except Exception as error:  # noqa: BLE001 - never fail the run for this
            self._say(f"[yellow]MODEL_SELECTION_FAILED: {error}[/yellow]")
            return

        self._resolved_role_models = plan.assignments
        self._model_plan_notes = list(plan.notes)
        self._model_plan_rows = [
            {
                "role": row.role,
                "model": row.choice.model_id,
                "provider": row.choice.provider_name,
                "tier": row.tier,
                "source": row.source,
                "note": row.note,
                "effort": row.choice.effort,
            }
            for row in plan.planned
        ]
        for note in plan.notes:
            self._say(f"[yellow]{note}[/yellow]")
        if plan.planned:
            table = Table(title="Model plan")
            table.add_column("Role", style="cyan")
            table.add_column("Model")
            table.add_column("Provider", style="dim")
            table.add_column("Tier", style="dim")
            table.add_column("Effort", style="dim")
            table.add_column("Source", style="dim")
            for row in plan.planned:
                table.add_row(
                    row.role,
                    row.choice.model_id,
                    row.choice.provider_name,
                    f"T{row.tier}" if row.tier is not None else "-",
                    effort_label(row.choice.effort),
                    row.source,
                )
            self._say(table)

    async def _plan(self, task_description: str) -> list[SwarmSubtask]:
        enabled = self._enabled_worker_roles()
        fallback = self._fallback_worker_role() or AgentRole.CODER
        if AgentRole.PLANNER in self.disabled_roles:
            return [
                SwarmSubtask(
                    subtask_id="0", description=task_description, role=fallback
                )
            ]
        planner = self._make_agent(
            AgentRole.PLANNER,
            self.project_path,
            max_iterations=5,
            system_prompt=planner_prompt(enabled, self.max_parallel),
        )
        try:
            response = await planner.run(
                f"Break this task into subtasks:\n\n{task_description}\n\n"
                f"Project: {self.project_path}\n"
                f"Enabled roles: {', '.join(role.value for role in enabled)}\n"
                "Respond with ONLY a JSON array."
            )
        except Exception:
            return [
                SwarmSubtask(
                    subtask_id="0", description=task_description, role=fallback
                )
            ]
        try:
            start = response.find("[")
            end = response.rfind("]") + 1
            data = json.loads(response[start:end] if start >= 0 and end > start else response)
        except Exception:
            return [
                SwarmSubtask(
                    subtask_id="0", description=task_description, role=fallback
                )
            ]
        subtasks: list[SwarmSubtask] = []
        for index, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            role_name = str(item.get("role", "coder")).lower()
            try:
                role = AgentRole(role_name)
            except ValueError:
                role = AgentRole.CODER
            if role in self.disabled_roles or role not in WORKER_ROLES:
                # Disabled roles remap to an enabled worker. So do the phase
                # roles (planner/merger): they run as orchestrator phases,
                # never as subtasks, whatever the planner emitted.
                role = self._fallback_worker_role() or AgentRole.CODER
            deps = []
            for dep in item.get("depends_on", []) or []:
                if isinstance(dep, int):
                    deps.append(str(dep))
                elif isinstance(dep, str) and dep.isdigit():
                    deps.append(dep)
            subtasks.append(
                SwarmSubtask(
                    subtask_id=str(index),
                    description=str(item.get("description", "")),
                    role=role,
                    depends_on=deps,
                )
            )
        return subtasks or [
            SwarmSubtask(subtask_id="0", description=task_description, role=fallback)
        ]

    def _validate_plan(self, subtasks: list[SwarmSubtask]) -> None:
        ids = {st.subtask_id for st in subtasks}
        for st in subtasks:
            repaired: list[str] = []
            clean: list[str] = []
            for dep in st.depends_on:
                if dep == st.subtask_id or dep not in ids:
                    repaired.append(dep)
                    continue
                clean.append(dep)
            st.depends_on = clean
            st.planner_repaired = repaired
        # Kahn's algorithm; no worktree exists yet, so a cycle is cheap to reject.
        indegree = {st.subtask_id: len(st.depends_on) for st in subtasks}
        children: dict[str, list[str]] = {st.subtask_id: [] for st in subtasks}
        by_id = {st.subtask_id: st for st in subtasks}
        for st in subtasks:
            for dep in st.depends_on:
                children[dep].append(st.subtask_id)
        ready = [stid for stid, count in indegree.items() if count == 0]
        visited = 0
        while ready:
            stid = ready.pop()
            visited += 1
            for child in children[stid]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(subtasks):
            cycle = sorted(stid for stid, count in indegree.items() if count > 0)
            raise PlanCycle(", ".join(cycle))

    # ── Execution loop ──────────────────────────────────────────────────────

    async def _run_loop(
        self, task: SwarmTask, workspace: Any, task_description: str
    ) -> None:
        """Run ready subtasks, never outliving the workspace that owns them.

        §W4: cancelling this loop must cancel its workers before the caller's
        cleanup releases the serialized lock or removes the worktrees. A
        worker left running writes with the inherited lock bypass and no lock
        at all.
        """
        completed: set[str] = set()
        running: dict[str, asyncio.Task] = {}
        try:
            await self._run_tasks(
                task, workspace, task_description, completed, running
            )
        finally:
            cancelled = [item for item in running.values() if not item.done()]
            for item in cancelled:
                item.cancel()
            if cancelled:
                await asyncio.gather(*cancelled, return_exceptions=True)
            for st in task.subtasks:
                if st.status != SubtaskStatus.RUNNING:
                    continue
                st.status = SubtaskStatus.FAILED
                st.failure_kind = "cancelled"
                st.error = "swarm cancelled"
                st.completed_at = time.time()
                if workspace.mode == "serialized":
                    # §W4: a cancelled task must not leave its writes behind
                    # for the next task (or the user) to find.
                    try:
                        # §W10: a serialized restore writes the whole turn
                        # back to disk; keep it off the event loop.
                        await asyncio.to_thread(
                            workspace.restore_task, st.subtask_id
                        )
                    except Exception:
                        pass

    async def _run_tasks(
        self,
        task: SwarmTask,
        workspace: Any,
        task_description: str,
        completed: set[str],
        running: dict[str, asyncio.Task],
    ) -> None:
        while any(
            st.status in (SubtaskStatus.PENDING, SubtaskStatus.RUNNING)
            for st in task.subtasks
        ):
            ready = [
                st for st in task.subtasks
                if st.status == SubtaskStatus.PENDING and st.is_ready(completed)
            ]
            limit = 1 if workspace.mode == "serialized" else self.max_parallel
            while ready and len(running) < limit:
                st = ready.pop(0)
                st.status = SubtaskStatus.RUNNING
                st.started_at = time.time()
                self._say(
                    f"  [cyan]▶[/cyan] [{st.role.value}] {st.description[:60]}..."
                )
                running[st.subtask_id] = asyncio.create_task(
                    self._run_task(st, workspace, task, task_description)
                )

            if not running:
                # Nothing running and nothing ready: every remaining PENDING is
                # behind a failed/cancelled dependency.
                for st in task.subtasks:
                    if st.status == SubtaskStatus.PENDING:
                        self._fail(st, "blocked_by_unavailable", "dependency failed")
                break

            done, _ = await asyncio.wait(
                running.values(), return_when=asyncio.FIRST_COMPLETED
            )
            for finished in done:
                st = next(
                    item for item in task.subtasks
                    if running.get(item.subtask_id) is finished
                )
                running.pop(st.subtask_id, None)
                try:
                    report, head, files, merge = await finished
                    st.files_modified = files
                    if merge.success:
                        st.status = SubtaskStatus.COMPLETED
                        st.result = report.text
                        st.completed_at = time.time()
                        completed.add(st.subtask_id)
                        self._say(f"  [green]✓[/green] [{st.role.value}] Done")
                    else:
                        st.status = SubtaskStatus.MERGE_FAILED
                        st.error = merge.error or "merge failed"
                        st.failure_kind = merge.code or "merge_failed"
                        self._say(
                            f"  [red]✗[/red] [{st.role.value}] {st.failure_kind}"
                        )
                        self._fail_dependents(task, st)
                except Exception as error:  # noqa: BLE001
                    st.status = SubtaskStatus.FAILED
                    st.error = f"{type(error).__name__}: {error}"
                    st.failure_kind = (
                        error.code
                        if isinstance(error, WorktreeError)
                        else "worker_failed"
                    )
                    st.completed_at = time.time()
                    self._say(f"  [red]✗[/red] [{st.role.value}] {st.error[:100]}")
                    if workspace.mode == "serialized":
                        try:
                            await asyncio.to_thread(
                                workspace.restore_task, st.subtask_id
                            )
                        except Exception:
                            pass
                    self._fail_dependents(task, st)

    async def _run_task(
        self,
        st: SwarmSubtask,
        workspace: Any,
        task: SwarmTask,
        parent_task: str,
    ) -> tuple[WorkerReport, str | None, list[str], MergeOutcome]:
        async with self._worktree_lock:
            path = await asyncio.to_thread(workspace.create_task, st.subtask_id)
        st.worktree_path = str(path)
        task_record = getattr(workspace, "tasks", {}).get(st.subtask_id)
        if task_record is not None:
            st.branch = task_record.branch
        by_id = {item.subtask_id: item for item in task.subtasks}
        dependency_summary = "\n".join(
            f"- {by_id[dep].subtask_id}: {by_id[dep].description[:100]}: "
            f"{(by_id[dep].result or '')[:300]} "
            f"[files: {', '.join(by_id[dep].files_modified[:10]) or '-'}]"
            for dep in st.depends_on if dep in by_id
        )
        report = await asyncio.wait_for(
            self._execute_subtask(st, path, parent_task, dependency_summary),
            timeout=self.config.task_timeout_seconds,
        )
        if report.error:
            raise RuntimeError(report.error)
        head = await asyncio.to_thread(
            workspace.commit_task,
            st.subtask_id,
            f"swarm({st.subtask_id}): {st.description[:200]}",
            exclude=list(self.settings.checkpoint.exclude),
            denied=self._effective_denied_paths(),
        )
        files = await asyncio.to_thread(
            self._files_between, path, workspace, st.subtask_id, head
        )
        files = sorted(
            set(files) | set(self._relative_paths(report.touched_paths, path))
        )
        async with self._merge_lock:
            merge = await asyncio.to_thread(
                workspace.merge_task,
                st.subtask_id,
                head,
                f"merge({st.subtask_id}): {st.description[:200]}",
                merger=(
                    self._merger
                    if self._merger_enabled(workspace)
                    else None
                ),
            )
            if merge.success:
                self._merge_order.append(st.subtask_id)
        if workspace.mode == "worktree":
            # The registry state drives the §4.8 removal guard: only a merged
            # task can be removed without --force. A registry write failure
            # must not turn a successful merge into a failed task.
            try:
                # §W10: a registry write can wait up to 10 s for the file lock.
                await asyncio.to_thread(
                    workspace.manager.registry.update_task,
                    workspace.swarm_id,
                    st.subtask_id,
                    state="merged" if merge.success else "merge_failed",
                )
            except Exception:
                pass
        return report, head, files, merge

    async def _execute_subtask(
        self,
        st: SwarmSubtask,
        path: Path,
        parent_task: str,
        dependency_summary: str,
    ) -> WorkerReport:
        agent = self._make_agent(
            st.role,
            path,
            max_iterations=self.max_subtask_iterations,
            security_profile="swarm_worker",
            # §4: keep each worker's session mappable to its swarm task. The
            # plain form avoids the SessionKey agent-id parsing trap.
            conversation_id=(
                f"{self.swarm_id}.t{st.subtask_id}" if self.swarm_id else None
            ),
        )
        prompt = (
            f"PARENT TASK: {parent_task}\n\n"
            f"YOUR SUBTASK: {st.description}\n\n"
            f"{('COMPLETED DEPENDENCIES:' + chr(10) + dependency_summary) if dependency_summary else ''}\n"
            "Complete this subtask. Be focused and efficient."
        )
        started = time.time()
        session = str(getattr(agent, "conversation_id", "") or "")
        recorder = getattr(agent.tool_executor, "_checkpoint_recorder", None)
        try:
            text = await agent.run(prompt)
        except asyncio.CancelledError:
            # §W6: a cancelled worker can leave its checkpoint batch open, so
            # no manifest exists and restore_task cannot rewind the turn.
            if self.workspace is not None and self.workspace.mode == "serialized":
                await self._close_worker_batch(agent)
            raise
        except Exception as error:  # noqa: BLE001
            if self.workspace is not None and self.workspace.mode == "serialized":
                await self._close_worker_batch(agent)
            return WorkerReport(
                error=f"{type(error).__name__}: {error}",
                session_key=session,
                turn_id=getattr(recorder, "turn_id", ""),
            )
        finally:
            # A timeout raises CancelledError, which is not an Exception. The
            # finally block records the worker's checkpoints anyway, so a
            # timed-out or cancelled task can be restored.
            if self.workspace is not None and self.workspace.mode == "serialized":
                try:
                    self.workspace.record_turn_checkpoints(
                        st.subtask_id, session, started
                    )
                except Exception:
                    pass
        # The loop reports provider failures as reply text ("Error: ...")
        # instead of raising. Without this check the subtask "completes"
        # having done nothing and the run reports false success (observed
        # live: every call 402'd, subtasks Done, tests still failing).
        turn_error = getattr(agent, "last_turn_error", None)
        if turn_error:
            return WorkerReport(
                error=f"provider_error: {turn_error}",
                session_key=session,
                turn_id=getattr(recorder, "turn_id", ""),
            )
        touched = list(getattr(agent, "_files_modified_this_task", []))
        return WorkerReport(
            text=text,
            touched_paths=touched,
            session_key=session,
            turn_id=getattr(recorder, "turn_id", ""),
        )

    @staticmethod
    async def _close_worker_batch(agent: Any) -> None:
        """Close a worker's open checkpoint batch after an error or cancel.

        §W6: the agent's tool-result generator normally closes the batch, but
        an exception or cancellation can skip it. Without a manifest the
        already-applied writes cannot be restored by ``restore_task``; the
        normal cancellation path closes the batch explicitly.
        """
        executor = getattr(agent, "tool_executor", None)
        if executor is None:
            return
        try:
            await executor.end_batch()
        except Exception:
            pass

    # ── Workspaces and merge ────────────────────────────────────────────────

    async def _make_workspace(self, swarm_id: str) -> tuple[Any | None, str]:
        if not self.isolate or not self.config.enabled:
            return (
                SerializedWorkspaces(
                    self.project_path, self.settings,
                    keep_failed=bool(self.config.keep_failed),
                ),
                "isolation disabled",
            )
        # §W10: constructing the manager runs `prune()` and `probe()` shells
        # out to git; both must stay off the event loop.
        manager = await asyncio.to_thread(
            WorktreeManager,
            self.project_path,
            config=self.config,
            settings=self.settings,
        )
        availability = await asyncio.to_thread(manager.probe)
        if not availability.available:
            self._say(
                f"[yellow]WORKTREES_UNAVAILABLE: {availability.reason}; "
                "using serialized mode[/yellow]"
            )
            return (
                SerializedWorkspaces(
                    self.project_path, self.settings,
                    keep_failed=bool(self.config.keep_failed),
                ),
                availability.reason,
            )
        self._manager = manager
        return (
            WorktreeWorkspaces(
                manager,
                merge_files=self.config.max_merge_files,
                merge_bytes=self.config.max_merge_bytes,
            ),
            "",
        )

    async def _finalize(self, task: SwarmTask, workspace: Any) -> str:
        if workspace.mode != "worktree":
            return "serialized"
        if not all(st.status == SubtaskStatus.COMPLETED for st in task.subtasks):
            return "failed"
        if not self.merge_to_main:
            return "integration_only"
        record = getattr(workspace, "record", None)
        if record is None:
            return "failed"
        checkout = Path(record.checkout_path)
        # §W5: an interactive session or daemon job on the same checkout can
        # write between the "is it clean" check and the merge. The task
        # worktrees use different locks, so this cannot deadlock with them.
        # §W10: the lock constructor canonicalizes the checkout with git.
        lock = await asyncio.to_thread(
            CheckoutLock,
            checkout,
            timeout=self.config.lock_timeout_seconds,
            lock_dir=Path(self.settings.config_dir) / "locks",
            purpose=f"swarm {record.swarm_id} final merge",
        )
        try:
            await lock.acquire()
        except CheckoutBusy as error:
            self._say(
                f"[yellow]WORKTREE_BUSY: {error}; skipping the final merge[/yellow]"
            )
            return "checkout_busy"
        try:
            # §W10: the clean check and the merge shell out to git; keep them
            # off the event loop while the checkout lock is held.
            return await asyncio.to_thread(self._merge_checkout, checkout, record)
        finally:
            await lock.release()

    def _merge_checkout(self, checkout: Path, record: Any) -> str:
        status = a_git(checkout, "status", "--porcelain", "--untracked-files=normal")
        branch = a_git(checkout, "symbolic-ref", "--short", "HEAD")
        if status.returncode != 0 or status.stdout.strip():
            self._say("[yellow]Main checkout is dirty; skipping the final merge[/yellow]")
            return "checkout_dirty"
        if branch.returncode != 0 or branch.stdout.strip() != record.checkout_branch:
            self._say("[yellow]Main checkout branch changed; skipping the final merge[/yellow]")
            return "checkout_changed"
        merged = a_git(checkout, "merge", "--no-ff", record.integration_branch)
        if merged.returncode != 0:
            conflicts = a_git(
                checkout, "diff", "--name-only", "--diff-filter=U"
            )
            self._merge_code = "MAIN_MERGE_CONFLICT"
            self._merge_conflicts = [
                line.strip()
                for line in conflicts.stdout.splitlines()
                if line.strip()
            ]
            a_git(checkout, "merge", "--abort")
            self._say("[red]MAIN_MERGE_CONFLICT; user checkout left untouched[/red]")
            return "conflict"
        return "clean"

    def _fail_dependents(self, task: SwarmTask, failed: SwarmSubtask) -> None:
        failed_ids = {failed.subtask_id}
        changed = True
        while changed:
            changed = False
            for st in task.subtasks:
                if st.status != SubtaskStatus.PENDING:
                    continue
                blocked = [dep for dep in st.depends_on if dep in failed_ids]
                if blocked:
                    self._fail(st, "dependency_failed", "dependency failed", blocked)
                    failed_ids.add(st.subtask_id)
                    changed = True

    @staticmethod
    def _fail(
        st: SwarmSubtask,
        kind: str,
        error: str,
        blocked_by: list[str] | None = None,
    ) -> None:
        st.status = SubtaskStatus.FAILED
        st.failure_kind = kind
        st.error = error
        st.blocked_by = blocked_by or []
        st.completed_at = time.time()

    # ── Agents and review ───────────────────────────────────────────────────

    def _effective_denied_paths(self) -> list[str]:
        """Denied globs that apply to a worker's commit.

        §W2: a worker runs under the ``swarm_worker`` sandbox profile, whose
        default deny list (``**/credentials*``, ``**/secret*``, ``**/.env``,
        ``**/*.key``, ...) is not part of the user's settings. Passing only the
        user's list let a worker commit a file the sandbox forbids.
        """
        from unboundcode.auth.policy import SandboxPolicy

        policy = SandboxPolicy.from_settings(
            self.settings, profile="swarm_worker"
        )
        return [*policy.denied_paths, *self.settings.checkpoint.exclude]

    def _settings_for(self, project_path: Path) -> Settings:
        """Substitute a worker checkout for the whitelisted main checkout.

        §4.4: when ``whitelist.paths`` allows the invoked checkout, a worker
        rooted at its task worktree must be allowed to write there. Only an
        entry that already allows the main checkout is replaced, so this never
        widens access.
        """
        settings = self.settings
        configured = list(getattr(settings.whitelist, "paths", []) or [])
        if not configured:
            return settings
        target = Path(project_path)
        roots: set[str] = set()
        try:
            roots.add(path_key(self.project_path))
            roots.add(path_key(canonical_checkout_root(self.project_path)))
            record = getattr(self.workspace, "record", None)
            if record is not None:
                roots.add(path_key(record.checkout_path))
            if path_key(target) in roots:
                return settings
        except OSError:
            return settings
        substituted: list[str] = []
        changed = False
        for entry in configured:
            try:
                key = path_key(entry)
                allows = key in roots or any(
                    is_within(root, entry) for root in roots
                )
            except OSError:
                allows = False
            if allows:
                substituted.append(str(target.resolve()))
                changed = True
            else:
                substituted.append(entry)
        if not changed:
            return settings
        clone = settings.model_copy(deep=True)
        clone.whitelist.paths = substituted
        return clone

    def _make_agent(
        self,
        role: AgentRole,
        project_path: Path,
        *,
        max_iterations: int = 15,
        security_profile: str = "developer",
        conversation_id: str | None = None,
        system_prompt: str | None = None,
    ):
        from unboundcode.agent.enhanced_loop import EnhancedAgentLoop

        provider = (
            self.provider_factory()
            if self.provider_factory is not None
            else self._provider_for_role(role)
        )
        role_prompt = system_prompt or ROLE_PROMPTS.get(
            role, ROLE_PROMPTS[AgentRole.CODER]
        )
        agent = EnhancedAgentLoop(
            provider=provider,
            settings=self._settings_for(project_path),
            system_prompt=(
                role_prompt
                + "\n\nCurrent working directory: {cwd}\n"
                "Home directory: {home}\nSession: {session_id}\n"
                "Security profile: {security_profile}\n"
                "Routing profile: {routing_profile}\n\n"
                "{bootstrap_context}\n{context_additions}\n{skills_context}\n"
            ),
            max_iterations=max_iterations,
            project_path=self.canonical_project_path,
            worktree_path=project_path,
            conversation_id=conversation_id,
            enable_memory=True,
            memory_read_only=True,  # Plan 10.6.6: workers retrieve, the orchestrator writes
            # §N8: keep worker sessions under the configured config dir, not
            # the user's home directory.
            sessions_dir=Path(self.settings.config_dir) / "sessions",
            security_profile=security_profile,
            enable_audit=False,
            interactive=False,
            # The model is fixed per role. Per-prompt routing would replace it.
            auto_route_model=False,
        )
        agent.approval_context.auto_approve_ask = True
        return agent

    def _merger(self, integration: Path, conflicts: list[str]) -> bool:
        """Synchronous merger callback used by WorktreeWorkspaces off-loop."""
        try:
            return asyncio.run(self._resolve_conflicts(integration, conflicts))
        except Exception:  # noqa: BLE001 - a failed merger is a normal outcome
            return False

    async def _resolve_conflicts(
        self, integration: Path, conflicts: list[str]
    ) -> bool:
        """Run a bounded merger agent inside the integration worktree.

        The child gate only allows the conflicted files and the tool list has
        no shell or git tool, so the agent cannot widen the write scope. The
        caller re-checks conflict markers and the index afterwards.
        """
        from unboundcode.agent.loop import AgentLoop
        from unboundcode.auth.capabilities import CapabilitySet
        from unboundcode.auth.gate import PermissionGate
        from unboundcode.auth.policy import PolicyEngine, SandboxPolicy
        from unboundcode.tools import get_default_tools

        if not conflicts:
            return False
        provider = (
            self.provider_factory()
            if self.provider_factory is not None
            else self._provider_for_role(AgentRole.MERGER)
        )
        # §4.6: scope both the gate and the child runtime to the exact
        # conflicted files, so pyops denies a write outside that set too.
        scoped_settings = self._settings_for(integration).model_copy(deep=True)
        scoped_settings.whitelist.paths = [
            str((integration / relative).resolve()) for relative in conflicts
        ]
        capabilities = CapabilitySet("developer")
        policy = SandboxPolicy.from_settings(scoped_settings)
        gate = PermissionGate(
            capabilities,
            PolicyEngine(
                capabilities=capabilities, policy=policy, base_path=integration
            ),
            settings=scoped_settings,
            project_path=str(integration),
        )
        allowed_tools = {
            "file_read",
            "file_stat",
            "file_write",
            "file_edit",
            "file_glob",
            "file_grep",
            "directory_list",
        }
        tools = [
            tool for tool in get_default_tools() if tool.name in allowed_tools
        ]
        agent = AgentLoop(
            provider=provider,
            tools=tools,
            max_iterations=8,
            project_path=self.canonical_project_path,
            worktree_path=integration,
            enable_memory=False,
            system_prompt=ROLE_PROMPTS[AgentRole.MERGER],
            permission_gate=gate,
            security_profile="developer",
            settings=scoped_settings,
            interactive=False,
        )
        agent.approval_context.auto_approve_ask = True
        try:
            await asyncio.wait_for(
                agent.run(
                    "Resolve the merge conflicts in this integration worktree.\n"
                    f"Conflicted files: {', '.join(conflicts)}\n\n"
                    "Edit only those files. Remove every conflict marker "
                    "(<<<<<<<, =======, >>>>>>>) and preserve both sides' intent. "
                    "Do not run shell or git commands. Stop when the files are resolved."
                ),
                timeout=self.merge_timeout_seconds,
            )
        except asyncio.TimeoutError:
            # §W20: a hung provider must not hold _merge_lock forever.
            return False
        return True

    def _enabled_worker_roles(self) -> list[AgentRole]:
        """Worker roles that are not disabled for this swarm."""
        return [role for role in WORKER_ROLES if role not in self.disabled_roles]

    def _fallback_worker_role(self) -> AgentRole | None:
        """The role a disabled-role subtask or a disabled planner falls back to."""
        enabled = self._enabled_worker_roles()
        if AgentRole.CODER in enabled:
            return AgentRole.CODER
        return enabled[0] if enabled else None

    def _review_enabled(self) -> bool:
        return self.enable_review and AgentRole.REVIEWER not in self.disabled_roles

    def _merger_enabled(self, workspace: Any) -> bool:
        return (
            self.config.merger_agent
            and AgentRole.MERGER not in self.disabled_roles
            and workspace.mode == "worktree"
        )

    def _default_provider(self):
        # The settings-derived default, built the same way as a pin. Bare
        # Provider() could name a different provider's model (its env-only
        # fallback) than the default the picker displayed.
        from unboundcode.autonomous.swarm_models import default_model_choice

        choice = default_model_choice(self.settings)
        if self.default_effort and supports_effort_level(
            choice.model_id, choice.provider_name, self.default_effort
        ):
            choice = ModelChoice(
                choice.model_id, choice.provider_name, self.default_effort
            )
        return build_provider(choice)

    def _provider_for_role(self, role: AgentRole):
        """Provider for one role: resolved Best, else the user's pick, else default."""
        choice = self._resolved_role_models.get(role.value)
        if choice is None:
            choice = self.role_models.get(role.value)
        if choice is None:
            return self._default_provider()
        return build_provider(choice)

    async def _review(
        self, task_description: str, subtasks: list[SwarmSubtask], workspace: Any
    ) -> str:
        path = (
            Path(workspace.integration_path)
            if workspace.mode == "worktree" and workspace.integration_path
            else self.project_path
        )
        reviewer = self._make_agent(
            AgentRole.REVIEWER,
            path,
            max_iterations=10,
            security_profile="readonly",
        )
        summary = "\n\n".join(
            f"## Subtask {st.subtask_id}\nRole: {st.role.value}\n"
            f"Result:\n{(st.result or '')[:500]}"
            for st in subtasks if st.status == SubtaskStatus.COMPLETED
        )
        try:
            return await reviewer.run(
                f"Review the work done for this task:\n\nTASK: {task_description}\n\n"
                f"COMPLETED SUBTASKS:\n{summary}\n\n"
                "Review the code changes. Say APPROVED if good, or list issues."
            )
        except Exception as error:  # noqa: BLE001
            return f"review failed: {type(error).__name__}: {error}"

    # ── Result assembly ─────────────────────────────────────────────────────

    def _result(
        self,
        task: SwarmTask,
        start: float,
        *,
        success: bool,
        error: str = "",
        agents_used: int = 0,
    ) -> SwarmResult:
        summary_parts = []
        for st in task.subtasks:
            icon = "✓" if st.status == SubtaskStatus.COMPLETED else "✗"
            summary_parts.append(f"{icon} [{st.role.value}] {st.description[:60]}")
        result = SwarmResult(
            task_id=task.task_id,
            success=success,
            summary="\n".join(summary_parts),
            subtask_results=[
                {
                    "id": st.subtask_id,
                    "role": st.role.value,
                    "description": st.description,
                    "status": st.status.value,
                    "result": st.result[:500] if st.result else None,
                    "error": st.error,
                    "blocked_by": list(st.blocked_by),
                    "failure_kind": st.failure_kind,
                    "files_modified": list(st.files_modified),
                    "worktree": st.worktree_path,
                    "branch": st.branch,
                }
                for st in task.subtasks
            ],
            files_modified=sorted({
                item for st in task.subtasks for item in st.files_modified
            }),
            total_time=time.time() - start,
            agents_used=agents_used,
            error=error,
            merge_order=list(self._merge_order),
            model_plan=list(self._model_plan_rows),
            model_plan_notes=list(self._model_plan_notes),
        )
        return result

    @staticmethod
    def _workspace_paths(workspace: Any) -> list[str]:
        if getattr(workspace, "mode", "") != "worktree":
            return []
        tasks = getattr(workspace, "tasks", {})
        return [item.path for item in tasks.values()]

    @staticmethod
    def _workspace_branches(workspace: Any) -> list[str]:
        if getattr(workspace, "mode", "") != "worktree":
            return []
        tasks = getattr(workspace, "tasks", {})
        return [item.branch for item in tasks.values()]

    @staticmethod
    def _relative_paths(paths: list[str], root: Path) -> list[str]:
        """Normalize tool paths and git paths to one repo-relative form."""
        result: set[str] = set()
        for raw in paths:
            try:
                candidate = Path(str(raw))
                relative = (
                    rel_path(candidate, root)
                    if candidate.is_absolute()
                    else safe_rel_path(str(raw))
                )
            except (OSError, ValueError):
                continue
            relative = relative.replace("\\", "/")
            if (
                relative
                and relative not in (".", "..")
                and not relative.startswith("../")
                and not Path(relative).is_absolute()
            ):
                result.add(relative)
        return sorted(result)

    def _files_between(
        self, path: Path, workspace: Any, task_id: str, head: str | None
    ) -> list[str]:
        if not head or workspace.mode != "worktree":
            return []
        task = workspace.tasks.get(task_id)
        base = task.base_sha if task is not None else None
        if not base:
            return []
        completed = a_git(path, "diff", "--name-only", f"{base}..{head}")
        if completed.returncode != 0:
            return []
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    def _say(self, value: Any) -> None:
        if self.quiet:
            return
        try:
            console.print(value)
        except Exception:  # noqa: BLE001 - model output must never crash a run
            # Interpolated model/tool text can contain "[...]" that Rich
            # reads as markup (observed live: a subtask error containing
            # "[/<m>]" raised MarkupError mid-run). Re-print literally.
            if isinstance(value, str):
                console.print(value, markup=False)


def a_git(cwd: Path, *args: str):
    import subprocess

    from unboundcode.binaries import resolve_binary

    git = resolve_binary("git", workspace=cwd)
    if git is None:
        return subprocess.CompletedProcess(
            ["git", *args], 1, "", "git was not found in PATH (or points inside the workspace)"
        )
    try:
        return subprocess.run(
            [git, "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return subprocess.CompletedProcess(
            ["git", *args], 1, "", f"{type(error).__name__}: {error}"
        )

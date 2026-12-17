"""24/7 autonomous agent daemon.

This is the core of UnboundCode's autonomous mode. Instead of users
typing commands, the daemon:

1. Watches for tasks (file changes, TASKS.md, webhooks, git events)
2. Picks up tasks from a priority queue
3. Spawns the right agent (or swarm) to handle each task
4. Reports results via notifications / dashboard
5. Learns from outcomes to improve over time

Usage:
    unboundcode agent start          # Start daemon in background
    unboundcode agent start --fg     # Start in foreground (for debugging)
    unboundcode agent status         # Check daemon status
    unboundcode agent stop           # Stop daemon
    unboundcode agent task "fix X"   # Submit a task to the running daemon
"""

import asyncio
import json
import os
import re
import signal
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from rich.console import Console

console = Console()


def _chat_approval_prompt(
    tool_name: str, arguments: dict[str, Any], reason: str
) -> str | None:
    """Safe chat approval prompt; None when the payload cannot be summarized.

    N33: the daemon used to send `describe_tool_call` output, which includes
    the full shell command or arbitrary argument preview to Telegram or
    WhatsApp. Use the same content-free digest as attached chats; tools that
    cannot be judged from a digest (bash_execute, free-text arguments) fail
    closed.
    """

    from unboundcode.messaging_attach import _approval_digest

    detail = _approval_digest(tool_name, arguments)
    if detail is None:
        return None
    lines = ["Approve this action?", f"`{detail}`"]
    if reason:
        lines.append(f"Reason: {str(reason)[:150]}")
    return "\n".join(lines)


class DaemonStatus(str, Enum):
    STARTING = "starting"
    RUNNING = "running"
    IDLE = "idle"
    PROCESSING = "processing"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class TaskPriority(str, Enum):
    CRITICAL = "critical"   # Security fixes, production bugs
    HIGH = "high"           # Feature requests, important refactors
    NORMAL = "normal"       # Regular tasks
    LOW = "low"             # Nice-to-haves, optimizations
    BACKGROUND = "background"  # Long-running, low-priority


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


@dataclass
class DaemonTask:
    """A task in the daemon's queue."""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    description: str = ""
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.QUEUED
    source: str = "manual"  # manual, file_watch, webhook, git, schedule
    project_path: str = ""

    # Execution
    result: str | None = None
    error: str | None = None
    agent_id: str | None = None
    iterations: int = 0
    cost_usd: float = 0.0

    # Timing
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None

    # Retry
    max_retries: int = 2
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "priority": self.priority.value,
            "status": self.status.value,
            "source": self.source,
            "project_path": self.project_path,
            "result": self.result,
            "error": self.error,
            "agent_id": self.agent_id,
            "iterations": self.iterations,
            "cost_usd": self.cost_usd,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "retry_count": self.retry_count,
            "max_retries": self.max_retries,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DaemonTask":
        return cls(
            task_id=d.get("task_id", str(uuid.uuid4())[:8]),
            description=d.get("description", ""),
            priority=TaskPriority(d.get("priority", "normal")),
            status=TaskStatus(d.get("status", "queued")),
            source=d.get("source", "manual"),
            project_path=d.get("project_path", ""),
            result=d.get("result"),
            error=d.get("error"),
            agent_id=d.get("agent_id"),
            iterations=d.get("iterations", 0),
            cost_usd=d.get("cost_usd", 0.0),
            created_at=d.get("created_at", time.time()),
            started_at=d.get("started_at"),
            completed_at=d.get("completed_at"),
            retry_count=d.get("retry_count", 0),
            max_retries=int(d.get("max_retries", 2)),
        )


class TaskQueue:
    """Persistent priority task queue backed by JSON file.

    The daemon, CLI, and dashboard share this file. Every change runs under
    an OS file lock and reloads the file first, so a stale process cannot drop
    a task another process pushed. Writes are atomic and owner-only because
    task descriptions and results can contain private project data.
    """

    def __init__(self, queue_dir: Path | None = None):
        from unboundcode.auth.file_security import restrict_dir_to_owner

        self.queue_dir = queue_dir or (Path.home() / ".unboundcode" / "daemon")
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.queue_dir)
        self.queue_file = self.queue_dir / "task_queue.json"
        self._lock_path = self.queue_dir / "task_queue.lock"
        self._tasks: list[DaemonTask] = []
        self._load()

    def _load(self) -> None:
        if self.queue_file.exists():
            try:
                with open(self.queue_file, encoding="utf-8") as f:
                    data = json.load(f)
                self._tasks = [DaemonTask.from_dict(t) for t in data]
            except (json.JSONDecodeError, Exception):
                self._tasks = []

    def _save(self) -> None:
        from unboundcode.auth.file_security import (
            restrict_dir_to_owner,
            restrict_to_owner,
        )

        self.queue_dir.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.queue_dir)
        temporary = self.queue_file.with_name(
            f"{self.queue_file.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(
            json.dumps([t.to_dict() for t in self._tasks], indent=2),
            encoding="utf-8",
        )
        restrict_to_owner(temporary)
        from unboundcode.auth.file_security import replace_file

        replace_file(temporary, self.queue_file)

    def _locked(self, mutate: Any, *, save: bool = True) -> Any:
        from unboundcode.messaging import _file_lock

        with _file_lock(self._lock_path):
            self._load()
            result = mutate()
            if save:
                self._save()
            return result

    def push(self, task: DaemonTask) -> str:
        """Add a task to the queue. Returns task_id."""

        def _mutate() -> str:
            self._tasks.append(task)
            return task.task_id

        return str(self._locked(_mutate))

    def pop(self) -> DaemonTask | None:
        """Get the highest-priority queued task.

        Reloads under the lock so tasks pushed by another process (e.g. the
        Telegram handler in the web process) are picked up and preserved.
        """

        priority_order = [
            TaskPriority.CRITICAL,
            TaskPriority.HIGH,
            TaskPriority.NORMAL,
            TaskPriority.LOW,
            TaskPriority.BACKGROUND,
        ]

        def _mutate() -> DaemonTask | None:
            for priority in priority_order:
                for task in self._tasks:
                    if task.status == TaskStatus.QUEUED and task.priority == priority:
                        task.status = TaskStatus.RUNNING
                        task.started_at = time.time()
                        return task
            return None

        return self._locked(_mutate)

    def complete(self, task_id: str, result: str) -> None:
        def _mutate() -> None:
            for task in self._tasks:
                if task.task_id == task_id:
                    # Only a RUNNING task can complete. A shutdown or another
                    # worker may already have requeued/finalized it.
                    if task.status != TaskStatus.RUNNING:
                        return
                    task.status = TaskStatus.COMPLETED
                    task.result = result
                    task.completed_at = time.time()
                    return

        self._locked(_mutate)

    def fail(self, task_id: str, error: str) -> bool:
        """Record a failure; return True when the task is now finally failed."""

        def _mutate() -> bool:
            for task in self._tasks:
                if task.task_id == task_id:
                    # A completed/cancelled task must not be requeued by a
                    # late shutdown or failure callback.
                    if task.status != TaskStatus.RUNNING:
                        return False
                    if task.retry_count < task.max_retries:
                        task.status = TaskStatus.QUEUED
                        task.retry_count += 1
                        task.error = error
                        task.started_at = None
                        return False
                    task.status = TaskStatus.FAILED
                    task.error = error
                    task.completed_at = time.time()
                    return True
            return False

        return bool(self._locked(_mutate))

    def recover_running(self) -> int:
        """Requeue tasks left RUNNING by a daemon that crashed or was killed."""

        def _mutate() -> int:
            recovered = 0
            now = time.time()
            for task in self._tasks:
                if task.status != TaskStatus.RUNNING:
                    continue
                task.error = "Daemon restarted while the task was running"
                if task.retry_count < task.max_retries:
                    task.status = TaskStatus.QUEUED
                    task.retry_count += 1
                    task.started_at = None
                    recovered += 1
                else:
                    task.status = TaskStatus.FAILED
                    task.completed_at = now
            return recovered

        return int(self._locked(_mutate))

    def refresh(self) -> None:
        """Reload task state without changing it."""

        self._locked(lambda: None, save=False)

    def get(self, task_id: str) -> DaemonTask | None:
        self.refresh()
        for task in self._tasks:
            if task.task_id == task_id:
                return task
        return None

    def list_tasks(
        self, status: TaskStatus | None = None, limit: int = 50
    ) -> list[DaemonTask]:
        self.refresh()
        tasks = self._tasks
        if status:
            tasks = [t for t in tasks if t.status == status]
        return sorted(tasks, key=lambda t: t.created_at, reverse=True)[:limit]

    def pending_count(self) -> int:
        self.refresh()
        return sum(1 for t in self._tasks if t.status == TaskStatus.QUEUED)


class AgentDaemon:
    """The 24/7 autonomous agent daemon.

    Runs as a long-lived process that:
    1. Monitors the task queue
    2. Watches for file changes (TASKS.md, TODO.md, .unboundcode/tasks/)
    3. Processes tasks using the EnhancedAgentLoop
    4. Reports results and learns from outcomes

    Start with:
        daemon = AgentDaemon(project_path=Path.cwd())
        await daemon.run()
    """

    def __init__(
        self,
        project_path: Path | None = None,
        poll_interval: float = 5.0,
        max_concurrent: int = 1,
        *,
        owns_worker: bool = True,
        write_state: bool = True,
        foreground: bool = True,
    ):
        self.project_path = project_path or Path.cwd()
        self.poll_interval = poll_interval
        self.max_concurrent = max_concurrent
        # The web lifespan can run the daemon in-process. It already owns the
        # memory worker, so it must not acquire the worker lock, start a second
        # worker, install signal handlers, or overwrite the daemon PID/state.
        self.owns_worker = owns_worker
        self.write_state = write_state
        # A foreground daemon registers itself so `agent status` and
        # `agent stop` can verify it. The supervised daemon does not.
        self.foreground = foreground

        # State
        self.status = DaemonStatus.STOPPED
        self.state_dir = Path.home() / ".unboundcode" / "daemon"
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.pid_file = self.state_dir / "daemon.pid"
        self.status_file = self.state_dir / "status.json"

        # Task queue
        self.queue = TaskQueue(self.state_dir)

        # Active tasks
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._shutdown_event = asyncio.Event()

        # One v3 memory worker owns extraction for this process. Subagents
        # and swarm workers never start a second one.
        self._memory_service = None
        self._memory_worker = None
        self._holds_worker_lock = False

        # Stats
        self._tasks_completed = 0
        self._tasks_failed = 0
        self._total_cost = 0.0
        self._started_at: float | None = None

    def submit_task(
        self,
        description: str,
        priority: TaskPriority = TaskPriority.NORMAL,
        source: str = "manual",
    ) -> str:
        """Submit a task to the daemon queue."""
        task = DaemonTask(
            description=description,
            priority=priority,
            source=source,
            project_path=str(self.project_path),
        )
        task_id = self.queue.push(task)
        return task_id

    def _write_status(self) -> None:
        """Write daemon status to file (for CLI queries)."""
        if not self.write_state:
            return
        from unboundcode.auth.file_security import (
            replace_file,
            restrict_dir_to_owner,
            restrict_to_owner,
        )

        status_data = {
            "status": self.status.value,
            "pid": os.getpid(),
            "project_path": str(self.project_path),
            "started_at": self._started_at,
            "tasks_completed": self._tasks_completed,
            "tasks_failed": self._tasks_failed,
            "total_cost_usd": self._total_cost,
            "queue_pending": self.queue.pending_count(),
            "active_tasks": len(self._active_tasks),
            "updated_at": time.time(),
        }
        try:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            restrict_dir_to_owner(self.state_dir)
            temporary = self.status_file.with_name(
                f"{self.status_file.name}.{os.getpid()}.tmp"
            )
            temporary.write_text(
                json.dumps(status_data, indent=2), encoding="utf-8"
            )
            restrict_to_owner(temporary)
            replace_file(temporary, self.status_file)
        except OSError:
            # Status is diagnostic; a disk hiccup must not crash the daemon.
            pass

    @staticmethod
    def read_status() -> dict[str, Any] | None:
        """Read daemon status from file (for CLI)."""
        status_file = Path.home() / ".unboundcode" / "daemon" / "status.json"
        if not status_file.exists():
            return None
        try:
            with open(status_file, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    async def _process_task(self, task: DaemonTask) -> None:
        """Process a single task using the EnhancedAgentLoop."""
        from unboundcode.agent.enhanced_loop import EnhancedAgentLoop
        from unboundcode.config import get_settings
        from unboundcode.onboarding import load_config, load_credential
        from unboundcode.providers.llm import Provider

        task_start = time.time()
        console.print()
        console.print(
            f"[bold cyan]>>> Task picked up:[/bold cyan] [white]{task.task_id}[/white]")
        console.print(
            f"    [dim]Priority:[/dim] {task.priority.value} | [dim]Source:[/dim] {task.source}")
        console.print(
            f"    [dim]Description:[/dim] {task.description[:120]}{'...' if len(task.description) > 120 else ''}")
        console.print(
            f"    [dim]Started at:[/dim] {datetime.now().strftime('%H:%M:%S')}")
        console.print()

        agent = None
        try:
            # Load config and create provider
            config = load_config()
            provider_name = config.get("default_provider", "gemini")
            provider_config = config.get(
                "providers", {}).get(provider_name, {})
            model = provider_config.get("model")

            api_key = load_credential(provider_name)

            llm_provider = Provider(provider_name)
            # Keep the key in the provider request config so shell and MCP
            # subprocesses never inherit it through os.environ.
            if api_key:
                llm_provider.config.api_key = api_key
            if model:
                llm_provider.config.model = model

            console.print(
                f"    [dim]Using provider:[/dim] {provider_name} ({model or 'default model'})")

            settings = get_settings()

            # Proactive tasks get lower iteration caps — they're background work
            # and shouldn't burn tokens on hopeless retries
            is_proactive = task.source.startswith("proactive:")
            max_iters = 20 if is_proactive else 50

            # Create agent with autonomous profile
            agent = EnhancedAgentLoop(
                provider=llm_provider,
                security_profile=settings.security.profile,
                project_path=Path(
                    task.project_path) if task.project_path else self.project_path,
                preferred_provider=provider_name,
                max_iterations=max_iters,
                interactive=False,
            )

            # C2: only manual tasks are fully auto-approved. Repo-fed and
            # remote sources may write files, but shell/network ASK needs a
            # user opt-in (daemon.auto_approve_sources). Policy denials stay.
            auto_sources = {
                str(item) for item in (getattr(settings.daemon, "auto_approve_sources", []) or [])
            }
            source_root = task.source.split(":", 1)[0]
            full_auto = (
                task.source == "manual"
                or task.source in auto_sources
                or source_root in auto_sources
            )
            if full_auto:
                agent.approval_context.auto_approve_ask = True
            else:
                agent.approval_context.auto_approve_ask = False
                agent.approval_context.auto_approve_tools = {
                    "file_write",
                    "file_edit",
                    "file_move",
                }
                # C2 step 5: messaging tasks route ASK to the originating
                # paired chat through the messenger approval code flow.
                if task.source.startswith("messaging:"):
                    source_parts = task.source.split(":", 2)
                    platform_name = source_parts[1] if len(source_parts) > 1 else ""
                    chat_id = source_parts[2] if len(source_parts) > 2 else ""
                    if platform_name and chat_id:
                        from unboundcode.messaging import Platform, get_messenger

                        approval_messenger = get_messenger()
                        approval_loop = asyncio.get_running_loop()

                        def _chat_prompter(
                            tool_name: str,
                            arguments: dict[str, Any],
                            reason: str,
                            *,
                            _platform: str = platform_name,
                            _chat_id: str = chat_id,
                        ) -> str:
                            timeout = 600.0
                            prompt = _chat_approval_prompt(
                                tool_name, arguments, reason
                            )
                            if prompt is None:
                                try:
                                    asyncio.run_coroutine_threadsafe(
                                        approval_messenger.send(
                                            "This action cannot be summarized safely "
                                            "for chat approval. Denied. Enable "
                                            "daemon.auto_approve_sources for this "
                                            "source to allow it.",
                                            Platform(_platform),
                                            _chat_id,
                                        ),
                                        approval_loop,
                                    )
                                except Exception:  # noqa: BLE001
                                    pass
                                return "n"
                            code, event, state = approval_messenger.register_daemon_approval(
                                _platform, _chat_id, timeout=timeout
                            )
                            question = (
                                f"{prompt}\nReply YES {code} or NO {code}. "
                                "No reply in 10 minutes denies the action."
                            )
                            try:
                                sent = asyncio.run_coroutine_threadsafe(
                                    approval_messenger.send(
                                        question, Platform(_platform), _chat_id
                                    ),
                                    approval_loop,
                                ).result(timeout=10)
                            except Exception:  # noqa: BLE001 - no chat means deny
                                sent = False
                            if not sent:
                                approval_messenger.cancel_daemon_approval(code)
                                return "n"
                            decision = approval_messenger.wait_daemon_approval(
                                code, event, state, timeout
                            )
                            if decision is None:
                                try:
                                    asyncio.run_coroutine_threadsafe(
                                        approval_messenger.send(
                                            "Approval timed out. The action was denied.",
                                            Platform(_platform),
                                            _chat_id,
                                        ),
                                        approval_loop,
                                    )
                                except Exception:  # noqa: BLE001
                                    pass
                                return "n"
                            return "y" if decision else "n"

                        agent.external_prompter = _chat_prompter

            # Proactive tasks bail faster on stuck detection (2 warnings instead of 3)
            if is_proactive:
                agent._stuck_bail_threshold = 2

            # Wire task ID for usage tracking
            llm_provider._task_id = task.task_id
            llm_provider._request_type = "daemon"

            console.print(
                f"    [dim]Agent initialized, executing (auto-approve {'on' if full_auto else 'write-only'}, max_iters={max_iters})...[/dim]")

            # Enhance task description with context for messaging tasks
            task_description = task.description
            if task.source.startswith("messaging:"):
                task_description = (
                    f"{task.description}\n\n"
                    f"[Context: This task was sent by the user via {task.source.split(':')[1]}. "
                    f"When they say 'my system', 'my computer', 'my files', they mean their "
                    f"home directory ({Path.home()}), NOT the project directory. "
                    f"Search ~/Documents, ~/Downloads, ~/Desktop, ~/Pictures etc. "
                    f"Use `find` or `mdfind` (macOS Spotlight) for file searches. "
                    f"NEVER search .venv/, node_modules/, or __pycache__/.]"
                )

            # Task-level timeout: proactive=60s, user=300s, messaging=180s
            if is_proactive:
                task_timeout = 60
            elif task.source.startswith("messaging:"):
                # Longer than the 10-minute approval wait so a prompt is not
                # killed by the task timeout before the user can answer it.
                task_timeout = 660
            else:
                task_timeout = 300

            # Run the task with timeout — stuck detection is the primary guard,
            # timeout is a hard backstop
            try:
                result = await asyncio.wait_for(
                    agent.run(task_description),
                    timeout=task_timeout,
                )
            except asyncio.TimeoutError:
                elapsed = time.time() - task_start
                console.print(
                    f"[yellow]Task {task.task_id} timed out after {task_timeout}s[/yellow]")
                result = (
                    f"Task timed out after {task_timeout}s. "
                    f"Partial work may have been completed."
                )

            # C2: show blocked actions in the result notice for local sources.
            try:
                blocked_actions = list(
                    getattr(agent.approval_context, "blocked_commands", [])
                ) if agent is not None else []
                if blocked_actions and not task.source.startswith("messaging:"):
                    result = (result or "") + (
                        "\n\nBlocked actions that needed approval:\n"
                        + "\n".join(f"- {item}" for item in blocked_actions)
                    )
            except Exception:  # noqa: BLE001
                pass

            # Mark complete
            elapsed = time.time() - task_start
            self.queue.complete(task.task_id, result)
            self._tasks_completed += 1
            try:
                if agent is not None:
                    agent.close()
            except Exception:
                pass

            # Track cost from usage tracker
            try:
                tracker = (
                    agent.runtime.usage_tracker
                    if agent is not None and getattr(agent, "runtime", None) is not None
                    else None
                )
                if tracker is None:
                    from unboundcode.usage import get_usage_tracker

                    tracker = get_usage_tracker()
                task_summary = tracker.get_summary(
                    period="custom",
                    start_time=task_start,
                    end_time=time.time(),
                )
                task.cost_usd = task_summary.total_cost_usd
                self._total_cost += task.cost_usd
            except Exception:
                pass

            console.print()
            console.print(
                f"[bold green]<<< Task completed:[/bold green] [white]{task.task_id}[/white] ({elapsed:.1f}s)")
            if task.cost_usd > 0:
                console.print(
                    f"    [dim]Cost:[/dim] ${task.cost_usd:.6f}")
            # Show a preview of the result (first 500 chars)
            if result:
                preview = result[:500]
                if len(result) > 500:
                    preview += "..."
                console.print("    [dim]Result preview:[/dim]")
                for line in preview.splitlines()[:15]:
                    console.print(f"    [dim]{line}[/dim]")
                if len(result.splitlines()) > 15:
                    console.print(
                        f"    [dim]... ({len(result.splitlines())} total lines)[/dim]")
            console.print()

            # Notify via messaging (Telegram/WhatsApp)
            try:
                from unboundcode.messaging import get_messenger
                messenger = get_messenger()
                await messenger.notify_task_complete(
                    task_id=task.task_id,
                    description=task.description,
                    result=result or "",
                    cost_usd=task.cost_usd,
                )
            except Exception:
                pass  # Don't let messaging failures affect the daemon

        except Exception as e:
            elapsed = time.time() - task_start
            error_text = str(e)
            try:
                blocked_actions = list(
                    getattr(agent.approval_context, "blocked_commands", [])
                ) if agent is not None else []
                if blocked_actions and not task.source.startswith("messaging:"):
                    error_text += (
                        "\n\nBlocked actions that needed approval:\n"
                        + "\n".join(f"- {item}" for item in blocked_actions)
                    )
            except Exception:  # noqa: BLE001
                pass
            final_failure = self.queue.fail(task.task_id, error_text)
            if final_failure:
                self._tasks_failed += 1
            try:
                if agent is not None:
                    agent.close()
            except Exception:
                pass

            console.print()
            outcome = "failed" if final_failure else "queued for retry"
            console.print(
                f"[bold red]!!! Task {outcome}:[/bold red] "
                f"[white]{task.task_id}[/white] ({elapsed:.1f}s)")
            console.print(f"    [red]Error: {error_text[:200]}[/red]")
            console.print()

            # N54: a task that will be retried has not failed for the user yet.
            # Send the failure notice only when no retries remain, so a retry
            # that later succeeds does not follow a false "Task Failed" notice.
            if final_failure:
                try:
                    from unboundcode.messaging import get_messenger
                    messenger = get_messenger()
                    await messenger.notify_task_failed(
                        task_id=task.task_id,
                        description=task.description,
                        error=error_text,
                    )
                except Exception:
                    pass

        finally:
            self._active_tasks.pop(task.task_id, None)
            self._write_status()
            console.print(
                f"[dim]    Stats: {self._tasks_completed} completed, {self._tasks_failed} failed, {self.queue.pending_count()} pending[/dim]")

    async def _watch_task_files(self) -> None:
        """Watch for task files and auto-submit them.

        Watches:
        - .unboundcode/tasks/*.md  → Each file becomes a task
        - TASKS.md              → Each unchecked checkbox becomes a task
        """
        tasks_dir = self.project_path / ".unboundcode" / "tasks"
        tasks_md = self.project_path / "TASKS.md"
        processed_file = self.state_dir / "processed_tasks.json"
        project_id = str(self.project_path.resolve())

        # Load processed task tracking
        processed: set[str] = set()
        if processed_file.exists():
            try:
                with open(processed_file, encoding="utf-8") as f:
                    processed = set(json.load(f))
            except Exception:
                pass

        def save_processed() -> None:
            with open(processed_file, "w", encoding="utf-8") as f:
                json.dump(list(processed), f)

        # C2: snapshot existing items at startup so a cloned repo's
        # TASKS.md does not run on first start. Only later additions run.
        if tasks_dir.exists():
            for task_file in tasks_dir.glob("*.md"):
                processed.add(
                    f"{project_id}:file:{task_file.name}:{task_file.stat().st_mtime}"
                )
        if tasks_md.exists():
            for line in tasks_md.read_text(encoding="utf-8").splitlines():
                task_text = line.strip()[6:].strip() if line.strip().startswith("- [ ] ") else ""
                if task_text:
                    processed.add(f"{project_id}:tasks_md:{task_text}")
        save_processed()

        while not self._shutdown_event.is_set():
            # Check .unboundcode/tasks/ directory
            if tasks_dir.exists():
                for task_file in tasks_dir.glob("*.md"):
                    file_key = f"{project_id}:file:{task_file.name}:{task_file.stat().st_mtime}"
                    if file_key not in processed:
                        content = task_file.read_text(encoding="utf-8").strip()
                        if content:
                            self.submit_task(
                                description=content,
                                source="file_watch",
                                priority=TaskPriority.NORMAL,
                            )
                            processed.add(file_key)
                            save_processed()

            # Check TASKS.md for unchecked checkboxes
            if tasks_md.exists():
                content = tasks_md.read_text(encoding="utf-8")
                for line in content.splitlines():
                    stripped = line.strip()
                    if stripped.startswith("- [ ] "):
                        task_text = stripped[6:].strip()
                        task_key = f"{project_id}:tasks_md:{task_text}"
                        if task_key not in processed and task_text:
                            self.submit_task(
                                description=task_text,
                                source="file_watch",
                                priority=TaskPriority.NORMAL,
                            )
                            processed.add(task_key)
                            save_processed()

            await self._sleep_unless_stopping(self.poll_interval * 2)

    # ── Proactive Engine ─────────────────────────────────────────
    # The soul of the agent: reads proactive.yaml and self-generates
    # tasks on schedule, so the agent acts without being asked.

    def _load_soul(self) -> dict[str, Any] | None:
        """Load the proactive.yaml soul file."""
        soul_path = Path.home() / ".unboundcode" / "proactive.yaml"
        if not soul_path.exists():
            return None
        try:
            with open(soul_path, encoding="utf-8") as f:
                return yaml.safe_load(f)
        except Exception as e:
            console.print(f"[red]Failed to load proactive.yaml: {e}[/red]")
            return None

    def _parse_interval(self, interval_str: str) -> float:
        """Parse interval string like '4h', '30m', '1d' to seconds."""
        match = re.match(
            r'^(\d+(?:\.\d+)?)\s*([smhd])$', interval_str.strip().lower())
        if not match:
            console.print(
                f"[yellow]Invalid interval '{interval_str}', defaulting to 1h[/yellow]")
            return 3600.0
        value = float(match.group(1))
        unit = match.group(2)
        multipliers = {'s': 1, 'm': 60, 'h': 3600, 'd': 86400}
        return value * multipliers[unit]

    def _is_in_active_hours(self, active_hours: Any) -> bool:
        """Check if current time is within active hours."""
        if active_hours == "always" or active_hours is None:
            return True
        if isinstance(active_hours, list) and len(active_hours) == 2:
            now_hour = datetime.now().hour
            start, end = active_hours
            if start <= end:
                return start <= now_hour < end
            else:
                # Wraps midnight (e.g. [22, 6])
                return now_hour >= start or now_hour < end
        return True

    def _load_proactive_state(self) -> dict[str, float]:
        """Load last-run timestamps for proactive behaviors."""
        state_file = self.state_dir / "proactive_state.json"
        if state_file.exists():
            try:
                with open(state_file, encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {}

    def _save_proactive_state(self, state: dict[str, float]) -> None:
        """Save last-run timestamps for proactive behaviors."""
        state_file = self.state_dir / "proactive_state.json"
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    async def _proactive_loop(self) -> None:
        """The proactive engine — reads the soul file and self-generates tasks.

        This is what makes the agent autonomous. Without this, it just waits.
        With this, it has purpose.
        """
        # Wait a bit after startup before kicking in
        await self._sleep_unless_stopping(30)

        console.print("[bold magenta]Proactive engine started[/bold magenta]")

        # Track when the daemon last became idle
        last_busy_time = time.time()
        proactive_state = self._load_proactive_state()

        while not self._shutdown_event.is_set():
            try:
                # Reload soul file each cycle (allows live editing)
                soul = self._load_soul()
                if not soul:
                    await self._sleep_unless_stopping(60)
                    continue

                behaviors = soul.get("behaviors", [])
                check_interval = soul.get("check_interval_seconds", 60)
                idle_threshold = soul.get("idle_threshold_seconds", 120)

                # Only run proactive behaviors when idle
                if self._active_tasks:
                    last_busy_time = time.time()
                    await self._sleep_unless_stopping(check_interval)
                    continue

                idle_duration = time.time() - last_busy_time
                if idle_duration < idle_threshold:
                    await self._sleep_unless_stopping(check_interval)
                    continue

                # Check each behavior
                now = time.time()
                for behavior in behaviors:
                    if not isinstance(behavior, dict):
                        continue

                    name = behavior.get("name", "")
                    enabled = behavior.get("enabled", True)
                    task_desc = behavior.get("task", "")
                    interval_str = behavior.get("interval", "1h")
                    active_hours = behavior.get("active_hours", "always")
                    priority_str = behavior.get("priority", "background")
                    notify = behavior.get("notify", False)

                    if not enabled or not task_desc or not name:
                        continue

                    # Check active hours
                    if not self._is_in_active_hours(active_hours):
                        continue

                    # Check interval
                    interval_seconds = self._parse_interval(interval_str)
                    last_run = proactive_state.get(name, 0)
                    if (now - last_run) < interval_seconds:
                        continue

                    # Don't stack proactive tasks — skip if queue already has
                    # a proactive task from this behavior
                    already_queued = any(
                        t.source == f"proactive:{name}" and t.status == TaskStatus.QUEUED
                        for t in self.queue.list_tasks(
                            status=TaskStatus.QUEUED, limit=10_000
                        )
                    )
                    if already_queued:
                        continue

                    # Map priority string
                    priority_map = {
                        "critical": TaskPriority.CRITICAL,
                        "high": TaskPriority.HIGH,
                        "normal": TaskPriority.NORMAL,
                        "low": TaskPriority.LOW,
                        "background": TaskPriority.BACKGROUND,
                    }
                    priority = priority_map.get(
                        priority_str, TaskPriority.BACKGROUND)

                    # Build the task description with soul context
                    identity = soul.get("identity", {})
                    drives = soul.get("drives", [])
                    boundaries = soul.get("boundaries", [])

                    soul_context = (
                        f"[Proactive Task: {name}]\n"
                        f"You are {identity.get('name', 'UnboundCode')} — "
                        f"{identity.get('tagline', 'an autonomous AI agent')}.\n"
                    )
                    if drives:
                        soul_context += f"Your drives: {'; '.join(drives[:3])}\n"
                    if boundaries:
                        soul_context += (
                            f"BOUNDARIES (never violate): "
                            f"{'; '.join(boundaries)}\n"
                        )
                    if notify:
                        soul_context += (
                            "After completing this task, use the notify_owner tool "
                            "to briefly tell the owner what you did.\n"
                        )
                    soul_context += (
                        "\n--- Failure Handling ---\n"
                        "This is a PROACTIVE background task. Be efficient:\n"
                        "- If an API returns 401/403/404, do NOT retry — report the error and move on.\n"
                        "- If a tool fails twice with the same error, STOP trying that approach.\n"
                        "- If you cannot complete the main objective, summarize what happened and conclude.\n"
                        "- Prefer fewer high-quality actions over many failing attempts.\n"
                        "- You have a limited iteration budget — don't waste it on retries.\n"
                    )
                    soul_context += f"\n--- Task ---\n{task_desc}"

                    # Submit!
                    task_id = self.submit_task(
                        description=soul_context,
                        priority=priority,
                        source=f"proactive:{name}",
                    )

                    # Update state
                    proactive_state[name] = now
                    self._save_proactive_state(proactive_state)

                    now_str = datetime.now().strftime('%H:%M:%S')
                    console.print(
                        f"[magenta]{now_str} | Proactive:[/magenta] "
                        f"[white]{name}[/white] → queued as {task_id} "
                        f"(next in {interval_str})"
                    )

                    # Only submit one proactive task per cycle
                    # Let it finish before starting another
                    break

                await self._sleep_unless_stopping(check_interval)

            except Exception as e:
                console.print(f"[red]Proactive engine error: {e}[/red]")
                await self._sleep_unless_stopping(60)

    async def _main_loop(self) -> None:
        """Main daemon loop — pick tasks and process them."""
        heartbeat_counter = 0
        while not self._shutdown_event.is_set():
            # Check for available capacity
            if len(self._active_tasks) < self.max_concurrent:
                task = self.queue.pop()
                if task:
                    self.status = DaemonStatus.PROCESSING
                    self._write_status()
                    async_task = asyncio.create_task(self._process_task(task))
                    self._active_tasks[task.task_id] = async_task
                    heartbeat_counter = 0
                else:
                    if not self._active_tasks:
                        self.status = DaemonStatus.IDLE
                        self._write_status()

            # Periodic heartbeat every ~30s when idle
            heartbeat_counter += 1
            if heartbeat_counter % 6 == 0 and not self._active_tasks:
                now = datetime.now().strftime('%H:%M:%S')
                console.print(
                    f"[dim]{now} | Idle — waiting for tasks... ({self._tasks_completed} done, {self.queue.pending_count()} pending)[/dim]")

                # Send messaging heartbeat (has its own interval check)
                try:
                    from unboundcode.messaging import get_messenger
                    messenger = get_messenger()
                    await messenger.send_heartbeat()
                except Exception:
                    pass

            await self._sleep_unless_stopping(self.poll_interval)

    def _start_memory_worker(self) -> None:
        """Start the single v3 worker for this daemon process."""
        if self._memory_worker is not None:
            return
        try:
            from unboundcode.memstore.worker import JobWorker
            from unboundcode.runtime import build_memory_service

            self._memory_service = build_memory_service(
                project_path=self.project_path,
                worktree_path=self.project_path,
            )
            self._memory_worker = JobWorker(self._memory_service)
            self._memory_worker.start()
            console.print("[dim]Memory worker started[/dim]")
        except Exception as error:
            console.print(f"[dim]Memory worker skipped: {error}[/dim]")
            if self._holds_worker_lock:
                from unboundcode.service.worker_lock import (
                    OWNER_DAEMON,
                    release_worker,
                )

                release_worker(OWNER_DAEMON)
                self._holds_worker_lock = False

    def _stop_memory_worker(self) -> None:
        if self._memory_worker is not None:
            self._memory_worker.stop()
            self._memory_worker = None
        if self._memory_service is not None:
            try:
                self._memory_service.close()
            except Exception:
                pass
            self._memory_service = None

    async def _sleep_unless_stopping(self, seconds: float) -> None:
        """Sleep, but return early once shutdown is requested.

        A plain sleep kept the loops alive for a full check interval (up to a
        minute) after a stop, which is longer than the supervisor's grace period.
        """
        try:
            await asyncio.wait_for(self._shutdown_event.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            return

    async def run(self) -> None:
        """Run the daemon (foreground mode)."""
        from unboundcode.service.supervisor import EXIT_WORKER_BUSY
        from unboundcode.service.worker_lock import (
            OWNER_DAEMON,
            WorkerAlreadyRunning,
            acquire_worker,
        )

        # The dashboard may own the preferred worker. Starting a daemon then
        # would create a second long-lived worker (the lease prevents duplicate
        # jobs, but it is still wasteful), so exit with a distinct code.
        if self.owns_worker:
            try:
                acquire_worker(OWNER_DAEMON)
                self._holds_worker_lock = True
            except WorkerAlreadyRunning as busy:
                console.print(
                    f"[yellow]{busy}[/yellow]"
                )
                raise SystemExit(EXIT_WORKER_BUSY) from busy

        self.status = DaemonStatus.STARTING
        self._started_at = time.time()
        # N54: a crash can leave a picked-up task in RUNNING forever because
        # nothing ever completes it. Requeue those on the next start.
        try:
            recovered = self.queue.recover_running()
            if recovered:
                console.print(
                    f"[yellow]Requeued {recovered} task(s) left running by "
                    "a previous daemon.[/yellow]"
                )
        except Exception:
            pass

        if self.write_state:
            with open(self.pid_file, "w", encoding="utf-8") as f:
                f.write(str(os.getpid()))
            if self.foreground:
                from unboundcode.service.supervisor import write_foreground
                from unboundcode.worktrees.lock import process_start_time

                write_foreground(
                    os.getpid(), process_start_time(os.getpid()), self.project_path
                )

        self._write_status()

        console.print(
            f"[bold green]Agent daemon started[/bold green] "
            f"(pid={os.getpid()}, project={self.project_path})"
        )
        console.print(
            f"[dim]Polling every {self.poll_interval}s | Max concurrent: {self.max_concurrent}[/dim]")
        console.print(
            "[dim]Submit tasks: unboundcode agent task \"your task here\"[/dim]"
        )
        console.print("[dim]Or drop .md files in .unboundcode/tasks/[/dim]")
        console.print("[dim]Or add checkboxes to TASKS.md[/dim]\n")

        # Show soul status
        soul = self._load_soul()
        if soul:
            identity = soul.get("identity", {})
            behaviors = soul.get("behaviors", [])
            enabled_behaviors = [b for b in behaviors if isinstance(
                b, dict) and b.get("enabled", True)]
            console.print(
                f"[bold magenta]Soul loaded:[/bold magenta] "
                f"{identity.get('name', 'UnboundCode')} — {identity.get('tagline', '')}"
            )
            console.print(
                f"[magenta]{len(enabled_behaviors)} proactive behaviors active:[/magenta] "
                f"{', '.join(b.get('name', '?') for b in enabled_behaviors)}"
            )
            console.print()
        else:
            console.print(
                "[dim]No proactive.yaml found — agent will only respond to submitted tasks[/dim]\n"
            )

        self.status = DaemonStatus.RUNNING
        self._write_status()
        if self.owns_worker:
            self._start_memory_worker()

        # Handle shutdown signals. The Proactor event loop on Windows does not
        # implement add_signal_handler; signal.signal works on every platform.
        # An in-process web daemon must never take over the server's signals.
        def _on_signal(_signum, _frame):
            self._shutdown_event.set()

        if self.write_state:
            for sig in (
                getattr(signal, "SIGINT", None),
                getattr(signal, "SIGTERM", None),
            ):
                if sig is None:
                    continue
                try:
                    signal.signal(sig, _on_signal)
                except (OSError, ValueError):
                    pass

        tasks: list[Any] = []
        runner_tasks: list[asyncio.Task[Any]] = []
        try:
            # Build task list. C2: the repo TASKS.md watcher is opt-in.
            from unboundcode.config import get_settings

            daemon_cfg = get_settings().daemon
            tasks = [self._main_loop()]
            if getattr(daemon_cfg, "watch_task_files", False):
                tasks.append(self._watch_task_files())
            else:
                console.print(
                    "[dim]TASKS.md watcher is off; set daemon.watch_task_files: true to enable.[/dim]"
                )
            tasks.append(self._proactive_loop())
            # Both the standalone and the in-process daemon honor the local
            # stop file (`agent stop` / dashboard stop), so either one stops
            # without a restart. A remote chat /kill is refused (Plan D1).
            tasks.append(self._watch_stop_file())

            # Auto-start Telegram polling if configured
            messenger = None
            try:
                from unboundcode.messaging import (
                    Platform,
                    TelegramAdapter,
                    create_chat_handler,
                    get_messenger,
                )
                messenger = get_messenger()
                # Finding 5: drop attachment records whose host process is
                # gone, so a dead terminal cannot brick its chat forever.
                # (Messenger.__init__ already installs the default chat
                # handler — finding 2 — so no set_handler is needed here.)
                try:
                    from unboundcode.messaging_attach import AttachmentStore

                    pruned = AttachmentStore().prune_stale()
                    if pruned:
                        console.print(
                            f"[dim]Pruned {pruned} stale attachment(s).[/dim]"
                        )
                except Exception:
                    pass
                tg_adapter = messenger.adapters.get(Platform.TELEGRAM)
                if tg_adapter and isinstance(tg_adapter, TelegramAdapter) and tg_adapter.is_configured():
                    if messenger.get_transport(Platform.TELEGRAM) == "webhook":
                        # Telegram forbids getUpdates while a webhook is set.
                        console.print(
                            "[dim]Telegram webhook active; polling skipped.[/dim]"
                        )
                    else:
                        console.print(
                            "[bold cyan]Telegram bot polling active (AI chat enabled)[/bold cyan]")
                        tasks.append(tg_adapter.start_polling(
                            messenger,
                            shutdown_event=self._shutdown_event,
                        ))
            except Exception as e:
                console.print(f"[dim]Telegram polling skipped: {e}[/dim]")

            # Auto-start WhatsApp Green API polling if configured
            try:
                if messenger is None:
                    from unboundcode.messaging import Platform, get_messenger
                    messenger = get_messenger()
                from unboundcode.messaging import WhatsAppGreenAPIAdapter
                wa_adapter = messenger.adapters.get(Platform.WHATSAPP)
                if wa_adapter and isinstance(wa_adapter, WhatsAppGreenAPIAdapter) and wa_adapter.is_configured():
                    console.print(
                        "[bold cyan]WhatsApp Green API polling active[/bold cyan]")
                    tasks.append(wa_adapter.start_polling(
                        messenger,
                        shutdown_event=self._shutdown_event,
                    ))
            except Exception as e:
                console.print(f"[dim]WhatsApp polling skipped: {e}[/dim]")

            # Existing installs may have no paired chat after the
            # auto-registration default changed. Say exactly how to pair.
            if (
                messenger
                and not any(messenger._registered_chats.values())
                and any(
                    adapter.is_configured()
                    for adapter in messenger.adapters.values()
                )
            ):
                console.print(
                    "[yellow]No paired messaging chats.[/yellow] "
                    "Run [bold]unboundcode messaging pair[/bold] and send "
                    "`/pair <code>` from your chat."
                )

            # Send "I'm alive" notification to all registered chats
            if messenger:
                try:
                    await messenger.notify_alive()
                    console.print(
                        "[bold green]Alive notification sent[/bold green]")
                except Exception as e:
                    console.print(
                        f"[dim]Alive notification skipped: {e}[/dim]")

            # Own the child tasks explicitly so one loop/task failure cancels
            # the others and releases polling locks before shutdown. Plain
            # gather() leaves siblings running after the first exception.
            runner_tasks = [asyncio.create_task(task) for task in tasks]
            tasks = []
            await asyncio.gather(*runner_tasks)
        except asyncio.CancelledError:
            pass
        finally:
            # Close any coroutine that was built but not started (for example
            # when setup/cancellation failed before gather).
            for task in tasks:
                close = getattr(task, "close", None)
                if callable(close):
                    close()
            self._shutdown_event.set()
            for task in runner_tasks:
                if not task.done():
                    task.cancel()
            if runner_tasks:
                await asyncio.gather(*runner_tasks, return_exceptions=True)
            await self._shutdown()

    async def _watch_stop_file(self) -> None:
        """Exit gracefully when the supervisor or CLI writes a stop request."""

        path = self.state_dir / "stop"
        while not self._shutdown_event.is_set():
            if path.exists():
                # Leave the file in place: the supervisor also polls it and
                # must not miss a stop merely because the child cleaned up.
                self._shutdown_event.set()
                return
            await asyncio.sleep(1.0)

    async def _shutdown(self) -> None:
        """Graceful shutdown."""
        self.status = DaemonStatus.STOPPING
        self._write_status()

        console.print("\n[yellow]Shutting down daemon...[/yellow]")

        # Cancel active work first, so no task can send a completion after the
        # offline notice or keep using the memory worker while it closes.
        active_items = list(self._active_tasks.items())
        for task_id, async_task in active_items:
            if not async_task.done():
                async_task.cancel()
            self.queue.fail(task_id, "Daemon shutdown")
        if active_items:
            await asyncio.gather(
                *(async_task for _, async_task in active_items),
                return_exceptions=True,
            )

        self._stop_memory_worker()

        # Send shutdown notification via messaging after active tasks stopped.
        try:
            from unboundcode.messaging import get_messenger
            messenger = get_messenger()
            await messenger.notify_shutdown()
            console.print("[dim]Shutdown notification sent[/dim]")
        except Exception as e:
            console.print(f"[dim]Shutdown notification skipped: {e}[/dim]")

        self.status = DaemonStatus.STOPPED
        self._write_status()

        # Clean PID file and release the preferred-worker lock
        if self.write_state and self.pid_file.exists():
            self.pid_file.unlink()
        if self.write_state and self.foreground:
            from unboundcode.service.supervisor import clear_foreground

            clear_foreground(os.getpid())
        if self._holds_worker_lock:
            from unboundcode.service.worker_lock import OWNER_DAEMON, release_worker

            release_worker(OWNER_DAEMON)
            self._holds_worker_lock = False

        console.print("[dim]Daemon stopped.[/dim]")

    def start_background(self) -> int:
        """Start the daemon through the supervisor. Returns its PID."""
        from unboundcode.service.supervisor import DaemonSupervisor

        result = DaemonSupervisor(self.project_path).start()
        return int(result["supervisor_pid"])

    @staticmethod
    def stop_daemon() -> bool:
        """Request a graceful stop through the supervisor and wait for it."""
        from unboundcode.service.supervisor import DaemonSupervisor

        return bool(DaemonSupervisor().stop()["stopped"])

    @staticmethod
    def request_stop() -> bool:
        """Record a stop request without blocking the process that handles it."""
        from unboundcode.service.supervisor import DaemonSupervisor

        return DaemonSupervisor().request_stop()

    @staticmethod
    def is_running() -> bool:
        """Check liveness without ever signalling the process.

        ``os.kill(pid, 0)`` terminated the daemon on Windows; the supervisor
        uses OpenProcess/GetExitCodeProcess and a recorded start time.
        """
        from unboundcode.service.supervisor import DaemonSupervisor

        return bool(DaemonSupervisor().status()["running"])


def main(argv: list[str] | None = None) -> int:
    """``python -m unboundcode.autonomous.daemon`` entry point."""

    import argparse

    parser = argparse.ArgumentParser(description="UnboundCode agent daemon")
    parser.add_argument("--project", default=str(Path.cwd()))
    parser.add_argument("--poll", type=float, default=5.0)
    parser.add_argument("--supervised", action="store_true")
    args = parser.parse_args(argv)
    if args.supervised:
        # The supervisor captures stdout/stderr; task descriptions and model
        # previews must not reach those logs. Keep only hard failures on stderr.
        global console
        console = Console(quiet=True)

    daemon = AgentDaemon(
        project_path=Path(args.project),
        poll_interval=args.poll,
        foreground=not args.supervised,
    )
    try:
        asyncio.run(daemon.run())
    except KeyboardInterrupt:
        return 0
    except SystemExit as error:
        return int(error.code or 0)
    return 0


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())

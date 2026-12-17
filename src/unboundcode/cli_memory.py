"""Human-facing ``unboundcode memory`` commands.

This module exposes schema diagnostics, stats, and transfer (``promote``,
``export``, ``import``, ``doctor --reindex``), and the repository fact-file
workflow (``init``, ``sync``, ``doctor --repo``).
"""

from __future__ import annotations

import asyncio
import functools
import json
import sys
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.prompt import Confirm
from rich.table import Table


class MemoryTyper(typer.Typer):
    """Wrap command callbacks so ``--json`` failures stay machine-readable."""

    def command(self, *args: Any, **kwargs: Any):
        register = super().command(*args, **kwargs)

        def decorate(func):
            @functools.wraps(func)
            def wrapped(*call_args: Any, **call_kwargs: Any):
                try:
                    return func(*call_args, **call_kwargs)
                except (SystemExit, typer.Exit):
                    raise
                except Exception as error:  # noqa: BLE001 - stable CLI error shape
                    if call_kwargs.get("json_output"):
                        _json(
                            {
                                "error": str(error) or error.__class__.__name__,
                                "code": str(
                                    getattr(error, "code", "INTERNAL_ERROR")
                                ),
                            }
                        )
                        raise typer.Exit(1) from error
                    raise

            return register(wrapped)

        return decorate


memory_app = MemoryTyper(
    help="Inspect and maintain long-term memory",
    no_args_is_help=True,
)
console = Console()


def _json(value: Any) -> None:
    typer.echo(json.dumps(value, indent=2, default=str))


def _exit_error(error: Exception, *, json_output: bool) -> None:
    """Exit 1 with the documented JSON error shape when --json is set."""

    message = str(error) or error.__class__.__name__
    if json_output:
        _json(
            {
                "error": message,
                "code": str(getattr(error, "code", "INTERNAL_ERROR")),
            }
        )
    else:
        console.print(f"[red]{message}[/red]")
    raise typer.Exit(1)


def _service(project: str | None = None):
    from unboundcode.runtime import build_memory_service

    return build_memory_service(project_path=project or Path.cwd())


def _recorder():
    """Checkpoint recorder for writes made outside a model turn."""
    from unboundcode.memstore.service import default_recorder

    return default_recorder()


async def forget_fact(
    uid: str,
    *,
    hard: bool = False,
    global_fact: bool = False,
    service: Any | None = None,
    project: str | Path | None = None,
    session_id: str = "cli",
) -> dict[str, Any]:
    """Archive or permanently delete one fact.

    A passed service is used as-is; otherwise one is opened for *project* and
    closed before returning.
    """

    owns_service = service is None
    memory = service or _service(str(project) if project else None)
    try:
        result = await memory.forget_locked(
            uid,
            hard=hard,
            allow_hard_delete=hard,
            allow_global=global_fact,
            session_id=session_id,
            recorder=_recorder(),
            own_batch=True,
        )
    finally:
        if owns_service:
            memory.close()
    if hard:
        from unboundcode.worktrees.paths import project_id as canonical_project_id

        # Dashboard deletes go through audit_service; the CLI path must leave
        # the same audit trail (plan 6.3). Keep the checkout path out of it.
        _audit_transfer(
            "memory.hard_delete",
            project=canonical_project_id(memory.project_path),
            data={"uid": uid},
        )
    return result


async def handle_forget_command(
    line: str,
    *,
    service: Any | None = None,
    session_id: str = "cli",
    output: Console | None = None,
) -> bool:
    """Handle ``/forget`` typed inside an interactive session.

    ``/forget <uid>`` archives the fact, ``--hard`` deletes it permanently, and
    ``--global`` allows a shared fact. Returns ``False`` when *line* is not a
    forget command, so the caller can treat it as chat input.
    """

    text = line.strip()
    lowered = text.lower()
    if lowered != "/forget" and not lowered.startswith("/forget "):
        return False

    out = output or console
    parts = text.split()[1:]
    flags = {part.lower() for part in parts if part.startswith("--")}
    targets = [part for part in parts if not part.startswith("--")]
    if flags - {"--hard", "--global"} or len(targets) != 1:
        out.print("[yellow]Usage: /forget <uid> [--hard] [--global][/yellow]")
        return True

    uid = targets[0]
    hard = "--hard" in flags
    global_fact = "--global" in flags
    if hard:
        scope = " (global fact)" if global_fact else ""
        from unboundcode.agent.terminal_frame import suspended_frame

        with suspended_frame():
            confirmed = await asyncio.to_thread(
                Confirm.ask, f"Permanently delete {uid}{scope}?", default=False
            )
        if not confirmed:
            out.print("[dim]Cancelled.[/dim]")
            return True

    from unboundcode.memstore import MemoryError as MemoryStoreError

    try:
        result = await forget_fact(
            uid,
            hard=hard,
            global_fact=global_fact,
            service=service,
            session_id=session_id,
        )
    except MemoryStoreError as error:
        out.print(f"[red]{error.message}[/red]")
        return True
    except Exception as error:  # noqa: BLE001 - keep the session alive
        out.print(f"[red]Could not forget {uid}: {error}[/red]")
        return True

    if result.get("deleted"):
        out.print(f"[green]Permanently deleted {result['uid']}.[/green]")
    else:
        out.print(f"[green]Archived {result['uid']}.[/green]")
    return True


def is_memory_models_command(text: str) -> bool:
    """True when ``text`` is the in-session memory-models command."""
    stripped = text.strip().lower()
    return stripped == "/memory-models" or stripped.startswith("/memory-models ")


def _memory_notice(console: Console, markup: str, *, spin: bool = False) -> None:
    """Ephemeral feedback above the prompt, like ``/worktree`` notices.

    Mirrors ``cli._worktree_notice`` exactly: when the terminal frame is
    active the message renders as notice rows just above the prompt box
    and clears on the next keypress (new command, new menu, Esc) instead
    of becoming a permanent transcript line. Without a frame it prints
    normally. EVERY short message from this command goes through here —
    while framed, ``console.print`` is captured into the transcript and
    stacks permanently, which is the bug this replaces.
    """
    from rich.text import Text

    frame = None
    try:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
    except Exception:  # noqa: BLE001 - notice is best-effort
        frame = None
    if frame is not None and frame.active:
        try:
            rows = frame._render_rows(  # noqa: SLF001
                Text.from_markup(markup), max(20, console.width - 1)
            )
            if spin:
                frame.start_notice_spin(rows)
            else:
                frame.set_notice(rows)
            return
        except Exception:  # noqa: BLE001 - fall through to print
            pass
    console.print(markup)


def _memory_status_notice(console: Console) -> None:
    """Show the status block as ONE ephemeral notice (replaces, never stacks).

    ``set_notice`` replaces the rows wholesale, so re-showing status on
    every menu pass overwrites the previous block instead of appending
    transcript lines. Without a frame it prints normally (once).
    """
    from rich.text import Text

    lines = _memory_models_status_lines()
    markup = "\n".join(f"  {line}" for line in lines)
    frame = None
    try:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
    except Exception:  # noqa: BLE001 - notice is best-effort
        frame = None
    if frame is not None and frame.active:
        try:
            rows = frame._render_rows(  # noqa: SLF001
                Text.from_markup(markup), max(20, console.width - 1)
            )
            frame.set_notice(rows)
            return
        except Exception:  # noqa: BLE001 - fall through to print
            pass
    for line in lines:
        console.print(f"  {line}")


def _memory_models_status_lines() -> list[str]:
    """Current global memory stage/model state, one line per setting."""
    from unboundcode.config import get_settings
    from unboundcode.memstore import decision_settings, extraction

    cfg = get_settings().memory
    report = decision_settings.view()
    ext = extraction.view()
    rerank_active = "rerank" in report["stages"] or bool(
        getattr(cfg, "reranker", "none") not in (None, "", "none")
    )
    floor_note = (
        "inactive (reranker scoring)" if rerank_active else "active (fallback)"
    )
    return [
        f"Decision model: {report['model'] or 'off'}"
        f"  ·  stages: {', '.join(report['stages']) or 'none'}"
        f"  ·  key: {'set' if report['key_set'] else 'missing'}",
        f"Extraction: {ext['mode']}"
        + (f" · {ext['model']}" if ext.get("model") else "")
        + f"  ·  hosted available: {'yes' if ext['hosted_available'] else 'no'}",
        f"Embedder: {getattr(cfg, 'embedder', '') or 'none'}"
        f"  ·  ONNX reranker: {getattr(cfg, 'reranker', 'none') or 'none'}",
        f"Relevance floor: {floor_note} (automatic, no toggle)",
        "Applies to: all projects (global config, not this session only).",
    ]


def _write_memory_setting(key: str, value: Any) -> None:
    """Write one global ``memory.<key>`` value and update live settings."""
    from unboundcode.config import get_settings
    from unboundcode.memstore import extraction

    data = extraction.read_config()
    memory = data.setdefault("memory", {})
    if not isinstance(memory, dict):
        memory = {}
        data["memory"] = memory
    memory[key] = value
    extraction.write_config(data)
    try:
        setattr(get_settings().memory, key, value)
    except Exception:  # noqa: BLE001 - the file is already written
        pass


def _clear_memory_notice() -> None:
    """Drop any ephemeral notice (menu transitions dismiss feedback)."""
    try:
        from unboundcode.agent.terminal_frame import get_frame

        frame = get_frame()
    except Exception:  # noqa: BLE001 - notices are best-effort
        return
    if frame is not None:
        frame.clear_notice()


def _pick_memory_option(
    console: Console, title: str, items: list[tuple[str, str, str]], default: str
) -> str | None:
    """One navigable pick over (value, label, note) rows; None cancels.

    Opening a picker dismisses the previous notice first: pickers suspend
    the frame, and resume() repaints whatever notice rows are still set,
    so without this a confirmation would survive every menu transition
    (the idle-prompt keypress clear never runs inside a menu).
    """
    _clear_memory_notice()
    from unboundcode.terminal_menu import MenuItem, pick

    rows = [
        MenuItem(value=value, label=label, note=note) for value, label, note in items
    ]
    return pick(console, title, rows, default=default or None)


def _memory_models_menu(agent: Any, console: Console) -> None:
    """Interactive global memory stage/model tweaks (menu based)."""
    from unboundcode.terminal_menu import MenuItem, pick

    while True:
        # Status goes through the notice slot (replaced each pass, never
        # appended to the transcript). The picker suspends the frame, so
        # the status is visible again on resume until the next notice
        # replaces it or the prompt's first keypress clears it.
        _memory_status_notice(console)
        choice = pick(
            console,
            "Memory models & stages (global)",
            [
                MenuItem("decision", "Decision model & stages…", "menu: model, stages, key, test"),
                MenuItem("extraction", "Extraction mode…", "off / local / hosted + light model"),
                MenuItem("recall", "Recall models…", "embedder, ONNX reranker"),
                MenuItem("done", "Done", ""),
            ],
            default="decision",
        )
        if choice is None or choice == "done":
            return
        if choice == "decision":
            from unboundcode.decision_menu import run_decision_menu

            run_decision_menu(console)
            continue
        if choice == "extraction":
            _memory_models_extraction(agent, console)
            continue
        if choice == "recall":
            _memory_models_recall(console)
            continue


def _memory_models_extraction(agent: Any, console: Console) -> None:
    from rich.prompt import Confirm, Prompt

    service = getattr(agent, "memory_service", None)
    if service is None:
        _memory_notice(
            console,
            "[yellow]No memory service on this session; "
            "cannot change extraction.[/yellow]",
        )
        return
    current = service.get_extraction()
    mode = _pick_memory_option(
        console,
        "Extraction mode (global)",
        [
            ("off", "Off", "no extraction"),
            ("local", "Local", "built-in deterministic extraction"),
            ("hosted", "Hosted", "light model produces candidates"),
        ],
        default=str(current.get("mode") or "local"),
    )
    if mode is None:
        return
    model: str | None = current.get("model")
    confirm_hosted = False
    if mode == "hosted":
        chosen = _pick_memory_option(
            console,
            "Hosted light model",
            [
                ("__keep__", "Keep current", str(model or "none configured")),
                ("__custom__", "Custom provider/model…", "e.g. openrouter:openai/gpt-4o-mini"),
            ],
            default="__keep__" if model else "__custom__",
        )
        if chosen is None:
            return
        if chosen == "__custom__":
            from unboundcode.agent.terminal_frame import suspended_frame

            with suspended_frame():
                entered = Prompt.ask("Light model (provider/model)").strip()
            if not entered:
                _memory_notice(console, "[yellow]Cancelled.[/yellow]")
                return
            model = entered
        elif model:
            model = str(model)
        else:
            _memory_notice(console, "[yellow]Choose a custom hosted model first.[/yellow]")
            return
        from unboundcode.agent.terminal_frame import suspended_frame

        with suspended_frame():
            confirmed = Confirm.ask(
                f"Send capped, redacted session digests to {model} for extraction?"
            )
        if not confirmed:
            _memory_notice(console, "[dim]Cancelled.[/dim]")
            return
        confirm_hosted = True
    try:
        payload = service.set_extraction(mode, model=model, confirm_hosted=confirm_hosted)
    except Exception as error:  # noqa: BLE001 - report, keep the session alive
        _memory_notice(console, f"[red]Could not set extraction: {error}[/red]")
        return
    _memory_notice(
        console,
        f"[green]Extraction: {payload['mode']}"
        + (f" · {payload['model']}" if payload.get("model") else "")
        + "[/green]",
    )


def _memory_models_recall(console: Console) -> None:
    from rich.prompt import Prompt

    from unboundcode.config import get_settings

    cfg = get_settings().memory
    choice = _pick_memory_option(
        console,
        "Recall models (global)",
        [
            ("embedder", "Embedder…", str(getattr(cfg, "embedder", "") or "none")),
            ("reranker", "ONNX reranker…", str(getattr(cfg, "reranker", "none") or "none")),
        ],
        default="embedder",
    )
    if choice is None:
        return
    if choice == "embedder":
        value = _pick_memory_option(
            console,
            "Embedder (vector recall)",
            [
                ("BAAI/bge-small-en-v1.5", "bge-small (bundled)", "default, offline"),
                ("__custom__", "Custom model id…", ""),
                ("__off__", "Off (FTS only)", ""),
            ],
            default=str(getattr(cfg, "embedder", "") or ""),
        )
        if value is None:
            return
        if value == "__custom__":
            from unboundcode.agent.terminal_frame import suspended_frame

            with suspended_frame():
                value = Prompt.ask("Embedder model id").strip()
            if not value:
                return
        elif value == "__off__":
            value = ""
        _write_memory_setting("embedder", value)
        _memory_notice(
            console,
            f"[green]Embedder: {value or 'off (FTS only)'}[/green] "
            "[dim]Takes effect for new sessions; vectors rebuild on next use.[/dim]",
        )
        return
    if choice == "reranker":
        current = str(getattr(cfg, "reranker", "none") or "none")
        value = _pick_memory_option(
            console,
            "ONNX reranker (cross-encoder)",
            [
                ("none", "Off", "fused order + relevance floor"),
                ("__custom__", "Custom model dir/name…", "must exist under model_data"),
            ],
            default=current if current != "none" else "none",
        )
        if value is None:
            return
        if value == "__custom__":
            from unboundcode.agent.terminal_frame import suspended_frame

            with suspended_frame():
                value = Prompt.ask("Reranker model dir or name").strip() or "none"
        _write_memory_setting("reranker", value)
        note = (
            " [dim]Takes effect for new sessions; "
            "missing models fall back silently.[/dim]"
            if value != "none"
            else ""
        )
        _memory_notice(console, f"[green]ONNX reranker: {value}[/green]{note}")
        return


async def handle_memory_models_command(
    text: str,
    *,
    agent: Any | None = None,
    output: Console | None = None,
) -> bool:
    """Handle ``/memory-models`` typed inside an interactive session.

    Bare ``/memory-models`` opens the menu (status + pickers). With
    arguments it acts directly, for scripts and quick toggles:

        /memory-models status
        /memory-models extraction off|local|hosted [provider/model]
        /memory-models decision test

    All settings are global (``~/.unboundcode/config.yaml``), shared by
    every project and session — never session-scoped. Returns ``False``
    when *text* is not this command, so the caller treats it as chat input.
    """

    stripped = text.strip()
    if not is_memory_models_command(stripped):
        return False
    out = output or console
    parts = stripped.split()
    sub = parts[1].lower() if len(parts) > 1 else ""

    if sub in ("", "menu"):
        _memory_models_menu(agent, out)
        return True
    if sub == "status":
        _memory_status_notice(out)
        return True
    if sub == "extraction":
        if len(parts) < 3 or parts[2].lower() not in ("off", "local", "hosted"):
            _memory_notice(
                out,
                "[yellow]Usage: /memory-models extraction "
                "off|local|hosted [provider/model][/yellow]",
            )
            return True
        service = (
            getattr(agent, "memory_service", None) if agent is not None else None
        )
        if service is None:
            _memory_notice(
                out,
                "[yellow]No memory service on this session; "
                "cannot change extraction.[/yellow]",
            )
            return True
        mode = parts[2].lower()
        model = " ".join(parts[3:]).strip() or None
        confirm_hosted = False
        if mode == "hosted":
            if model is None:
                model = service.get_extraction().get("model")
            if not model:
                _memory_notice(
                    out,
                    "[yellow]Hosted needs a model: /memory-models "
                    "extraction hosted <provider/model>[/yellow]",
                )
                return True
            from rich.prompt import Confirm

            from unboundcode.agent.terminal_frame import suspended_frame

            with suspended_frame():
                confirmed = Confirm.ask(
                    f"Send capped, redacted session digests to {model} "
                    "for extraction?"
                )
            if not confirmed:
                _memory_notice(out, "[dim]Cancelled.[/dim]")
                return True
            confirm_hosted = True
        try:
            payload = service.set_extraction(
                mode, model=model, confirm_hosted=confirm_hosted
            )
        except Exception as error:  # noqa: BLE001 - report, keep the session alive
            _memory_notice(out, f"[red]Could not set extraction: {error}[/red]")
            return True
        _memory_notice(
            out,
            f"[green]Extraction: {payload['mode']}"
            + (f" · {payload['model']}" if payload.get("model") else "")
            + "[/green]",
        )
        return True
    if sub == "decision":
        if len(parts) > 2 and parts[2].lower() == "test":
            from unboundcode.memstore import decision_settings

            try:
                result = decision_settings.test_call()
            except Exception as error:  # noqa: BLE001 - report, keep the session alive
                _memory_notice(out, f"[red]Decision test failed: {error}[/red]")
                return True
            _memory_notice(
                out,
                f"[green]Decision test ok: P(durable)={result['probability']:.2f}, "
                f"{result['latency_ms']:.0f} ms, ${result['cost_usd']:.6f}[/green]",
            )
            return True
        from unboundcode.decision_menu import run_decision_menu

        run_decision_menu(out)
        return True

    _memory_notice(
        out,
        "[yellow]Usage: /memory-models [status|"
        "extraction off|local|hosted [model]|decision [test]][/yellow]",
    )
    return True


def _audit_transfer(action: str, *, project: str, data: dict[str, Any]) -> None:
    """Record a CLI memory transfer without logging fact content."""

    try:
        from unboundcode.auth.audit import AuditEvent, AuditEventType, AuditLog

        AuditLog().log_now(
            AuditEvent(
                event_type=AuditEventType.SERVICE_REQUEST,
                capability=action,
                data={"project": project, **data},
            )
        )
    except Exception:
        pass


@memory_app.command("doctor")
def doctor(
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    repo: bool = typer.Option(False, "--repo", help="Also check repo indexing state"),
    reindex: bool = typer.Option(
        False, "--reindex", help="Rebuild repo facts from the tracked files"
    ),
    recheck: bool = typer.Option(
        False, "--recheck", help="Rehash sources and mark changed facts needs_review"
    ),
    consolidate: bool = typer.Option(
        False, "--consolidate", help="Merge active duplicate keys"
    ),
    prune: bool = typer.Option(
        False, "--prune", help="Archive unused low-value unsourced facts"
    ),
    backup: bool = typer.Option(
        True, "--backup/--no-backup", help="Back up the index before reindexing"
    ),
    check: bool = typer.Option(
        False, "--check", help="Exit 1 when any check fails (pre-commit and CI gate)"
    ),
    schema: bool = typer.Option(
        False, "--schema", help="Exit 1 when schema objects are missing or integrity fails"
    ),
    requeue_stale: bool = typer.Option(
        False, "--requeue-stale", help="Reset expired job leases immediately"
    ),
    bench: bool = typer.Option(
        False, "--bench", help="Measure embedding, search, and KNN latency"
    ),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Check the schema, FTS5 support, integrity, and queue state."""

    from unboundcode.memstore import MemoryError
    from unboundcode.memstore.bench import peak_memory_mb, run_bench
    from unboundcode.memstore.doctor import doctor as run_doctor
    from unboundcode.memstore.migrate import reindex_repo

    # Record the peak before the service loads the bundled model, so the bench
    # can report the real load delta (plan 10.6).
    baseline_mb = peak_memory_mb() if bench else None
    service = _service(project or None)
    try:
        rebuilt = None
        if reindex:
            try:
                rebuilt = reindex_repo(service, backup=backup)
            except MemoryError as error:
                _exit_error(error, json_output=json_output)
        rechecked = service.staleness() if recheck else None
        consolidated = service.consolidate() if consolidate else None
        requeued = None
        if requeue_stale:
            from unboundcode.memstore import jobs

            requeued = jobs.requeue_stale(service.store)
        pruned = service.prune() if prune else None
        measured = (
            run_bench(service, peak_before=baseline_mb) if bench else None
        )
        checked = run_doctor(service, repo=repo)
        if measured is not None:
            checked["bench"] = measured
        if requeued is not None:
            checked["requeue_stale"] = requeued
        if rechecked is not None:
            checked["recheck"] = rechecked
        if consolidated is not None:
            checked["consolidate"] = consolidated
        if pruned is not None:
            checked["prune"] = pruned
        if rebuilt is not None:
            checked["reindex"] = rebuilt
            checked["ok"] = bool(checked["ok"] and rebuilt["ok"])
        report = checked
    finally:
        service.close()
    schema_broken = (
        any(report["schema"]["missing"].values())
        or report["schema"]["integrity"] != "ok"
        or not report["schema"]["fts5"]
    )
    # Computed before ``schema`` (the flag) is shadowed by the schema dict below.
    failed = (not report["ok"]) or (schema and schema_broken)
    if json_output:
        _json(report)
        if failed:
            raise typer.Exit(1)
        return
    schema = report["schema"]
    console.print(
        f"[bold]Database:[/bold] {schema['db_path']} "
        f"(schema {schema['user_version']}/{schema['expected_user_version']})"
    )
    console.print(
        f"SQLite {schema['sqlite_version']} · integrity {schema['integrity']} · "
        f"FTS5 {'ok' if schema['fts5'] else 'unavailable'}"
    )
    retired = report.get("retired_config_keys") or []
    if retired:
        console.print(
            "Retired config keys (ignored in v3): " + ", ".join(retired)
        )
    decision_info = report.get("decision") or {}
    if decision_info.get("configured"):
        status = "key set" if decision_info.get("available") else "key missing"
        console.print(
            f"Decision model: {decision_info.get('model')} ({status}) \u00b7 "
            f"stages {', '.join(decision_info.get('stages') or []) or 'none'}"
        )
        if decision_info.get("data_leaves"):
            console.print(
                "Sends: candidate, neighbour, memory, and recent query text "
                f"to {decision_info.get('destination')} (secrets redacted)"
            )
        if decision_info.get("bypassed"):
            console.print(
                "Bypassed: the light model for decisions (it still produces candidates)"
            )
    else:
        console.print(
            "Decision model: off (deterministic gate and fused recall order)"
        )
    missing = schema["missing"]
    if any(missing.values()):
        for kind, names in missing.items():
            if names:
                console.print(f"[red]Missing {kind}:[/red] {', '.join(names)}")
    else:
        console.print("[green]Schema objects present.[/green]")
    counts = report["stats"]
    console.print(
        f"Facts: {counts['total']} · sources: {counts['sources']} · jobs: {counts['jobs']}"
    )
    if repo:
        repo_report = report["repo"]
        if not repo_report["available"]:
            console.print("Repo: no .unboundcode/memory directory in this checkout")
        else:
            console.print(
                f"Repo: {repo_report['project_path']} "
                f"({repo_report['files']} fact files, "
                f"{len(repo_report['parse_errors'])} parse errors, "
                f"{len(repo_report['duplicate_uids'])} duplicate uid groups, "
                f"{len(repo_report['duplicate_hashes'])} duplicate hashes, "
                f"{len(repo_report['missing_sources'])} missing sources, "
                f"{len(repo_report['ignored'])} ignored files)"
            )
            for problem in repo_report["ignored"]:
                console.print(
                    f"[red]Ignored fact file:[/red] {problem['path']} "
                    f"({problem['source']}:{problem['line']})"
                )
            for problem in repo_report["parse_errors"]:
                console.print(f"[red]Parse error:[/red] {problem['path']}: {problem['message']}")
            if repo_report["conflicts"]:
                console.print(
                    "[yellow]Merge conflicts:[/yellow] "
                    + ", ".join(repo_report["conflicts"])
                )
    if reindex:
        rebuilt = report["reindex"]
        console.print(
            f"Reindexed {rebuilt['indexed']} facts across "
            f"{len(rebuilt['worktrees'])} checkout(s); "
            f"{rebuilt['deleted']} old repo rows dropped."
        )
        for error in rebuilt["errors"]:
            location = error.get("path", "reindex")
            console.print(f"[red]{location}:[/red] {error.get('message', error)}")
    if recheck:
        console.print(f"Rechecked sources: {len(report['recheck'])} now need review.")
    if consolidate:
        console.print(
            f"Consolidated {report['consolidate']['groups']} duplicate groups."
        )
    if prune:
        console.print(
            f"Archived {len(report['prune']['archived'])} facts; "
            f"removed {report['prune']['removed_use_rows']} old usage rows."
        )
    if bench:
        measured = report["bench"]
        embed = measured["embedding_ms"]
        knn = measured["knn_ms"]
        console.print(
            "Bench: "
            f"embed {f'{embed:.2f} ms' if embed is not None else 'n/a'} · "
            f"search p50 {measured['search_p50_ms']:.2f} ms · "
            f"p95 {measured['search_p95_ms']:.2f} ms · "
            f"KNN {f'{knn:.2f} ms' if knn is not None else 'n/a'} · "
            f"peak {measured['peak_mb_after']} MiB"
        )
    if failed:
        raise typer.Exit(1)


@memory_app.command("init")
def init(
    path: str | None = typer.Argument(None, help="Repository root (default: cwd)"),
    repo: bool = typer.Option(False, "--repo", help="Create repo-owned memory files"),
    fix_ignore: bool = typer.Option(
        False, "--fix-ignore", help="Rewrite a directory ignore rule when needed"
    ),
    project: str = typer.Option("", "--project", help="Repository root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Create .unboundcode/memory/config.toml and facts/ for this repository."""

    if not repo:
        console.print(
            "[yellow]Repo mode is the only file-backed mode; pass --repo.[/yellow]"
        )
        raise typer.Exit(2)
    service = _service(project or path)
    try:
        result = asyncio.run(
            service.init_repo_locked(
                fix_ignore=fix_ignore, recorder=_recorder(), own_batch=True
            )
        )
    finally:
        service.close()
    if json_output:
        _json(result)
        return
    console.print(f"Initialized repo memory in {result['repo_root']}")
    if result["created"]:
        console.print(f"Created {result['memory_dir']}/config.toml")
    if result["gitignore_changed"]:
        console.print("Updated .gitignore for repo memory")
    console.print("Commit these files: " + ", ".join(result["files"]))


@memory_app.command("sync")
def sync(
    project: str = typer.Option("", "--project", help="Repository root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Index this checkout's fact files and mark changed sources for review."""

    service = _service(project or None)
    try:
        report = service.sync_repo()
    finally:
        service.close()
    if json_output:
        _json(report)
    else:
        if not report["available"]:
            console.print("[yellow]No .unboundcode/memory directory in this checkout.[/yellow]")
        elif not report["initialized"]:
            console.print("[yellow]Repo memory exists but has no config.toml.[/yellow]")
        else:
            if report["conflicts"]:
                console.print(
                    f"[yellow]{len(report['conflicts'])} fact file(s) have merge conflicts "
                    "and were skipped. Any earlier version stays active.[/yellow]"
                )
                for conflict in report["conflicts"]:
                    console.print(f"[yellow]Merge conflict:[/yellow] {conflict}")
                console.print(
                    "Fix the conflict markers in git, commit, then run this command again."
                )
            console.print(
                f"Indexed {report['indexed']} fact files, {report['unchanged']} unchanged, "
                f"{report['removed']} removed, {report['archived']} archived."
            )
        for error in report["errors"]:
            console.print(f"[red]{error['path']}:[/red] {error['message']}")
    if not report["ok"]:
        raise typer.Exit(1)


def _run_decision_evals(
    *,
    decisions_file: str,
    triage_file: str,
    rerank_file: str,
    light_model: str,
    seed: bool,
    limit: int,
    json_output: bool,
) -> None:
    """Decision, triage, and rerank reports share one config and one service."""

    from unboundcode.config import get_settings
    from unboundcode.memstore import decision as decision_mod
    from unboundcode.memstore import decision_settings
    from unboundcode.memstore import eval as eval_mod

    memory = get_settings().memory
    client = None
    client_error = ""
    try:
        client = decision_mod.build_decision_client(memory)
    except Exception as exc:  # noqa: BLE001 - report bad config, do not crash the eval
        client_error = str(exc)
    review, act = decision_mod.probability_bands(memory)
    reports: dict[str, Any] = {}
    failed = False

    if decisions_file:
        cases = eval_mod.load_decision_cases(decisions_file)
        report = eval_mod.run_decision_eval(
            cases,
            client=client,
            light_model=light_model,
            act=act,
            review=review,
        )
        reports["decisions"] = report
        failed = failed or not report["ok"]

    if triage_file:
        if client is None:
            reports["triage"] = {
                "ok": False,
                # A configured model with no key is not "not configured"; say
                # which blocker to fix (plan 13.5).
                "error": client_error
                or decision_settings.unavailable_reason(),
            }
            failed = True
        else:
            report = eval_mod.run_triage_eval(
                eval_mod.load_extract_cases(triage_file),
                client=client,
                act=act,
                review=review,
            )
            reports["triage"] = report
            failed = failed or not report["ok"]

    if rerank_file:
        service = _service()
        try:
            pairs = eval_mod.load_pairs(rerank_file)
            if seed:
                eval_mod.seed_pairs(service, pairs)
            report = eval_mod.run_rerank_eval(service, pairs, limit=limit)
        finally:
            service.close()
        reports["rerank"] = report
        failed = failed or not report["ok"]

    if json_output:
        _json(reports)
    else:
        if decisions_file:
            report = reports["decisions"]
            console.print(f"Decision eval: {report['cases']} case(s)")
            for name, row in report["methods"].items():
                console.print(
                    f"  {name}: relation {row['relation_accuracy']:.2f}, "
                    f"target {row['target_accuracy']:.2f} "
                    f"({row['target_accuracy_targeted']:.2f} on updates)"
                )
            for row in report["calibration"]:
                console.print(
                    f"  calibration {row['band']}: {row['cases']} case(s), "
                    f"error {row['error_rate']:.2f}"
                )
            console.print(
                f"  act band ({report['bands']['act']['threshold']:.2f}): "
                f"{report['bands']['act']['cases']} case(s), "
                f"error {report['bands']['act']['error_rate']:.2f}"
            )
            console.print(
                f"  review band ({report['bands']['review']['threshold']:.2f}): "
                f"{report['bands']['review']['cases']} case(s), "
                f"error {report['bands']['review']['error_rate']:.2f}"
            )
            if client is None:
                console.print(
                    "[yellow]No decision model is usable; only deterministic"
                    " (and optional light-model) methods were scored.[/yellow]"
                )
        if triage_file:
            report = reports["triage"]
            if report.get("error"):
                console.print(f"[red]Triage eval unavailable:[/red] {report['error']}")
            else:
                console.print(
                    f"Triage eval: {report['cases']} case(s), precision "
                    f"{report['precision']:.2f}, recall {report['recall']:.2f}, "
                    f"dropped {report['dropped']}"
                )
                for row in report["calibration"]:
                    console.print(
                        f"  calibration {row['band']}: {row['cases']} case(s), "
                        f"error {row['error_rate']:.2f}"
                    )
                console.print(
                    f"  act band ({report['bands']['act']['threshold']:.2f}): "
                    f"{report['bands']['act']['cases']} case(s), "
                    f"error {report['bands']['act']['error_rate']:.2f}"
                )
                console.print(
                    f"  review band ({report['bands']['review']['threshold']:.2f}): "
                    f"{report['bands']['review']['cases']} case(s), "
                    f"error {report['bands']['review']['error_rate']:.2f}"
                )
                if report.get("fallback_cases"):
                    console.print(
                        f"  [yellow]{report['fallback_cases']} case(s) fell "
                        "back; the score is not a clean measurement.[/yellow]"
                    )
        if rerank_file:
            report = reports["rerank"]
            base = report["baseline"]
            used = report["reranked"]
            console.print(
                f"Rerank eval: {report['cases']} case(s) at {report['limit']}\n"
                f"  baseline: recall {base['recall_at_k']:.2f}, MRR {base['mrr']:.2f}, "
                f"p95 {base['p95_ms']:.0f} ms\n"
                f"  decision: recall {used['recall_at_k']:.2f}, MRR {used['mrr']:.2f}, "
                f"p95 {used['p95_ms']:.0f} ms\n"
                f"  added p50 {report['p50_added_ms']:.0f} ms, "
                f"p95 {report['p95_added_ms']:.0f} ms, "
                f"{report['decision_calls']} call(s), "
                f"${report['cost_per_1000_usd']:.4f}/1000 queries"
            )
            gate = report["gate"]
            if not report.get("decision_reranker_active"):
                console.print(
                    "  [yellow]No decision model is usable; only the baseline "
                    "was measured.[/yellow]"
                )
            elif all(gate.values()):
                console.print("  [green]Gate passed.[/green]")
            else:
                console.print("  [yellow]Gate not passed; keep rerank off.[/yellow]")

    if failed:
        raise typer.Exit(1)


@memory_app.command("eval")
def evaluate(
    seed: bool = typer.Option(
        False, "--seed", help="Save the built-in pair facts before evaluating"
    ),
    pairs: str = typer.Option(
        "", "--pairs", help="JSON/JSONL pair file; default is the built-in 30"
    ),
    extract_file: str = typer.Option(
        "", "--extract", help="Labeled transcript file for extraction precision/recall"
    ),
    decisions_file: str = typer.Option(
        "", "--decisions", help="Labeled candidate/neighbour file for decision accuracy"
    ),
    triage_file: str = typer.Option(
        "", "--triage", help="Labeled transcript file for durable-candidate triage"
    ),
    rerank_file: str = typer.Option(
        "", "--rerank", help="Question/fact file for decision-rerank recall and latency"
    ),
    light_model: str = typer.Option(
        "", "--light-model", help="Also score decision cases with this light model"
    ),
    model: str = typer.Option(
        "", "--model", help="Measure the hosted extraction path with this model"
    ),
    limit: int = typer.Option(5, "--limit", help="Recall cutoff"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Measure recall, extraction, decision, triage, or rerank quality."""

    if decisions_file or triage_file or rerank_file:
        _run_decision_evals(
            decisions_file=decisions_file,
            triage_file=triage_file,
            rerank_file=rerank_file,
            light_model=light_model,
            seed=seed,
            limit=limit,
            json_output=json_output,
        )
        return

    if extract_file:
        from unboundcode.memstore.eval import load_extract_cases, run_extract_eval

        cases = load_extract_cases(extract_file)
        report = run_extract_eval(cases, model=model)
        if json_output:
            _json(report)
        else:
            console.print(
                f"precision: {report['precision']:.2f}  "
                f"recall: {report['recall']:.2f} "
                f"({report['found']}/{report['expected']}, "
                f"{report['candidates']} candidates)"
            )
            for fact_type, counts in sorted(report["by_type"].items()):
                console.print(
                    f"  {fact_type}: recall "
                    f"{counts['found']}/{counts['expected']}, precision "
                    f"{counts['matched']}/{counts['candidates']}"
                )
        if not report["ok"]:
            raise typer.Exit(1)
        return

    from unboundcode.memstore.eval import (
        DEFAULT_PAIRS,
        load_pairs,
        run_eval,
        seed_pairs,
    )

    chosen = load_pairs(pairs) if pairs else list(DEFAULT_PAIRS)
    service = _service()
    try:
        if seed:
            seed_pairs(service, chosen)
        report = run_eval(service, chosen, limit=limit)
    finally:
        service.close()
    if json_output:
        _json(report)
    else:
        console.print(
            f"recall@{report['limit']}: {report['recall_at_k']:.2f} "
            f"({report['hits']}/{report['cases']})"
        )
        for detail in report["details"]:
            if detail["rank"] is None:
                console.print(f"[yellow]miss:[/yellow] {detail['query']}")
    if not report["ok"]:
        raise typer.Exit(1)


@memory_app.command("prune")
def prune(
    days: int = typer.Option(0, "--days", help="Override prune_after_days"),
    hard: bool = typer.Option(False, "--hard", help="Also purge old archived rows"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Archive unused low-value facts; never pinned or user-authored facts."""

    service = _service()
    try:
        report = service.prune(days=days or None, hard=hard)
    finally:
        service.close()
    if json_output:
        _json(report)
        return
    console.print(
        f"Archived {len(report['archived'])} facts; "
        f"removed {report['removed_use_rows']} old usage rows."
    )


@memory_app.command("digest")
def digest(
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Build the deterministic project digest fact."""

    service = _service(project or None)
    try:
        fact = service.digest()
    finally:
        service.close()
    if fact is None:
        console.print("[yellow]No active facts to digest.[/yellow]")
        return
    if json_output:
        _json(fact.to_dict(include_sources=True))
    else:
        console.print(f"Digest [{fact.id}]: {fact.content}")


@memory_app.command("related")
def related(
    uid: str = typer.Argument(..., help="Memory id or uid"),
    rel: str = typer.Option("", "--rel", help="Limit to one relation"),
    depth: int = typer.Option(1, "--depth", help="1-3 hops"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """List linked facts from one memory."""

    service = _service()
    try:
        rows = service.related(uid, rel=rel or None, depth=depth)
    finally:
        service.close()
    payload = [
        {
            "uid": item["fact"].uid,
            "rel": item["rel"],
            "depth": item["depth"],
            "content": item["fact"].content,
        }
        for item in rows
    ]
    if json_output:
        _json(payload)
        return
    if not payload:
        console.print("No linked memories.")
        return
    for item in payload:
        console.print(
            f"[{item['uid']}] {item['rel']} depth={item['depth']} "
            f"\u00b7 {item['content'][:120]}"
        )


@memory_app.command("stats")
def stats(json_output: bool = typer.Option(False, "--json", help="Stable JSON output")) -> None:
    """Show fact counts by type, scope, and status."""

    service = _service()
    try:
        data = service.stats()
    finally:
        service.close()
    if json_output:
        _json(data)
        return
    console.print(f"[bold]{data['total']}[/bold] facts in {data['db_path']}")
    table = Table()
    table.add_column("Group")
    table.add_column("Value")
    table.add_column("Count", justify="right")
    for group in ("by_type", "by_scope", "by_status", "jobs"):
        for key, count in data.get(group, {}).items():
            table.add_row(group, str(key), str(count))
    console.print(table)


@memory_app.command("status")
def status(
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Show extraction mode, counts, repo state, and failed jobs."""

    from unboundcode.worktrees.paths import project_id as canonical_project_id

    service = _service(project or None)
    try:
        extraction = service.get_extraction()
        project_counts = service.counts(project_path=service.project_path)
        global_counts = service.counts(global_only=True)
        failed = service.list_jobs(
            project_id=canonical_project_id(service.project_path), status="failed"
        )
        repo = service.repo_report()
        payload = {
            "project": service.project_path,
            "db_path": str(service.db_path),
            "extraction": extraction,
            "project_counts": project_counts,
            "global_counts": global_counts,
            "failed_jobs": [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "tries": job.tries,
                    "last_error": (job.last_error or "")[:500] or None,
                }
                for job in failed
            ],
            "repo": repo,
        }
    finally:
        service.close()
    if json_output:
        _json(payload)
        return
    print_extraction = payload["extraction"]
    console.print(
        f"[bold]Memory[/bold] {payload['project']} \u00b7 "
        f"extraction {print_extraction['mode']}"
        + (f" ({print_extraction['model']})" if print_extraction.get("model") else "")
    )
    console.print(
        f"Project facts: {payload['project_counts']['total']} \u00b7 "
        f"pending {payload['project_counts']['pending']} \u00b7 "
        f"needs review {payload['project_counts']['needs_review']} \u00b7 "
        f"global {payload['global_counts']['total']}"
    )
    if payload["repo"].get("available"):
        console.print(
            f"Repo: {payload['repo'].get('files', 0)} fact files \u00b7 "
            f"{len(payload['repo'].get('parse_errors', []))} parse errors"
        )
    else:
        console.print("Repo: not initialized (run memory init --repo)")
    if payload["failed_jobs"]:
        console.print(f"[red]{len(payload['failed_jobs'])} failed job(s).[/red]")


@memory_app.command("projects")
def projects(json_output: bool = typer.Option(False, "--json", help="Stable JSON output")) -> None:
    """List the same project catalog as the dashboard picker."""

    from unboundcode.web.projects import list_projects

    payload = list_projects()
    if json_output:
        _json(payload)
        return
    if not payload["projects"]:
        console.print("No projects found. Start a session in a repository first.")
        return
    table = Table(title="Projects")
    table.add_column("ID")
    table.add_column("Name")
    table.add_column("Facts", justify="right")
    table.add_column("State")
    table.add_column("Root")
    for row in payload["projects"]:
        table.add_row(
            row["id"],
            row["name"],
            str(row["fact_count"]),
            "missing" if row["missing"] else row["repo_state"],
            row["root"],
        )
    console.print(table)


def _worktree_filter(service: Any, value: str) -> str | None:
    if value == "all":
        return None
    if value in ("this", ""):
        from unboundcode.worktrees.paths import is_within

        # Same rule as the dashboard: cwd is only "this" when it belongs to
        # the selected project; otherwise use the main checkout.
        checkout = service.worktree_path
        return checkout if is_within(checkout, service.project_path) else service.project_path
    from unboundcode.memstore.util import normalize_path, path_key
    from unboundcode.worktrees.paths import is_within, worktree_entries

    selected = normalize_path(value)
    known = {path_key(service.project_path)}
    if is_within(service.worktree_path, service.project_path):
        known.add(path_key(service.worktree_path))
    try:
        known.update(path_key(entry.path) for entry in worktree_entries(service.project_path))
    except Exception:
        pass
    if path_key(selected) not in known:
        raise typer.BadParameter(
            "worktree is not registered for this project", param_hint="--worktree"
        )
    return selected


def _fact_row(
    fact: Any, service: Any, *, with_presence: bool = False
) -> dict[str, Any]:
    row = {
        "uid": fact.uid,
        "type": fact.type,
        "scope": fact.scope,
        "status": fact.status,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "content": fact.content[:240],
        "tags": fact.tags[:10],
        "sources": len(fact.sources),
        "file_path": fact.file_path,
        "updated_at": fact.updated_at,
        "created_by": fact.created_by,
    }
    if with_presence:
        from unboundcode.memstore.util import path_key
        from unboundcode.worktrees.paths import is_within

        checkout = service.worktree_path
        if not is_within(checkout, service.project_path):
            checkout = service.project_path
        current = path_key(checkout)
        paths = {
            path_key(source.worktree_path)
            for source in fact.sources
            if source.worktree_path
        }
        row["presence"] = {
            "this": not paths or current in paths,
            "other": bool(paths - {current}),
        }
    return row


@memory_app.command("facts")
def facts(
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    scope: str = typer.Option("project", "--scope", help="project or global"),
    status_filter: str = typer.Option("", "--status", help="Status filter"),
    type_filter: str = typer.Option("", "--type", help="Type filter"),
    query: str = typer.Option("", "--query", "-q", help="Subject/content search"),
    worktree: str = typer.Option("this", "--worktree", help="this, all, or a path"),
    limit: int = typer.Option(50, "--limit", help="Maximum rows (1-100)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """List compact fact rows for the dashboard-equivalent filters."""

    if scope not in ("project", "global"):
        console.print("[red]scope must be project or global[/red]")
        raise typer.Exit(2)
    service = _service(project or None)
    try:
        selected = _worktree_filter(service, worktree)
        rows = service.list_facts(
            project_path=service.project_path,
            scope=None if scope == "project" else "global",
            scopes=("project", "file") if scope == "project" else None,
            status=status_filter or None,
            type=type_filter or None,
            query=query or None,
            limit=max(1, min(limit, 100)),
            worktree_path=selected,
            with_sources=True,
            include_global=True,
        )
        payload = [
            _fact_row(fact, service, with_presence=(worktree == "all"))
            for fact in rows
        ]
    finally:
        service.close()
    if json_output:
        _json(payload)
        return
    if not payload:
        console.print("No facts match these filters.")
        return
    table = Table(title="Facts")
    table.add_column("UID")
    table.add_column("Type")
    table.add_column("Status")
    table.add_column("Subject")
    table.add_column("Content")
    if worktree == "all":
        table.add_column("Presence")
    for row in payload:
        values = [
            row["uid"][:8],
            row["type"],
            row["status"],
            row["subject"],
            row["content"][:80],
        ]
        if worktree == "all":
            presence = row["presence"]
            values.append(
                "this checkout"
                if presence["this"]
                else "other worktree"
                if presence["other"]
                else "not checked out"
            )
        table.add_row(*values)
    console.print(table)


@memory_app.command("show")
def show(
    uid: str = typer.Argument(..., help="Memory uid"),
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Show one fact with sources, links, and recent events."""

    service = _service(project or None)
    try:
        fact = service.get(uid)
        links = service.store.fetchall(
            "SELECT source_id, target_id, rel, strength FROM memory_link "
            "WHERE source_id = ? OR target_id = ?",
            (fact.id, fact.id),
        )
        payload = {
            **fact.to_dict(include_sources=True),
            "links": [dict(row) for row in links],
            "events": service.store.events(fact.id, limit=20),
        }
    finally:
        service.close()
    if json_output:
        _json(payload)
        return
    console.print(
        f"[bold]{payload['uid']}[/bold] \u00b7 {payload['type']} \u00b7 {payload['status']}"
    )
    console.print(payload["content"])
    if payload.get("rationale"):
        console.print(f"[dim]Rationale: {payload['rationale']}[/dim]")
    for source in payload.get("sources", []):
        console.print(f"Source: {source['path']}")


@memory_app.command("confirm")
def confirm(
    uid: str = typer.Argument(..., help="Memory uid"),
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Clear needs_review or promote a pending candidate."""

    service = _service(project or None)
    try:
        fact = asyncio.run(
            service.confirm_locked(
                uid, session_id="cli:memory", recorder=_recorder(), own_batch=True
            )
        )
    finally:
        service.close()
    if json_output:
        _json(fact.to_dict(include_sources=True))
    else:
        console.print(f"Confirmed {fact.uid} ({fact.status}).")


@memory_app.command("supersede")
def supersede(
    uid: str = typer.Argument(..., help="Memory uid"),
    content: str = typer.Option("", "--content", help="Replacement content"),
    file: str = typer.Option("", "--file", help="Read replacement content from a file"),
    reason: str = typer.Option("", "--reason", help="Why the fact changed"),
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Write a replacement and keep the old fact linked as history."""

    if bool(content) == bool(file):
        console.print("[red]Provide exactly one of --content or --file[/red]")
        raise typer.Exit(2)
    body = content
    if file:
        body = Path(file).read_text(encoding="utf-8").strip()
    if not body:
        console.print("[red]Replacement content is empty[/red]")
        raise typer.Exit(1)
    service = _service(project or None)
    try:
        before = service.get(uid)
        result = asyncio.run(
            service.supersede_locked(
                uid,
                body,
                reason=reason,
                session_id="cli:memory",
                recorder=_recorder(),
                own_batch=True,
            )
        )
    finally:
        service.close()
    if json_output:
        _json(
            {
                "uid": result.fact.uid,
                "superseded_uid": before.uid,
                "fact": result.fact.to_dict(include_sources=True),
            }
        )
    else:
        console.print(f"Superseded {before.uid} with {result.fact.uid}.")


@memory_app.command("forget")
def forget(
    uid: str = typer.Argument(..., help="Memory uid"),
    hard: bool = typer.Option(
        False,
        "--hard",
        help="Permanently delete the fact (requires memory.allow_hard_delete=true)",
    ),
    global_fact: bool = typer.Option(
        False, "--global", help="Allow deleting a global fact"
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the hard-delete confirmation"),
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Archive a fact, or permanently delete it with --hard."""

    if hard and not yes:
        if json_output or not sys.stdin.isatty():
            message = "hard delete requires --yes in a non-interactive shell"
            if json_output:
                _json({"error": message, "code": "CONFIRMATION_REQUIRED"})
            else:
                console.print(f"[red]{message}[/red]")
            raise typer.Exit(1)
        scope = " (global fact)" if global_fact else ""
        if not typer.confirm(f"Permanently delete {uid}{scope}?"):
            raise typer.Exit(1)

    from unboundcode.memstore import MemoryError as MemoryStoreError

    try:
        result = asyncio.run(
            forget_fact(
                uid,
                hard=hard,
                global_fact=global_fact,
                project=project or None,
                session_id="cli:memory",
            )
        )
    except MemoryStoreError as error:
        if json_output:
            _json({"error": str(error), "code": error.code})
        else:
            console.print(f"[red]{error}[/red]")
        raise typer.Exit(1) from error
    if json_output:
        _json(result)
    elif hard:
        console.print(f"Permanently deleted {result['uid']}.")
    else:
        console.print(f"Archived {result['uid']}.")


@memory_app.command("extraction")
def extraction(
    mode: str = typer.Argument(None, help="off, local, or hosted"),
    model: str = typer.Option("", "--model", help="provider/model for Hosted"),
    yes: bool = typer.Option(False, "--yes", help="Skip the hosted confirmation"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Show or change the global extraction mode."""

    service = _service()
    try:
        if mode is None:
            payload = service.get_extraction()
        else:
            if mode not in ("off", "local", "hosted"):
                console.print("[red]mode must be off, local, or hosted[/red]")
                raise typer.Exit(2)
            confirm_hosted = False
            if mode == "hosted":
                # Reuse the configured model when --model is omitted, exactly
                # like the dashboard switch.
                chosen = model or service.get_extraction().get("model") or ""
                if not yes:
                    if not sys.stdin.isatty():
                        console.print(
                            "[red]Hosted requires --yes in a non-interactive shell.[/red]"
                        )
                        raise typer.Exit(1)
                    console.print(
                        f"Model: [bold]{chosen or 'not configured'}[/bold]"
                    )
                    console.print(
                        "Sends: user messages, final assistant messages, commit "
                        "messages, and a diff stat. Tool output is dropped, secrets "
                        "are redacted, and the digest is capped."
                    )
                    if not typer.confirm(
                        f"Send capped, redacted session digests to {chosen}?"
                    ):
                        raise typer.Exit(1)
                model = chosen
                confirm_hosted = True
            try:
                payload = service.set_extraction(
                    mode, model=model or None, confirm_hosted=confirm_hosted
                )
            except Exception as error:
                _exit_error(error, json_output=json_output)
    finally:
        service.close()
    if json_output:
        _json(payload)
        return
    console.print(
        f"Extraction: {payload['mode']}"
        + (f" \u00b7 {payload['model']}" if payload.get("model") else "")
    )
    console.print(f"Provider: {payload.get('provider') or 'not configured'}")
    console.print(
        "Hosted available: "
        + ("yes" if payload.get("hosted_available") else "no")
    )
    console.print(
        "Last hosted job: "
        + str(payload.get("last_hosted_job_at") or "never")
    )
    if payload.get("unavailable_reason"):
        console.print(f"[yellow]{payload['unavailable_reason']}[/yellow]")
    if payload.get("decision_model"):
        console.print(f"Decision model: {payload['decision_model']}")
    if payload.get("decision_note"):
        console.print(f"[dim]{payload['decision_note']}[/dim]")


@memory_app.command("decide")
def decide(
    action: str = typer.Argument(None, help="test"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Open the decision-model menu, or make one test call with ``test``."""

    from unboundcode.memstore import decision, decision_settings

    report = decision_settings.view()
    if action in (None, ""):
        if json_output:
            _json(report)
            return
        if sys.stdin.isatty() and sys.stdout.isatty():
            from unboundcode.decision_menu import run_decision_menu

            run_decision_menu(console)
            return
        _print_decision_status(report)
        return
    if action != "test":
        console.print("[red]decide accepts only the `test` action[/red]")
        raise typer.Exit(2)
    if not report["available"]:
        reason = decision_settings.unavailable_reason()
        payload = {
            **report,
            "ok": False,
            "error": reason,
            "fallback": report["fallbacks"],
        }
        if json_output:
            _json(payload)
        else:
            console.print(f"[red]Decision model unavailable:[/red] {reason}")
            console.print(
                "Fallback: the deterministic gate for candidates, the regex "
                "path for triage, and the fused order for recall."
            )
        raise typer.Exit(1)
    try:
        result = decision_settings.test_call()
    except decision.DecisionError as error:
        payload = {
            **report,
            "ok": False,
            "error": error.reason,
            "fallback": report["fallbacks"],
        }
        if json_output:
            _json(payload)
        else:
            console.print(f"[red]Decision call failed:[/red] {error.reason}")
            console.print(
                "Fallback: candidates stay pending ADDs, triage keeps the regex "
                "candidates, and recall keeps the fused order."
            )
        raise typer.Exit(1)
    payload = {**report, **result, "ok": True}
    if json_output:
        _json(payload)
        return
    console.print(
        f"[green]Decision call ok:[/green] "
        f"P(durable)={payload['probability']:.2f} \u00b7 "
        f"{payload['latency_ms']:.0f} ms \u00b7 "
        f"${payload['cost_usd']:.6f}"
    )
    _print_decision_status(report)


def _print_decision_status(report: dict[str, Any]) -> None:
    """Print the same status header as the menu (plan 13.2)."""

    if not report.get("configured"):
        console.print(
            "Decision model: [bold]off[/bold] \u00b7 deterministic gate and "
            "fused recall order"
        )
        return
    status = "key set" if report.get("available") else "key missing"
    console.print(
        f"Decision model: [bold]{report.get('model')}[/bold] ({status}) \u00b7 "
        f"stages {', '.join(report.get('stages') or []) or 'none'}"
    )
    if report.get("data_leaves"):
        console.print(
            "Sends: candidate, neighbour, memory, and recent query text to "
            f"{report.get('destination')} (secrets redacted)"
        )
    if report.get("bypassed"):
        console.print(
            "Bypasses: the light model for decisions (it still produces candidates)"
        )
    console.print(
        "Fallbacks: candidates -> deterministic gate, triage -> regex "
        "candidates, rerank -> ONNX or fused order"
    )
    thresholds = report.get("thresholds") or {}
    if thresholds:
        console.print(
            "Bands: review "
            f"{float(thresholds.get('review', 0.0)):.2f}, act "
            f"{float(thresholds.get('act', 0.0)):.2f}"
        )


@memory_app.command("jobs")
def jobs_command(
    status_filter: str = typer.Option("", "--status", help="pending, running, done, or failed"),
    retry: int = typer.Option(0, "--retry", help="Retry one failed job id"),
    limit: int = typer.Option(20, "--limit", help="Maximum rows"),
    project: str = typer.Option("", "--project", help="Project root (default: cwd)"),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """List queue items or retry one failed job."""

    from unboundcode.worktrees.paths import project_id as canonical_project_id

    service = _service(project or None)
    try:
        if retry:
            project_key = canonical_project_id(service.project_path)
            payload: Any = {
                "queued": service.retry_job(retry, project_id=project_key)
            }
            _audit_transfer(
                "memory.job_retry", project=project_key, data={"job_id": retry}
            )
        else:
            rows = service.list_jobs(
                project_id=canonical_project_id(service.project_path),
                status=status_filter or None,
                limit=max(1, min(limit, 100)),
            )
            payload = [
                {
                    "id": job.id,
                    "kind": job.kind,
                    "status": job.status,
                    "tries": job.tries,
                    "last_error": (job.last_error or "")[:500] or None,
                    "created_at": job.created_at,
                }
                for job in rows
            ]
    finally:
        service.close()
    if json_output:
        _json(payload)
        return
    if retry:
        console.print(f"Retried job {retry}.")
        return
    if not payload:
        console.print("No jobs found.")
        return
    table = Table(title="Jobs")
    table.add_column("ID")
    table.add_column("Kind")
    table.add_column("Status")
    table.add_column("Tries")
    table.add_column("Error")
    for row in payload:
        table.add_row(
            str(row["id"]),
            row["kind"],
            row["status"],
            str(row["tries"]),
            row["last_error"] or "",
        )
    console.print(table)


@memory_app.command("promote")
def promote(
    dry_run: bool = typer.Option(
        True, "--dry-run/--apply", help="Show the plan, or export when --apply is set"
    ),
    backup: bool = typer.Option(
        True, "--backup/--no-backup", help="Back up the index before writing"
    ),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Preview or export project facts into repo fact files."""

    from unboundcode.memstore import MemoryError
    from unboundcode.memstore.migrate import to_repo as export_to_repo

    service = _service()
    try:
        try:
            report = export_to_repo(service, dry_run=dry_run, backup=backup)
        except MemoryError as error:
            _exit_error(error, json_output=json_output)
    finally:
        service.close()

    if json_output:
        _json(report)
        return
    if report["dry_run"]:
        console.print(
            f"Would export {report.get('would_export', 0)} of "
            f"{report['candidates']} project facts into repo files."
        )
        console.print("Nothing was written.")
    else:
        console.print(
            f"Exported {report['exported']} fact files "
            f"({report['candidates']} candidates, {report['skipped']} skipped)."
        )
        for path in report["files"]:
            console.print(f"  {path}")
    for error in report["errors"]:
        console.print(f"[red]{error['uid']}:[/red] {error['message']}")


@memory_app.command("export")
def export(
    file: str | None = typer.Argument(
        None, help="JSONL output path, or - for standard output"
    ),
    out: str = typer.Option(
        "-", "--out", help="JSONL output path, or - for standard output"
    ),
    yes: bool = typer.Option(
        False, "--yes", help="Accepted so non-interactive scripts can pass it"
    ),
    project: str = typer.Option(
        "", "--project", help="Limit to this project; global facts stay included"
    ),
    json_output: bool = typer.Option(False, "--json", help="Summary as JSON on stderr"),
) -> None:
    """Stream facts and links to JSONL."""

    from unboundcode.memstore.migrate import export_path

    del yes  # export only reads; the flag keeps the documented CLI shape
    service = _service(project or None)
    try:
        try:
            report = export_path(
                service,
                file or out,
                project_path=service.project_path if project else None,
            )
        except Exception as error:
            _exit_error(error, json_output=json_output)
    finally:
        service.close()
    _audit_transfer(
        "memory.export",
        project=project,
        data={"facts": report["facts"], "links": report["links"]},
    )
    if json_output:
        typer.echo(json.dumps(report, indent=2, default=str), err=True)
    else:
        typer.echo(
            f"Exported {report['facts']} facts and {report['links']} links "
            f"({report['bytes']} bytes).",
            err=True,
        )


@memory_app.command("import")
def import_(
    file: str | None = typer.Argument(
        None, help="JSONL input path, or - for standard input"
    ),
    source: str = typer.Option(
        "", "--from", help="JSONL input path, or - for standard input"
    ),
    apply: bool = typer.Option(
        False, "--apply/--dry-run", help="Write facts; the default only counts them"
    ),
    yes: bool = typer.Option(False, "--yes", help="Skip the import confirmation"),
    project: str = typer.Option(
        "", "--project", help="Project path used when a record has none"
    ),
    json_output: bool = typer.Option(False, "--json", help="Stable JSON output"),
) -> None:
    """Import facts and links from a JSONL export."""

    from unboundcode.memstore.migrate import import_path

    chosen = file or source
    if not chosen:
        console.print("[red]Provide FILE or --from.[/red]")
        raise typer.Exit(2)
    # ``--yes`` confirms and applies, matching the documented non-interactive
    # form; --apply remains for interactive callers.
    write = apply or yes
    if write and not yes:
        if json_output or not sys.stdin.isatty():
            message = "import requires --yes in a non-interactive shell"
            if json_output:
                _json({"error": message, "code": "CONFIRMATION_REQUIRED"})
            else:
                console.print(f"[red]{message}[/red]")
            raise typer.Exit(1)
    service = _service(project or None)
    try:
        try:
            if write and not yes:
                # N12: show the total and global fact count before writing.
                preview = import_path(service, chosen, dry_run=True)
                global_count = int(preview.get("global_facts", 0))
                if not typer.confirm(
                    f"Import {preview.get('imported', 0)} facts "
                    f"({global_count} global facts are shared across every session) "
                    f"from {chosen}?"
                ):
                    raise typer.Exit(1)
            report = import_path(service, chosen, dry_run=not write)
        except typer.Exit:
            raise
        except Exception as error:
            _exit_error(error, json_output=json_output)
    finally:
        service.close()
    _audit_transfer(
        "memory.import",
        project=project,
        data={
            "dry_run": bool(report["dry_run"]),
            "imported": report["imported"],
            "skipped": report["skipped"],
            "links": report["links"],
        },
    )
    if json_output:
        _json(report)
        return
    prefix = "Would import" if report["dry_run"] else "Imported"
    console.print(
        f"{prefix} {report['imported']} facts "
        f"({report['skipped']} skipped, {report.get('global_facts', 0)} global), "
        f"{report['links']} links."
    )
    for error in report["errors"]:
        location = error.get("line") or error.get("uid", "?")
        console.print(f"[red]{location}:[/red] {error['message']}")

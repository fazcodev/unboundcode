"""Interactive session browser shared by ``/sessions`` and ``unboundcode sessions``.

Sessions are grouped by the project directory recorded in each session's meta
line, newest activity first. Grouping reuses the arrow-key terminal picker: a
project heading is a non-selectable row, so the highlight and Enter only ever
land on a session. Deleting refreshes the list from disk, refuses the session
that is currently running and any session open in another live terminal, and
reports what remains.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from unboundcode.sessions.manager import SessionKey, SessionStore
from unboundcode.sessions.open_lock import open_holder
from unboundcode.terminal_menu import MenuItem, pick

NO_PROJECT = "(no project recorded)"


def _key_text(value: Any) -> str:
    """Canonical session-key text; a bare id belongs to the chat agent."""

    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.startswith("agent:"):
        return text
    return f"agent:unboundcode:{text}"


def _count_sessions(store: SessionStore) -> int:
    try:
        return sum(
            1
            for path in store.sessions_dir.glob("*.jsonl")
            if path.is_file()
        )
    except OSError:
        return 0


def collect_rows(
    limit: int = 20,
    *,
    store: SessionStore | None = None,
) -> list[dict[str, Any]]:
    """Saved sessions plus their attachment state, newest first."""

    from unboundcode.messaging_attach import AttachmentStore

    store = store or SessionStore()
    attachments = AttachmentStore()
    try:
        attachments.prune_stale()
    except Exception:  # noqa: BLE001 - a corrupt store must not hide sessions
        pass
    rows = store.list_sessions(limit=max(1, limit))
    for row in rows:
        try:
            records = attachments.for_session(row["key"])
        except Exception:  # noqa: BLE001 - attachments are decoration here
            records = []
        row["attached"] = bool(records)
        row["attachment_profile"] = records[0].get("profile") if records else None
        try:
            holder = open_holder(store.sessions_dir, SessionKey.parse(str(row["key"])))
        except Exception:  # noqa: BLE001 - annotation is decoration
            holder = None
        row["open_elsewhere"] = holder is not None
        row["open_pid"] = holder.get("pid") if holder else None
    return rows


def project_label(path: str) -> str:
    """Show the project path with the home directory folded to ``~``."""

    value = (path or "").strip()
    if not value:
        return NO_PROJECT
    home = str(Path.home())
    if value == home:
        return "~"
    for separator in (os.sep, "/"):
        prefix = home + separator
        if value.startswith(prefix):
            return "~" + value[len(home) :]
    return value


def group_rows(
    rows: Iterable[dict[str, Any]],
) -> OrderedDict[str, list[dict[str, Any]]]:
    """Group sessions by project, keeping the newest-first order."""

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for row in rows:
        groups.setdefault(
            project_label(str(row.get("project_path") or "")), []
        ).append(row)
    return groups


def relative_time(timestamp: Any, *, now: float | None = None) -> str:
    moment = float(timestamp or 0)
    if not moment:
        return "-"
    current = time.time() if now is None else now
    delta = max(0.0, current - moment)
    if delta < 90:
        return "just now"
    if delta < 3_600:
        return f"{int(delta // 60)}m ago"
    if delta < 86_400:
        return f"{int(delta // 3_600)}h ago"
    if delta < 7 * 86_400:
        return f"{int(delta // 86_400)}d ago"
    return time.strftime("%Y-%m-%d", time.localtime(moment))


def session_note(row: dict[str, Any], *, now: float | None = None) -> str:
    """One line of facts: messages, activity, and attachment state."""

    parts = [
        f"{int(row.get('message_count') or 0)} msgs",
        relative_time(row.get("updated_at"), now=now),
    ]
    if row.get("attachment_profile"):
        parts.append(f"attached: {row['attachment_profile']}")
    elif row.get("attached"):
        parts.append("attached")
    if row.get("open_elsewhere"):
        pid = row.get("open_pid")
        parts.append(f"open in another terminal (pid {pid})" if pid else "open in another terminal")
    agent_id = str(row.get("agent_id") or "")
    if agent_id and agent_id != "unboundcode":
        # Subagent and tool sessions share the store; name their owner so a
        # chat session is never confused with one of them.
        parts.append(f"agent: {agent_id}")
    return " · ".join(parts)


def session_preview(row: dict[str, Any]) -> str:
    """One-line summary of what a session was about (its opening prompt)."""

    return " ".join(str(row.get("preview") or "").split())


def session_items(
    rows: Sequence[dict[str, Any]],
    *,
    now: float | None = None,
) -> list[MenuItem]:
    """Project headings interleaved with one selectable row per session."""

    items: list[MenuItem] = []
    for project, group in group_rows(rows).items():
        items.append(MenuItem("", f"── {project} ──", selectable=False))
        for row in group:
            items.append(
                MenuItem(
                    str(row["key"]),
                    str(row.get("session_id") or row["key"]),
                    session_note(row, now=now),
                    detail=session_preview(row),
                )
            )
    return items


def print_session_table(console: Console, rows: Sequence[dict[str, Any]]) -> None:
    """Plain table for pipes, ``--json``, and non-interactive shells."""

    if not rows:
        console.print("[dim]No saved sessions.[/dim]")
        return
    table = Table(title="Sessions")
    table.add_column("Session", style="cyan", no_wrap=True)
    table.add_column("Context")
    table.add_column("Project")
    table.add_column("Last activity")
    table.add_column("Messages", justify="right")
    table.add_column("Attached")
    for row in rows:
        table.add_row(
            row["session_id"],
            session_preview(row) or "-",
            (row.get("project_path") or "-")[-50:],
            time.strftime(
                "%Y-%m-%d %H:%M", time.localtime(row.get("updated_at") or 0)
            ),
            str(row.get("message_count", 0)),
            row.get("attachment_profile") or "-",
        )
    console.print(table)


def run_session_browser(
    console: Console,
    *,
    limit: int = 20,
    current_key: str | None = None,
    store: SessionStore | None = None,
    stop: threading.Event | None = None,
) -> str | None:
    """Browse sessions; Enter returns the highlighted key, Delete removes it.

    The session that is currently running and any session open in another live
    terminal are never deleted. Deleting refreshes the rows from disk, so the
    page fills with the next saved session instead of looking empty while
    sessions still exist.
    """

    store = store or SessionStore()
    rows = collect_rows(limit, store=store)
    if not rows:
        console.print("[dim]No saved sessions.[/dim]")
        return None
    total = _count_sessions(store)
    by_key = {str(row["key"]): row for row in rows}
    raw_current = str(current_key).strip() if current_key else ""
    protected = _key_text(current_key)

    def is_current(value: str, row: dict[str, Any]) -> bool:
        if not raw_current:
            return False
        if _key_text(value) == protected:
            return True
        # A caller that passes only the conversation id still protects the
        # row that carries that id, whatever agent prefix it has.
        return ":" not in raw_current and str(row.get("session_id") or "") == raw_current

    title = "Sessions (grouped by project)"
    if total > len(rows):
        title = f"{title} · {len(rows)} of {total}"

    def items() -> list[MenuItem]:
        return session_items(rows)

    def refresh() -> str | None:
        nonlocal rows, total, by_key
        try:
            fresh = collect_rows(limit, store=store)
        except Exception as error:  # noqa: BLE001 - keep the picker alive
            return str(error)
        rows = fresh
        total = _count_sessions(store)
        by_key = {str(row["key"]): row for row in rows}
        return None

    def delete(value: str) -> tuple[list[MenuItem], str]:
        row = by_key.get(value)
        if row is None:
            refresh()
            return items(), f"Session {value} was already gone."
        session_id = row.get("session_id") or value
        if is_current(value, row):
            return items(), "You are in this session; it cannot be deleted."
        try:
            key = SessionKey.parse(value)
        except ValueError:
            return items(), f"Session {value} was already gone."
        try:
            holder = open_holder(store.sessions_dir, key)
        except Exception:  # noqa: BLE001 - open state is advisory here
            holder = None
        if holder is not None:
            pid = holder.get("pid")
            where = f" (pid {pid})" if pid else ""
            return (
                items(),
                f"Session {session_id} is open in another terminal{where}; "
                "close it first.",
            )
        try:
            deleted = store.delete(value)
        except OSError as error:
            return items(), f"Could not delete session {session_id}: {error}"
        if not deleted:
            refresh()
            return items(), f"Session {session_id} was already gone."
        # Drop the deleted row before refreshing so even a failed refresh
        # never shows it again.
        rows[:] = [item for item in rows if str(item["key"]) != value]
        by_key.pop(value, None)
        error = refresh()
        if error:
            return (
                items(),
                f"Deleted session {session_id}, but the list did not refresh: "
                f"{error}",
            )
        count = total
        noun = "session" if count == 1 else "sessions"
        return items(), f"Deleted session {session_id}. {count} saved {noun} left."

    try:
        picked = pick(
            console,
            title,
            items(),
            searchable=True,
            hint="↑/↓ choose    Enter open    Del delete    Esc cancel",
            on_delete=delete,
            stop=stop,
        )
    except KeyboardInterrupt:
        # Ctrl+C must restore the terminal and return to the chat, not leave
        # the picker's key reader running behind a dead prompt.
        return None
    return picked if picked in by_key else None


__all__ = [
    "NO_PROJECT",
    "collect_rows",
    "group_rows",
    "print_session_table",
    "project_label",
    "relative_time",
    "run_session_browser",
    "session_items",
    "session_note",
    "session_preview",
]

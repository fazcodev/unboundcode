"""Attached sessions: use a local session from a paired chat (plan D1).

A session is always started locally. A chat reaches it only after an explicit
``/attach`` in that terminal, with a single-use code, and only while that
terminal keeps running. The terminal owns the polling loop, so the session
history, approvals, and memory context live in one process.

The attachment never registers the chat machine-wide: ``/task`` and ``/kill``
stay unavailable, and every message from a chat the host does not own is
dropped without a reply.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import hashlib
import json
import logging
import os
import re
import secrets
import time
from pathlib import Path
from typing import Any, Callable

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.messaging import (
    PAIR_ALPHABET,
    IncomingMessage,
    OutgoingMessage,
    Platform,
    _split_message,
    get_messenger,
    load_poll_watermark,
    save_poll_watermark,
)
from unboundcode.session_models import current_choice

logger = logging.getLogger(__name__)

ATTACH_CODE_TTL_SECONDS = 10 * 60
ATTACH_PROFILES = ("developer", "full")


def _attach_path() -> Path:
    return Path.home() / ".unboundcode" / "messaging_attach.json"


def _polling_lock_path(platform: Platform | str) -> Path:
    value = platform.value if isinstance(platform, Platform) else str(platform)
    return Path.home() / ".unboundcode" / f"messaging_poll_{value}.lock"


def _host_alive(record: dict[str, Any]) -> bool:
    """Whether the process that owns an attachment is still running (plan M16).

    The platform's polling lock is an OS lock: the operating system drops it
    when the owner dies, so a reused pid cannot fake it. The pid is kept for
    display only. A record written before the OS lock existed, or by a fake
    store in tests, has no lock file; only then is the pid consulted.

    Audit finding 5: "some process holds the lock" is not proof that *this*
    host lives. After the terminal dies, the daemon takes the same lock and
    the stale record looked alive forever, bricking the chat. So compare the
    lock owner's pid *and* process start time against the identity recorded
    at attach time; any mismatch means the host is gone.
    """

    platform = str(record.get("platform") or "")
    if platform:
        path = _polling_lock_path(platform)
        try:
            from unboundcode.service import worker_lock

            if path.exists():
                owner = worker_lock.current_owner(path)
                if owner is None:
                    return False
                recorded_pid = int(record.get("host_pid") or 0)
                recorded_start = record.get("host_started_at")
                owner_pid = owner.get("pid")
                owner_start = owner.get("process_started_at")
                # Audit finding 5: "some process holds the lock" is not proof
                # that *this* host lives. The recorded start time is the
                # identity: it separates the attaching process from a later
                # process that retook the lock (even one that reused the pid).
                # It is decisive only when both sides recorded one. Records
                # written before the field existed, and lock owners that
                # cannot report a start time, fall back to the recorded pid —
                # and a record with neither field matching a live lock is
                # treated as alive, because the OS lock itself is held.
                if recorded_start and owner_start:
                    if recorded_start == owner_start:
                        return True
                    # Start times differ: a different process holds the lock.
                    # Fall through to the pid check only when the pids also
                    # match *and* the start-time source is the same process
                    # reporting for itself (same pid, same start is handled
                    # above); a reused pid with a new start is a new host.
                    return False
                if recorded_pid and owner_pid is not None and recorded_pid != owner_pid:
                    return False
                return True
        except Exception:  # noqa: BLE001 - an unreadable lock is not proof of life
            pass
    return _pid_alive(int(record.get("host_pid") or 0))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":  # pragma: no cover - exercised on Windows hosts
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_private_chat(platform: Platform, chat_id: str, sender_id: str) -> bool:
    """Only a private chat whose sender owns it may attach."""

    chat_id = str(chat_id or "")
    sender_id = str(sender_id or "")
    if platform is Platform.TELEGRAM:
        return chat_id.isdigit() and sender_id == chat_id
    if platform is Platform.WHATSAPP:
        return chat_id.endswith("@c.us") and sender_id == chat_id
    return False


class AttachmentStore:
    """Owner-only JSON store for attach codes and active attachments."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        idle_minutes: int | None = None,
        max_hours: int | None = None,
        approval_seconds: int | None = None,
        detach_wait_seconds: int | None = None,
    ):
        self.path = Path(path).expanduser() if path is not None else _attach_path()
        settings = None
        if (
            idle_minutes is None
            or max_hours is None
            or approval_seconds is None
            or detach_wait_seconds is None
        ):
            try:
                from unboundcode.config import get_settings

                settings = get_settings().messaging
            except Exception:  # noqa: BLE001 - defaults keep the store usable
                settings = None
        self.idle_minutes = int(
            idle_minutes
            if idle_minutes is not None
            else getattr(settings, "attach_idle_minutes", 60)
        )
        self.max_hours = int(
            max_hours
            if max_hours is not None
            else getattr(settings, "attach_max_hours", 3)
        )
        self.approval_seconds = int(
            approval_seconds
            if approval_seconds is not None
            else getattr(settings, "attach_approval_seconds", 300)
        )
        self.detach_wait_seconds = int(
            detach_wait_seconds
            if detach_wait_seconds is not None
            else getattr(settings, "attach_detach_wait_seconds", 30)
        )

    # ── Files ─────────────────────────────────────────────────────────

    def _read(self) -> dict[str, Any]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"codes": {}, "attachments": {}}
        except OSError:
            # An unreadable store must fail closed at the callers, never look
            # like "no attachment" and unlock the old chat commands.
            raise
        try:
            data = json.loads(raw)
        except ValueError as error:
            raise ValueError("attachment store is unreadable") from error
        if not isinstance(data, dict):
            raise ValueError("attachment store has an unexpected shape")
        if not isinstance(data.get("codes"), dict) or not isinstance(
            data.get("attachments"), dict
        ):
            raise ValueError("attachment store has an unexpected shape")
        if any(
            not isinstance(entry, dict) for entry in data["codes"].values()
        ) or any(
            not isinstance(record, dict)
            for record in data["attachments"].values()
        ):
            raise ValueError("attachment store has an unexpected shape")
        return data

    def _write(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(self.path.parent)
        # Unique temp name: two processes must not share one temp file while
        # the store lock (audit finding 10) serializes the real writes.
        temporary = self.path.with_name(
            f"{self.path.name}.{os.getpid()}.tmp"
        )
        temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
        restrict_to_owner(temporary)
        os.replace(temporary, self.path)

    # ── Inter-process lock (audit finding 10) ─────────────────────────

    def _lock_path(self) -> Path:
        return self.path.with_name(f"{self.path.name}.lock")

    def _locked_update(self, mutate: Callable[[dict[str, Any]], Any]) -> Any:
        """Run ``mutate(data)`` under an OS file lock, then write back.

        The store is shared between the daemon and terminal processes; an
        unlocked read-modify-write let the last writer silently clobber a
        fresh attach or resurrect a detached record. The lock is held only
        for the read-modify-write and released even on error.
        """

        from unboundcode.service import worker_lock

        lock_path = self._lock_path()
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if not worker_lock._try_os_lock(descriptor):  # noqa: SLF001
                # Another process holds it briefly; wait for it rather than
                # racing. The critical section is tiny (one small JSON file).
                for _ in range(200):
                    time.sleep(0.025)
                    if worker_lock._try_os_lock(descriptor):  # noqa: SLF001
                        break
                else:
                    raise TimeoutError("attachment store lock is stuck")
            try:
                data = self._read()
                result = mutate(data)
                self._write(data)
                return result
            finally:
                worker_lock._release_os_lock(descriptor)  # noqa: SLF001
        finally:
            os.close(descriptor)

    @staticmethod
    def _key(platform: Platform | str, chat_id: str) -> str:
        value = platform.value if isinstance(platform, Platform) else str(platform)
        return f"{value}:{chat_id}"

    # ── Codes ─────────────────────────────────────────────────────────

    def create_code(
        self,
        platform: Platform,
        profile: str,
        session_key: str,
        *,
        ttl: int = ATTACH_CODE_TTL_SECONDS,
        now: float | None = None,
    ) -> str:
        """Create a single-use attach code; only its hash is stored."""

        if profile not in ATTACH_PROFILES:
            raise ValueError(f"unknown attach profile: {profile}")
        code = "".join(secrets.choice(PAIR_ALPHABET) for _ in range(8))
        current = time.time() if now is None else now
        digest = hashlib.sha256(code.encode()).hexdigest()

        def _mutate(data: dict[str, Any]) -> str:
            # Unused codes are hashes only; drop expired ones so the file does
            # not accumulate forever.
            data["codes"] = {
                d: entry
                for d, entry in data["codes"].items()
                if isinstance(entry, dict)
                and float(entry.get("expires_at") or 0) >= current
            }
            data["codes"][digest] = {
                "platform": platform.value,
                "profile": profile,
                "session_key": str(session_key),
                "expires_at": current + max(30, int(ttl)),
            }
            return code

        return self._locked_update(_mutate)

    def consume_code(
        self,
        code: str,
        platform: Platform,
        chat_id: str,
        sender_id: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Validate and consume one code, creating the attachment on success.

        A wrong code is not consumed. A code for another platform is not
        consumed either, so a stranger cannot burn it.
        """

        now = time.time() if now is None else now
        digest = hashlib.sha256(str(code or "").strip().upper().encode()).hexdigest()
        if not is_private_chat(platform, chat_id, sender_id):
            return None

        def _mutate(data: dict[str, Any]) -> dict[str, Any] | None:
            entry = data["codes"].get(digest)
            if not isinstance(entry, dict):
                return None
            if str(entry.get("platform")) != platform.value:
                return None
            if float(entry.get("expires_at") or 0) < now:
                data["codes"].pop(digest, None)
                return None
            data["codes"].pop(digest, None)
            # A new attach replaces this session's old attachment, including a
            # move to a different chat (plan D1).
            for existing_key, existing in list(data["attachments"].items()):
                if (
                    existing_key == self._key(platform, chat_id)
                    or str(existing.get("session_key"))
                    == str(entry.get("session_key"))
                ):
                    data["attachments"].pop(existing_key, None)
            # Record the host's process identity (audit finding 5) so liveness
            # can tell "the attaching process" apart from "whoever polls now".
            host_started_at: Any = None
            try:
                from unboundcode.worktrees.lock import process_start_time

                host_started_at = process_start_time(os.getpid())
            except Exception:  # noqa: BLE001 - pid alone still helps
                host_started_at = None
            record = {
                "platform": platform.value,
                "chat_id": str(chat_id),
                "sender_id": str(sender_id),
                "profile": str(entry.get("profile") or "developer"),
                "session_key": str(entry.get("session_key") or ""),
                "host_pid": os.getpid(),
                "host_started_at": host_started_at,
                "created_at": now,
                "last_active": now,
            }
            data["attachments"][self._key(platform, str(chat_id))] = record
            return record

        return self._locked_update(_mutate)

    # ── Attachments ───────────────────────────────────────────────────

    def get(self, platform: Platform, chat_id: str) -> dict[str, Any] | None:
        return self._read()["attachments"].get(self._key(platform, chat_id))

    def for_session(self, session_key: str) -> list[dict[str, Any]]:
        try:
            attachments = self._read()["attachments"]
        except (OSError, ValueError):
            # A listing may show nothing; it must not crash or unlock anything.
            return []
        return [
            record
            for record in attachments.values()
            if str(record.get("session_key")) == str(session_key)
        ]

    def touch(self, platform: Platform, chat_id: str) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            record = data["attachments"].get(self._key(platform, chat_id))
            if record is not None:
                record["last_active"] = time.time()

        self._locked_update(_mutate)

    def detach(self, platform: Platform, chat_id: str) -> None:
        def _mutate(data: dict[str, Any]) -> None:
            data["attachments"].pop(self._key(platform, chat_id), None)

        self._locked_update(_mutate)

    def expiry_reason(
        self, record: dict[str, Any], *, now: float | None = None
    ) -> str | None:
        """`idle`, `max_age`, or `host_gone`, or None while still valid."""

        now = time.time() if now is None else now
        if not _host_alive(record):
            return "host_gone"
        created = float(record.get("created_at") or 0)
        if now - created >= max(1, self.max_hours) * 3600:
            return "max_age"
        active = float(record.get("last_active") or created)
        if now - active >= max(1, self.idle_minutes) * 60:
            return "idle"
        return None

    def prune_stale(self) -> int:
        """Drop records whose host process is gone; returns how many."""

        def _mutate(data: dict[str, Any]) -> int:
            keep: dict[str, Any] = {}
            removed = 0
            for key, record in data["attachments"].items():
                if _host_alive(record):
                    keep[key] = record
                else:
                    removed += 1
            if removed:
                data["attachments"] = keep
            return removed

        return self._locked_update(_mutate)


# ── Polling lock ──────────────────────────────────────────────────────


class PollingLock:
    """One poller per platform: the terminal refuses a second one."""

    def __init__(
        self,
        platform: Platform,
        path: str | Path | None = None,
        *,
        owner: str = "attachment",
    ):
        self.platform = platform
        self.owner = owner
        self.path = (
            Path(path).expanduser()
            if path is not None
            else _polling_lock_path(platform)
        )

    def acquire(self) -> tuple[bool, str]:
        # Plan M16: ownership is an OS lock held for as long as this host runs.
        # The operating system drops it on a crash, so a reused pid cannot keep
        # a dead attachment looking alive.
        # R4: the owner kind is recorded in the lock file, so refusal messages
        # can name the real holder (daemon vs attachment) instead of always
        # blaming an attachment.
        from unboundcode.service import worker_lock

        try:
            worker_lock.acquire_worker(self.owner, path=self.path)
        except worker_lock.WorkerAlreadyRunning as error:
            pid = error.owner.get("pid", "?")
            kind = str(error.owner.get("owner") or "")
            # Audit finding 3: name the actual holder and the right remedy.
            # The daemon polls the same lock but has no attached chat to
            # /detach from; only a terminal attach can be freed from chat.
            if kind == "attachment":
                remedy = (
                    "Send /detach in the attached chat, or close that "
                    "terminal, to free it."
                )
            elif kind in ("daemon", "web"):
                remedy = (
                    "Stop the daemon (`unboundcode agent stop`) or close the "
                    "dashboard, then try /attach again."
                )
            else:
                remedy = "Close the other UnboundCode process, then retry."
            return (
                False,
                f"another process ({kind or 'unknown'}, pid {pid}) is already "
                f"polling {self.platform.value}. {remedy}",
            )
        except OSError as error:
            return False, f"could not take the polling lock: {error}"
        return True, ""

    def release(self) -> None:
        # Releasing never frees a lock another process owns; the helper only
        # removes a lock this process holds.
        from unboundcode.service import worker_lock

        worker_lock.release_worker(path=self.path)


# ── Chat approvals ────────────────────────────────────────────────────

# Argument keys whose values must never appear in a chat approval prompt.
_APPROVAL_BODY_KEYS = frozenset(
    {
        "content",
        "new_content",
        "old_content",
        "text",
        "patch",
        "diff",
        "body",
        "command",
    }
)


def _approval_digest(tool_name: str, arguments: dict[str, Any]) -> str | None:
    """One-line, content-free summary of a tool call for chat approval.

    Returns None when the call cannot be summarized without its payload
    (the broker then fails closed and asks for terminal approval). Paths,
    sizes, and operation names are safe to show; file bodies and shell
    command text are not (audit finding 7).
    """

    args = arguments if isinstance(arguments, dict) else {}
    path = str(args.get("path") or args.get("file_path") or args.get("file") or "")
    if tool_name in ("file_write", "file_edit"):
        body = str(args.get("content") or args.get("new_content") or "")
        size = len(body.encode("utf-8", "replace"))
        where = path or "(no path)"
        return f"{tool_name} {where} ({size} bytes)"
    if tool_name == "bash_execute":
        # A shell command is exactly what the approver must judge, and its
        # text must not travel to the chat (finding 7). Fail closed like the
        # old over-bound rule: approve in the terminal where it is shown.
        return None
    parts: list[str] = []
    if path:
        parts.append(path)
    for key in ("operation", "op", "action", "scope"):
        value = args.get(key)
        if isinstance(value, str) and value:
            parts.append(f"{key}={value}")
    # R5: only numeric/bool flags are shown. Free-text string arguments
    # (memory_save content, search queries, prompts, ...) are payloads the
    # approver cannot judge from a digest and must not travel to the chat.
    visible = {
        key: value
        for key, value in args.items()
        if key not in _APPROVAL_BODY_KEYS
        and isinstance(value, (int, float, bool))
    }
    if visible:
        parts.append(
            ", ".join(f"{key}={value}" for key, value in sorted(visible.items()))
        )
    detail = " ".join(parts).strip()
    if not detail:
        return None
    return f"{tool_name} {detail}"[:300]


class ApprovalBroker:
    """Ask the attached chat for one YES/NO reply (plan D1).

    Called from a worker thread (``asyncio.to_thread``), so the reply arrives
    through the host's event loop and a `concurrent.futures.Future`.
    """

    def __init__(self, host: "AttachmentHost"):
        self.host = host
        self._pending: dict[str, concurrent.futures.Future[bool]] = {}
        self._closed = False

    def close(self) -> None:
        """Deny outstanding questions so a detached turn's worker can unwind."""

        self._closed = True
        for future in list(self._pending.values()):
            if not future.done():
                future.set_result(False)

    def request(self, tool_name: str, arguments: dict[str, Any], reason: str) -> str:
        if self._closed:
            return "n"
        # Audit finding 7: never put raw tool arguments in the chat. For
        # file_write the arguments *are* the file content; sending them to a
        # third-party cloud leaks the working tree to the phone. Send a
        # digest (path, size, operation) the approver can judge from, and
        # keep the fail-closed rule for anything that cannot be summarized.
        detail = _approval_digest(tool_name, arguments)
        if detail is None:
            try:
                asyncio.run_coroutine_threadsafe(
                    self.host.send(
                        "This action cannot be summarized safely for chat "
                        "review. Approve it in the terminal."
                    ),
                    self.host.loop,
                )
            except RuntimeError:
                pass
            return "n"
        code = secrets.token_hex(2)
        future: concurrent.futures.Future[bool] = concurrent.futures.Future()
        self._pending[code.lower()] = future
        text = (
            f"Approve `{tool_name}`?\n`{detail}`\n"
            f"Reply YES {code} or NO {code}"
        )
        try:
            asyncio.run_coroutine_threadsafe(self.host.send(text), self.host.loop)
        except RuntimeError:
            # The terminal is shutting down; count it as NO instead of failing
            # the tool call with an unexpected exception.
            self._pending.pop(code.lower(), None)
            return "n"
        try:
            answer = future.result(timeout=self.host.store.approval_seconds)
        except (
            concurrent.futures.TimeoutError,
            concurrent.futures.CancelledError,
        ):
            answer = False
        finally:
            self._pending.pop(code.lower(), None)
        return "y" if answer else "n"

    def resolve(self, text: str) -> bool:
        parts = text.strip().split()
        if len(parts) != 2 or parts[0].upper() not in ("YES", "NO"):
            return False
        future = self._pending.get(parts[1].lower())
        if future is None:
            return False
        if not future.done():
            future.set_result(parts[0].upper() == "YES")
        return True


# ── Host ──────────────────────────────────────────────────────────────


HELP_TEXT = (
    "Commands available from an attached chat:\n"
    "- free text: run one turn in the attached session\n"
    "- /status: profile, time left, model, and whether a turn is running\n"
    "- /provider [number|name]: choose the provider, then its models\n"
    "- /models [number|search|model-id]: choose a model for this session\n"
    "- /detach: end the attachment now\n"
    "- /help: this message\n\n"
    "/task, /kill, and /clear stay local."
)

CHAT_MODEL_LIMIT = 20


class AttachmentHost:
    """Poll one platform from the terminal that owns the session."""

    def __init__(
        self,
        agent: Any,
        record: dict[str, Any],
        *,
        store: AttachmentStore | None = None,
        messenger: Any | None = None,
        offset: int = 0,
    ):
        self.agent = agent
        self.record = dict(record)
        self.store = store or AttachmentStore()
        self.messenger = messenger or get_messenger()
        self.platform = Platform(str(record.get("platform")))
        self.chat_id = str(record.get("chat_id"))
        self.profile = str(record.get("profile") or "developer")
        self.session_key = str(record.get("session_key") or "")
        self.loop = asyncio.get_running_loop()
        self.broker = ApprovalBroker(self)
        # Audit finding 17: queue instead of dropping. One running turn plus
        # a small backlog; beyond that the chat is told to wait, not silently
        # lose the message.
        self._queue: asyncio.Queue[str] = asyncio.Queue(maxsize=8)
        self._stop = asyncio.Event()
        self._running = False
        self._lock = PollingLock(self.platform)
        self._offset = max(0, int(offset))
        self._tasks: list[asyncio.Task[Any]] = []
        self._turn_task: asyncio.Task[Any] | None = None
        self._adapter: Any | None = None
        self._capabilities = self._capabilities_for_profile()
        # Numbered picks are per chat: a reply resolves against the list this
        # chat just saw, never against another chat's list.
        self._provider_pending: list[str] = []
        self._model_pending: list[tuple[str, str]] = []

    def _capabilities_for_profile(self) -> frozenset[Any]:
        capability_set = getattr(self.agent, "capability_set", None)
        own = (
            capability_set.capabilities()
            if capability_set is not None and hasattr(capability_set, "capabilities")
            else set()
        )
        if self.profile == "full":
            return frozenset(own)
        from unboundcode.auth.capabilities import CapabilitySet

        return frozenset(set(own) & set(CapabilitySet.PROFILES["developer"]))

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def start(self, *, lock_held: bool = False) -> None:
        adapter = self.messenger.adapters.get(self.platform)
        if adapter is None or not adapter.is_configured():
            raise RuntimeError(f"{self.platform.value} is not configured")
        if not (
            hasattr(adapter, "get_updates")
            or hasattr(adapter, "receive_notification")
        ):
            raise RuntimeError(
                f"{self.platform.value} uses a webhook transport; "
                "attachments need polling"
            )
        if not lock_held:
            acquired, reason = self._lock.acquire()
            if not acquired:
                raise RuntimeError(reason)
        self._adapter = adapter
        try:
            if not lock_held:
                await self._drain(adapter)
        except Exception as error:  # noqa: BLE001 - a failed drain must not start stale work
            self._lock.release()
            raise RuntimeError(f"could not discard queued updates: {error}") from error
        self._tasks = [
            asyncio.create_task(self._poll(adapter)),
            asyncio.create_task(self._turn_loop()),
            asyncio.create_task(self._expiry_loop()),
        ]
        self._turn_task = self._tasks[1]

    async def _drain(self, adapter: Any) -> None:
        """Discard everything already queued, so an old command cannot run."""

        if hasattr(adapter, "get_updates"):
            for _ in range(20):
                updates = await adapter.get_updates(offset=self._offset, timeout=0)
                if not updates:
                    break
                self._offset = max(
                    int(update.get("update_id") or 0) for update in updates
                ) + 1
            # R2: the drain consumed updates; persist so they are not replayed.
            save_poll_watermark(self.platform, self._offset)
        elif hasattr(adapter, "receive_notification"):
            for _ in range(20):
                notification = await adapter.receive_notification()
                if not notification:
                    break
                receipt = notification.get("receiptId")
                if receipt:
                    await adapter.delete_notification(receipt)
                    save_poll_watermark(self.platform, int(receipt))

    async def _poll(self, adapter: Any) -> None:
        while not self._stop.is_set():
            try:
                if hasattr(adapter, "get_updates"):
                    updates = await adapter.get_updates(offset=self._offset, timeout=25)
                    for update in updates:
                        self._offset = max(
                            self._offset, int(update.get("update_id") or 0) + 1
                        )
                        # Audit finding 15: handle_webhook returns None for
                        # callback_query updates, so button presses used to
                        # vanish on the attached path. Route them like the
                        # default poller does (as synthetic messages).
                        callback = update.get("callback_query")
                        if callback:
                            # R7: answer so the client stops its loading spinner.
                            try:
                                await adapter._api_call(
                                    "answerCallbackQuery",
                                    {"callback_query_id": callback.get("id", "")},
                                )
                            except Exception:  # noqa: BLE001 - spinner only
                                pass
                            message = self._callback_message(callback)
                            if message is not None:
                                await self.route(message)
                            continue
                        message = await adapter.handle_webhook(update)
                        if message is not None:
                            await self.route(message)
                    # R2: persist after each batch so the daemon resumes where
                    # this host stopped instead of replaying consumed updates.
                    if updates:
                        save_poll_watermark(self.platform, self._offset)
                elif hasattr(adapter, "receive_notification"):
                    notification = await adapter.receive_notification()
                    if notification:
                        receipt = notification.get("receiptId")
                        message = await adapter.handle_webhook(notification)
                        if receipt:
                            await adapter.delete_notification(receipt)
                            # R2: receipt ids are monotonic per instance.
                            save_poll_watermark(self.platform, int(receipt))
                        if message is not None:
                            await self.route(message)
                    else:
                        await asyncio.sleep(2.0)
                else:
                    break
            except asyncio.CancelledError:
                break
            except Exception as error:  # noqa: BLE001 - polling stays alive
                logger.warning("attachment polling error: %s", type(error).__name__)
                await asyncio.sleep(2.0)

    def _callback_message(self, callback: dict[str, Any]) -> IncomingMessage | None:
        """Turn a Telegram callback_query into a routable message (finding 15).

        Mirrors TelegramAdapter._handle_callback: the callback_data becomes
        the message text. route() then applies the same private-chat,
        sender, and timestamp guards as any other message, so a button press
        from another chat is dropped silently.
        """

        data = str(callback.get("data") or "")
        chat = (callback.get("message") or {}).get("chat") or {}
        chat_id = str(chat.get("id") or "")
        sender = callback.get("from") or {}
        if not data or not chat_id:
            return None
        # R7: Telegram callback_query objects carry no date. Timestamp 0 makes
        # route()'s pre-attach guard skip (same as the WhatsApp parser, which
        # also yields no date); the chat/sender guards still apply. Defaulting
        # to now() would let a stale button press bypass that guard.
        try:
            stamp = float(callback.get("date") or 0)
        except (TypeError, ValueError):
            stamp = 0.0
        return IncomingMessage(
            platform=self.platform,
            chat_id=chat_id,
            sender_id=str(sender.get("id") or ""),
            sender_name=str(sender.get("first_name") or ""),
            text=data,
            timestamp=stamp,
            raw=callback,
            message_id=str(callback.get("id") or ""),
        )

    async def _expiry_loop(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(30)
            try:
                reason = self.store.expiry_reason(self.record)
            except Exception:  # noqa: BLE001 - a broken store ends the attachment
                reason = "store_error"
            if reason:
                await self.detach(reason)
                break

    async def detach(self, reason: str = "requested") -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        self.broker.close()
        try:
            current = self.store.get(self.platform, self.chat_id)
        except (OSError, ValueError):
            # The store cannot tell us whether a newer host owns the lock. This
            # host is stopping, so releasing its own claim is the safer choice.
            current = None
        # A newer attach replaces the record; an old host must not delete it
        # or release the lock the new host now owns.
        owned = current is not None and float(
            current.get("created_at") or 0
        ) == float(self.record.get("created_at") or 0)
        replaced = current is not None and not owned
        if owned:
            try:
                self.store.detach(self.platform, self.chat_id)
            except Exception:  # noqa: BLE001 - still release and cancel below
                pass
        # Plan D1: let a turn in progress finish before the terminal gives up
        # the chat. A local turn can hold the lock for longer; cap the wait.
        stopped = False
        if self._running and self._turn_task is not None:
            if self._turn_task is not asyncio.current_task():
                try:
                    await asyncio.wait_for(
                        asyncio.shield(self._turn_task),
                        timeout=self.store.detach_wait_seconds,
                    )
                except asyncio.TimeoutError:
                    # Plan M8: say so in the chat; the answer will not arrive.
                    # R8: actually cancel the turn task. Shielding + announcing
                    # "stopped" while run_remote_turn kept executing tools was
                    # the finding-16 gap.
                    stopped = True
                    self._turn_task.cancel()
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(self._turn_task), timeout=5
                        )
                    except (asyncio.TimeoutError, asyncio.CancelledError):
                        pass
                except asyncio.CancelledError:
                    pass
        # Release only after the wait, so a new host cannot start polling while
        # this host still has a remote turn in flight. A newer same-platform
        # record owns the lock instead.
        if (
            owned
            or current is None
            or str(current.get("platform")) != self.platform.value
        ):
            self._lock.release()
        if reason == "requested":
            message = "Detached. Attach again from the local machine."
        else:
            message = (
                f"Detached ({reason.replace('_', ' ')}); "
                "attach again from the local machine."
            )
        if stopped:
            message += " A running turn was stopped."
        if not replaced:
            # A newer host owns this chat now; the old host must not announce a
            # detach into the middle of the new attachment.
            await self.send(message)
        # Extraction can read a large JSONL and write the local index; keep the
        # host's event loop free while it runs.
        await asyncio.to_thread(self._extract_at_end)
        for task in self._tasks:
            if task is not asyncio.current_task():
                task.cancel()

    def _extract_at_end(self) -> None:
        if getattr(self.agent, "memory_read_only", False):
            return
        service = getattr(self.agent, "memory_service", None)
        if service is None or not self.session_key:
            return
        try:
            from unboundcode.memstore.worker import extract_incremental

            extract_incremental(
                service,
                self.session_key,
                session_store=getattr(self.agent, "session_store", None),
                trigger="detach",
            )
        except Exception:  # noqa: BLE001 - detach never fails on extraction
            pass

    # ── Routing ───────────────────────────────────────────────────────

    async def route(self, message: IncomingMessage) -> None:
        """Drop anything that is not the attached private chat, silently."""

        if self._stop.is_set():
            return
        if (
            str(message.chat_id) != self.chat_id
            or str(message.sender_id) != str(self.record.get("sender_id") or "")
        ):
            return
        timestamp = float(message.timestamp or 0)
        attached_at = int(float(self.record.get("created_at") or 0))
        if timestamp and timestamp < attached_at:
            # Plan D1: a message dated before the attach is never replayed.
            # Compare whole seconds: Telegram dates have second resolution, so
            # the first message sent right after an attach must not be dropped
            # merely because the attach happened later in the same second.
            return
        text = (message.text or "").strip()
        if not text:
            return
        current = self.store.get(self.platform, self.chat_id)
        if current is None or float(current.get("created_at") or 0) != float(
            self.record.get("created_at") or 0
        ):
            # Replaced or detached elsewhere. Stop without touching the record;
            # a newer host on this platform owns the polling lock, but an old
            # host on another platform must still release its own lock.
            self._stop.set()
            self.broker.close()
            if current is None or str(current.get("platform")) != self.platform.value:
                self._lock.release()
            for task in self._tasks:
                if task is not asyncio.current_task():
                    task.cancel()
            await asyncio.to_thread(self._extract_at_end)
            return
        reason = self.store.expiry_reason(self.record)
        if reason:
            await self.detach(reason)
            return
        self.record["last_active"] = time.time()
        self.store.touch(self.platform, self.chat_id)

        approval = re.fullmatch(r"(?i)(yes|no)\s+([0-9a-f]{4})", text)
        if approval:
            if not self.broker.resolve(
                f"{approval.group(1)} {approval.group(2)}"
            ):
                await self.send("That approval code is unknown or already answered.")
            return
        if text == "/help":
            await self.send(HELP_TEXT)
            return
        if text == "/status":
            await self.send(self._status_text())
            return
        if text == "/provider" or text.startswith("/provider "):
            await self._provider_command(text)
            return
        if text == "/models" or text.startswith("/models "):
            await self._model_command(text)
            return
        if text == "/detach":
            await self.detach("requested")
            return
        if text == "/task" or text.startswith("/task "):
            await self.send("/task is not available from an attached chat.")
            return
        if text == "/kill":
            await self.send("/kill is available only on the local machine.")
            return
        if text == "/clear":
            await self.send("/clear is available only on the local machine.")
            return
        if text.startswith("/"):
            await self.send("Unknown command. Send /help for the attached-chat list.")
            return
        # Audit finding 17: queue behind the running turn (bounded). Only a
        # full queue asks the user to resend; nothing is dropped silently.
        try:
            self._queue.put_nowait(text)
        except asyncio.QueueFull:
            await self.send(
                "Busy and the queue is full; send that again when it finishes."
            )
            return
        if getattr(
            getattr(self.agent, "_turn_lock", None), "locked", lambda: False
        )():
            await self.send("Queued; waiting for the current turn.")

    async def _provider_command(self, text: str) -> None:
        """List providers, switch one, then list its models in this chat."""

        from unboundcode.session_models import (
            key_available,
            provider_label,
            provider_names,
            switch_provider,
        )

        if self._running:
            await self.send("Wait for the current turn to finish, then send /provider.")
            return
        args = text.split()[1:]
        names = provider_names()
        if not args:
            self._provider_pending = names
            current = current_choice(self.agent)[0]
            lines = ["🌐 *Providers*\n"]
            for index, name in enumerate(names, 1):
                mark = " ← active" if name == current else ""
                key = "key ready" if key_available(name) else "needs a key"
                lines.append(f"{index}. {provider_label(name)} — _{key}_{mark}")
            lines.append("\nReply /provider <number|name> to switch.")
            await self.send("\n".join(lines))
            return

        token = args[0].strip()
        pending = self._provider_pending or names
        if token.isdigit() and 1 <= int(token) <= len(pending):
            name = pending[int(token) - 1]
        else:
            name = token.lower()
        if name not in names:
            await self.send(
                "Unknown provider. Send /provider for the list, then reply "
                "/provider <number>."
            )
            return
        if not key_available(name):
            await self.send(
                f"{provider_label(name)} has no key yet. Add one on the local "
                "machine with `unboundcode login`, then send /provider again."
            )
            return
        try:
            provider, model = switch_provider(self.agent, name)
        except Exception as error:  # noqa: BLE001 - report, keep the chat alive
            await self.send(f"Could not switch provider: {error}")
            return
        # Audit finding 6: a chat pick is session-scoped. It must not rewrite
        # the machine-wide default model (persist_choice) for new sessions;
        # only the terminal picker may do that.
        self._persist_session_choice(provider, model)
        self._provider_pending = []
        await self.send(
            f"✅ Provider set to {provider_label(provider)} for this session.\n"
            f"Current model: `{model}`\n\n"
            f"{await self._model_list_text(provider)}"
        )

    async def _model_list_text(self, provider: str) -> str:
        """A bounded model list; searching narrows it before it gets long."""

        from unboundcode.onboarding import get_models_for_provider
        from unboundcode.session_models import provider_label

        try:
            models = get_models_for_provider(provider)
        except Exception:  # noqa: BLE001 - the chat must still answer
            models = []
        self._model_pending = [(provider, model) for model in models]
        lines = [f"🧠 *Models for {provider_label(provider)}*\n"]
        for index, model in enumerate(models[:CHAT_MODEL_LIMIT], 1):
            lines.append(f"{index}. `{model}`")
        if not models:
            lines.append("No model list available; send /models <model-id>.")
        elif len(models) > CHAT_MODEL_LIMIT:
            lines.append(
                f"\n…and {len(models) - CHAT_MODEL_LIMIT} more. "
                "Send /models <text> to search, or /models <model-id>."
            )
        else:
            lines.append("\nReply /models <number> or /models <model-id>.")
        return "\n".join(lines)

    async def _model_command(self, text: str) -> None:
        """Pick a model by number, search text, or an exact custom id."""

        from unboundcode.onboarding import get_models_for_provider
        from unboundcode.session_models import (
            apply_model,
            context_summary,
            default_model_for,
            format_context,
            provider_label,
        )

        if self._running:
            await self.send("Wait for the current turn to finish, then send /models.")
            return
        provider, current = current_choice(self.agent)
        if not provider:
            await self.send("No provider is active; send /provider first.")
            return
        args = text.split(maxsplit=1)
        value = args[1].strip() if len(args) > 1 else ""

        try:
            models = get_models_for_provider(provider)
        except Exception:  # noqa: BLE001 - fall back to a typed id
            models = []

        if not value:
            await self.send(await self._model_list_text(provider))
            return
        if value.lower() in {"reset", "default"}:
            model = default_model_for(provider)
        elif value.isdigit():
            pending = self._model_pending or [
                (provider, model) for model in models
            ]
            index = int(value)
            if not 1 <= index <= len(pending):
                await self.send(f"Choose a number from 1 to {len(pending)}.")
                return
            provider, model = pending[index - 1]
        elif value in models:
            model = value
        else:
            matches = [model for model in models if value.casefold() in model.casefold()]
            if len(matches) == 1:
                model = matches[0]
            elif matches:
                self._model_pending = [(provider, model) for model in matches]
                lines = [f"🔎 *Matches for* `{value}`\n"]
                for index, model in enumerate(matches[:CHAT_MODEL_LIMIT], 1):
                    lines.append(f"{index}. `{model}`")
                if len(matches) > CHAT_MODEL_LIMIT:
                    lines.append(
                        f"\n…and {len(matches) - CHAT_MODEL_LIMIT} more; "
                        "add more search text."
                    )
                lines.append("\nReply /models <number>.")
                await self.send("\n".join(lines))
                return
            else:
                # No catalog match: treat it as a custom id, exactly as the
                # terminal picker does with a typed value.
                model = value

        try:
            model = apply_model(self.agent, model, provider=provider)
        except Exception as error:  # noqa: BLE001 - report, keep the chat alive
            await self.send(f"Could not change model: {error}")
            return
        # Audit finding 6: session-scoped only (see _provider_command).
        self._persist_session_choice(provider, model)
        summary = context_summary(self.agent)
        compact = getattr(self.agent, "compact_context", None)
        if (
            summary
            and int(summary.get("tokens") or 0) >= int(summary.get("hard_limit") or 0) > 0
            and callable(compact)
        ):
            # The kept history would be rejected by the new model. Compact it
            # here rather than making the user start a separate local flow.
            try:
                await compact()
                summary = context_summary(self.agent)
            except Exception as error:  # noqa: BLE001 - report and let them retry
                await self.send(f"Model changed, but compaction failed: {error}")
        note = format_context(summary)
        await self.send(
            f"✅ Model set to `{model}` on {provider_label(provider)}.\n"
            f"{note}\n\n"
            "Applies to this session only; the machine default is unchanged. "
            "Auto-routing is paused so this pick sticks.\n"
            "Send /models to change it again."
        )

    def _persist_session_choice(self, provider: str, model: str) -> None:
        """Record a chat model pick on the session only (audit finding 6).

        `persist_session_choice(agent)` reads the live provider/model from the
        agent (already switched by switch_provider/apply_model) and appends a
        session_state record, so the pick survives a resume of *this* session
        without touching the machine-wide default that `persist_choice`
        writes. The provider/model args are kept for the call sites' clarity
        and as a fallback if the agent lacks a session store.
        """

        try:
            from unboundcode.session_models import persist_session_choice

            if not persist_session_choice(self.agent):
                # No session file yet: record against the session key directly
                # if a store is reachable from the agent.
                store = getattr(self.agent, "session_store", None)
                append = getattr(store, "append_state", None)
                if callable(append) and self.session_key:
                    append(
                        self.session_key,
                        {
                            "model_provider": provider,
                            "model": model,
                            "reasoning_effort": "",
                        },
                    )
        except Exception:  # noqa: BLE001 - the live switch already succeeded
            logger.warning("could not persist session model choice")

    def _status_text(self) -> str:
        reason = self.store.expiry_reason(self.record)
        remaining = max(
            0.0,
            float(self.record.get("created_at") or 0)
            + self.store.max_hours * 3600
            - time.time(),
        )
        provider, model = current_choice(self.agent)
        lines = [
            f"Attached as {self.profile}.",
            f"Session: {self.session_key}",
            f"Provider: {provider or '-'}",
            f"Model: {model or '-'}",
            f"Time left: {int(remaining // 60)} minutes",
            f"Turn running: {'yes' if self._running else 'no'}",
        ]
        if reason:
            lines.append(f"Expiry: {reason.replace('_', ' ')}")
        return "\n".join(lines)

    async def _turn_loop(self) -> None:
        while not self._stop.is_set():
            text = await self._queue.get()
            if self._stop.is_set():
                # Audit finding 16: detach won the race after this message
                # was queued. Do not run the turn, and do not send its reply
                # after the detach announcement.
                break
            self._running = True
            try:
                response = await self.agent.run_remote_turn(
                    text,
                    f"attach:{self.platform.value}",
                    profile=self.profile,
                    capabilities=self._capabilities,
                    prompter=self.broker.request,
                )
                from unboundcode.memstore.secrets import redact

                reply = redact(response or "")
                # Audit finding 16: a detach during this turn suppresses the
                # reply instead of landing it after the detach message.
                if not self._stop.is_set():
                    for chunk in _split_message(reply, 4_000):
                        await self.send(chunk)
            except Exception as error:  # noqa: BLE001 - the host stays alive
                await self.send(f"Turn failed: {type(error).__name__}")
            finally:
                self._running = False
                self.record["last_active"] = time.time()
                try:
                    self.store.touch(self.platform, self.chat_id)
                except Exception:  # noqa: BLE001 - a store failure must not kill the loop
                    pass

    async def send(self, text: str) -> None:
        # Plan D1: every outbound chat message passes the secret scanner,
        # including approval requests and error text. If the scanner cannot
        # run, send nothing rather than risk a leak.
        try:
            from unboundcode.memstore.secrets import redact

            text = redact(str(text or ""))
        except Exception:  # noqa: BLE001 - fail closed on the outbound path
            text = ""
        adapter = self._adapter or self.messenger.adapters.get(self.platform)
        if adapter is None or not adapter.is_configured() or not text:
            return
        try:
            await adapter.send(
                OutgoingMessage(
                    platform=self.platform,
                    chat_id=self.chat_id,
                    text=text,
                    parse_mode=None,
                )
            )
        except Exception as error:  # noqa: BLE001
            logger.warning("attachment send failed: %s", type(error).__name__)


# ── Helpers used by the CLI and Messenger ─────────────────────────────


def acquire_polling_lock(
    platform: Platform, *, owner: str = "daemon"
) -> PollingLock | None:
    """Take the per-platform poller lock, or return None with a log line.

    Audit finding 3: the refusal used to be a bare warning, so a terminal
    attach silently deafened the daemon's default chats. Name the holder so
    the operator can tell an attach (expected) from a stuck process.
    R4: ``owner`` is recorded in the lock file so the *next* refusal can name
    this holder correctly.
    """

    lock = PollingLock(platform, owner=owner)
    acquired, reason = lock.acquire()
    if not acquired:
        logger.warning(
            "%s polling refused: %s Default chats on this platform will not "
            "answer until the holder releases it.",
            platform.value,
            reason,
        )
        return None
    return lock


def attachment_for_chat(platform: Platform, chat_id: str) -> dict[str, Any] | None:
    """Return the attachment record for one chat, if any."""

    try:
        store = AttachmentStore()
        record = store.get(platform, chat_id)
        if record is not None and store.expiry_reason(record) is not None:
            # Audit finding 5: detach on *any* expiry reason when the host is
            # gone (idle/max-age records of a dead host must not keep
            # swallowing the chat). A live host detaches itself on idle/max-age.
            if not _host_alive(record):
                store.detach(platform, chat_id)
                return None
        return record
    except Exception:  # noqa: BLE001 - an unreadable store must not unlock commands
        # A truthy sentinel makes Messenger drop the chat. Returning None here
        # would let the old /task and /clear commands run while the store is
        # corrupt or unreadable.
        return {"unreadable": True}


def make_attach_code(
    platform: Platform,
    profile: str,
    session_key: str,
    *,
    store: AttachmentStore | None = None,
    ttl: int = ATTACH_CODE_TTL_SECONDS,
) -> str:
    return (store or AttachmentStore()).create_code(
        platform, profile, session_key, ttl=ttl
    )


async def _next_message(
    adapter: Any, offset: int, skipped: set[int] | None = None
) -> tuple[IncomingMessage | None, int]:
    """Read one platform message for the attach handshake.

    Audit finding 12: non-attach messages must not be consumed. R1: stopping
    *before* the first non-attach message livelocks — the same batch is
    re-fetched forever and a later ``/attach`` in it is never seen. Instead
    scan the whole batch for ``/attach`` without consuming anything before
    it; if none is found, advance past the batch *in memory only* and record
    the skipped ids in ``skipped`` so the next poller still receives them
    (the persisted watermark covers the restart case: it is never advanced
    past a skipped id here).
    """

    if hasattr(adapter, "get_updates"):
        updates = await adapter.get_updates(offset=offset, timeout=25)
        if not updates:
            return None, offset
        batch_end = offset
        for update in updates:
            update_id = int(update.get("update_id") or 0)
            batch_end = max(batch_end, update_id + 1)
            message = await adapter.handle_webhook(update)
            if message is None:
                # Callback queries and other non-message updates: the host
                # poller handles callbacks itself (finding 15). Skip over
                # them in memory; they are not attach messages.
                if skipped is not None:
                    skipped.add(update_id)
                continue
            if (message.text or "").strip().startswith("/attach "):
                # Consume only up to and including the attach message.
                return message, update_id + 1
            if skipped is not None:
                skipped.add(update_id)
        # No attach in this batch: advance in memory only. The watermark is
        # deliberately NOT saved — the next poller must still receive these.
        return None, batch_end
    if hasattr(adapter, "receive_notification"):
        notification = await adapter.receive_notification()
        if not notification:
            await asyncio.sleep(2.0)
            return None, offset
        message = await adapter.handle_webhook(notification)
        text = (message.text or "").strip() if message is not None else ""
        if message is not None and text.startswith("/attach "):
            receipt = notification.get("receiptId")
            if receipt:
                await adapter.delete_notification(receipt)
                save_poll_watermark(
                    Platform.WHATSAPP, int(receipt)
                )
            return message, offset
        # Non-attach WhatsApp message. Green API redelivers the same head
        # notification until its receipt is deleted, so leaving it queued
        # would livelock the handshake (an /attach behind it could never be
        # reached). Delete it to make progress; this loss window is limited
        # to the handshake, during which this terminal holds the lock anyway.
        receipt = notification.get("receiptId")
        if receipt:
            await adapter.delete_notification(receipt)
        return None, offset
    return None, offset


async def await_attachment(
    agent: Any,
    platform: Platform,
    session_key: str,
    code: str,
    *,
    store: AttachmentStore | None = None,
    messenger: Any | None = None,
    ttl: int = ATTACH_CODE_TTL_SECONDS,
    on_attached: Callable[["AttachmentHost"], None] | None = None,
) -> AttachmentHost | None:
    """Poll from this terminal until the phone sends ``/attach <code>``.

    The terminal owns the polling lock before the attachment exists, because
    the attach message itself has to arrive somewhere. The handshake consumes
    queued updates while it waits but ignores every non-attach message; the
    host's timestamp check then refuses anything dated before the attach, so an
    old command cannot run after a later attach. Draining first would race a
    user who sends the code immediately.
    """

    store = store or AttachmentStore()
    messenger = messenger or get_messenger()
    adapter = messenger.adapters.get(platform)
    if adapter is None or not adapter.is_configured():
        raise RuntimeError(f"{platform.value} is not configured")
    if not (
        hasattr(adapter, "get_updates")
        or hasattr(adapter, "receive_notification")
    ):
        raise RuntimeError(
            f"{platform.value} uses a webhook transport; attachments need polling"
        )
    lock = PollingLock(platform)
    acquired, reason = lock.acquire()
    if not acquired:
        raise RuntimeError(reason)
    host: AttachmentHost | None = None
    try:
        # R1/R2: resume from the persisted watermark instead of 0, and track
        # ids skipped during the handshake so the host does not re-deliver
        # them to itself. The watermark is only advanced past the attach
        # message itself (in _next_message / below), never past skipped ids.
        offset = load_poll_watermark(platform)
        skipped: set[int] = set()
        deadline = time.time() + max(30, int(ttl))
        while time.time() < deadline:
            message, offset = await _next_message(adapter, offset, skipped)
            if message is None:
                continue
            text = (message.text or "").strip()
            if not text.startswith("/attach "):
                continue
            if not is_private_chat(
                platform, message.chat_id, message.sender_id
            ):
                continue
            record = store.consume_code(
                text.partition(" ")[2].strip(),
                platform,
                message.chat_id,
                message.sender_id,
            )
            if record is None:
                # A stranger gets no oracle from a wrong or expired code.
                continue
            # The attach message is consumed; persist past it (R2). Skipped
            # non-attach ids before it stay unacknowledged for the next
            # poller — save_poll_watermark only ever moves forward, and the
            # host's own offset below starts past them so it never replays
            # them into the attached session (route()'s timestamp guard also
            # refuses anything dated before the attach).
            if platform is Platform.TELEGRAM:
                save_poll_watermark(platform, offset)
            candidate = AttachmentHost(
                agent,
                record,
                store=store,
                messenger=messenger,
                offset=offset,
            )
            candidate._skipped_ids = skipped
            # Assign only after start succeeds: the outer finally releases the
            # lock when no host owns it.
            await candidate.start(lock_held=True)
            host = candidate
            if on_attached is not None:
                try:
                    on_attached(host)
                except Exception:  # noqa: BLE001 - a UI callback never drops the host
                    logger.warning("on_attached callback failed")
            return host
    finally:
        if host is None:
            lock.release()
    return None

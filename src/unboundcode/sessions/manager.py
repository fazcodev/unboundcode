"""JSONL-based session store for conversation persistence.

Design decisions (from OpenClaw learnings):
1. JSONL format: Each line is a JSON message. Append-only, crash-safe.
   If process dies mid-write, we lose at most one message, not the whole file.

2. Session keys: Format is "agent:{agent_id}:{session_id}".
   This namespaces sessions by agent, allowing multi-agent setups.

3. Compaction: A compaction appends one checkpoint record that marks the
   first retained message. The file itself is never rewritten.

4. Recovery: On startup, we scan the sessions directory and rebuild
   the session index from JSONL files.
"""

import json
import logging
import os
import re
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from unboundcode.context_engine.checkpoint import Checkpoint
    from unboundcode.providers.llm import Message

logger = logging.getLogger(__name__)

_META_CACHE_TTL_SECONDS = 30.0
_meta_cache: dict[tuple[str, int, int], tuple[float, list[dict[str, Any]]]] = {}

# A session picker needs a one-line sense of what the conversation was about.
# The first user turn is that summary; it is derived while listing, never
# stored, so old session files gain one with no migration.
PREVIEW_MAX_CHARS = 120
_PREVIEW_SCAN_LINES = 50

# A per-session switch stored in a ``session_state`` record. The last record
# wins, so a toggle appends one line and never rewrites the transcript.
AUTO_APPROVE_STATE = "auto_approve"

# Per-session isolated-workspace switch (UNBOUNDCODE-SESSION-WORKTREE-PLAN
# §6.4): /worktree toggles it; resuming the session restores the mode it
# was left in. Absent/false = shared mode (the default).
WORKSPACE_ISOLATED_STATE = "workspace_isolated"


def _content_text(content: Any) -> str:
    """Plain text from a stored message body (string or content blocks)."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict)
        ]
        return " ".join(part for part in parts if part)
    return ""


def _preview_text(content: Any) -> str:
    """Collapse a message body to one short line for session lists."""

    text = " ".join(_content_text(content).split())
    if len(text) > PREVIEW_MAX_CHARS:
        text = text[: PREVIEW_MAX_CHARS - 1].rstrip() + "…"
    return text


def _first_user_preview(records: Iterable[Any]) -> str:
    """First non-empty user turn in a session file, as a one-line preview."""

    for record in records:
        if not isinstance(record, dict) or record.get("role") != "user":
            continue
        text = _preview_text(record.get("content"))
        if text:
            return text
    return ""


def _path_key(value: str | None) -> str:
    """Compare project paths the same way on Windows and POSIX."""

    if not value:
        return ""
    return os.path.normcase(os.path.abspath(str(value)))


def _redact_record(value: Any) -> Any:
    """Recursively redact strings before a session record is stored (H6)."""

    from unboundcode.memstore.secrets import redact

    if isinstance(value, str):
        return redact(value)
    if isinstance(value, list):
        return [_redact_record(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_record(item) for item in value)
    if isinstance(value, dict):
        return {key: _redact_record(item) for key, item in value.items()}
    return value


@dataclass
class SessionKey:
    """Structured session key with agent namespacing.

    Format: agent:{agent_id}:{session_id}
    """
    agent_id: str = "main"
    session_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def __post_init__(self) -> None:
        # N10: no path separators or traversal. A dot is allowed for the
        # swarm worker id form (for example sw_deadbeef.t7); the filename
        # always carries the agent prefix, so a bare dot cannot escape.
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(self.agent_id)) or not re.fullmatch(
            r"[A-Za-z0-9_.-]+", str(self.session_id)
        ) or str(self.agent_id) in (".", "..") or str(self.session_id) in (".", ".."):
            raise ValueError("Invalid session id")

    @classmethod
    def parse(cls, key: str) -> "SessionKey":
        """Parse a session key string.

        Supports:
        - "agent:main:abc123" -> full format
        - "abc123" -> shorthand, defaults agent_id to "main"
        """
        parts = str(key).split(":")
        if len(parts) == 3 and parts[0] == "agent":
            agent_id, session_id = parts[1], parts[2]
        else:
            agent_id, session_id = "main", str(key)
        # N10: ids may not contain path separators or traversal characters.
        return cls(agent_id=agent_id, session_id=session_id)

    def __str__(self) -> str:
        return f"agent:{self.agent_id}:{self.session_id}"

    @property
    def filename(self) -> str:
        """Get the JSONL filename for this session."""
        return f"{self.agent_id}_{self.session_id}.jsonl"


@dataclass
class SessionMessage:
    """A message in a session."""
    role: str
    content: str | None = None
    tool_calls: list[dict] | None = None
    tool_call_id: str | None = None
    name: str | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        d: dict[str, Any] = {"role": self.role, "timestamp": self.timestamp}
        if self.content is not None:
            d["content"] = self.content
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        if self.metadata:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SessionMessage":
        return cls(
            role=d["role"],
            content=d.get("content"),
            tool_calls=d.get("tool_calls"),
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
            timestamp=d.get("timestamp", time.time()),
            metadata=d.get("metadata", {}),
        )

    def to_llm_message(self) -> dict[str, Any]:
        """Convert to LLM-compatible message format."""
        msg: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            msg["content"] = self.content
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        if self.name:
            msg["name"] = self.name
        return msg


@dataclass
class ConversationSession:
    """A conversation session with its message history."""

    key: SessionKey
    project_path: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    messages: list[SessionMessage] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    # Append-only compaction records; the last valid one wins.
    checkpoints: list["Checkpoint"] = field(default_factory=list)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def is_empty(self) -> bool:
        return len(self.messages) == 0

    def get_llm_messages(self) -> list[dict[str, Any]]:
        """Get messages in LLM-compatible format.

        A checkpoint is not injected here: ``restore_context`` rebuilds the
        working list for both loops.
        """
        return [msg.to_llm_message() for msg in self.messages]


def restore_context(session: ConversationSession) -> list["Message"]:
    """Rebuild the working message list a loop should start from.

    With a checkpoint the result is the checkpoint message plus the suffix
    the checkpoint retained. Legacy records have ``through_seq = 0`` because
    the old compaction rewrote the file down to the suffix. Anything that
    does not form a valid provider list falls back to the full raw history.
    """

    from unboundcode.context_engine.boundaries import validate_message_list
    from unboundcode.context_engine.checkpoint import ACK_MESSAGE, checkpoint_message
    from unboundcode.providers.llm import Message

    def _raw_history() -> list["Message"]:
        return [
            Message(
                role=message.role,
                content=message.content,
                tool_calls=message.tool_calls,
                tool_call_id=message.tool_call_id,
                name=message.name,
                seq=index,
            )
            for index, message in enumerate(session.messages)
            if message.role != "system"
        ]

    checkpoint = session.checkpoints[-1] if session.checkpoints else None
    if checkpoint is None:
        return _raw_history()

    start = max(0, int(checkpoint.through_seq or 0))
    if start > len(session.messages):
        logger.warning(
            "checkpoint %s points past the session end (%s > %s); clamping to the session end",
            checkpoint.id,
            start,
            len(session.messages),
        )
        start = len(session.messages)

    tail: list["Message"] = []
    for index in range(start, len(session.messages)):
        message = session.messages[index]
        if message.role == "system":
            continue
        tail.append(
            Message(
                role=message.role,
                content=message.content,
                tool_calls=message.tool_calls,
                tool_call_id=message.tool_call_id,
                name=message.name,
                seq=index,
            )
        )
    # A tail may not begin with a result whose assistant parent was summarized.
    while tail and tail[0].role == "tool":
        tail.pop(0)

    restored: list["Message"] = [checkpoint_message(checkpoint)]
    if tail and tail[0].role == "user":
        # Keep user/assistant alternation after the checkpoint.
        restored.append(Message(role="assistant", content=ACK_MESSAGE))
    restored.extend(tail)

    try:
        validate_message_list(restored)
    except ValueError as error:
        logger.warning(
            "checkpoint %s does not form a valid list (%s); using full history",
            checkpoint.id,
            error,
        )
        return _raw_history()
    return restored


class SessionStore:
    """JSONL-based session store.

    Sessions are persisted as JSONL files in the sessions directory.
    Each file is named {agent_id}_{session_id}.jsonl and contains
    one JSON object per line representing a message.

    File format:
    - Line 1: Session metadata ({"_type": "session_meta", ...})
    - Line 2+: Messages ({"role": "...", "content": "...", ...})
    """

    def __init__(self, sessions_dir: Path | None = None):
        self.sessions_dir = sessions_dir or (
            Path.home() / ".unboundcode" / "sessions")
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._sessions: dict[str, ConversationSession] = {}

    def _get_session_path(self, key: SessionKey) -> Path:
        """Get the JSONL file path for a session, staying inside the store."""
        filename = key.filename
        sessions_dir = self.sessions_dir.resolve()
        path = (sessions_dir / filename).resolve()
        if path.parent != sessions_dir:
            raise ValueError("Invalid session id")
        return path

    def path_for(self, key: SessionKey | str) -> Path:
        """Return the JSONL path for a session key, without loading the file."""

        if isinstance(key, str):
            key = SessionKey.parse(key)
        return self._get_session_path(key)

    def create(
        self,
        agent_id: str = "main",
        session_id: str | None = None,
        project_path: str = "",
        worktree_path: str = "",
    ) -> ConversationSession:
        """Create a new session.

        Args:
            agent_id: Agent identifier.
            session_id: Custom session ID (auto-generated if None).
            project_path: Project directory path.

        Returns:
            New ConversationSession.
        """
        key = SessionKey(
            agent_id=agent_id,
            session_id=session_id or str(uuid.uuid4())[:8],
        )

        # Never truncate an existing session. Every caller may safely use
        # create() as "create or resume", which keeps the key stable across
        # processes and makes a resume a load, not a new conversation.
        existing = self.load(key)
        if existing is not None:
            if project_path and not existing.project_path:
                existing.project_path = project_path
            return existing

        session = ConversationSession(
            key=key,
            project_path=project_path,
        )

        # Write session metadata to JSONL
        path = self._get_session_path(key)
        meta = {
            "_type": "session_meta",
            "key": str(key),
            "project_path": project_path,
            # Plan 10.6.5: the canonical project and the checkout are separate fields.
            "worktree_path": worktree_path or project_path,
            "created_at": session.created_at,
        }
        with open(path, "w") as f:
            f.write(json.dumps(meta) + "\n")

        self._sessions[str(key)] = session
        return session

    def load_or_create(
        self,
        agent_id: str = "main",
        session_id: str | None = None,
        project_path: str = "",
        worktree_path: str = "",
    ) -> ConversationSession:
        """Resume an existing session or create it exactly once.

        The key is stable: passing an existing ``session_id`` loads that
        session and never rewrites its JSONL file.
        """

        key = SessionKey(
            agent_id=agent_id,
            session_id=session_id or str(uuid.uuid4())[:8],
        )
        existing = self.load(key)
        if existing is not None:
            if project_path and not existing.project_path:
                existing.project_path = project_path
            return existing
        return self.create(
            agent_id=agent_id,
            session_id=key.session_id,
            project_path=project_path,
            worktree_path=worktree_path,
        )

    def append(self, key: SessionKey | str, message: SessionMessage) -> int:
        """Append a message to a session and return its zero-based index.

        This is crash-safe: we append a single line to the JSONL file.
        If the process crashes, we lose at most this one message. The index
        feeds ``Message.seq``, the anchor a compaction cut must start from.

        Args:
            key: Session key.
            message: Message to append.

        Returns:
            Zero-based index of the message in the session, or 0 when the
            session file does not exist yet.
        """
        if isinstance(key, str):
            key = SessionKey.parse(key)

        path = self._get_session_path(key)
        if not path.exists():
            # The session file was deleted. Opening it in append mode would
            # create a meta-less file that lists as a broken session again.
            logger.warning("Refusing to append to deleted session %s", key)
            return 0

        # Load before writing. Loading after the append would read the line
        # just written and append it to the cache a second time.
        session = self._sessions.get(str(key))
        if session is None:
            session = self.load(key)

        # Append to JSONL (H6: redact every stored field recursively).
        payload = _redact_record(message.to_dict())
        with open(path, "a") as f:
            f.write(json.dumps(payload) + "\n")

        # Update in-memory cache
        if session is not None:
            session.messages.append(message)
            session.updated_at = time.time()
            return len(session.messages) - 1
        return 0

    def append_checkpoint(
        self, key: SessionKey | str, checkpoint: "Checkpoint"
    ) -> None:
        """Append one compaction record; the JSONL is never rewritten.

        A checkpoint is not a message, so ``len(session.messages)`` and every
        extraction cursor stay valid.
        """
        if isinstance(key, str):
            key = SessionKey.parse(key)

        path = self._get_session_path(key)
        if not path.exists():
            logger.warning("Refusing to checkpoint deleted session %s", key)
            return

        # Load before writing: the new record is not in the cache yet, and a
        # load after the write would count it twice.
        session = self._sessions.get(str(key))
        if session is None:
            session = self.load(key)

        record = _redact_record({"_type": "compaction", "v": 2, **checkpoint.to_dict()})
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

        if session is not None:
            session.checkpoints.append(checkpoint)
            session.updated_at = time.time()

    def append_state(self, key: SessionKey | str, state: dict[str, Any]) -> bool:
        """Append one session-state record and update the cached metadata.

        A state record is not a message, so the message count and every
        extraction cursor stay valid. The last record wins, which makes a
        switch cheap to persist and safe to replay after a crash.

        Returns False when the session has no file yet; an unpersisted
        session keeps its state in memory only.
        """
        if not state:
            return False
        if isinstance(key, str):
            key = SessionKey.parse(key)

        path = self._get_session_path(key)
        session = self._sessions.get(str(key))
        if session is None:
            session = self.load(key)
        if session is None:
            return False

        record = _redact_record({
            "_type": "session_state",
            "state": state,
            "updated_at": time.time(),
        })
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

        session.metadata.update(state)
        session.updated_at = time.time()
        return True

    def load(self, key: SessionKey | str) -> ConversationSession | None:
        """Load a session from its JSONL file.

        Args:
            key: Session key.

        Returns:
            ConversationSession or None if not found.
        """
        if isinstance(key, str):
            key = SessionKey.parse(key)

        # Check cache
        cached = self._sessions.get(str(key))
        if cached:
            return cached

        path = self._get_session_path(key)
        if not path.exists():
            return None

        from unboundcode.context_engine.checkpoint import Checkpoint

        session = ConversationSession(key=key)
        messages: list[SessionMessage] = []
        checkpoints: list["Checkpoint"] = []

        with open(path) as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Skip corrupted lines
                if not isinstance(data, dict):
                    continue  # A JSON array or scalar is not a record

                record_type = data.get("_type")
                if record_type == "session_meta":
                    session.project_path = data.get("project_path", "")
                    session.created_at = data.get("created_at", time.time())
                elif record_type == "compaction":
                    try:
                        checkpoints.append(Checkpoint.from_dict(data))
                    except (TypeError, ValueError):
                        continue  # A corrupt checkpoint falls back to history
                elif record_type == "session_state":
                    state = data.get("state")
                    if isinstance(state, dict):
                        # The last record wins; each one is a full update.
                        session.metadata.update(state)
                elif record_type == "session_reset":
                    # /clear in the same session: every message before this
                    # record belongs to the cleared conversation. A reload
                    # (restart, /sessions, extraction) must not restore it.
                    messages.clear()
                    checkpoints.clear()
                elif record_type:
                    continue  # Unknown record types are skipped, never parsed
                else:
                    try:
                        messages.append(SessionMessage.from_dict(data))
                    except (KeyError, TypeError, ValueError):
                        continue  # A malformed message must not hide the rest

        session.messages = messages
        session.checkpoints = checkpoints
        session.updated_at = time.time()

        self._sessions[str(key)] = session
        return session

    def reload(self, key: SessionKey | str) -> ConversationSession | None:
        """Re-read one JSONL file, bypassing the in-process cache.

        A worker and the loop that appends turns can hold different stores or
        the same store loaded at different times. Incremental extraction must
        see the current file, not the snapshot it first cached (plan D11).
        """

        if isinstance(key, str):
            key = SessionKey.parse(key)
        self._sessions.pop(str(key), None)
        return self.load(key)

    def list_sessions(
        self,
        agent_id: str | None = None,
        limit: int | None = 50,
        project_path: str | None = None,
        since: float | None = None,
    ) -> list[dict[str, Any]]:
        """List available sessions, newest first.

        Args:
            agent_id: Filter by agent ID.
            limit: Max results; ``None`` means no limit.
            project_path: Keep only sessions recorded for this project. The
                filter applies before the limit, so other projects' sessions
                cannot push this project's older sessions out of the window
                (plan M14).
            since: Ignore files last written before this timestamp. The sweep
                uses its stored floor so an hourly run does not re-read a
                large history (plan M14).

        Returns:
            List of session summaries.
        """
        results = []
        wanted_project = _path_key(project_path) if project_path else None

        for path in sorted(
            self.sessions_dir.glob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        ):
            if limit is not None and len(results) >= limit:
                break
            if since is not None and path.stat().st_mtime < since:
                # Newest first: everything after this is older still.
                break

            # Parse filename
            stem = path.stem  # agent_id_session_id
            parts = stem.split("_", 1)
            if len(parts) != 2:
                continue

            file_agent_id, session_id = parts
            if agent_id and file_agent_id != agent_id:
                continue

            # Read first line for metadata, then count message records only.
            # Compaction records are lines too, but they are not messages.
            # The first user turn becomes the row's preview; scanning stops
            # once it is found, so a long history is not re-read for a label.
            try:
                msg_count = 0
                preview = ""
                with open(path) as f:
                    first_line = f.readline().strip()
                    meta = json.loads(first_line) if first_line else {}
                    scanned = 0
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            record = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(record, dict) and record.get("_type") == "session_reset":
                            # A cleared session lists as empty, not as the
                            # conversation that /clear removed.
                            msg_count = 0
                            preview = ""
                            scanned = 0
                            continue
                        if isinstance(record, dict) and record.get("role"):
                            msg_count += 1
                            if not preview:
                                scanned += 1
                                if scanned <= _PREVIEW_SCAN_LINES:
                                    preview = _first_user_preview([record])
                                    if preview:
                                        scanned = _PREVIEW_SCAN_LINES + 1
            except (json.JSONDecodeError, OSError):
                continue

            session_project = str(meta.get("project_path") or "")
            if wanted_project is not None and (
                not session_project
                or _path_key(session_project) != wanted_project
            ):
                continue

            results.append({
                "key": f"agent:{file_agent_id}:{session_id}",
                "agent_id": file_agent_id,
                "session_id": session_id,
                "preview": preview,
                "project_path": session_project,
                "created_at": meta.get("created_at", path.stat().st_ctime),
                "updated_at": path.stat().st_mtime,
                "message_count": msg_count,
            })

        return results

    def iter_session_meta(
        self,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return cheap session metadata without counting message lines.

        Reads one line per JSONL file with ``os.scandir`` and uses the meta
        line's ``key`` (never the filename, which cannot represent ids that
        contain ``_``). Results are cached for 30 seconds per directory
        signature.
        """

        try:
            stat = self.sessions_dir.stat()
        except OSError:
            return []
        # One stat is the warm path. A new session changes the directory mtime,
        # and the TTL refreshes last-used stamps when a file is rewritten.
        try:
            entries = list(os.scandir(self.sessions_dir))
        except OSError:
            return []
        jsonl_entries = [
            entry
            for entry in entries
            if entry.is_file() and entry.name.endswith(".jsonl")
        ]
        # The file count is part of the signature: replacing a file does not
        # necessarily change the directory mtime on every filesystem.
        signature = (
            str(self.sessions_dir),
            stat.st_mtime_ns,
            len(jsonl_entries),
        )
        cached = _meta_cache.get(signature)
        if cached is not None and time.time() - cached[0] < _META_CACHE_TTL_SECONDS:
            rows = list(cached[1])
        else:
            rows = []
            for entry in jsonl_entries:
                try:
                    with open(entry.path, encoding="utf-8", errors="replace") as handle:
                        first = handle.readline().strip()
                    meta = json.loads(first) if first else {}
                except (OSError, ValueError):
                    continue
                if not isinstance(meta, dict) or meta.get("_type") != "session_meta":
                    continue
                key = str(meta.get("key") or "")
                if not key:
                    continue
                try:
                    parsed = SessionKey.parse(key)
                except Exception:
                    continue
                try:
                    updated_at = entry.stat().st_mtime
                except OSError:
                    updated_at = time.time()
                rows.append(
                    {
                        "key": key,
                        "agent_id": parsed.agent_id,
                        "session_id": parsed.session_id,
                        "project_path": str(meta.get("project_path") or ""),
                        "created_at": meta.get("created_at", updated_at),
                        "updated_at": updated_at,
                    }
                )
            rows.sort(key=lambda row: float(row.get("updated_at") or 0), reverse=True)
            _meta_cache.clear()
            _meta_cache[signature] = (time.time(), rows)
        if limit is not None:
            return rows[: max(0, limit)]
        return rows

    def clear(self, key: SessionKey | str) -> bool:
        """Forget a session's transcript but keep its key and state.

        Appends one reset record instead of rewriting the JSONL: the file
        stays append-only, and a later load stops reading at the boundary.
        Returns False when the session has no file yet.
        """
        if isinstance(key, str):
            key = SessionKey.parse(key)

        path = self._get_session_path(key)
        session = self._sessions.get(str(key))
        if session is None:
            session = self.load(key)
        if session is None:
            return False

        record = {"_type": "session_reset", "updated_at": time.time()}
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

        session.messages.clear()
        session.checkpoints.clear()
        session.updated_at = time.time()
        return True

    def delete(self, key: SessionKey | str) -> bool:
        """Delete a session and its JSONL file.

        Args:
            key: Session key.

        Returns:
            True if deleted, False if not found.
        """
        if isinstance(key, str):
            key = SessionKey.parse(key)

        path = self._get_session_path(key)
        key_str = str(key)

        if key_str in self._sessions:
            del self._sessions[key_str]

        if path.exists():
            path.unlink()
            return True

        return False

    def recover_all(self) -> list[str]:
        """Recover all sessions from JSONL files on disk.

        Called on startup to rebuild the session index.

        Returns:
            List of recovered session keys.
        """
        recovered = []
        for path in self.sessions_dir.glob("*.jsonl"):
            stem = path.stem
            parts = stem.split("_", 1)
            if len(parts) != 2:
                continue

            agent_id, session_id = parts
            try:
                key = SessionKey(agent_id=agent_id, session_id=session_id)
            except ValueError:
                continue

            session = self.load(key)
            if session:
                recovered.append(str(key))

        return recovered

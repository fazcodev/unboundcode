"""Checkpoint records: rendering, state extraction, and pinned rules.

A checkpoint is stored as fields, never as rendered text, so a resume rebuilds
the identical message deterministically. The narrative comes from the model;
the session state is extracted by code from tool calls, so it exists even when
the summarizer fails. A pinned rule is kept only when it is an exact quote of
a user message, which stops the model from paraphrasing or inventing one.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

from unboundcode.context_engine.budget import (
    message_content,
    message_role,
    message_tool_calls,
)

CHECKPOINT_OPEN = "<unboundcode-checkpoint"
ACK_MESSAGE = "Checkpoint loaded. Continuing from it."
CHECKPOINT_RE = re.compile(
    r"<unboundcode-checkpoint\b[^>]*>.*?</unboundcode-checkpoint>",
    re.DOTALL,
)

RULE_MAX_CHARS = 300
ACTIVE_REQUEST_MAX_CHARS = 4_000
# The plan budgets about 800 tokens for the state block. Forty long paths
# would otherwise spend the whole checkpoint reserve on paths alone.
STATE_MAX_CHARS = 3_000

PATH_KEYS = ("path", "file_path", "filepath", "filename", "file", "target", "paths")
COMMAND_KEYS = ("command", "cmd")
WRITE_RE = re.compile(
    r"write|edit|patch|create|replace|delete|remove|move|rename|apply", re.IGNORECASE
)
COMMAND_TOOL_RE = re.compile(r"shell|bash|exec|run|command|terminal", re.IGNORECASE)
RULE_FLOOR_RE = re.compile(
    r"\b(?:always|never|must|do not|don't|make sure|from now on|only)\b",
    re.IGNORECASE,
)
EXIT_CODE_RE = re.compile(
    r"(?:exit code|exit status)\s*[:=]?\s*(-?\d+)", re.IGNORECASE
)
STATUS_CODE_RE = re.compile(r"status code\s*[:=]?\s*(\d+)", re.IGNORECASE)


@dataclass
class Checkpoint:
    """One compaction boundary, persisted field by field."""

    summary: str = ""
    n: int = 1
    id: str = ""
    state: dict[str, list[str]] = field(default_factory=dict)
    pinned_rules: list[str] = field(default_factory=list)
    active_request: str = ""
    through_seq: int = 0
    kind: str = "llm"
    trigger: str = "manual"
    tokens_before: int = 0
    tokens_after: int = 0
    model: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "n": self.n,
            "summary": self.summary,
            "state": self.state,
            "pinned_rules": list(self.pinned_rules),
            "active_request": self.active_request,
            "through_seq": self.through_seq,
            "kind": self.kind,
            "trigger": self.trigger,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "model": self.model,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Checkpoint":
        """Build a checkpoint from a record, tolerating legacy shapes."""

        state = data.get("state")
        if not isinstance(state, dict):
            state = {}
        cleaned_state: dict[str, list[str]] = {}
        for key in ("files_modified", "files_read", "commands", "errors"):
            values = state.get(key)
            if isinstance(values, list):
                cleaned_state[key] = [str(value) for value in values if value]
        try:
            n = int(data.get("n") or 1)
        except (TypeError, ValueError):
            n = 1
        try:
            through_seq = int(data.get("through_seq") or 0)
        except (TypeError, ValueError):
            through_seq = 0
        pinned_rules = data.get("pinned_rules")
        if not isinstance(pinned_rules, list):
            pinned_rules = []
        return cls(
            summary=str(data.get("summary") or ""),
            n=n,
            id=str(data.get("id") or ""),
            state=cleaned_state,
            pinned_rules=[str(rule) for rule in pinned_rules if rule],
            active_request=str(data.get("active_request") or ""),
            through_seq=through_seq,
            kind=str(data.get("kind") or "legacy"),
            trigger=str(data.get("trigger") or "legacy"),
            tokens_before=int(data.get("tokens_before") or 0),
            tokens_after=int(data.get("tokens_after") or 0),
            model=str(data.get("model") or ""),
            timestamp=float(data.get("timestamp") or time.time()),
        )


def new_checkpoint(
    summary: str,
    *,
    n: int,
    state: dict[str, list[str]],
    pinned_rules: list[str],
    active_request: str,
    through_seq: int,
    kind: str,
    trigger: str,
    tokens_before: int,
    tokens_after: int,
    model: str,
) -> Checkpoint:
    return Checkpoint(
        summary=summary,
        n=n,
        id=f"cp_{int(time.time())}_{n}",
        state=state,
        pinned_rules=list(pinned_rules),
        active_request=active_request,
        through_seq=through_seq,
        kind=kind,
        trigger=trigger,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        model=model,
    )


def _state_line(label: str, values: Iterable[str]) -> str:
    return f"{label}: " + "; ".join(values)


def render_state(state: dict[str, list[str]]) -> str:
    """Render the deterministic state block; empty categories are omitted."""

    lines: list[str] = []
    for key, label in (
        ("files_modified", "Files modified"),
        ("files_read", "Files read"),
        ("commands", "Commands"),
        ("errors", "Errors"),
    ):
        values = [str(value) for value in state.get(key) or [] if value]
        if values:
            lines.append(_state_line(label, values))
    block = "\n".join(lines)
    if len(block) > STATE_MAX_CHARS:
        return block[: STATE_MAX_CHARS - 3].rstrip() + "..."
    return block


def render_checkpoint(checkpoint: Checkpoint) -> str:
    """Deterministic rendering; the marker is how the next compactor finds it."""

    lines = [
        f'<unboundcode-checkpoint id="{checkpoint.id}" n="{checkpoint.n}">',
        "Earlier messages in this session were summarized. Continue from here.",
    ]
    if checkpoint.pinned_rules:
        lines.append("## Standing rules (verbatim)")
        lines.extend(f"- {rule}" for rule in checkpoint.pinned_rules)
    if checkpoint.active_request:
        lines.append("## Active request (verbatim)")
        lines.append(checkpoint.active_request)
    lines.append("## Summary")
    lines.append((checkpoint.summary or "unknown").strip())
    state_block = render_state(checkpoint.state)
    if state_block:
        lines.append("## Session state (auto-extracted)")
        lines.append(state_block)
    lines.append("</unboundcode-checkpoint>")
    return "\n".join(lines)


def checkpoint_message(checkpoint: Checkpoint) -> Any:
    """Build the user-role message that carries a checkpoint."""

    from unboundcode.providers.llm import Message

    return Message(role="user", content=render_checkpoint(checkpoint))


def is_checkpoint_content(text: str | None) -> bool:
    """Whether a message carries a rendered checkpoint, not a user instruction."""

    return bool(text and text.lstrip().startswith(CHECKPOINT_OPEN))


def find_previous_checkpoint(messages: Iterable[Any]) -> str | None:
    """Return the most recent rendered checkpoint message, if any.

    N6: kept only for boundary detection. Compaction must use the persisted
    checkpoint, never a message that merely looks like one — a tool result
    or injected text starting with ``<unboundcode-checkpoint`` would
    otherwise be trusted as the previous checkpoint.
    """

    found = None
    for message in messages:
        content = message_content(message)
        if is_checkpoint_content(content):
            found = (content or "").strip()
    return found


def _call_parts(call: Any) -> tuple[str, str, dict[str, Any]]:
    """Normalize a tool call from the wire payload or a ToolCall object."""

    if isinstance(call, dict):
        call_id = str(call.get("id") or "")
        function = call.get("function")
        if isinstance(function, dict):
            name = str(function.get("name") or "")
            raw = function.get("arguments")
        else:
            name = str(call.get("name") or "")
            raw = call.get("arguments")
    else:
        call_id = str(getattr(call, "id", "") or "")
        name = str(getattr(call, "name", "") or "")
        raw = getattr(call, "arguments", None)
    arguments: dict[str, Any] = {}
    if isinstance(raw, dict):
        arguments = raw
    elif isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            arguments = parsed
    return call_id, name, arguments


def _paths(arguments: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for key in PATH_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and value:
            values.append(value)
        elif isinstance(value, list):
            values.extend(str(item) for item in value if item)
    return values


def looks_like_error(content: str) -> bool:
    """Whether a tool result reports an error.

    An exit code counts only when it is non-zero (``exit code -1`` included);
    an HTTP status counts only at 400+. The old ``[1-9]`` first-digit check
    flagged ``status code 200`` as an error and missed negative exit codes.
    """

    if content.lstrip().startswith("Error"):
        return True
    exit_match = EXIT_CODE_RE.search(content)
    if exit_match and int(exit_match.group(1)) != 0:
        return True
    status_match = STATUS_CODE_RE.search(content)
    return bool(status_match) and int(status_match.group(1)) >= 400


def _merge(previous: Iterable[str], current: Iterable[str], cap: int) -> list[str]:
    """Newest first, deduplicated, capped.

    ``current`` is chronological (oldest first), so it is reversed.
    ``previous`` is already stored newest first, so it is taken as-is:
    reversing it again would keep the oldest previous entries under cap
    pressure and drop the newest ones.
    """

    merged: list[str] = []
    seen: set[str] = set()
    for value in [*list(current)[::-1], *list(previous)]:
        if not value or value in seen:
            continue
        seen.add(value)
        merged.append(value)
        if len(merged) >= cap:
            break
    return merged


def extract_state(
    messages: Iterable[Any], previous: dict[str, list[str]] | None = None
) -> dict[str, list[str]]:
    """Extract files, commands, and errors from tool calls; no model involved."""

    messages = list(messages)
    results: dict[str, str] = {}
    for message in messages:
        if message_role(message) != "tool":
            continue
        call_id = str(getattr(message, "tool_call_id", "") or "")
        if not call_id and isinstance(message, dict):
            call_id = str(message.get("tool_call_id") or "")
        if call_id:
            results[call_id] = message_content(message) or ""

    files_modified: list[str] = []
    files_read: list[str] = []
    commands: list[str] = []
    errors: list[str] = []
    for message in messages:
        if message_role(message) != "assistant":
            continue
        for call in message_tool_calls(message):
            call_id, name, arguments = _call_parts(call)
            for path in _paths(arguments):
                if WRITE_RE.search(name):
                    files_modified.append(path)
                else:
                    files_read.append(path)
            if COMMAND_TOOL_RE.search(name):
                command = arguments.get("command") or arguments.get("cmd")
                if isinstance(command, str) and command.strip():
                    output = results.get(call_id, "")
                    status = "error" if looks_like_error(output) else "ok"
                    commands.append(f"{command.strip()[:200]} ({status})")
    for message in messages:
        if message_role(message) != "tool":
            continue
        output = message_content(message) or ""
        if output and looks_like_error(output):
            errors.append(" ".join(output.split())[:200])

    previous = previous or {}
    return {
        "files_modified": _merge(previous.get("files_modified") or [], files_modified, 40),
        "files_read": _merge(previous.get("files_read") or [], files_read, 40),
        "commands": _merge(previous.get("commands") or [], commands, 15),
        "errors": _merge(previous.get("errors") or [], errors, 8),
    }


def normalize_rule(text: str) -> str:
    """Casefold, collapse whitespace, and strip edge punctuation."""

    value = " ".join((text or "").casefold().split())
    return value.strip(" \t\r\n.!?,;:\"'`-")


def validate_pinned_rules(
    candidates: Iterable[str],
    sources: Iterable[str],
    previous_rules: Iterable[str] = (),
    *,
    max_items: int = 25,
) -> tuple[list[str], int]:
    """Keep only candidates that quote a user message; report drops.

    Returns ``(pinned, dropped)``. ``dropped`` counts candidates that failed
    the quote check plus rules removed by the cap, so overflow is never silent.
    """

    blob = normalize_rule("\n".join(source for source in sources if source))
    accepted: list[str] = []
    accepted_norm: set[str] = set()
    rejected = 0
    for line in candidates:
        text = " ".join((line or "").split())[:RULE_MAX_CHARS]
        norm = normalize_rule(text)
        if not norm:
            continue
        if norm in accepted_norm:
            # A repeated line is not a dropped rule.
            continue
        if norm not in blob:
            rejected += 1
            continue
        accepted_norm.add(norm)
        accepted.append(text)

    combined: list[str] = []
    seen: set[str] = set()
    for rule in [*previous_rules, *accepted]:
        norm = normalize_rule(rule)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        combined.append(rule[:RULE_MAX_CHARS])
    overflow = max(0, len(combined) - max_items)
    if overflow:
        combined = combined[-max_items:]
    return combined, rejected + overflow


def _is_system_notice(message: Any) -> bool:
    """Synthetic in-memory user notices such as stuck/workspace updates."""

    return (message_content(message) or "").lstrip().startswith("[SYSTEM]")


def extractive_summary(messages: Iterable[Any]) -> str:
    """A checkpoint narrative built without a model."""

    requests = [
        " ".join((message_content(message) or "").split())[:300]
        for message in messages
        if message_role(message) == "user"
        and message_content(message)
        and not is_checkpoint_content(message_content(message))
        and not _is_system_notice(message)
    ][-8:]
    lines = [
        "## GOAL",
        "Continue the task from the user requests below.",
        "## PROGRESS",
        "unknown",
        "## DECISIONS",
        "unknown",
        "## FINDINGS",
        "unknown",
        "## FAILED",
        "unknown",
        "## NEXT",
        "Continue from the latest user request and the session state.",
        "## USER REQUESTS",
    ]
    if requests:
        lines.extend(f"- {request}" for request in requests)
    else:
        lines.append("- unknown")
    return "\n".join(lines)


def rules_regex_floor(
    messages: Iterable[Any], *, max_items: int = 25
) -> list[str]:
    """Verbatim instruction-like lines, used only when the summarizer fails."""

    rules: list[str] = []
    for message in messages:
        if message_role(message) != "user":
            continue
        content = message_content(message) or ""
        if is_checkpoint_content(content) or _is_system_notice(message):
            continue
        for line in content.splitlines():
            text = " ".join(line.split())
            if text and RULE_FLOOR_RE.search(text):
                rules.append(text[:RULE_MAX_CHARS])
    unique: list[str] = []
    seen: set[str] = set()
    for rule in rules:
        norm = normalize_rule(rule)
        if norm in seen:
            continue
        seen.add(norm)
        unique.append(rule)
    return unique[-max_items:]

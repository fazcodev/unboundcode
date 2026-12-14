"""Safe cut points, list validation, and stale tool-result clearing.

A cut may never split an atomic unit. One unit is a user message, an
assistant message without tool calls, or an assistant message with tool calls
plus every tool result answering it. A tail that started with a ``tool``
message whose assistant parent was summarized away is invalid for every
provider, so the boundary logic and the validator share the unit model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from unboundcode.context_engine.budget import (
    estimate_message,
    estimate_messages,
    message_content,
    message_role,
    message_tool_calls,
)
from unboundcode.context_engine.checkpoint import is_checkpoint_content

CLEARED_TEMPLATE = (
    "[tool result cleared to save context: {name}, {chars} chars. "
    "{preview} Re-run the tool if needed.]"
)


def message_name(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("name") or "")
    return str(getattr(message, "name", "") or "")


def message_tool_call_id(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("tool_call_id") or "")
    return str(getattr(message, "tool_call_id", "") or "")


def message_seq(message: Any) -> int | None:
    value = (
        message.get("seq")
        if isinstance(message, dict)
        else getattr(message, "seq", None)
    )
    return int(value) if isinstance(value, int) else None


def _call_ids(message: Any) -> list[str]:
    ids: list[str] = []
    for call in message_tool_calls(message):
        if isinstance(call, dict):
            call_id = call.get("id")
        else:
            call_id = getattr(call, "id", None)
        if call_id:
            ids.append(str(call_id))
    return ids


@dataclass(frozen=True)
class Unit:
    """One atomic stretch of messages: ``[start, end)``."""

    start: int
    end: int
    role: str


def build_units(messages: list[Any]) -> list[Unit]:
    """Group messages so a cut can only fall between units."""

    units: list[Unit] = []
    index = 0
    total = len(messages)
    while index < total:
        role = message_role(messages[index])
        if role == "tool":
            # An orphan result is its own unit and is never a cut candidate.
            units.append(Unit(index, index + 1, "tool"))
            index += 1
            continue
        end = index + 1
        if role == "assistant" and message_tool_calls(messages[index]):
            while end < total and message_role(messages[end]) == "tool":
                end += 1
        units.append(Unit(index, end, role))
        index = end
    return units


def plan_cut(
    messages: list[Any],
    keep_budget: int,
    *,
    min_old_units: int = 2,
) -> int | None:
    """Return the index of the first retained message, or None.

    The cut is the earliest safe boundary whose tail fits ``keep_budget``:
    that is the largest verbatim tail that fits. A user boundary is preferred
    when one fits, because it keeps whole turns together. When even the last
    unit does not fit, that unit is retained alone. Nothing is cut when fewer
    than ``min_old_units`` units would move into the checkpoint.
    """

    if len(messages) < 2:
        return None
    all_units = build_units(messages)
    candidates = [
        unit
        for unit in all_units
        if unit.role in ("user", "assistant")
        and message_seq(messages[unit.start]) is not None
    ]
    if not candidates:
        return None

    fitting = [
        unit
        for unit in candidates
        if estimate_messages(messages[unit.start :]) <= keep_budget
    ]
    if fitting:
        chosen = fitting[0]
        if chosen.role != "user":
            user_fitting = [unit for unit in fitting if unit.role == "user"]
            if user_fitting:
                chosen = user_fitting[0]
    else:
        last = all_units[-1]
        if last.role not in ("user", "assistant"):
            return None
        if message_seq(messages[last.start]) is None:
            return None
        chosen = last

    old_units = [
        unit
        for unit in all_units
        if unit.start < chosen.start
        and unit.role != "system"
        # A checkpoint and its ack are synthetic; only persisted units count
        # toward the two-new-units rule after a compaction.
        and message_seq(messages[unit.start]) is not None
    ]
    if len(old_units) < min_old_units:
        return None
    return chosen.start


def next_cut(messages: list[Any], after: int) -> int | None:
    """Return the next unit start after ``after`` that is a legal cut."""

    for unit in build_units(messages):
        if unit.start <= after:
            continue
        if unit.role in ("user", "assistant") and message_seq(
            messages[unit.start]
        ) is not None:
            return unit.start
    return None


def validate_message_list(messages: list[Any]) -> None:
    """Raise ``ValueError`` when the list would be rejected by a provider."""

    units = build_units(messages)
    if not units:
        return

    first = next((unit for unit in units if unit.role != "system"), None)
    if first is not None and first.role != "user":
        raise ValueError("the first non-system message must be a user message")

    previous_role: str | None = None
    previous_had_tool_calls = False
    for unit in units:
        if unit.role == "system":
            continue
        if unit.role == "tool":
            raise ValueError(
                f"tool result at index {unit.start} has no assistant tool call"
            )
        if unit.role not in ("user", "assistant"):
            continue
        if previous_role == unit.role:
            # assistant(tool_calls) -> tool results -> assistant(answer) is how
            # every completed turn ends; only a repeated reply is invalid.
            # user -> user is valid too: a cancelled turn with no reply is
            # followed by the next question, and providers already accept it
            # when a session is replayed.
            allowed = (
                unit.role == "user"
                or (unit.role == "assistant" and previous_had_tool_calls)
            )
            if not allowed:
                raise ValueError(
                    f"two adjacent {unit.role} messages around index {unit.start}"
                )
        previous_role = unit.role
        previous_had_tool_calls = bool(message_tool_calls(messages[unit.start]))

        calls = message_tool_calls(messages[unit.start])
        if not calls or unit.role != "assistant":
            continue
        expected = set(_call_ids(messages[unit.start]))
        answered = [
            message_tool_call_id(messages[index])
            for index in range(unit.start + 1, unit.end)
        ]
        missing = [call_id for call_id in expected if call_id not in answered]
        if missing:
            raise ValueError(
                f"tool calls {missing} at index {unit.start} have no result"
            )
        extra = [call_id for call_id in answered if call_id not in expected]
        if extra:
            raise ValueError(
                f"tool results {extra} at index {unit.start} answer nothing"
            )


def _first_line(text: str, limit: int = 120) -> str:
    line = next((item.strip() for item in text.splitlines() if item.strip()), "")
    if len(line) > limit:
        line = line[: limit - 3].rstrip() + "..."
    return f"{line}. " if line else ""


def clear_stale_tool_results(
    messages: list[Any],
    *,
    stop_tokens: int,
    keep_recent: int = 8,
    protected_tools: Iterable[str] = (),
    include_current_turn: bool = False,
) -> int:
    """Replace old tool results with a short marker, in place.

    Only results before the last real user message are candidates, never one
    of the last ``keep_recent`` results, and never a protected tool. Above the
    hard limit ``include_current_turn`` drops the last-user restriction so the
    request can still fit. The message, its ``tool_call_id``, and its ``name``
    survive, so the list stays valid. This is in memory only; the JSONL keeps
    the full result.
    """

    if not messages:
        return 0
    protected = {name.casefold() for name in protected_tools}
    tool_indexes = [
        index
        for index, message in enumerate(messages)
        if message_role(message) == "tool"
    ]
    if not tool_indexes:
        return 0
    # "Real" user message: persisted (has a seq) and not a checkpoint. The
    # checkpoint message and memory-only nudges (stuck signal, empty-reply
    # retry) are user-role but synthetic; treating one as the turn boundary
    # would make the current turn's tool results clearable.
    last_user = max(
        (
            index
            for index, message in enumerate(messages)
            if message_role(message) == "user"
            and message_seq(message) is not None
            and not is_checkpoint_content(message_content(message) or "")
        ),
        default=-1,
    )
    recent = set(tool_indexes[-keep_recent:]) if keep_recent > 0 else set()
    candidates = [
        index
        for index in tool_indexes
        if (include_current_turn or index < last_user)
        and index not in recent
        and message_name(messages[index]).casefold() not in protected
    ]
    if not candidates:
        return 0

    remaining = estimate_messages(messages)
    cleared = 0
    for index in candidates:
        if remaining <= stop_tokens:
            break
        message = messages[index]
        content = message_content(message) or ""
        if not content:
            continue
        replacement = CLEARED_TEMPLATE.format(
            name=message_name(message) or "tool",
            chars=len(content),
            preview=_first_line(content),
        )
        if isinstance(message, dict):
            message["content"] = replacement
        else:
            message.content = replacement
        remaining -= estimate_message(
            {"role": "tool", "content": content}
        ) - estimate_message({"role": "tool", "content": replacement})
        cleared += 1
    return cleared

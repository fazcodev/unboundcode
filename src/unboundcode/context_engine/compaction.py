"""Checkpoint-based context compaction.

The layers run in order:

1. Clear stale tool results in memory (no model call). Tool output is most of
   the tokens in a coding session, and the JSONL keeps the full result, so
   this is cheap and reversible.
2. Write a checkpoint: deterministic state, a model narrative that folds the
   previous checkpoint in, and pinned user rules, followed by the largest
   verbatim tail that fits.
3. Fall back to an extractive checkpoint only when the request would fail
   anyway.

Compaction is append-only. The session file gains one ``compaction`` line and
is never rewritten, so the memory worker's message-count cursor stays valid.
Working on a copy and swapping last means a cancelled or failed summary never
touches the conversation.
"""

from __future__ import annotations

import asyncio
import copy
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from unboundcode.config import ContextConfig, get_settings
from unboundcode.context_engine.boundaries import (
    build_units,
    clear_stale_tool_results,
    message_name,
    message_role,
    message_seq,
    next_cut,
    plan_cut,
    validate_message_list,
)
from unboundcode.context_engine.budget import (
    DEFAULT_WINDOW,
    Budget,
    compute_budget,
    estimate_messages,
    estimate_text,
    message_content,
    message_tool_calls,
)
from unboundcode.context_engine.checkpoint import (
    ACK_MESSAGE,
    ACTIVE_REQUEST_MAX_CHARS,
    Checkpoint,
    _call_parts,
    checkpoint_message,
    extract_state,
    extractive_summary,
    find_previous_checkpoint,
    is_checkpoint_content,
    looks_like_error,
    new_checkpoint,
    render_checkpoint,
    rules_regex_floor,
    validate_pinned_rules,
)
from unboundcode.memstore.context import strip_memory_parts, strip_memory_text

DEFAULT_CAPS: dict[str, int] = {
    "user": 4_000,
    "assistant": 2_000,
    "tool_call": 200,
    "tool_head": 500,
    "tool_tail": 300,
    "error_head": 1_200,
    "error_tail": 600,
}

_MAX_CHUNKS = 4

_RULES_HEADING_RE = re.compile(
    r"(?im)^[ \t]*#{2,3}[ \t]*rules\b[^\n]*(?:\n|$)"
)
_GOAL_HEADING_RE = re.compile(r"(?im)^[ \t]*#{2,3}[ \t]*goal\b")
_NEXT_HEADING_RE = re.compile(r"(?m)^[ \t]*#{2,3}[ \t]+\S")

SUMMARY_PROMPT = """You are compacting the working context of a coding agent so it can
continue the task without the original messages. Output ONLY the markdown below.
- Preserve exact identifiers: file paths, function names, commands, error text,
  numbers, URLs.
- Never invent. Write "unknown" when something is not known.
- Keep what changes what the agent does next. Drop pleasantries, repeated
  attempts, raw tool output.
- If a PREVIOUS CHECKPOINT is given, UPDATE it: keep what is still true, remove
  what is finished or obsolete, add the new material. Do not append a second copy.
- Keep the whole checkpoint under {summary_max_tokens} tokens.
{focus}
## RULES
One per line. Instructions from the user that must keep applying. Copy them
EXACTLY from user messages, including rules in the previous checkpoint that
still apply. Write "none" if there are none.

## GOAL            (task and success criteria)
## PROGRESS        (done so far, with file paths and verification results)
## DECISIONS       (what was chosen and why)
## FINDINGS        (facts learned about the code or environment)
## FAILED          (approaches tried and abandoned, and why)
## NEXT            (current state and the next concrete steps)

PREVIOUS CHECKPOINT:
{previous}

CONVERSATION TO SUMMARIZE:
{span}
"""


class SummaryError(RuntimeError):
    """The summarizer returned text that is not a checkpoint."""


@dataclass
class CompactionResult:
    """What one compaction attempt did, for the caller to print and audit."""

    ok: bool = False
    trigger: str = "auto"
    method: str = "none"  # none | cleared | compact | extractive
    tokens_before: int = 0
    tokens_after: int = 0
    checkpoint: Checkpoint | None = None
    messages: list[Any] | None = None
    cleared_results: int = 0
    kept_messages: int = 0
    pinned_rules: int = 0
    rules_dropped: int = 0
    saved: bool = False
    warnings: list[str] = field(default_factory=list)
    reason: str | None = None

    @property
    def saved_tokens(self) -> int:
        return max(0, self.tokens_before - self.tokens_after)


def format_compaction_result(result: CompactionResult) -> str:
    """One console line: tokens, checkpoint number, kept messages, rules."""

    if result.method == "none":
        if result.reason:
            return f"Context unchanged: {result.reason}."
        return "Context unchanged: nothing to compact."
    if result.method == "cleared":
        return (
            f"Tool results cleared: {result.tokens_before:,} -> "
            f"{result.tokens_after:,} tokens (saved {result.saved_tokens:,}) | "
            "no summary call"
        )
    checkpoint = result.checkpoint
    number = checkpoint.n if checkpoint else 0
    return (
        f"Context compacted: {result.tokens_before:,} -> "
        f"{result.tokens_after:,} tokens (saved {result.saved_tokens:,}) | "
        f"checkpoint {number} | kept last {result.kept_messages} messages | "
        f"{result.pinned_rules} rules pinned"
    )


def is_context_overflow(error: BaseException) -> bool:
    """Provider reported that the request exceeds the context window."""

    try:
        import litellm

        if isinstance(error, litellm.ContextWindowExceededError):
            return True
    except Exception:  # noqa: BLE001 - the substring check still applies
        pass
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "maximum context length",
            "context_length_exceeded",
            "prompt is too long",
            "too many tokens",
        )
    )


def _clip(text: str, limit: int) -> str:
    if limit <= 0 or len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def _head_tail(text: str, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted} chars omitted] ...\n{text[-tail:]}"


def _cleared_with_memory(
    cleared: list[Any], clean: list[Any], original: list[Any]
) -> list[Any]:
    """Keep memory parts on a Stage-A-only result while copying cleared results."""

    result = [copy.copy(message) for message in original]
    for index, message in enumerate(cleared):
        if index >= len(result) or message_role(message) != "tool":
            continue
        if message_content(message) == message_content(clean[index]):
            continue
        content = message_content(message)
        target = result[index]
        if isinstance(target, dict):
            target["content"] = content
        else:
            target.content = content
    return result


def _last_real_user(messages: Iterable[Any]) -> str:
    """Last persisted, non-checkpoint user message, verbatim and bounded."""

    value = ""
    for message in messages:
        if message_role(message) != "user" or message_seq(message) is None:
            continue
        content = (message_content(message) or "").strip()
        if content and not is_checkpoint_content(content):
            value = content[:ACTIVE_REQUEST_MAX_CHARS]
    return value


def format_span(
    messages: Iterable[Any], *, caps: dict[str, int] | None = None
) -> str:
    """Format the old span for the summarizer with bounded per-message caps."""

    limits = {**DEFAULT_CAPS, **(caps or {})}
    parts: list[str] = []
    for message in messages:
        role = message_role(message)
        if role == "system":
            continue
        content = strip_memory_text(message_content(message) or "")
        if is_checkpoint_content(content):
            # The previous checkpoint already arrives as its own prompt
            # section; including it again would duplicate it in the span.
            continue
        if role == "user":
            parts.append(f"USER: {_clip(content, limits['user'])}")
        elif role == "assistant":
            if content:
                parts.append(f"ASSISTANT: {_clip(content, limits['assistant'])}")
            for call in message_tool_calls(message):
                _, name, arguments = _call_parts(call)
                try:
                    preview = json.dumps(arguments, sort_keys=True, default=str)
                except (TypeError, ValueError):
                    preview = str(arguments)
                parts.append(
                    f"TOOL CALL: {name}({_clip(preview, limits['tool_call'])})"
                )
        elif role == "tool":
            name = message_name(message) or "tool"
            if looks_like_error(content):
                rendered = _head_tail(
                    content, limits["error_head"], limits["error_tail"]
                )
            else:
                rendered = _head_tail(
                    content, limits["tool_head"], limits["tool_tail"]
                )
            parts.append(f"TOOL RESULT ({name}): {rendered}")
    return "\n".join(parts)


def build_summary_prompt(
    *,
    span: str,
    previous: str = "",
    focus: str | None = None,
    summary_max_tokens: int = 1_500,
) -> str:
    # Strip first: a whitespace-only focus (e.g. "/compaction " typed with a
    # trailing space) must never become an empty Focus line. The CLI parser
    # already maps blank input to None; this keeps the invariant at this
    # layer too, for any other caller.
    focus_text = focus.strip() if focus else ""
    focus_line = f"- Focus: {focus_text}\n" if focus_text else ""
    return SUMMARY_PROMPT.format(
        summary_max_tokens=summary_max_tokens,
        focus=focus_line,
        previous=previous or "none",
        span=span,
    )


def _cap_summary(summary: str, max_tokens: int) -> str:
    """Trim an over-long summary at a section boundary.

    ``summary_max_tokens`` is enforced in the prompt, but that does not stop
    a model from returning more prose than the prompt asks for. The
    checkpoint reserve in the budget assumes the summary stays near the cap,
    so an over-long one is cut back to the last complete ``##`` section that
    fits.
    """

    if max_tokens <= 0 or estimate_text(summary) <= max_tokens:
        return summary
    # Sections start at "## " headings; keep whole ones while they fit.
    parts = summary.split("\n## ")
    kept = parts[0]
    for part in parts[1:]:
        candidate = kept + "\n## " + part
        if estimate_text(candidate) > max_tokens:
            break
        kept = candidate
    if estimate_text(kept) > max_tokens:
        # Even the preamble alone (or a single-section summary with no
        # "## " breaks at all) is over the cap; fall back to a hard cut.
        # The previous ``len(parts) > 1`` guard returned a one-section
        # over-long summary uncapped, breaking the checkpoint reserve.
        limit = max(0, int(max_tokens * 3.5))
        return summary[:limit].rstrip()
    return kept.rstrip()


def parse_summary(text: str) -> tuple[str, list[str]]:
    """Split the model output into narrative sections and raw rule lines.

    Tolerant by design: heading matching is case-insensitive, headings may
    appear in any order, and a missing ``## RULES`` heading is not fatal —
    the whole text becomes the summary and the caller falls back to
    regex-derived rules. Discarding an otherwise good summary over heading
    formatting was the bug behind "Summarizer failed ... kept the
    conversation as it was".
    """

    value = (text or "").strip()
    if not value:
        raise SummaryError("the summary is empty")
    lowered = value.lower()
    has_goal = bool(_GOAL_HEADING_RE.search(value)) or "## goal" in lowered
    rules_match = _RULES_HEADING_RE.search(value)
    if rules_match is None:
        # No RULES heading. Tolerated only when the text still looks like a
        # structured checkpoint (a GOAL section is present) — the caller
        # supplies rules from the regex floor. Headless garbage ("not a
        # checkpoint", refusals) still fails, preserving the safety
        # contract that an unparseable summary never replaces history.
        if has_goal:
            return value, []
        raise SummaryError("the summary has no ## RULES section")
    rules_start, rules_end = rules_match.span()
    if not has_goal:
        # Rules present but no GOAL heading: dash-prefixed lines are the
        # rules; the remaining lines are the narrative. Returning the rule
        # lines inside the narrative too would duplicate them in the
        # rendered checkpoint and spend summary-cap budget on them.
        rest = value[rules_end:]
        rules: list[str] = []
        narrative_lines: list[str] = []
        for line in rest.splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                rule = stripped[2:].strip()
                if rule:
                    rules.append(rule)
            else:
                narrative_lines.append(line)
        return "\n".join(narrative_lines).strip(), rules
    next_heading = _NEXT_HEADING_RE.search(value, rules_end)
    rules_span_end = next_heading.start() if next_heading is not None else len(value)
    rules_text = value[rules_end:rules_span_end]
    rules = []
    for line in rules_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("- "):
            line = line[2:].strip()
        elif line.startswith("-"):
            line = line[1:].strip()
        if not line or line.strip(".:").casefold() in ("none", "rules"):
            continue
        if line.startswith("#"):
            # A stray heading is not a rule.
            continue
        rules.append(line)
    before = value[:rules_start].strip()
    after = value[rules_span_end:].strip()
    summary = "\n".join(part for part in (before, after) if part).strip()
    return summary, rules


def chunk_span(
    messages: list[Any],
    *,
    cap_tokens: int,
    caps: dict[str, int] | None = None,
) -> list[list[Any]]:
    """Split at unit boundaries so no summarizer input exceeds the cap.

    Sizing uses the formatted span, not the raw messages, so lowering the
    per-message caps really does produce fewer chunks.
    """

    cap_tokens = max(1, int(cap_tokens))
    limits = {**DEFAULT_CAPS, **(caps or {})}
    chunks: list[list[Any]] = []
    current: list[Any] = []
    current_tokens = 0
    for unit in build_units(messages):
        slice_ = messages[unit.start : unit.end]
        tokens = estimate_text(format_span(slice_, caps=limits))
        if tokens > cap_tokens and len(slice_) > 1:
            # One atomic unit (an assistant tool call plus many results) can
            # exceed the cap on its own. The input cap is hard (plan 5.4):
            # split the unit per message. The summarizer only reads the
            # formatted span, so splitting a unit here cannot produce an
            # invalid provider list.
            if current:
                chunks.append(current)
                current = []
                current_tokens = 0
            for message in slice_:
                message_tokens = estimate_text(
                    format_span([message], caps=limits)
                )
                if current and current_tokens + message_tokens > cap_tokens:
                    chunks.append(current)
                    current = [message]
                    current_tokens = message_tokens
                else:
                    current = current + [message]
                    current_tokens += message_tokens
            continue
        if current and current_tokens + tokens > cap_tokens:
            chunks.append(current)
            current = list(slice_)
            current_tokens = tokens
        else:
            current = current + slice_
            current_tokens += tokens
    if current:
        chunks.append(current)
    return chunks


class ContextCompactor:
    """Compact a message list into a checkpoint plus a verbatim tail."""

    def __init__(
        self,
        provider: Any | None = None,
        *,
        config: ContextConfig | None = None,
        console: Any | None = None,
    ) -> None:
        self.provider = provider
        self.config = config or get_settings().context
        self.console = console

    async def compact(
        self,
        messages: list[Any],
        *,
        trigger: str = "manual",
        force: bool = False,
        focus: str | None = None,
        budget: Budget | None = None,
        previous: Checkpoint | None = None,
        persist: Callable[[Checkpoint], bool] | None = None,
        model: str = "",
        tokens_before: int | None = None,
        overhead: int = 0,
    ) -> CompactionResult:
        """Run stages A and B and return the new list; never mutate the input.

        ``tokens_before`` is the caller's anchored count. Passing it keeps the
        trigger decision in one measurement: the estimate alone can sit under
        the trigger while the real prompt is over it. ``overhead`` is the tool
        schema cost the message estimate cannot see.
        """

        config = self.config
        budget = budget or compute_budget(DEFAULT_WINDOW)
        # ``clean`` is the memory-free source for summarization and state
        # extraction. ``work`` is the copy Stage A may mutate; keeping the
        # two separate means cleared tool results are still summarized with
        # their original error text and exit status.
        clean = [copy.copy(message) for message in messages]
        strip_memory_parts(clean)
        work = [copy.copy(message) for message in clean]

        result = CompactionResult(trigger=trigger)
        result.tokens_before = (
            int(tokens_before)
            if tokens_before is not None and tokens_before > 0
            else estimate_messages(work)
        )
        result.tokens_after = result.tokens_before

        if trigger == "auto" and not force and result.tokens_before <= budget.trigger:
            result.reason = "under the trigger"
            return result

        cleared = 0
        if config.clear_tool_results and result.tokens_before > budget.trigger:
            cleared = clear_stale_tool_results(
                work,
                stop_tokens=max(1, int(0.8 * budget.trigger) - int(overhead)),
                keep_recent=config.keep_recent_tool_results,
                protected_tools=config.protected_tools,
                include_current_turn=result.tokens_before > budget.hard,
            )
            if cleared:
                result.cleared_results = cleared
                result.tokens_after = estimate_messages(work) + int(overhead)
                result.method = "cleared"
        if (
            cleared
            and not force
            and result.tokens_after <= int(0.8 * budget.trigger)
        ):
            result.messages = _cleared_with_memory(work, clean, messages)
            result.ok = True
            result.reason = "tool results were enough"
            return result

        # A forced overflow compaction is recovery, not thrash: the provider
        # already rejected the context, so the two-new-units guard must not
        # block the cut when only one persisted unit exists since the last
        # compaction (observed live: second overflow right after a compaction
        # returned "nothing to compact" and the turn failed).
        cut = plan_cut(
            work,
            budget.keep_budget,
            min_old_units=1 if (force and trigger == "overflow") else 2,
        )
        if cut is None:
            if result.method == "cleared":
                result.messages = _cleared_with_memory(work, clean, messages)
                result.ok = True
                result.reason = "tool results were enough"
            else:
                result.reason = "nothing to compact"
            return result

        # Summaries and state come from the untouched, memory-free source;
        # only the retained tail uses the Stage-A-cleared copies.
        old = clean[:cut]
        tail = [message for message in work[cut:] if message_role(message) != "system"]
        system_messages = [
            message for message in work if message_role(message) == "system"
        ]
        if not tail or message_seq(tail[0]) is None:
            result.reason = "nothing to compact"
            return result

        # N6: use only the persisted checkpoint, never a message that looks
        # like a checkpoint (first compaction after /clear has none).
        previous_text = render_checkpoint(previous) if previous is not None else ""
        # An active request is only needed when the cut lands mid-turn (the
        # retained tail starts with an assistant/tool message). At a clean
        # user boundary the new request is already in the tail; labelling an
        # older, completed request as "active" would mislead the model.
        active_request = (
            _last_real_user(old)
            if tail and message_role(tail[0]) != "user"
            else ""
        )
        state = extract_state(old, previous.state if previous else None)

        kind = "llm"
        try:
            summary, rule_candidates = await self._summarize(
                old, previous_text, focus, config
            )
        except asyncio.CancelledError:
            # Plan 5.5: a cancelled summary call leaves the session
            # untouched. CancelledError is an Exception subclass, so it must
            # be re-raised before the generic handler below can convert it
            # into the extractive/cleared fallback policy.
            raise
        except Exception as error:  # noqa: BLE001 - the policy below decides
            if trigger == "manual" or (
                trigger == "auto" and result.tokens_before <= budget.hard
            ):
                if cleared:
                    result.messages = _cleared_with_memory(work, clean, messages)
                result.method = "cleared" if cleared else "none"
                result.ok = bool(cleared)
                result.reason = f"summarizer failed: {error}"
                result.warnings.append(
                    f"Summarizer failed ({error}); kept the conversation as it was."
                )
                return result
            summary = extractive_summary(old)
            rule_candidates = rules_regex_floor(
                old, max_items=config.pinned_rules_max
            )
            kind = "extractive"
            result.warnings.append(
                f"Summarizer failed ({error}); wrote an extractive checkpoint."
            )

        if kind == "llm" and not rule_candidates:
            # parse_summary tolerates a missing ## RULES heading (## GOAL
            # present) and returns no candidates. Supplement them with the
            # regex floor from the old span instead of silently losing the
            # user's standing rules; validate_pinned_rules below still
            # verifies every candidate verbatim.
            rule_candidates = rules_regex_floor(
                old, max_items=config.pinned_rules_max
            )

        sources: list[str] = []
        for message in old:
            if message_role(message) != "user" or message_seq(message) is None:
                continue
            content = (message_content(message) or "").strip()
            if content and not is_checkpoint_content(content):
                sources.append(content)
        if previous is not None:
            sources.extend(previous.pinned_rules)
        pinned, dropped = validate_pinned_rules(
            rule_candidates,
            sources,
            previous.pinned_rules if previous else (),
            max_items=config.pinned_rules_max,
        )
        dropped_total = dropped
        if dropped:
            result.warnings.append(
                f"{dropped} rule(s) dropped: not a verbatim user quote or over "
                f"the {config.pinned_rules_max}-rule cap."
            )

        checkpoint = new_checkpoint(
            summary,
            n=(previous.n + 1) if previous else 1,
            state=state,
            pinned_rules=pinned,
            active_request=active_request,
            through_seq=message_seq(tail[0]) or 0,
            kind=kind,
            trigger=trigger,
            tokens_before=result.tokens_before,
            tokens_after=0,
            model=model,
        )

        new_messages = self._build(system_messages, checkpoint, tail)
        limit = int(budget.target * 1.15)

        def _size(candidate: list[Any]) -> int:
            return estimate_messages(candidate) + int(overhead)

        if _size(new_messages) > limit and config.clear_tool_results:
            checkpoint_cost = estimate_messages([checkpoint_message(checkpoint)])
            tail_budget = max(
                1,
                limit
                - int(overhead)
                - estimate_messages(system_messages)
                - checkpoint_cost,
            )
            clear_stale_tool_results(
                tail,
                stop_tokens=tail_budget,
                keep_recent=4,
                protected_tools=config.protected_tools,
                include_current_turn=True,
            )
            new_messages = self._build(system_messages, checkpoint, tail)

        if _size(new_messages) > limit:
            # Moving the cut later keeps a smaller verbatim tail, but the
            # messages between the old and the new boundary must join the
            # summary. Dropping them would silently lose conversation.
            boundaries: list[int] = []
            boundary = next_cut(work, cut)
            while boundary is not None:
                boundaries.append(boundary)
                boundary = next_cut(work, boundary)

            chosen: int | None = None
            chosen_tail: list[Any] = []
            for boundary in boundaries:
                smaller = [
                    message
                    for message in work[boundary:]
                    if message_role(message) != "system"
                ]
                if not smaller or message_seq(smaller[0]) is None:
                    continue
                segment = [
                    message
                    for message in clean[cut:boundary]
                    if message_role(message) != "system"
                ]
                trial = copy.copy(checkpoint)
                trial.state = extract_state(segment, checkpoint.state)
                trial.active_request = (
                    ""
                    if message_role(smaller[0]) == "user"
                    else _last_real_user([*old, *segment])
                )
                if _size(self._build(system_messages, trial, smaller)) <= limit:
                    chosen = boundary
                    chosen_tail = smaller
                    break
            if boundaries and chosen is None:
                # No tail fits even before the fold; take the smallest one and
                # let the final size check report the overshoot.
                chosen = boundaries[-1]
                chosen_tail = [
                    message
                    for message in work[chosen:]
                    if message_role(message) != "system"
                ]

            if (
                chosen is not None
                and chosen_tail
                and message_seq(chosen_tail[0]) is not None
            ):
                skipped_clean = [
                    message
                    for message in clean[cut:chosen]
                    if message_role(message) != "system"
                ]
                skipped_users = [
                    (message_content(message) or "").strip()
                    for message in skipped_clean
                    if message_role(message) == "user"
                    and message_seq(message) is not None
                    and message_content(message)
                    and not is_checkpoint_content(message_content(message))
                ]
                trial = copy.copy(checkpoint)
                trial.state = extract_state(skipped_clean, checkpoint.state)
                trial.active_request = (
                    ""
                    if message_role(chosen_tail[0]) == "user"
                    else _last_real_user([*old, *skipped_clean])
                )
                try:
                    if kind == "llm":
                        folded, extra_rules = await self._summarize(
                            skipped_clean,
                            render_checkpoint(trial),
                            focus,
                            config,
                        )
                        trial.summary = folded
                    else:
                        trial.summary = extractive_summary(
                            [*old, *skipped_clean]
                        )
                        extra_rules = rules_regex_floor(
                            [*old, *skipped_clean],
                            max_items=config.pinned_rules_max,
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as error:  # noqa: BLE001 - keep the larger tail
                    result.warnings.append(
                        f"Could not fold the skipped span ({error}); kept the "
                        "larger tail. Still above the target."
                    )
                else:
                    pinned, extra_dropped = validate_pinned_rules(
                        extra_rules,
                        [*sources, *skipped_users],
                        trial.pinned_rules,
                        max_items=config.pinned_rules_max,
                    )
                    dropped_total += extra_dropped
                    if extra_dropped:
                        result.warnings.append(
                            f"{extra_dropped} rule(s) dropped while folding: not "
                            "a verbatim user quote or over the "
                            f"{config.pinned_rules_max}-rule cap."
                        )
                    trial.pinned_rules = pinned
                    trial.through_seq = message_seq(chosen_tail[0]) or 0
                    checkpoint = trial
                    tail = chosen_tail
                    new_messages = self._build(
                        system_messages, checkpoint, tail
                    )

        try:
            validate_message_list(new_messages)
        except ValueError as error:
            # Plan 5.5/5.6: a validation abort keeps the conversation as it
            # was. Stage A may already have set result.messages to the
            # cleared copy; returning it would still swap the old tool-result
            # contents out, so clear it and report the abort as no-op.
            result.messages = None
            result.reason = f"invalid compacted list: {error}"
            result.warnings.append(
                f"Compaction aborted ({error}); kept the conversation as it was."
            )
            result.method = "none"
            result.ok = False
            return result

        checkpoint.tokens_after = _size(new_messages)
        if checkpoint.tokens_after > limit:
            result.warnings.append(
                f"Still above the target: {checkpoint.tokens_after:,} tokens."
            )

        if persist is not None:
            try:
                result.saved = bool(persist(checkpoint))
            except Exception as error:  # noqa: BLE001 - never lose the cut
                result.warnings.append(
                    f"Checkpoint not saved ({error}); resume will replay history."
                )
        else:
            result.warnings.append(
                "Checkpoint not saved; resume will replay history."
            )

        result.ok = True
        result.method = "extractive" if kind == "extractive" else "compact"
        result.checkpoint = checkpoint
        result.messages = new_messages
        result.tokens_after = checkpoint.tokens_after
        result.kept_messages = len(tail)
        result.pinned_rules = len(checkpoint.pinned_rules)
        result.rules_dropped = dropped_total
        return result

    @staticmethod
    def _build(
        system_messages: list[Any], checkpoint: Checkpoint, tail: list[Any]
    ) -> list[Any]:
        messages = [*system_messages, checkpoint_message(checkpoint)]
        if tail and message_role(tail[0]) == "user":
            # Keep user/assistant alternation when the checkpoint is followed
            # by another user turn.
            from unboundcode.providers.llm import Message

            messages.append(Message(role="assistant", content=ACK_MESSAGE))
        messages.extend(tail)
        return messages

    async def _summarize(
        self,
        messages: list[Any],
        previous_text: str,
        focus: str | None,
        config: ContextConfig,
    ) -> tuple[str, list[str]]:
        caps = dict(DEFAULT_CAPS)
        chunks = chunk_span(
            messages, cap_tokens=config.summarizer_input_cap_tokens, caps=caps
        )
        if len(chunks) > _MAX_CHUNKS:
            # Over the call budget: halve the per-message caps and retry once.
            caps = {key: max(50, value // 2) for key, value in caps.items()}
            chunks = chunk_span(
                messages,
                cap_tokens=config.summarizer_input_cap_tokens,
                caps=caps,
            )
        if len(chunks) > _MAX_CHUNKS:
            # Still over budget after halving: fold sequentially in cap-sized
            # chunks instead of forcing at most _MAX_CHUNKS groups, which
            # could push a single summarizer input past the cap.
            chunks = chunk_span(
                messages,
                cap_tokens=config.summarizer_input_cap_tokens,
                caps=caps,
            )

        if not chunks:
            raise SummaryError("there is nothing to summarize")
        folded = previous_text
        summary = ""
        collected: list[str] = []
        summarized = 0
        for chunk in chunks:
            span = format_span(chunk, caps=caps)
            if not span.strip():
                continue
            summary, rules = await self._summarize_chunk(
                span=span,
                previous=folded,
                focus=focus,
                config=config,
            )
            summarized += 1
            for rule in rules:
                if rule not in collected:
                    collected.append(rule)
            folded = summary
            if collected:
                # A later chunk must see the rules found earlier, or the notes
                # from the first chunks are lost between folds.
                folded += "\n\n## RULES\n" + "\n".join(
                    f"- {rule}" for rule in collected
                )
        if not summarized:
            raise SummaryError("there is nothing to summarize")
        return summary, collected

    async def _summarize_chunk(
        self,
        *,
        span: str,
        previous: str,
        focus: str | None,
        config: ContextConfig,
    ) -> tuple[str, list[str]]:
        if self.provider is None:
            raise SummaryError("no provider is available")
        prompt = build_summary_prompt(
            span=span,
            previous=previous,
            focus=focus,
            summary_max_tokens=config.summary_max_tokens,
        )
        last_error: Exception | None = None
        for _ in range(2):
            try:
                request_provider = copy.copy(self.provider)
                request_provider._request_type = "compaction"
                # The summary is a deterministic rewrite: no reasoning spend.
                request_provider.reasoning_effort = None
                # No output cap on the request; _cap_summary below still
                # bounds the stored summary to summary_max_tokens.
                from unboundcode.redaction import redact_messages_for_model

                response = await request_provider.chat(
                    messages=redact_messages_for_model(self._prompt_message(prompt)),
                    tools=None,
                    temperature=0.0,
                    reasoning_effort=None,
                )
                summary, rules = parse_summary(response.content or "")
                return _cap_summary(summary, config.summary_max_tokens), rules
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - retried once, then raised
                last_error = error
        raise SummaryError(str(last_error) if last_error else "unknown error")

    @staticmethod
    def _prompt_message(prompt: str) -> list[Any]:
        from unboundcode.providers.llm import Message

        return [Message(role="user", content=prompt)]


__all__ = [
    "ACK_MESSAGE",
    "CompactionResult",
    "ContextCompactor",
    "SummaryError",
    "build_summary_prompt",
    "chunk_span",
    "format_compaction_result",
    "format_span",
    "is_context_overflow",
    "parse_summary",
]

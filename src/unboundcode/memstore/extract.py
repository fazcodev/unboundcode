"""Session compression and extraction of durable memory candidates.

Extraction is deliberately conservative: the deterministic path only reads
explicit "remember", "always", "never", "we use", and "decided" statements.
Hosted extraction is opt-in through a configured light model and is always
validated locally before a pending candidate is saved.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Iterable

from unboundcode.memstore.context import PART_PATTERN, looks_like_correction
from unboundcode.memstore.models import MemoryError as StoreError
from unboundcode.memstore.secrets import redact
from unboundcode.memstore.util import repo_relative

logger = logging.getLogger(__name__)

# Plan D12: the count is a safety ceiling, applied after ranking, not a target.
MAX_CANDIDATES = 40
DECISION_CHUNK = 20
MAX_TEXT_TOKENS = 8_000
MAX_CANDIDATE_CONTENT = 800
# Plan 10.6.4: the input estimate adds this much for the instructions around the session.
PROMPT_OVERHEAD_TOKENS = 600
# Plan 6.3: decisions for ADD, UPDATE, SUPERSEDE, and NOOP.
DECISION_ACTIONS = frozenset({"ADD", "UPDATE", "SUPERSEDE", "NOOP"})
# A low-confidence decision leaves its candidate unsaved.
MIN_DECISION_CONFIDENCE = 0.5
# Decision-model plan 4.3: chunks stay short so long-context accuracy does not
# drop. A chunk that fails is retried one candidate per call before the
# deterministic ADD fallback.
DECISION_MODEL_CHUNK = 10
DECISION_RELATIONS = ("new", "same", "refines", "replaces")
_RELATION_CRITERIA = {
    "new": "`candidates.{key}` states something none of `neighbours.{key}` states.",
    "same": (
        "One of `neighbours.{key}` already states what `candidates.{key}` "
        "states, possibly in other words."
    ),
    "refines": (
        "`candidates.{key}` adds detail to one of `neighbours.{key}` without "
        "contradicting it."
    ),
    "replaces": (
        "`candidates.{key}` contradicts one of `neighbours.{key}` or makes it "
        "out of date."
    ),
}
_TYPE_CRITERIA = {
    "decision": "A choice and the reason for it.",
    "convention": "How work is done in this project.",
    "gotcha": "A trap, limitation, or surprising behavior.",
    "fact": "A durable project or environment fact.",
    "preference": "A stated user preference.",
}
_SCOPE_CRITERIA = {
    "global": "About the user and true in every project.",
    "project": "True for this project regardless of the file.",
    "file": "True only for one file or directory.",
}

_REMEMBER = re.compile(
    r"(?i)\b(?:remember|note)\s+(?:that|:)\s+(?P<text>.{8,500}?)(?:[.!?](?:\s|$)|$)"
)
# The mode word must start a sentence and stop at a clause boundary: a list
# inside a task brief ("hold the boundary (never consume the queue); ...")
# is an instruction for this turn, not a project convention.
_ALWAYS = re.compile(
    r"(?i)(?:^|(?<=[.!?])\s|\n)\s*(?P<mode>always|never)\s+"
    r"(?P<text>[^;\n]{8,240}?)(?:[.!?](?:\s|$)|\n|$)"
)
_WE_USE = re.compile(
    r"(?i)\b(?:we|this project|the project)\s+(?:use|uses|prefer|prefers)\s+"
    r"(?P<text>.{4,400}?)(?:[.!?](?:\s|$)|$)"
)
_DECIDED = re.compile(
    r"(?i)\b(?:we\s+)?(?:decided|decision)\s+(?:to|is|:)\s+"
    r"(?P<text>.{8,500}?)(?:[.!?](?:\s|$)|$)"
)

# Plan D12: a heuristic match that runs long or spans a list is a paragraph
# of instructions, not one durable statement.
MAX_STATEMENT_CONTENT = 240
_SECOND_PERSON = re.compile(r"(?i)\b(?:you|your|yours|yourself|yourselves)\b")
_TASK_SCAFFOLDING = re.compile(
    r"(?i)\b(?:acceptance criteria|checklist|tool[- ]calls?|tool budget|"
    r"iterations?|deliverables?|report back|reply with)\b"
)

_TYPES = {"decision", "convention", "gotcha", "fact", "preference"}
_SCOPES = {"global", "project", "file"}


@dataclass(slots=True)
class SessionDigest:
    """Compressed session text plus the signals extraction may use."""

    session_key: str
    project_path: str = ""
    worktree_path: str = ""
    user_text: str = ""
    assistant_text: str = ""
    text: str = ""
    tokens: int = 0
    candidates: int = 0
    # Plan D12: the model path runs only when one of these fired in the span.
    signals: frozenset[str] = frozenset()
    # Plan M15: the uncompressed length, so a caller can split a span before
    # compress_session cuts its oldest end.
    raw_chars: int = 0


@dataclass(slots=True)
class Candidate:
    """One proposed durable fact, before the write gate sees it."""

    type: str
    scope: str
    subject: str
    content: str
    importance: int = 3
    confidence: float = 0.55
    predicate: str | None = None
    rationale: str | None = None
    search_terms: list[str] = field(default_factory=list)
    source_paths: list[str] = field(default_factory=list)
    # Plan D12: an exact quote from the digest; the hosted path rejects a
    # candidate whose evidence cannot be found there.
    evidence: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "scope": self.scope,
            "subject": self.subject,
            "predicate": self.predicate,
            "content": self.content,
            "importance": self.importance,
            "confidence": self.confidence,
            "rationale": self.rationale,
            "source_paths": list(self.source_paths),
            "evidence": self.evidence,
        }


def _strip_memory(text: str | None) -> str:
    if not text:
        return ""
    return PART_PATTERN.sub("", text).strip()


_COMMAND_TOOLS = {"bash_execute", "shell", "run_command", "bash"}
_FILE_TOOLS = {"file_write", "file_edit"}
_MAX_STRUCTURED_CHARS = 4_000


def _one_line(value: str, limit: int) -> str:
    collapsed = " ".join((value or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)].rstrip() + "..."


def _tool_calls(message: Any) -> Iterable[tuple[str, str, dict[str, Any]]]:
    """Yield ``(call_id, name, arguments)`` for one assistant message."""

    for call in getattr(message, "tool_calls", None) or []:
        if not isinstance(call, dict):
            continue
        function = call.get("function") or {}
        name = str(function.get("name") or call.get("name") or "")
        args = function.get("arguments", call.get("arguments")) or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (TypeError, ValueError):
                args = {}
        if not isinstance(args, dict):
            args = {}
        yield str(call.get("id") or ""), name, args


def _command_of(name: str, args: dict[str, Any]) -> str:
    if name not in _COMMAND_TOOLS:
        return ""
    return str(args.get("command") or args.get("cmd") or "").strip()


def structured_digest(messages: Iterable[Any]) -> tuple[str, frozenset[str]]:
    """Short structured lines that hold the signals a raw transcript hides (D12).

    Only names, paths, exit state, and error classes are kept; tool output is
    never copied. Everything is redacted and bounded.
    """

    calls: dict[str, tuple[str, dict[str, Any]]] = {}
    corrections: list[str] = []
    pending_correction = ""
    command_state: dict[str, dict[str, Any]] = {}
    files_together: list[str] = []
    commits: list[str] = []
    for message in messages:
        role = str(getattr(message, "role", "") or "")
        content = _strip_memory(getattr(message, "content", "") or "")
        if role == "user" and content:
            if looks_like_correction(content):
                pending_correction = _one_line(content, 160)
            elif pending_correction:
                corrections.append(pending_correction)
                pending_correction = ""
        elif (
            role == "assistant"
            and content
            and not getattr(message, "tool_calls", None)
            and pending_correction
        ):
            # Plan D12: pair the correction with the change made next.
            corrections.append(
                f"{pending_correction} -> {_one_line(content, 160)}"
            )
            pending_correction = ""

        changed_here: list[str] = []
        for call_id, name, args in _tool_calls(message):
            calls[call_id] = (name, args)
            if name in _FILE_TOOLS:
                path = str(args.get("path") or "").strip()
                if path and path not in changed_here:
                    changed_here.append(path)
            if name == "git" and str(args.get("action") or "") == "commit":
                commits.append(_one_line(str(args.get("message") or "git commit"), 160))
            command = _command_of(name, args)
            if command:
                command_state.setdefault(
                    command, {"failed": False, "ok": 0, "error": ""}
                )
        if len(changed_here) >= 2:
            files_together.append(", ".join(changed_here[:8]))

        if role == "tool":
            call_id = str(getattr(message, "tool_call_id", "") or "")
            name = str(getattr(message, "name", "") or "")
            call_name, args = calls.get(call_id, (name, {}))
            command = _command_of(call_name or name, args)
            if command:
                state = command_state.setdefault(
                    command, {"failed": False, "ok": 0, "error": ""}
                )
                if content.startswith("Error:"):
                    state["failed"] = True
                    if not state["error"]:
                        match = re.search(
                            r"\b([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b",
                            content,
                        )
                        state["error"] = (
                            match.group(1)
                            if match
                            else _one_line(content.splitlines()[0], 80)
                        )
                else:
                    state["ok"] = int(state.get("ok", 0)) + 1

    if pending_correction:
        corrections.append(pending_correction)

    recovered = [
        command
        for command, state in command_state.items()
        if state.get("failed") and int(state.get("ok", 0)) >= 1
    ]

    lines: list[str] = []
    if corrections:
        lines.append("CORRECTIONS:")
        lines.extend(f"- {item}" for item in corrections[:8])
    if recovered:
        lines.append("COMMANDS THAT FAILED THEN PASSED:")
        for command in recovered[:8]:
            state = command_state[command]
            error = state.get("error") or "unknown"
            lines.append(f"- {_one_line(command, 160)} (first error: {error})")
    if files_together:
        lines.append("FILES CHANGED TOGETHER:")
        lines.extend(f"- {item}" for item in files_together[:8])
    if commits:
        lines.append("COMMITS:")
        lines.extend(f"- {item}" for item in commits[:8])

    signals: set[str] = set()
    if corrections:
        signals.add("correction")
    if recovered:
        signals.add("command")
    if commits:
        signals.add("commit")
    text = redact("\n".join(lines))[:_MAX_STRUCTURED_CHARS]
    return text, frozenset(signals)


def compress_session(
    session: Any,
    *,
    diff_stat: str = "",
    max_tokens: int = MAX_TEXT_TOKENS,
    start: int = 0,
    end: int | None = None,
) -> SessionDigest:
    """Compress a ``ConversationSession`` without raw tool output or secrets.

    ``start`` skips messages a previous incremental pass already extracted;
    ``end`` bounds a queued hosted span.
    When the span still exceeds the budget, the oldest end is cut so the newest
    messages survive (plan D11).
    """

    messages = list(getattr(session, "messages", []))[max(0, int(start)) : end]
    user_parts: list[str] = []
    assistant_parts: list[str] = []
    for message in messages:
        role = getattr(message, "role", "")
        content = _strip_memory(getattr(message, "content", "") or "")
        if not content:
            continue
        if role == "user":
            user_parts.append(content[:2_000])
        elif role == "assistant" and not getattr(message, "tool_calls", None):
            assistant_parts.append(content[:1_200])

    structured, signals = structured_digest(messages)
    if diff_stat:
        assistant_parts.append(f"DIFF STAT:\n{redact(diff_stat)[:1_500]}")

    user_text = redact("\n".join(user_parts))
    assistant_text = redact("\n".join(assistant_parts))
    if _DECIDED.search(user_text) or _REMEMBER.search(user_text):
        signals = signals | {"decision"}
    text = "\n".join(
        part for part in (user_text, structured, assistant_text) if part
    )
    raw_chars = len(text)
    budget = max(1_000, max_tokens * 4)
    if len(text) > budget:
        # Cut from the oldest end, preferring a line boundary near the start.
        text = text[-budget:]
        newline = text.find("\n")
        if 0 < newline < 200:
            text = text[newline + 1 :]
    return SessionDigest(
        session_key=str(getattr(session, "key", "") or ""),
        project_path=getattr(session, "project_path", "") or "",
        user_text=user_text,
        assistant_text=assistant_text,
        text=text,
        tokens=max(1, (len(text) + 3) // 4),
        signals=signals,
        raw_chars=raw_chars,
    )


def _subject(content: str) -> str:
    words = [
        word.strip(".,;:!?()[]{}\"'`")
        for word in content.split()
        if len(word.strip(".,;:!?()[]{}\"'`")) > 2
    ]
    return (" ".join(words[:5]) or "extracted")[:160]


def _is_durable_statement(text: str) -> bool:
    """False when a heuristic match reads as an instruction for this turn.

    An explicit "remember that ..." is the user asking for the fact, so it
    skips this check; ``always``, ``never``, "we use", and "decided" are guesses
    that need to look like one short statement about the project.
    """

    if len(text) > MAX_STATEMENT_CONTENT:
        return False
    if ";" in text or "..." in text:
        return False
    if _SECOND_PERSON.search(text) or _TASK_SCAFFOLDING.search(text):
        return False
    return True


def _candidate(
    content: str,
    *,
    type: str,
    importance: int,
    source_paths: Iterable[str] = (),
    scope: str = "project",
    implicit: bool = False,
) -> Candidate | None:
    text = " ".join(content.split()).strip(" .,;:")
    if len(text) < 8:
        return None
    if implicit and not _is_durable_statement(text):
        return None
    if len(text) > MAX_CANDIDATE_CONTENT:
        text = text[: MAX_CANDIDATE_CONTENT - 3].rstrip() + "..."
    paths: list[str] = []
    for path in source_paths:
        try:
            normalized = repo_relative(path)
        except ValueError:
            continue
        if normalized not in paths:
            paths.append(normalized)
    return Candidate(
        type=type,
        scope=scope,
        subject=_subject(text),
        content=text,
        importance=importance,
        confidence=0.55,
        source_paths=paths[:5],
    )


def _rank_candidates(candidates: Iterable[Candidate]) -> list[Candidate]:
    """Highest importance first, then confidence (plan D12's ceiling order)."""

    return sorted(
        candidates,
        key=lambda candidate: (-candidate.importance, -candidate.confidence),
    )


def detect_candidates(
    user_text: str,
    *,
    source_paths: Iterable[str] = (),
    max_candidates: int = MAX_CANDIDATES,
) -> list[Candidate]:
    """Extract explicit durable statements from the user's own text."""

    found: list[Candidate] = []
    seen: set[str] = set()

    def add(candidate: Candidate | None) -> None:
        if candidate is None:
            return
        key = candidate.content.casefold()
        if key in seen:
            return
        seen.add(key)
        found.append(candidate)

    for match in _REMEMBER.finditer(user_text):
        add(
            _candidate(
                match.group("text"),
                type="fact",
                importance=3,
                source_paths=source_paths,
            )
        )
    for match in _ALWAYS.finditer(user_text):
        mode = match.group("mode").lower()
        add(
            _candidate(
                f"{mode} {match.group('text')}",
                type="convention",
                importance=4,
                source_paths=source_paths,
                implicit=True,
            )
        )
    for match in _WE_USE.finditer(user_text):
        add(
            _candidate(
                f"We use {match.group('text')}",
                type="convention",
                importance=3,
                source_paths=source_paths,
                implicit=True,
            )
        )
    for match in _DECIDED.finditer(user_text):
        add(
            _candidate(
                f"Decided to {match.group('text')}",
                type="decision",
                importance=4,
                source_paths=source_paths,
                implicit=True,
            )
        )
    return _rank_candidates(found)[:max_candidates]


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _candidate_items(raw: str) -> list[Any] | None:
    """The candidate list in a model reply, or None when the JSON is unusable.

    An empty list is a valid answer ("nothing durable here") and must not be
    retried or treated as a failed call, unlike malformed JSON.
    """

    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict):
        data = data.get("candidates")
    return data if isinstance(data, list) else None


def _parse_model_candidates(
    raw: str,
    *,
    digest_text: str | None = None,
    limit: int = MAX_CANDIDATES,
) -> list[Candidate]:
    data = _candidate_items(raw)
    if data is None:
        return []
    candidates: list[Candidate] = []
    normalized_digest = " ".join((digest_text or "").split())
    for item in data:
        if not isinstance(item, dict):
            continue
        content = redact(str(item.get("content") or "").strip())
        fact_type = str(item.get("type") or "fact").lower()
        scope = str(item.get("scope") or "project").lower()
        if len(content) < 8 or fact_type not in _TYPES or scope not in _SCOPES:
            continue
        evidence = " ".join(str(item.get("evidence") or "").split())[:300]
        # Plan D12: an invented fact is dropped unless its quote is in the
        # digest. Callers without a digest keep the old parse-only behavior.
        if digest_text is not None and (
            not evidence or evidence not in normalized_digest
        ):
            continue
        source_paths: list[str] = []
        for path in item.get("source_paths") or []:
            try:
                normalized = repo_relative(str(path))
            except ValueError:
                continue
            if normalized not in source_paths:
                source_paths.append(normalized)
        candidates.append(
            Candidate(
                type=fact_type,
                scope=scope,
                subject=redact(
                    str(item.get("subject") or _subject(content))[:160]
                ),
                predicate=(
                    redact(str(item.get("predicate")))
                    if item.get("predicate")
                    else None
                ),
                content=content[:MAX_CANDIDATE_CONTENT],
                rationale=(
                    redact(str(item.get("rationale")))[:600]
                    if item.get("rationale")
                    else None
                ),
                importance=max(1, min(5, _int(item.get("importance"), 3))),
                confidence=max(0.0, min(0.6, _float(item.get("confidence"), 0.5))),
                source_paths=source_paths[:5],
                evidence=evidence or None,
            )
        )
    return _rank_candidates(candidates)[: max(1, int(limit))]


async def extract_with_light_model(
    digest: SessionDigest,
    *,
    model: str,
    caller: Callable[[str, str], Awaitable[str]] | None = None,
    source_paths: Iterable[str] = (),
    max_candidates: int = MAX_CANDIDATES,
) -> list[Candidate] | None:
    """Ask a configured light model for candidates, validating the JSON twice.

    Returns an empty list for a valid "nothing durable" answer. Returns None
    when both calls fail or return unusable JSON, so the caller can fall back to
    the local path instead of treating a failed call as an empty result.
    """

    prompt = (
        "Extract every durable project fact from this coding session. Return JSON "
        '{"candidates": [...]}. Each candidate has:\n'
        "- type: decision (a choice and why), convention (how work is done here), "
        "gotcha (a trap that cost time), fact (a durable project truth), or "
        "preference (how the user wants things).\n"
        "- scope: global (across projects), project, or file.\n"
        "- subject, predicate, content (one self-contained sentence), rationale, "
        "importance (1-5), confidence (0-1), source_paths, and\n"
        "- evidence: an exact quote of at most 300 characters copied from "
        "SESSION that supports the candidate. A candidate without a verbatim "
        "quote is discarded.\n"
        "Priority: user corrections, then explicit decisions, then gotchas that "
        "cost time, then conventions.\n"
        "Examples:\n"
        '- User: "we use pnpm, not npm" -> {type: convention, content: "Use pnpm '
        'for dependency installs", evidence: "we use pnpm, not npm"}.\n'
        '- "tests failed until we added --forked" -> {type: gotcha, content: "The '
        'test suite needs --forked to isolate the native extension", evidence: '
        '"tests failed until we added --forked"}.\n'
        "Each candidate must stand alone, cover one fact, and use no pronouns. Do "
        "not restate what the code already shows or include transient state, "
        "secrets, or raw tool output. Return an empty list if nothing is durable.\n\n"
        f"SESSION:\n{digest.text}"
    )
    call = caller
    if call is None:
        call = _litellm_caller
    for _attempt in range(2):
        extra_reservation = 0.0
        if _attempt:
            # The caller reserved the first digest call; a retry is another
            # hosted call and needs its own reservation (plan 10.6.4).
            from unboundcode.memstore import budget

            try:
                extra_reservation = budget.reserve(
                    model, max(1, (len(prompt) + 3) // 4)
                )
            except budget.BudgetRefused as refusal:
                logger.info("light-model retry refused by budget: %s", refusal)
                return None
        try:
            try:
                raw = await call(model, prompt)
            except Exception as error:  # noqa: BLE001 - extraction never blocks a session
                logger.warning(
                    "light-model extraction call failed: %s",
                    type(error).__name__,
                )
                continue
        finally:
            if extra_reservation:
                from unboundcode.memstore import budget

                budget.release(extra_reservation)
        items = _candidate_items(raw)
        if items is None:
            # Malformed JSON is a failed answer; retry once, then let the
            # caller fall back to the local path.
            continue
        if not items:
            # A valid empty list means the model found nothing durable. It is
            # not a failure and must not spend a second hosted call.
            return []
        candidates = _parse_model_candidates(
            raw,
            digest_text=digest.text,
            limit=max_candidates,
        )
        if candidates:
            for candidate in candidates:
                if not candidate.source_paths:
                    candidate.source_paths = [
                        path for path in source_paths if path in candidate.content
                    ][:5]
            return candidates
        # A valid reply whose candidates all failed local validation is an
        # empty answer, not a failed call: retrying cannot make a quoted
        # passage appear in the digest, and the local fallback must not replace
        # an answer the model actually gave.
        return []
    return None


async def _litellm_caller(model: str, prompt: str) -> str:
    try:
        import litellm
    except ImportError:
        return ""
    response = await litellm.acompletion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    text = response.choices[0].message.content or ""
    usage = getattr(response, "usage", None)
    # Plan 10.6.4: reconcile the reservation with what the provider reported.
    from unboundcode.memstore import budget

    budget.reconcile(
        model,
        int(getattr(usage, "prompt_tokens", 0) or len(prompt) // 4),
        int(getattr(usage, "completion_tokens", 0) or len(text) // 4),
    )
    return text


def _neighbour_context(service: Any, candidate: Candidate) -> list[dict[str, Any]]:
    """The top three live neighbours of one candidate, pending ones included (M21).

    ``service.search`` hides pending facts, so a decision that used it could not
    see the pending row a reworded candidate repeats. Global neighbours are sent
    to the provider only when ``include_global`` is on (plan 7).
    """

    try:
        facts = service.decision_neighbours(candidate, k=3)
    except Exception:  # noqa: BLE001 - missing neighbours only weaken the decision
        return []
    config = getattr(service, "config", None)
    if not bool(getattr(config, "include_global", True)):
        facts = [fact for fact in facts if fact.scope != "global"]
    return [
        {
            "id": fact.id,
            "subject": fact.subject,
            "content": fact.content[:300],
            "status": fact.status,
        }
        for fact in facts[:3]
    ]


def _parse_decisions(text: str, items: list[dict[str, Any]]) -> dict[int, dict[str, Any]] | None:
    """Validate the model's decisions; any malformed item invalidates the whole answer."""

    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    raw = data.get("decisions") if isinstance(data, dict) else data
    if not isinstance(raw, list):
        return None
    neighbour_ids = {
        index: {int(neighbour["id"]) for neighbour in item["neighbours"]}
        for index, item in enumerate(items)
    }
    decisions: dict[int, dict[str, Any]] = {}
    for entry in raw:
        if not isinstance(entry, dict):
            return None
        try:
            index = int(entry.get("index"))
        except (TypeError, ValueError):
            return None
        if index not in neighbour_ids:
            return None
        action = str(entry.get("action") or "").upper()
        if action not in DECISION_ACTIONS:
            return None
        target_id: int | None = None
        if action in ("UPDATE", "SUPERSEDE", "NOOP"):
            raw_target = entry.get("target_id")
            if raw_target is None:
                # A NOOP with no target has nowhere to record its session
                # evidence, so keep the candidate as an ADD (M30, M10).
                if action == "NOOP":
                    action = "ADD"
                else:
                    return None
            else:
                try:
                    target_id = int(raw_target)
                except (TypeError, ValueError):
                    return None
                # A target must be a neighbour the model was shown, never a guessed id.
                if target_id not in neighbour_ids[index]:
                    return None
        confidence = _float(entry.get("confidence"), 0.0)
        decisions[index] = {
            "action": action,
            "target_id": target_id,
            "confidence": max(0.0, min(1.0, confidence)),
        }
    if len(decisions) != len(items):
        return None
    return decisions


@dataclass(slots=True)
class DecisionOutcome:
    """One extraction pass's decision-model result.

    ``decisions`` is keyed by index in ``candidates``. When triage ran,
    ``candidates`` is the filtered list and the decisions are remapped to it.
    """

    decisions: dict[int, dict[str, Any]] = field(default_factory=dict)
    # Plan 8: durable probabilities keyed by the pre-triage candidate index,
    # so the triage eval can calibrate the band it actually applied.
    durable: dict[int, float] = field(default_factory=dict)
    candidates: list[Candidate] | None = None
    dropped: int = 0
    calls: int = 0
    fallback: str | None = None
    latency_ms: float = 0.0


def _relation_questions(
    key: str,
    neighbours: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    from unboundcode.memstore.decision import ChoiceQ

    criteria = {
        relation: text.format(key=key)
        for relation, text in _RELATION_CRITERIA.items()
    }
    target_options = {
        local: f"`neighbours.{key}.{local}`" for local in neighbours
    }
    target_options["none"] = f"None of `neighbours.{key}`."
    return {
        f"{key}_relation": ChoiceQ(
            text=f"Which relation does `candidates.{key}` have to its neighbours?",
            options=criteria,
        ),
        f"{key}_target": ChoiceQ(
            text=f"Which neighbour does `candidates.{key}` refer to?",
            options=target_options,
        ),
    }


def _triage_questions(key: str) -> dict[str, Any]:
    from unboundcode.memstore.decision import ChoiceQ, NoulQ

    return {
        f"{key}_durable": NoulQ(
            text=(
                f"Is `candidates.{key}` a lasting project rule, decision, "
                "preference, or fact that would still be true in a later "
                "session, not a one-off instruction for the current task?"
            )
        ),
        f"{key}_type": ChoiceQ(
            text=f"Which type fits `candidates.{key}`?",
            options=_TYPE_CRITERIA,
        ),
        f"{key}_scope": ChoiceQ(
            text=f"Which scope fits `candidates.{key}`?",
            options=_SCOPE_CRITERIA,
        ),
    }


def _decision_request(
    service: Any,
    candidates: list[Candidate],
    *,
    triage: bool,
    decide: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[int, dict[str, int]]]:
    """Build the state, questions, and local-key to id map for one chunk."""

    state_candidates: dict[str, Any] = {}
    state_neighbours: dict[str, Any] = {}
    questions: dict[str, Any] = {}
    neighbour_ids: dict[int, dict[str, int]] = {}
    for index, candidate in enumerate(candidates):
        key = f"c{index + 1}"
        state_candidates[key] = {
            "subject": candidate.subject,
            "predicate": candidate.predicate,
            "content": candidate.content,
            "type": candidate.type,
        }
        local_map: dict[str, int] = {}
        neighbours: dict[str, Any] = {}
        # Triage-only passes do not ask about neighbours; skipping the lookup
        # keeps a local pass cheap and lets the eval run without a store.
        for position, neighbour in enumerate(
            _neighbour_context(service, candidate) if decide else [], 1
        ):
            local = f"n{position}"
            local_map[local] = int(neighbour["id"])
            neighbours[local] = {
                "subject": neighbour["subject"],
                "content": neighbour["content"],
                "status": neighbour["status"],
            }
        if neighbours:
            state_neighbours[key] = neighbours
        neighbour_ids[index] = local_map
        # A choice question needs 2 to 255 options, and a relation other than
        # "new" needs a neighbour. With none, the candidate is an ADD by default.
        if decide and neighbours:
            questions.update(_relation_questions(key, neighbours))
        if triage:
            questions.update(_triage_questions(key))
    state = {"candidates": state_candidates}
    if state_neighbours:
        state["neighbours"] = state_neighbours
    return state, questions, neighbour_ids


def _mapped_decision(
    relation: str,
    probability: float,
    target_id: int | None,
    *,
    act: float,
    review: float,
) -> dict[str, Any]:
    """Map one relation answer to the shape ``save_candidates`` takes (4.4)."""

    def add(extra: dict[str, Any] | None = None) -> dict[str, Any]:
        # A kept candidate must clear save_candidates' own floor even when the
        # answer is deliberately below the review band (M10: never drop it).
        decision: dict[str, Any] = {
            "action": "ADD",
            "target_id": None,
            "confidence": max(float(probability), MIN_DECISION_CONFIDENCE),
        }
        if extra:
            decision.update(extra)
        return decision

    if relation not in DECISION_RELATIONS:
        return add()
    if relation == "new" or target_id is None:
        # Without a target there is nothing to merge, refine, or replace.
        return add()
    if probability >= act:
        action = {"same": "NOOP", "refines": "UPDATE", "replaces": "SUPERSEDE"}[
            relation
        ]
        return {
            "action": action,
            "target_id": int(target_id),
            "confidence": float(probability),
        }
    if probability >= review:
        return add({"related_to": int(target_id)})
    return add()


def _decisions_from_answers(
    answers: dict[str, Any],
    items: list[Candidate],
    neighbour_ids: dict[int, dict[str, int]],
    *,
    act: float,
    review: float,
    triage: bool,
    decide: bool,
) -> tuple[
    list[Candidate],
    list[int],
    dict[int, dict[str, Any]],
    int,
    dict[int, float],
]:
    """Validate answers into candidates, their indices, decisions, and scores."""

    kept: list[Candidate] = []
    kept_positions: list[int] = []
    decisions: dict[int, dict[str, Any]] = {}
    durable_scores: dict[int, float] = {}
    dropped = 0
    for index, candidate in enumerate(items):
        key = f"c{index + 1}"
        updated = candidate
        if triage:
            durable = answers.get(f"{key}_durable")
            if durable is not None:
                durable_probability = float(durable.value)
                durable_scores[index] = durable_probability
                if durable_probability < review:
                    dropped += 1
                    # Plan 5: log the key and probability only, never the text.
                    logger.info(
                        "triage dropped candidate key=%s durable=%.3f",
                        key,
                        durable_probability,
                    )
                    continue
                type_answer = answers.get(f"{key}_type")
                scope_answer = answers.get(f"{key}_scope")
                if (
                    type_answer is not None
                    and type_answer.confidence >= act
                    and str(type_answer.value) in _TYPES
                ):
                    updated = replace(updated, type=str(type_answer.value))
                if (
                    scope_answer is not None
                    and scope_answer.confidence >= act
                    and str(scope_answer.value) in _SCOPES
                ):
                    updated = replace(updated, scope=str(scope_answer.value))
            # A missing durable answer is not a decision; keep the regex
            # candidate exactly as it was.
        kept_positions.append(index)
        kept.append(updated)
        if not decide:
            continue
        if updated.scope != candidate.scope:
            # Plan 4.3: the neighbour pool in this request was built for the
            # regex scope. A target from it may not be visible to the
            # corrected scope, so never act on it; the save gate still merges
            # an exact or near duplicate.
            logger.info(
                "decision skipped after triage changed scope key=%s", key
            )
            continue
        relation_answer = answers.get(f"{key}_relation")
        if relation_answer is None:
            continue
        relation = str(relation_answer.value)
        # A choice answer's value is the winning key, so its probability always
        # comes from the probability map (including the "new" option).
        p = float(
            relation_answer.probabilities.get(relation, relation_answer.confidence)
        )
        target_id: int | None = None
        target_probability = p
        target_answer = answers.get(f"{key}_target")
        local = str(target_answer.value) if target_answer is not None else "none"
        if local in neighbour_ids.get(index, {}):
            target_id = neighbour_ids[index][local]
            target_probability = float(
                target_answer.probabilities.get(local, target_answer.confidence)
            )
        confidence = (
            p
            if relation == "new" or target_id is None
            else p * target_probability
        )
        decisions[index] = _mapped_decision(
            relation,
            confidence,
            target_id,
            act=act,
            review=review,
        )
    return kept, kept_positions, decisions, dropped, durable_scores


def decide_with_decision_model(
    service: Any,
    candidates: list[Candidate],
    client: Any,
    *,
    act: float,
    review: float,
    timeout: float = 8.0,
    max_calls: int = 6,
    triage: bool = False,
    decide: bool = True,
) -> DecisionOutcome:
    """Ask the decision model about one extraction pass (plan 4.3 and 5).

    Returns an outcome even on failure: omitted indices keep the deterministic
    ADD path, and ``fallback`` records why. ``calls`` is bounded, so a pass can
    never exceed the configured spend ceiling.
    """

    outcome = DecisionOutcome()
    if not candidates or not (triage or decide):
        if triage:
            outcome.candidates = list(candidates)
        return outcome
    started = time.monotonic()
    kept: list[Candidate] = []
    kept_index: dict[int, int] = {}
    decisions: dict[int, dict[str, Any]] = {}
    durable: dict[int, float] = {}
    dropped = 0
    reason: str | None = None
    for offset in range(0, len(candidates), DECISION_MODEL_CHUNK):
        chunk = candidates[offset : offset + DECISION_MODEL_CHUNK]
        answers = None
        chunk_reason: str | None = None
        if outcome.calls < max_calls:
            state, questions, neighbour_ids = _decision_request(
                service, chunk, triage=triage, decide=decide
            )
            try:
                answers = client.decide(state, questions, timeout=timeout)
            except Exception as error:  # noqa: BLE001 - fall back, never lose a candidate
                chunk_reason = getattr(error, "reason", type(error).__name__)
            finally:
                outcome.calls += 1
        if answers is not None:
            (
                chunk_candidates,
                positions,
                chunk_decisions,
                chunk_dropped,
                chunk_durable,
            ) = _decisions_from_answers(
                answers,
                chunk,
                neighbour_ids,
                act=act,
                review=review,
                triage=triage,
                decide=decide,
            )
            for position, candidate in zip(positions, chunk_candidates):
                kept_index[offset + position] = len(kept)
                kept.append(candidate)
            for position, decision in chunk_decisions.items():
                decisions[offset + position] = decision
            for position, probability in chunk_durable.items():
                durable[offset + position] = probability
            dropped += chunk_dropped
            continue
        # Plan 4.3: retry once one candidate per call, then keep the
        # candidates as pending ADDs for the ones still unanswered. A single
        # retry that also fails keeps that candidate as the regex found it.
        # A chunk that recovers through these retries is not reported as a
        # fallback; only a candidate left without an answer is (plan 3.3).
        for local_index, candidate in enumerate(chunk):
            single_answers = None
            single_ids: dict[int, dict[str, int]] = {}
            if outcome.calls < max_calls:
                single_state, single_questions, single_ids = _decision_request(
                    service, [candidate], triage=triage, decide=decide
                )
                try:
                    single_answers = client.decide(
                        single_state, single_questions, timeout=timeout
                    )
                except Exception as error:  # noqa: BLE001 - try the next candidate
                    reason = getattr(error, "reason", type(error).__name__)
                finally:
                    outcome.calls += 1
            else:
                reason = (
                    reason
                    or chunk_reason
                    or "decision call limit reached"
                )
            if single_answers is None:
                reason = (
                    reason
                    or chunk_reason
                    or "decision call returned no answers"
                )
                kept_index[offset + local_index] = len(kept)
                kept.append(candidate)
                continue
            (
                kept_single,
                positions,
                mapped,
                dropped_single,
                single_durable,
            ) = _decisions_from_answers(
                single_answers,
                [candidate],
                {0: single_ids.get(0, {})},
                act=act,
                review=review,
                triage=triage,
                decide=decide,
            )
            for item in kept_single:
                kept_index[offset + local_index] = len(kept)
                kept.append(item)
            for decision in mapped.values():
                decisions[offset + local_index] = decision
            if 0 in single_durable:
                durable[offset + local_index] = single_durable[0]
            dropped += dropped_single
    outcome.fallback = reason
    outcome.latency_ms = (time.monotonic() - started) * 1000.0
    outcome.dropped = dropped
    outcome.durable = durable
    # Plan 7: the audit line carries ids, counts, bands, and timings only.
    logger.info(
        "decision pass model=%s candidates=%d calls=%d dropped=%d "
        "review=%.2f act=%.2f latency_ms=%.0f fallback=%s",
        getattr(client, "name", "unknown"),
        len(candidates),
        outcome.calls,
        dropped,
        review,
        act,
        outcome.latency_ms,
        reason or "none",
    )
    if triage:
        # Decisions were keyed by pre-triage index; rebuild them against the
        # filtered list the caller will actually save.
        outcome.candidates = kept
        outcome.decisions = {
            kept_index[old_index]: decision
            for old_index, decision in decisions.items()
            if old_index in kept_index
        }
    else:
        outcome.candidates = None
        outcome.decisions = decisions
    return outcome


async def decide_with_light_model(
    service: Any,
    candidates: list[Candidate],
    *,
    model: str,
    caller: Callable[[str, str], Awaitable[str]] | None = None,
) -> dict[int, dict[str, Any]] | None:
    """Ask the light model for ADD, UPDATE, SUPERSEDE, or NOOP per candidate (plan 6.3).

    One call decides every candidate against its locally found neighbours. An
    answer that is not valid twice returns None; the caller decides whether to
    keep the candidates as pending (M10).
    """

    if not candidates:
        return {}
    call = caller or _litellm_caller
    merged: dict[int, dict[str, Any]] = {}
    # Plan D12: chunk so a large pass never builds one oversized prompt.
    for offset in range(0, len(candidates), DECISION_CHUNK):
        chunk = candidates[offset : offset + DECISION_CHUNK]
        decisions = await _decide_chunk(service, chunk, model=model, call=call)
        if decisions is None:
            logger.info(
                "light-model decisions were not valid; returning no decisions"
            )
            return None
        for index, decision in decisions.items():
            merged[offset + index] = decision
    return merged


async def _decide_chunk(
    service: Any,
    candidates: list[Candidate],
    *,
    model: str,
    call: Callable[[str, str], Awaitable[str]],
) -> dict[int, dict[str, Any]] | None:
    """One decision call for at most ``DECISION_CHUNK`` candidates."""

    items = [
        {
            "index": index,
            "subject": candidate.subject,
            "predicate": candidate.predicate,
            "content": candidate.content,
            "neighbours": _neighbour_context(service, candidate),
        }
        for index, candidate in enumerate(candidates)
    ]
    prompt = (
        "Decide each memory candidate against its neighbours. Return JSON "
        '{"decisions": [...]} with exactly one item per index: {"index": int, '
        '"action": "ADD" | "UPDATE" | "SUPERSEDE" | "NOOP", "target_id": int or null, '
        '"confidence": number from 0 to 1}. Use UPDATE, SUPERSEDE, or NOOP with a '
        "target_id taken from that candidate's neighbours; a NOOP target receives the "
        "session evidence. Use NOOP when a neighbour already says the same thing.\n\n"
        f"CANDIDATES:\n{json.dumps(items, sort_keys=True)}"
    )
    # Plan 10.6.4: every hosted decision call (including a retry) needs its
    # own reservation; the extraction reservation covers only the digest call.
    from unboundcode.memstore import budget

    for _attempt in range(2):
        try:
            reservation = budget.reserve(
                model, max(1, (len(prompt) + 3) // 4)
            )
        except budget.BudgetRefused as refusal:
            logger.info("light-model decision call refused by budget: %s", refusal)
            return None
        try:
            try:
                raw = await call(model, prompt)
            except Exception as error:  # noqa: BLE001 - extraction never blocks a session
                logger.warning(
                    "light-model decision call failed: %s",
                    type(error).__name__,
                )
                continue
        finally:
            budget.release(reservation)
        decisions = _parse_decisions(raw, items)
        if decisions is not None:
            return decisions
    return None


def _link_review_band(
    service: Any,
    fact_id: int,
    target_id: int,
    decision: dict[str, Any],
) -> None:
    """Record a review-band related link without risking the saved candidate.

    The target came from the neighbour list built before the save, so it can
    disappear in between. A missing or retired target only drops the link; the
    candidate itself is already pending and must not fail the rest of the pass
    (plan R2).
    """

    if target_id == fact_id:
        return
    try:
        target = service.store.get(target_id)
    except (TypeError, ValueError):
        return
    if target is None or not target.is_live:
        logger.info("related link skipped: target is no longer live")
        return
    try:
        service.store.add_link(
            fact_id,
            target_id,
            "related_to",
            strength=max(0.0, min(1.0, float(decision.get("confidence") or 0.0))),
        )
    except Exception as error:  # noqa: BLE001 - the candidate is already saved
        logger.info("related link not recorded: %s", type(error).__name__)


def _propose_supersession(
    service: Any,
    new_id: int,
    decision: dict[str, Any],
    session_id: str | None,
) -> None:
    """Record a proposed replacement as a link; it takes effect at promotion.

    A target deleted between the decision call and the save is skipped: the
    candidate stays pending as a plain ADD rather than failing the pass (R2).
    """

    target = int(decision["target_id"])
    if target == new_id:
        return
    try:
        fact = service.store.get(target)
    except (TypeError, ValueError):
        return
    if fact is None or not fact.is_live:
        logger.info("supersession target is no longer live")
        return
    try:
        service.store.add_link(
            new_id, target, "supersedes", strength=float(decision["confidence"])
        )
        service.store.add_event(
            new_id,
            "proposed",
            actor="extractor",
            session_id=session_id,
            data={"action": decision["action"], "target_id": target},
        )
    except Exception as error:  # noqa: BLE001 - the candidate is already saved
        logger.info("supersession proposal not recorded: %s", type(error).__name__)


def _absorb_evidence(
    service: Any,
    decision: dict[str, Any],
    candidate: Candidate,
    session_id: str,
) -> bool:
    """Record a NOOP restatement as evidence on its target (M30).

    Promotion counts distinct session ids in a fact's events, so a candidate
    restated in another session must leave one even though nothing is saved.
    Returns False when the target is gone or cannot take the event, so the
    caller can save the candidate instead of losing it (R2).
    """

    target = decision.get("target_id")
    if target is None:
        return False
    try:
        fact = service.store.get(int(target))
    except (TypeError, ValueError):
        return False
    if fact is None or not fact.is_live:
        return False
    try:
        service.store.add_event(
            fact.id,
            "merged",
            actor="extractor",
            session_id=session_id,
            data={
                "absorbed": candidate.content,
                "similarity": round(float(decision.get("confidence") or 0.0), 4),
                "decision": "NOOP",
            },
        )
    except Exception as error:  # noqa: BLE001 - never lose the candidate
        logger.info("NOOP evidence not recorded: %s", type(error).__name__)
        return False
    return True


def _storable_scope(candidate: Candidate) -> tuple[str, str | None, list[str]]:
    """The scope, file path, and sources the write gate accepts for a candidate.

    The store refuses a file fact without a file path, and a global fact with
    source rows. A candidate can reach either scope through triage or a model, so
    a file candidate takes its first source as the file, and a global candidate
    drops its sources (global facts never store them). A file candidate with no
    source is kept at project scope rather than dropped (plan 5).
    """

    sources = list(candidate.source_paths)
    if candidate.scope == "global":
        return "global", None, []
    if candidate.scope == "file":
        if sources:
            return "file", sources[0], sources
        return "project", None, sources
    return candidate.scope, None, sources


def save_candidates(
    service: Any,
    candidates: Iterable[Candidate],
    *,
    session_id: str,
    decisions: dict[int, dict[str, Any]] | None = None,
) -> list[int]:
    """Save extractor output as local pending facts through the write gate.

    Without decisions every candidate is an ADD; that is the local pass and also
    the path for hosted candidates whose decision call failed (M10). With
    decisions, ADD saves a pending row, and UPDATE or SUPERSEDE also records a
    proposed replacement link when the candidate's row is pending, either new or
    merged into another pending row (M24). A merge into an active fact records the
    decision as an event only. A NOOP with a target keeps its session as evidence
    there (M30); one without a target is saved as an ADD. A decision below the
    confidence floor is no decision: the candidate is saved as an ADD, and the
    write gate's duplicate check still merges a real restatement (M10, M30).
    """

    saved: list[int] = []
    add_decision: dict[str, Any] = {"action": "ADD", "target_id": None, "confidence": 1.0}
    for index, candidate in enumerate(candidates):
        decision = (decisions or {}).get(index, add_decision)
        if decision["confidence"] < MIN_DECISION_CONFIDENCE:
            decision = add_decision
        if decision["action"] == "NOOP" and decision["target_id"] is not None:
            if _absorb_evidence(service, decision, candidate, session_id):
                continue
            # The target vanished or could not take the event. Save the
            # candidate as a plain ADD rather than dropping it (R2, M10).
            decision = add_decision
        # A NOOP without a target cannot carry evidence; save it as an ADD
        # instead of dropping it (M30, M10).
        scope, file_path, sources = _storable_scope(candidate)
        try:
            result = service.save(
                candidate.content,
                type=candidate.type,
                scope=scope,
                file_path=file_path,
                subject=candidate.subject,
                predicate=candidate.predicate,
                rationale=candidate.rationale,
                importance=candidate.importance,
                confidence=candidate.confidence,
                sources=sources,
                created_by="extractor",
                storage="user",
                status="pending",
                session_id=session_id,
            )
        except StoreError as error:
            # A validation reject is one bad candidate; a database or disk
            # failure is not. Let the latter propagate so the caller does not
            # advance the extraction cursor past facts it never saved.
            logger.info(
                "extractor candidate rejected (%s): %s",
                error.code,
                str(error)[:200],
            )
            continue
        if result.created and result.fact.created_by != "extractor":
            # The pending row is local; fixing provenance here keeps the
            # extractor's audit actor and the row's durable field consistent.
            # A merged duplicate keeps its original creator.
            service.store.update(result.fact.id, created_by="extractor")
        related_to = decision.get("related_to")
        if related_to is not None and result.created:
            # Plan 4.4: the review band keeps the candidate pending and
            # records the link instead of acting on the neighbour.
            _link_review_band(service, result.fact.id, int(related_to), decision)
        if decision["target_id"] is not None:
            if result.fact.status == "pending":
                # Promotion and confirmation read links from a pending row. A merge
                # into another pending row proposes there, so the replacement applies
                # when that row is approved (M24).
                _propose_supersession(service, result.fact.id, decision, session_id)
            else:
                # Plan M24: a link on an active fact would show a replacement that
                # never happens. Keep the decision as an event only.
                service.store.add_event(
                    result.fact.id,
                    "proposed",
                    actor="extractor",
                    session_id=session_id,
                    data={
                        "action": decision["action"],
                        "target_id": int(decision["target_id"]),
                        "applied": False,
                    },
                )
        saved.append(result.fact.id)
    return saved


def promote_pending(service: Any, *, min_sessions: int = 2, limit: int = 20) -> list[int]:
    """Mark pending facts as promotable after two independent sessions.

    The worker deliberately does not make a project fact active: in repo mode
    the interactive session writes the tracked file in its next checkpoint
    batch. This returns the ids whose evidence is sufficient.
    """

    rows = service.store.fetchall(
        """
        SELECT m.id, m.uid, COUNT(DISTINCT e.session_id) AS sessions
        FROM memory m
        JOIN memory_event e ON e.memory_id = m.id
        WHERE m.status = 'pending' AND e.session_id IS NOT NULL
        GROUP BY m.id
        HAVING sessions >= ?
        ORDER BY m.updated_at
        LIMIT ?
        """,
        (max(2, min_sessions), max(1, limit)),
    )
    promotable: list[int] = []
    for row in rows:
        fact = service.store.get(int(row["id"]))
        if fact is None or not service.store.sources(fact.id):
            continue
        promotable.append(fact.id)
    return promotable

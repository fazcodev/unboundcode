"""Failure-triggered memory hints appended to tool results.

Turn-boundary injection (`MemoryContextBuilder.build`) ranks facts by the
user's message, so a tool that fails *mid-turn* cannot benefit from a
relevant gotcha memory: injection already happened and the error did not
exist yet. This module closes that gap at zero cost on healthy turns:

- `match_signature(text)` maps a literal error substring to a memory search
  query. Pure substring matching — no model, no I/O.
- `FailureHintInjector.hint_for(error_text)` runs that search, skips facts
  the model has already seen this session (the builder's `shown` version
  map), marks the delivered fact as shown, and renders a one-line hint.

The executor appends the hint to the failing tool result's output (tail of
context, so provider prefix caching is preserved) and records
`metadata["memory_hint"]`. Hints never block or alter a tool result: every
failure path returns `None`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from unboundcode.memstore.context import _one_line, fact_version

# Ordered: first match wins. Substrings are matched case-insensitively
# against the capped error text. Keep them literal and specific — a false
# positive costs tokens and trust.
ERROR_SIGNATURES: tuple[tuple[str, str], ...] = (
    ("checkout is busy", "checkout lock busy stuck pid kill holder"),
    ("worktree_busy", "checkout lock busy stuck pid kill holder"),
    (
        "file_changed_since_read",
        "file changed since read stale edit re-read concurrent agent",
    ),
    ("maximum iterations reached", "iteration budget max_iterations unlimited"),
    ("summarizer failed", "compaction summarizer RULES section"),
    ("per-turn output budget", "tool output limits max_turn_output_bytes"),
)


@dataclass(frozen=True, slots=True)
class ErrorSignature:
    """One matched error signature and its memory search query."""

    needle: str
    query: str


def match_signature(text: str | None) -> ErrorSignature | None:
    """Return the first signature whose needle appears in ``text``."""

    if not text:
        return None
    lowered = text.lower()
    for needle, query in ERROR_SIGNATURES:
        if needle in lowered:
            return ErrorSignature(needle=needle, query=query)
    return None


class FailureHintInjector:
    """Resolve an error text to a one-line memory hint, deduplicated.

    ``shown`` is the `MemoryContextBuilder`'s version map
    (`fact.id -> fact_version`), shared by reference: a fact delivered as a
    hint is marked shown so the next turn-boundary injection does not repeat
    it, and a fact already shown is never re-delivered as a hint.
    """

    def __init__(
        self,
        service: Any,
        shown: dict[int, str],
        *,
        search: Callable[..., Any] | None = None,
    ) -> None:
        self.service = service
        self.shown = shown
        self._search = search or service.search
        # Signatures already resolved this session: one hint per signature,
        # even if the search returned nothing (no point re-searching).
        self._resolved: set[str] = set()
        # Telemetry (plan future item 3): per-needle matched/delivered counts
        # so dead signatures (matched, never delivered) can be pruned.
        self._matched: dict[str, int] = {}
        self._delivered: dict[str, int] = {}

    def stats(self) -> dict[str, dict[str, int]]:
        """Per-signature ``{"matched": n, "delivered": n}`` counters."""

        return {
            needle: {
                "matched": self._matched.get(needle, 0),
                "delivered": self._delivered.get(needle, 0),
            }
            for needle in {**self._matched, **self._delivered}
        }

    def hint_for(self, error_text: str | None) -> tuple[str, int] | None:
        """Return ``(hint_text, fact_id)`` for an error, or ``None``.

        Never raises: a hint is an optimisation, not a requirement.
        """

        try:
            return self._hint_for(error_text)
        except Exception:  # noqa: BLE001 - hints never block a tool result
            return None

    def _hint_for(self, error_text: str | None) -> tuple[str, int] | None:
        signature = match_signature(error_text)
        if signature is None:
            return None
        self._matched[signature.needle] = (
            self._matched.get(signature.needle, 0) + 1
        )
        if signature.needle in self._resolved:
            return None
        self._resolved.add(signature.needle)

        hits = self._search(signature.query, limit=3)
        for hit in hits or []:
            fact = hit.fact
            version = fact_version(fact)
            if self.shown.get(fact.id) == version:
                continue
            self.shown[fact.id] = version
            self._delivered[signature.needle] = (
                self._delivered.get(signature.needle, 0) + 1
            )
            summary = _one_line(fact.content, 200)
            hint = (
                f"[Memory hint #{fact.id}] {summary} "
                f"(memory_get {fact.id} for full text)"
            )
            return hint, fact.id
        return None

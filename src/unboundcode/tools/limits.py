"""Hard caps for the tool runtime.

The runtime enforces these, and the executor re-caps every result and
additionally enforces the per-turn total.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Defaults and the hard maxima a caller may raise them to.
READ_BYTES = 256 * 1024
READ_BYTES_MAX = 1024 * 1024
READ_LINES = 2_000
READ_LINES_MAX = 10_000
GREP_MATCHES = 200
GREP_MATCHES_MAX = 1_000
GREP_FILES = 20_000
GREP_FILES_MAX = 50_000
GREP_TIME_SECONDS = 10
GLOB_RESULTS = 300
GLOB_RESULTS_MAX = 2_000
LIST_ENTRIES = 400
LIST_ENTRIES_MAX = 2_000
BATCH_CALLS = 16
BATCH_CALLS_MAX = 32
BATCH_BYTES = 128 * 1024
BATCH_LINES = 2_000

SHELL_STDOUT = 64 * 1024
SHELL_STDOUT_MAX = 256 * 1024
SHELL_STDERR = 16 * 1024
SHELL_STDERR_MAX = 64 * 1024
SHELL_COMBINED = 128 * 1024
SHELL_COMBINED_MAX = 512 * 1024
SHELL_TIMEOUT = 60
SHELL_TIMEOUT_MAX = 600
SHELL_LOG = 10 * 1024 * 1024
SHELL_LOG_MAX = 50 * 1024 * 1024

ERROR_BYTES = 16 * 1024
ERROR_BYTES_MAX = 64 * 1024
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_RESULT_BYTES = 512 * 1024
MAX_TURN_OUTPUT_BYTES = 5 * 1024 * 1024
MAX_TURN_OUTPUT_BYTES_HARD = 10 * 1024 * 1024
# Absolute safety ceiling for the configurable hard maximum. The user may
# raise the per-turn hard limit (``tools.max_turn_output_bytes_hard``) up to
# this, but never beyond: a typo must not let one turn flood the context
# window with megabytes of tool output.
MAX_TURN_OUTPUT_BYTES_CEILING = 64 * 1024 * 1024
DIFF_BYTES = 64 * 1024


def resolve_limits(
    max_result_bytes: int,
    max_turn_output_bytes: int,
    max_turn_output_bytes_hard: int,
) -> tuple[int, int, int]:
    """Clamp configured output limits into a consistent (result, turn, hard).

    Invariants: every value is at least 1; ``result <= turn <= hard``;
    ``hard`` never exceeds the absolute ceiling. A misconfigured file
    (e.g. hard below turn) resolves deterministically instead of raising,
    because a broken config must not brick the tool runtime at startup.
    """
    hard = max(1, min(int(max_turn_output_bytes_hard), MAX_TURN_OUTPUT_BYTES_CEILING))
    turn = max(1, min(int(max_turn_output_bytes), hard))
    result = max(1, min(int(max_result_bytes), turn))
    return result, turn, hard


def truncate_bytes(text: str, max_bytes: int) -> tuple[str, int]:
    """Cut ``text`` on a UTF-8 code-point boundary.

    Returns the cut text (with a marker) and the number of dropped bytes. The
    marker is included in ``max_bytes``, so the result never exceeds the cap.
    """
    if max_bytes <= 0:
        return "", len(text.encode("utf-8"))
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text, 0

    cut = max_bytes
    while cut > 0:
        try:
            raw[:cut].decode("utf-8")
            break
        except UnicodeDecodeError:
            cut -= 1

    def _marker(dropped: int, budget: int) -> str:
        # Every output-producing tool pages (offset/cursor/start_line), so
        # the marker tells the model how to continue instead of inviting a
        # repeat call that returns this same prefix. Degrade gracefully at
        # tiny caps so the word "truncated" always survives when it fits.
        full = (
            f"… [truncated {dropped} bytes; call again with the tool's "
            "offset/cursor/start_line to continue]"
        )
        if len(full.encode("utf-8")) <= budget:
            return full
        compact = f"… [truncated {dropped} bytes; page with offset]"
        if len(compact.encode("utf-8")) <= budget:
            return compact
        short = f"… [truncated {dropped} bytes]"
        if len(short.encode("utf-8")) <= budget:
            return short
        return "…" if len("…".encode("utf-8")) <= budget else ""

    while cut > 0:
        dropped = len(raw) - cut
        marker = _marker(dropped, max_bytes)
        if marker in ("", "…"):
            # Budget too tiny for even the short marker: preserve the
            # historical contract (marker only, everything dropped).
            break
        prefix = raw[:cut].decode("utf-8")
        if len((prefix + marker).encode("utf-8")) <= max_bytes:
            return prefix + marker, dropped
        overflow = max(1, len((prefix + marker).encode("utf-8")) - max_bytes)
        cut -= overflow
        while cut > 0:
            try:
                raw[:cut].decode("utf-8")
                break
            except UnicodeDecodeError:
                cut -= 1

    dropped = len(raw)
    marker = _marker(dropped, max_bytes)
    return marker, dropped


def cap_error(message: str, max_bytes: int = ERROR_BYTES) -> str:
    """Cap an error message, preserving the ERROR_BYTES contract."""
    if len(message.encode("utf-8")) <= max_bytes:
        return message
    return truncate_bytes(message, max_bytes)[0]


def cap_text(text: str, max_bytes: int = MAX_RESULT_BYTES) -> tuple[str, bool]:
    """Cap a tool result. Returns (text, truncated)."""
    if len(text.encode("utf-8")) <= max_bytes:
        return text, False
    cut, _ = truncate_bytes(text, max_bytes)
    return cut, True


@dataclass
class TurnBudget:
    """Per-turn total across every tool result in one user turn."""

    limit: int = MAX_TURN_OUTPUT_BYTES
    hard_max: int = MAX_TURN_OUTPUT_BYTES_HARD
    used: int = 0
    truncated_results: int = 0
    touched_paths: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # The configured value is a default; it may lower the cap but never
        # exceed the hard maximum (itself clamped to the absolute ceiling).
        self.hard_max = max(
            1, min(int(self.hard_max), MAX_TURN_OUTPUT_BYTES_CEILING)
        )
        self.limit = max(1, min(int(self.limit), self.hard_max))

    def reset(self) -> None:
        self.used = 0
        self.truncated_results = 0
        self.touched_paths = []

    def consume(self, output: str, touched_paths: list[str] | None = None) -> tuple[str, bool]:
        """Account for one result. Returns (possibly stubbed output, budget_hit)."""
        if touched_paths:
            for path in touched_paths:
                if path not in self.touched_paths:
                    self.touched_paths.append(path)

        remaining = max(0, self.limit - self.used)
        size = len(output.encode("utf-8"))

        if size <= remaining:
            self.used += size
            return output, False

        self.used = self.limit
        self.truncated_results += 1
        if remaining <= 0:
            return self._stub(), True

        cut, _ = truncate_bytes(output, remaining)
        return f"{cut}\n\n{self._stub()}", True

    def _stub(self) -> str:
        paths = ", ".join(self.touched_paths[:8])
        suffix = f" (touched: {paths})" if paths else ""
        return (
            f"[tool output omitted: per-turn output budget of {self.limit} bytes "
            f"reached{suffix}; narrow the request or page with "
            "offset/cursor/start_line in a later turn]"
        )

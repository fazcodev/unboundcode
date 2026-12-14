"""Small, dependency-free helpers used across the memory engine."""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path

_WHITESPACE = re.compile(r"\s+")
_TRAILING_PUNCTUATION = re.compile(r"[.,;:!?]+$")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-/]*")


def utcnow_iso() -> str:
    """Return the fixed-width timestamp format used by every queue column.

    Mixing SQLite's ``datetime('now')`` (a space separator) with
    ``strftime(...'Z')`` breaks lexical comparison because ``'T'`` sorts after
    a space. All engine timestamps use this function or the matching SQL
    default.
    """

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def age_days(value: str | None) -> float:
    parsed = parse_utc(value)
    if parsed is None:
        return 0.0
    delta = datetime.now(timezone.utc) - parsed
    return max(0.0, delta.total_seconds() / 86_400)


def subject_terms(text: str | None) -> list[str]:
    """Distinct word tokens of a subject, split the way the FTS index splits them.

    The index keeps ``_`` inside a token (``tokenchars '_'``), so ``my_var`` is
    one token. Splitting on it would ask the index for ``my`` and ``var`` and
    miss the fact. Every token returned is required by an exact-key match.
    """

    terms: list[str] = []
    for match in re.finditer(r"\w+", text or ""):
        term = match.group(0)
        if term not in terms:
            terms.append(term)
    return terms


def normalize_key(value: str | None) -> str:
    """Casefold and collapse whitespace for subject and predicate."""

    if not value:
        return ""
    return _WHITESPACE.sub(" ", value).strip().casefold()


def normalize_text(value: str) -> str:
    """Collapse whitespace and strip trailing punctuation, preserving case.

    Case is preserved because ``useState`` and ``usestate`` are different
    identifiers.
    """

    collapsed = _WHITESPACE.sub(" ", value or "").strip()
    return _TRAILING_PUNCTUATION.sub("", collapsed).strip()


def normalize_path(value: str | Path) -> str:
    """Resolve a path and return forward slashes without a trailing separator."""

    path = Path(value).expanduser()
    try:
        path = path.resolve()
    except OSError:
        path = Path(os.path.abspath(str(path)))
    return str(path).replace("\\", "/")


def path_key(value: str | Path) -> str:
    """Comparison key for a path; on Windows this is case-insensitive."""

    return os.path.normcase(normalize_path(value))


def is_relative_repo_path(value: str) -> bool:
    """Return whether *value* is a safe repository-relative POSIX path."""

    if not value or value.startswith("/") or value.startswith("\\"):
        return False
    if re.match(r"^[A-Za-z]:", value):
        return False
    parts = value.replace("\\", "/").split("/")
    return all(part not in ("", ".", "..") for part in parts)


def repo_relative(value: str) -> str:
    """Normalize a repo-relative path for storage, rejecting escapes."""

    normalized = value.replace("\\", "/").strip()
    if not is_relative_repo_path(normalized):
        raise ValueError(f"not a repository-relative path: {value!r}")
    return normalized


def content_hash(
    *,
    scope: str,
    project_path: str | None,
    file_path: str | None,
    type: str,
    subject: str,
    predicate: str | None,
    content: str,
) -> str:
    """Hash the identity fields exactly as section 5.1 defines them."""

    raw = "\x1f".join(
        [
            scope,
            project_path or "",
            file_path or "",
            type,
            normalize_key(subject),
            normalize_key(predicate or ""),
            normalize_text(content),
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def version_hash(payload: dict[str, object]) -> str:
    """Hash a canonical durable-fields payload.

    Repo files use this so a local-state change (use count, needs_review,
    embedding) never creates a new version row.
    """

    import json

    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_hash(path: str | Path, *, algorithm: str = "blake2b") -> str | None:
    """Hash a file in chunks, returning ``None`` when it cannot be read."""

    digest = hashlib.blake2b() if algorithm == "blake2b" else hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def identifier_terms(text: str) -> list[str]:
    """Split identifiers and path parts into lowercase search terms.

    ``memory_search`` must stay one FTS token under ``unicode61 tokenchars
    '_'``; adding ``memory`` and ``search`` here is what makes the query
    ``memory`` find it.
    """

    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        cleaned = term.strip("_-./").lower()
        if len(cleaned) < 2 or cleaned in seen:
            return
        seen.add(cleaned)
        terms.append(cleaned)

    for match in _IDENTIFIER.finditer(text or ""):
        token = match.group(0)
        add(token)
        add(token.replace("/", " ").replace(".", " ").replace("-", " "))
        for part in re.split(r"[_./\-]+", token):
            add(part)
            add(_CAMEL_BOUNDARY.sub(" ", part).lower())

    return terms


def search_terms_for(
    content: str,
    subject: str = "",
    predicate: str | None = None,
    extra: list[str] | None = None,
) -> str:
    """Build the ``search_terms`` column: identifier splits plus caller terms."""

    terms: list[str] = []
    for value in (subject, predicate or ""):
        terms.extend(identifier_terms(value))
    terms.extend(identifier_terms(content))
    for value in extra or []:
        terms.extend(identifier_terms(value))
    unique = sorted({term for term in terms if len(term) >= 2})
    return " ".join(unique)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))

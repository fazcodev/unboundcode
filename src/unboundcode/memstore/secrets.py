"""Local secret detection for the memory write gate.

The patterns are intentionally conservative: a false positive costs one save,
while a false negative commits a credential to a repository. The scan runs
before every write and before any hosted extraction call.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_key", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("anthropic_key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("gitlab_token", re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack_token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("stripe_key", re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    (
        "private_key",
        re.compile(
            r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
            r"[\s\S]*?"
            r"(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|$)"
        ),
    ),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    (
        "url_userinfo",
        re.compile(
            r"\b[A-Za-z][A-Za-z0-9+.\-]*://[^/\s:@]+:[^/\s@]+@[^\s'\"<>]+"
        ),
    ),
    (
        "bearer_token",
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}"),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|token|password|passwd|client[_-]?secret|"
            r"access[_-]?key|auth[_-]?token)\b\s*[:=]\s*[\"']?[^\s\"'`,;]{4,}"
        ),
    ),
)

# H6 step 2: only high-confidence vendor formats are hidden from model
# context. Normal code and .env formatting stay readable.
_HIGH_CONFIDENCE_KINDS = frozenset(
    {
        "openai_key",
        "anthropic_key",
        "github_token",
        "github_pat",
        "gitlab_token",
        "aws_access_key",
        "google_api_key",
        "slack_token",
        "stripe_key",
        "private_key",
    }
)

_ALLOWED_HINTS = (
    "example",
    "placeholder",
    "replace-me",
    "your-api-key",
    "xxxx",
    "dummy",
)


@dataclass(frozen=True, slots=True)
class SecretFinding:
    kind: str
    match: str

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "match": self.match}


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = {char: value.count(char) for char in set(value)}
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def scan(text: str) -> list[SecretFinding]:
    """Return secret findings; an empty list means the text is safe to store."""

    findings: list[SecretFinding] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text or ""):
            candidate = match.group(0)
            # The allowlist judges the matched value only. Checking the whole
            # text let one word such as "example" anywhere disable detection.
            if any(hint in candidate.lower() for hint in _ALLOWED_HINTS):
                continue
            findings.append(SecretFinding(kind=kind, match=candidate[:24] + "..."))
    for token in re.findall(r"[A-Za-z0-9_\-+/=]{32,}", text or ""):
        entropy = _entropy(token)
        if entropy >= 4.2 and not token.isalpha():
            findings.append(
                SecretFinding(kind="high_entropy", match=token[:12] + "...")
            )
    return findings


def contains_secret(text: str) -> bool:
    return bool(scan(text))


def redact(text: str) -> str:
    """Replace detected secrets with a stable marker."""

    redacted = text or ""
    for _, pattern in _PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    for token in re.findall(r"[A-Za-z0-9_\-+/=]{32,}", redacted):
        if _entropy(token) >= 4.2 and not token.isalpha():
            redacted = redacted.replace(token, "[REDACTED]")
    return redacted


def redact_high_confidence(text: str) -> str:
    """Redact only vendor-key formats (safe for code the model edits)."""

    redacted = text or ""
    for kind, pattern in _PATTERNS:
        if kind in _HIGH_CONFIDENCE_KINDS:
            redacted = pattern.sub("[REDACTED]", redacted)
    return redacted

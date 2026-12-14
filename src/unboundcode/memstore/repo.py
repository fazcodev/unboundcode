"""Repo-owned memory files: format, canonical render, and atomic write.

Project facts live in ``<repo>/.unboundcode/memory/facts/<uid>.md`` and are the
durable source of truth; the SQLite index is rebuilt from them. This module
owns only the file format, so a save and a sync parse the same bytes.

The file is Markdown with YAML front matter (architecture plan section 5.5).
Durable state only is written here: usage counters, blob hashes, embeddings,
``pending`` and ``needs_review`` stay in the local index. A ``file`` key is
written for ``scope: file`` because the index requires ``file_path`` and the
plan's example omits it; when reading a hand-written file without the key, the
single source path is used.
"""

from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from unboundcode.memstore.models import (
    Fact,
    FactScope,
    FactStatus,
    FactType,
    MemoryError,
)
from unboundcode.memstore.util import (
    is_relative_repo_path,
    normalize_text,
    utcnow_iso,
    version_hash,
)

FRONT_MATTER = "---"
RATIONALE_HEADING = "## Rationale"
CONFIG_FILE = "config.toml"
FACTS_DIR = "facts"
DEFAULT_MEMORY_DIR = ".unboundcode/memory"
DEFAULT_MAX_FILE_BYTES = 8_192
TMP_SUFFIX = ".tmp"

DURABLE_STATUSES = frozenset(
    {
        FactStatus.ACTIVE.value,
        FactStatus.SUPERSEDED.value,
        FactStatus.ARCHIVED.value,
    }
)
LINK_RELS = frozenset(
    {"supersedes", "related_to", "depends_on", "caused_by", "derived_from"}
)

_UID_FILE = re.compile(r"^(?P<uid>[A-Za-z0-9._-]+)\.md$")


class RepoFormatError(MemoryError):
    """A fact file is not valid; the index must not guess at it."""

    def __init__(self, message: str, *, path: str = ""):
        super().__init__("REPO_FORMAT", message)
        self.path = path


@dataclass(slots=True)
class RepoConfig:
    """The tracked, intentionally small repository memory configuration."""

    format: int = 1
    require_sources: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RepoConfig":
        version = int(data.get("format", 1))
        if version != 1:
            raise RepoFormatError(f"unsupported repo memory format: {version}")
        return cls(
            format=version,
            require_sources=bool(data.get("require_sources", True)),
        )

    def render(self) -> str:
        return (
            f"format = {self.format}\n"
            f"require_sources = {str(self.require_sources).lower()}\n"
        )


@dataclass(slots=True)
class RepoFact:
    """The durable fields of one fact, as stored in a Markdown file."""

    uid: str
    type: str
    scope: str
    subject: str
    content: str
    status: str = FactStatus.ACTIVE.value
    importance: int = 3
    confidence: float = 0.8
    predicate: str | None = None
    rationale: str | None = None
    file_path: str | None = None
    tags: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    links: list[dict[str, str]] = field(default_factory=list)
    created_by: str = "agent"
    created_at: str = ""
    updated_at: str = ""
    valid_from: str = ""
    valid_to: str | None = None

    def version_payload(self) -> dict[str, Any]:
        """Canonical durable fields; local index state is excluded."""

        return {
            "uid": self.uid,
            "type": self.type,
            "scope": self.scope,
            "subject": normalize_text(self.subject),
            "predicate": normalize_text(self.predicate or "") or None,
            "content": normalize_text(self.content),
            "rationale": normalize_text(self.rationale or "") or None,
            "file": self.file_path,
            "status": self.status,
            "importance": int(self.importance),
            "confidence": round(float(self.confidence), 6),
            "tags": sorted({str(tag).strip().lower() for tag in self.tags if str(tag).strip()}),
            "sources": sorted({str(source).replace("\\", "/") for source in self.sources}),
            "links": sorted(
                (
                    {"rel": str(link.get("rel", "")), "uid": str(link.get("uid", ""))}
                    for link in self.links
                ),
                key=lambda item: (item["rel"], item["uid"]),
            ),
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
        }

    @property
    def version_hash(self) -> str:
        return version_hash(self.version_payload())

    @classmethod
    def from_fact(
        cls,
        fact: Fact,
        *,
        sources: list[str] | None = None,
        links: list[dict[str, str]] | None = None,
    ) -> "RepoFact":
        return cls(
            uid=fact.uid,
            type=fact.type,
            scope=fact.scope,
            subject=fact.subject,
            content=fact.content,
            status=fact.status,
            importance=fact.importance,
            confidence=fact.confidence,
            predicate=fact.predicate,
            rationale=fact.rationale,
            file_path=fact.file_path,
            tags=list(fact.tags),
            sources=list(sources or []),
            links=list(links or []),
            created_by=fact.created_by,
            created_at=fact.created_at,
            updated_at=fact.updated_at,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
        )

    def with_changes(self, **changes: Any) -> "RepoFact":
        return replace(self, **changes)


def _timestamp(value: Any, *, default: str) -> str:
    """Return the engine's fixed-width UTC text for a YAML timestamp."""

    if value is None or value == "":
        return default
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        moment = moment.astimezone(timezone.utc)
        return moment.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return str(value)


def _string_list(value: Any, *, field_name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise RepoFormatError(f"{field_name} must be a list")
    return [str(item) for item in value]


def _safe_source(value: str) -> str:
    candidate = str(value).replace("\\", "/").strip()
    if not is_relative_repo_path(candidate):
        raise RepoFormatError(f"source must be repository-relative: {value!r}")
    return candidate


def _safe_file_path(value: str) -> str:
    return _safe_source(value)


def _validate_durable(fact: RepoFact) -> None:
    try:
        FactType(fact.type)
    except ValueError as error:
        raise RepoFormatError(f"unknown fact type: {fact.type!r}") from error
    try:
        FactScope(fact.scope)
    except ValueError as error:
        raise RepoFormatError(f"unknown scope: {fact.scope!r}") from error
    if fact.scope == FactScope.GLOBAL.value:
        raise RepoFormatError("a repo fact cannot have global scope")
    if fact.scope == FactScope.FILE.value and not fact.file_path:
        raise RepoFormatError("scope: file requires a file path")
    if fact.status not in DURABLE_STATUSES:
        raise RepoFormatError(
            f"repo file status must be one of {sorted(DURABLE_STATUSES)}: {fact.status!r}"
        )
    if not fact.uid or "/" in fact.uid or "\\" in fact.uid or fact.uid in (".", ".."):
        raise RepoFormatError("uid is empty or unsafe")
    if not fact.subject.strip():
        raise RepoFormatError("subject is required")
    if not fact.content.strip():
        raise RepoFormatError("content is required")
    if any(line.strip() == RATIONALE_HEADING for line in fact.content.splitlines()):
        raise RepoFormatError(f"{RATIONALE_HEADING!r} is a reserved separator")
    if not 1 <= int(fact.importance) <= 5:
        raise RepoFormatError("importance must be between 1 and 5")
    if not 0.0 <= float(fact.confidence) <= 1.0:
        raise RepoFormatError("confidence must be between 0 and 1")
    for source in fact.sources:
        _safe_source(source)
    if fact.scope == FactScope.FILE.value and fact.file_path:
        _safe_file_path(fact.file_path)
    for link in fact.links:
        if link.get("rel") not in LINK_RELS:
            raise RepoFormatError(f"unknown link relation: {link.get('rel')!r}")
        if not link.get("uid"):
            raise RepoFormatError("a link requires a target uid")


def render(fact: RepoFact) -> str:
    """Render canonical YAML front matter plus the Markdown body."""

    _validate_durable(fact)
    metadata: dict[str, Any] = {
        "uid": fact.uid,
        "type": fact.type,
        "scope": fact.scope,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "status": fact.status,
        "importance": int(fact.importance),
        "confidence": round(float(fact.confidence), 6),
        "created_by": fact.created_by,
        "created_at": fact.created_at or utcnow_iso(),
        "updated_at": fact.updated_at or fact.created_at or utcnow_iso(),
        "valid_from": fact.valid_from or fact.created_at or utcnow_iso(),
        "valid_to": fact.valid_to,
        "tags": sorted({str(tag).strip().lower() for tag in fact.tags if str(tag).strip()}),
    }
    if fact.scope == FactScope.FILE.value:
        metadata["file"] = fact.file_path
    metadata["sources"] = sorted({_safe_source(source) for source in fact.sources})
    metadata["links"] = sorted(
        (
            {"rel": str(link.get("rel", "")), "uid": str(link.get("uid", ""))}
            for link in fact.links
        ),
        key=lambda item: (item["rel"], item["uid"]),
    )
    front = yaml.safe_dump(
        metadata,
        sort_keys=True,
        default_flow_style=False,
        allow_unicode=True,
        width=1000,
    ).rstrip("\n")
    body = normalize_text(fact.content)
    if fact.rationale and fact.rationale.strip():
        body += f"\n\n{RATIONALE_HEADING}\n\n{normalize_text(fact.rationale)}"
    return f"{FRONT_MATTER}\n{front}\n{FRONT_MATTER}\n{body}\n"


def render_bytes(fact: RepoFact, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES) -> bytes:
    data = render(fact).encode("utf-8")
    if len(data) > max_bytes:
        raise MemoryError(
            "REPO_FILE_TOO_LARGE",
            f"fact file would be {len(data)} bytes; the limit is {max_bytes}",
        )
    return data


def parse(data: bytes | str, *, path: str = "") -> RepoFact:
    """Parse one fact file; malformed files are reported, never repaired."""

    try:
        text = data.decode("utf-8") if isinstance(data, bytes) else str(data)
    except UnicodeDecodeError as error:
        raise RepoFormatError("fact file is not valid UTF-8", path=path) from error
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines or lines[0].strip() != FRONT_MATTER:
        raise RepoFormatError("fact file must start with YAML front matter", path=path)
    try:
        end = next(
            index for index in range(1, len(lines)) if lines[index].strip() == FRONT_MATTER
        )
    except StopIteration as error:
        raise RepoFormatError(
            "fact file front matter has no closing delimiter", path=path
        ) from error
    front_text = "\n".join(lines[1:end])
    body_lines = lines[end + 1 :]
    try:
        metadata = yaml.safe_load(front_text) if front_text.strip() else {}
    except yaml.YAMLError as error:
        raise RepoFormatError(f"invalid YAML front matter: {error}", path=path) from error
    if not isinstance(metadata, dict):
        raise RepoFormatError("front matter must be a mapping", path=path)

    split = next(
        (
            index
            for index, line in enumerate(body_lines)
            if line.strip() == RATIONALE_HEADING
        ),
        None,
    )
    if split is None:
        content = "\n".join(body_lines).strip()
        rationale = None
    else:
        content = "\n".join(body_lines[:split]).strip()
        rationale = "\n".join(body_lines[split + 1 :]).strip() or None
    if not content:
        raise RepoFormatError("fact file has no content", path=path)

    now = utcnow_iso()
    tags = _string_list(metadata.get("tags"), field_name="tags")
    sources = [
        _safe_source(source)
        for source in _string_list(metadata.get("sources"), field_name="sources")
    ]
    raw_links = metadata.get("links") or []
    if not isinstance(raw_links, list):
        raise RepoFormatError("links must be a list", path=path)
    links: list[dict[str, str]] = []
    for item in raw_links:
        if not isinstance(item, dict):
            raise RepoFormatError("each link must be a mapping", path=path)
        links.append({"rel": str(item.get("rel", "")), "uid": str(item.get("uid", ""))})

    try:
        importance = int(metadata.get("importance", 3))
        confidence = float(metadata.get("confidence", 0.8))
    except (TypeError, ValueError) as error:
        raise RepoFormatError("importance and confidence must be numbers", path=path) from error

    scope = str(metadata.get("scope", ""))
    file_path = metadata.get("file")
    if file_path:
        file_path = _safe_file_path(str(file_path))
    elif scope == FactScope.FILE.value and len(sources) == 1:
        file_path = sources[0]

    fact = RepoFact(
        uid=str(metadata.get("uid", "")).strip(),
        type=str(metadata.get("type", "")).strip(),
        scope=scope.strip(),
        subject=str(metadata.get("subject", "")).strip(),
        content=content,
        status=str(metadata.get("status", FactStatus.ACTIVE.value)).strip(),
        importance=importance,
        confidence=confidence,
        predicate=(str(metadata["predicate"]).strip() or None)
        if metadata.get("predicate") is not None
        else None,
        rationale=rationale,
        file_path=file_path,
        tags=tags,
        sources=sources,
        links=links,
        created_by=str(metadata.get("created_by", "agent")),
        created_at=_timestamp(metadata.get("created_at"), default=now),
        updated_at=_timestamp(metadata.get("updated_at"), default=now),
        valid_from=_timestamp(metadata.get("valid_from"), default=now),
        valid_to=(
            _timestamp(metadata.get("valid_to"), default=now)
            if metadata.get("valid_to") is not None
            else None
        ),
    )
    try:
        _validate_durable(fact)
    except RepoFormatError as error:
        raise RepoFormatError(f"{error} ({path})" if path else str(error), path=path) from error
    return fact


def uid_from_name(name: str) -> str | None:
    match = _UID_FILE.match(Path(name).name)
    return match.group("uid") if match else None


def fact_rel_path(memory_dir: str, uid: str) -> str:
    return f"{memory_dir.rstrip('/')}/{FACTS_DIR}/{uid}.md"


def atomic_write(path: str | Path, data: bytes) -> None:
    """Write one fact file through ``<name>.tmp``, fsync, then replace."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + TMP_SUFFIX)
    try:
        with open(temporary, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    except OSError as error:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise MemoryError(
            "REPO_WRITE_FAILED", f"could not write fact file: {error}"
        ) from error


def delete_file(path: str | Path) -> None:
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as error:
        raise MemoryError(
            "REPO_WRITE_FAILED", f"could not delete fact file: {error}"
        ) from error


def load_config(path: str | Path) -> RepoConfig:
    target = Path(path)
    if not target.exists():
        return RepoConfig()
    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise RepoFormatError(f"invalid repo config: {error}", path=str(target)) from error
    if not isinstance(data, dict):
        raise RepoFormatError("repo config must be a TOML table", path=str(target))
    return RepoConfig.from_dict(data)


def write_config(path: str | Path, config: RepoConfig | None = None) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target, (config or RepoConfig()).render().encode("utf-8"))

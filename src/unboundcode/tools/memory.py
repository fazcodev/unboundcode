"""Bounded long-term memory tools backed by the v3 engine.

Every tool goes through ``MemoryService``; none opens the database or parses a
fact file. Output caps are enforced here, before a result reaches the model.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from unboundcode.config import get_settings
from unboundcode.memstore import MemoryError, MemoryService
from unboundcode.memstore.context import render_line
from unboundcode.tools.base import Tool, ToolResult

_MAX_BYTES_HINT = "Use memory_get with a smaller id list for the rest."


def _one_line(value: str | None, limit: int) -> str:
    collapsed = " ".join((value or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)].rstrip() + "..."


def _cap_lines(lines: list[str], max_bytes: int) -> tuple[str, bool]:
    output: list[str] = []
    total = 0
    truncated = False
    for line in lines:
        encoded = len(line.encode("utf-8")) + 1
        if total + encoded > max_bytes:
            truncated = True
            break
        output.append(line)
        total += encoded
    return "\n".join(output), truncated


class MemoryToolBase(Tool):
    """Shared service construction and project binding for memory tools."""

    def __init__(self, service: MemoryService | None = None):
        self._service_override = service
        self._project_path: Path | None = None

    def set_project_path(self, path: str | Path) -> None:
        self._project_path = Path(path)

    @contextmanager
    def service(self) -> Iterator[MemoryService]:
        if self._service_override is not None:
            yield self._service_override
            return
        from unboundcode.runtime import build_memory_service

        instance = build_memory_service(
            project_path=self._project_path or Path.cwd(),
            worktree_path=self._project_path or Path.cwd(),
        )
        try:
            yield instance
        finally:
            instance.close()

    @staticmethod
    def failure(code: str, message: str) -> ToolResult:
        return ToolResult(
            success=False,
            output="",
            error=f"{code}: {message}",
            metadata={"code": code, "truncated": False},
        )

    @staticmethod
    def _recorder() -> Any | None:
        """The turn's checkpoint recorder, so fact writes are captured (plan 6.6)."""
        from unboundcode.memstore.service import default_recorder

        return default_recorder()


class MemorySearchTool(MemoryToolBase):
    """Find a small set of ranked facts."""

    @property
    def name(self) -> str:
        return "memory_search"

    @property
    def description(self) -> str:
        return (
            "Search long-term memory for durable project facts, decisions, "
            "conventions, gotchas, and preferences. Use this before architectural "
            "decisions and whenever the user mentions past work. Results are compact; "
            "call memory_get with the returned ids for rationale and sources."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords, an identifier, or a short question",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum rows (1-20, default 10)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Row offset into the ranked hits (default 0). "
                    "Use the next offset from a truncated result to page "
                    "to further hits.",
                },
                "scope": {
                    "type": "string",
                    "enum": ["all", "project", "global"],
                    "description": "Limit results to this project, global, or both",
                },
            },
            "required": ["query"],
        }

    async def execute(
        self,
        query: str,
        limit: int = 10,
        scope: str = "all",
        offset: int = 0,
        **kwargs: Any,
    ) -> ToolResult:
        return await asyncio.to_thread(self._execute, query, limit, scope, offset)

    def _execute(
        self, query: str, limit: int, scope: str, offset: int = 0
    ) -> ToolResult:
        config = get_settings().memory
        max_rows = int(getattr(config, "max_search_results", 20))
        max_bytes = int(getattr(config, "max_search_bytes", 4_096))
        start = max(0, int(offset or 0))
        try:
            with self.service() as service:
                rows = min(max(1, limit), max_rows)
                # The service ranks and returns the top N; paging fetches
                # offset+rows and slices, so later pages are real hits the
                # first page never showed.
                hits = service.search(
                    query,
                    limit=start + rows,
                    include_global=scope != "project",
                )
                if scope == "global":
                    hits = [hit for hit in hits if hit.fact.scope == "global"]
                hits = hits[start : start + rows]
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001 - never leak a traceback
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")

        if not hits:
            return ToolResult(
                success=True,
                output="No memories found.",
                metadata={"memory_ids": [], "count": 0, "truncated": False},
            )

        lines = [render_line(hit.fact, max_content_chars=240) for hit in hits]
        output, truncated = _cap_lines(lines, max_bytes)
        shown = output.count("\n") + 1 if output else 0
        next_offset = start + shown if truncated else None
        if truncated:
            hint = (
                f"\n[... more hits; call again with offset={next_offset}] "
                f"{_MAX_BYTES_HINT}"
            )
            if len(output.encode("utf-8")) + len(hint.encode("utf-8")) <= max_bytes:
                output += hint
            else:
                # The trailer is the only way the model learns how to
                # continue — metadata never reaches it. Drop trailing lines
                # until a short trailer fits rather than dropping the hint.
                kept = output.split("\n") if output else []
                while kept:
                    short = (
                        f"\n[... more; call again with "
                        f"offset={start + len(kept)}]"
                    )
                    candidate = "\n".join(kept) + short
                    if len(candidate.encode("utf-8")) <= max_bytes:
                        output = candidate
                        shown = len(kept)
                        next_offset = start + shown
                        break
                    kept.pop()
                else:
                    output = f"[... more; call again with offset={start}]"
                    shown = 0
                    next_offset = start
        return ToolResult(
            success=True,
            output=output,
            metadata={
                "memory_ids": [hit.fact.id for hit in hits],
                "count": shown,
                "next_offset": next_offset,
                "truncated": truncated,
            },
        )


class MemoryGetTool(MemoryToolBase):
    """Return full content, rationale, and sources for a few ids."""

    @property
    def name(self) -> str:
        return "memory_get"

    @property
    def description(self) -> str:
        return (
            "Read full memory details by id: content, rationale, sources, and "
            "status. Use after memory_search. Returns at most five facts."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": ["integer", "string"]},
                    "description": "Memory ids or uids (maximum 5)",
                },
                "offset": {
                    "type": "integer",
                    "description": "Character offset within each content body",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum characters per content body",
                },
            },
            "required": ["ids"],
        }

    async def execute(
        self,
        ids: list[int | str] | int | str,
        offset: int = 0,
        limit: int = 4_000,
        **kwargs: Any,
    ) -> ToolResult:
        return await asyncio.to_thread(self._execute, ids, offset, limit)

    def _execute(
        self, ids: list[int | str] | int | str, offset: int, limit: int
    ) -> ToolResult:
        config = get_settings().memory
        max_ids = int(getattr(config, "max_get_ids", 5))
        max_item = int(getattr(config, "max_get_item_bytes", 4_096))
        max_total = int(getattr(config, "max_get_bytes", 16_384))
        if not isinstance(ids, list):
            ids = [ids]
        requested = ids[:max_ids]
        if not requested:
            return self.failure("INVALID_ARGUMENT", "ids cannot be empty")

        blocks: list[str] = []
        found: list[int] = []
        total = 0
        truncated = len(ids) > max_ids
        try:
            with self.service() as service:
                for identifier in requested:
                    fact = service.get(identifier)
                    sources = ", ".join(source.path for source in fact.sources) or "none"
                    content = fact.content
                    start = max(0, offset)
                    end = start + max(1, limit)
                    if start or end < len(content):
                        content = content[start:end]
                        cut = True
                    else:
                        cut = False
                    block = "\n".join(
                        [
                            f"[{fact.id}] {fact.type}/{fact.scope} "
                            f"conf={fact.effective_confidence:.2f} status={fact.status} "
                            f"\u00b7 {fact.subject}",
                            content + (" [truncated]" if cut else ""),
                            f"Rationale: {_one_line(fact.rationale, 600) or 'none'}",
                            f"Sources: {sources}",
                        ]
                    )
                    encoded = block.encode("utf-8")
                    if len(encoded) > max_item:
                        block = encoded[:max_item].decode("utf-8", "ignore") + "\n[truncated]"
                        truncated = True
                    if total + len(block.encode("utf-8")) > max_total:
                        truncated = True
                        break
                    blocks.append(block)
                    found.append(fact.id)
                    total += len(block.encode("utf-8"))
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")

        if not blocks:
            return self.failure("NOT_FOUND", "no requested memory could be read")
        return ToolResult(
            success=True,
            output="\n\n".join(blocks),
            metadata={"memory_ids": found, "truncated": truncated},
        )


class MemorySaveTool(MemoryToolBase):
    """Save one durable fact through the write gate."""

    @property
    def name(self) -> str:
        return "memory_save"

    @property
    def description(self) -> str:
        return (
            "Save one durable, self-contained fact. Use for decisions, conventions, "
            "non-obvious gotchas, and preferences. Never save transient state, secrets, "
            "raw tool output, whole files, or what the code already states. Call "
            "memory_search first when the same subject may already exist. For "
            "gotchas tied to an error, phrase content as 'when <literal error "
            "text>, do <action>' so failure-triggered hints can match it."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "One or two self-contained sentences",
                },
                "type": {
                    "type": "string",
                    "enum": ["decision", "convention", "gotcha", "fact", "preference"],
                },
                "scope": {
                    "type": "string",
                    "enum": ["global", "project", "file"],
                },
                "subject": {
                    "type": "string",
                    "description": "Short noun phrase, for example 'imports'",
                },
                "predicate": {"type": "string"},
                "rationale": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "importance": {"type": "integer", "minimum": 1, "maximum": 5},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                "file_path": {
                    "type": "string",
                    "description": "Repository-relative path for scope=file",
                },
                "sources": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Repository-relative paths this fact cites",
                },
                "storage": {
                    "type": "string",
                    "enum": ["user", "repo"],
                    "description": "Override the configured project store",
                },
            },
            "required": ["content", "type", "scope"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(self, **kwargs: Any) -> ToolResult:
        args = dict(kwargs)
        try:
            with self.service() as service:
                result = await service.save_locked(
                    recorder=self._recorder(),
                    content=args.get("content", ""),
                    type=args.get("type", "fact"),
                    scope=args.get("scope", "project"),
                    subject=args.get("subject"),
                    predicate=args.get("predicate"),
                    rationale=args.get("rationale"),
                    tags=args.get("tags"),
                    importance=int(args.get("importance", 3)),
                    confidence=float(args.get("confidence", 0.8)),
                    file_path=args.get("file_path"),
                    sources=args.get("sources"),
                    storage=args.get("storage"),
                )
                neighbours = service.search(
                    result.fact.subject or result.fact.content,
                    limit=4,
                )
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")

        verb = "Merged into" if result.merged else "Saved"
        header = (
            f"{verb} [{result.fact.id}] {result.fact.type}/{result.fact.scope} "
            f"({result.fact.status})"
        )
        if result.superseded_uid:
            header += f"; superseded {result.superseded_uid}"
        lines = [header]
        related = [
            hit.fact for hit in neighbours if hit.fact.id != result.fact.id
        ][:3]
        if related:
            lines.append("Nearest neighbours:")
            lines.extend(
                render_line(fact, max_content_chars=160) for fact in related
            )
        return ToolResult(
            success=True,
            output="\n".join(lines),
            metadata={
                "memory_ids": [result.fact.id],
                "created": result.created,
                "merged": result.merged,
                "superseded_uid": result.superseded_uid,
                "truncated": False,
            },
        )


class MemorySupersedeTool(MemoryToolBase):
    """Replace a fact while keeping the old row for history."""

    @property
    def name(self) -> str:
        return "memory_supersede"

    @property
    def description(self) -> str:
        return (
            "Replace an existing memory with corrected or newer content. The old "
            "fact is superseded, never deleted, and stays available for history."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "string"]},
                "content": {"type": "string"},
                "reason": {"type": "string"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["id", "content"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(
        self,
        id: int | str,
        content: str,
        reason: str = "",
        confidence: float | None = None,
        **kwargs: Any,
    ) -> ToolResult:
        try:
            with self.service() as service:
                result = await service.supersede_locked(
                    id,
                    content,
                    recorder=self._recorder(),
                    reason=reason,
                    confidence=confidence,
                )
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")
        return ToolResult(
            success=True,
            output=(
                f"Superseded with [{result.fact.id}] "
                f"{result.fact.type}/{result.fact.scope}; "
                f"old uid {result.superseded_uid or 'unknown'}"
            ),
            metadata={"memory_ids": [result.fact.id], "truncated": False},
        )


class MemoryConfirmTool(MemoryToolBase):
    """Refresh a stale memory and fold confirmation into confidence."""

    @property
    def name(self) -> str:
        return "memory_confirm"

    @property
    def description(self) -> str:
        return (
            "Confirm that a memory is still true. Refreshes source hashes, clears "
            "needs_review, and folds accumulated feedback into its base confidence."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"id": {"type": ["integer", "string"]}},
            "required": ["id"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(self, id: int | str, **kwargs: Any) -> ToolResult:
        try:
            with self.service() as service:
                fact = await service.confirm_locked(
                    id, recorder=self._recorder()
                )
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")
        return ToolResult(
            success=True,
            output=(
                f"Confirmed [{fact.id}] {fact.subject} "
                f"(confidence {fact.confidence:.2f})"
            ),
            metadata={"memory_ids": [fact.id], "truncated": False},
        )


class MemoryForgetTool(MemoryToolBase):
    """Archive a fact; hard delete is not a model tool."""

    @property
    def name(self) -> str:
        return "memory_forget"

    @property
    def description(self) -> str:
        return (
            "Archive a memory that is no longer useful. This is a soft delete: the "
            "fact stays for history and can be restored by an admin."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"id": {"type": ["integer", "string"]}},
            "required": ["id"],
        }

    @property
    def requires_permission(self) -> bool:
        return True

    async def execute(self, id: int | str, **kwargs: Any) -> ToolResult:
        try:
            with self.service() as service:
                result = await service.forget_locked(
                    id, recorder=self._recorder()
                )
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")
        return ToolResult(
            success=True,
            output=f"Archived memory {result['uid']} (hard delete is admin-only).",
            metadata={"memory_ids": [], "uid": result["uid"], "truncated": False},
        )


class MemoryRelatedTool(MemoryToolBase):
    """Traverse typed links from one memory."""

    @property
    def name(self) -> str:
        return "memory_related"

    @property
    def description(self) -> str:
        return "List memories linked to one fact, up to two hops."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "id": {"type": ["integer", "string"]},
                "rel": {
                    "type": "string",
                    "enum": [
                        "supersedes",
                        "related_to",
                        "depends_on",
                        "caused_by",
                        "derived_from",
                    ],
                },
                "depth": {"type": "integer", "minimum": 1, "maximum": 2},
                "offset": {
                    "type": "integer",
                    "description": "Row offset into the linked list (default 0). "
                    "Use the next offset from a truncated result to page further.",
                },
            },
            "required": ["id"],
        }

    async def execute(
        self,
        id: int | str,
        rel: str | None = None,
        depth: int = 1,
        offset: int = 0,
        **kwargs: Any,
    ) -> ToolResult:
        return await asyncio.to_thread(self._execute, id, rel, depth, offset)

    def _execute(
        self, identifier: int | str, rel: str | None, depth: int, offset: int = 0
    ) -> ToolResult:
        start = max(0, int(offset or 0))
        try:
            with self.service() as service:
                root = service.get(identifier)
                sql = (
                    "WITH RECURSIVE walk(target_id, rel, depth) AS ("
                    " SELECT target_id, rel, 1 FROM memory_link WHERE source_id = ?"
                    " UNION"
                    " SELECT link.target_id, link.rel, walk.depth + 1"
                    " FROM memory_link link JOIN walk ON link.source_id = walk.target_id"
                    " WHERE walk.depth < ?)"
                    " SELECT target_id, rel, depth FROM walk"
                )
                params: list[Any] = [root.id, max(1, min(depth, 2))]
                if rel:
                    sql = sql.replace(
                        " FROM memory_link WHERE source_id = ?",
                        " FROM memory_link WHERE source_id = ? AND rel = ?",
                    )
                    params.insert(1, rel)
                all_rows = service.store.fetchall(sql, tuple(params))
                rows = all_rows[start : start + 20]
                linked = [
                    (service.get(int(row["target_id"])), row["rel"], int(row["depth"]))
                    for row in rows
                ]
        except MemoryError as error:
            return self.failure(error.code, error.message)
        except Exception as error:  # noqa: BLE001
            return self.failure("MEMORY_ERROR", f"{type(error).__name__}: {error}")

        if not linked:
            return ToolResult(
                success=True,
                output="No linked memories.",
                metadata={"memory_ids": [], "truncated": False},
            )
        lines = [
            f"[{fact.id}] {rel_name} depth={hop} \u00b7 "
            f"{_one_line(fact.subject, 60)} \u00b7 "
            f"{_one_line(fact.content, 200)}"
            for fact, rel_name, hop in linked
        ]
        output = "\n".join(lines)
        has_more = start + len(rows) < len(all_rows)
        if has_more:
            output += f"\n[... more; call again with offset={start + len(rows)}]"
        return ToolResult(
            success=True,
            output=output,
            metadata={
                "memory_ids": [fact.id for fact, _, _ in linked],
                "next_offset": start + len(rows) if has_more else None,
                "truncated": has_more,
            },
        )


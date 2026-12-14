"""``@path`` suggestions for the interactive prompt and the queue dock.

The palette indexes the workspace with the same ignore rules as the file tools
(``.gitignore``, ``.ignore``, generated directories, hidden names), so it never
suggests vendored or secret files. Files and directories are both listed;
choosing a directory keeps the palette open with a trailing slash so the user
can keep drilling, while choosing a file inserts a trailing space and closes.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from unboundcode.tools.pyops import iter_project_paths

MAX_INDEX = 20_000
MAX_RESULTS = 500
MAX_VISIBLE = 8
# The index lives across keystrokes and is refreshed when a turn ends, so
# typing does not re-walk the tree; the TTL is the fallback for quiet sessions.
INDEX_SECONDS = 60.0


@dataclass(frozen=True, slots=True)
class PathSuggestion:
    path: str
    is_dir: bool


@dataclass(frozen=True, slots=True)
class Mention:
    """The ``@path`` token under the caret."""

    start: int  # index of "@"
    end: int  # end of the token in the text
    query: str  # text between "@" and the caret


_root: Path | None = None
_cache: dict[str, tuple[float, tuple[PathSuggestion, ...]]] = {}
# The reducer and the renderer filter the same query for one keypress, and
# arrow navigation repaints without editing, so keep the last answers.
_query_cache: dict[tuple[str, str, int], tuple[PathSuggestion, ...]] = {}


def set_workspace_root(root: Path | None) -> None:
    """Point completion at *root* (tests); ``None`` restores ``Path.cwd()``."""

    global _root
    _root = Path(root) if root is not None else None
    _cache.clear()
    _query_cache.clear()


def workspace_root() -> Path:
    return _root or Path.cwd()


def refresh_path_index() -> None:
    """Forget indexed paths so a new prompt sees files created since."""

    _cache.clear()
    _query_cache.clear()


def _index(root: Path) -> tuple[PathSuggestion, ...]:
    key = str(root)
    cached = _cache.get(key)
    now = time.monotonic()
    if cached is not None and now - cached[0] < INDEX_SECONDS:
        return cached[1]
    entries: list[PathSuggestion] = []
    try:
        for relative, is_dir in iter_project_paths(root):
            entries.append(PathSuggestion(relative, is_dir))
            if len(entries) >= MAX_INDEX:
                break
    except Exception:  # noqa: BLE001 - a palette must never break the prompt
        pass
    # Shallow entries first, directories before files: the same order reads
    # well with an empty query and keeps prefix matches useful at deep paths.
    entries.sort(key=lambda item: (item.path.count("/"), not item.is_dir, item.path))
    result = tuple(entries)
    _cache[key] = (now, result)
    _query_cache.clear()
    return result


def mention_at(text: str, caret: int) -> Mention | None:
    """Return the ``@path`` token being typed at *caret*, if any.

    The ``@`` must begin a word, so an email address is never treated as a
    mention, and the token may not contain whitespace.
    """

    caret = max(0, min(len(text), caret))
    start = text.rfind("@", 0, caret)
    if start < 0:
        return None
    if start > 0:
        previous = text[start - 1]
        # An email's local part ends in a word character; punctuation such as
        # "(" or a quote still starts a mention.
        if previous.isalnum() or previous in "._+-":
            return None
    query = text[start + 1 : caret]
    if any(char.isspace() for char in query):
        return None
    end = caret
    while end < len(text) and not text[end].isspace():
        end += 1
    return Mention(start, end, query)


def _match_score(entry: PathSuggestion, query: str) -> int | None:
    path = entry.path.casefold()
    if not query:
        return 0
    base = path.rsplit("/", 1)[-1]
    if path.startswith(query) or base.startswith(query) or f"/{query}" in path:
        return 0
    if query in path:
        return 1
    return None


def filter_paths(
    query: str,
    *,
    root: Path | None = None,
    limit: int = MAX_RESULTS,
) -> list[PathSuggestion]:
    """Paths matching *query*: prefix hits first, then substring hits."""

    normalized = query.replace("\\", "/").casefold().lstrip("/")
    index_root = Path(root) if root is not None else workspace_root()
    key = (str(index_root), normalized, limit)
    cached = _query_cache.get(key)
    if cached is not None:
        return list(cached)
    entries = _index(index_root)
    strong: list[PathSuggestion] = []
    weak: list[PathSuggestion] = []
    for entry in entries:
        score = _match_score(entry, normalized)
        if score == 0:
            strong.append(entry)
        elif score == 1:
            weak.append(entry)
        if len(strong) >= limit:
            break
    result = (strong + weak)[:limit]
    if len(_query_cache) >= 64:
        _query_cache.clear()
    _query_cache[key] = tuple(result)
    return result


def mention_suggestions(
    text: str,
    caret: int,
    *,
    root: Path | None = None,
    limit: int = MAX_RESULTS,
    dismissed: bool = False,
) -> list[PathSuggestion]:
    """Suggestions for the mention under the caret; empty when there is none."""

    if dismissed:
        return []
    mention = mention_at(text, caret)
    if mention is None:
        return []
    return filter_paths(mention.query, root=root, limit=limit)


def insertion(suggestion: PathSuggestion) -> str:
    """The path text, with a slash kept on directories for further drilling."""

    if suggestion.is_dir:
        return "@" + suggestion.path + "/"
    return "@" + suggestion.path


def accept_mention(
    text: str, mention: Mention, suggestion: PathSuggestion
) -> tuple[str, int]:
    """Replace the token with the chosen path and return the new text/caret."""

    base = insertion(suggestion)
    rest = text[mention.end :]
    # A file is a complete word, so end it with one space unless the text
    # already has a separator there. A directory keeps the palette open.
    needs_space = not suggestion.is_dir and (not rest or not rest[0].isspace())
    inserted = base + (" " if needs_space else "")
    updated = text[: mention.start] + inserted + rest
    return updated, mention.start + len(inserted)


def visible_paths(
    matches: Sequence[PathSuggestion], selected: int
) -> tuple[int, list[PathSuggestion]]:
    total = len(matches)
    if total <= MAX_VISIBLE:
        return 0, list(matches)
    start = max(0, min(selected - MAX_VISIBLE // 2, total - MAX_VISIBLE))
    return start, list(matches[start : start + MAX_VISIBLE])


def mention_panel_height(
    matches: Sequence[PathSuggestion], selected: int
) -> int:
    start, rows = visible_paths(matches, selected)
    body = len(rows) if rows else 1
    if matches and start > 0:
        body += 1
    if matches and start + len(rows) < len(matches):
        body += 1
    return body + 2  # panel borders


def render_mention_panel(
    matches: Sequence[PathSuggestion], selected: int
) -> Panel:
    """The shared ``@`` palette, drawn above the input row."""

    table = Table.grid(padding=(0, 1))
    table.add_column(no_wrap=True)
    table.add_column(style="dim", overflow="ellipsis")
    start, rows = visible_paths(matches, selected)
    if start > 0:
        table.add_row(Text("↑ more", style="dim"), Text(""))
    for offset, suggestion in enumerate(rows):
        index = start + offset
        style = "reverse" if index == selected else ""
        icon = "📁" if suggestion.is_dir else "📄"
        label = Text(f"{icon} {suggestion.path}", style=style, no_wrap=True)
        if suggestion.is_dir:
            label.append("/")
        parent = suggestion.path.rsplit("/", 1)[0] if "/" in suggestion.path else ""
        detail = "directory" if suggestion.is_dir else parent
        table.add_row(label, Text(detail, style=style or "dim"))
    if start + len(rows) < len(matches):
        table.add_row(Text("↓ more", style="dim"), Text(""))
    if not matches:
        table.add_row(Text("No matching path", style="dim"), Text(""))
    title = f"Paths ({len(matches)})" if matches else "Paths"
    # Neutral grey rather than a saturated accent: the palette is a helper,
    # not an alert, and cyan is already the command panel's border.
    return Panel(table, title=title, border_style="grey50", padding=(0, 1))


__all__ = [
    "Mention",
    "PathSuggestion",
    "accept_mention",
    "filter_paths",
    "insertion",
    "mention_at",
    "mention_panel_height",
    "mention_suggestions",
    "refresh_path_index",
    "render_mention_panel",
    "set_workspace_root",
    "visible_paths",
    "workspace_root",
]

"""Saved per-project command prefix rules from the ``t`` prompt answer.

Rules live in ``~/.unboundcode/permissions.json`` keyed by the project's real
path. Only simple shell commands may be saved: a command with shell
metacharacters (``; | & > < $ ` ( ) { }``) never becomes a prefix rule.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

_TOKEN_RE = re.compile(r"^[A-Za-z0-9._/\\:-]+$")
_META_CHARS = frozenset(";|&><`$(){}")
_TWO_WORD_COMMANDS = frozenset({"git", "npm", "pnpm", "yarn", "cargo", "docker", "kubectl"})


def _store_path() -> Path:
    return Path.home() / ".unboundcode" / "permissions.json"


def project_key(path: str | Path | None = None) -> str:
    root = Path.cwd() if path is None else Path(path)
    return os.path.normcase(os.path.realpath(str(root)))


def _load() -> dict[str, Any]:
    try:
        data = json.loads(_store_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "projects": {}}
    if not isinstance(data, dict) or not isinstance(data.get("projects"), dict):
        return {"version": 1, "projects": {}}
    return data


def _save(data: dict[str, Any]) -> None:
    from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner

    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, path)


def shell_prefix_for_command(command: str) -> str | None:
    """Return the saved prefix for a simple command, or ``None``."""

    text = str(command or "").strip()
    if not text or "\n" in text or "\r" in text or any(ch in _META_CHARS for ch in text):
        return None
    tokens = text.split()
    if not tokens or any(not _TOKEN_RE.match(token) for token in tokens[:2]):
        return None
    first = tokens[0]
    if first in _TWO_WORD_COMMANDS and len(tokens) > 1 and not tokens[1].startswith("-"):
        return f"{first} {tokens[1]}"
    return first


def matches_prefix(tool_name: str, command: str, project: str | Path | None = None) -> bool:
    if tool_name != "bash_execute" or not command:
        return False
    text = str(command).strip()
    if (
        not text
        or "\n" in text
        or "\r" in text
        or any(ch in _META_CHARS for ch in text)
    ):
        return False
    data = _load()
    projects = data.get("projects") or {}
    entry = projects.get(project_key(project)) or {}
    rules = entry.get("bash_prefixes") if isinstance(entry, dict) else None
    if not isinstance(rules, list):
        return False
    for rule in rules:
        prefix = str(rule.get("prefix") if isinstance(rule, dict) else rule).strip()
        if not prefix:
            continue
        if text == prefix or text.startswith(prefix + " "):
            return True
    return False


def list_rules(project: str | Path | None = None) -> list[dict[str, str]]:
    data = _load()
    entry = (data.get("projects") or {}).get(project_key(project)) or {}
    rules = entry.get("bash_prefixes") if isinstance(entry, dict) else []
    if not isinstance(rules, list):
        return []
    return [dict(rule) for rule in rules if isinstance(rule, dict) and rule.get("prefix")]


def add_prefix(prefix: str, command: str = "", *, project: str | Path | None = None) -> bool:
    cleaned = str(prefix or "").strip()
    if not cleaned or any(ch in _META_CHARS for ch in cleaned):
        return False
    if any(ch in cleaned for ch in ("\n", "\r", "\t")):
        return False
    tokens = cleaned.split()
    if not tokens or len(tokens) > 2:
        return False
    if any(not _TOKEN_RE.match(token) for token in tokens):
        return False
    data = _load()
    projects = data.setdefault("projects", {})
    entry = projects.setdefault(project_key(project), {})
    rules = entry.setdefault("bash_prefixes", [])
    if any(str(rule.get("prefix")) == cleaned for rule in rules if isinstance(rule, dict)):
        return False
    rules.append({"prefix": cleaned, "command": str(command or "")[:200]})
    _save(data)
    return True


def remove_rule(target: str, *, project: str | Path | None = None) -> bool:
    """Remove by 1-based index or exact prefix."""

    data = _load()
    projects = data.get("projects") or {}
    key = project_key(project)
    entry = projects.get(key)
    if not isinstance(entry, dict):
        return False
    rules = entry.get("bash_prefixes")
    if not isinstance(rules, list):
        return False
    index = None
    if str(target).isdigit():
        pos = int(target)
        if 1 <= pos <= len(rules):
            index = pos - 1
    if index is None:
        for pos, rule in enumerate(rules):
            if isinstance(rule, dict) and str(rule.get("prefix")) == target:
                index = pos
                break
    if index is None:
        return False
    rules.pop(index)
    _save(data)
    return True

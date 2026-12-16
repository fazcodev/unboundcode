"""Folder trust and hook fingerprints stored in ~/.unboundcode/hook_trust.json.

A folder trust entry lets a project load its UNBOUNDCODE.md, skills, memory,
and start LSP. Hooks still keep a separate content fingerprint (H3): editing a
hook script or definition needs one new confirmation. Legacy entries stored as
plain fingerprint strings keep working as hook-only trust.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

TRUST_FILE = "hook_trust.json"
FOLDER_ENV = "UNBOUNDCODE_TRUST_FOLDER"
HOOKS_ENV = "UNBOUNDCODE_TRUST_PROJECT_HOOKS"


def trust_path() -> Path:
    return Path.home() / ".unboundcode" / TRUST_FILE


def project_key(project_path: str | Path) -> str:
    return str(Path(project_path).resolve())


def _read_raw() -> dict[str, Any]:
    try:
        data = json.loads(trust_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_raw(values: dict[str, Any]) -> None:
    from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner

    path = trust_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(values, sort_keys=True), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, path)


def _entry(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        return {"folder": False, "hooks": raw}
    if isinstance(raw, dict):
        return {
            "folder": bool(raw.get("folder", False)),
            "hooks": str(raw.get("hooks") or ""),
        }
    return {"folder": False, "hooks": ""}


def is_folder_trusted(project_path: str | Path) -> bool:
    if os.environ.get(FOLDER_ENV) == "1":
        return True
    entry = _entry(_read_raw().get(project_key(project_path)))
    return bool(entry["folder"])


def _current_hooks_fingerprint(project_path: str | Path) -> str:
    """Hash the current hook definitions and scripts for this folder."""

    try:
        import yaml

        from unboundcode.hooks import hooks_fingerprint

        root = Path(project_path).resolve()
        config_path = root / ".unboundcode" / "hooks.yaml"
        raw_hooks: list[dict[str, Any]] = []
        if config_path.exists():
            data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            for item in data.get("hooks", []) if isinstance(data, dict) else []:
                if isinstance(item, dict):
                    raw_hooks.append(item)
        return hooks_fingerprint(raw_hooks, root)
    except Exception:  # noqa: BLE001 - no fingerprint means no hook trust
        return ""


def set_folder_trust(project_path: str | Path, trusted: bool) -> None:
    values = _read_raw()
    key = project_key(project_path)
    entry = _entry(values.get(key))
    entry["folder"] = bool(trusted)
    if trusted:
        # H3: folder trust approves the hooks that exist now, never a future edit.
        entry["hooks"] = _current_hooks_fingerprint(project_path)
    else:
        # /trust off removes hook trust too; otherwise old hooks keep running.
        entry["hooks"] = ""
    if trusted:
        values[key] = entry
    else:
        values.pop(key, None)
    _write_raw(values)


def hook_fingerprint(project_path: str | Path) -> str:
    return _entry(_read_raw().get(project_key(project_path)))["hooks"]


def is_hook_trusted(project_path: str | Path, fingerprint: str) -> bool:
    if os.environ.get(HOOKS_ENV) == "1" or os.environ.get(FOLDER_ENV) == "1":
        return True
    entry = _entry(_read_raw().get(project_key(project_path)))
    # H3: the recorded fingerprint must match this exact hook code. An empty
    # record never auto-trusts hooks added after the folder was trusted.
    return bool(entry["hooks"]) and entry["hooks"] == fingerprint


def set_hook_trust(project_path: str | Path, fingerprint: str) -> None:
    values = _read_raw()
    key = project_key(project_path)
    entry = _entry(values.get(key))
    entry["hooks"] = fingerprint
    values[key] = entry
    _write_raw(values)


def forget_project_trust(project_path: str | Path) -> None:
    values = _read_raw()
    if values.pop(project_key(project_path), None) is not None:
        _write_raw(values)


def file_hash(path: str | Path) -> str:
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()

"""Safe executable lookup that never searches the current directory.

On Windows, CreateProcess searches the current directory before PATH. A cloned
repository can therefore plant ``git.exe`` and run it when the agent starts.
``resolve_binary`` walks absolute PATH entries only and rejects results inside
the workspace. ``disable_current_directory_lookup`` also sets the Windows
environment switch so child shells (cmd.exe) stop checking the current folder.
"""

from __future__ import annotations

import os
from pathlib import Path


def disable_current_directory_lookup() -> None:
    """Make Windows skip the current directory when it resolves a command."""

    if os.name == "nt":
        os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")


def _path_entries(env: dict[str, str] | None = None) -> list[Path]:
    source = os.environ if env is None else env
    entries: list[Path] = []
    for raw in str(source.get("PATH", "")).split(os.pathsep):
        if not raw:
            continue
        candidate = Path(raw)
        # A relative PATH entry can resolve inside the current checkout.
        if not candidate.is_absolute():
            continue
        entries.append(candidate)
    return entries


def _extensions(name: str, env: dict[str, str] | None = None) -> list[str]:
    if os.name != "nt":
        return [""]
    source = os.environ if env is None else env
    raw = str(source.get("PATHEXT", ".COM;.EXE;.BAT;.CMD"))
    exts = [ext.lower() for ext in raw.split(";") if ext]
    if Path(name).suffix and Path(name).suffix.lower() in exts:
        return [""]
    return [""] + exts


def _inside(path: Path, root: Path | None) -> bool:
    if root is None:
        return False
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def resolve_binary(
    name: str,
    *,
    workspace: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> str | None:
    """Return an absolute executable path, or ``None`` when unsafe/missing.

    ``workspace`` is rejected as a location. Relative PATH entries and the
    current directory are never searched.
    """

    if not name:
        return None
    root = Path(workspace) if workspace is not None else None
    raw = Path(name)
    if raw.is_absolute():
        candidates = [raw]
    elif os.sep in name or (os.altsep and os.altsep in name):
        return None
    else:
        candidates = []
        for directory in _path_entries(env):
            for ext in _extensions(name, env):
                candidates.append(directory / f"{name}{ext}")
    for candidate in candidates:
        try:
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
        except OSError:
            continue
        if _inside(resolved, root):
            continue
        return str(resolved)
    return None

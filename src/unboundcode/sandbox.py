"""C1: OS-level filesystem sandbox for shell commands.

On Linux the shell runs under bubblewrap (bwrap) when it is installed and
usable. On macOS it runs under sandbox-exec. The workspace and common caches
are writable; toolchains are read-only. Other home files (SSH keys,
~/.unboundcode/.credentials, dotfiles) are hidden from the shell.

Per-project exceptions live only in ~/.unboundcode/sandbox.json, never in the
repository. When no sandbox backend is available, the caller gets one warning
line and the existing permission gate still applies.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner

_WARNED = False


def rules_path() -> Path:
    return Path.home() / ".unboundcode" / "sandbox.json"


def _read_rules() -> dict[str, Any]:
    try:
        data = json.loads(rules_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_rules(data: dict[str, Any]) -> None:
    path = rules_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(path.parent)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, path)


def _project_key(project_path: str | Path) -> str:
    return str(Path(project_path).resolve())


def project_rules(project_path: str | Path) -> dict[str, list[str]]:
    """Return {allow_read: [...], allow_write: [...]} for one project."""

    projects = _read_rules().get("projects")
    if not isinstance(projects, dict):
        return {"allow_read": [], "allow_write": []}
    entry = projects.get(_project_key(project_path))
    if not isinstance(entry, dict):
        return {"allow_read": [], "allow_write": []}
    return {
        "allow_read": [str(item) for item in entry.get("allow_read", []) if item],
        "allow_write": [str(item) for item in entry.get("allow_write", []) if item],
    }


def allow_path_for_project(
    project_path: str | Path, target: str | Path, *, write: bool = True
) -> None:
    """Add one path exception for this project in user-scope sandbox.json."""

    resolved = str(Path(target).expanduser().resolve())
    data = _read_rules()
    projects = data.setdefault("projects", {})
    if not isinstance(projects, dict):
        projects = {}
        data["projects"] = projects
    key = _project_key(project_path)
    entry = projects.setdefault(key, {"allow_read": [], "allow_write": []})
    bucket = "allow_write" if write else "allow_read"
    values = [str(item) for item in entry.get(bucket, []) if item]
    if resolved not in values:
        values.append(resolved)
    entry[bucket] = values
    _write_rules(data)


def _candidate_toolchain_paths() -> list[Path]:
    home = Path.home()
    return [
        home / ".nvm",
        home / ".pyenv",
        home / ".cargo",
        home / ".rustup",
        home / ".local" / "share" / "uv",
        home / "go",
        home / ".local" / "bin",
    ]


def _candidate_cache_paths() -> list[Path]:
    home = Path.home()
    return [
        home / ".cache",
        home / ".npm",
        home / ".config" / "pip",
        home / ".local" / "share" / "pnpm",
    ]


def _credential_paths() -> list[Path]:
    """Credential stores hidden even when the workspace is the home folder."""

    home = Path.home()
    return _existing(
        [
            home / ".ssh",
            home / ".gnupg",
            home / ".aws",
            home / ".azure",
            home / ".config" / "gcloud",
            home / ".config" / "gh",
            home / ".docker",
            home / ".kube",
            home / ".unboundcode",
            home / ".npmrc",
            home / ".pypirc",
            home / ".netrc",
        ]
    )


def _existing(paths: list[Path]) -> list[Path]:
    result: list[Path] = []
    for path in paths:
        try:
            resolved = path.expanduser().resolve()
        except OSError:
            continue
        if resolved.exists() and resolved not in result:
            result.append(resolved)
    return result


def _writable_paths(project: Path) -> list[Path]:
    paths = [project, *_candidate_cache_paths()]
    temp = Path(tempfile.gettempdir())
    paths.append(temp)
    for item in project_rules(project)["allow_write"]:
        paths.append(Path(item).expanduser())
    return _existing(paths)


def _read_only_paths(project: Path) -> list[Path]:
    paths = [*_candidate_toolchain_paths()]
    for item in project_rules(project)["allow_read"]:
        paths.append(Path(item).expanduser())
    return _existing(paths)


def _resolve_tool(name: str, workspace: Path) -> str | None:
    try:
        from unboundcode.binaries import resolve_binary

        return resolve_binary(name, workspace=workspace)
    except Exception:  # noqa: BLE001 - treat as unavailable
        return None


_BWRAP_OK: dict[str, bool] = {}
_SANDEXEC_OK: dict[str, bool] = {}
_SANDEXEC_PROFILE_OK: dict[str, bool] = {}


def _bwrap_usable(binary: str) -> bool:
    if binary in _BWRAP_OK:
        return _BWRAP_OK[binary]
    try:
        completed = subprocess.run(
            [binary, "--ro-bind", "/", "/", "/bin/true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        ok = completed.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _BWRAP_OK[binary] = ok
    return ok


def _sandbox_exec_usable(binary: str) -> bool:
    if binary in _SANDEXEC_OK:
        return _SANDEXEC_OK[binary]
    try:
        completed = subprocess.run(
            [binary, "-p", "(version 1)(allow default)", "/usr/bin/true"],
            capture_output=True,
            timeout=5,
            check=False,
        )
        ok = completed.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _SANDEXEC_OK[binary] = ok
    return ok


def _sandbox_profile_usable(binary: str, profile: str) -> bool:
    """Probe the real profile with the shell and Python used by tools."""
    key = f"{binary}\0{profile}"
    if key in _SANDEXEC_PROFILE_OK:
        return _SANDEXEC_PROFILE_OK[key]
    probe = f"{shlex.quote(sys.executable)} -c pass"
    try:
        completed = subprocess.run(
            [binary, "-p", profile, "/bin/sh", "-c", probe],
            capture_output=True,
            timeout=2,
            check=False,
        )
        ok = completed.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _SANDEXEC_PROFILE_OK[key] = ok
    return ok


def _linux_command(command: str, project: Path) -> tuple[str | None, str | None]:
    binary = _resolve_tool("bwrap", project)
    if not binary or not _bwrap_usable(binary):
        return None, None
    home = Path.home().resolve()
    argv: list[str] = [
        binary,
        "--die-with-parent",
        "--new-session",
        "--ro-bind",
        "/",
        "/",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    # Hide the user's home directory; bind back only allowed paths.
    try:
        home.relative_to(Path("/"))
        hide_home = str(home) != "/" and home != Path("/root")
    except ValueError:
        hide_home = False
    if hide_home:
        argv.extend(["--tmpfs", str(home)])
        parents: set[Path] = set()
        for path in [project, *_writable_paths(project), *_read_only_paths(project)]:
            try:
                rel = path.relative_to(home)
            except ValueError:
                continue
            if not path.is_dir():
                rel = rel.parent
            current = home
            for part in rel.parts:
                current = current / part
                parents.add(current)
        for path in sorted(parents, key=lambda item: len(item.parts)):
            argv.extend(["--dir", str(path)])
    for path in [project, *_writable_paths(project)]:
        argv.extend(["--bind", str(path), str(path)])
    for path in _read_only_paths(project):
        argv.extend(["--ro-bind", str(path), str(path)])
    # C1/N11: hide credential stores after all binds, including when the
    # workspace itself is the home directory.
    for path in _credential_paths():
        if path.is_dir():
            argv.extend(["--tmpfs", str(path)])
        else:
            argv.extend(["--ro-bind", "/dev/null", str(path)])
    argv.extend(["/bin/sh", "-c", command])
    return shlex.join(argv), None


def _macos_command(command: str, project: Path) -> tuple[str | None, str | None]:
    binary = _resolve_tool("sandbox-exec", project)
    if not binary or not _sandbox_exec_usable(binary):
        return None, None
    read_paths = [
        "/usr",
        "/bin",
        "/sbin",
        "/System",
        "/Library",
        "/private/etc",
        "/opt/homebrew",
        "/usr/local",
        "/dev",
        str(project),
        *_read_only_paths(project),
        *_writable_paths(project),
    ]
    write_paths = [str(project), *_writable_paths(project), "/dev"]
    temp = Path(tempfile.gettempdir()).resolve()
    read_paths.append(str(temp))
    write_paths.append(str(temp))
    if str(temp).startswith("/var/"):
        private_temp = "/private" + str(temp)
        read_paths.append(private_temp)
        write_paths.append(private_temp)
    read_paths.extend(["/private/tmp", "/private/var/folders"])
    write_paths.extend(["/private/tmp", "/private/var/folders"])

    def _quote(path: str | Path) -> str:
        text = str(path)
        return text.replace("\\", "\\\\").replace('"', '\\"')

    def _subpaths(paths: list[str | Path]) -> str:
        seen: list[str] = []
        for item in paths:
            text = str(item)
            if text not in seen:
                seen.append(text)
        return " ".join(f'(subpath "{_quote(item)}")' for item in seen)

    deny_rules = []
    for path in _credential_paths():
        quoted = _quote(str(path))
        if path.is_dir():
            deny_rules.append(f'(deny file-read* file-write* (subpath "{quoted}"))')
        else:
            deny_rules.append(f'(deny file-read* file-write* (literal "{quoted}"))')
    home = Path.home().resolve()
    home_rule = ""
    if str(home) != "/":
        home_rule = f'(deny file-read* (subpath "{_quote(str(home))}"))'
    # Recent macOS aborts Apple-signed binaries under a deny-default profile
    # with narrow read paths, before main() runs. Allow reads globally, hide
    # the home directory, then re-open only the allowed workspace/toolchain
    # paths. SBPL rules are last-match-wins.
    profile = (
        "(version 1)"
        "(deny default)"
        "(allow process*)"
        "(allow process-info*)"
        "(allow network*)"
        "(allow mach*)"
        "(allow ipc*)"
        "(allow sysctl*)"
        "(allow signal)"
        "(allow file-map-executable)"
        "(allow file-read*)"
        + home_rule
        + "(allow file-read-metadata)"
        + f"(allow file-read* {_subpaths(read_paths)})"
        + f"(allow file-write* {_subpaths(write_paths)})"
        + "".join(deny_rules)
    )
    if not _sandbox_profile_usable(binary, profile):
        return None, None
    argv = [binary, "-p", profile, "/bin/sh", "-c", command]
    return shlex.join(argv), None


def wrap_shell_command(
    command: str, project_path: str | Path
) -> tuple[str, str | None]:
    """Wrap a shell command in the OS sandbox.

    Returns (command_to_run, warning). The warning is printed once per process
    when the platform has no usable sandbox backend. The caller must still
    apply the ordinary permission gate.
    """

    global _WARNED
    if os.environ.get("UNBOUNDCODE_DISABLE_SANDBOX") == "1":
        return command, None
    project = Path(project_path).expanduser().resolve()
    wrapped: str | None = None
    if os.name != "nt" and os.uname().sysname == "Linux":
        wrapped, _ = _linux_command(command, project)
    elif os.name != "nt" and os.uname().sysname == "Darwin":
        wrapped, _ = _macos_command(command, project)
    if wrapped is not None:
        return wrapped, None
    if _WARNED:
        return command, None
    _WARNED = True
    if os.name == "nt":
        reason = "Windows has no supported filesystem sandbox backend here"
    else:
        reason = "bubblewrap/sandbox-exec is not installed or cannot start"
    return command, (
        f"Warning: OS sandbox is not available ({reason}). "
        "The command runs with the permission gate only."
    )

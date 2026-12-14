#!/usr/bin/env python3
"""Build the dashboard and copy the static export into the Python package."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_UI = ROOT / "web-ui"
STATIC = ROOT / "src" / "unboundcode" / "web" / "static"


def npm_command() -> list[str]:
    npm = shutil.which("npm")
    if not npm:
        raise SystemExit("npm is required to build the dashboard")
    if os.name == "nt" and npm.lower().endswith((".cmd", ".bat")):
        return ["cmd", "/c", npm]
    return [npm]


def run(args: list[str], *, cwd: Path) -> None:
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=cwd, check=True)


def main() -> int:
    if not WEB_UI.is_dir():
        raise SystemExit(f"web-ui directory not found at {WEB_UI}")

    npm = npm_command()
    if not (WEB_UI / "node_modules").is_dir():
        run([*npm, "ci" if (WEB_UI / "package-lock.json").exists() else "install"], cwd=WEB_UI)

    run([*npm, "run", "build"], cwd=WEB_UI)
    out = WEB_UI / "out"
    if not (out / "index.html").is_file():
        raise SystemExit(f"build did not produce {out / 'index.html'}")

    if STATIC.exists():
        shutil.rmtree(STATIC)
    shutil.copytree(out, STATIC)
    (STATIC / ".gitkeep").touch()
    print(f"dashboard export copied to {STATIC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

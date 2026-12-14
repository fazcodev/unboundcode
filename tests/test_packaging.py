"""Wheel packaging: the bundled embedder ships and no file exceeds PyPI's limit."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = "unboundcode/model_data/bge-small-en-v1.5"
REQUIRED_MODEL_FILES = ("model_int8.onnx", "manifest.json", "tokenizer.json")
MAX_WHEEL_FILE_BYTES = 100 * 1024 * 1024


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the wheel once; the test must prove the real artifact."""

    out = tmp_path_factory.mktemp("wheel")
    command = [sys.executable, "-m", "build", "--wheel"]
    if importlib.util.find_spec("hatchling") is not None:
        # The backend is available, so the build needs no isolated environment
        # (and no network) to resolve it.
        command.append("--no-isolation")
    command += ["--outdir", str(out)]
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.fail(
            "wheel build failed:\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    wheels = sorted(out.glob("unboundcode-*.whl"))
    assert wheels, "the build produced no wheel"
    return wheels[-1]


def test_wheel_contains_the_dashboard_export(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert "unboundcode/web/static/index.html" in names


def test_wheel_ships_the_bundled_model(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        missing = [
            f"{MODEL_DIR}/{name}"
            for name in REQUIRED_MODEL_FILES
            if f"{MODEL_DIR}/{name}" not in names
        ]
        assert not missing, f"wheel is missing {missing}"


def test_wheel_files_fit_the_pypi_limit(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        oversized = [
            (info.filename, info.file_size)
            for info in archive.infolist()
            if info.file_size >= MAX_WHEEL_FILE_BYTES
        ]
    assert not oversized, f"files at or above 100 MB: {oversized}"

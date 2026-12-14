"""One preferred worker owner, decided by an operating-system lock."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from unboundcode.service import worker_lock

_HOLDER = """
import sys, time
from pathlib import Path
from unboundcode.service import worker_lock
worker_lock.acquire_worker("cli", path=Path(sys.argv[1]))
print("locked", flush=True)
time.sleep(60)
"""


def _write(path: Path, body: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def test_second_owner_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "worker.lock"
    first = worker_lock.acquire_worker("web", path=path)
    assert first["owner"] == "web"
    with pytest.raises(worker_lock.WorkerAlreadyRunning):
        worker_lock.acquire_worker("daemon", path=path)

    current = worker_lock.current_owner(path)
    assert current is not None
    assert current["owner"] == "web"


def test_release_allows_a_new_owner(tmp_path: Path) -> None:
    path = tmp_path / "worker.lock"
    worker_lock.acquire_worker("web", path=path)
    worker_lock.release_worker("web", path=path)
    assert worker_lock.current_owner(path) is None
    acquired = worker_lock.acquire_worker("daemon", path=path)
    assert acquired["owner"] == "daemon"


def test_record_left_by_a_dead_program_is_not_an_owner(tmp_path: Path) -> None:
    path = tmp_path / "worker.lock"
    _write(
        path,
        {
            "owner": "cli",
            "pid": 999_999_999,
            "host": socket.gethostname(),
            "process_started_at": None,
        },
    )
    assert worker_lock.current_owner(path) is None
    acquired = worker_lock.acquire_worker("web", path=path)
    assert acquired["owner"] == "web"


def test_live_owner_in_another_process_is_not_stolen_and_crash_frees_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "worker.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        current = worker_lock.current_owner(path)
        assert current is not None
        assert current["owner"] == "cli"
        with pytest.raises(worker_lock.WorkerAlreadyRunning):
            worker_lock.acquire_worker("web", path=path)
    finally:
        holder.kill()
        holder.wait()

    # The operating system releases the lock once the holder's handles are cleaned up.
    deadline = time.monotonic() + 5
    while worker_lock.current_owner(path) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    assert worker_lock.current_owner(path) is None
    assert worker_lock.acquire_worker("web", path=path)["owner"] == "web"


def test_reused_pid_in_a_record_does_not_hold_the_lock(tmp_path: Path) -> None:
    path = tmp_path / "worker.lock"
    _write(
        path,
        {
            "owner": "cli",
            "pid": os.getpid(),
            "host": socket.gethostname(),
            "process_started_at": 1.0,
        },
    )
    assert worker_lock.current_owner(path) is None
    acquired = worker_lock.acquire_worker("web", path=path)
    assert acquired["owner"] == "web"


def test_release_never_frees_a_lock_this_process_did_not_take(tmp_path: Path) -> None:
    path = tmp_path / "worker.lock"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "locked"
        worker_lock.release_worker("cli", path=path)
        current = worker_lock.current_owner(path)
        assert current is not None and current["owner"] == "cli"
    finally:
        holder.kill()
        holder.wait()

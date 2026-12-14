"""Ctrl+C must not leave a prompt reader holding the process open."""

from __future__ import annotations

import asyncio
import threading
import time

from unboundcode.cli import _await_daemon_thread


def test_cancelled_idle_read_does_not_block_shutdown() -> None:
    started = threading.Event()
    release = threading.Event()

    def blocking_reader() -> str:
        started.set()
        release.wait(2.0)
        return "late"

    async def scenario() -> None:
        task = asyncio.create_task(_await_daemon_thread(blocking_reader))
        while not started.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    began = time.monotonic()
    try:
        asyncio.run(scenario())
    finally:
        release.set()
    # A default-executor thread would be joined by asyncio.run and wait for
    # release.wait() to time out; the daemon reader must not block shutdown.
    assert time.monotonic() - began < 1.0

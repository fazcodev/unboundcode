"""Daemon supervision, restart policy, instance lock, and bounded logs.

``unboundcode agent start`` starts this module as a detached process. It owns
one daemon child, applies the restart policy, and stops cleanly when the stop
file appears. The dashboard talks to this supervisor instead of constructing an
``AgentDaemon`` in the server process.

The pid alone is never trusted: state records the child's process start time,
so a recycled PID is detected instead of being killed.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from unboundcode.auth.file_security import restrict_dir_to_owner, restrict_to_owner
from unboundcode.service.worker_lock import acquire_worker, release_worker
from unboundcode.worktrees.lock import pid_alive, process_start_time

STATE_DIR = Path.home() / ".unboundcode" / "daemon"
LOG_DIR = Path.home() / ".unboundcode" / "logs"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 2
RESTART_WINDOW_SECONDS = 10 * 60
MAX_RESTARTS = 5
BACKOFFS = (1, 2, 5, 10, 30)
EXIT_WORKER_BUSY = 3
STOP_GRACE_SECONDS = 30


def _stop_grace_seconds() -> float:
    """Configured grace before a stopped daemon is terminated."""

    try:
        from unboundcode.config import get_settings

        return max(1.0, float(get_settings().service.stop_grace_seconds))
    except Exception:  # noqa: BLE001 - a broken config must not block a stop
        return float(STOP_GRACE_SECONDS)


class DaemonAlreadyRunning(RuntimeError):
    code = "DAEMON_ALREADY_RUNNING"

    def __init__(self, status: dict[str, Any] | None = None):
        self.status = status or {}
        super().__init__(
            f"Agent daemon is already {self.status.get('state', 'running')}"
        )


class DaemonStartError(RuntimeError):
    code = "DAEMON_START_FAILED"


class RestartPolicy:
    """Five restarts in ten minutes, with capped backoff."""

    def __init__(
        self,
        *,
        max_restarts: int = MAX_RESTARTS,
        window_seconds: float = RESTART_WINDOW_SECONDS,
        backoffs: tuple[float, ...] = BACKOFFS,
        clock=time.monotonic,
    ) -> None:
        self.max_restarts = max_restarts
        self.window_seconds = window_seconds
        self.backoffs = backoffs
        self.clock = clock
        self.failures: list[float] = []

    def record_failure(self) -> float | None:
        """Record an exit and return the next delay, or ``None`` when failed."""

        now = self.clock()
        self.failures = [
            stamp for stamp in self.failures if now - stamp <= self.window_seconds
        ]
        self.failures.append(now)
        if len(self.failures) > self.max_restarts:
            return None
        return self.backoffs[min(len(self.failures) - 1, len(self.backoffs) - 1)]

    def seconds_until_retry(self) -> float:
        """Seconds until the oldest failure leaves the window."""

        if not self.failures:
            return 0.0
        elapsed = self.clock() - self.failures[0]
        return max(0.0, self.window_seconds - elapsed)

    def reset(self) -> None:
        """Forget the crash history after the window has elapsed."""

        self.failures.clear()

    @property
    def restarts(self) -> int:
        return max(0, len(self.failures) - 1)


class RotatingLog:
    """Append to a log, rotating at ``max_bytes`` with a fixed number of files."""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = LOG_MAX_BYTES,
        backups: int = LOG_BACKUPS,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max_bytes
        self.backups = backups
        self._lock = threading.Lock()

    def _rotate(self) -> None:
        for index in range(self.backups, 0, -1):
            source = self.path if index == 1 else self.path.with_name(
                f"{self.path.name}.{index - 1}"
            )
            target = self.path.with_name(f"{self.path.name}.{index}")
            if source.exists():
                try:
                    if target.exists():
                        target.unlink()
                    source.rename(target)
                except OSError:
                    pass

    def write(self, text: str) -> None:
        if not text:
            return
        # Known secret shapes never reach the log file, and one long line must
        # not grow the log without bound. Imported here because the memstore
        # package pulls in the whole memory service.
        from unboundcode.memstore.secrets import redact

        for line in text.rstrip("\r\n").splitlines() or [""]:
            message = redact(line)
            if len(message) > 500:
                message = message[:500]
            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "message": message,
            }
            payload = json.dumps(record, ensure_ascii=False) + "\n"
            with self._lock:
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    restrict_dir_to_owner(self.path.parent)
                    if (
                        self.path.exists()
                        and self.path.stat().st_size >= self.max_bytes
                    ):
                        self._rotate()
                    with open(self.path, "a", encoding="utf-8") as stream:
                        stream.write(payload)
                except OSError:
                    pass


def _state_path() -> Path:
    return STATE_DIR / "state.json"


def _stop_path() -> Path:
    return STATE_DIR / "stop"


def _pid_path() -> Path:
    return STATE_DIR / "daemon.pid"


def _foreground_path() -> Path:
    return STATE_DIR / "foreground.json"


def _lock_path() -> Path:
    return Path.home() / ".unboundcode" / "daemon.lock"


def read_state() -> dict[str, Any] | None:
    try:
        body = json.loads(_state_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def _write_state(body: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(STATE_DIR)
    temporary = STATE_DIR / f"state.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, _state_path())


def _read_pid_file() -> int | None:
    try:
        text = _pid_path().read_text(encoding="utf-8").strip()
        return int(text.split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _clear_pid_file(pid: int | None = None) -> None:
    current = _read_pid_file()
    if pid is not None and current is not None and current != pid:
        return
    try:
        _pid_path().unlink()
    except OSError:
        pass


def _read_foreground() -> dict[str, Any] | None:
    try:
        body = json.loads(_foreground_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return body if isinstance(body, dict) else None


def write_foreground(
    pid: int, started_at: float | None, project_path: str | Path
) -> None:
    """Record a foreground daemon so status and stop can verify it."""

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    restrict_dir_to_owner(STATE_DIR)
    body = {
        "pid": int(pid),
        "started_at": started_at,
        "project_path": str(project_path),
        "updated_at": time.time(),
    }
    temporary = STATE_DIR / f"foreground.{pid}.tmp"
    temporary.write_text(json.dumps(body, indent=2), encoding="utf-8")
    restrict_to_owner(temporary)
    os.replace(temporary, _foreground_path())


def clear_foreground(pid: int | None = None) -> None:
    record = _read_foreground()
    if pid is not None and record and int(record.get("pid") or 0) != pid:
        return
    try:
        _foreground_path().unlink()
    except OSError:
        pass


def _same_process(pid: int, started_at: Any) -> bool:
    """True only when the live PID still has the recorded start time."""

    if not pid_alive(pid):
        return False
    if started_at is None:
        # A PID without a start time is not a safe identity for signalling.
        return False
    try:
        expected = float(started_at)
    except (TypeError, ValueError):
        return False
    actual = process_start_time(pid)
    return actual is not None and abs(actual - expected) <= 0.01


def _terminate(pid: int) -> bool:
    """Terminate a process we recorded, on every platform."""

    if not pid_alive(pid):
        return True
    if sys.platform == "win32":  # pragma: no cover - Windows
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if not handle:
            return False
        try:
            return bool(kernel32.TerminateProcess(handle, 1))
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, signal.SIGTERM)
        return True
    except OSError:
        return False


def _adopt_daemon_pid(state: dict[str, Any], proc: subprocess.Popen, spawned_at: float) -> bool:
    """Record the real daemon PID once the daemon has written its PID file.

    On Windows a venv's ``python.exe`` is a launcher that starts the real
    interpreter as a child, so ``proc.pid`` is the launcher. The daemon writes
    its own PID to ``daemon.pid``; that PID is accepted only when the process
    started after this spawn, which rules out a stale file or a reused PID.
    """

    try:
        real = int(_pid_path().read_text(encoding="utf-8").strip().split()[0])
    except (OSError, ValueError, IndexError):
        return False
    if real == proc.pid:
        state.update(daemon_pid=real, daemon_started_at=process_start_time(real))
        return True
    if not pid_alive(real):
        return False
    started = process_start_time(real)
    if started is None or started < spawned_at - 2:
        return False
    state.update(daemon_pid=real, daemon_started_at=started)
    return True


def _spawn_detached(argv: list[str]) -> subprocess.Popen:
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":  # pragma: no cover - Windows
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(argv, **kwargs)


def daemon_command(project_path: Path) -> list[str]:
    """The daemon is an argv, never generated Python source."""

    return [
        sys.executable,
        "-m",
        "unboundcode.autonomous.daemon",
        "--project",
        str(Path(project_path)),
        "--supervised",
    ]


class DaemonSupervisor:
    """Start, stop, inspect, and supervise the daemon process."""

    def __init__(self, project_path: str | Path | None = None) -> None:
        self.project_path = Path(project_path or Path.cwd()).resolve()

    # ── Status ─────────────────────────────────────────────────────────

    def status(self) -> dict[str, Any]:
        state = read_state() or {}
        recorded = state.get("daemon_pid")
        foreground = False
        # The supervisor records the daemon PID and its start time together. A
        # recorded PID counts only while that start time still matches, so a
        # reused PID is never treated as the daemon.
        if isinstance(recorded, int):
            pid = recorded
            running = _same_process(pid, state.get("daemon_started_at"))
        else:
            pid = None
            running = False

        recorded_running = bool(
            isinstance(recorded, int)
            and _same_process(recorded, state.get("daemon_started_at"))
        )
        if not running:
            # A foreground daemon writes its own verified record; it has no
            # supervisor and must still be reported truthfully. Check it even
            # when an old supervisor left a stale daemon_pid behind.
            record = _read_foreground()
            if record is not None and _same_process(
                int(record.get("pid") or 0), record.get("started_at")
            ):
                pid = int(record["pid"])
                running = True
                foreground = True
            elif record is not None:
                clear_foreground()
                if not isinstance(recorded, int):
                    pid = None
        mismatched = bool(
            isinstance(recorded, int) and pid_alive(recorded) and not recorded_running
        )

        supervisor_pid = state.get("supervisor_pid")
        supervisor_started = state.get("supervisor_started_at")
        supervisor_running = bool(
            supervisor_pid
            and pid_alive(int(supervisor_pid))
            and (
                supervisor_started is None
                or _same_process(int(supervisor_pid), supervisor_started)
            )
        )

        current_state = str(state.get("state") or "stopped")
        if running and foreground:
            current_state = "running"
        if not running and (
            mismatched
            or (
                current_state in ("running", "starting", "backoff")
                and not supervisor_running
            )
        ):
            # The supervisor owns restart/backoff. Only a missing supervisor
            # means the recorded state is genuinely stale.
            current_state = "failed"
            state = {
                **state,
                "state": current_state,
                "last_error": state.get("last_error") or "daemon exited",
                "updated_at": time.time(),
            }
            try:
                _write_state(state)
                _clear_pid_file(int(pid) if pid else None)
            except OSError:
                pass

        return {
            "state": current_state,
            "running": running,
            "pid": int(pid) if running and pid else None,
            "supervisor_pid": int(supervisor_pid) if supervisor_running else None,
            "restarts": int(state.get("restarts") or 0),
            "last_error": (state.get("last_error") or "")[:500] or None,
            "retry_at": state.get("retry_at"),
            "foreground": foreground,
            "project_path": state.get("project_path") or str(self.project_path),
            "log_path": str(state.get("log_path") or (LOG_DIR / "daemon.log")),
            "updated_at": state.get("updated_at"),
        }

    # ── Start / stop ───────────────────────────────────────────────────

    def start(self) -> dict[str, Any]:
        current = self.status()
        if (
            current["running"]
            or current["state"] in ("starting", "backoff")
            or current.get("supervisor_pid")
        ):
            raise DaemonAlreadyRunning(current)
        # The lock, not the state file, is the single-instance guarantee. A
        # supervisor spawned in the window before it writes state must not be
        # joined by a second one whose child would only exit WORKER_BUSY.
        from unboundcode.service.worker_lock import current_owner

        holder = current_owner(_lock_path())
        if holder is not None:
            raise DaemonAlreadyRunning({**holder, "state": "running"})
        try:
            _stop_path().unlink()
        except OSError:
            pass
        proc = _spawn_detached(
            [
                sys.executable,
                "-m",
                "unboundcode.service.supervisor",
                "--project",
                str(self.project_path),
            ]
        )
        return {
            "started": True,
            "supervisor_pid": proc.pid,
            "state": "starting",
            "project_path": str(self.project_path),
        }

    def request_stop(self) -> bool:
        """Write a stop request without waiting for the daemon to exit.

        A chat command handled *inside* the daemon cannot call :meth:`stop`:
        that would block the event loop the watcher needs and then terminate
        the calling process. It only records the request.
        """

        STATE_DIR.mkdir(parents=True, exist_ok=True)
        restrict_dir_to_owner(STATE_DIR)
        try:
            _stop_path().write_text(str(time.time()), encoding="utf-8")
            restrict_to_owner(_stop_path())
            return True
        except OSError:
            return False

    def stop(self, *, timeout: float | None = None) -> dict[str, Any]:
        if not self.request_stop():
            raise DaemonStartError(
                "could not write ~/.unboundcode/daemon/stop"
            )
        if timeout is None:
            # Let the supervisor apply the full grace before giving up on it.
            timeout = _stop_grace_seconds() + 5.0
        deadline = time.monotonic() + max(0.0, timeout)
        while time.monotonic() < deadline:
            current = self.status()
            if not current["running"] and not current["supervisor_pid"]:
                return {"stopped": True, **current}
            time.sleep(0.25)

        state = read_state() or {}
        killed = False
        pid = state.get("daemon_pid")
        if isinstance(pid, int) and _same_process(pid, state.get("daemon_started_at")):
            # Last resort, and only for a PID whose start time matches the
            # process this supervisor recorded.
            _terminate(pid)
            _clear_pid_file(pid)
            killed = True
        foreground_record = _read_foreground()
        if foreground_record is not None and _same_process(
            int(foreground_record.get("pid") or 0),
            foreground_record.get("started_at"),
        ):
            _terminate(int(foreground_record["pid"]))
            clear_foreground(int(foreground_record["pid"]))
            killed = True
        supervisor_pid = state.get("supervisor_pid")
        if isinstance(supervisor_pid, int) and _same_process(
            supervisor_pid, state.get("supervisor_started_at")
        ):
            _terminate(supervisor_pid)
            killed = True
        for _ in range(20):
            current = self.status()
            if not current["running"] and not current["supervisor_pid"]:
                break
            time.sleep(0.1)
        current = self.status()
        return {
            "stopped": not current["running"] and not current["supervisor_pid"],
            "forced": killed,
            **current,
        }

    # ── Supervise (this process is the supervisor) ─────────────────────

    def supervise(self) -> int:
        try:
            supervisor_record = acquire_worker(
                "daemon-supervisor", path=_lock_path()
            )
        except Exception as error:
            raise DaemonAlreadyRunning({"state": "running", "error": str(error)}) from error

        restarting = RestartPolicy()
        log_path = LOG_DIR / "daemon.log"
        event_log = RotatingLog(log_path)
        stderr_log = RotatingLog(LOG_DIR / "daemon.err.log")
        stop = threading.Event()

        def _signal(_signum, _frame):
            stop.set()

        for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
            if sig is None:
                continue
            try:
                signal.signal(sig, _signal)
            except (OSError, ValueError):
                pass

        try:
            _stop_path().unlink()
        except OSError:
            pass

        state: dict[str, Any] = {
            "state": "starting",
            "project_path": str(self.project_path),
            "supervisor_pid": os.getpid(),
            "supervisor_started_at": process_start_time(os.getpid()),
            "daemon_pid": None,
            "restarts": 0,
            "last_error": None,
            "log_path": str(log_path),
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        _write_state(state)
        event_log.write(f"supervisor started for {self.project_path}")

        try:
            while not stop.is_set():
                if _stop_path().exists():
                    stop.set()
                    break

                state.update(state="starting", updated_at=time.time())
                _write_state(state)
                spawned_at = time.time()
                try:
                    # Normal output is discarded entirely; only stderr is
                    # saved, because it carries failures. Detach the child
                    # from the supervisor's console/process group as the plan
                    # requires, while keeping the stderr pipe.
                    spawn_kwargs: dict[str, Any] = {}
                    if sys.platform == "win32":  # pragma: no cover - Windows
                        spawn_kwargs["creationflags"] = (
                            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                            | getattr(
                                subprocess,
                                "CREATE_NEW_PROCESS_GROUP",
                                0x00000200,
                            )
                        )
                    else:
                        spawn_kwargs["start_new_session"] = True
                    proc = subprocess.Popen(
                        daemon_command(self.project_path),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                        **spawn_kwargs,
                    )
                except OSError as error:
                    state.update(
                        state="failed",
                        last_error=f"could not start daemon: {error}",
                        updated_at=time.time(),
                    )
                    _write_state(state)
                    event_log.write(state["last_error"])
                    return 1

                threading.Thread(
                    target=_pump,
                    args=(proc.stderr, stderr_log),
                    daemon=True,
                ).start()

                state.update(
                    state="running",
                    daemon_pid=proc.pid,
                    daemon_started_at=process_start_time(proc.pid),
                    updated_at=time.time(),
                )
                _write_state(state)
                event_log.write(f"daemon started (pid {proc.pid})")

                adopted = False
                while proc.poll() is None:
                    if stop.is_set() or _stop_path().exists():
                        stop.set()
                        break
                    if not adopted:
                        adopted = _adopt_daemon_pid(state, proc, spawned_at)
                        if adopted:
                            _write_state(state)
                            event_log.write(f"daemon pid recorded ({state['daemon_pid']})")
                    time.sleep(0.25)

                if stop.is_set():
                    forced = False
                    # The stop file is a request, not a kill. The daemon polls
                    # it, sends its shutdown notification, releases the worker
                    # lock, and exits; terminate only after that grace period.
                    try:
                        proc.wait(timeout=_stop_grace_seconds())
                    except subprocess.TimeoutExpired:
                        forced = True
                        _terminate(proc.pid)
                        real_pid = state.get("daemon_pid")
                        if isinstance(real_pid, int) and real_pid != proc.pid:
                            _terminate(real_pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            pass
                    state.update(
                        state="stopped",
                        last_error=None,
                        updated_at=time.time(),
                    )
                    event_log.write(
                        "daemon terminated" if forced else "daemon stopped"
                    )
                    break

                code = proc.returncode
                event_log.write(f"daemon exited with code {code}")
                if code == EXIT_WORKER_BUSY:
                    state.update(
                        state="failed",
                        last_error=(
                            "another process owns the memory worker; "
                            "start the dashboard or stop it first"
                        ),
                        updated_at=time.time(),
                    )
                    _write_state(state)
                    break

                delay = restarting.record_failure()
                if delay is None:
                    # Crash loop: stay alive, wait for the oldest failure to
                    # leave the window, then try again. The supervisor still
                    # owns the lock, so a second start cannot race this retry.
                    retry_in = restarting.seconds_until_retry()
                    state.update(
                        state="failed",
                        restarts=restarting.restarts,
                        last_error=(
                            f"daemon exited {MAX_RESTARTS + 1} times in "
                            f"{RESTART_WINDOW_SECONDS // 60} minutes; "
                            f"retrying in {int(retry_in)}s"
                        ),
                        retry_at=time.time() + retry_in,
                        updated_at=time.time(),
                    )
                    _write_state(state)
                    event_log.write(state["last_error"])
                    deadline = time.monotonic() + retry_in
                    while time.monotonic() < deadline and not stop.is_set():
                        if _stop_path().exists():
                            stop.set()
                        time.sleep(0.25)
                    if stop.is_set():
                        state.update(
                            state="stopped",
                            retry_at=None,
                            updated_at=time.time(),
                        )
                        _write_state(state)
                        break
                    restarting.reset()
                    state.update(
                        state="starting",
                        restarts=0,
                        retry_at=None,
                        updated_at=time.time(),
                    )
                    _write_state(state)
                    event_log.write("crash window elapsed; retrying the daemon")
                    continue

                state.update(
                    state="backoff",
                    restarts=restarting.restarts,
                    last_error=f"daemon exited with code {code}",
                    updated_at=time.time(),
                )
                _write_state(state)
                event_log.write(f"restarting in {delay}s")
                deadline = time.monotonic() + delay
                while time.monotonic() < deadline and not stop.is_set():
                    if _stop_path().exists():
                        stop.set()
                    time.sleep(0.1)
            else:
                state.update(state="stopped", updated_at=time.time())
                _write_state(state)
        finally:
            _clear_pid_file()
            try:
                _stop_path().unlink()
            except OSError:
                pass
            release_worker(
                "daemon-supervisor",
                path=_lock_path(),
                pid=int(supervisor_record.get("pid") or 0),
            )
            # A worker-busy `failed` is terminal until the user acts, and a
            # crash-loop `failed` retries in the loop above. A normal stop ends
            # in `stopped`; do not erase a terminal failure, or the dashboard
            # would silently autostart beside it.
            if state.get("state") != "failed":
                state.update(state="stopped", updated_at=time.time())
            try:
                _write_state(state)
            except OSError:
                pass
            event_log.write("supervisor stopped")
        return 0


def _pump(stream: Any, log: RotatingLog) -> None:
    if stream is None:
        return
    try:
        for line in stream:
            log.write(line.rstrip("\n"))
    except (OSError, ValueError):
        return


def is_daemon_running() -> bool:
    return DaemonSupervisor().status()["running"]


def daemon_status() -> dict[str, Any]:
    return DaemonSupervisor().status()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="UnboundCode daemon supervisor")
    parser.add_argument("--project", default=str(Path.cwd()))
    args = parser.parse_args(argv)
    supervisor = DaemonSupervisor(args.project)
    try:
        return supervisor.supervise()
    except DaemonAlreadyRunning as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())

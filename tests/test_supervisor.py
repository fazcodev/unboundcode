"""Restart policy, bounded log rotation, stale PID handling, argv spawning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from unboundcode.config import MessagingConfig, ServiceConfig
from unboundcode.service import supervisor


def test_resolved_stop_and_chat_defaults() -> None:
    assert ServiceConfig().stop_grace_seconds == 30
    assert MessagingConfig().max_concurrent_replies == 3


def test_five_restarts_then_failed() -> None:
    now = [0.0]
    policy = supervisor.RestartPolicy(clock=lambda: now[0])
    delays = []
    for _ in range(5):
        delays.append(policy.record_failure())
    assert delays == [1, 2, 5, 10, 30]
    assert policy.restarts == 4
    assert policy.record_failure() is None


def test_restart_window_prunes_old_failures() -> None:
    now = [0.0]
    policy = supervisor.RestartPolicy(clock=lambda: now[0])
    for _ in range(5):
        policy.record_failure()
    now[0] = supervisor.RESTART_WINDOW_SECONDS + 1
    assert policy.record_failure() == 1


def test_log_rotation_keeps_bounded_files(tmp_path: Path) -> None:
    path = tmp_path / "daemon.log"
    log = supervisor.RotatingLog(path, max_bytes=32, backups=2)
    for index in range(10):
        log.write(f"line {index} " + "x" * 20)
    files = sorted(tmp_path.glob("daemon.log*"))
    assert path.exists()
    assert len(files) <= 3
    assert (tmp_path / "daemon.log.1").exists()


def test_log_lines_are_capped_and_redacted(tmp_path: Path) -> None:
    path = tmp_path / "daemon.err.log"
    log = supervisor.RotatingLog(path, max_bytes=10_000, backups=1)
    log.write("request failed with sk-proj-" + "A" * 40)
    log.write("x" * 900)
    records = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
    ]
    assert "sk-proj" not in records[0]["message"]
    assert "[REDACTED]" in records[0]["message"]
    assert len(records[1]["message"]) == 500


def test_stale_pid_is_failed_and_cleared(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "STATE_DIR", tmp_path)
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text("999999999", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "state": "running",
                "daemon_pid": 999_999_999,
                "supervisor_pid": None,
            }
        ),
        encoding="utf-8",
    )

    status = supervisor.DaemonSupervisor(tmp_path).status()
    assert status["running"] is False
    assert status["state"] == "failed"
    assert not pid_file.exists()
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    assert state["state"] == "failed"


def test_recycled_pid_is_failed_not_signalled(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "STATE_DIR", tmp_path)
    pid_file = tmp_path / "daemon.pid"
    pid_file.write_text("4242", encoding="utf-8")
    (tmp_path / "state.json").write_text(
        json.dumps(
            {
                "state": "running",
                "daemon_pid": 4242,
                "daemon_started_at": 100.0,
                "supervisor_pid": None,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(supervisor, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        supervisor, "process_start_time", lambda pid: 200.0
    )

    status = supervisor.DaemonSupervisor(tmp_path).status()
    assert status["running"] is False
    assert status["state"] == "failed"
    assert not pid_file.exists()


def test_foreground_record_is_reported_running(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "STATE_DIR", tmp_path)
    (tmp_path / "foreground.json").write_text(
        json.dumps(
            {"pid": 4242, "started_at": 100.0, "project_path": str(tmp_path)}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(supervisor, "pid_alive", lambda pid: True)
    monkeypatch.setattr(supervisor, "process_start_time", lambda pid: 100.0)

    status = supervisor.DaemonSupervisor(tmp_path).status()
    assert status["running"] is True
    assert status["state"] == "running"
    assert status["foreground"] is True
    assert status["pid"] == 4242


def test_stale_foreground_record_is_cleared(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(supervisor, "STATE_DIR", tmp_path)
    record = tmp_path / "foreground.json"
    record.write_text(
        json.dumps(
            {"pid": 4242, "started_at": 100.0, "project_path": str(tmp_path)}
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(supervisor, "pid_alive", lambda pid: False)

    status = supervisor.DaemonSupervisor(tmp_path).status()
    assert status["running"] is False
    assert status["foreground"] is False
    assert not record.exists()


def test_crash_loop_waits_out_the_window_then_resets() -> None:
    now = [0.0]
    policy = supervisor.RestartPolicy(clock=lambda: now[0])
    for _ in range(5):
        assert policy.record_failure() is not None
    assert policy.record_failure() is None
    assert policy.seconds_until_retry() == supervisor.RESTART_WINDOW_SECONDS
    now[0] = supervisor.RESTART_WINDOW_SECONDS + 0.5
    assert policy.seconds_until_retry() == 0.0
    policy.reset()
    assert policy.record_failure() == 1


def test_daemon_is_spawned_as_an_argv_not_generated_source(tmp_path: Path) -> None:
    command = supervisor.daemon_command(tmp_path)
    assert command[0] == sys.executable
    assert command[1:4] == ["-m", "unboundcode.autonomous.daemon", "--project"]
    assert command[4] == str(tmp_path)
    assert "--supervised" in command

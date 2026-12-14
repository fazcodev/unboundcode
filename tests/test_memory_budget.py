"""Hosted-call budget reservations are shared across processes (plan M1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_PROBE = """
import sys
from pathlib import Path
from unboundcode.memstore import budget
from unboundcode.usage import BudgetPeriod, UsageTracker

tracker = UsageTracker(Path(sys.argv[1]))
tracker.set_budget(0.001, BudgetPeriod.TOTAL)
budget._tracker = lambda: tracker
try:
    token = budget.reserve("gpt-4o-mini", 1000)
except budget.BudgetRefused:
    print("refused", flush=True)
else:
    print(f"reserved {token}", flush=True)
    RELEASE_HERE
"""

_HOLDER = _PROBE.replace("    RELEASE_HERE", "    input()\n    budget.release(token)\n    print('released', flush=True)")
_PROBE_ONE_SHOT = _PROBE.replace("    RELEASE_HERE", "    budget.release(token)")


def _run_probe(db_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _PROBE_ONE_SHOT, str(db_path)],
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_two_processes_cannot_reserve_the_same_remaining_budget(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "usage.db"
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLDER, str(db_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdin is not None
        assert holder.stdout.readline().strip().startswith("reserved")

        second = _run_probe(db_path)
        assert second.stdout.strip() == "refused", second.stderr

        holder.stdin.write("\n")
        holder.stdin.flush()
        assert holder.stdout.readline().strip() == "released"
        assert holder.wait(timeout=60) == 0
    finally:
        holder.kill()
        holder.wait()

    # The released row no longer counts, so a third call fits again.
    third = _run_probe(db_path)
    assert third.stdout.strip().startswith("reserved"), third.stderr

"""Budget reservation for hosted memory calls (plan 10.6.4, M1).

A hosted memory call reserves its estimated cost before the request and
reconciles with the recorded usage afterward. When the budget is exhausted, or
the accounting ledger cannot be read, the call is refused. The caller then uses
local extraction, so no hosted spend happens without a reservation.

Reservations live in the same SQLite file as the ledger (``usage.db``), so two
processes that share one budget cannot each reserve the whole remaining amount.
A reservation row is created inside ``BEGIN IMMEDIATE`` and removed by
``release``; rows also expire, so a crashed process cannot hold budget forever.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Starting estimate for one memory call. Replaced by reported usage afterward.
DEFAULT_OUTPUT_TOKENS = 1_000
# A process that dies without releasing its reservation holds it at most this long.
RESERVATION_TTL_SECONDS = 15 * 60


class BudgetRefused(RuntimeError):
    """A hosted memory call may not start."""


def _tracker() -> Any:
    from unboundcode.usage import get_usage_tracker

    return get_usage_tracker()


def _provider(model: str) -> str:
    return model.split("/", 1)[0] if "/" in model else ""


def _rollback(connection: sqlite3.Connection | None) -> None:
    if connection is None:
        return
    try:
        connection.execute("ROLLBACK")
    except sqlite3.Error:
        pass


def reserve(
    model: str, input_tokens: int, output_tokens: int = DEFAULT_OUTPUT_TOKENS
) -> int:
    """Reserve the estimated cost of one call, or raise ``BudgetRefused``.

    Returns a reservation token, which the caller must pass to ``release``.
    With no budget configured nothing is reserved (token 0) and the call may
    proceed.
    """

    try:
        tracker = _tracker()
        status = tracker.check_budget()
        estimate = float(
            tracker.estimate_cost(model, int(input_tokens), int(output_tokens))
        )
    except Exception as error:  # noqa: BLE001 - accounting that cannot be read fails closed
        raise BudgetRefused(
            f"budget accounting unavailable: {type(error).__name__}"
        ) from error
    if not status.get("budget_set"):
        return 0
    remaining = float(status.get("remaining", 0.0))
    if estimate <= 0:
        return 0
    db_path = getattr(tracker, "db_path", None)
    if db_path is None:
        raise BudgetRefused("budget accounting unavailable: no ledger path")

    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(
            str(Path(db_path)), timeout=10, isolation_level=None
        )
        connection.execute("PRAGMA busy_timeout = 10000")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS budget_reservation (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount_usd REAL NOT NULL,
                expires_at REAL NOT NULL
            )
            """
        )
        now = time.time()
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM budget_reservation WHERE expires_at <= ?", (now,)
        )
        row = connection.execute(
            "SELECT COALESCE(SUM(amount_usd), 0.0) FROM budget_reservation"
        ).fetchone()
        reserved = float(row[0] if row else 0.0)
        if remaining - reserved < estimate:
            _rollback(connection)
            raise BudgetRefused("hosted memory call would exceed the budget")
        cursor = connection.execute(
            "INSERT INTO budget_reservation (amount_usd, expires_at) VALUES (?, ?)",
            (estimate, now + RESERVATION_TTL_SECONDS),
        )
        connection.execute("COMMIT")
        return int(cursor.lastrowid or 0)
    except BudgetRefused:
        _rollback(connection)
        raise
    except Exception as error:  # noqa: BLE001 - fail closed, like the ledger read
        _rollback(connection)
        raise BudgetRefused(
            f"budget accounting unavailable: {type(error).__name__}"
        ) from error
    finally:
        if connection is not None:
            connection.close()


def release(token: int | None) -> None:
    """Return a reservation made by ``reserve`` once the call has finished."""

    if not token:
        return
    try:
        db_path = getattr(_tracker(), "db_path", None)
        if db_path is None:
            return
        connection = sqlite3.connect(
            str(Path(db_path)), timeout=10, isolation_level=None
        )
        try:
            connection.execute("PRAGMA busy_timeout = 10000")
            connection.execute(
                "DELETE FROM budget_reservation WHERE id = ?", (int(token),)
            )
        finally:
            connection.close()
    except Exception as error:  # noqa: BLE001 - the call already happened
        # The row expires on its own, so a failed release never blocks budget.
        logger.warning("memory budget reservation not released: %s", type(error).__name__)


def reconcile(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    session_id: str | None = None,
) -> None:
    """Record the usage a hosted memory call actually reported."""

    try:
        _tracker().record(
            model=model,
            provider=_provider(model),
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            total_tokens=int(prompt_tokens) + int(completion_tokens),
            session_id=session_id,
            request_type="memory",
        )
    except Exception as error:  # noqa: BLE001 - the call already happened
        logger.warning("memory usage not recorded: %s", type(error).__name__)

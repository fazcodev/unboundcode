"""Read-only diagnostics for the v3 memory index."""

from __future__ import annotations

import sqlite3
from typing import Any

from unboundcode.memstore import schema
from unboundcode.memstore.service import MemoryService


def schema_report(service: MemoryService) -> dict[str, Any]:
    conn = service.store.conn
    missing = schema.missing_objects(conn)
    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    sqlite_version = sqlite3.sqlite_version
    return {
        "db_path": str(service.db_path),
        "sqlite_version": sqlite_version,
        "user_version": conn.execute("PRAGMA user_version").fetchone()[0],
        "expected_user_version": schema.SCHEMA_VERSION,
        "missing": missing,
        "integrity": integrity,
        "fts5": schema.fts5_available(conn),
        "ok": not any(missing.values()) and integrity == "ok",
    }


def repo_report(service: MemoryService) -> dict[str, Any]:
    """Report repo-file parse, presence, ignore, and leak findings."""

    return service.repo_report()


def decision_report(service: MemoryService) -> dict[str, Any]:
    """Report which decision stages are on and what data leaves the machine.

    Plan 7 requires this to be visible without reading the config file; the
    report carries no memory text and no API key.
    """

    from unboundcode.memstore import decision

    config = service.config
    raw = str(getattr(config, "decision_model", "") or "")
    parsed = decision.parse_model(raw)
    client = getattr(service, "decision_client", None)
    light_model = str(getattr(config, "light_model", "") or "")
    stages = sorted(decision.configured_stages(config))
    review, act = decision.probability_bands(config)
    return {
        "configured": bool(raw),
        "model": raw or None,
        "provider": parsed[0] if parsed else None,
        "available": client is not None,
        "key_set": client is not None,
        "stages": stages,
        "data_leaves": client is not None and bool(stages),
        "destination": parsed[0] if parsed else None,
        "thresholds": {"review": review, "act": act},
        # Plan 13.5: a missing key does not bring the light model back; the
        # hosted path still skips it whenever a provider:model parses.
        "bypassed": [light_model] if parsed is not None and light_model else [],
        "fallbacks": {
            "candidate": "deterministic gate; candidates stay pending ADDs",
            "triage": "regex candidates are kept",
            "rerank": "ONNX reranker, then the fused order",
        },
    }


def doctor(service: MemoryService, *, repo: bool = False) -> dict[str, Any]:
    from unboundcode.config import RETIRED_MEMORY_KEYS

    report: dict[str, Any] = {
        "schema": schema_report(service),
        "stats": service.stats(),
        "health": service.health(),
        # Plan M19: users see which v2 keys are ignored in v3, not only a
        # DeprecationWarning that Python hides by default.
        "retired_config_keys": list(RETIRED_MEMORY_KEYS),
        "decision": decision_report(service),
    }
    if repo:
        report["repo"] = repo_report(service)
    report["ok"] = bool(report["schema"]["ok"] and report["health"]["ok"])
    if repo:
        report["ok"] = report["ok"] and bool(report["repo"]["ok"])
    return report

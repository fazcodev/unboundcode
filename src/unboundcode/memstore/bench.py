"""Local latency and memory probes for ``memory doctor --bench`` (plan 10.6).

No new dependency: Windows exposes peak working set and free physical memory
through ``ctypes``, and POSIX exposes both through ``resource`` and ``os``.
Every probe degrades to ``0.0`` or ``None`` instead of failing the doctor.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time
from ctypes import wintypes
from typing import Any

_BYTES_PER_MIB = 1024 * 1024


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def peak_memory_mb() -> float:
    """Peak working set of this process in MiB, or 0.0 when unavailable."""

    if sys.platform == "win32":
        try:
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            if not psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return 0.0
            return round(counters.PeakWorkingSetSize / _BYTES_PER_MIB, 1)
        except Exception:  # noqa: BLE001 - a probe never fails the doctor
            return 0.0
    try:
        import resource

        usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:  # noqa: BLE001
        return 0.0
    # Linux reports KiB; macOS reports bytes.
    divisor = _BYTES_PER_MIB if sys.platform == "darwin" else 1024
    return round(usage / divisor, 1)


def free_memory_mb() -> float | None:
    """Available physical memory in MiB, or None when the platform hides it."""

    if sys.platform == "win32":
        try:
            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(status)
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
            kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            return round(status.ullAvailPhys / _BYTES_PER_MIB, 1)
        except Exception:  # noqa: BLE001
            return None
    try:
        pages = int(os.sysconf("SC_AVPHYS_PAGES"))
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return None
    return round(pages * page_size / _BYTES_PER_MIB, 1)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, int(round(fraction * (len(ordered) - 1)))),
    )
    return round(ordered[index], 2)


def run_bench(
    service: Any,
    queries: int = 20,
    *,
    peak_before: float | None = None,
) -> dict[str, Any]:
    """Time one embedding, ``queries`` searches, and one exact KNN pass.

    ``peak_before`` lets the caller record the process peak before the service
    (and therefore the model) was constructed, so the load delta is real.
    """

    from unboundcode.memstore import vectors

    count = max(1, int(queries))
    baseline = peak_before if peak_before is not None else peak_memory_mb()
    embedder = getattr(service, "embedder", None)
    if embedder is None:
        embedder = vectors.build_embedder(getattr(service, "config", None))

    embedding_ms: float | None = None
    vector: list[float] | None = None
    if embedder is not None:
        started = time.perf_counter()
        vector = embedder.embed_query("how are the tests run in this project")
        embedding_ms = round((time.perf_counter() - started) * 1000, 2)
    peak_after = peak_memory_mb()

    rows = service.store.fetchall(
        "SELECT subject FROM memory "
        "WHERE status IN ('active','needs_review') "
        "ORDER BY use_count DESC, id LIMIT ?",
        (count,),
    )
    subjects = [str(row["subject"]) for row in rows if row["subject"]]
    texts = subjects or ["memory benchmark query"]
    timings: list[float] = []
    for index in range(count):
        started = time.perf_counter()
        service.search(texts[index % len(texts)], limit=5)
        timings.append((time.perf_counter() - started) * 1000)

    knn_ms: float | None = None
    if vector is not None:
        model = str(getattr(embedder, "model", vectors.DEFAULT_MODEL))
        dim = int(getattr(embedder, "dim", vectors.DEFAULT_DIM))
        started = time.perf_counter()
        service.vectors.knn(vector, model=model, dim=dim, limit=30)
        knn_ms = round((time.perf_counter() - started) * 1000, 2)

    return {
        "queries": count,
        "facts": len(subjects),
        "embedder": str(getattr(embedder, "model", "none") if embedder else "none"),
        "embedding_ms": embedding_ms,
        "search_p50_ms": _percentile(timings, 0.5),
        "search_p95_ms": _percentile(timings, 0.95),
        "knn_ms": knn_ms,
        "peak_mb_before": baseline,
        "peak_mb_after": peak_after,
    }


__all__ = ["free_memory_mb", "peak_memory_mb", "run_bench"]

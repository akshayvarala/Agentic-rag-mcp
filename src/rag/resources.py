"""Best-effort process memory reporting for local evaluation.

The numbers are process-level approximations. They are useful for comparing
two reranker configurations under the same process and corpus, not for
reporting the exact resident memory of a single model.
"""

import ctypes
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _windows_memory() -> tuple[int | None, int | None]:
    """Return (working_set_bytes, peak_working_set_bytes) on Windows."""
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        process = kernel32.GetCurrentProcess()
        ok = psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb)
        if not ok:
            return None, None
        return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
    except Exception:
        return None, None


def _linux_memory() -> tuple[int | None, int | None]:
    status = Path("/proc/self/status")
    if not status.exists():
        return None, None
    values: dict[str, int] = {}
    for line in status.read_text(encoding="utf-8").splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, raw = line.split(":", 1)
            parts = raw.split()
            if parts:
                values[key] = int(parts[0]) * 1024
    return values.get("VmRSS"), values.get("VmHWM")


def _posix_peak_memory() -> int | None:
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS reports bytes.
        return int(peak) if sys.platform == "darwin" else int(peak) * 1024
    except Exception:
        return None


def current_rss_bytes() -> int | None:
    """Return the current resident set size, when the platform exposes it."""
    if sys.platform == "win32":
        current, _ = _windows_memory()
        return current
    if sys.platform.startswith("linux"):
        current, _ = _linux_memory()
        return current
    try:
        import psutil  # type: ignore[import-not-found]

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


def peak_rss_bytes() -> int | None:
    """Return the process lifetime peak resident set size, when available."""
    if sys.platform == "win32":
        _, peak = _windows_memory()
        return peak
    if sys.platform.startswith("linux"):
        _, peak = _linux_memory()
        return peak
    return _posix_peak_memory()


@dataclass(frozen=True)
class MemorySnapshot:
    rss_bytes: int | None
    peak_rss_bytes: int | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "rss_mb": round(self.rss_bytes / (1024 * 1024), 2) if self.rss_bytes is not None else None,
            "peak_rss_mb": (
                round(self.peak_rss_bytes / (1024 * 1024), 2)
                if self.peak_rss_bytes is not None
                else None
            ),
        }


def snapshot_memory() -> MemorySnapshot:
    return MemorySnapshot(rss_bytes=current_rss_bytes(), peak_rss_bytes=peak_rss_bytes())


def memory_delta(before: MemorySnapshot, after: MemorySnapshot) -> dict[str, Any]:
    """Describe the change between two snapshots, in MiB."""
    rss_delta = None
    if before.rss_bytes is not None and after.rss_bytes is not None:
        rss_delta = round((after.rss_bytes - before.rss_bytes) / (1024 * 1024), 2)
    return {
        "before": before.as_dict(),
        "after": after.as_dict(),
        "rss_delta_mb": rss_delta,
    }

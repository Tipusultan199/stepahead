"""What this computer offers: CPU cores, memory and worker processes."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def cpus() -> int:
    """CPU cores this process may use, which on a cluster is less than the machine has."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
    for name in ("SLURM_CPUS_ON_NODE", "SLURM_CPUS_PER_TASK"):
        if os.environ.get(name, "").isdigit():
            n = min(n, int(os.environ[name]))
    return max(n, 1)


def memory_gb() -> float:
    """Memory this process may use: the smallest of the machine's, the SLURM job's and the container's limit."""
    limits = []
    try:
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9)
    except (AttributeError, ValueError, OSError):
        limits.append(16.0)  # not available on Windows
    if os.environ.get("SLURM_MEM_PER_NODE", "").isdigit():
        limits.append(int(os.environ["SLURM_MEM_PER_NODE"]) / 1000)
    elif os.environ.get("SLURM_MEM_PER_CPU", "").isdigit():
        limits.append(int(os.environ["SLURM_MEM_PER_CPU"]) * cpus() / 1000)
    try:
        own = Path("/proc/self/cgroup").read_text().splitlines()
        folders = [Path("/sys/fs/cgroup/memory" + r.split(":", 2)[2]) for r in own if ":memory:" in r]
        folders += [Path("/sys/fs/cgroup" + r.split(":", 2)[2]) for r in own if r.startswith("0::")]
        for folder in folders:
            for level in (folder, *folder.parents):
                for name in ("memory.max", "memory.limit_in_bytes"):
                    try:
                        limits.append(int((level / name).read_text()) / 1e9)
                    except (OSError, ValueError):  # not there, not readable, or "max"
                        pass
    except OSError:
        pass
    return min(limits)


def pool(workers: int, start: Callable | None = None, args: tuple = ()) -> ProcessPoolExecutor:
    """Fresh worker processes. If one is killed (for example out of memory) the run stops with an error and does not hang."""
    return ProcessPoolExecutor(max(workers, 1), multiprocessing.get_context("spawn"), start, args)

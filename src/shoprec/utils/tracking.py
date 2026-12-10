"""Run metadata for results/*.csv: commit, versions, hardware, timing."""
from __future__ import annotations

import csv
import os
import platform
import resource
import subprocess
from importlib.metadata import version
from pathlib import Path


def git_commit() -> str:
    try:
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "src", "scripts", "configs"], text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def env_info() -> dict:
    libs = {}
    for lib in ("numpy", "polars", "scipy"):
        try:
            libs[lib] = version(lib)
        except Exception:
            pass
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    return {
        "commit": git_commit(),
        "python": platform.python_version(),
        "libs": ";".join(f"{k}={v}" for k, v in libs.items()),
        "hardware": f"{os.cpu_count()}cpu/{mem_gb:.0f}GB/{platform.machine()}",
    }


def peak_rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6  # Linux: KB


def append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    fields = list(rows[0].keys())
    if not new:
        with open(path) as f:
            existing = next(csv.reader(f))
        if existing != fields:
            raise ValueError(f"{path} has columns {existing}, refusing to append {fields}")
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)

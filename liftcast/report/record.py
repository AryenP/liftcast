"""Append-only measurement log.

Every measured number in this project is one row with the same columns. Each script writes its
rows to ``results/rows/<name>.csv`` (rewritten whole on each run, so reruns never duplicate);
``make report`` concatenates those files into ``results/results.csv`` and builds every table
and plot from it. Nothing in the README is typed by hand.
"""

from __future__ import annotations

import datetime as dt
import resource
import subprocess
import sys
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd

from liftcast.data.paths import REPO, RESULTS

COLUMNS = [
    "phase", "dataset", "subset", "n", "estimator_or_model", "metric", "value", "ci_low",
    "ci_high", "sims", "seed_start", "seed_end", "window", "tier", "backend", "wall_s",
    "peak_rss_mb", "commit", "timestamp", "notes",
]  # fmt: skip


def git_commit() -> str:
    """Short hash of HEAD, or ``"uncommitted"`` outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
        )
        return out.stdout.strip() or "uncommitted"
    except OSError:
        return "uncommitted"


def tier() -> str:
    """Hardware tier chosen at setup (``results/env/tier.txt``)."""
    path = RESULTS / "env" / "tier.txt"
    return path.read_text().strip() if path.exists() else "unknown"


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MiB (macOS reports bytes, Linux kilobytes)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10


def record(name: str, rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Write ``rows`` to ``results/rows/<name>.csv``, filling commit, tier and timestamp."""
    commit, tr = git_commit(), tier()
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    filled = [{"commit": commit, "tier": tr, "timestamp": now, **row} for row in rows]
    df = pd.DataFrame(filled)
    unknown = set(df.columns) - set(COLUMNS)
    if unknown:
        raise ValueError(f"unknown result columns: {sorted(unknown)}")
    df = df.reindex(columns=COLUMNS)
    out = RESULTS / "rows"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{name}.csv", index=False)
    return df


def load_results() -> pd.DataFrame:
    """Concatenate every per-script row file."""
    files = sorted((RESULTS / "rows").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

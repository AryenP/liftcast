"""Table and plot for the backend benchmark (phase P9), from recorded rows only."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from liftcast.data.paths import RESULTS

DESCRIPTION = {
    "pandas": "a groupby per experiment",
    "numpy": "boolean-mask sums per experiment",
    "polars": "a filtered aggregation per experiment",
    "duckdb": "a SQL aggregation per experiment",
    "numba": "one parallel pass over users per experiment",
    "gemm": "a batch of assignments times the outcome columns, one BLAS product",
    "mlx": "the same product on the Apple GPU, float32",
    "bucketed": "re-randomise 1,000 hash buckets; one small product per batch",
    "bucketed-mlx": "bucketed, product on the Apple GPU",
}
USER_LEVEL = ("pandas", "numpy", "polars", "duckdb", "numba", "gemm", "mlx")


def _duration(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f} ms"
    if seconds < 120:
        return f"{seconds:.1f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _rate(value: float) -> str:
    return f"{value:,.0f}" if value >= 100 else f"{value:,.2f}"


def build(results: pd.DataFrame) -> None:
    """Write ``results/tables/p9_bench.md`` and ``results/plots/p9_throughput.png``."""
    bench = results[(results.phase == "P9") & (results.metric == "sims_per_second")].set_index("backend")
    if bench.empty:
        return
    draw = float(bench.loc["draw-masks", "value"]) if "draw-masks" in bench.index else math.nan
    end_to_end = {}
    for backend in bench.index:
        rate = float(bench.loc[backend, "value"])
        # User-level backends receive pre-drawn assignments; add the cost of drawing them.
        end_to_end[backend] = 1.0 / (1.0 / rate + 1.0 / draw) if backend in USER_LEVEL else rate
    base = end_to_end.get("pandas", math.nan)
    n = int(bench["n"].dropna().iloc[0])
    lines = [
        f"**A/A throughput on {n:,} treated Criteo users** (Welch on visit and conversion, 50/50 split). "
        "Median of 3 runs, each in a fresh process with a warm-up discarded; brackets give the min-max.",
        "",
        "| Backend | How the per-arm sums are computed | Tests per second, sums only | Tests per second, "
        "including drawing the assignment (computed) | 10,000 tests take (computed) | vs pandas, end to end | Peak RAM |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    order = [b for b in (*USER_LEVEL, "bucketed", "bucketed-mlx") if b in bench.index]
    for backend in order:
        row = bench.loc[backend]
        rate = float(row["value"])
        sums = f"{_rate(rate)} [{_rate(row['ci_low'])}-{_rate(row['ci_high'])}]"
        both = end_to_end[backend]
        lines.append(
            f"| {backend} | {DESCRIPTION.get(backend, '')} | {sums} | {_rate(both)} | {_duration(10_000 / both)} "
            f"| {both / base:,.0f}x | {row['peak_rss_mb'] / 1024:.1f} GiB |"
        )
    lines += [
        "",
        f"Drawing one 50/50 assignment for {n:,} users takes {_duration(1 / draw)} ({draw:,.2f} per second); "
        "user-level backends pay this on top of the sums. The bucketed path re-randomises 1,000 hash buckets "
        "instead of users, so drawing is nearly free and happens inside its timed call (both of its rate columns "
        "are measured); its test is a delta-method test with buckets as units.",
    ]
    for backend in ("bucketed", "bucketed-mlx"):
        if backend in bench.index and isinstance(bench.loc[backend, "notes"], str):
            lines.append(f"{backend}: {bench.loc[backend, 'notes'].split('; ', 1)[-1]}.")
    (RESULTS / "tables" / "p9_bench.md").write_text("\n".join(lines) + "\n")

    fig, ax = plt.subplots(figsize=(8, 3.8))
    values = [end_to_end[b] for b in order]
    colors = [
        "#1f6feb" if b.startswith("bucketed") else "#7fb3f5" if b in ("gemm", "mlx") else "#9aa0a6"
        for b in order
    ]
    ax.barh(range(len(order)), values, color=colors)
    ax.set_xscale("log")
    ax.set_yticks(range(len(order)), order)
    ax.invert_yaxis()
    ax.set_xlabel(f"A/A tests per second on {n:,} users, including drawing the assignment (log scale)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, which="both")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "p9_throughput.png", dpi=160)
    plt.close(fig)

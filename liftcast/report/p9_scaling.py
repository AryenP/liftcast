"""Table and plot for the core-scaling benchmark (phase P9, item 3), from recorded rows only.

``scripts/p9_scaling.py`` records one ``wall_s`` row per model and thread count (median of the
repeats, min-max in ``ci_low``/``ci_high``), one ``wall_s_repeat`` row per run, and the speedup
and efficiency rows that :func:`derived_rows` computes from the ``wall_s`` rows. The table here
recomputes speedup and efficiency with the same function, so the markdown and ``results.csv``
cannot disagree.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

from liftcast.data.paths import RESULTS
from liftcast.report.p1 import ACCENT, INK, style

ESTIMATORS = {"lightgbm_fit": "LightGBM fit", "autoets_fit": "AutoETS"}
MISSING = "—"
IDEAL = "#9aa0a6"


def threads_of(backend: str) -> int:
    """``"threads=12"`` -> 12."""
    key, _, value = str(backend).partition("=")
    if key != "threads" or not value.isdigit():
        raise ValueError(f"backend {backend!r} is not of the form threads=<k>")
    return int(value)


def derived_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Speedup and parallel-efficiency rows computed from ``wall_s`` rows.

    For each estimator, the speedup at ``k`` threads is the median wall time at 1 thread divided
    by the median wall time at ``k`` threads, and the efficiency is that speedup divided by
    ``k``. Estimators without a 1-thread row get no derived rows. Rows whose metric is not
    ``wall_s`` are ignored, so the whole row list of a run can be passed in.
    """
    by_estimator: dict[str, dict[int, Mapping[str, Any]]] = {}
    for row in rows:
        if row.get("metric") == "wall_s":
            by_estimator.setdefault(str(row["estimator_or_model"]), {})[threads_of(row["backend"])] = row
    out: list[dict[str, Any]] = []
    for per_k in by_estimator.values():
        if 1 not in per_k:
            continue
        base = float(per_k[1]["value"])
        for k in sorted(per_k):
            speedup = base / float(per_k[k]["value"])
            for metric, value, note in (
                (
                    "speedup_vs_1_thread",
                    speedup,
                    "median wall at 1 thread / median wall at this thread count",
                ),
                ("parallel_efficiency", speedup / k, "speedup / threads"),
            ):
                out.append(
                    {
                        **{
                            c: per_k[k].get(c)
                            for c in ("phase", "dataset", "subset", "n", "estimator_or_model")
                        },
                        **{
                            c: per_k[k].get(c)
                            for c in ("sims", "seed_start", "seed_end", "window", "backend")
                        },
                        "metric": metric,
                        "value": value,
                        "ci_low": math.nan,
                        "ci_high": math.nan,
                        "notes": note,
                    }
                )
    return out


def _secs(value: float) -> str:
    return f"{value:.1f}" if value >= 10 else f"{value:.2f}"


def _wall_cell(row: pd.Series | None) -> str:
    if row is None:
        return MISSING
    return f"{_secs(row['value'])} [{_secs(row['ci_low'])}-{_secs(row['ci_high'])}]"


def _place(walls: pd.DataFrame) -> str:
    subset = str(walls.subset.iloc[0])
    dataset = str(walls.dataset.iloc[0])
    label = subset.replace("store_", "store ") if subset.startswith("store_") else subset
    return f"{label} of {dataset.upper() if dataset == 'm5' else dataset}"


def _core_note(results: pd.DataFrame) -> str:
    hardware = results[(results.phase == "P9") & (results.estimator_or_model == "hardware")].set_index(
        "metric"
    )
    if {"performance_cores", "efficiency_cores"} - set(hardware.index):
        return "Core counts were not recorded for this run."
    p_cores = hardware.loc["performance_cores", "value"]
    e_cores = hardware.loc["efficiency_cores", "value"]
    chip = hardware.loc["performance_cores", "notes"]
    chip_text = f" ({chip})" if isinstance(chip, str) and chip else ""
    return (
        f"The chip has {p_cores:.0f} performance and {e_cores:.0f} efficiency cores{chip_text}; macOS places "
        "the threads itself, so a run with 8 threads is not confined to the performance cores."
    )


def build(results: pd.DataFrame, root: Path | None = None) -> None:
    """Write ``results/tables/p9_scaling.md`` and ``results/plots/p9_scaling.png``.

    Returns without writing when there are no scaling rows. ``root`` replaces the results
    directory (tests and the smoke run point it at a temporary directory).
    """
    root = root or RESULTS
    scaling = results[(results.phase == "P9") & results.estimator_or_model.isin(ESTIMATORS)]
    walls = scaling[scaling.metric == "wall_s"].copy()
    if walls.empty:
        return
    walls["threads"] = walls.backend.map(threads_of)
    walls = walls.sort_values(["estimator_or_model", "threads"])
    derived = pd.DataFrame(derived_rows(walls.to_dict("records")))
    threads = sorted(walls.threads.unique())
    present = [e for e in ESTIMATORS if e in set(walls.estimator_or_model)]

    def wall_row(estimator: str, k: int) -> pd.Series | None:
        hit = walls[(walls.estimator_or_model == estimator) & (walls.threads == k)]
        return None if hit.empty else hit.iloc[0]

    def derived_cell(estimator: str, k: int, metric: str) -> str:
        if derived.empty:
            return MISSING
        hit = derived[
            (derived.estimator_or_model == estimator)
            & (derived.backend == f"threads={k}")
            & (derived.metric == metric)
        ]
        if hit.empty:
            return MISSING
        value = float(hit.value.iloc[0])
        return f"{value:.2f}x" if metric == "speedup_vs_1_thread" else f"{100 * value:.0f}%"

    sizes = []
    for estimator in present:
        cur = walls[walls.estimator_or_model == estimator]
        unit = "training rows" if estimator == "lightgbm_fit" else "series"
        repeats = int(cur.sims.max())
        sizes.append(
            f"{ESTIMATORS[estimator]}: {int(cur.n.iloc[0]):,} {unit}, median of {repeats} "
            f"repeat{'s' if repeats != 1 else ''}"
        )
    lines = [
        f"**Fit time against threads, {_place(walls)}** ({'; '.join(sizes)}). Each run is a fresh process; "
        "brackets give the min-max over the repeats. For AutoETS the thread count is the number of "
        "statsforecast worker processes (``n_jobs``); 1 runs in-process, and with 2 or more the timed call "
        "includes starting the worker processes, so its efficiency column is not a pure core-scaling figure.",
        "",
        "| Threads | LightGBM fit, s | Speedup | Efficiency | AutoETS, s | Speedup | Efficiency |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in threads:
        cells = [str(k)]
        for estimator in ESTIMATORS:
            cells += [
                _wall_cell(wall_row(estimator, k)),
                derived_cell(estimator, k, "speedup_vs_1_thread"),
                derived_cell(estimator, k, "parallel_efficiency"),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", _core_note(results)]
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "plots").mkdir(parents=True, exist_ok=True)
    (root / "tables" / "p9_scaling.md").write_text("\n".join(lines) + "\n")

    repeats = scaling[scaling.metric == "wall_s_repeat"].copy()
    if not repeats.empty:
        repeats["threads"] = repeats.backend.map(threads_of)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6))
    for ax, estimator in zip(axes, ESTIMATORS, strict=True):
        cur = walls[walls.estimator_or_model == estimator]
        ax.set_title(ESTIMATORS[estimator], fontsize=10, color=INK, loc="left")
        if cur.empty:
            ax.text(0.5, 0.5, "no rows", transform=ax.transAxes, ha="center", color=INK)
            style(ax)
            continue
        base = float(cur[cur.threads == 1].value.iloc[0]) if (cur.threads == 1).any() else math.nan
        if not math.isnan(base):
            ax.plot(
                cur.threads,
                base / cur.threads,
                "--",
                color=IDEAL,
                linewidth=1.2,
                label="ideal (1-thread time / k)",
            )
        ax.plot(cur.threads, cur.value, "-", color=INK, linewidth=1.4, label="median")
        dots = repeats[repeats.estimator_or_model == estimator] if not repeats.empty else repeats
        if not dots.empty:
            ax.plot(dots.threads, dots.value, "o", color=ACCENT, markersize=4, alpha=0.8, label="each repeat")
        ax.set_xscale("log", base=2)
        ax.set_xticks(threads)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.minorticks_off()
        ax.set_xlabel("threads (log scale)", fontsize=9, color=INK)
        ax.set_ylabel("wall seconds", fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
        style(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(root / "plots" / "p9_scaling.png", dpi=160)
    plt.close(fig)

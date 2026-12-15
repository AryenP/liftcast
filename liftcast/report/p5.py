"""Tables and plots for phase P5 (forecasts as control variates)."""

from __future__ import annotations

from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liftcast.data.paths import RESULTS
from liftcast.report.p1 import ACCENT, GRID, INK, style

EXTRA_RHO_LABELS = {"pre_mean_7": "Prior 7-day mean", "pre_mean_91": "Prior 91-day mean"}
LABELS = {
    "diff_in_means": "Difference in means",
    "cuped_pre_mean_28": "CUPED, prior-28-day mean",
    "cuped_multi_7_28_91": "CUPED, 7/28/91-day means",
    "cuped_seasonal_naive_forecast": "Seasonal-naive forecast as covariate",
    "cupac_direct_lgbm": "CUPAC (LightGBM on pre-window features)",
    "forecast_p2_lgbm": "Forecast as covariate (M5 LightGBM forecaster)",
    "forecast_chronos_zero_shot": "Forecast as covariate (Chronos, zero-shot)",
    "forecast_p2_plus_pre_mean_lin": "Forecast + prior-28-day mean (Lin)",
}
RHO_KEY = {
    "cuped_pre_mean_28": "pre_mean_28", "cuped_seasonal_naive_forecast": "seasonal_naive",
    "cupac_direct_lgbm": "direct_lgbm", "forecast_p2_lgbm": "forecast_p2",
    "forecast_chronos_zero_shot": "forecast_chronos",
}  # fmt: skip


M5_DAY_1 = date(2011, 1, 29)  # d_1 in the M5 calendar


def _window_dates(window: str) -> str:
    """``d_1746-1773`` -> ``Nov 9-Dec 6, 2015`` (calendar dates of an M5 day range)."""
    first_d, last_d = (int(x) for x in window.removeprefix("d_").split("-"))
    first, last = M5_DAY_1 + timedelta(days=first_d - 1), M5_DAY_1 + timedelta(days=last_d - 1)
    start = f"{first:%b} {first.day}" + (f", {first.year}" if first.year != last.year else "")
    return f"{start}-{last:%b} {last.day}, {last.year}"


def _band(rate: float, runs: int) -> tuple[float, float]:
    half = 2.576 * np.sqrt(rate * (1 - rate) / runs)
    return rate - half, rate + half


def build(results: pd.DataFrame) -> None:
    """Write Table 5 (per design), the G8 verdict and the variance-reduction plot."""
    p5 = results[(results.phase == "P5") & (results.subset == "panel_A_item_store")]
    if p5.empty:
        return
    per_window = p5[p5.window != "pooled_6_windows"]
    pooled = p5[p5.window == "pooled_6_windows"]
    windows = per_window.window.nunique()
    runs = int(per_window.sims.max())
    g8_rows, out = [], []
    for design in ("complete", "stratified"):
        out += [f"**{design.capitalize()} randomisation** ({windows} windows × {runs:,} re-randomisations; "
                "variance reduction, bias and units are means across windows, coverage and FPR are pooled)", "",
                "| Estimator | ρ | Variance reduction vs diff-in-means (range across windows) | Bias at δ = 1%, units | "
                "Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | Units for 80% power at δ = 1% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        dim_units = _mean(per_window, "diff_in_means", f"units_for_80pct_power|{design}|delta=0.01")
        for est, label in LABELS.items():
            cur = per_window[per_window.estimator_or_model == est]
            if cur.empty:
                continue
            vr = cur[cur.metric == f"variance_reduction|{design}"].value
            rho = per_window[
                (per_window.estimator_or_model == RHO_KEY.get(est, "")) & (per_window.metric == "rho")
            ].value
            units = _mean(per_window, est, f"units_for_80pct_power|{design}|delta=0.01")
            het = _mean(per_window, est, f"coverage_heterogeneous|{design}|delta=0.01")
            pool = pooled[pooled.estimator_or_model == est].set_index("metric")
            cov = pool.loc[f"coverage|{design}|delta=0.01"]
            fpr = pool.loc[f"fpr|{design}|delta=0.0"]
            total = int(cov.sims)
            cov_band, fpr_band = _band(0.95, total), _band(0.05, total)
            # Stratified assignment analysed without stratum adjustment is conservative by design,
            # so only anti-conservative deviations fail the gate there.
            if design == "complete":
                ok = cov_band[0] <= cov.value <= cov_band[1] and fpr_band[0] <= fpr.value <= fpr_band[1]
            else:
                ok = cov.value >= cov_band[0] and fpr.value <= fpr_band[1]
            g8_rows.append({"design": design, "estimator": est, "coverage": float(cov.value), "fpr": float(fpr.value),
                            "runs": total, "pass": bool(ok)})  # fmt: skip
            is_base = est == "diff_in_means"
            cells = [
                label,
                "—" if rho.empty else f"{rho.mean():.3f}",
                "0" if is_base else f"{100 * vr.mean():.1f}% ({100 * vr.min():.1f}–{100 * vr.max():.1f})",
                _bias_cell(cur[cur.metric == f"bias|{design}|delta=0.01"]),
                f"{100 * cov.value:.2f}%" + ("" if ok else " †"),
                f"{100 * fpr.value:.2f}%",
                f"{100 * het:.2f}%",
                f"{units:,.0f}" + ("" if is_base else f" ({100 * (1 - units / dim_units):.0f}% fewer)"),
            ]
            out.append("| " + " | ".join(cells) + " |")
        total = int(pooled.sims.max())
        lo, hi = _band(0.95, total)
        flo, fhi = _band(0.05, total)
        out += ["", f"Gate G8 bands for {total:,} pooled runs: coverage {100 * lo:.2f}–{100 * hi:.2f}%, "
                f"FPR {100 * flo:.2f}–{100 * fhi:.2f}%. † = outside the band.", ""]  # fmt: skip
    out += [
        "Under stratified assignment the difference in means is analysed without a stratum adjustment, so its "
        "interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an "
        "estimator that is anti-conservative.",
    ]
    (RESULTS / "tables" / "p5_table5.md").write_text("\n".join(out) + "\n")
    seg = per_window[per_window.metric.str.startswith("rho2|demand=")]
    if not seg.empty:
        rho_name = {v: k for k, v in RHO_KEY.items()}
        lines = [
            "| Covariate | ρ², steady sellers | ρ², mixed | ρ², intermittent sellers |",
            "|---|---:|---:|---:|",
        ]
        for cov in sorted(
            seg.estimator_or_model.unique(),
            key=lambda c: list(RHO_KEY.values()).index(c) if c in rho_name else 99,
        ):
            cells = [f"{100 * seg[(seg.estimator_or_model == cov) & (seg.metric == f'rho2|demand={g}')].value.mean():.1f}%"
                     for g in ("steady", "mixed", "intermittent")]  # fmt: skip
            label = LABELS.get(rho_name.get(cov, ""), EXTRA_RHO_LABELS.get(cov, cov))
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines += ["", "Units are split into thirds by the share of zero-sale days in the 91 days before each window; "
                  "ρ² is the variance reduction a single covariate can deliver inside that third (mean of 6 windows)."]  # fmt: skip
        (RESULTS / "tables" / "p5_intermittency.md").write_text("\n".join(lines) + "\n")
    vr = per_window[per_window.metric == "variance_reduction|complete"]
    if not vr.empty:
        windows = sorted(vr.window.unique())
        lines = [
            "**Variance reduction by window, complete randomisation.**",
            "",
            "| Covariate | " + " | ".join(f"{_window_dates(w)} ({w})" for w in windows) + " |",
            "|---|" + "---:|" * len(windows),
        ]
        for est, label in LABELS.items():
            if est == "diff_in_means" or est not in set(vr.estimator_or_model):
                continue
            row = vr[vr.estimator_or_model == est].set_index("window").value
            lines.append(f"| {label} | " + " | ".join(f"{100 * row[w]:.1f}%" for w in windows) + " |")
        (RESULTS / "tables" / "p5_by_window.md").write_text("\n".join(lines) + "\n")
    cut = next(i for i, line in enumerate(out) if line.startswith("**Stratified"))
    (RESULTS / "tables" / "p5_headline.md").write_text("\n".join(out[:cut]).rstrip() + "\n")
    pd.DataFrame(g8_rows).to_json(RESULTS / "tables" / "p5_g8.json", orient="records", indent=2)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ests = [e for e in LABELS if e != "diff_in_means" and e in set(per_window.estimator_or_model)]
    vals = [per_window[(per_window.estimator_or_model == e) & (per_window.metric == "variance_reduction|complete")].value
            for e in ests]  # fmt: skip
    order = np.argsort([v.mean() for v in vals])
    for rank, j in enumerate(order):
        v = vals[j] * 100
        color = ACCENT if "forecast_p2" in ests[j] or "chronos" in ests[j] else "#52606d"
        ax.barh(rank, v.mean(), color=color, height=0.6)
        ax.plot(v, np.full(v.size, rank), "o", color=INK, markersize=3, alpha=0.6)
    ax.set_yticks(range(len(ests)), [LABELS[ests[j]] for j in order], fontsize=9)
    ax.set_xlabel(
        "variance removed vs difference in means, % (bars: mean; dots: each window)", fontsize=9, color=INK
    )
    ax.set_title(
        "Variance reduction by covariate, M5 item-store experiments", fontsize=10, color=INK, loc="left"
    )
    style(ax)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_color(GRID)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "p5_variance_reduction.png", dpi=160)
    plt.close(fig)


def _mean(frame: pd.DataFrame, estimator: str, metric: str) -> float:
    """Mean of one metric across windows for one estimator."""
    rows = frame[(frame.estimator_or_model == estimator) & (frame.metric == metric)]
    return float(rows.value.mean())


def _bias_cell(bias_rows: pd.DataFrame) -> str:
    """Mean bias in outcome units, and in how many windows zero lies inside the Monte Carlo interval."""
    if bias_rows.empty:
        return "—"
    inside = int(((bias_rows.ci_low <= 0) & (bias_rows.ci_high >= 0)).sum())
    return f"{bias_rows.value.mean():+.4f} ({inside}/{len(bias_rows)} windows within MC error)"

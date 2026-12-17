"""Tables for phase P5, Panel B (forecasts as control variates on Online Retail II customers).

Mirrors :mod:`liftcast.report.p5` (Panel A) with Panel B's estimator names. Two things differ:
estimators run in different numbers of windows (the same-weeks-last-year covariate needs 52
weeks of history and the CUPAC model two earlier windows), so every pooled figure, band and
"fewer units" comparison is computed over the windows the estimator actually ran in; and the
G8 check uses the coverage at every injected effect, not only at 1%. The G8 verdicts go to
``p5b_g8.json`` in the same record format as Panel A's ``p5_g8.json``.

Rows whose metric starts with ``coldstart|`` (written by ``scripts/p5_panel_b_coldstart.py``) are
rendered on their own as ``p5b_coldstart.md`` and kept out of every other table.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from liftcast.data.paths import RESULTS

SUBSET = "panel_B_customers"
EXTRA_RHO_LABELS = {"pre_mean_4w": "Prior 4-week mean", "pre_mean_26w": "Prior 26-week mean"}
LABELS = {
    "diff_in_means": "Difference in means",
    "cuped_pre_mean_8w": "CUPED, prior-8-week mean",
    "cuped_multi_4_8_26w": "CUPED, 4/8/26-week means",
    "cuped_seasonal_naive_forecast": "Same 8 weeks last year as covariate",
    "cupac_direct_lgbm": "CUPAC (LightGBM on pre-window features)",
    "forecast_ets": "Forecast as covariate (AutoETS per customer)",
    "forecast_chronos_zero_shot": "Forecast as covariate (Chronos, zero-shot)",
    "forecast_ets_plus_pre_mean_lin": "Forecast + prior-8-week mean (Lin)",
}
RHO_KEY = {
    "cuped_pre_mean_8w": "pre_mean_8w", "cuped_seasonal_naive_forecast": "seasonal_naive",
    "cupac_direct_lgbm": "direct_lgbm", "forecast_ets": "forecast_ets",
    "forecast_chronos_zero_shot": "forecast_chronos",
}  # fmt: skip
SEGMENT_COLUMNS = (
    ("low", "ρ², low spend"),
    ("mid", "ρ², mid spend"),
    ("high", "ρ², high spend"),
    ("new", "ρ², new customers"),
)
DELTAS = (0.0, 0.005, 0.01, 0.02, 0.05)
COLDSTART_PREFIX = "coldstart|"  # metrics of scripts/p5_panel_b_coldstart.py


def _window_dates(window: str) -> str:
    """``2010-06-07/2010-08-01`` -> ``Jun 7–Aug 1, 2010``."""
    first, last = (date.fromisoformat(x) for x in window.split("/"))
    start = f"{first:%b} {first.day}" + (f", {first.year}" if first.year != last.year else "")
    return f"{start}–{last:%b} {last.day}, {last.year}"


def _band(rate: float, runs: int) -> tuple[float, float]:
    half = 2.576 * np.sqrt(rate * (1 - rate) / runs)
    return rate - half, rate + half


def _gate(pool: pd.DataFrame, design: str) -> tuple[bool, list[str]]:
    """G8 for one estimator's pooled rows: coverage at every delta and FPR at delta 0 inside their bands.

    Stratified assignment analysed without a stratum adjustment is conservative by design, so only
    anti-conservative deviations fail there.
    """
    failures = []
    for delta in DELTAS:
        key = f"coverage|{design}|delta={delta}"
        if key not in pool.index:
            continue
        row = pool.loc[key]
        lo, hi = _band(0.95, int(row.sims))
        bad = row.value < lo or (design == "complete" and row.value > hi)
        if bad:
            failures.append(f"coverage {100 * row.value:.2f}% at δ = {100 * delta:g}%")
    fpr = pool.loc[f"fpr|{design}|delta=0.0"]
    lo, hi = _band(0.05, int(fpr.sims))
    if fpr.value > hi or (design == "complete" and fpr.value < lo):
        failures.append(f"FPR {100 * fpr.value:.2f}%")
    return not failures, failures


def _mean(frame: pd.DataFrame, estimator: str, metric: str) -> pd.Series:
    """One metric per window for one estimator, indexed by window."""
    rows = frame[(frame.estimator_or_model == estimator) & (frame.metric == metric)]
    return rows.set_index("window").value


def _bias_cell(bias_rows: pd.DataFrame) -> str:
    """Mean bias in GBP, and in how many windows zero lies inside the Monte Carlo interval."""
    if bias_rows.empty:
        return "—"
    inside = int(((bias_rows.ci_low <= 0) & (bias_rows.ci_high >= 0)).sum())
    return f"{bias_rows.value.mean():+.3f} ({inside}/{len(bias_rows)} windows within MC error)"


def _window_summary(per_window: pd.DataFrame) -> list[str]:
    stat = per_window[per_window.estimator_or_model == "outcome"].pivot_table(
        index="window", columns="metric", values="value", aggfunc="first"
    )
    rho = per_window[per_window.metric == "rho"]
    lines = [
        "**Windows.** Units are customers with a purchase in the 26 weeks before the window; the outcome is "
        "each unit's revenue (GBP) in the 8-week window, zero if it did not buy.",
        "",
        "| Window | Units | New customers | Mean revenue | Median | Skewness | Share with no purchase | "
        "Revenue share of top 1% | Covariates available |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for window, s in stat.sort_index().iterrows():
        covs = sorted(rho[rho.window == window].estimator_or_model)
        lines.append(
            f"| {_window_dates(window)} | {s.n_units:,.0f} | {s.n_new_customers:,.0f} | {s.outcome_mean:,.0f} | "
            f"{s.outcome_median:,.0f} | {s.outcome_skew:.1f} | {100 * s.outcome_zero_share:.0f}% | "
            f"{100 * s.outcome_top1pct_share:.0f}% | {', '.join(covs)} |"
        )
    return lines + [""]


def _coldstart_table(cold: pd.DataFrame) -> list[str]:
    """One row per window from the ``coldstart|`` rows: counts, ρ with and without a forecast's top unit, flags."""

    def pick(window: str, est: str, metric: str) -> float:
        rows = cold[
            (cold.window == window)
            & (cold.estimator_or_model == est)
            & (cold.metric == COLDSTART_PREFIX + metric)
        ]
        return float(rows.value.iloc[0]) if not rows.empty else float("nan")

    def pair(window: str, est: str, drop: str) -> str:
        return f"{pick(window, est, 'rho|drop=none'):.3f} / {pick(window, est, f'rho|drop=top_{drop}'):.3f}"

    def flag(value: float) -> str:
        return "—" if np.isnan(value) else ("yes" if value == 1 else "no")

    lines = [
        "**Cold-start units.** A cold-start unit is a unit whose first observed purchase falls in the 8 weeks "
        "before the window and fewer than 4 weeks before its start (the ETS forecaster fits no model to a series "
        "this short: mean of the observed weeks times 8). ρ is the Pearson correlation of the covariate with the "
        "window outcome, over all units and after removing the single unit with the largest value of the named "
        "forecast; the last column says whether that unit for ETS is a cold-start unit and whether it bought "
        "nothing in the window.",
        "",
        "| Window | Units | Cold-start units | ρ ETS (all / without its top unit) | "
        "ρ Chronos (all / without its top unit) | ρ 8-week mean (all / without the top-ETS unit) | "
        "Top ETS unit: cold-start / bought nothing |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for window in sorted(cold.window.unique()):
        cells = [
            _window_dates(window),
            f"{pick(window, 'units', 'n_units'):,.0f}",
            f"{pick(window, 'units', 'n_coldstart'):,.0f}",
            pair(window, "forecast_ets", "forecast_ets"),
            pair(window, "forecast_chronos", "forecast_chronos"),
            pair(window, "pre_mean_8w", "forecast_ets"),
            f"{flag(pick(window, 'forecast_ets', 'top_unit_is_coldstart'))} / "
            f"{flag(pick(window, 'forecast_ets', 'top_unit_zero_outcome'))}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def build(results: pd.DataFrame) -> None:
    """Write Table 5b (per design), its headline, the segment and cold-start tables and the G8 verdicts."""
    p5 = results[(results.phase == "P5") & (results.subset == SUBSET)]
    is_cold = p5.metric.str.startswith(COLDSTART_PREFIX, na=False)
    if is_cold.any():
        (RESULTS / "tables" / "p5b_coldstart.md").write_text("\n".join(_coldstart_table(p5[is_cold])) + "\n")
    p5 = p5[~is_cold]
    if p5.empty:
        return
    per_window = p5[p5.window != "pooled"]
    pooled = p5[p5.window == "pooled"]
    windows = per_window.window.nunique()
    runs = int(per_window.sims.max())
    out = _window_summary(per_window)
    g8_rows: list[dict[str, object]] = []
    for design in ("complete", "stratified"):
        out += [f"**{design.capitalize()} randomisation** ({windows} windows × {runs:,} re-randomisations; "
                "variance reduction, bias and units are means across the windows an estimator ran in, coverage and "
                "FPR are pooled over them)", "",
                "| Estimator | Windows | ρ | Variance reduction vs diff-in-means (range across windows) | "
                "Bias at δ = 1%, GBP | Coverage, δ = 1% | FPR, δ = 0 | Coverage, heterogeneous effect | "
                "Units for 80% power at δ = 1% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        units_metric = f"units_for_80pct_power|{design}|delta=0.01"
        dim_units = _mean(per_window, "diff_in_means", units_metric)
        failed = []
        for est, label in LABELS.items():
            cur = per_window[per_window.estimator_or_model == est]
            pool = pooled[pooled.estimator_or_model == est].set_index("metric")
            if cur.empty or f"coverage|{design}|delta=0.01" not in pool.index:
                continue
            vr = cur[cur.metric == f"variance_reduction|{design}"].value
            rho = per_window[
                (per_window.estimator_or_model == RHO_KEY.get(est, "")) & (per_window.metric == "rho")
            ].value
            units = _mean(per_window, est, units_metric)
            het = cur[cur.metric == f"coverage_heterogeneous|{design}|delta=0.01"].value.mean()
            cov = pool.loc[f"coverage|{design}|delta=0.01"]
            fpr = pool.loc[f"fpr|{design}|delta=0.0"]
            ok, failures = _gate(pool, design)
            if not ok:
                failed.append(f"{label}: " + ", ".join(failures))
            g8_rows.append({"design": design, "estimator": est, "coverage": float(cov.value), "fpr": float(fpr.value),
                            "runs": int(cov.sims), "pass": bool(ok)})  # fmt: skip
            is_base = est == "diff_in_means"
            same = dim_units.reindex(units.index)
            cells = [
                label,
                f"{units.size}",
                "—" if rho.empty else f"{rho.mean():.3f}",
                "0" if is_base else f"{100 * vr.mean():.1f}% ({100 * vr.min():.1f}–{100 * vr.max():.1f})",
                _bias_cell(cur[cur.metric == f"bias|{design}|delta=0.01"]),
                f"{100 * cov.value:.2f}%" + ("" if ok else " †"),
                f"{100 * fpr.value:.2f}%",
                f"{100 * het:.2f}%",
                f"{units.mean():,.0f}"
                + (
                    "" if is_base else f" ({100 * (1 - units.mean() / same.mean()):.0f}% fewer, same windows)"
                ),
            ]
            out.append("| " + " | ".join(cells) + " |")
        bands = []
        for total in sorted(
            pooled[pooled.metric == f"coverage|{design}|delta=0.01"].sims.dropna().unique(), reverse=True
        ):
            lo, hi = _band(0.95, int(total))
            flo, fhi = _band(0.05, int(total))
            bands.append(
                f"{int(total):,} runs: coverage {100 * lo:.2f}–{100 * hi:.2f}%, FPR {100 * flo:.2f}–{100 * fhi:.2f}%"
            )
        out += ["", "Gate G8 bands (99% Monte Carlo band for each estimator's pooled runs): " + "; ".join(bands)
                + ". † = coverage outside the band at some δ in (0, 0.5%, 1%, 2%, 5%) or FPR outside its band:"]  # fmt: skip
        out += [f"  {line}" for line in failed] if failed else ["  none."]
        out.append("")
    out += [
        "Under stratified assignment the difference in means is analysed without a stratum adjustment, so its "
        "interval is conservative by design (coverage above 95%, FPR below 5%); the gate there only fails an "
        "estimator that is anti-conservative.",
    ]
    (RESULTS / "tables" / "p5_table5b.md").write_text("\n".join(out) + "\n")
    # The headline is the stratified design: under complete randomisation most estimators over-cover
    # and fail G8, and an estimator that fails G8 is reported as failing and kept out of the headline.
    first = next(i for i, line in enumerate(out) if line.startswith("**Stratified"))
    (RESULTS / "tables" / "p5b_headline.md").write_text("\n".join(out[first:]).rstrip() + "\n")
    pd.DataFrame(g8_rows).to_json(RESULTS / "tables" / "p5b_g8.json", orient="records", indent=2)

    seg = per_window[per_window.metric.str.startswith("rho2|segment=")]
    if not seg.empty:
        rho_name = {v: k for k, v in RHO_KEY.items()}
        lines = [
            "| Covariate | " + " | ".join(col for _, col in SEGMENT_COLUMNS) + " |",
            "|---|" + "---:|" * len(SEGMENT_COLUMNS),
        ]
        covariates = sorted(
            seg.estimator_or_model.unique(),
            key=lambda c: list(RHO_KEY.values()).index(c) if c in rho_name else 99,
        )
        for cov in covariates:
            cells = []
            for label, _ in SEGMENT_COLUMNS:
                values = seg[(seg.estimator_or_model == cov) & (seg.metric == f"rho2|segment={label}")].value
                cells.append("—" if values.notna().sum() == 0 else f"{100 * values.mean():.1f}%")
            name = LABELS.get(rho_name.get(cov, ""), EXTRA_RHO_LABELS.get(cov, cov))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        new_share = seg[seg.metric == "rho2|segment=new"].n.mean()
        lines += ["", f"Units are split into thirds by their revenue in the 26 weeks before each window; \"new customers\" "
                  f"are units whose first observed purchase falls in the 8 weeks before the window (mean {new_share:,.0f} per "
                  f"window; purchases before 2009-12-01 are not in the data, so early windows count some returning "
                  f"customers as new). ρ² is the variance reduction a single covariate can deliver inside that group "
                  f"(mean over the windows in which the covariate exists; — = constant in the group)."]  # fmt: skip
        (RESULTS / "tables" / "p5b_segments.md").write_text("\n".join(lines) + "\n")

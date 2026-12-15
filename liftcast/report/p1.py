"""Tables and plots for phase P1 (engine validation on Criteo)."""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from liftcast.data.paths import DATA_ROOT, RESULTS
from liftcast.exp.multiple import holm
from liftcast.sim.aa import ALPHA, band

INK, GRID, ACCENT = "#1f2933", "#d9dee4", "#b5482a"
COLORS = {"welch": "#52606d", "cuped": "#2f6f8f", "cupac": "#b5482a", "delta": "#6b7f3a"}
LABEL = {
    "welch": "Welch",
    "cuped": "CUPED",
    "cupac": "CUPAC",
    "delta": "Delta",
    "naive_ratio": "Naive ratio SE",
}
METRIC_LABEL = {"visit": "visit", "conversion": "conversion", "conversion_per_visit": "conversion / visit"}


def style(ax: plt.Axes) -> None:
    """Shared minimal axis styling."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def _cell_parts(subset: str) -> tuple[str, str, str]:
    population, split, size = subset.split("_")
    return population, split.replace("-", "/"), size


def table1(results: pd.DataFrame) -> dict[str, object]:
    """A/A false-positive rates per cell, estimator and metric, plus the gate G4 verdict."""
    aa = results[(results.phase == "P1") & results.metric.str.startswith("aa_fpr:")].copy()
    if aa.empty:
        return {}
    aa["m"] = aa.metric.str.split(":").str[1]
    ks = results[(results.phase == "P1") & results.metric.str.startswith("aa_ks_p:")].copy()
    ks["m"] = ks.metric.str.split(":").str[1]
    lines = [
        "| Population | Split | n per experiment | Metric | Welch | CUPED | CUPAC | Delta (ratio) | Naive ratio SE | SRM test | Runs |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out_of_band: list[str] = []
    cells = aa[["subset", "sims"]].drop_duplicates().itertuples(index=False)
    order = sorted(
        cells,
        key=lambda c: (not c.subset.endswith("full"), c.subset.split("_")[0], c.subset.split("_")[1],
                       0 if c.subset.endswith("full") else int(c.subset.split("_")[2]), c.sims),
    )  # fmt: skip
    for subset, sims in order:
        cell = aa[(aa.subset == subset) & (aa.sims == sims)]
        runs = int(sims)
        lo, hi = band(ALPHA, runs)
        population, split, _ = _cell_parts(subset)
        n = int(cell.n.iloc[0])
        gated = n >= 100_000

        def val(est: str, metric: str, cell=cell, lo=lo, hi=hi, gated=gated, subset=subset, runs=runs) -> str:
            row = cell[(cell.estimator_or_model == est) & (cell.m == metric)]
            if row.empty:
                return ""
            v = float(row.value.iloc[0])
            inside = lo <= v <= hi
            if not inside and gated and est != "naive_ratio":
                out_of_band.append(f"{subset} {est}:{metric} = {v:.4f} ({runs:,} runs)")
            return f"{v:.4f}" + ("" if inside else " †")

        srm = val("srm", "arm_counts")
        for i, metric in enumerate(("visit", "conversion", "conversion_per_visit")):
            ratio = metric == "conversion_per_visit"
            cols = ["", "", "", val("delta", metric), val("naive_ratio", metric)] if ratio else [
                val("welch", metric), val("cuped", metric), val("cupac", metric), "", ""]  # fmt: skip
            lines.append(f"| {population} | {split} | {n:,} | {METRIC_LABEL[metric]} | " + " | ".join(cols)
                         + f" | {srm if i == 0 else ''} | {runs:,} |")  # fmt: skip
    runs_all = sorted(aa.sims.unique())
    bands = "; ".join(
        f"{int(r):,} runs: {band(ALPHA, int(r))[0]:.4f}–{band(ALPHA, int(r))[1]:.4f}" for r in runs_all
    )
    lines.append("")
    lines.append(f"Nominal rate 0.05. 99% Monte Carlo band ({bands}). † = outside the band for that run count. "
                 "Degenerate runs (an arm with no events, possible only at small n) count as non-rejections.")  # fmt: skip
    (RESULTS / "tables" / "p1_table1_aa.md").write_text("\n".join(lines) + "\n")

    # Gate G4, evaluated separately for each run count: n >= 100k cells, every estimator in band,
    # KS uniformity not rejected at 0.01 after Holm across the estimator x metric x cell grid.
    verdict: dict[str, object] = {"by_runs": {}}
    for runs in sorted(aa.sims.unique()):
        gated_ks = ks[
            (ks.n >= 100_000)
            & (ks.sims == runs)
            & (ks.estimator_or_model != "naive_ratio")
            & ks.value.notna()
        ]
        adj = holm(gated_ks.value.to_numpy()) if len(gated_ks) else np.array([])
        gated_fpr = aa[(aa.n >= 100_000) & (aa.sims == runs) & (aa.estimator_or_model != "naive_ratio")]
        if gated_fpr.empty:
            continue
        outside = [o for o in out_of_band if o.endswith(f"({int(runs):,} runs)")]
        lo, hi = band(ALPHA, int(runs))
        verdict["by_runs"][str(int(runs))] = {  # type: ignore[index]
            "cells_checked": len(gated_fpr), "band": [lo, hi],
            "fpr_min": float(gated_fpr.value.min()), "fpr_max": float(gated_fpr.value.max()),
            "out_of_band": outside, "ks_tests": len(gated_ks),
            "ks_min_holm_p": float(adj.min()) if adj.size else None,
            "ks_rejections_at_0.01": int((adj < 0.01).sum()) if adj.size else 0,
            "pass": not outside and not (adj < 0.01).any(),
        }  # fmt: skip
    (RESULTS / "tables" / "p1_g4.json").write_text(json.dumps(verdict, indent=2))
    return verdict


def aa_plots() -> None:
    """p-value histograms and QQ plots for the full control population, 50/50 split."""
    cache = DATA_ROOT / "cache" / "aa_pvalues"
    files = sorted(cache.glob("control_50-50_full_*.npz"), key=lambda p: int(p.stem.split("_")[-1]))
    if not files:
        return
    data = np.load(files[-1])
    runs = int(files[-1].stem.split("_")[-1])
    keys = [("welch", "visit"), ("cuped", "visit"), ("cupac", "visit"),
            ("welch", "conversion"), ("cupac", "conversion"), ("delta", "conversion_per_visit")]  # fmt: skip
    fig, axes = plt.subplots(2, 6, figsize=(17, 5.6), gridspec_kw={"height_ratios": [1, 1.25]})
    bins = np.linspace(0, 1, 21)
    lo, hi = stats.binom.ppf([0.005, 0.995], runs, 1 / 20)
    for j, (est, metric) in enumerate(keys):
        p = data[f"{est}|{metric}"]
        p = p[np.isfinite(p)]
        ax = axes[0, j]
        ax.hist(p, bins=bins, color=COLORS[est], alpha=0.85, edgecolor="white", linewidth=0.6)
        ax.axhspan(lo, hi, color=GRID, alpha=0.6, zorder=0)
        ax.axhline(runs / 20, color=INK, linewidth=0.8, linestyle="--")
        ax.set_title(f"{LABEL[est]} · {METRIC_LABEL[metric]}", fontsize=10, color=INK, loc="left")
        ax.set_xlim(0, 1)
        style(ax)
        if j == 0:
            ax.set_ylabel("experiments per bin", fontsize=9, color=INK)
        ax = axes[1, j]
        q = (np.arange(1, p.size + 1) - 0.5) / p.size
        ax.plot([1e-4, 1], [1e-4, 1], color=INK, linewidth=0.8, linestyle="--")
        ax.plot(q, np.sort(p), color=COLORS[est], linewidth=1.6)
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.set_xlim(1e-4, 1), ax.set_ylim(1e-4, 1)
        ax.set_xlabel("uniform quantile", fontsize=9, color=INK)
        if j == 0:
            ax.set_ylabel("observed p-value", fontsize=9, color=INK)
        style(ax)
    fig.suptitle(
        f"{runs:,} A/A tests on 2,096,937 real Criteo control users (50/50 fake split): p-values should be uniform. "
        "Grey band: 99% range for a flat histogram.", fontsize=11, color=INK, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / "plots" / "p1_aa_pvalues.png", dpi=160)
    plt.close(fig)


def table2(results: pd.DataFrame) -> None:
    """Real-effect sensitivity: rho, predicted and measured variance reduction, n for 80% power."""
    pw = results[(results.phase == "P1") & (results.subset == "real_effect_85-15")]
    if pw.empty:
        return
    g1_path = RESULTS / "tables" / "p1_g1_criteo_fidelity.json"
    corr = (
        json.loads(g1_path.read_text())["feature_outcome_correlation_train_buckets"]
        if g1_path.exists()
        else {}
    )
    cupac_rho = results[results.metric.str.startswith("rho_")].set_index("metric").value.to_dict()
    from liftcast.sim.columns import SINGLE_FEATURE

    lines = [
        "| Metric | Estimator | ρ (covariate, outcome) | Predicted reduction (ρ²) | Measured variance reduction (95% CI) | n for 80% power (95% CI) | n saved vs Welch |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    big = pw[pw.n == pw.n.max()]
    for metric in ("visit", "conversion"):
        nrows = pw[pw.metric == f"n_for_80pct_power:{metric}"].set_index("estimator_or_model")
        base_n = float(nrows.value.get("welch", np.nan))
        for est in ("welch", "cuped", "cupac"):
            if est == "welch":
                rho, name = None, "Welch"
            elif est == "cuped":
                feat = SINGLE_FEATURE[metric]
                rho, name = corr.get(f"{metric}|{feat}"), f"CUPED (best single feature, {feat})"
            else:
                rho, name = (
                    cupac_rho.get(f"rho_{metric}"),
                    "CUPAC (12 features, 5-fold cross-fitted LightGBM)",
                )
            vr = big[(big.metric == f"variance_reduction:{metric}") & (big.estimator_or_model == est)]
            vr_s = (
                "—"
                if vr.empty
                else f"{100 * vr.value.iloc[0]:.1f}% ({100 * vr.ci_low.iloc[0]:.1f}–{100 * vr.ci_high.iloc[0]:.1f})"
            )
            if est in nrows.index and np.isfinite(nrows.value[est]):
                r = nrows.loc[est]
                n_s = f"{r.value:,.0f} ({r.ci_low:,.0f}–{r.ci_high:,.0f})"
                saved = (
                    "—"
                    if est == "welch" or not np.isfinite(base_n)
                    else f"{100 * (1 - r.value / base_n):.1f}%"
                )
            else:
                n_s, saved = "outside simulated range", "—"
            rho_s = "—" if rho is None else f"{rho:.3f}"
            rho2_s = "—" if rho is None else f"{100 * rho**2:.1f}%"
            lines.append(f"| {metric} | {name} | {rho_s} | {rho2_s} | {vr_s} | {n_s} | {saved} |")
    draws = int(pw.sims.max())
    lines += ["", f"{draws:,} stratified draws per sample size at the experiment's real 85/15 split. Variance reduction is "
              f"1 − Var(adjusted estimate)/Var(Welch estimate) across draws at n = {int(pw.n.max()):,}. "
              "ρ for CUPED is measured on train buckets 0–699; ρ for CUPAC is the out-of-fold prediction's correlation "
              "with the outcome on all rows."]  # fmt: skip
    (RESULTS / "tables" / "p1_table2_sensitivity.md").write_text("\n".join(lines) + "\n")

    # Gate G5: Welch empirical power vs analytic power, within Monte Carlo error at every n.
    rows, ok = [], True
    for metric in ("visit", "conversion"):
        emp = pw[(pw.metric == f"power:{metric}") & (pw.estimator_or_model == "welch")].set_index("n")
        ana = pw[(pw.metric == f"power:{metric}") & (pw.estimator_or_model == "welch_analytic")].set_index(
            "n"
        )
        for n in emp.index:
            e, a, sims = float(emp.value[n]), float(ana.value[n]), int(emp.sims[n])
            half = 2.576 * np.sqrt(max(a * (1 - a), 1e-12) / sims)
            inside = abs(e - a) <= half
            ok &= bool(inside)
            rows.append({"metric": metric, "n": int(n), "empirical": e, "analytic": a, "mc_half_width_99": half,
                         "within": bool(inside)})  # fmt: skip
    (RESULTS / "tables" / "p1_g5.json").write_text(json.dumps({"pass": ok, "rows": rows}, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, metric in zip(axes, ("visit", "conversion"), strict=True):
        for est in ("welch", "cuped", "cupac"):
            cur = pw[(pw.metric == f"power:{metric}") & (pw.estimator_or_model == est)].sort_values("n")
            ax.plot(
                cur.n, cur.value, marker="o", markersize=4, color=COLORS[est], label=LABEL[est], linewidth=1.8
            )
            ax.fill_between(cur.n, cur.ci_low, cur.ci_high, color=COLORS[est], alpha=0.15, linewidth=0)
        ana = pw[(pw.metric == f"power:{metric}") & (pw.estimator_or_model == "welch_analytic")].sort_values(
            "n"
        )
        ax.plot(ana.n, ana.value, color=INK, linestyle=":", linewidth=1.2, label="Welch, analytic")
        ax.axhline(0.8, color=GRID, linewidth=1)
        ax.set_xscale("log")
        ax.set_title(f"Power to detect the real effect on {metric}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("users in the experiment (85/15 split)", fontsize=9, color=INK)
        style(ax)
    axes[0].set_ylabel("share of experiments with p < 0.05", fontsize=9, color=INK)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "p1_power_curves.png", dpi=160)
    plt.close(fig)


def build(results: pd.DataFrame) -> None:
    """Build every P1 artefact."""
    verdict = table1(results)
    aa_plots()
    table2(results)
    gate_notes()
    for runs, v in verdict.get("by_runs", {}).items():  # type: ignore[union-attr]
        print(f"G4 @ {runs} runs:", "pass" if v["pass"] else "FAIL", v["out_of_band"])


def gate_notes() -> None:
    """Render the G1, G4 and G5 JSON verdicts as short Markdown blocks for the docs."""
    tables = RESULTS / "tables"
    g1_path, g4_path, g5_path = (
        tables / "p1_g1_criteo_fidelity.json",
        tables / "p1_g4.json",
        tables / "p1_g5.json",
    )
    if g1_path.exists():
        g1 = json.loads(g1_path.read_text())
        m, pub, srm = g1["measured"], g1["published"], g1["srm"]
        worst = max(g1["smd"], key=lambda f: abs(g1["smd"][f]))
        lines = [
            f"**G1 (Criteo fidelity): {'pass' if g1['g1_pass'] else 'FAIL'}.** "
            f"Rows {m['rows']:,} (published {pub['rows']:,}); treatment share {m['treatment_ratio']:.4f} "
            f"({pub['treatment_ratio']}); visit rate {100 * m['visit_rate']:.2f}% ({100 * pub['visit_rate']:.2f}%); "
            f"conversion rate {100 * m['conversion_rate']:.2f}% ({100 * pub['conversion_rate']:.2f}%).",
            "",
            f"- **Sample ratio:** observed {srm['observed'][0]:,} / {srm['observed'][1]:,} against the designed 85/15: "
            f"χ² = {srm['chi2']:.2g}, p = {srm['p_value']:.4f}. No mismatch. The split is closer to 85/15 than random "
            "assignment would give (a binomial draw would be off by thousands of users), which is consistent with the "
            "dataset having been subsampled to an exact ratio.",
            f"- **Covariate balance:** the largest standardised mean difference between arms is "
            f"{g1['max_abs_smd']:.3f} ({worst}). That is small in absolute terms but far outside sampling error at "
            f"14M rows. A classifier predicting treatment from the 12 features reaches AUC "
            f"{g1['treatment_classifier_auc']:.4f} on a 2M-row sample (shuffled-label reference "
            f"{g1['shuffled_label_auc']:.4f}). The arms are therefore *not* perfectly exchangeable on covariates.",
            "- **How the engine handles it:** the A/A simulations split users *within* one arm, so they are "
            "unaffected. For the real treatment-versus-control comparison, the unadjusted and covariate-adjusted "
            "estimates differ because the covariate means differ between arms; both are reported, and the difference "
            "is attributed to this imbalance rather than averaged away.",
        ]
        (tables / "p1_g1.md").write_text("\n".join(lines) + "\n")
    if g4_path.exists():
        g4 = json.loads(g4_path.read_text())
        lines = []
        for runs, v in g4["by_runs"].items():
            text = (
                f"**G4 (A/A calibration, n ≥ 100k) at {int(runs):,} runs per cell: {'pass' if v['pass'] else 'FAIL'}.** "
                f"{v['cells_checked']} estimator × metric × cell false-positive rates range from {v['fpr_min']:.4f} to "
                f"{v['fpr_max']:.4f} against a 99% Monte Carlo band of {v['band'][0]:.4f}–{v['band'][1]:.4f}. "
            )
            text += (
                "All are inside the band. "
                if not v["out_of_band"]
                else f"Outside: {'; '.join(v['out_of_band'])}. "
            )
            text += (
                f"KS tests of p-value uniformity: {v['ks_tests']} tests, smallest Holm-adjusted p = "
                f"{v['ks_min_holm_p']:.3f}, {v['ks_rejections_at_0.01']} rejections at 0.01."
            )
            lines += [text, ""]
        (tables / "p1_g4.md").write_text("\n".join(lines))
    if g5_path.exists():
        g5 = json.loads(g5_path.read_text())
        worst = max(g5["rows"], key=lambda r: abs(r["empirical"] - r["analytic"]) / r["mc_half_width_99"])
        outside = [r for r in g5["rows"] if not r["within"]]
        text = (
            f"**G5 (Welch empirical vs analytic power): {'pass' if g5['pass'] else 'FAIL'}.** "
            f"{len(g5['rows']) - len(outside)} of {len(g5['rows'])} (metric, n) cells agree within the 99% Monte Carlo "
            f"half-width. Largest gap relative to that half-width: {worst['metric']} at n = {worst['n']:,}, empirical "
            f"{worst['empirical']:.4f} vs analytic {worst['analytic']:.4f} (half-width {worst['mc_half_width_99']:.4f})."
        )
        (tables / "p1_g5.md").write_text(text + "\n")

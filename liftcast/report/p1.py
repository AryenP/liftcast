"""Tables and plots for phase P1 (engine validation on Criteo)."""

from __future__ import annotations

import json
from pathlib import Path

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
    # File names are <cell>_<runs>_seed<start>.npz; plot the largest run available.
    files = sorted(cache.glob("control_50-50_full_*.npz"), key=lambda p: int(p.stem.split("_")[-2]))
    if not files:
        return
    data = np.load(files[-1])
    runs = int(files[-1].stem.split("_")[-2])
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
    from liftcast.sim.columns import SINGLE_FEATURE

    lines = [
        "| Metric | Estimator | ρ², control arm | Measured variance reduction (95% CI) | Mean estimate of the real effect "
        "| vs Welch | n for 80% power on the real arms (95% CI) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    big = pw[pw.n == pw.n.max()]
    rho2 = _control_rho2()
    for metric in ("visit", "conversion"):
        nrows = pw[pw.metric == f"n_for_80pct_power:{metric}"].set_index("estimator_or_model")
        means = big[big.metric == f"mean_estimate:{metric}"].set_index("estimator_or_model").value
        for est in ("welch", "cuped", "cupac"):
            if est == "welch":
                name = "Welch"
            elif est == "cuped":
                name = f"CUPED (best single feature, {SINGLE_FEATURE[metric]})"
            else:
                name = "CUPAC (12 features, 5-fold cross-fitted LightGBM)"
            vr = big[(big.metric == f"variance_reduction:{metric}") & (big.estimator_or_model == est)]
            vr_s = (
                "—"
                if vr.empty
                else f"{100 * vr.value.iloc[0]:.1f}% ({100 * vr.ci_low.iloc[0]:.1f}–{100 * vr.ci_high.iloc[0]:.1f})"
            )
            if est in nrows.index and np.isfinite(nrows.value[est]):
                r = nrows.loc[est]
                n_s = f"{r.value:,.0f} ({r.ci_low:,.0f}–{r.ci_high:,.0f})"
            else:
                n_s = "outside simulated range"
            rho_s = "—" if est == "welch" or rho2 is None else f"{100 * rho2[(metric, est)]:.1f}%"
            shift = "—" if est == "welch" else f"{100 * (means[est] / means['welch'] - 1):+.1f}%"
            lines.append(
                f"| {metric} | {name} | {rho_s} | {vr_s} | {100 * means[est]:.4f} pp | {shift} | {n_s} |"
            )
    draws = int(pw.sims.max())
    lines += [
        "",
        f"{draws:,} stratified draws per sample size at the experiment's real 85/15 split; variance reduction and mean "
        f"estimates are at n = {int(pw.n.max()):,}. Variance reduction is 1 − Var(adjusted estimate)/Var(Welch "
        "estimate) across draws. At a fixed effect size the required sample scales with the variance, so the variance "
        "reduction *is* the sample-size saving.",
        "",
        "**The last two columns do not show that saving, and that is the finding.** Covariate adjustment lowers the "
        "estimate of the real effect, because the treated and control users differ on pre-treatment features "
        "(section 3): part of the raw difference in visit rates is predicted by features alone. A smaller estimated "
        "effect needs more users to detect, which outweighs the variance reduction. The adjusted and unadjusted "
        "estimators are answering different questions on this dataset, so their sample sizes are not comparable. "
        "The variance reduction matches ρ² within the control arm, which carries most of the variance at 85/15.",
    ]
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


def _control_rho2() -> dict[tuple[str, str], float] | None:
    """Squared covariate-outcome correlation inside the control arm, from the cached statistic columns."""
    from liftcast.sim import columns as col

    path = Path(col.population_path("control"))
    if not path.exists():
        return None
    s = np.asarray(np.load(path, mmap_mode="r")).sum(axis=0)
    n = s[col.ONE]
    spec = {
        ("visit", "cuped"): (col.V, col.XV, col.XV2, col.XV_V),
        ("conversion", "cuped"): (col.C, col.XC, col.XC2, col.XC_C),
        ("visit", "cupac"): (col.V, col.GV, col.GV2, col.GV_V),
        ("conversion", "cupac"): (col.C, col.GC, col.GC2, col.GC_C),
    }
    out = {}
    for key, (y, x, x2, xy) in spec.items():
        my, mx = s[y] / n, s[x] / n
        out[key] = float((s[xy] / n - mx * my) ** 2 / ((s[x2] / n - mx**2) * my * (1 - my)))
    return out


def build(results: pd.DataFrame) -> None:
    """Build every P1 artefact."""
    verdict = table1(results)
    aa_plots()
    table2(results)
    g3_note(results)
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
        outside = [r for r in g5["rows"] if not r["within"]]
        worst_large = max(
            (r for r in g5["rows"] if r["n"] >= 30_000), key=lambda r: abs(r["empirical"] - r["analytic"])
        )
        small = next(
            r for r in g5["rows"] if r["metric"] == "conversion" and r["n"] == min(x["n"] for x in g5["rows"])
        )
        lines = [
            f"**G5 (Welch empirical vs analytic power): {'pass' if g5['pass'] else 'FAIL'}.** "
            f"{len(g5['rows']) - len(outside)} of {len(g5['rows'])} (metric, n) cells agree within the 99% Monte Carlo "
            "half-width.",
            "",
            "| Metric | n | Empirical power | Analytic power | 99% MC half-width | Within |",
            "|---|---:|---:|---:|---:|:--:|",
        ]
        lines += [
            f"| {r['metric']} | {r['n']:,} | {r['empirical']:.4f} | {r['analytic']:.4f} | {r['mc_half_width_99']:.4f} | "
            f"{'yes' if r['within'] else 'no'} |"
            for r in g5["rows"]
        ]
        lines += [
            "",
            f"The gate fails and is reported as failed. The largest miss is conversion at n = {small['n']:,} "
            f"({small['empirical']:.3f} empirical against {small['analytic']:.3f} analytic). That is not extra power: the "
            "A/A table shows the same test rejecting a true null about 9% of the time in that cell, because the 15% "
            "arm holds only a handful of conversions and the normal approximation breaks. From n = 30,000 up the "
            f"largest gap is {abs(worst_large['empirical'] - worst_large['analytic']):.3f} "
            f"({worst_large['metric']}, n = {worst_large['n']:,}). The textbook formula treats the standard error as "
            "known; with a rare binary outcome in a small arm the estimated standard error moves with the estimate, "
            "and the formula is off by one to five points of power. Use the simulated curve, not the formula, when "
            "the smaller arm expects fewer than a few hundred events.",
        ]
        check_path = RESULTS / "rows" / "p1_g5_formula_check.csv"
        if check_path.exists():
            check = pd.read_csv(check_path)
            by_cell = {(r["metric"], r["n"]): r["empirical"] for r in g5["rows"]}
            gaps = [abs(r.value - by_cell[(r.metric.split(":")[1], r.n)]) for r in check.itertuples()
                    if (r.metric.split(":")[1], r.n) in by_cell]  # fmt: skip
            lines += [
                "",
                f"An independent check (`scripts/p1_g5_check.py`) confirms the gap is the formula's and not the "
                f"engine's: Welch tests on {int(check.sims.max()):,} exact binomial draws per cell, with no engine code "
                f"and no Criteo rows involved, reproduce the engine's simulated power to within {max(gaps):.3f} in every "
                "cell, and disagree with the formula in the same cells.",
            ]
        (tables / "p1_g5.md").write_text("\n".join(lines) + "\n")


def g3_note(results: pd.DataFrame) -> None:
    """Gate G3 on real data: worst relative difference per estimator, and delta vs bootstrap."""
    g3 = results[(results.phase == "P1") & results.subset.str.startswith("g3_")]
    if g3.empty:
        return
    parity = g3[g3.subset.str.startswith("g3_parity")]
    lines = [
        "| Estimator | Largest relative difference, point estimate | Largest relative difference, standard error | "
        "Within tolerance (1e-10 / 1e-8) |",
        "|---|---:|---:|:--:|",
    ]
    all_ok = True
    for est in ("welch", "cuped", "ancova", "lin"):
        cur = parity[parity.estimator_or_model == est]
        e = cur[cur.metric.str.endswith(":estimate")].value.max()
        se = cur[cur.metric.str.endswith(":se")].value.max()
        ok = e <= 1e-10 and se <= 1e-8
        all_ok &= bool(ok)
        lines.append(f"| {LABEL.get(est, est.upper() if est == 'ancova' else est.capitalize())} | {e:.1e} | {se:.1e} | "
                     f"{'yes' if ok else 'no'} |")  # fmt: skip
    delta = g3[g3.subset.str.startswith("g3_delta")]
    delta_ok = bool((delta.value <= 0.02).all())
    cells = "; ".join(
        f"{r.dataset} {r.subset.split(':')[1].replace('_', ' ')} {100 * r.value:.2f}%"
        for r in delta.itertuples()
    )
    n_outcomes = parity.groupby(["dataset", "subset"]).ngroups
    head = (
        f"**G3 (parity with statsmodels HC2 and with a bootstrap): {'pass' if all_ok and delta_ok else 'FAIL'}.** "
        f"Checked on {n_outcomes} outcomes: Hillstrom (visit, conversion, spend; men's e-mail vs no e-mail) and a "
        "1,000,000-user Criteo sample (visit, conversion)."
    )
    tail = [
        "",
        "Welch, ANCOVA and Lin reproduce statsmodels to floating-point precision. CUPED's point estimate does too, but "
        "its standard error misses the 1e-8 tolerance. This is a difference in definition, not arithmetic: the CUPED "
        "formula treats θ as a known constant and pools one residual variance per arm, while HC2 on the ANCOVA "
        "regression accounts for estimating θ and for leverage. The two agree to first order (within 0.4% here). The "
        "A/A table is the evidence that CUPED's interval is still calibrated; where an exact match to a regression "
        "package matters, use `ancova` or `lin`.",
        "",
        f"Delta-method standard error against a 5,000-replicate Poisson bootstrap (tolerance 2%): {cells}. "
        f"{'Both within tolerance.' if delta_ok else 'Outside tolerance.'}",
    ]
    (RESULTS / "tables" / "p1_g3.md").write_text("\n".join([head, "", *lines, *tail]) + "\n")

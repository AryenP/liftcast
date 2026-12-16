"""Table 6, the Qini-curve plot and the two findings of P6, built from ``results/rows`` only.

Reads ``results/rows/p6_criteo_<learner>.csv``, ``results/rows/p6_criteo_paired.csv`` and the
policy-curve / calibration rows ``results/rows/p6_curves*.csv``; no data set, model or cache is
touched. Writes ``results/tables/p6_table6.md``, ``results/tables/p6_findings.md``,
``results/tables/p6_calibration.md`` and the plots ``p6_qini_curves.png``, ``p6_policy_curve.png``
and ``p6_cate_calibration.png`` under ``results/plots``.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liftcast.data.paths import RESULTS

ORDER = ["T", "TO", "X", "DR", "CF", "S", "R", "random"]
NAMES = {
    "T": "T-learner",
    "TO": "Transformed outcome",
    "X": "X-learner",
    "DR": "DR-learner",
    "CF": "Causal forest",
    "S": "S-learner",
    "R": "R-learner",
    "random": "Random targeting",
}
COLORS = {
    "T": "#0072B2",
    "TO": "#E69F00",
    "X": "#009E73",
    "DR": "#D55E00",
    "CF": "#882255",
    "S": "#CC79A7",
    "R": "#56B4E9",
    "random": "#666666",
}
RANKED_BY = {"qini": "Qini", "auuc": "AUUC", "policy_top20": "policy value (top 20%)"}


def load() -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    rows = RESULTS / "rows"
    per = {
        name: pd.read_csv(rows / f"p6_criteo_{name}.csv")
        for name in ORDER
        if (rows / f"p6_criteo_{name}.csv").exists()
    }
    if "T" not in per:
        raise SystemExit("run scripts/p6_criteo.py --learner T first")
    curve_files = sorted(rows.glob("p6_curves*.csv"))
    curves = (
        pd.concat([pd.read_csv(f) for f in curve_files], ignore_index=True) if curve_files else pd.DataFrame()
    )
    return per, pd.read_csv(rows / "p6_criteo_paired.csv"), curves


def scalar(df: pd.DataFrame, metric: str) -> pd.Series:
    return df[df["metric"] == metric].iloc[0]


def with_ci(row: pd.Series, fmt: str, scale: float = 1.0) -> str:
    return (
        f"{format(row['value'] * scale, fmt)} "
        f"({format(row['ci_low'] * scale, fmt)}, {format(row['ci_high'] * scale, fmt)})"
    )


def paired(pairs: pd.DataFrame, a: str, b: str, metric: str) -> tuple[float, float, float]:
    """Difference ``a - b`` with its paired interval, whichever way the pair was stored."""
    hit = pairs[(pairs["estimator_or_model"] == f"{a}_minus_{b}") & (pairs["metric"] == metric)]
    if len(hit):
        row = hit.iloc[0]
        return row["value"], row["ci_low"], row["ci_high"]
    row = pairs[(pairs["estimator_or_model"] == f"{b}_minus_{a}") & (pairs["metric"] == metric)].iloc[0]
    return -row["value"], -row["ci_high"], -row["ci_low"]


def table6(per: dict[str, pd.DataFrame]) -> str:
    n_test = int(scalar(per["T"], "qini")["n"])
    treat_all = scalar(per["T"], "policy_treat_all")["value"]
    treat_none = scalar(per["T"], "policy_treat_none")["value"]
    lines = [
        f"Criteo Uplift v2.1, outcome `visit`, test buckets 700-999 (n = {n_test:,}), known propensity "
        "0.85. Intervals are 95% percentile bootstrap over the 300 test buckets (1,000 replicates).",
        "Policy value is the IPW mean visits per user; shown per 1,000 users as top-20% policy "
        f"minus treat-all (treat-all = {1000 * treat_all:.2f}, treat-none = {1000 * treat_none:.2f}).",
        "",
        "| Learner | Qini (95% CI) | AUUC (95% CI) | Uplift@10% | Policy value top 20% vs treat-all "
        "(visits per 1,000 users) | Incremental visits captured by top 20% | Train wall time | Peak RAM "
        "| n train |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, df in per.items():
        n_train = int(scalar(df, "n_train")["value"])
        lines.append(
            f"| {NAMES[name]} | {with_ci(scalar(df, 'qini'), '.4f')} | {with_ci(scalar(df, 'auuc'), '.4f')} "
            f"| {scalar(df, 'uplift@10')['value']:.4f} "
            f"| {with_ci(scalar(df, 'policy_top20_minus_treat_all'), '.2f', 1000)} "
            f"| {with_ci(scalar(df, 'captured_top20'), '.1f', 100)}% "
            f"| {scalar(df, 'train_wall_s')['value']:.0f} s | {scalar(df, 'qini')['peak_rss_mb']:.0f} MiB "
            f"| {n_train:,} |"
        )
    if "CF" in per:
        n_train = int(scalar(per["CF"], "n_train")["value"])
        found = re.search(r"train buckets (\d+-\d+)", str(scalar(per["CF"], "qini")["notes"]))
        where = f" (train buckets {found.group(1)})" if found else ""
        lines += [
            "",
            f"The causal forest (EconML 0.17.1 `grf.CausalForest`, 200 honest trees, hyperparameters fixed in "
            f"advance) was fitted on {n_train:,} train users{where}, not the whole train split, so its train wall "
            "time and peak RAM are not comparable with the other rows.",
        ]
    return "\n".join(lines) + "\n"


def rank(per: dict[str, pd.DataFrame], metric: str) -> list[str]:
    models = [name for name in per if name != "random"]
    return sorted(models, key=lambda name: -scalar(per[name], metric)["value"])


def findings(per: dict[str, pd.DataFrame], pairs: pd.DataFrame) -> str:
    models = [name for name in per if name != "random"]
    qini = {name: scalar(per[name], "qini") for name in per}
    n_test = int(qini["T"]["n"])
    disjoint = [
        (a, b)
        for i, a in enumerate(models)
        for b in models[i + 1 :]
        if qini[a]["ci_low"] > qini[b]["ci_high"] or qini[b]["ci_low"] > qini[a]["ci_high"]
    ]
    order = rank(per, "qini")
    best = order[0]
    rival = "T" if best != "T" else order[1]
    diff, low, high = paired(pairs, best, rival, "qini")
    out = [
        "# P6 findings (Criteo test buckets 700-999)",
        "",
        f"## 1. Can {n_test:,} test users separate the learners?",
        "",
        "Qini coefficient with its 95% bucket-bootstrap interval:",
        "",
    ]
    out += [f"- {NAMES[name]}: {with_ci(qini[name], '.4f')}" for name in per]
    out.append("")
    if disjoint:
        text = "; ".join(f"{NAMES[a]} vs {NAMES[b]}" for a, b in disjoint)
        out.append(f"Disjoint Qini intervals among the fitted learners: {text}.")
    else:
        out.append("No two fitted learners have disjoint Qini intervals.")
    if "random" in per:
        above = [NAMES[name] for name in models if qini[name]["ci_low"] > qini["random"]["ci_high"]]
        out.append(
            f"Intervals entirely above random targeting's: {', '.join(above) if above else 'none'} "
            f"({len(above)} of {len(models)})."
        )
    verdict = "excludes zero" if low > 0 or high < 0 else "includes zero"
    out += [
        "",
        f"Best learner by Qini: {NAMES[best]}. Paired bootstrap of the Qini difference "
        f"{NAMES[best]} minus {NAMES[rival]}: {diff:+.4f} (95% CI {low:+.4f}, {high:+.4f}), which {verdict}.",
        "The paired interval uses the same 1,000 bucket resamples for both learners, so it is the one "
        "to read for a comparison; overlap of two separate intervals is a weaker test.",
        "",
        "Paired Qini differences against the T-learner:",
        "",
    ]
    for name in models:
        if name != "T":
            d, lo, hi = paired(pairs, name, "T", "qini")
            out.append(f"- {NAMES[name]} minus T-learner: {d:+.4f} (95% CI {lo:+.4f}, {hi:+.4f})")
    ranks = {metric: rank(per, metric) for metric in RANKED_BY}
    out += ["", "## 2. Do Qini, AUUC and policy value rank the learners the same way?", ""]
    for metric, label in RANKED_BY.items():
        scale, fmt = (1000, ".2f") if metric == "policy_top20" else (1, ".4f")
        cells = [
            f"{name} ({format(scalar(per[name], metric)['value'] * scale, fmt)})" for name in ranks[metric]
        ]
        unit = ", visits per 1,000 users" if metric == "policy_top20" else ""
        out.append(f"- By {label}{unit}: " + " > ".join(cells))
    out.append("")
    same = len({tuple(order) for order in ranks.values()}) == 1
    if same:
        out.append("All three metrics give the same order.")
    else:
        out.append("The orders differ:")
        out.append("")
        for metric, label in RANKED_BY.items():
            if metric == "qini":
                continue
            moved = [
                f"{name} is #{ranks['qini'].index(name) + 1} by Qini and #{ranks[metric].index(name) + 1} by {label}"
                for name in models
                if ranks["qini"].index(name) != ranks[metric].index(name)
            ]
            out.append(f"- Qini vs {label}: " + ("; ".join(moved) if moved else "same order") + ".")
        out += ["", "Paired intervals for the pairs whose order flips between metrics:", ""]
        flips = [
            (a, b)
            for i, a in enumerate(models)
            for b in models[i + 1 :]
            if len({ranks[m].index(a) < ranks[m].index(b) for m in RANKED_BY}) > 1
        ]
        for a, b in flips:
            parts = []
            for metric, label in RANKED_BY.items():
                scale, fmt = (1000, "+.2f") if metric == "policy_top20" else (1, "+.4f")
                d, lo, hi = paired(pairs, a, b, metric)
                parts.append(
                    f"{label} {format(d * scale, fmt)} ({format(lo * scale, fmt)}, {format(hi * scale, fmt)})"
                )
            out.append(f"- {a} minus {b}: " + "; ".join(parts))
    out += [
        "",
        "Qini and AUUC integrate over every targeting depth; the policy value looks at one depth "
        "(20%). A learner can order the top fifth well and the rest poorly, or the reverse, so the "
        "three need not agree.",
        "",
    ]
    return "\n".join(out)


def plot(per: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    end = None
    for name, df in per.items():
        curve = df[df["metric"] == "qini_curve"].sort_values("window")
        x = np.r_[0.0, curve["window"].to_numpy(dtype=float)]
        value, low, high = (1000 * np.r_[0.0, curve[c].to_numpy()] for c in ("value", "ci_low", "ci_high"))
        if end is None:
            end = value[-1]
        style = {"color": COLORS[name], "lw": 1.6, "ls": "--" if name == "random" else "-"}
        for ax, offset in zip(axes, (0.0, end * x), strict=True):
            ax.plot(100 * x, value - offset, label=NAMES[name], **style)
            ax.fill_between(100 * x, low - offset, high - offset, color=COLORS[name], alpha=0.12, lw=0)
    axes[0].plot([0, 100], [0, end], color="black", lw=0.8, ls=":", label="Random (straight line)")
    axes[1].axhline(0, color="black", lw=0.8, ls=":")
    axes[0].set_ylabel("Incremental visits per 1,000 test users (Qini curve)")
    axes[1].set_ylabel("Qini curve minus the random straight line")
    for ax in axes:
        ax.set_xlabel("Share of users treated, highest predicted uplift first (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Criteo test buckets 700-999: Qini curves with 95% bucket-bootstrap bands", fontsize=10)
    out = RESULTS / "plots" / "p6_qini_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def curve_learners(curves: pd.DataFrame) -> list[str]:
    present = set(curves["estimator_or_model"]) if len(curves) else set()
    return [name for name in ORDER if name in present]


def curve_values(curves: pd.DataFrame, name: str, prefix: str) -> pd.DataFrame:
    """Rows of one learner whose metric starts with ``prefix``, in window order."""
    hit = curves[(curves["estimator_or_model"] == name) & curves["metric"].str.startswith(prefix)]
    return hit.sort_values("window")


def plot_policy_curve(curves: pd.DataFrame) -> None:
    """Policy value against targeting depth: absolute (left) and relative to treat-all (right)."""
    learners = curve_learners(curves)
    if not learners:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    first = curves[curves["estimator_or_model"] == learners[0]].set_index("metric")
    treat_all, treat_none = (first.loc[f"policy_value_{n}", "value"] for n in ("treat_all", "treat_none"))
    for name in learners:
        rows = curve_values(curves, name, "policy_value_top")
        x = 100 * rows["window"].to_numpy(dtype=float)
        value, low, high = (rows[c].to_numpy(dtype=float) for c in ("value", "ci_low", "ci_high"))
        style = {"color": COLORS[name], "lw": 1.6, "ls": "--" if name == "random" else "-"}
        axes[0].plot(x, value, label=NAMES[name], **style)
        axes[0].fill_between(x, low, high, color=COLORS[name], alpha=0.12, lw=0)
        if name != "random":
            axes[1].plot(x, value - treat_all, label=NAMES[name], **style)
            axes[1].fill_between(x, low - treat_all, high - treat_all, color=COLORS[name], alpha=0.12, lw=0)
    axes[0].axhline(treat_all, color="black", lw=0.8, ls=":", label=f"Treat all ({treat_all:.2f})")
    axes[0].axhline(treat_none, color="black", lw=0.8, ls="-.", label=f"Treat none ({treat_none:.2f})")
    axes[1].axhline(0, color="black", lw=0.8, ls=":")
    axes[0].set_ylabel("IPW visits per 1,000 users under the policy")
    axes[1].set_ylabel("Policy value minus treat-all (visits per 1,000 users)")
    axes[1].set_title("Fitted learners only", fontsize=9)
    for ax in axes:
        ax.set_xlabel("Share of users treated, highest predicted uplift first (%)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle(
        "Criteo test buckets 700-999: value of treating the top k% by predicted uplift, 95% bucket-bootstrap bands",
        fontsize=10,
    )
    out = RESULTS / "plots" / "p6_policy_curve.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def plot_calibration(curves: pd.DataFrame) -> None:
    """Observed against predicted uplift per decile, with the identity line; all deciles and a zoom."""
    learners = [name for name in curve_learners(curves) if name != "random"]
    if not learners:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for name in learners:
        pred = curve_values(curves, name, "calib_decile_").query(
            "metric.str.endswith('_pred')", engine="python"
        )
        obs = curve_values(curves, name, "calib_decile_").query(
            "metric.str.endswith('_obs')", engine="python"
        )
        x = pred["value"].to_numpy(dtype=float)
        y, low, high = (obs[c].to_numpy(dtype=float) for c in ("value", "ci_low", "ci_high"))
        for ax in axes:
            ax.errorbar(
                x,
                y,
                yerr=[y - low, high - y],
                fmt="o-",
                ms=3.5,
                lw=1.0,
                capsize=2,
                color=COLORS[name],
                label=NAMES[name],
            )
    limit = 0.012
    for ax, span in zip(axes, (None, limit), strict=True):
        lo, hi = ax.get_xlim() if span is None else (-span, span)
        lo, hi = min(lo, ax.get_ylim()[0]), max(hi, ax.get_ylim()[1])
        if span is not None:
            lo, hi = -span, span
        ax.plot([lo, hi], [lo, hi], color="black", lw=0.8, ls=":", label="Observed = predicted")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Mean predicted uplift in the decile (visit probability)")
        ax.set_ylabel("Observed uplift: treated minus control visit rate")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_title("All ten deciles", fontsize=9)
    axes[1].set_title(f"Zoom: |uplift| < {limit}", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(
        "Criteo test buckets 700-999: CATE calibration by decile of predicted uplift, 95% bucket-bootstrap bars",
        fontsize=10,
    )
    out = RESULTS / "plots" / "p6_cate_calibration.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


def calibration_table(curves: pd.DataFrame) -> str:
    learners = curve_learners(curves)
    if not learners:
        return "No calibration rows yet: run scripts/p6_curves.py.\n"
    first = curves[curves["estimator_or_model"] == learners[0]].set_index("metric")
    overall = first.loc["calib_overall_obs"]
    n_test = int(first["n"].iloc[0])
    lines = [
        f"CATE calibration on Criteo test buckets 700-999 (n = {n_test:,}). Users are split into ten "
        "equal-count deciles of predicted uplift (decile 1 = highest predicted; tied scores ranked in a fixed "
        "pseudo-random order). Observed uplift in a decile is the treated minus the control visit rate. "
        "Slope: least-squares fit of observed on predicted across the deciles, weighted by users "
        "(1 = calibrated). Intervals are 95% bucket bootstrap (1,000 replicates).",
        f"Treat-all's average uplift (treated minus control visit rate over all test users) is "
        f"{overall['value']:.4f} ({overall['ci_low']:.4f}, {overall['ci_high']:.4f}).",
        "",
        "| Learner | Slope (95% CI) | Intercept | Decile 1: predicted / observed (95% CI) | Worst decile gap "
        "|observed - predicted| | First decile with observed uplift below treat-all's average |",
        "|---|---|---|---|---|---|",
    ]
    for name in learners:
        rows = curves[curves["estimator_or_model"] == name].set_index("metric")
        slope, intercept = rows.loc["calib_slope"], rows.loc["calib_intercept"]
        top_pred, top_obs = rows.loc["calib_decile_01_pred"], rows.loc["calib_decile_01_obs"]
        worst = rows.loc["calib_worst_gap"]
        below = rows.loc["calib_first_decile_below_overall", "value"]
        below_text = "none" if pd.isna(below) else f"decile {int(below)}"
        lines.append(
            f"| {NAMES[name]} | {slope['value']:.3f} ({slope['ci_low']:.3f}, {slope['ci_high']:.3f}) "
            f"| {intercept['value']:+.4f} | {top_pred['value']:.4f} / {top_obs['value']:.4f} "
            f"({top_obs['ci_low']:.4f}, {top_obs['ci_high']:.4f}) "
            f"| {worst['value']:.4f} (decile {int(worst['window'])}) | {below_text} |"
        )
    if "random" in learners:
        lines += [
            "",
            "Random targeting's score is a uniform draw, not an uplift, so its predicted column is the mean of "
            "that draw and its slope is near zero by construction; it is kept as the reference and left off the "
            "calibration plot.",
        ]
    return "\n".join(lines) + "\n"


def main() -> None:
    per, pairs, curves = load()
    tables = RESULTS / "tables"
    (tables / "p6_table6.md").write_text(table6(per))
    (tables / "p6_findings.md").write_text(findings(per, pairs))
    (tables / "p6_calibration.md").write_text(calibration_table(curves))
    plot(per)
    plot_policy_curve(curves)
    plot_calibration(curves)
    print((tables / "p6_table6.md").read_text())
    print((tables / "p6_findings.md").read_text())
    print((tables / "p6_calibration.md").read_text())


if __name__ == "__main__":
    main()

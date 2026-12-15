"""Build Table 4 and the sequential-testing plots from the recorded P4 rows.

Reads ``results/rows/p4_peeking_fpr.csv``, ``p4_power_ess.csv`` and ``p4_asos.csv`` (written by
``p4_peeking.py``, ``p4_power.py`` and ``p4_asos.py``) and writes ``results/tables/p4_table4.md``,
``results/plots/p4_peeking_fpr_vs_looks.png`` and ``results/plots/p4_ess.png``. No number is
computed here beyond formatting.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from liftcast.data import asos
from liftcast.data.paths import RESULTS

METHODS = {
    "naive_peeking": "Naive peeking (p < 0.05 at any look)",
    "fixed_horizon": "Fixed horizon (final look only)",
    "gst_obf_k5": "GST O'Brien-Fleming, 5 looks",
    "gst_pocock_k5": "GST Pocock, 5 looks",
    "gst_obf_spending": "GST O'Brien-Fleming spending, every look",
    "gst_pocock_spending": "GST Pocock spending, every look",
    "msprt": "mSPRT",
    "cs": "Asymptotic confidence sequence",
    "msprt_cuped": "mSPRT on CUPED-adjusted effect",
}
MISSING = "n/a"


def _rows(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / "rows" / f"{name}.csv")


def _cell(frame: pd.DataFrame, method: str, metric: str, subset: str | None = None) -> pd.Series | None:
    hit = frame[(frame["estimator_or_model"] == method) & (frame["metric"] == metric)]
    if subset is not None:
        hit = hit[hit["subset"] == subset]
    return hit.iloc[0] if len(hit) else None


def _rate(row: pd.Series | None) -> str:
    return MISSING if row is None else f"{row['value']:.4f} [{row['ci_low']:.4f}, {row['ci_high']:.4f}]"


def table4(fpr: pd.DataFrame, power: pd.DataFrame, asos_rows: pd.DataFrame) -> str:
    """Markdown for Table 4."""
    runs, n_aa = int(fpr["sims"].iloc[0]), int(fpr["n"].iloc[0])
    n_power, power_runs = int(power["n"].iloc[0]), int(power["sims"].iloc[0])
    comparisons = int(asos_rows["n"].iloc[0])
    lines = [
        "# Table 4. Sequential testing: validity, power, expected sample size, and real experiments",
        "",
        "| Method | FPR 100 looks (10k A/A) | FPR 28 daily looks | Power at real effect | ESS / fixed-n "
        "| ASOS: agrees with final t-test | ASOS: median days to decision |",
        "|---|---|---|---|---|---|---|",
    ]
    for method, label in METHODS.items():
        cells = [label]
        for looks in (100, 28):
            cells.append(_rate(_cell(fpr, method, "aa_fpr:visit", f"control_50-50_looks={looks}")))
        full_p = _cell(power, method, "rejection_rate:visit", "effect=full_looks=100")
        half_p = _cell(power, method, "rejection_rate:visit", "effect=half_looks=100")
        full_e = _cell(power, method, "ess_mean_frac:visit", "effect=full_looks=100")
        half_e = _cell(power, method, "ess_mean_frac:visit", "effect=half_looks=100")
        cells.append(MISSING if full_p is None else f"{full_p['value']:.3f} ({half_p['value']:.3f})")
        cells.append(MISSING if full_e is None else f"{full_e['value']:.3f} ({half_e['value']:.3f})")
        agree = _cell(asos_rows, method, "asos_agree_final_ttest")
        days = _cell(asos_rows, method, "asos_median_days_to_decision")
        cells.append(MISSING if agree is None else f"{agree['value']:.1%} ({agree['notes'].split(':')[0]})")
        cells.append(MISSING if days is None else f"{days['value']:g}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        f"- FPR: share of {runs:,} A/A experiments (seeds 0-{runs - 1}) on the {n_aa:,} Criteo control "
        "users, random arrival order, 50/50 assignment, metric = visit, that reject at any look; "
        "brackets are exact binomial 95% intervals. Gate G7b requires every valid method to be at or "
        "below 0.0556. The 5-look designs analyse at 20/40/60/80/100% of n with the classic "
        "boundaries regardless of the monitoring schedule, so their two FPR columns are the same "
        "runs. The CUPED row has no A/A column: it was only run in the power simulation, where its "
        "null rejection rate is "
        f"{_cell(power, 'msprt_cuped', 'rejection_rate:visit', 'effect=null_looks=100')['value']:.4f}.",
        f"- Power and ESS: {power_runs:,} runs of n = {n_power:,} users (the fixed-horizon sample size "
        "for 80% power at half the real effect), monitored at 100 looks, with the real Criteo visit "
        "effect (+0.010342 absolute) injected; the value in parentheses is for half that effect. ESS "
        "is the mean stopping time as a fraction of n, counting runs that never reject as n.",
        f"- ASOS: {comparisons} experiment x variant x metric comparisons replayed over their real "
        "checkpoints. Agreement is with the two-sided z-test at the last checkpoint; days to decision "
        "is the median over comparisons that both the method and that test reject. The ASOS 5-look "
        "designs use alpha spending at the first checkpoints reaching 20/40/60/80/100% of the final "
        "sample size. Details in `p4_asos.md`.",
        f"- {asos.CAVEAT} Source: {asos.CITATION}.",
        "",
    ]
    return "\n".join(lines)


def plot_fpr_vs_looks(fpr: pd.DataFrame) -> None:
    """False-positive rate of uncorrected peeking against the number of looks."""
    data = fpr[fpr["metric"] == "aa_fpr_vs_looks:visit"].copy()
    data["looks"] = data["subset"].str.extract(r"looks=(\d+)").astype(int)
    data = data.sort_values("looks")
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    errors = [data["value"] - data["ci_low"], data["ci_high"] - data["value"]]
    ax.errorbar(data["looks"], data["value"], yerr=errors, marker="o", color="#1f4e79", capsize=3, lw=1.5)
    for looks, value in zip(data["looks"], data["value"], strict=True):
        ax.annotate(
            f"{value:.1%}", (looks, value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
        )
    ax.axhline(0.05, color="#555555", lw=1, ls="--")
    ax.annotate("nominal 5%", (data["looks"].max(), 0.05), textcoords="offset points", xytext=(0, -11),
                ha="right", fontsize=8, color="#555555")  # fmt: skip
    ax.set_xscale("log")
    ax.set_xticks(data["looks"], [str(k) for k in data["looks"]])
    ax.minorticks_off()
    ax.set_ylim(0, None)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Number of equally spaced looks (log scale)")
    ax.set_ylabel("False-positive rate")
    ax.set_title(
        f"Naive peeking on Criteo A/A data ({int(data['sims'].iloc[0]):,} runs, 95% CI)", fontsize=10
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "p4_peeking_fpr_vs_looks.png")
    plt.close(fig)


def plot_ess(power: pd.DataFrame) -> None:
    """Mean stopping time as a fraction of the fixed-horizon sample size, per method."""
    methods = [m for m in METHODS if m not in ("naive_peeking", "fixed_horizon")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for offset, (label, colour, name) in enumerate(
        (("half", "#9db7d5", "Half effect (+0.0052)"), ("full", "#1f4e79", "Real effect (+0.0103)"))
    ):
        values = [
            _cell(power, m, "ess_mean_frac:visit", f"effect={label}_looks=100")["value"] for m in methods
        ]
        positions = [i + (0.2 if offset else -0.2) for i in range(len(methods))]
        bars = ax.barh(positions, values, height=0.38, color=colour, label=name)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax.axvline(1.0, color="#555555", lw=1, ls="--")
    ax.set_yticks(range(len(methods)), [METHODS[m] for m in methods], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Mean stopping time / fixed-horizon n (dashed line: fixed horizon)")
    ax.set_title(
        f"Expected sample size, 100 looks, n = {int(power['n'].iloc[0]):,} ({int(power['sims'].iloc[0]):,} runs)",
        fontsize=10,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "plots" / "p4_ess.png")
    plt.close(fig)


def main() -> None:
    """Write the table and both plots."""
    fpr, power, asos_rows = _rows("p4_peeking_fpr"), _rows("p4_power_ess"), _rows("p4_asos")
    for folder in ("tables", "plots"):
        (RESULTS / folder).mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables" / "p4_table4.md").write_text(table4(fpr, power, asos_rows))
    plot_fpr_vs_looks(fpr)
    plot_ess(power)


if __name__ == "__main__":
    main()

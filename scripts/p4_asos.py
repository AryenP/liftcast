"""Replay every sequential method over the real checkpoint sequences of the ASOS experiments.

For each experiment x treatment variant x metric the script walks the published checkpoints and
asks what each method would have concluded, compared with a fixed-horizon z-test at the last
checkpoint: (a) how often the verdicts agree, (b) how many days a method needed when both reject,
and (c) how many comparisons that uncorrected peeking would have called significant are not
significant under a valid method.

Nothing is tuned on these data. One design assumption is needed because the planned sample sizes
are not published: the sample size at the last checkpoint is taken as the planned maximum. From it:

* group-sequential tests spend alpha by the fraction ``n_k / n_final`` (information is
  proportional to sample size), at every checkpoint and, for the 5-look designs, at the first
  checkpoints reaching 20/40/60/80/100% of ``n_final``;
* the mSPRT uses ``tau^2 = MDE^2`` of the fixed-horizon test (alpha 0.05, power 0.8) at
  ``n_final`` with the per-user variance estimated at the *first* checkpoint
  (``n_1 V_1 / n_final``), so no later outcome data enter the tuning;
* the confidence sequence is tuned for ``t* = n_final``.

A "win" means significance in either direction: the dataset does not say which direction is good
for each metric. Writes ``results/rows/p4_asos.csv`` and ``results/tables/p4_asos.md``.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import stats

from liftcast.data import asos
from liftcast.data.paths import RESULTS
from liftcast.exp import sequential as seq
from liftcast.report.record import peak_rss_mb, record

ALPHA = 0.05
K5_FRACTIONS = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
LABELS = {
    "naive_peeking": "Naive peeking (p < 0.05 at any checkpoint)",
    "gst_obf_k5": "GST O'Brien-Fleming spending, 5 looks",
    "gst_pocock_k5": "GST Pocock spending, 5 looks",
    "gst_obf_spending": "GST O'Brien-Fleming spending, every checkpoint",
    "gst_pocock_spending": "GST Pocock spending, every checkpoint",
    "msprt": "mSPRT",
    "cs": "Asymptotic confidence sequence",
}


def replay(s: asos.Series) -> dict[str, float]:
    """Day of the first rejection under each method (NaN if it never rejects) for one comparison."""
    looks = s.n.size
    results = {
        "fixed_horizon": seq.critical_value_test(
            s.estimate, s.variance, seq.fixed_horizon_boundaries(looks, ALPHA)
        ),
        "naive_peeking": seq.critical_value_test(s.estimate, s.variance, seq.naive_boundaries(looks, ALPHA)),
    }
    # One experiment has a checkpoint whose cumulative count dips by 0.25%. Information is taken as
    # the running maximum of the count, so a group-sequential design does not analyse such a look.
    info = np.maximum.accumulate(s.n)
    k5 = np.unique(np.searchsorted(info, K5_FRACTIONS * info[-1]))
    for spending in ("obf", "pocock"):
        bounds = np.full(looks, np.inf)
        bounds[k5] = seq.spending_boundaries(info[k5], ALPHA, spending)
        results[f"gst_{spending}_k5"] = seq.critical_value_test(s.estimate, s.variance, bounds)
        results[f"gst_{spending}_spending"] = seq.gst_test(
            s.estimate, s.variance, info, alpha=ALPHA, spending=spending
        )
    tau2 = seq.tau2_from_design(s.n[0] * s.variance[0] / info[-1], ALPHA)
    results["msprt"] = seq.msprt_test(s.estimate, s.variance, tau2=tau2, alpha=ALPHA)
    results["cs"] = seq.cs_test(s.estimate, s.variance, s.n, t_star=info[-1], alpha=ALPHA)
    return {
        name: float(s.days[r.first_rejection]) if r.rejected else float("nan") for name, r in results.items()
    }


def main() -> None:
    """Replay all comparisons, record the aggregate rows and write the summary table."""
    start = time.perf_counter()
    comparisons, counts = asos.series()
    days = {
        name: np.array([d[name] for d in map(replay, comparisons)]) for name in ["fixed_horizon", *LABELS]
    }
    final_days = np.array([s.days[-1] for s in comparisons])
    wall = time.perf_counter() - start
    total = len(comparisons)
    fixed = np.isfinite(days["fixed_horizon"])
    naive = np.isfinite(days["naive_peeking"])
    dropped = (
        f"{counts['comparisons_dropped']} of {counts['comparisons']} comparisons and "
        f"{counts['rows_dropped']} of {counts['rows']} checkpoints dropped for missing or zero variance"
    )
    common = {
        "phase": "P4", "dataset": "asos", "subset": "all_experiments_variants_metrics", "n": total,
        "backend": "numpy", "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
    }  # fmt: skip
    rows = [
        {**common, "estimator_or_model": "fixed_horizon", "metric": "asos_rejections", "value": int(fixed.sum()),
         "notes": f"z-test at the last checkpoint, p < {ALPHA}; {dropped}. {asos.CAVEAT}"}
    ]  # fmt: skip
    lines = [
        "# ASOS replay: sequential methods on real experiment checkpoints",
        "",
        f"> {asos.CAVEAT}",
        "",
        f"{total} experiment x variant x metric comparisons from {counts['experiments']} experiments "
        f"({dropped}). The fixed-horizon z-test at the last checkpoint rejects in {int(fixed.sum())} "
        f"of them; naive peeking rejects at some checkpoint in {int(naive.sum())}. "
        'Significance is two-sided, so a "win" is a significant difference in either direction.',
        "",
        "| Method | Rejects | Agrees with final t-test | Median days to decision (both reject) "
        "| Median experiment length, same comparisons | Naive wins not confirmed |",
        "|---|---|---|---|---|---|",
    ]
    for name, label in LABELS.items():
        rejects = np.isfinite(days[name])
        agree = int((rejects == fixed).sum())
        low, high = stats.binomtest(agree, total).proportion_ci(0.95)
        both = rejects & fixed
        median = float(np.median(days[name][both])) if both.any() else float("nan")
        median_final = float(np.median(final_days[both])) if both.any() else float("nan")
        lost = int((naive & ~rejects).sum())
        detail = (
            f"both reject {int(both.sum())}, method only {int((rejects & ~fixed).sum())}, "
            f"fixed only {int((~rejects & fixed).sum())}, neither {int((~rejects & ~fixed).sum())}"
        )
        base = {**common, "estimator_or_model": name}
        rows += [
            {**base, "metric": "asos_rejections", "value": int(rejects.sum()), "notes": asos.CAVEAT},
            {**base, "metric": "asos_agree_final_ttest", "value": agree / total, "ci_low": low,
             "ci_high": high, "notes": f"{agree}/{total}: {detail}. {asos.CAVEAT}"},
            {**base, "metric": "asos_median_days_to_decision", "value": median,
             "notes": f"over the {int(both.sum())} comparisons where the method and the final t-test both "
                      f"reject; their median experiment length is {median_final:g} days. {asos.CAVEAT}"},
            {**base, "metric": "asos_naive_wins_lost", "value": lost,
             "notes": f"of {int(naive.sum())} comparisons significant at some checkpoint under naive "
                      f"peeking, the number this method never rejects. {asos.CAVEAT}"},
        ]  # fmt: skip
        lines.append(
            f"| {label} | {int(rejects.sum())} | {agree}/{total} ({agree / total:.1%}) | {median:g} "
            f"(n={int(both.sum())}) | {median_final:g} | {lost} of {int(naive.sum())} |"
        )
        print(name, int(rejects.sum()), f"agree={agree}/{total}", detail, f"median_days={median:g}",
              f"final={median_final:g}", f"naive_lost={lost}/{int(naive.sum())}", flush=True)  # fmt: skip
    lines += [
        "",
        "Design assumption: the sample size at the last checkpoint is taken as the planned maximum "
        "(alpha-spending fraction, mSPRT design MDE with the first-checkpoint variance, confidence-"
        "sequence t*). No parameter was tuned on these data.",
        "",
        f"Source: {asos.CITATION}.",
        "",
    ]
    record("p4_asos", rows)
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables" / "p4_asos.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()

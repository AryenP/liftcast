"""Winner's curse and empirical-Bayes shrinkage on Upworthy headline tests.

One analysis, run twice: ``--stage exploratory`` to choose the prior family and write down the
plan, then, only after ``docs/PREREGISTRATION.md`` is in a pushed commit, ``--stage confirmatory``
on data never seen before. The loader refuses to read the confirmatory file earlier.

Each repetition thins every package's impressions and clicks into two independent halves
(seed = repetition number). Each test's winner is picked on half A; its lift on half B is an
unbiased, independent measurement of the same package. A prior is fitted on half A (all
packages) and its posterior mean is compared with the naive half-A lift as a prediction of the
half-B lift. Every metric is a ratio of sums over tests, averaged over repetitions within a
test, with confidence intervals from a bootstrap over tests.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from liftcast.data import upworthy
from liftcast.data.paths import RESULTS
from liftcast.exp import eb
from liftcast.report.record import peak_rss_mb, record

FAMILIES = ("normal", "student_t", "scale_mixture", "npmle")
REPS = 20
BOOT = 1000
LEVEL = 0.90
# Per-test columns accumulated for one predictor (naive or a prior family).
COLS = ("sq_err", "err", "covered", "ship", "ship_target", "one")


def per_test(scores: eb.WinnerScores, ship: np.ndarray) -> np.ndarray:
    """Stack the per-test quantities every metric is built from."""
    return np.column_stack([
        scores.squared_error, scores.prediction - scores.target, scores.covered.astype(float),
        ship.astype(float), ship * scores.target, np.ones(ship.size),
    ])  # fmt: skip


def ratio_ci(boot: np.ndarray, point: np.ndarray, num: int, den: int) -> tuple[float, float, float]:
    """Point estimate and percentile interval of ``sum[num] / sum[den]`` over bootstrap resamples."""
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = boot[:, num] / boot[:, den]
    return (
        float(point[num] / point[den]),
        float(np.nanpercentile(draws, 2.5)),
        float(np.nanpercentile(draws, 97.5)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stage", required=True, choices=["exploratory", "confirmatory"])
    parser.add_argument("--families", nargs="*", default=list(FAMILIES))
    args = parser.parse_args()
    start = time.perf_counter()
    raw = upworthy.load_exploratory() if args.stage == "exploratory" else upworthy.load_confirmatory()
    packages, counts = upworthy.apply_exclusions(raw)
    test = packages["test_id"].cat.codes.to_numpy()
    n, c = packages["impressions"].to_numpy(), packages["clicks"].to_numpy()
    n_tests = counts["tests_after"]

    full = eb.package_effects(test, n, c)
    z = full.lift / full.se
    acc = {
        name: np.zeros((n_tests, len(COLS)))
        for name in ("naive", "naive_p05", *args.families, *[f"{f}_p95" for f in args.families])
    }
    heldout = dict.fromkeys(args.families, 0.0)
    target_var = 0.0
    for rep in range(REPS):
        half_a, half_b = eb.thinned_effects(test, n, c, seed=rep)
        naive = eb.score_winners(half_a, half_b, None, LEVEL)
        target_var += float(np.mean(naive.target_se**2)) / REPS
        # Naive rules: ship every winner (the lift of a winner is positive by construction unless
        # all packages tie), or ship only winners with a two-sided p < 0.05.
        acc["naive"] += per_test(naive, naive.naive > 0) / REPS
        acc["naive_p05"] += per_test(naive, (naive.p_value < 0.05) & (naive.naive > 0)) / REPS
        for family in args.families:
            fit = eb.fit_prior(family, half_a.lift, half_a.se)
            scores = eb.score_winners(half_a, half_b, fit, LEVEL)
            acc[family] += per_test(scores, scores.prediction > 0) / REPS
            acc[f"{family}_p95"] += per_test(scores, scores.prob_positive > 0.95) / REPS
            # Held-out fit of the prior: predictive log-density of every package's half-B lift.
            heldout[family] += (
                float(
                    np.mean(fit.posterior(half_a.lift, half_a.se).predictive(half_b.se).logpdf(half_b.lift))
                )
                / REPS
            )
        print(f"rep {rep + 1}/{REPS} {time.perf_counter() - start:.0f}s", flush=True)

    base = {"phase": "P8", "dataset": "upworthy", "subset": args.stage, "n": n_tests, "sims": REPS,
            "seed_start": 0, "seed_end": REPS - 1}  # fmt: skip
    rows: list[dict[str, object]] = [
        {**base, "estimator_or_model": "data", "metric": key, "value": value} for key, value in counts.items()
    ]
    rows += [
        {**base, "estimator_or_model": "observed_effects", "metric": "sd_log_odds_lift", "value": float(full.lift.std())},
        {**base, "estimator_or_model": "observed_effects", "metric": "median_se", "value": float(np.median(full.se))},
        {**base, "estimator_or_model": "observed_effects", "metric": "share_abs_z_gt_1.96", "value": float(np.mean(np.abs(z) > 1.96))},
        {**base, "estimator_or_model": "observed_effects", "metric": "excess_kurtosis_z", "value": float(((z - z.mean()) ** 4).mean() / z.var() ** 2 - 3)},
        {**base, "estimator_or_model": "half_b", "metric": "mean_target_noise_variance", "value": target_var,
         "notes": "mean squared SE of the winner's half-B lift; a floor on every predictor's MSE"},
    ]  # fmt: skip
    lines = [
        f"Upworthy, {args.stage} set: {n_tests:,} tests, {counts['packages_after']:,} packages after exclusions "
        f"(from {counts['tests_before']:,} tests). {REPS} thinning repetitions, bootstrap over tests ({BOOT:,} replicates). "
        "Lifts are log-odds of click rate against the other packages of the same test.",
        "",
        "| Predictor of the winner's true lift | MSE against half B | MSE reduction vs naive | Bias (prediction − half B) | "
        f"{LEVEL:.0%} interval coverage | Held-out log-density |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    boots = {name: eb.bootstrap_sums(np.hstack([acc[name], acc["naive"]]), BOOT, seed=7) for name in acc}
    k = len(COLS)
    for name in ("naive", *args.families):
        point = np.hstack([acc[name], acc["naive"]]).sum(axis=0)
        mse = ratio_ci(boots[name], point, 0, 5)
        bias = ratio_ci(boots[name], point, 1, 5)
        cover = ratio_ci(boots[name], point, 2, 5)
        rel = ratio_ci(boots[name], point, 0, k + 0)  # MSE relative to naive MSE (paired)
        label = (
            "Naive (half-A lift)" if name == "naive" else f"Empirical Bayes, {name.replace('_', ' ')} prior"
        )
        for metric, (v, lo, hi) in (
            ("winner_mse", mse),
            ("winner_bias", bias),
            ("winner_interval_coverage", cover),
        ):
            rows.append(
                {
                    **base,
                    "estimator_or_model": name,
                    "metric": metric,
                    "value": v,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        if name != "naive":
            rows.append({**base, "estimator_or_model": name, "metric": "winner_mse_ratio_vs_naive", "value": rel[0],
                         "ci_low": rel[1], "ci_high": rel[2]})  # fmt: skip
            rows.append(
                {**base, "estimator_or_model": name, "metric": "heldout_logdensity", "value": heldout[name]}
            )
        reduction = (
            "—"
            if name == "naive"
            else f"{100 * (1 - rel[0]):.1f}% ({100 * (1 - rel[2]):.1f} to {100 * (1 - rel[1]):.1f})"
        )
        held = "—" if name == "naive" else f"{heldout[name]:.4f}"
        lines.append(f"| {label} | {mse[0]:.5f} ({mse[1]:.5f}–{mse[2]:.5f}) | {reduction} | {bias[0]:+.4f} ({bias[1]:+.4f} to "
                     f"{bias[2]:+.4f}) | {100 * cover[0]:.1f}% | {held} |")  # fmt: skip
    lines += ["", f"Half B is itself noisy: the mean squared standard error of a winner's half-B lift is {target_var:.5f}, "
              "which is included in every MSE above and is the same for every predictor.", "",
              "| Decision rule | Share of tests shipped | Mean half-B lift of what was shipped |", "|---|---:|---:|"]  # fmt: skip
    rules = [("naive", "Ship every test's winner"), ("naive_p05", "Ship if p < 0.05")]
    rules += [(f, f"Ship if posterior mean > 0 ({f.replace('_', ' ')})") for f in args.families]
    rules += [(f"{f}_p95", f"Ship if P(lift > 0) > 0.95 ({f.replace('_', ' ')})") for f in args.families]
    for name, label in rules:
        point = np.hstack([acc[name], acc["naive"]]).sum(axis=0)
        share = ratio_ci(boots[name], point, 3, 5)
        lift = ratio_ci(boots[name], point, 4, 3)
        rows.append(
            {
                **base,
                "estimator_or_model": name,
                "metric": "rule_share_shipped",
                "value": share[0],
                "ci_low": share[1],
                "ci_high": share[2],
            }
        )
        rows.append(
            {
                **base,
                "estimator_or_model": name,
                "metric": "rule_mean_halfb_lift_shipped",
                "value": lift[0],
                "ci_low": lift[1],
                "ci_high": lift[2],
            }
        )
        lines.append(
            f"| {label} | {100 * share[0]:.1f}% ({100 * share[1]:.1f}–{100 * share[2]:.1f}) | {lift[0]:+.4f} ({lift[1]:+.4f} to {lift[2]:+.4f}) |"
        )
    wall = time.perf_counter() - start
    for row in rows:
        row.update({"wall_s": wall, "peak_rss_mb": peak_rss_mb(), "backend": "numpy"})
    record(f"p8_upworthy_{args.stage}", rows)
    (RESULTS / "tables" / f"p8_{args.stage}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(
        f"observed: sd lift {full.lift.std():.4f}, share |z| > 1.96 {np.mean(np.abs(z) > 1.96):.4f}; wall {wall:.0f}s"
    )


if __name__ == "__main__":
    main()

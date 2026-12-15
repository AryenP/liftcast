"""P3: heterogeneous effects of the Hillstrom e-mails on visit rate.

Runs the pre-specified segment effects, the Holm-adjusted interaction tests and the cross-fitted
T-learner from :mod:`liftcast.hte.hillstrom`. Writes ``results/rows/p3_hillstrom_hte.csv``,
``results/tables/p3_hillstrom_hte.md`` (and the ``.json`` the scorecard reads), then re-renders
``results/p3_hillstrom_scorecard.html`` with the heterogeneity section.
"""

from __future__ import annotations

import time

from liftcast.data import hillstrom
from liftcast.data.paths import REPO, RESULTS
from liftcast.exp.scorecard import analyze, fmt_effect, fmt_p
from liftcast.hte.hillstrom import N_FOLDS, SEED, HteReport, analyze_hte
from liftcast.metrics.spec import load_spec
from liftcast.report.record import peak_rss_mb, record
from liftcast.report.scorecard_html import write_scorecard


def markdown(report: HteReport) -> str:
    """The heterogeneity results as Markdown tables."""
    pp = lambda v: fmt_effect(v, "percent")  # noqa: E731
    lines = ["### Hillstrom: does the e-mail effect on visit rate differ between segments?", ""]
    lines += [*report.summary_points, "", "#### Pre-specified interaction tests (Holm-adjusted)", ""]
    lines += ["| Question | Arm | Group A | Group B | Effect A | Effect B | Difference | CI | p | Holm p | Differs |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---|"]  # fmt: skip
    for i in report.interactions:
        lines.append(
            f"| {i.question} | {i.arm} | {i.group_a} | {i.group_b} | {pp(i.effect_a)} | {pp(i.effect_b)} | "
            f"{pp(i.difference)} | {100 * i.ci_low:+.2f} to {100 * i.ci_high:+.2f} | {fmt_p(i.p_value)} | "
            f"{fmt_p(i.p_holm)} | {'yes' if i.significant else 'no'} |"
        )
    lines += ["", "#### Effect within each segment (Welch, unadjusted intervals)", ""]
    lines += ["| Segment | Arm | n control | n treatment | Control | Treatment | Effect | CI |", "|---|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for s in report.segments:
        lines.append(
            f"| {s.segment} | {s.arm} | {s.n_control:,.0f} | {s.n_treatment:,.0f} | {100 * s.control_mean:.2f}% | "
            f"{100 * s.treatment_mean:.2f}% | {pp(s.effect)} | {100 * s.ci_low:+.2f} to {100 * s.ci_high:+.2f} |"
        )
    if report.uplift_bins:
        lines += [
            "",
            "#### Cross-fitted T-learner: observed uplift by quintile of predicted uplift",
            "",
            report.uplift_note,
            "",
        ]
        lines += [
            "| Arm | Quintile | Customers | Predicted uplift | Observed uplift | CI |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for b in report.uplift_bins:
            lines.append(
                f"| {b.arm} | {b.quintile} | {b.n:,.0f} | {pp(b.predicted)} | {pp(b.observed)} | "
                f"{100 * b.ci_low:+.2f} to {100 * b.ci_high:+.2f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Run the heterogeneity analysis and write its rows, tables and scorecard section."""
    start = time.perf_counter()
    report = analyze_hte()
    wall_s = time.perf_counter() - start
    base = {"phase": "P3", "dataset": "hillstrom", "backend": "duckdb+lightgbm"}
    rows = []
    for s in report.segments:
        rows.append({**base, "subset": f"{s.factor}={s.level}; {s.arm} vs {hillstrom.CONTROL}",
                     "n": s.n_control + s.n_treatment, "estimator_or_model": "welch", "metric": "visit:segment_effect",
                     "value": s.effect, "ci_low": s.ci_low, "ci_high": s.ci_high})  # fmt: skip
    for i in report.interactions:
        subset = f"{i.arm}: {i.group_a} minus {i.group_b}"
        rows.append({**base, "subset": subset, "estimator_or_model": "difference of welch effects",
                     "metric": "visit:interaction", "value": i.difference, "ci_low": i.ci_low, "ci_high": i.ci_high,
                     "notes": f"raw p {i.p_value:.6g}"})  # fmt: skip
        rows.append({**base, "subset": subset, "estimator_or_model": "holm", "metric": "visit:interaction_p_holm",
                     "value": i.p_holm, "notes": f"family of {len(report.interactions)} pre-specified tests"})  # fmt: skip
    for b in report.uplift_bins:
        rows.append({**base, "subset": f"{b.arm} vs {hillstrom.CONTROL}; predicted-uplift quintile {b.quintile}",
                     "n": b.n, "estimator_or_model": "t-learner lightgbm (cross-fitted) + welch",
                     "metric": "visit:observed_uplift", "value": b.observed, "ci_low": b.ci_low, "ci_high": b.ci_high,
                     "seed_start": SEED, "seed_end": SEED,
                     "notes": f"mean predicted uplift {b.predicted:.6g}; {N_FOLDS} folds"})  # fmt: skip
    rows[0] |= {"wall_s": wall_s, "peak_rss_mb": peak_rss_mb()}
    record("p3_hillstrom_hte", rows)

    tables = RESULTS / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "p3_hillstrom_hte.md").write_text(markdown(report))
    (tables / "p3_hillstrom_hte.json").write_text(report.model_dump_json(indent=2))
    card = analyze(load_spec(REPO / "specs" / "hillstrom.yaml"), hillstrom.PARQUET_FILE)
    write_scorecard(card, RESULTS / "p3_hillstrom_scorecard.html", hte=report)
    print("\n".join(report.summary_points))
    print(f"wall time {wall_s:.1f} s")


if __name__ == "__main__":
    main()

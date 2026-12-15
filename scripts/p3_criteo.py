"""P3: the same product path on Criteo's 13,979,592 users, timed end to end.

The wall time covers everything ``liftcast analyze`` does: loading and validating the spec,
compiling the SQL, the DuckDB scan of the Parquet file (4 threads), the estimators, and rendering
the HTML. Writes ``results/rows/p3_criteo.csv``, ``results/p3_criteo_scorecard.html`` and
``sql/criteo.sql``.
"""

from __future__ import annotations

import time

from liftcast.data import criteo
from liftcast.data.paths import REPO, RESULTS
from liftcast.exp.scorecard import analyze
from liftcast.metrics.compile_sql import write_sql
from liftcast.metrics.spec import load_spec
from liftcast.report.record import peak_rss_mb, record
from liftcast.report.scorecard_html import write_scorecard

TARGET_S = 60.0


def main() -> None:
    """Analyse Criteo through the scorecard path and record the measured wall time."""
    start = time.perf_counter()
    spec = load_spec(REPO / "specs" / "criteo.yaml")
    card = analyze(spec, criteo.PARQUET_FILE)
    write_scorecard(card, RESULTS / "p3_criteo_scorecard.html")
    wall_s = time.perf_counter() - start
    write_sql(spec, REPO / "sql")

    base = {"phase": "P3", "dataset": "criteo", "n": card.n_units, "backend": "duckdb-4-threads"}
    rows = [
        {**base, "subset": "all arms", "estimator_or_model": "scorecard", "metric": "end_to_end_wall_s",
         "value": wall_s, "wall_s": wall_s, "peak_rss_mb": peak_rss_mb(),
         "notes": f"spec load + SQL scan + estimators + HTML; target {TARGET_S:g} s; query alone {card.query_wall_s:.3f} s"},
        {**base, "subset": "all arms", "estimator_or_model": "chi-square", "metric": "srm:p_value",
         "value": card.srm.p_value},
    ]  # fmt: skip
    for item in card.comparisons:
        common = {**base, "subset": f"{item.arm} vs {item.control}"}
        for est in [item.raw] + ([item.adjusted.estimate] if item.adjusted else []):
            rows.append({**common, "estimator_or_model": est.method, "metric": f"{item.metric}:effect",
                         "value": est.effect, "ci_low": est.ci_low, "ci_high": est.ci_high})  # fmt: skip
            rows.append({**common, "estimator_or_model": est.method, "metric": f"{item.metric}:relative_lift",
                         "value": est.rel_effect, "ci_low": est.rel_ci_low, "ci_high": est.rel_ci_high})  # fmt: skip
        if item.adjusted:
            covariates = "+".join(item.adjusted.covariates)
            rows.append({**common, "estimator_or_model": f"cuped[{covariates}]", "metric": f"{item.metric}:variance_reduction",
                         "value": item.adjusted.variance_reduction,
                         "notes": f"rho {item.adjusted.rho:.4f}; used for decision: {item.adjustment_used}"})  # fmt: skip
        for check in item.balance:
            rows.append({**common, "estimator_or_model": "welch", "metric": f"balance:{check.covariate}:p_value",
                         "value": check.p_value, "notes": f"difference {check.difference:.6g}; imbalanced={check.imbalanced}"})  # fmt: skip
        rows.append({**common, "estimator_or_model": item.correction, "metric": f"{item.metric}:p_adjusted",
                     "value": item.p_adjusted, "notes": f"decision on {item.decision.method}"})  # fmt: skip
    record("p3_criteo", rows)
    print(card.summary)
    verdict = "within" if wall_s < TARGET_S else "OVER"
    print(
        f"end-to-end wall time {wall_s:.2f} s ({verdict} the {TARGET_S:g} s target); query {card.query_wall_s:.2f} s"
    )


if __name__ == "__main__":
    main()

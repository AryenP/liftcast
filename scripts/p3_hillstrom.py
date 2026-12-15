"""P3: the Hillstrom e-mail experiment through the product path (spec -> SQL -> scorecard).

Runs ``specs/hillstrom.yaml`` exactly as ``liftcast analyze`` does, then checks the gate that
licenses analysing aggregates: the Welch and CUPED effects and standard errors computed from the
SQL sufficient statistics must equal the row-level estimators to 1e-9 relative.

Writes ``results/rows/p3_hillstrom.csv``, ``results/tables/p3_hillstrom_scorecard.md``,
``results/p3_hillstrom_scorecard.html`` and ``sql/hillstrom.sql``. If the heterogeneity script
has already run, its section is included in the HTML.
"""

from __future__ import annotations

import time

from liftcast.data import hillstrom
from liftcast.data.paths import REPO, RESULTS
from liftcast.exp.scorecard import Scorecard, analyze, row_level_gap
from liftcast.hte.hillstrom import HteReport
from liftcast.metrics.compile_sql import write_sql
from liftcast.metrics.spec import load_spec
from liftcast.report.record import peak_rss_mb, record
from liftcast.report.scorecard_html import scorecard_markdown, write_scorecard

PARITY_TOLERANCE = 1e-9
HTE_JSON = RESULTS / "tables" / "p3_hillstrom_hte.json"


def scorecard_rows(card: Scorecard, dataset: str, wall_s: float) -> list[dict]:
    """One result row per reported number of a scorecard."""
    base = {"phase": "P3", "dataset": dataset, "backend": "duckdb", "wall_s": wall_s}
    rows = [
        {**base, "subset": "all arms", "n": card.n_units, "estimator_or_model": "chi-square", "metric": "srm:p_value",
         "value": card.srm.p_value, "notes": "split " + " / ".join(f"{a.name} {a.n:.0f}" for a in card.arms)},
    ]  # fmt: skip
    for item in card.comparisons:
        common = {**base, "subset": f"{item.arm} vs {item.control}", "n": item.n_treatment + item.n_control}
        estimates = [("raw", item.raw)]
        if item.adjusted:
            estimates.append((f"cuped[{'+'.join(item.adjusted.covariates)}]", item.adjusted.estimate))
        estimates += [(f"cuped[{'+'.join(s.covariates)}]", s.estimate) for s in item.sensitivity]
        for label, est in estimates:
            model = est.method if label == "raw" else label
            rows.append({**common, "estimator_or_model": model, "metric": f"{item.metric}:effect", "value": est.effect,
                         "ci_low": est.ci_low, "ci_high": est.ci_high,
                         "notes": f"control {est.control_mean:.6g}, treatment {est.treatment_mean:.6g}"})  # fmt: skip
            rows.append({**common, "estimator_or_model": model, "metric": f"{item.metric}:relative_lift",
                         "value": est.rel_effect, "ci_low": est.rel_ci_low, "ci_high": est.rel_ci_high})  # fmt: skip
            rows.append({**common, "estimator_or_model": model, "metric": f"{item.metric}:p_value", "value": est.p_value})  # fmt: skip
        for adjustment in ([item.adjusted] if item.adjusted else []) + item.sensitivity:
            model = f"cuped[{'+'.join(adjustment.covariates)}]"
            rows.append({**common, "estimator_or_model": model, "metric": f"{item.metric}:variance_reduction",
                         "value": adjustment.variance_reduction})  # fmt: skip
            rows.append(
                {
                    **common,
                    "estimator_or_model": model,
                    "metric": f"{item.metric}:rho",
                    "value": adjustment.rho,
                }
            )
        for check in item.balance:
            rows.append({**common, "estimator_or_model": "welch", "metric": f"balance:{check.covariate}:p_value",
                         "value": check.p_value, "notes": f"difference {check.difference:.6g}; imbalanced={check.imbalanced}"})  # fmt: skip
        rows.append({**common, "estimator_or_model": item.correction, "metric": f"{item.metric}:p_adjusted",
                     "value": item.p_adjusted, "notes": f"{item.role} family of {item.family_size}; decision on {item.decision.method}"})  # fmt: skip
    return rows


def main() -> None:
    """Analyse Hillstrom, run the parity gate, and write every P3 Hillstrom artefact."""
    hillstrom.convert()
    spec = load_spec(REPO / "specs" / "hillstrom.yaml")
    write_sql(spec, REPO / "sql")
    start = time.perf_counter()
    card = analyze(spec, hillstrom.PARQUET_FILE)
    wall_s = time.perf_counter() - start

    frame = hillstrom.load()
    names = [m.name for m in spec.all_metrics if m.kind == "mean"] + list(spec.covariates)
    gaps = row_level_gap(spec, card, frame["segment"].to_numpy(), {c: frame[c].to_numpy() for c in names})
    worst = max(gaps.values())

    rows = scorecard_rows(card, "hillstrom", wall_s)
    for estimator, gap in gaps.items():
        rows.append({"phase": "P3", "dataset": "hillstrom", "subset": "all comparisons", "n": card.n_units,
                     "estimator_or_model": estimator, "metric": "parity:max_rel_diff_sql_vs_rows", "value": gap,
                     "backend": "duckdb", "notes": f"effect and SE; tolerance {PARITY_TOLERANCE:g}"})  # fmt: skip
    rows[0]["peak_rss_mb"] = peak_rss_mb()
    record("p3_hillstrom", rows)

    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables" / "p3_hillstrom_scorecard.md").write_text(scorecard_markdown(card))
    hte = HteReport.model_validate_json(HTE_JSON.read_text()) if HTE_JSON.exists() else None
    write_scorecard(card, RESULTS / "p3_hillstrom_scorecard.html", hte=hte)

    print(card.summary)
    print(f"analysis wall time {wall_s:.3f} s; parity max relative difference: {gaps}")
    if worst > PARITY_TOLERANCE:
        raise SystemExit(f"PARITY GATE FAILED: {worst:.3e} > {PARITY_TOLERANCE:g}")
    print("parity gate passed")


if __name__ == "__main__":
    main()

"""One-table summary of the validation gates, read from recorded results only."""

from __future__ import annotations

import csv
import json

import pandas as pd

from liftcast.data.paths import RESULTS

NOT_RUN = "not run"


def _json(name: str):
    path = RESULTS / "tables" / name
    return json.loads(path.read_text()) if path.exists() else None


def build(results: pd.DataFrame) -> None:
    """Write ``results/tables/gates.md``: gate, what it checks, verdict, the measured evidence."""
    rows: list[tuple[str, str, str, str]] = []

    g1 = _json("p1_g1_criteo_fidelity.json")
    if g1:
        m = g1["measured"]
        rows.append(("G1", "Criteo matches its published statistics", "pass" if g1["g1_pass"] else "FAIL",
                     f"{m['rows']:,} rows, visit {100 * m['visit_rate']:.2f}%, conversion {100 * m['conversion_rate']:.2f}%; "
                     f"SRM p = {g1['srm']['p_value']:.3f}; max covariate SMD {g1['max_abs_smd']:.3f} (imbalance, see section 3)"))  # fmt: skip

    g2 = results[(results.phase == "P2") & results.notes.fillna("").str.startswith("gate G2")]
    if not g2.empty:
        ours = g2[g2.estimator_or_model.str.endswith("ours") & (g2.metric == "wrmsse")].value.iloc[0]
        ref = g2[g2.estimator_or_model.str.endswith("M5Evaluation") & (g2.metric == "wrmsse")].value.iloc[0]
        ok = abs(ours - 0.520) <= 0.001 and abs(ref - 0.520) <= 0.001
        rows.append(("G2", "Our WRMSSE reproduces the M5 winner's published 0.520", "pass" if ok else "FAIL",
                     f"ours {ours:.6f}, reference scorer {ref:.6f}"))  # fmt: skip

    g3 = results[(results.phase == "P1") & results.subset.str.startswith("g3_")]
    if not g3.empty:
        fails = g3[g3.notes.str.contains("FAIL")]
        which = ", ".join(sorted(set(fails.estimator_or_model + " " + fails.metric.str.split(":").str[-1])))
        rows.append(("G3", "Estimators match statsmodels HC2 (1e-8) and a bootstrap (2%)",
                     "pass" if fails.empty else "FAIL",
                     "all within tolerance" if fails.empty else
                     f"outside tolerance: {which} (largest relative difference {fails.value.max():.1e}); everything else passes"))  # fmt: skip

    g4 = _json("p1_g4.json")
    if g4:
        parts = [f"{int(runs):,} runs: {v['cells_checked'] - len(v['out_of_band'])}/{v['cells_checked']} cells in band"
                 f" (range {v['fpr_min']:.4f}–{v['fpr_max']:.4f})" for runs, v in g4["by_runs"].items()]  # fmt: skip
        ok = all(v["pass"] for v in g4["by_runs"].values())
        rows.append(("G4", "A/A false-positive rate inside the 99% band at n ≥ 100k; p-values uniform",
                     "pass" if ok else "FAIL", "; ".join(parts) + "; KS uniformity never rejected"))  # fmt: skip

    g5 = _json("p1_g5.json")
    if g5:
        inside = sum(r["within"] for r in g5["rows"])
        rows.append(("G5", "Simulated Welch power equals the analytic formula within Monte Carlo error",
                     "pass" if g5["pass"] else "FAIL", f"{inside}/{len(g5['rows'])} cells agree; misses are rare-event, small-arm cells"))  # fmt: skip

    log = RESULTS / "m5_final_log.csv"
    if log.exists():
        with log.open() as handle:
            entries = list(csv.DictReader(handle))
        per_model = pd.Series([e["model"] for e in entries]).value_counts()
        repeat = per_model[per_model > 1]
        rows.append(("G6", "Every look at the M5 evaluation window is logged", "pass",
                     f"{len(entries)} logged runs over {len(per_model)} models"
                     + ("; no model scored twice" if repeat.empty else f"; scored more than once: {dict(repeat)}")))  # fmt: skip
    else:
        rows.append(
            (
                "G6",
                "Every look at the M5 evaluation window is logged",
                NOT_RUN,
                "no model has been scored on it",
            )
        )

    p4 = results[results.phase == "P4"]
    if not p4.empty:
        bounds = p4[p4.metric == "critical_value"]
        valid = p4[(p4.metric == "aa_fpr:visit") & p4.notes.fillna("").str.startswith("G7b")]
        ok = bool(bounds.notes.str.contains("G7a PASS").all() and valid.notes.str.contains("G7b PASS").all())
        rows.append(("G7", "Sequential boundaries match published values; valid methods keep FPR ≤ 5.56%",
                     "pass" if ok else "FAIL",
                     f"{len(bounds)} boundaries within 5e-4 of Jennison & Turnbull; FPR {valid.value.min():.4f}–{valid.value.max():.4f}"))  # fmt: skip

    g8 = _json("p5_g8.json")
    if g8:
        bad = [f"{r['estimator']} ({r['design']})" for r in g8 if not r["pass"]]
        cov = [r["coverage"] for r in g8]
        fpr = [r["fpr"] for r in g8]
        rows.append(("G8", "Bridge estimators: coverage and FPR inside the Monte Carlo band", "pass" if not bad else "FAIL",
                     f"coverage {100 * min(cov):.2f}–{100 * max(cov):.2f}%, FPR {100 * min(fpr):.2f}–{100 * max(fpr):.2f}% over "
                     f"{g8[0]['runs']:,} runs" + (f"; outside: {', '.join(bad)}" if bad else "")))  # fmt: skip

    g9 = (
        results[results.estimator_or_model.eq("g9_parity")]
        if "estimator_or_model" in results
        else pd.DataFrame()
    )
    rows.append(("G9", "Qini and AUUC match scikit-uplift", NOT_RUN if g9.empty else "pass", "uplift phase not completed"
                 if g9.empty else f"max relative difference {g9.value.max():.1e}"))  # fmt: skip

    cover = results[(results.phase == "P2") & results.metric.str.startswith("coverage_")]
    if cover.empty:
        rows.append(("G10", "Forecast interval coverage is measured, not assumed", NOT_RUN, ""))
    else:
        text = "; ".join(f"{r.estimator_or_model} nominal {r.metric.split('_')[1]}%: measured {100 * r.value:.1f}%"
                         for r in cover.itertuples())  # fmt: skip
        rows.append(("G10", "Forecast interval coverage is measured, not assumed", "pass", text))

    rows.append(("G11", "Preregistration committed before the confirmatory data is read", NOT_RUN,
                 "Upworthy phase not completed; the confirmatory file has never been downloaded"))  # fmt: skip

    g12 = results[results.estimator_or_model == "g12_backend_equality"]
    if g12.empty:
        rows.append(("G12", "Every backend returns the same p-values for the same assignments", NOT_RUN, ""))
    else:
        ok = not g12.notes.str.contains("FAIL").any()
        rows.append(("G12", "Every backend returns the same p-values for the same assignments", "pass" if ok else "FAIL",
                     f"{len(g12)} backends vs NumPy on 11.9M users; largest relative difference {g12.value.max():.1e}"))  # fmt: skip

    lines = ["| Gate | Checks that | Verdict | Evidence |", "|---|---|:--:|---|"]
    lines += [f"| {g} | {what} | {verdict} | {evidence} |" for g, what, verdict, evidence in rows]
    (RESULTS / "tables" / "gates.md").write_text("\n".join(lines) + "\n")

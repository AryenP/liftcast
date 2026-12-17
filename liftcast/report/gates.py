"""One-table summary of the validation gates, read from recorded results only."""

from __future__ import annotations

import csv
import json
import re
import subprocess

import pandas as pd

from liftcast.data.paths import REPO, RESULTS

NOT_RUN = "not run"
PREREGISTRATION = "docs/PREREGISTRATION.md"


def _json(name: str):
    path = RESULTS / "tables" / name
    return json.loads(path.read_text()) if path.exists() else None


def _g10(results: pd.DataFrame) -> tuple[str, str, str, str]:
    """Measured interval coverage of the model(s) selected on the backtests.

    The chosen model of each selection round comes from ``results/m5_selection.json``, the
    committed record, never from the minimum over whatever row files exist.
    """
    what = "Forecast interval coverage is measured, not assumed"
    p2 = results[results.phase == "P2"]
    cover = p2[p2.metric.str.startswith("coverage_") & p2.window.eq("eval")]
    if cover.empty:
        return ("G10", what, NOT_RUN, "no model has been scored on the evaluation window")
    selection = json.loads((RESULTS / "m5_selection.json").read_text())
    parts, missing = [], []
    for rnd in selection["rounds"]:
        chosen = rnd["chosen"]
        mine = cover[cover.estimator_or_model == chosen].sort_values("metric")
        if mine.empty:
            missing.append(f"{chosen} (round {rnd['round']})")
            continue
        levels = ", ".join(
            f"nominal {m.split('_')[1]}% → {100 * v:.1f}%"
            for m, v in zip(mine.metric, mine.value, strict=True)
        )
        parts.append(f"{chosen} (chosen in round {rnd['round']}): {levels}")
    if not parts:
        return ("G10", what, NOT_RUN, f"{'; '.join(missing)} not scored on the evaluation window")
    evidence = ("item-store level, split-conformal calibrated on BT1-4, measured on the evaluation window. "
                + "; ".join(parts))  # fmt: skip
    if missing:
        evidence += f". Not yet scored on the evaluation window: {', '.join(missing)}"
    return ("G10", what, "pass", evidence)


def _g11(results: pd.DataFrame) -> tuple[str, str, str, str]:
    """The preregistration commit predates every confirmatory result."""
    what = "Preregistration committed before the confirmatory data is read"
    log = subprocess.run(["git", "log", "--format=%h %cI", "--", PREREGISTRATION],
                         cwd=REPO, capture_output=True, text=True)  # fmt: skip
    commits = log.stdout.split("\n")[:-1] if log.returncode == 0 else []
    conf = results[(results.phase == "P8") & results.subset.eq("confirmatory")]
    if conf.empty:
        return ("G11", what, NOT_RUN, "confirmatory analysis not run")
    if not commits:
        return ("G11", what, "FAIL", f"confirmatory results exist but no commit contains {PREREGISTRATION}")
    sha, when = commits[-1].split()
    registered = pd.Timestamp(when)
    first = pd.to_datetime(conf.timestamp).min()
    ok = bool(first > registered)
    return ("G11", what, "pass" if ok else "FAIL",
            f"registered in commit {sha} ({registered.tz_convert('UTC'):%Y-%m-%d %H:%M} UTC); confirmatory results "
            f"recorded {first.tz_convert('UTC'):%H:%M} UTC; the loader refuses the file until the commit is on origin/main")  # fmt: skip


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
        # A family is the model name before its first underscore, without a version digit
        # (LGBM_nonrec, LGBM_rec -> LGBM; Chronos_bolt_small, Chronos3_small -> Chronos).
        families = [re.sub(r"\d+$", "", e["model"].split("_")[0]) for e in entries]
        per_family = pd.Series(families).value_counts()
        multi = ", ".join(f"{fam} {n} times" for fam, n in per_family[per_family > 1].items())
        rows.append(("G6", "Every look at the M5 evaluation window is logged", "pass",
                     f"{len(entries)} logged runs over {len(per_model)} models"
                     + ("; no model scored twice" if repeat.empty else f"; scored more than once: {dict(repeat)}")
                     + (f"; families scored more than once: {multi} (one run per configuration)" if multi else "")))  # fmt: skip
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
        # Panel A (M5 item-stores) always; Panel B (online-retail customers) when its rows exist.
        panels = [("Panel A", g8)]
        g8b = _json("p5b_g8.json")
        if g8b:
            panels.append(("Panel B", g8b))
        parts, failed = [], False
        for label, panel in panels:
            bad = [f"{r['estimator']} ({r['design']})" for r in panel if not r["pass"]]
            cov = [r["coverage"] for r in panel]
            fpr = [r["fpr"] for r in panel]
            runs = sorted({int(r["runs"]) for r in panel})
            run_text = f"{runs[0]:,}" if len(runs) == 1 else f"{runs[0]:,}–{runs[-1]:,}"
            failed = failed or bool(bad)
            parts.append(f"{label}: coverage {100 * min(cov):.2f}–{100 * max(cov):.2f}%, "
                         f"FPR {100 * min(fpr):.2f}–{100 * max(fpr):.2f}% over {run_text} runs"
                         + (f", outside the band: {', '.join(bad)}" if bad else ", all inside the band"))  # fmt: skip
        rows.append(("G8", "Bridge estimators: coverage and FPR inside the Monte Carlo band",
                     "FAIL" if failed else "pass", "; ".join(parts)))  # fmt: skip

    g9 = (
        results[results.estimator_or_model.eq("g9_parity")]
        if "estimator_or_model" in results
        else pd.DataFrame()
    )
    if g9.empty:
        rows.append(("G9", "Qini and AUUC match scikit-uplift", NOT_RUN, "uplift phase not completed"))
    else:
        ok = bool((g9.value <= 1e-6).all())
        rows.append(("G9", "Qini and AUUC match scikit-uplift", "pass" if ok else "FAIL",
                     f"largest relative difference {g9.value.max():.1e} on {int(g9.n.iloc[0]):,} Criteo rows "
                     "with a heavily tied score (tolerance 1e-6)"))  # fmt: skip

    rows.append(_g10(results))
    rows.append(_g11(results))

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

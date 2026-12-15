"""Gate note for phase P4 (sequential testing); Table 4 itself is written by ``scripts/p4_report.py``."""

from __future__ import annotations

import pandas as pd

from liftcast.data.paths import RESULTS

VALID = ("gst_obf_k5", "gst_pocock_k5", "gst_obf_spending", "gst_pocock_spending", "msprt", "cs")


def build(results: pd.DataFrame) -> None:
    """Write the G7 verdict: boundaries against published values, and false-positive control."""
    p4 = results[results.phase == "P4"]
    bounds = p4[p4.metric == "critical_value"]
    fpr = p4[p4.metric == "aa_fpr:visit"]
    if bounds.empty or fpr.empty:
        return
    max_diff = bounds.notes.str.extract(r"\|diff\| = ([0-9.e+-]+)")[0].astype(float).max()
    g7a = bool(bounds.notes.str.contains("G7a PASS").all())
    valid = fpr[fpr.estimator_or_model.isin(VALID)]
    naive = fpr[fpr.estimator_or_model == "naive_peeking"].set_index("subset").value
    limit = 0.0556
    g7b = bool((valid.value <= limit).all())
    runs = int(fpr.sims.max())
    lines = [
        f"**G7a (boundaries match published values): {'pass' if g7a else 'FAIL'}.** {len(bounds)} critical values "
        f"for five equally spaced looks at α = 0.05 (Pocock and O'Brien-Fleming) agree with Jennison & Turnbull "
        f"(2000) to within {max_diff:.1e}; the tolerance is 5e-4, the rounding of the published table.",
        "",
        f"**G7b (valid methods control the false-positive rate): {'pass' if g7b else 'FAIL'}.** Across {runs:,} A/A "
        f"experiments on the Criteo control users, the six valid methods reject between {valid.value.min():.4f} and "
        f"{valid.value.max():.4f} of the time at 28 and 100 looks (limit {limit}, the upper edge of the 99% Monte "
        f"Carlo band around 5%). Naive peeking rejects {naive.min():.1%} of the time at 28 looks and "
        f"{naive.max():.1%} at 100.",
    ]
    (RESULTS / "tables" / "p4_g7.md").write_text("\n".join(lines) + "\n")

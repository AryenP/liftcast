"""Gate G9: the project's Qini and AUUC equal scikit-uplift's on real Criteo rows.

Uses the first 200,000 rows of test buckets 700-719 with a throwaway score (the raw feature
``f9``, which is heavily tied and therefore exercises the tie handling). This compares two
implementations of the same formula on identical inputs; it is not a model evaluation and is
not written to the test log.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import time

import polars as pl
from sklift.metrics import qini_auc_score, uplift_auc_score

from liftcast.data import criteo
from liftcast.hte import metrics
from liftcast.report.record import peak_rss_mb, record

N_ROWS, TOLERANCE = 200_000, 1e-6


def main() -> None:
    start = time.perf_counter()
    df = (
        criteo.scan()
        .filter(pl.col("bucket").is_between(700, 719))
        .select(["f9", "treatment", "visit"])
        .head(N_ROWS)
        .collect()
    )
    score, t, y = df["f9"].to_numpy(), df["treatment"].to_numpy(), df["visit"].to_numpy()
    pairs = {
        "qini": (metrics.qini_coefficient(y, score, t), qini_auc_score(y, score, t)),
        "auuc": (metrics.auuc(y, score, t), uplift_auc_score(y, score, t)),
    }
    rows = []
    for name, (ours, theirs) in pairs.items():
        rel = abs(ours - theirs) / abs(theirs)
        print(f"{name}: liftcast={ours:.12g} sklift={theirs:.12g} rel_diff={rel:.3e}", flush=True)
        rows.append(
            {
                "phase": "P6",
                "dataset": "criteo",
                "subset": "test_buckets_700-719_first_200k",
                "n": len(y),
                "estimator_or_model": "g9_parity",
                "metric": f"{name}_rel_diff",
                "value": rel,
                "backend": "numpy",
                "wall_s": time.perf_counter() - start,
                "peak_rss_mb": peak_rss_mb(),
                "notes": f"score=f9 (throwaway, not a model); liftcast={ours:.12g}; sklift={theirs:.12g}; "
                f"gate {'PASS' if rel <= TOLERANCE else 'FAIL'} at {TOLERANCE:g}",
            }
        )
    record("p6_g9", rows)
    print("G9", "PASS" if all(r["value"] <= TOLERANCE for r in rows) else "FAIL", flush=True)


if __name__ == "__main__":
    main()

"""Gate G1: Criteo data fidelity, sample-ratio and covariate-balance checks.

Compares the loaded data with the dataset's published statistics, tests the observed split
against the designed 85/15, and checks covariate balance two ways: standardised mean
differences per feature, and the cross-validated AUC of a classifier that tries to predict
treatment from the pre-treatment features (0.5 means the arms are indistinguishable).
"""

from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from liftcast.data import criteo
from liftcast.data.paths import RESULTS
from liftcast.exp.srm import srm_test
from liftcast.report.record import record


def main() -> None:
    df = criteo.load([*criteo.FEATURES, "treatment", "visit", "conversion", "bucket"])
    n = df.height
    t = df["treatment"].to_numpy()
    stats = {
        "rows": n,
        "treatment_ratio": float(t.mean()),
        "visit_rate": float(df["visit"].mean()),
        "conversion_rate": float(df["conversion"].mean()),
    }
    fidelity = {
        "rows": stats["rows"] == criteo.PUBLISHED["rows"],
        "treatment_ratio": round(stats["treatment_ratio"], 2) == criteo.PUBLISHED["treatment_ratio"],
        "visit_rate": round(stats["visit_rate"], 4) == criteo.PUBLISHED["visit_rate"],
        "conversion_rate": round(stats["conversion_rate"], 4) == criteo.PUBLISHED["conversion_rate"],
    }
    n_t = int(t.sum())
    srm = srm_test([n_t, n - n_t], design=[0.85, 0.15])

    x = df.select(criteo.FEATURES).to_numpy()
    smd = {}
    for j, name in enumerate(criteo.FEATURES):
        a, b = x[t == 1, j].astype(np.float64), x[t == 0, j].astype(np.float64)
        smd[name] = float((a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))

    # Classifier two-sample test on a 2M-row sample, 5 folds by bucket.
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(n, 2_000_000, replace=False))
    xs, ts, fold = x[idx], t[idx], df["bucket"].to_numpy()[idx] % 5
    pred = np.empty(idx.size)
    for k in range(5):
        held = fold == k
        model = lgb.LGBMClassifier(n_estimators=100, num_leaves=31, verbose=-1, n_jobs=4, random_state=0)
        model.fit(xs[~held], ts[~held])
        pred[held] = model.predict_proba(xs[held])[:, 1]
    auc = float(roc_auc_score(ts, pred))
    # Reference: the same statistic when treatment labels are shuffled, to size the noise floor.
    perm_auc = float(roc_auc_score(rng.permutation(ts), pred))

    corr = (
        criteo.scan()
        .filter(pl.col("bucket") < 700)
        .select(
            [pl.corr(f, "visit").alias(f"visit|{f}") for f in criteo.FEATURES]
            + [pl.corr(f, "conversion").alias(f"conversion|{f}") for f in criteo.FEATURES]
        )
        .collect()
        .to_dicts()[0]
    )

    out = {
        "published": criteo.PUBLISHED, "measured": stats, "fidelity_match": fidelity,
        "g1_pass": all(fidelity.values()),
        "srm": {"observed": [n_t, n - n_t], "chi2": srm.chi2, "p_value": srm.p_value, "mismatch": srm.mismatch},
        "smd": smd, "max_abs_smd": max(abs(v) for v in smd.values()),
        "treatment_classifier_auc": auc, "shuffled_label_auc": perm_auc,
        "feature_outcome_correlation_train_buckets": corr,
    }  # fmt: skip
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS / "tables" / "p1_g1_criteo_fidelity.json").write_text(json.dumps(out, indent=2))
    base = {"phase": "P1", "dataset": "criteo", "subset": "all", "n": n, "estimator_or_model": "g1"}
    rows = [
        {**base, "metric": k, "value": v, "notes": f"published {criteo.PUBLISHED[k]}"}
        for k, v in stats.items()
    ]
    rows += [
        {**base, "metric": "srm_p_value", "value": srm.p_value, "notes": f"chi2={srm.chi2:.3f} vs designed 85/15"},
        {**base, "metric": "max_abs_smd", "value": out["max_abs_smd"], "notes": "standardised mean difference, f0-f11"},
        {**base, "metric": "treatment_classifier_auc", "value": auc, "n": idx.size,
         "notes": f"5-fold LightGBM on 2M sample; shuffled-label AUC {perm_auc:.4f}"},
    ]  # fmt: skip
    record("p1_g1_criteo", rows)
    print(
        json.dumps(
            {k: v for k, v in out.items() if k != "feature_outcome_correlation_train_buckets"}, indent=1
        )
    )


if __name__ == "__main__":
    main()

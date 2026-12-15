"""Pick the LightGBM base-learner size for P6 by cross-validation inside the train split.

Uses a ~1M-row subsample of TRAIN only (the first 100 train buckets; buckets are a hash of the
user id, so this is a simple random sample) and three folds by ``bucket % 3``. The criterion is
the out-of-fold log-loss of the outcome model ``P(visit | x, t)``, the building block of every
learner. Uplift metrics are deliberately not used for selection: on ~330k held-out rows their
noise is far larger than the differences between these configurations.

The grid is capped at 200 trees so that six learners fit the wall-time budget on 9.8M rows.
The selected configuration is written to ``results/tables/p6_cv.json`` and read by
``scripts/p6_criteo.py``; the test split is never loaded here.
"""

from __future__ import annotations

import os

os.environ.setdefault("POLARS_MAX_THREADS", "6")

import json
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss

from liftcast.data import criteo
from liftcast.data.paths import RESULTS
from liftcast.hte.learners import DEFAULT_PARAMS

CV_BUCKETS, N_FOLDS, SEED = 100, 3, 0
NUM_LEAVES, N_TREES = (31, 63), (100, 200)
OUT = RESULTS / "tables" / "p6_cv.json"


def main() -> None:
    start = time.perf_counter()
    df = (
        criteo.scan()
        .filter(pl.col("bucket") < CV_BUCKETS)
        .select([*criteo.FEATURES, "treatment", "visit", "bucket"])
        .collect()
    )
    X = np.column_stack([df.select(criteo.FEATURES).to_numpy(), df["treatment"].to_numpy()]).astype(
        np.float32
    )
    y = df["visit"].to_numpy()
    fold = df["bucket"].to_numpy() % N_FOLDS
    grid = []
    for leaves in NUM_LEAVES:
        oof = {n: np.empty(len(y)) for n in N_TREES}
        for k in range(N_FOLDS):
            held = fold == k
            params = {**DEFAULT_PARAMS, "num_leaves": leaves, "n_estimators": max(N_TREES)}
            model = lgb.LGBMClassifier(**params, n_jobs=6, random_state=SEED).fit(X[~held], y[~held])
            for n in N_TREES:
                oof[n][held] = model.predict_proba(X[held], num_iteration=n)[:, 1]
        for n in N_TREES:
            grid.append({"num_leaves": leaves, "n_estimators": n, "cv_logloss": float(log_loss(y, oof[n]))})
            print(grid[-1], flush=True)
    best = min(grid, key=lambda row: row["cv_logloss"])
    selected = {**DEFAULT_PARAMS, "num_leaves": best["num_leaves"], "n_estimators": best["n_estimators"]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "n_rows": len(y),
                "train_buckets": f"0-{CV_BUCKETS - 1}",
                "folds": f"bucket % {N_FOLDS}",
                "criterion": "out-of-fold log-loss of P(visit | x, treatment)",
                "grid": grid,
                "selected": selected,
                "wall_s": time.perf_counter() - start,
            },
            indent=2,
        )
        + "\n"
    )
    print("selected", selected, flush=True)


if __name__ == "__main__":
    main()

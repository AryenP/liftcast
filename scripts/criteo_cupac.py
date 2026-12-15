"""Cross-fit the CUPAC covariates for Criteo (visit and conversion) and cache them.

Folds are ``bucket % 5``. Output is row-level, so it goes to the data cache, never the repo.
"""

from __future__ import annotations

import time

import numpy as np
import polars as pl

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT
from liftcast.exp.cupac import cross_fit_predictions
from liftcast.report.record import peak_rss_mb, record

OUT = DATA_ROOT / "cache" / "criteo_cupac.parquet"


def main() -> None:
    df = criteo.load([*criteo.FEATURES, "visit", "conversion", "bucket"])
    features = df.select(criteo.FEATURES).to_numpy().astype(np.float32)
    fold = (df["bucket"].to_numpy() % 5).astype(np.int8)
    cols, rows = {}, []
    for outcome in ("visit", "conversion"):
        start = time.perf_counter()
        y = df[outcome].to_numpy()
        pred = cross_fit_predictions(features, y, fold, binary=True)
        wall = time.perf_counter() - start
        cols[f"cupac_{outcome}"] = pred
        rho = float(np.corrcoef(pred, y)[0, 1])
        rows.append(
            {"phase": "P1", "dataset": "criteo", "subset": "all", "n": len(y),
             "estimator_or_model": "cupac_lgbm_5fold", "metric": f"rho_{outcome}", "value": rho,
             "wall_s": wall, "peak_rss_mb": peak_rss_mb(), "seed_start": 0, "seed_end": 0,
             "notes": "correlation of the cross-fitted prediction with the outcome"}
        )  # fmt: skip
        print(outcome, "rho", rho, "wall", wall, flush=True)
    pl.DataFrame(cols).write_parquet(OUT)
    record("p1_cupac_fit", rows)


if __name__ == "__main__":
    main()

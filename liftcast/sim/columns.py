"""Column layout shared by the Criteo simulations.

Each population (control users, treated users) is cached as one ``(n, 14)`` float64 matrix
whose column sums under an assignment mask are the sufficient statistics of every estimator
the simulations evaluate.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT

# Best single covariate per outcome, chosen by absolute correlation on the train buckets
# (0-699) only; see scripts/criteo_fidelity.py for the measured correlations.
SINGLE_FEATURE = {"visit": "f9", "conversion": "f4"}

ONE, V, C, XV, XV2, XV_V, XC, XC2, XC_C, GV, GV2, GV_V, GC, GC2, GC_C = range(15)
N_COLS = 15


def build(frame: pl.DataFrame) -> NDArray[np.float64]:
    """Stack the statistic columns for a frame holding outcomes, features and CUPAC covariates."""
    v = frame["visit"].to_numpy().astype(np.float64)
    c = frame["conversion"].to_numpy().astype(np.float64)
    xv = frame[SINGLE_FEATURE["visit"]].to_numpy().astype(np.float64)
    xc = frame[SINGLE_FEATURE["conversion"]].to_numpy().astype(np.float64)
    gv = frame["cupac_visit"].to_numpy().astype(np.float64)
    gc = frame["cupac_conversion"].to_numpy().astype(np.float64)
    cols = [np.ones_like(v), v, c, xv, xv**2, xv * v, xc, xc**2, xc * c, gv, gv**2, gv * v, gc, gc**2, gc * c]
    return np.ascontiguousarray(np.column_stack(cols))


def population_path(population: str) -> str:
    """Cache path of a population's column matrix."""
    return str(DATA_ROOT / "cache" / f"aa_cols_{population}.npy")


def frame_with_cupac(extra: list[str] | None = None) -> pl.DataFrame:
    """Criteo outcomes, the two single covariates, treatment, bucket and cached CUPAC covariates."""
    base = [
        "visit",
        "conversion",
        "treatment",
        "bucket",
        *sorted(set(SINGLE_FEATURE.values())),
        *(extra or []),
    ]
    df = criteo.load(base)
    cupac = pl.read_parquet(DATA_ROOT / "cache" / "criteo_cupac.parquet")
    return df.hstack(cupac)


def cache_populations() -> dict[str, int]:
    """Write the control-only and treated-only column matrices; return their sizes."""
    df = frame_with_cupac()
    sizes = {}
    for name, flag in (("control", 0), ("treated", 1)):
        cols = build(df.filter(pl.col("treatment") == flag))
        np.save(population_path(name), cols)
        sizes[name] = cols.shape[0]
    return sizes

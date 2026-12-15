"""ASOS Digital Experiments Dataset loader.

Liu, Kapadia, Hu, Alves & Alzueta, "Datasets for Online Controlled Experiments", NeurIPS 2021
Datasets and Benchmarks Track (arXiv:2111.10198); data at https://osf.io/64jsb/, CC BY 4.0.

The file holds 78 real online controlled experiments. Each row is one
experiment x treatment variant x metric at one checkpoint (12- or 24-hourly, in days since the
experiment started) with the cumulative count, mean and sample variance of the metric in the
control group and in that treatment variant. This is exactly what a sequential test consumes, so
methods can be replayed over the real checkpoint sequence without access to user-level data.

The authors state that the dataset is not representative of ASOS.com's overall business
operations or experimentation programme; :data:`CAVEAT` must accompany every table or plot built
from it. The data stay outside the repository; only aggregates are written to ``results/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from liftcast.data.paths import RAW

ASOS_FILE = RAW / "asos" / "asos_digital_experiments_dataset.parquet"
KEYS = ["experiment_id", "variant_id", "metric_id"]
CITATION = (
    "Liu, Kapadia, Hu, Alves & Alzueta (2021), Datasets for Online Controlled Experiments, "
    "NeurIPS Datasets and Benchmarks, arXiv:2111.10198; CC BY 4.0"
)
CAVEAT = (
    "The ASOS Digital Experiments Dataset is, per its authors, not representative of ASOS.com's "
    "overall business operations or experimentation programme."
)

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Series:
    """One treatment variant compared with control on one metric, over its usable checkpoints."""

    experiment_id: str
    variant_id: int
    metric_id: int
    days: Array  # time since the experiment started
    n: Array  # users in control plus this variant, cumulative
    estimate: Array  # treatment mean minus control mean
    variance: Array  # Welch variance of the estimate


def load() -> pl.DataFrame:
    """The raw table, sorted by experiment, variant, metric and time."""
    if not ASOS_FILE.exists():
        raise FileNotFoundError(f"ASOS dataset not found at {ASOS_FILE}")
    return pl.read_parquet(ASOS_FILE).sort([*KEYS, "time_since_start"])


def series(min_checkpoints: int = 2) -> tuple[list[Series], dict[str, int]]:
    """Checkpoint sequences ready for sequential analysis, plus counts of what was dropped.

    A checkpoint is usable when both arms have at least two users and the Welch variance
    ``var_c / n_c + var_t / n_t`` is finite and positive. The dataset has checkpoints with missing
    variances (a data-capture issue documented in its datasheet) and a few all-zero rows; those
    cannot be tested and are dropped. A comparison is kept when at least ``min_checkpoints``
    usable checkpoints remain; its last usable checkpoint is treated as the end of the experiment.
    """
    frame = load().with_columns(
        (pl.col("variance_c") / pl.col("count_c") + pl.col("variance_t") / pl.col("count_t")).alias("v")
    )
    usable = frame.filter(
        (pl.col("count_c") >= 2) & (pl.col("count_t") >= 2) & pl.col("v").is_finite() & (pl.col("v") > 0)
    )
    out = []
    for (experiment, variant, metric), part in usable.group_by(KEYS, maintain_order=True):
        if part.height < min_checkpoints:
            continue
        out.append(
            Series(
                str(experiment),
                int(variant),
                int(metric),  # type: ignore[arg-type]
                part["time_since_start"].to_numpy(),
                (part["count_c"] + part["count_t"]).to_numpy(),
                (part["mean_t"] - part["mean_c"]).to_numpy(),
                part["v"].to_numpy(),
            )  # fmt: skip
        )
    total = frame.select(KEYS).n_unique()
    counts = {
        "rows": frame.height,
        "rows_dropped": frame.height - usable.height,
        "comparisons": total,
        "comparisons_dropped": total - len(out),
        "experiments": len({s.experiment_id for s in out}),
    }
    return out, counts

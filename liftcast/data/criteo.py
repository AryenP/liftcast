"""Criteo Uplift v2.1 loader (Diemert et al., AdKDD 2018; CC BY-NC-SA 4.0).

The raw CSV is converted once to Parquet with a stable ``user_id`` (the row index) and a
``bucket`` in ``[0, 1000)`` derived from a hash of that id. Buckets define the committed
train/test split and the folds used for cross-fitting, and they are the unit of the bucketed
A/A fast path.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import xxhash

from liftcast.data.paths import PARQUET, RAW

RAW_FILE = RAW / "criteo-research-uplift-v2.1.csv.gz"
PARQUET_FILE = PARQUET / "criteo.parquet"
FEATURES = [f"f{i}" for i in range(12)]
N_BUCKETS = 1000
TRAIN_BUCKETS = range(0, 700)
TEST_BUCKETS = range(700, 1000)

# Published dataset statistics (Criteo AI Lab dataset page) used by gate G1.
PUBLISHED = {
    "rows": 13_979_592,
    "treatment_ratio": 0.85,
    "visit_rate": 0.0470,
    "conversion_rate": 0.0029,
}


def bucket_of(user_ids: np.ndarray) -> np.ndarray:
    """Map user ids to ``xxhash64(id) % 1000`` deterministically."""
    out = np.empty(len(user_ids), dtype=np.int16)
    for i, uid in enumerate(user_ids):
        out[i] = xxhash.xxh64_intdigest(int(uid).to_bytes(8, "little")) % N_BUCKETS
    return out


def convert() -> None:
    """Convert the raw gzip CSV to Parquet (float32 features, int8 flags)."""
    if PARQUET_FILE.exists():
        return
    PARQUET.mkdir(parents=True, exist_ok=True)
    schema = {f: pl.Float32 for f in FEATURES} | {
        c: pl.Int8 for c in ("treatment", "conversion", "visit", "exposure")
    }
    df = pl.read_csv(RAW_FILE, schema_overrides=schema).with_row_index("user_id")
    df = df.with_columns(pl.col("user_id").cast(pl.Int64))
    buckets = bucket_of(df["user_id"].to_numpy())
    df = df.with_columns(pl.Series("bucket", buckets, dtype=pl.Int16))
    df.write_parquet(PARQUET_FILE, compression="zstd")


def scan() -> pl.LazyFrame:
    """Lazily scan the converted Parquet file."""
    return pl.scan_parquet(PARQUET_FILE)


def load(columns: list[str] | None = None) -> pl.DataFrame:
    """Load selected columns into memory."""
    lf = scan()
    return (lf.select(columns) if columns else lf).collect()

"""Hillstrom MineThatData e-mail experiment loader.

Source: Kevin Hillstrom, "The MineThatData E-Mail Analytics And Data Mining Challenge" (2008).
64,000 customers who had purchased in the previous twelve months were randomly assigned, one
third each, to a men's-merchandise e-mail, a women's-merchandise e-mail, or no e-mail; visit,
conversion and spend were recorded over the following two weeks.

The author released the file publicly for analysis without a formal licence, so this project
cites the challenge and never re-hosts the data: only aggregates and generated SQL are committed.

The raw CSV is verified against a pinned SHA-256 and converted once to Parquet with a stable
``customer_id`` (the row index), which is the randomisation unit every spec refers to.
"""

from __future__ import annotations

import hashlib

import polars as pl

from liftcast.data.paths import PARQUET, RAW

RAW_FILE = RAW / "hillstrom.csv"
PARQUET_FILE = PARQUET / "hillstrom.parquet"
SHA256 = "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece"
ROWS = 64_000
CITATION = (
    "Kevin Hillstrom (2008), The MineThatData E-Mail Analytics And Data Mining Challenge, "
    "MineThatData blog. Publicly released for analysis; not redistributed here."
)
ARMS = ("Mens E-Mail", "Womens E-Mail", "No E-Mail")
CONTROL = "No E-Mail"
COVARIATES = ("recency", "history", "mens", "womens", "zip_code", "newbie", "channel")
OUTCOMES = ("visit", "conversion", "spend")


def verify_raw() -> None:
    """Raise unless the raw CSV exists and matches the pinned SHA-256.

    Every number reported from this dataset is only reproducible if it is the same file, so a
    different download is an error rather than a warning.
    """
    if not RAW_FILE.is_file():
        raise FileNotFoundError(
            f"{RAW_FILE} not found. Download the MineThatData challenge CSV from Kevin Hillstrom's blog "
            "and place it there (the file is not redistributed with this project)."
        )
    digest = hashlib.sha256(RAW_FILE.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"{RAW_FILE} has sha256 {digest}, expected {SHA256}")


def convert(force: bool = False) -> None:
    """Verify the raw CSV and convert it to Parquet (no-op when the Parquet file already exists)."""
    if PARQUET_FILE.exists() and not force:
        return
    verify_raw()
    schema = {
        "recency": pl.Int16, "history": pl.Float64, "mens": pl.Int8, "womens": pl.Int8, "newbie": pl.Int8,
        "visit": pl.Int8, "conversion": pl.Int8, "spend": pl.Float64,
    }  # fmt: skip
    df = pl.read_csv(RAW_FILE, schema_overrides=schema).with_row_index("customer_id")
    df = df.with_columns(pl.col("customer_id").cast(pl.Int64))
    if df.height != ROWS:
        raise ValueError(f"{RAW_FILE} has {df.height} rows, expected {ROWS}")
    unexpected = set(df["segment"].unique()) - set(ARMS)
    if unexpected:
        raise ValueError(f"unexpected values in 'segment': {sorted(unexpected)}")
    PARQUET.mkdir(parents=True, exist_ok=True)
    df.write_parquet(PARQUET_FILE, compression="zstd")


def scan() -> pl.LazyFrame:
    """Lazily scan the converted Parquet file, converting it first if necessary."""
    convert()
    return pl.scan_parquet(PARQUET_FILE)


def load(columns: list[str] | None = None) -> pl.DataFrame:
    """Load selected columns into memory."""
    lf = scan()
    return (lf.select(columns) if columns else lf).collect()

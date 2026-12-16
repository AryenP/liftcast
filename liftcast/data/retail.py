"""UCI Online Retail II loader (UCI 502, CC BY 4.0): invoice lines of a UK online gift wholesaler.

The raw file is one xlsx with two sheets, ``Year 2009-2010`` and ``Year 2010-2011``, 1,067,371
invoice lines from 2009-12-01 to 2011-12-09. It is read once with openpyxl (about 30 s) and
cached under ``PARQUET / "retail"``:

* ``lines.parquet``: every line as read, typed, with a ``sheet`` column.
* ``returns.parquet``: the cancellation lines (``Invoice`` starting with ``C``), kept apart.
* ``customer_weeks.parquet``: the cleaned sales lines summed to a customer x week revenue
  matrix, one column per Monday-start week over the whole data range (zeros where a customer
  bought nothing); ``customer_id`` is the first column.
* ``cleaning.json``: the line counts of every cleaning step (see :func:`fidelity_rows`).

Cleaning, in order: the second sheet repeats the first sheet's last nine days (2010-12-01 to
2010-12-09, 22,523 lines, identical line for line), so the second sheet's copy is dropped;
cancellations go to the returns table; lines without a customer id are dropped; lines with a
non-positive quantity or price are dropped; revenue = quantity * price. Exact duplicate lines
within a sheet are kept (the file does not say whether they are repeats or re-entered lines).
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from typing import NamedTuple

import numpy as np
import pandas as pd

from liftcast.data.paths import PARQUET, RAW

os.environ.setdefault("POLARS_MAX_THREADS", "4")  # read before polars starts its thread pool
import polars as pl  # noqa: E402

RAW_ZIP = RAW / "online_retail_ii.zip"
XLSX_NAME = "online_retail_II.xlsx"
SHEETS = ("Year 2009-2010", "Year 2010-2011")
PARQUET_DIR = PARQUET / "retail"
LINES = PARQUET_DIR / "lines.parquet"
RETURNS = PARQUET_DIR / "returns.parquet"
PANEL = PARQUET_DIR / "customer_weeks.parquet"
CLEANING = PARQUET_DIR / "cleaning.json"
EXPECTED_LINES = 1_067_371
EXPECTED_WEEKS = 106  # Monday-start weeks 2009-11-30 .. 2011-12-05
COLUMNS = {
    "Invoice": "invoice", "StockCode": "stock_code", "Description": "description", "Quantity": "quantity",
    "InvoiceDate": "invoice_date", "Price": "price", "Customer ID": "customer_id", "Country": "country",
}  # fmt: skip

COUNT_NOTES = {
    "lines_in": "invoice lines in the xlsx, both sheets",
    "sheet_overlap_lines_dropped": "second-sheet copies of the first sheet's last nine days (2010-12-01 to "
    "2010-12-09), identical line for line; one copy kept",
    "cancellation_lines": "Invoice starts with C; kept in returns.parquet, not in the customer panel",
    "missing_customer_id_lines": "non-cancellation lines without a customer id, dropped",
    "nonpositive_quantity_or_price_lines": "non-cancellation lines with a customer id and quantity <= 0 or "
    "price <= 0, dropped",
    "kept_lines": "sales lines summed into the customer x week panel",
    "exact_duplicate_lines_kept": "kept lines identical to another kept line in every column; not removed",
    "customers": "distinct customer ids in the kept lines",
    "invoices": "distinct invoices in the kept lines",
    "revenue_total": "sum of quantity * price over the kept lines (GBP)",
    "weeks": "Monday-start weeks from the first to the last kept line; the first and last weeks are partial "
    "(data start Tue 2009-12-01, end Fri 2011-12-09)",
}


class CustomerPanel(NamedTuple):
    """Customer x week revenue: ids ``(n,)``, revenue ``(n, w)`` float64, Monday week starts ``(w,)``."""

    customer_id: np.ndarray
    revenue: np.ndarray
    weeks: np.ndarray


def _text(values: list) -> list[str | None]:
    return [None if v is None else str(v) for v in values]


def read_lines(path=RAW_ZIP) -> pl.DataFrame:
    """Read both sheets of the xlsx inside the zip into one typed frame (about 30 s)."""
    from openpyxl import load_workbook  # slow import, only needed for the one-off conversion

    with zipfile.ZipFile(path) as zf:
        book = load_workbook(io.BytesIO(zf.read(XLSX_NAME)), read_only=True, data_only=True)
    frames = []
    for sheet in SHEETS:
        rows = book[sheet].iter_rows(values_only=True)
        header = [COLUMNS[str(h)] for h in next(rows)]
        cols = {name: [] for name in header}
        for row in rows:
            for name, value in zip(header, row, strict=True):
                cols[name].append(value)
        frames.append(
            pl.DataFrame(
                {
                    "invoice": pl.Series(_text(cols["invoice"]), dtype=pl.String),
                    "stock_code": pl.Series(_text(cols["stock_code"]), dtype=pl.String),
                    "description": pl.Series(_text(cols["description"]), dtype=pl.String),
                    "quantity": pl.Series(cols["quantity"], dtype=pl.Int64),
                    "invoice_date": pl.Series(cols["invoice_date"], dtype=pl.Datetime("us")),
                    "price": pl.Series(cols["price"], dtype=pl.Float64),
                    "customer_id": pl.Series(cols["customer_id"], dtype=pl.Int64),
                    "country": pl.Series(_text(cols["country"]), dtype=pl.String),
                    "sheet": pl.Series([sheet] * len(cols["invoice"]), dtype=pl.String),
                }
            )
        )
    return pl.concat(frames)


def clean(lines: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, float]]:
    """Split ``lines`` into sales lines (with ``revenue``) and returns, counting every step."""
    counts: dict[str, float] = {"lines_in": lines.height}
    first_sheet_end = lines.filter(pl.col("sheet") == SHEETS[0])["invoice_date"].max()
    if first_sheet_end is not None:
        overlap = (pl.col("sheet") == SHEETS[1]) & (pl.col("invoice_date") <= first_sheet_end)
        second_start = lines.filter(pl.col("sheet") == SHEETS[1])["invoice_date"].min()
        if second_start is not None and second_start <= first_sheet_end:
            # The copies must match the first sheet over the overlapping dates, or the rule is wrong.
            kept = lines.filter((pl.col("sheet") == SHEETS[0]) & (pl.col("invoice_date") >= second_start))
            dropped = lines.filter(overlap)
            if kept.height != dropped.height:
                raise ValueError(
                    f"sheet overlap is not a plain copy: {kept.height} vs {dropped.height} lines"
                )
        counts["sheet_overlap_lines_dropped"] = lines.filter(overlap).height
        lines = lines.filter(~overlap)
    else:
        counts["sheet_overlap_lines_dropped"] = 0
    is_cancel = pl.col("invoice").str.starts_with("C")
    returns = lines.filter(is_cancel)
    counts["cancellation_lines"] = returns.height
    rest = lines.filter(~is_cancel)
    counts["missing_customer_id_lines"] = rest["customer_id"].null_count()
    rest = rest.drop_nulls("customer_id")
    bad = (pl.col("quantity") <= 0) | (pl.col("price") <= 0)
    counts["nonpositive_quantity_or_price_lines"] = rest.filter(bad).height
    sales = rest.filter(~bad).with_columns((pl.col("quantity") * pl.col("price")).alias("revenue"))
    counts["kept_lines"] = sales.height
    counts["exact_duplicate_lines_kept"] = sales.height - sales.unique().height
    counts["customers"] = sales["customer_id"].n_unique()
    counts["invoices"] = sales["invoice"].n_unique()
    counts["revenue_total"] = float(sales["revenue"].sum())
    return sales, returns, counts


def week_start(days: np.ndarray) -> np.ndarray:
    """Monday on or before each ``datetime64[D]`` date (1970-01-01 was a Thursday)."""
    days = days.astype("datetime64[D]")
    return days - ((days.astype(np.int64) + 3) % 7).astype("timedelta64[D]")


def build_panel(sales: pl.DataFrame) -> CustomerPanel:
    """Sum sales-line revenue into a customer x Monday-start-week matrix over the full date range."""
    days = sales["invoice_date"].to_numpy().astype("datetime64[D]")
    starts = week_start(days)
    weeks = np.arange(starts.min(), starts.max() + np.timedelta64(7, "D"), np.timedelta64(7, "D"))
    ids = np.sort(sales["customer_id"].unique().to_numpy().astype(np.int64))
    row = np.searchsorted(ids, sales["customer_id"].to_numpy().astype(np.int64))
    col = ((starts - weeks[0]) // np.timedelta64(7, "D")).astype(np.int64)
    revenue = np.zeros((ids.size, weeks.size))
    np.add.at(revenue, (row, col), sales["revenue"].to_numpy().astype(np.float64))
    return CustomerPanel(ids, revenue, weeks)


def convert(force: bool = False) -> dict[str, float]:
    """Read the xlsx once, clean, and cache lines, returns, the customer-week panel and the counts."""
    if CLEANING.exists() and PANEL.exists() and not force:
        return json.loads(CLEANING.read_text())
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    lines = read_lines()
    if lines.height != EXPECTED_LINES:
        raise ValueError(f"expected {EXPECTED_LINES} lines, read {lines.height}")
    lines.write_parquet(LINES)
    sales, returns, counts = clean(lines)
    returns.write_parquet(RETURNS)
    panel = build_panel(sales)
    if panel.weeks.size != EXPECTED_WEEKS:
        raise ValueError(f"expected {EXPECTED_WEEKS} weeks, built {panel.weeks.size}")
    counts["weeks"] = panel.weeks.size
    counts["first_week"] = str(panel.weeks[0])
    counts["last_week"] = str(panel.weeks[-1])
    wide = pd.DataFrame(panel.revenue, columns=[str(w) for w in panel.weeks])
    wide.insert(0, "customer_id", panel.customer_id)
    wide.to_parquet(PANEL, index=False)
    CLEANING.write_text(json.dumps(counts, indent=2))
    return counts


def load_panel() -> CustomerPanel:
    """Load the cached customer x week revenue panel (run :func:`convert` first)."""
    wide = pd.read_parquet(PANEL)
    week_cols = [c for c in wide.columns if c != "customer_id"]
    return CustomerPanel(
        wide["customer_id"].to_numpy(dtype=np.int64),
        wide[week_cols].to_numpy(dtype=np.float64),
        np.array(week_cols, dtype="datetime64[D]"),
    )


def fidelity_rows(counts: dict[str, float] | None = None) -> list[dict[str, object]]:
    """Result rows (``phase P5``, ``subset cleaning``) for every cleaning count."""
    counts = counts or json.loads(CLEANING.read_text())
    rows = []
    for key, note in COUNT_NOTES.items():
        if key not in counts:
            continue
        extra = f"; weeks {counts['first_week']} to {counts['last_week']}" if key == "weeks" else ""
        rows.append({"phase": "P5", "dataset": "online_retail_ii", "subset": "cleaning", "n": counts["lines_in"],
                     "estimator_or_model": "data", "metric": key, "value": float(counts[key]),
                     "notes": note + extra})  # fmt: skip
    return rows


def first_purchase_week(revenue: np.ndarray, before: int | None = None) -> np.ndarray:
    """Column of each customer's first positive week among columns ``< before``; NaN if none."""
    bought = revenue[:, :before] > 0
    first = bought.argmax(axis=1).astype(np.float64)
    first[~bought.any(axis=1)] = np.nan
    return first


if __name__ == "__main__":
    from liftcast.report.record import record

    summary = convert()
    record("p5_retail_fidelity", fidelity_rows(summary))
    print(json.dumps(summary, indent=2))

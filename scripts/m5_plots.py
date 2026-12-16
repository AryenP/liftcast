"""Fan charts for three representative M5 series, and interval coverage against nominal.

Usage: ``uv run python scripts/m5_plots.py [--only fan|coverage]``

Plot 1, ``results/plots/m5_fan_charts.png``: daily sales of three item-store series over
BT2-BT4 (d_1858-1941), the cached LGBM_blend point forecast for BT4 and split-conformal 50% and
95% bands calibrated on the cached BT1-BT3 forecasts only. The series are chosen by rule from the
history up to d_1913 (the BT4 origin), never by eye:

* steady: the largest dollar sales over d_1886-1913 (``liftcast.fc.wrmsse.dollar_sales``);
* intermittent: among series with no sale on at least 71 of the 91 days d_1823-1913 (zero
  share 0.77-1.0, the "intermittent" third of the bridge write-up), the lower median of dollar
  sales over d_1886-1913, ties broken by row order;
* new item: the latest first sale (``liftcast.fc.lgbm.first_sale_day``) among series with at
  least 56 days of history before d_1914, i.e. a first sale on or before d_1858, ties broken by
  row order.

Plot 2, ``results/plots/m5_coverage_vs_nominal.png``: measured coverage of the 50/80/95%
intervals of every model with a ``results/rows/p2_m5_final_<model>.csv`` file against the
nominal level. Those rows were written by ``scripts/m5_final.py`` (intervals calibrated on
BT1-BT4, coverage measured on the evaluation window); this script only reads them.

Nothing here reads the evaluation window: every actual plotted is ``load_history().sales``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from liftcast.data import m5
from liftcast.data.paths import RESULTS
from liftcast.fc.backtest import BACKTEST_WINDOWS
from liftcast.fc.intervals import fit_intervals
from liftcast.fc.lgbm import first_sale_day
from liftcast.fc.spec import load_forecast
from liftcast.fc.wrmsse import WEIGHT_DAYS, dollar_sales
from liftcast.report.p1 import ACCENT, GRID, INK, style
from liftcast.report.record import peak_rss_mb

MODEL = "LGBM_blend"
ORIGIN = BACKTEST_WINDOWS[3].start  # d_1914: the first BT4 day; history d_1..d_1913 is known
ZERO_DAYS = 91
ZERO_SHARE_RANGE = (0.77, 1.0)
MIN_HISTORY = 56
PLOT_FIRST = BACKTEST_WINDOWS[1].start  # d_1858, the first BT2 day
BAND_LEVELS = (0.5, 0.95)
PALETTE = [ACCENT, "#2f6f8f", "#6b7f3a", "#52606d", "#8a6d3b", "#7b5ea7", "#3a8a7a"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X"]


# --------------------------------------------------------------------------------------------
# Representative-series rules (pure functions of the history before the origin)
# --------------------------------------------------------------------------------------------


def zero_share(sales: np.ndarray, origin: int, days: int = ZERO_DAYS) -> np.ndarray:
    """Share of zero-sale days over ``d_{origin-days} .. d_{origin-1}`` for every row.

    With ``origin=1914`` and ``days=91`` this is d_1823-1913, the window ``scripts/p5_bridge.py``
    uses to split series into thirds before the BT4 window.
    """
    if origin - 1 - days < 0 or origin - 1 > sales.shape[1]:
        raise ValueError(f"need {days} days before d_{origin}, the panel has days d_1..d_{sales.shape[1]}")
    block = sales[:, origin - 1 - days : origin - 1]
    return (block == 0).mean(axis=1)


def _dollars_before(sales: np.ndarray, prices: np.ndarray, origin: int) -> np.ndarray:
    """Dollar sales over the last ``WEIGHT_DAYS`` days before ``origin`` (the WRMSSE weights)."""
    return dollar_sales(sales[:, : origin - 1], prices)


def select_steady(sales: np.ndarray, prices: np.ndarray, origin: int) -> int:
    """Row with the largest dollar sales over the 28 days before ``origin`` (first row on a tie)."""
    return int(np.argmax(_dollars_before(sales, prices, origin)))


def select_intermittent(
    sales: np.ndarray,
    prices: np.ndarray,
    origin: int,
    share_range: tuple[float, float] = ZERO_SHARE_RANGE,
    days: int = ZERO_DAYS,
) -> int:
    """Lower median of dollar sales among rows whose zero share lies within ``share_range``.

    Members are sorted by (dollar sales, row index) and the one at position ``(n - 1) // 2`` is
    returned, so an even-sized group gives the lower of its two middle rows and equal dollars
    go to the earlier row.
    """
    share = zero_share(sales, origin, days)
    members = np.flatnonzero((share >= share_range[0]) & (share <= share_range[1]))
    if members.size == 0:
        raise ValueError(
            f"no row has a zero share within {share_range} over the {days} days before d_{origin}"
        )
    dollars = _dollars_before(sales, prices, origin)[members]
    order = np.lexsort((members, dollars))
    return int(members[order[(members.size - 1) // 2]])


def select_new_item(sales: np.ndarray, origin: int, min_history: int = MIN_HISTORY) -> int:
    """Row with the latest first sale that still has ``min_history`` days of history before ``origin``.

    The history of a row counts from its first-sale day to ``d_{origin-1}``, so a row qualifies
    when its first sale is on or before ``d_{origin - min_history}``. Rows that never sold before
    the origin are ignored; ties go to the earliest row.
    """
    first = first_sale_day(sales[:, : origin - 1])
    eligible = first <= origin - min_history  # NaN (never sold) compares False
    if not eligible.any():
        raise ValueError(f"no row has {min_history} days of history before d_{origin}")
    latest = first[eligible].max()
    return int(np.flatnonzero(eligible & (first == latest))[0])


def select_representatives(sales: np.ndarray, prices: np.ndarray, origin: int = ORIGIN) -> dict[str, int]:
    """The three rules applied to the history before ``origin``: steady, intermittent, new item."""
    return {
        "steady": select_steady(sales, prices, origin),
        "intermittent": select_intermittent(sales, prices, origin),
        "new item": select_new_item(sales, origin),
    }


# --------------------------------------------------------------------------------------------
# Plot 1: fan charts
# --------------------------------------------------------------------------------------------


def describe(panel: m5.Panel, row: int, origin: int = ORIGIN) -> dict[str, object]:
    """Id, store, zero share, dollar sales and first sale of one row, as known at the origin."""
    first = first_sale_day(panel.sales[row : row + 1, : origin - 1])[0]
    return {
        "row": row,
        "item_id": panel.static["item_id"].iloc[row],
        "store_id": panel.static["store_id"].iloc[row],
        "zero_share": float(zero_share(panel.sales[row : row + 1], origin)[0]),
        "dollar_sales": float(
            _dollars_before(panel.sales[row : row + 1], panel.prices[row : row + 1], origin)[0]
        ),
        "first_sale_day": int(first) if np.isfinite(first) else None,
    }


def fan_charts(panel: m5.Panel, picks: dict[str, int], out: Path) -> dict[str, dict[str, float]]:
    """Three stacked panels: actuals over BT2-BT4, the BT4 forecast and its conformal bands.

    Returns, per pick, a few numbers about the bands for the console (widths and whether the
    point forecast lies inside its own 50% band on every day).
    """
    *calib, test = BACKTEST_WINDOWS
    calib_f = np.hstack([load_forecast(MODEL, w.name) for w in calib])
    calib_y = np.hstack([panel.sales[:, w.cutoff : w.end] for w in calib])
    bands = fit_intervals(calib_f, calib_y, levels=BAND_LEVELS)
    forecast = load_forecast(MODEL, test.name)
    print(
        f"conformal bands: {calib_f.size:,} calibration pairs from {', '.join(w.name for w in calib)}, "
        f"{len(bands.edges) + 1} forecast bins, levels {BAND_LEVELS}"
    )

    first, last = PLOT_FIRST, test.end
    dates = pd.DatetimeIndex(panel.calendar["date"])[first - 1 : last]
    horizon = dates[test.start - first : test.end - first + 1]
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 9.5), sharex=True)
    diagnostics: dict[str, dict[str, float]] = {}
    for k, (ax, (label, row)) in enumerate(zip(axes, picks.items(), strict=True)):
        info = describe(panel, row)
        actual = panel.sales[row, first - 1 : last]
        f = forecast[row]
        lo50, hi50 = bands.interval(f, 0.5)
        lo95, hi95 = bands.interval(f, 0.95)
        ax.axvspan(
            horizon[0], horizon[-1], color=GRID, alpha=0.45, linewidth=0, label="BT4 (forecast window)"
        )
        ax.fill_between(horizon, lo95, hi95, color=ACCENT, alpha=0.16, linewidth=0, label="95% band")
        ax.fill_between(horizon, lo50, hi50, color=ACCENT, alpha=0.38, linewidth=0, label="50% band")
        ax.plot(dates, actual, color=INK, linewidth=1.1, label="actual")
        ax.plot(horizon, f, color=ACCENT, linewidth=1.7, label=f"{MODEL} point forecast")
        for w in BACKTEST_WINDOWS[1:]:
            ax.axvline(dates[w.start - first], color=INK, linewidth=0.6, linestyle=":", alpha=0.6)
            if k == 0:
                ax.text(mdates.date2num(dates[w.start - first + 1]), 0.97, w.name,
                        transform=ax.get_xaxis_transform(), fontsize=8, color=INK, va="top")  # fmt: skip
        title = (
            f"{label}: {info['item_id']} at {info['store_id']}; zero-sale share "
            f"{info['zero_share']:.2f} over d_{ORIGIN - ZERO_DAYS}-{ORIGIN - 1}; "
            f"${info['dollar_sales']:,.0f} over d_{ORIGIN - WEIGHT_DAYS}-{ORIGIN - 1}"
        )
        if label == "new item":
            title += f"; first sale d_{info['first_sale_day']} ({m5.d_to_date(info['first_sale_day'])})"
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylabel("units sold per day", fontsize=9, color=INK)
        ax.set_ylim(bottom=0)
        style(ax)
        diagnostics[label] = {
            "forecast_min": float(f.min()),
            "forecast_max": float(f.max()),
            "width50_mean": float((hi50 - lo50).mean()),
            "width95_mean": float((hi95 - lo95).mean()),
            "days_forecast_outside_50": int(((f < lo50) | (f > hi50)).sum()),
            "days_upper50_below_lower50": int((hi50 < lo50).sum()),
            "days_upper50_below_zero": int((hi50 < 0).sum()),
            "days_upper95_below_lower95": int((hi95 < lo95).sum()),
            "actual_in_50": float(
                ((actual[-test.horizon :] >= lo50) & (actual[-test.horizon :] <= hi50)).mean()
            ),
            "actual_in_95": float(
                ((actual[-test.horizon :] >= lo95) & (actual[-test.horizon :] <= hi95)).mean()
            ),
        }
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y"))
    axes[-1].set_xlabel(
        f"day (d_{first} = {dates[0].date()} to d_{last} = {dates[-1].date()})", fontsize=9, color=INK
    )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.012, 0.942), ncol=5, frameon=False, fontsize=8.5
    )
    fig.suptitle(
        f"M5 bottom-level fan charts: {MODEL} point forecast for {test.name} (d_{test.start}-{test.end}), "
        f"split-conformal bands calibrated on BT1-BT3\nactuals d_{first}-{last} (BT2-BT4); "
        f"series chosen by rule on the history up to d_{ORIGIN - 1}",
        fontsize=11, color=INK, x=0.01, y=0.992, ha="left", va="top",
    )  # fmt: skip
    # Fixed margins: the title and legend sit above the panels, which tight_layout would not
    # account for.
    fig.subplots_adjust(left=0.065, right=0.985, bottom=0.065, top=0.895, hspace=0.3)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return diagnostics


# --------------------------------------------------------------------------------------------
# Plot 2: measured coverage against nominal
# --------------------------------------------------------------------------------------------


def coverage_rows(rows_dir: Path) -> pd.DataFrame:
    """Coverage rows of every ``p2_m5_final_<model>.csv`` with a ``nominal`` column added."""
    files = sorted(rows_dir.glob("p2_m5_final_*.csv"))
    if not files:
        raise FileNotFoundError(f"no p2_m5_final_*.csv under {rows_dir}")
    rows = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    cov = rows[rows["metric"].str.startswith("coverage_")].copy()
    cov["nominal"] = cov["metric"].str.split("_").str[1].astype(int) / 100
    if (cov["window"] != "eval").any():
        raise ValueError("coverage rows from a window other than eval")
    return cov[["estimator_or_model", "window", "nominal", "value", "notes"]].sort_values(
        ["estimator_or_model", "nominal"]
    )


def coverage_vs_nominal(cov: pd.DataFrame, out: Path) -> None:
    """Measured coverage against nominal (left) and the gap in percentage points (right)."""
    order = (
        (cov["value"] - cov["nominal"])
        .abs()
        .groupby(cov["estimator_or_model"])
        .max()
        .sort_values()
        .index.tolist()
    )
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    dodge = 0.011
    for j, name in enumerate(order):
        cur = cov[cov["estimator_or_model"] == name].sort_values("nominal")
        x = cur["nominal"].to_numpy() + (j - (len(order) - 1) / 2) * dodge
        kw = {"marker": MARKERS[j % len(MARKERS)], "color": PALETTE[j % len(PALETTE)], "linestyle": "none",
              "markersize": 6, "markeredgewidth": 0.6, "markeredgecolor": "white", "label": name}  # fmt: skip
        ax.plot(cur["nominal"], cur["value"], **kw)  # exact x, so the 45-degree comparison holds
        ax2.plot(x, 100 * (cur["value"] - cur["nominal"]), **kw)  # spread sideways to tell models apart
    ax.plot([0.4, 1.0], [0.4, 1.0], color=INK, linewidth=0.8, linestyle="--", label="measured = nominal")
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(sorted(cov["nominal"].unique()))
    ax.set_xlabel("nominal central coverage", fontsize=9, color=INK)
    ax.set_ylabel("measured coverage, bottom level", fontsize=9, color=INK)
    ax.set_title("Measured against nominal", fontsize=10, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax2.axhline(0, color=INK, linewidth=0.8, linestyle="--")
    # The right panel is clipped to +-1 pp so the model forecasts can be told apart; models beyond
    # that are listed in text (their points are also in the left panel).
    limit = 1.0
    ax2.set_ylim(-limit, limit)
    off_scale = []
    for name in order:
        cur = cov[cov["estimator_or_model"] == name].sort_values("nominal")
        gaps = 100 * (cur["value"] - cur["nominal"]).to_numpy()
        if (np.abs(gaps) > limit).any():
            off_scale.append(f"{name}: " + ", ".join(f"{g:+.1f}" for g in gaps) + " pp")
    if off_scale:
        ax2.text(0.02, 0.97, "beyond the axis, at 50 / 80 / 95%:\n" + "\n".join(off_scale),
                 transform=ax2.transAxes, fontsize=8, color=INK, va="top", ha="left")  # fmt: skip
    ax2.set_xticks(sorted(cov["nominal"].unique()))
    ax2.set_xlabel(
        "nominal central coverage (markers spread sideways within each level)", fontsize=9, color=INK
    )
    ax2.set_ylabel("measured minus nominal, percentage points", fontsize=9, color=INK)
    ax2.set_title(f"Gap to nominal, within ±{limit:.0f} pp", fontsize=10, color=INK, loc="left")
    style(ax2)
    n_models = cov["estimator_or_model"].nunique()
    fig.suptitle(
        f"Split-conformal interval coverage of {n_models} M5 models on the evaluation window d_1942-1969 "
        "(calibrated on BT1-BT4; 30,490 series x 28 days)",
        fontsize=11, color=INK, x=0.01, ha="left",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", choices=["fan", "coverage"], default=None, help="make one plot only")
    args = parser.parse_args()
    out_dir = RESULTS / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only in (None, "coverage"):
        cov = coverage_rows(RESULTS / "rows")
        coverage_vs_nominal(cov, out_dir / "m5_coverage_vs_nominal.png")
        print("coverage points plotted (model, nominal, measured, window):")
        for r in cov.itertuples(index=False):
            print(f"  {r.estimator_or_model:<20} {r.nominal:.2f}  {r.value:.4f}  {r.window}")

    if args.only in (None, "fan"):
        panel = m5.load_history()
        sales_known = panel.sales[:, : ORIGIN - 1]
        picks = select_representatives(panel.sales, panel.prices, ORIGIN)
        share = zero_share(sales_known, ORIGIN)
        group = (share >= ZERO_SHARE_RANGE[0]) & (share <= ZERO_SHARE_RANGE[1])
        dollars = _dollars_before(sales_known, panel.prices, ORIGIN)
        median_dollars = dollars[picks["intermittent"]]
        first = first_sale_day(sales_known)
        print(f"rules, all on the history up to d_{ORIGIN - 1}:")
        print(f"  steady: largest dollar sales over d_{ORIGIN - WEIGHT_DAYS}-{ORIGIN - 1}")
        n_at_median = int((dollars[group] == median_dollars).sum())
        print(
            f"  intermittent: zero share over d_{ORIGIN - ZERO_DAYS}-{ORIGIN - 1} within {ZERO_SHARE_RANGE} "
            f"({int(group.sum()):,} of {len(share):,} series, {group.mean():.1%}); "
            f"lower median of their dollar sales = ${median_dollars:,.2f} "
            f"({n_at_median} series at that value)"
        )
        eligible = first <= ORIGIN - MIN_HISTORY
        latest = int(first[eligible].max())
        print(
            f"  new item: latest first sale among first sales on or before d_{ORIGIN - MIN_HISTORY} "
            f"({int(eligible.sum()):,} eligible series; {int((first == latest).sum())} share the latest, "
            f"d_{latest})"
        )
        for label, row in picks.items():
            print(f"  {label}: {describe(panel, row)}")
        diagnostics = fan_charts(panel, picks, out_dir / "m5_fan_charts.png")
        for label, d in diagnostics.items():
            print(f"  bands for {label}: {d}")
    print(f"peak RSS {peak_rss_mb():.0f} MiB")


if __name__ == "__main__":
    main()

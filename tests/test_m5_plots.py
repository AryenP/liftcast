"""Representative-series rules of scripts/m5_plots.py, checked on the synthetic panel."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from liftcast.fc.lgbm import first_sale_day
from liftcast.fc.synthetic import make_panel
from liftcast.fc.wrmsse import dollar_sales

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
# Forecast origin on the 140-day panel: the history is d_1..d_112, the zero-share window is the
# 91 days d_22..d_112 (columns 21..111) and the dollar window the 28 days d_85..d_112 (columns
# 84..111). make_panel() prices are 2.0 before column 100 and 2.5 from it.
ORIGIN = 113
BLOCK = slice(ORIGIN - 92, ORIGIN - 1)
DOLLAR_START = ORIGIN - 29


@pytest.fixture(scope="module")
def rules():
    spec = importlib.util.spec_from_file_location("m5_plots", SCRIPTS / "m5_plots.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def planted() -> tuple[np.ndarray, np.ndarray]:
    """Sales and prices with known zero shares and dollar sales planted on rows 0-4.

    Row 0: 80 of 91 zero days, $44.  Row 1: 71 zero days (share 0.7802, just inside 0.77), $42.
    Row 2: 70 zero days (share 0.7692, just outside), $2,225, the steady seller.
    Row 3: 85 zero days, $36.  Row 4: all 91 days zero, $0.  Row 5 keeps its Poisson draws.
    """
    panel = make_panel()
    sales = panel.sales.copy()
    sales[:5, BLOCK] = 0
    sales[0, DOLLAR_START : DOLLAR_START + 11] = 2  # 11 days x 2 units x $2.0 = $44
    sales[1, DOLLAR_START : DOLLAR_START + 20] = 1  # 16 x $2.0 + 4 x $2.5 = $42
    sales[2, DOLLAR_START : DOLLAR_START + 21] = 50  # 50 x (16 x $2.0 + 5 x $2.5) = $2,225
    sales[3, DOLLAR_START : DOLLAR_START + 6] = 3  # 6 x 3 x $2.0 = $36
    return sales, panel.prices


def test_zero_share_counts_the_91_days_before_the_origin(rules) -> None:
    sales, _ = planted()
    share = rules.zero_share(sales, ORIGIN)
    assert share[0] == pytest.approx(80 / 91)
    assert share[1] == pytest.approx(71 / 91)
    assert share[2] == pytest.approx(70 / 91)
    assert share[4] == 1.0
    # Days outside the window do not count: zeros on d_21 and d_113 leave the share unchanged.
    edited = sales.copy()
    edited[5, ORIGIN - 93] = 0
    edited[5, ORIGIN - 1] = 0
    assert rules.zero_share(edited, ORIGIN)[5] == share[5]
    with pytest.raises(ValueError):
        rules.zero_share(sales, 50)  # fewer than 91 days before the origin


def test_steady_is_the_largest_dollar_seller_over_the_last_28_days(rules) -> None:
    sales, prices = planted()
    dollars = dollar_sales(sales[:, : ORIGIN - 1], prices)
    assert dollars[2] == pytest.approx(2225.0) and dollars[0] == pytest.approx(44.0)
    assert rules.select_steady(sales, prices, ORIGIN) == int(np.argmax(dollars)) == 2
    # A tie goes to the earlier row.
    tied = sales.copy()
    tied[5] = tied[2]
    assert rules.select_steady(tied, prices, ORIGIN) == 2


def test_intermittent_is_the_lower_median_of_the_zero_share_group(rules) -> None:
    sales, prices = planted()
    # Default range 0.77-1.0: rows 0, 1, 3, 4 (row 2 at 70/91 is just outside). Dollars sorted:
    # row 4 ($0), row 3 ($36), row 1 ($42), row 0 ($44); the lower median of four is position 1.
    assert rules.select_intermittent(sales, prices, ORIGIN) == 3
    # Narrower ranges change the group: rows 0 and 1 only (median position 0 = the smaller, row 1);
    # rows 3 and 4 only (row 4 at $0).
    assert rules.select_intermittent(sales, prices, ORIGIN, share_range=(0.77, 0.9)) == 1
    assert rules.select_intermittent(sales, prices, ORIGIN, share_range=(0.9, 1.0)) == 4
    # Equal dollars go to the earlier row: rows 1 and 4 both all-zero.
    tied = sales.copy()
    tied[1, BLOCK] = 0
    assert rules.select_intermittent(tied, prices, ORIGIN, share_range=(0.95, 1.0)) == 1


def test_intermittent_raises_when_no_series_is_intermittent_enough(rules) -> None:
    panel = make_panel()
    assert (
        rules.zero_share(panel.sales, ORIGIN).max() < 0.77
    )  # the premise: Poisson(1..5) rarely sells nothing
    with pytest.raises(ValueError):
        rules.select_intermittent(panel.sales, panel.prices, ORIGIN)


def test_new_item_is_the_latest_launch_with_enough_history(rules) -> None:
    panel = make_panel()
    sales = panel.sales
    first = first_sale_day(sales[:, : ORIGIN - 1])
    launch = int(first[5])  # the late launcher: zero through d_40
    assert 41 <= launch <= ORIGIN - 56
    eligible = first <= ORIGIN - 56
    expected = int(np.flatnonzero(eligible & (first == first[eligible].max()))[0])
    assert rules.select_new_item(sales, ORIGIN) == expected == 5
    # "At least min_history days" counts the first-sale day through d_{origin-1}.
    assert rules.select_new_item(sales, ORIGIN, min_history=ORIGIN - launch) == 5
    without = rules.select_new_item(sales, ORIGIN, min_history=ORIGIN - launch + 1)
    others = first <= launch - 1
    assert without == int(np.flatnonzero(others & (first == first[others].max()))[0]) != 5
    # Ties go to the earlier row; a row that never sold is ignored.
    edited = sales.copy()
    edited[[2, 4], :49] = 0
    edited[[2, 4], 49] = 1  # rows 2 and 4 first sell on d_50, later than row 5
    edited[0] = 0
    assert rules.select_new_item(edited, ORIGIN) == 2
    with pytest.raises(ValueError):
        rules.select_new_item(sales, ORIGIN, min_history=ORIGIN)


def test_representatives_combine_the_three_rules(rules) -> None:
    sales, prices = planted()
    picks = rules.select_representatives(sales, prices, ORIGIN)
    assert picks == {"steady": 2, "intermittent": 3, "new item": 5}
    static = make_panel().static
    ids = {label: (static["item_id"].iloc[row], static["store_id"].iloc[row]) for label, row in picks.items()}
    assert ids == {
        "steady": ("F_1_2", "CA_1"),
        "intermittent": ("F_1_0", "TX_1"),
        "new item": ("F_1_2", "TX_1"),
    }

"""Panel B (Online Retail II customers): cleaning rules, week panel, window membership and leak safety.

Everything runs on tiny synthetic transactions and revenue matrices; no dataset is needed.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest

from liftcast.bridge import retail_panel as rp
from liftcast.bridge import simulate as sim
from liftcast.data.retail import CustomerPanel, build_panel, clean, fidelity_rows, week_start


def lines_frame() -> pl.DataFrame:
    """Ten invoice lines exercising every cleaning rule (see ``expected`` in the test)."""
    d = dt.datetime
    rows = [
        # sheet, invoice, stock, qty, date, price, customer
        ("Year 2009-2010", "1", "A", 2, d(2010, 1, 4, 10), 1.5, 100),  # kept, revenue 3.0
        ("Year 2009-2010", "C2", "A", -2, d(2010, 1, 5, 10), 1.5, 100),  # cancellation -> returns
        ("Year 2009-2010", "3", "B", 1, d(2010, 1, 6, 10), 2.0, None),  # no customer id
        ("Year 2009-2010", "4", "B", 1, d(2010, 1, 7, 10), 0.0, 101),  # zero price
        ("Year 2009-2010", "5", "D", -1, d(2010, 1, 7, 11), 5.0, 101),  # negative quantity (discount line)
        ("Year 2009-2010", "6", "A", 3, d(2010, 12, 9, 12), 1.0, 102),  # kept, 3.0 (first sheet's last day)
        ("Year 2009-2010", "6", "A", 3, d(2010, 12, 9, 12), 1.0, 102),  # exact duplicate, kept, 3.0
        ("Year 2010-2011", "6", "A", 3, d(2010, 12, 9, 12), 1.0, 102),  # second-sheet copy -> dropped
        ("Year 2010-2011", "6", "A", 3, d(2010, 12, 9, 12), 1.0, 102),  # second-sheet copy -> dropped
        ("Year 2010-2011", "7", "E", 4, d(2010, 12, 13, 9), 2.5, 100),  # kept, 10.0
    ]
    return pl.DataFrame(
        {
            "invoice": [r[1] for r in rows],
            "stock_code": [r[2] for r in rows],
            "description": ["x"] * len(rows),
            "quantity": pl.Series([r[3] for r in rows], dtype=pl.Int64),
            "invoice_date": pl.Series([r[4] for r in rows], dtype=pl.Datetime("us")),
            "price": [r[5] for r in rows],
            "customer_id": pl.Series([r[6] for r in rows], dtype=pl.Int64),
            "country": ["United Kingdom"] * len(rows),
            "sheet": [r[0] for r in rows],
        }
    )


def make_retail_panel(n_customers: int = 300, n_weeks: int = 80, seed: int = 0) -> CustomerPanel:
    """Customers with a first-purchase week, a weekly purchase probability and gamma basket sizes."""
    rng = np.random.default_rng(seed)
    level = rng.gamma(2.0, 60.0, n_customers)
    p_buy = rng.beta(2.0, 6.0, n_customers)
    first = rng.integers(0, n_weeks - 10, n_customers)
    buys = rng.random((n_customers, n_weeks)) < p_buy[:, None]
    buys &= np.arange(n_weeks)[None, :] >= first[:, None]
    revenue = buys * rng.gamma(2.0, level[:, None] / 2, (n_customers, n_weeks))
    weeks = np.arange(np.datetime64("2009-11-30"), np.datetime64("2009-11-30") + np.timedelta64(7 * n_weeks, "D"),
                      np.timedelta64(7, "D"))  # fmt: skip
    return CustomerPanel(np.arange(n_customers) + 12346, revenue, weeks)


def test_cleaning_rules_and_counts():
    sales, returns, counts = clean(lines_frame())
    expected = {
        "lines_in": 10, "sheet_overlap_lines_dropped": 2, "cancellation_lines": 1, "missing_customer_id_lines": 1,
        "nonpositive_quantity_or_price_lines": 2, "kept_lines": 4, "exact_duplicate_lines_kept": 1,
        "customers": 2, "invoices": 3, "revenue_total": 19.0,
    }  # fmt: skip
    assert {k: counts[k] for k in expected} == expected
    assert returns["invoice"].to_list() == ["C2"]
    assert sales["revenue"].to_list() == [3.0, 3.0, 3.0, 10.0]
    assert sales["customer_id"].null_count() == 0
    rows = fidelity_rows({**counts, "weeks": 50, "first_week": "2010-01-04", "last_week": "2010-12-13"})
    assert {r["metric"] for r in rows} >= set(expected)
    assert all(isinstance(r["value"], float) for r in rows)


def test_week_panel_covers_every_monday_week():
    sales, _, _ = clean(lines_frame())
    panel = build_panel(sales)
    assert panel.weeks[0] == np.datetime64("2010-01-04") and panel.weeks[-1] == np.datetime64("2010-12-13")
    assert panel.weeks.size == 50 and panel.revenue.shape == (2, 50)
    assert np.all(np.diff(panel.weeks) == np.timedelta64(7, "D"))
    assert panel.customer_id.tolist() == [100, 102]
    assert panel.revenue[0, 0] == 3.0 and panel.revenue[0, -1] == 10.0
    assert (
        panel.revenue[1, 49] == 0.0 and panel.revenue[1, 48] == 6.0
    )  # 2010-12-09 falls in the week of Dec 6
    assert panel.revenue.sum() == 19.0
    days = np.array(["2010-12-05", "2010-12-06", "2010-12-12"], dtype="datetime64[D]")  # Sun, Mon, Sun
    assert week_start(days).tolist() == [dt.date(2010, 11, 29), dt.date(2010, 12, 6), dt.date(2010, 12, 6)]


def test_units_are_customers_active_in_the_prior_26_weeks():
    panel = make_retail_panel(n_customers=40, n_weeks=80)
    index = 60
    revenue = panel.revenue
    revenue[0] = 0.0
    revenue[0, index : index + 8] = 50.0  # buys only inside the window
    revenue[1] = 0.0
    revenue[1, index - 27] = 50.0  # last purchase one week too early
    revenue[2] = 0.0
    revenue[2, index - 26] = 50.0  # first week of the history
    revenue[3] = 0.0
    revenue[3, index - 1] = 50.0  # last week of the history
    units = rp.active_units(revenue, index)
    assert 0 not in units and 1 not in units and 2 in units and 3 in units
    expected = np.flatnonzero((revenue[:, index - 26 : index] > 0).any(axis=1))
    assert np.array_equal(units, expected)
    window = rp.build_window(panel, dt.date(2009, 11, 30) + dt.timedelta(weeks=index))
    assert np.array_equal(window.units, expected)
    assert window.outcome.shape == window.strata.shape == (expected.size,)


def test_no_covariate_reads_a_week_at_or_after_the_window_start():
    panel = make_retail_panel(n_customers=300, n_weeks=80)
    index = 60
    start = dt.date(2009, 11, 30) + dt.timedelta(weeks=index)
    rng = np.random.default_rng(1)
    extra = {"forecast_ets": rng.gamma(2.0, 30.0, 300), "forecast_chronos": rng.gamma(2.0, 30.0, 300)}
    clean_window = rp.build_window(panel, start, extra)
    poisoned = panel.revenue.copy()
    poisoned[:, index:] = 1000.0 + rng.gamma(2.0, 100.0, (300, 80 - index))
    poisoned_window = rp.build_window(CustomerPanel(panel.customer_id, poisoned, panel.weeks), start, extra)
    assert set(clean_window.covariates) == {
        "pre_mean_4w", "pre_mean_8w", "pre_mean_26w", "seasonal_naive", "direct_lgbm", "forecast_ets", "forecast_chronos",
    }  # fmt: skip
    for name, values in clean_window.covariates.items():
        if name == "direct_lgbm":  # two LightGBM fits on identical data; allow for floating-point noise
            assert np.allclose(values, poisoned_window.covariates[name], rtol=1e-9, atol=1e-9), name
        else:
            assert np.array_equal(values, poisoned_window.covariates[name]), name
    # The forecast covariates are produced from the same revenue matrix in another process:
    # their inputs (the trailing context) and the ETS forecast itself must not see the window either.
    for clean_part, poisoned_part in zip(
        rp._context(panel.revenue, index, 52), rp._context(poisoned, index, 52), strict=True
    ):
        assert np.array_equal(clean_part, poisoned_part, equal_nan=True)
    assert np.array_equal(
        rp.ets_window_forecast(panel.revenue, index, n_jobs=1),
        rp.ets_window_forecast(poisoned, index, n_jobs=1),
    )
    assert np.array_equal(clean_window.units, poisoned_window.units)
    assert np.array_equal(clean_window.strata, poisoned_window.strata)
    assert np.array_equal(clean_window.is_new, poisoned_window.is_new)
    assert not np.allclose(clean_window.outcome, poisoned_window.outcome)
    assert np.allclose(clean_window.outcome, panel.revenue[clean_window.units, index : index + 8].sum(axis=1))
    assert np.array_equal(clean_window.covariates["forecast_ets"], extra["forecast_ets"][clean_window.units])
    assert clean_window.train_windows == 4  # origins 52, 44, 36, 28 each have 26 weeks of history


def test_cupac_training_windows_end_before_the_window():
    for index in (27, 35, 43, 51, 59, 91):
        origins = rp.training_origins(index)
        assert all(o + rp.WINDOW_WEEKS <= index for o in origins)
        assert all(o - rp.HISTORY_WEEKS >= 0 for o in origins)
        assert origins == sorted(origins, reverse=True)
    assert rp.training_origins(27) == []
    assert rp.training_origins(35) == [27]
    assert rp.training_origins(43) == [35, 27]
    assert len(rp.training_origins(91)) == 8
    panel = make_retail_panel(n_customers=50, n_weeks=60)
    assert rp.direct_window_forecast(panel.revenue, 35) is None  # one earlier window is not enough
    window = rp.build_window(panel, dt.date(2009, 11, 30) + dt.timedelta(weeks=35))
    assert "direct_lgbm" not in window.covariates and window.train_windows == 0
    assert "seasonal_naive" not in window.covariates  # fewer than 52 weeks of history


def test_planned_windows_on_the_real_week_grid():
    weeks = np.arange(np.datetime64("2009-11-30"), np.datetime64("2011-12-06"), np.timedelta64(7, "D"))
    panel = CustomerPanel(np.arange(3), np.zeros((3, weeks.size)), weeks)
    assert weeks.size == 106
    assert [rp.week_index(panel, s) for s in rp.WINDOW_STARTS] == [27, 35, 43, 51, 59, 67, 75, 83, 91]
    assert rp.usable_windows(panel) == list(rp.WINDOW_STARTS)
    assert all(rp.week_index(panel, s) + rp.WINDOW_WEEKS <= weeks.size for s in rp.WINDOW_STARTS)
    with pytest.raises(ValueError):
        rp.week_index(panel, dt.date(2010, 6, 8))  # a Tuesday
    short = CustomerPanel(np.arange(3), np.zeros((3, 40)), weeks[:40])
    assert rp.usable_windows(short) == [dt.date(2010, 6, 7)]  # index 27 + 8 <= 40, index 35 + 8 > 40


def test_simulate_uses_panel_b_estimators_and_restores_the_engine_table():
    rng = np.random.default_rng(2)
    n = 1500
    signal = rng.gamma(1.5, 40.0, n)
    y = signal * rng.lognormal(0, 0.3, n)
    cov = {"pre_mean_8w": signal + rng.normal(0, 5, n), "pre_mean_4w": signal + rng.normal(0, 8, n),
           "pre_mean_26w": signal + rng.normal(0, 3, n), "forecast_ets": signal}  # fmt: skip
    before = sim.ESTIMATORS
    out = rp.simulate(y, cov, (0.0, 0.05), sim.complete_assignment(rng, n, 2000))
    assert sim.ESTIMATORS is before and "cuped_pre_mean_28" in sim.ESTIMATORS
    names = {name for name, _ in out.estimates}
    assert names == {"diff_in_means", "cuped_pre_mean_8w", "cuped_multi_4_8_26w", "forecast_ets",
                     "forecast_ets_plus_pre_mean_lin"}  # fmt: skip
    for name in names:
        res = sim.summarise(*out.estimates[(name, 0.05)], out.truth[0.05])
        assert abs(res["bias"]) < 4 * res["bias_mc_se"], name
        assert 0.93 <= res["coverage"] <= 0.97, name
    raw = sim.summarise(*out.estimates[("diff_in_means", 0.05)], out.truth[0.05])
    adj = sim.summarise(*out.estimates[("forecast_ets", 0.05)], out.truth[0.05])
    assert adj["empirical_se"] < 0.8 * raw["empirical_se"]


def test_rank_groups_are_equal_sized_even_with_ties():
    values = np.array([5.0] * 50 + [1.0] * 30 + [9.0] * 20)
    groups = rp.rank_groups(values, 10)
    assert np.bincount(groups, minlength=10).tolist() == [10] * 10
    assert groups[values == 1.0].max() < groups[values == 9.0].min()
    terciles = rp.rank_groups(np.arange(7, dtype=float), 3)
    assert np.bincount(terciles).tolist() == [3, 2, 2]


def test_new_customers_and_heterogeneous_multiplier():
    panel = make_retail_panel(n_customers=60, n_weeks=70)
    index = 60
    revenue = panel.revenue
    revenue[0] = 0.0
    revenue[0, index - 8] = 20.0  # first purchase exactly 8 weeks before: new
    revenue[1] = 0.0
    revenue[1, index - 9] = 20.0  # one week earlier: not new
    revenue[2] = 0.0
    revenue[2, index - 30] = 20.0
    revenue[2, index - 2] = 20.0  # returning customer: not new
    window = rp.build_window(panel, dt.date(2009, 11, 30) + dt.timedelta(weeks=index))
    pos = {u: i for i, u in enumerate(window.units)}
    assert window.is_new[pos[0]] and not window.is_new[pos[1]] and not window.is_new[pos[2]]
    assert np.array_equal(rp.segment_members(window, "new"), window.is_new)
    assert (
        rp.segment_members(window, "low").sum()
        + rp.segment_members(window, "mid").sum()
        + rp.segment_members(window, "high").sum()
        == window.units.size
    )
    assert (
        window.spend_26w[rp.segment_members(window, "low")].max()
        <= window.spend_26w[rp.segment_members(window, "high")].min()
    )
    mult = rp.heterogeneous_multiplier(window)
    assert np.mean(mult * window.outcome) == pytest.approx(window.outcome.mean())
    assert set(np.round(mult / mult.min(), 6)) == {1.0, 2.0, 3.0}


def test_load_forecasts_checks_length(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "CACHE", tmp_path)
    start = dt.date(2010, 6, 7)
    np.save(tmp_path / f"forecast_ets_{start.isoformat()}.npy", np.ones(7))
    assert set(rp.load_forecasts(start, 7)) == {"forecast_ets"}
    with pytest.raises(ValueError):
        rp.load_forecasts(start, 8)
    assert rp.load_forecasts(dt.date(2010, 8, 2), 7) == {}


def test_ets_forecast_shape_and_zero_history():
    panel = make_retail_panel(n_customers=30, n_weeks=60, seed=3)
    index = 56
    revenue = panel.revenue
    revenue[0] = 0.0  # never bought: forecast 0
    revenue[1] = 0.0
    revenue[1, index - 2] = 40.0  # two weeks of history: mean of the observed weeks times 8
    out = rp.ets_window_forecast(revenue, index, n_jobs=1)
    assert out.shape == (30,) and np.all(out >= 0)
    assert out[0] == 0.0
    assert out[1] == pytest.approx(20.0 * 8)
    assert np.all(out[(revenue[:, :index] > 0).any(axis=1)] >= 0)

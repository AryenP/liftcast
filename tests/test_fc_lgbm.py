"""LightGBM features: hand-checked values and proofs that nothing looks ahead."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from liftcast.data.m5 import Panel
from liftcast.fc.lgbm import (
    KNOWN_FEATURES,
    LgbmConfig,
    first_sale_day,
    known_features,
    lgbm_forecast,
    sales_features,
    training_matrix,
)
from liftcast.fc.synthetic import make_panel

NONREC = LgbmConfig(strategy="nonrecursive", lags=(28, 35), roll_windows=(7, 28))
REC = LgbmConfig(strategy="recursive", lags=(1, 7), roll_windows=(7, 28))


def test_rolling_mean_matches_hand_computation() -> None:
    sales = np.arange(1, 101, dtype=np.float32)[None, :]  # day k sold k units
    feats = sales_features(sales, np.array([100, 128]), NONREC)
    names = NONREC.sales_feature_names
    # Day 128, min_lag 28: the 7-day window is days 94..100 (mean 97); lag_28 is day 100.
    assert feats[0, 1, names.index("rmean_7")] == pytest.approx(97.0)
    assert feats[0, 1, names.index("lag_28")] == 100.0
    assert feats[0, 1, names.index("lag_35")] == 93.0
    assert feats[0, 1, names.index("dow_mean_4")] == pytest.approx(np.mean([100, 93, 86, 79]))
    # Day 100: window is days 66..72 (mean 69).
    assert feats[0, 0, names.index("rmean_7")] == pytest.approx(69.0)
    assert feats[0, 0, names.index("rstd_28")] == pytest.approx(np.std(np.arange(45, 73)))


@pytest.mark.parametrize("cfg", [NONREC, REC])
def test_features_do_not_change_when_the_future_changes(cfg: LgbmConfig) -> None:
    """The classic leak: a rolling statistic that peeks into the horizon.

    Features of day ``t`` built from the full history must equal those built from a history in
    which every day after ``t - min_lag`` has been replaced by garbage.
    """
    panel = make_panel()
    days = np.array([100, 110, 126])
    full = sales_features(panel.sales, days, cfg)
    for j, day in enumerate(days):
        corrupted = panel.sales.copy()
        corrupted[:, day - cfg.min_lag :] = 1e6
        again = sales_features(corrupted, np.array([day]), cfg)[:, 0]
        np.testing.assert_array_equal(full[:, j], again)
        # ... and they do change when the most recent permitted day changes.
        corrupted[:, day - cfg.min_lag - 1] += 1.0
        assert not np.array_equal(sales_features(corrupted, np.array([day]), cfg)[:, 0], again)


def test_horizon_features_equal_those_from_truncated_history() -> None:
    panel = make_panel()
    cutoff = 112
    horizon_days = np.arange(cutoff + 1, cutoff + 29)
    from_truncated = sales_features(panel.truncate(cutoff).sales, horizon_days, NONREC)
    from_full = sales_features(panel.sales, horizon_days, NONREC)
    np.testing.assert_array_equal(from_truncated, from_full)


@pytest.mark.parametrize(("cfg", "last_ok"), [(NONREC, 140), (REC, 113)])
def test_requesting_a_day_that_needs_unseen_sales_raises(cfg: LgbmConfig, last_ok: int) -> None:
    truncated = make_panel().truncate(112).sales
    sales_features(truncated, np.array([last_ok]), cfg)
    with pytest.raises(ValueError, match="needs sales after d_112"):
        sales_features(truncated, np.array([last_ok + 1]), cfg)


def test_lag_below_min_lag_is_rejected() -> None:
    bad = replace(NONREC, lags=(27,))
    with pytest.raises(ValueError, match="below min_lag"):
        sales_features(make_panel().sales, np.array([120]), bad)


def test_known_features_values() -> None:
    panel = make_panel()
    first = first_sale_day(panel.sales)
    feats = known_features(panel, np.array([101, 108]), first)
    col = KNOWN_FEATURES.index
    np.testing.assert_allclose(feats[:, 0, col("price")], 2.5)
    np.testing.assert_allclose(feats[:, 0, col("price_chg_7")], 0.25)  # 2.0 -> 2.5 on day 101
    np.testing.assert_allclose(feats[:, 1, col("price_chg_7")], 0.0)
    np.testing.assert_allclose(feats[:, 0, col("price_rel_dept")], 1.0)
    # Expanding item mean through day 101: 100 days at 2.0 and one at 2.5.
    np.testing.assert_allclose(feats[0, 0, col("price_rel_item")], 2.5 / (202.5 / 101), rtol=1e-6)
    assert feats[0, 0, col("age")] == 101 - first[0]
    # SNAP follows the series' own state: day 101 is index 100 -> CA flag on, TX flag off.
    np.testing.assert_array_equal(feats[:, 0, col("snap")], [1, 1, 1, 0, 0, 0])
    # Prices after the requested days are never read.
    later = panel.prices.copy()
    later[:, 108:] = 99.0
    changed = Panel(panel.static, panel.sales, later, panel.calendar)
    np.testing.assert_array_equal(feats, known_features(changed, np.array([101, 108]), first))


def test_training_matrix_drops_prelaunch_rows() -> None:
    panel = make_panel()
    cfg = replace(NONREC, train_days=120)
    x, y = training_matrix(panel, cfg)
    first = first_sale_day(panel.sales)
    days = np.arange(21, 141)
    expected_rows = int((days[None, :] >= first[:, None]).sum())
    assert x.shape == (expected_rows, len(cfg.feature_names)) and y.shape == (expected_rows,)
    assert first[5] >= 41 and expected_rows < 6 * 120


@pytest.mark.parametrize("cfg", [NONREC, REC])
def test_forecast_ignores_everything_after_the_origin(cfg: LgbmConfig) -> None:
    small = replace(cfg, train_days=80, n_rounds=5, num_leaves=4, min_data_in_leaf=5, max_bin=15)
    panel = make_panel()
    sales = panel.sales.copy()
    sales[4] = 0.0  # a series that never sells is forecast as zero
    panel = Panel(panel.static, sales, panel.prices, panel.calendar)
    forecast = lgbm_forecast(panel.truncate(112), 28, small)
    assert forecast.shape == (6, 28) and (forecast >= 0).all()
    assert (forecast[4] == 0).all() and forecast[:4].mean() == pytest.approx(3.0, abs=1.5)

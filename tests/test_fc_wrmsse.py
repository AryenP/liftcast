"""WRMSSE on tiny synthetic hierarchies with hand-computed values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from liftcast.fc.wrmsse import (
    M5_LEVELS,
    WrmsseScorer,
    build_hierarchy,
    dollar_sales,
    naive_scale,
)


def _two_series() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    static = pd.DataFrame({"store_id": ["S", "S"], "item_id": ["a", "b"]})
    train = np.array([[0.0, 2.0, 4.0, 2.0], [1.0, 1.0, 3.0, 1.0]])
    dollars = np.array([6.0, 2.0])
    actual = np.array([[2.0, 4.0], [1.0, 1.0]])
    return static, train, dollars, actual


def test_hand_computed_two_level_hierarchy() -> None:
    static, train, dollars, actual = _two_series()
    hierarchy = build_hierarchy(static, levels=[(), ("item_id",)])
    forecast = np.array([[3.0, 3.0], [1.0, 3.0]])

    # Scales. a: starts at its first non-zero (2, 4, 2) -> (4 + 4) / 2 = 4.
    #         b: (1, 1, 3, 1) -> (0 + 4 + 4) / 3 = 8/3.  total: (1, 3, 7, 3) -> (4+16+16)/3 = 12.
    # MSE.    a: (1 + 1) / 2 = 1.   b: (0 + 4) / 2 = 2.   total errors (-1, -1) -> 1.
    rmsse_total = np.sqrt(1 / 12)
    rmsse_a, rmsse_b = np.sqrt(1 / 4), np.sqrt(2 / (8 / 3))
    level_items = 0.75 * rmsse_a + 0.25 * rmsse_b
    expected = (rmsse_total + level_items) / 2

    scorer = WrmsseScorer(train, dollars, hierarchy)
    result = scorer.score(actual, forecast)
    np.testing.assert_allclose(scorer.scale, [12.0, 4.0, 8 / 3])
    np.testing.assert_allclose(scorer.weights, [1.0, 0.75, 0.25])
    np.testing.assert_allclose(result.per_level, [rmsse_total, level_items])
    assert result.total == pytest.approx(expected)
    np.testing.assert_allclose(scorer.rmsse(actual, forecast), [rmsse_total, rmsse_a, rmsse_b])


def test_perfect_forecast_scores_zero() -> None:
    static, train, dollars, actual = _two_series()
    scorer = WrmsseScorer(train, dollars, build_hierarchy(static, levels=[(), ("item_id",)]))
    assert scorer.score(actual, actual).total == 0.0


def test_scale_starts_at_first_nonzero_and_handles_empty_rows() -> None:
    history = np.array([[0.0, 0.0, 3.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0, 5.0]])
    scale = naive_scale(history)
    assert scale[0] == pytest.approx((4.0 + 0.0) / 2)
    assert np.isnan(scale[1]) and np.isnan(scale[2])


def test_zero_weight_series_with_undefined_scale_is_ignored() -> None:
    static = pd.DataFrame({"item_id": ["a", "b"]})
    train = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0]])  # b has not launched: no scale
    hierarchy = build_hierarchy(static, levels=[(), ("item_id",)])
    scorer = WrmsseScorer(train, np.array([5.0, 0.0]), hierarchy)
    result = scorer.score(np.array([[1.0], [0.0]]), np.array([[2.0], [0.0]]))
    assert np.isfinite(result.total)
    assert result.per_level[1] == pytest.approx(1.0)  # weight 1 on a: sqrt(1 / 1)


def test_weighted_series_without_scale_raises() -> None:
    static = pd.DataFrame({"item_id": ["a", "b"]})
    train = np.array([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
    hierarchy = build_hierarchy(static, levels=[(), ("item_id",)])
    with pytest.raises(ValueError, match="zero or undefined scale"):
        WrmsseScorer(train, np.array([5.0, 1.0]), hierarchy)


def test_dollar_sales_uses_last_days_and_treats_missing_price_as_zero() -> None:
    train = np.array([[9.0, 1.0, 2.0], [9.0, 3.0, 4.0]])
    prices = np.array([[1.0, 2.0, 2.0, 7.0], [1.0, np.nan, 0.5, 7.0]])
    np.testing.assert_allclose(dollar_sales(train, prices, days=2), [6.0, 2.0])


def test_m5_levels_node_counts_on_a_small_grid() -> None:
    rows = [
        {"item_id": f"{dept}_{i}", "dept_id": dept, "cat_id": dept[0], "store_id": store,
         "state_id": store[:2]}
        for store in ("CA_1", "CA_2", "TX_1")
        for dept in ("F_1", "F_2", "H_1")
        for i in range(2)
    ]  # fmt: skip
    hierarchy = build_hierarchy(pd.DataFrame(rows), M5_LEVELS)
    counts = np.bincount(hierarchy.level)
    np.testing.assert_array_equal(counts, [1, 2, 3, 2, 3, 4, 6, 6, 9, 6, 12, 18])
    np.testing.assert_allclose(hierarchy.agg.sum(axis=1).A1[0], 18)
    # Every level partitions the bottom series.
    for level in range(hierarchy.n_levels):
        np.testing.assert_allclose(hierarchy.agg[hierarchy.level == level].sum(axis=0), 1.0)

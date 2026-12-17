"""LightGBM features: hand-checked values and proofs that nothing looks ahead."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from liftcast.data.m5 import Panel
from liftcast.fc.lgbm import (
    FEEDBACK_MODES,
    KNOWN_FEATURES,
    LgbmConfig,
    fed_back,
    first_sale_day,
    fit,
    known_features,
    lgbm_forecast,
    predict,
    sales_features,
    training_matrix,
)
from liftcast.fc.models.lgbm_variants import NONRECURSIVE, RECURSIVE, SPECS
from liftcast.fc.registry import LGBM_NONRECURSIVE, LGBM_RECURSIVE, MODELS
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


# --- feedback variants of the recursive strategy -------------------------------------------------

VARIANT_CHANGE = {
    "LGBM_rec_round": ("feedback", "round"),
    "LGBM_rec_zero_lt_half": ("feedback", "zero_lt_half"),
    "LGBM_rec_no_nonzero_feat": ("drop_features", ("rnonzero_28",)),
    "LGBM_rec_sample": ("feedback", "sample"),
}


def test_registered_lgbm_hashes_are_unchanged_by_the_later_fields() -> None:
    """The cached LGBM_rec and LGBM_nonrec backtests carry these hashes; new fields at their
    defaults must stay out of the hashed configuration."""
    assert MODELS["LGBM_rec"].config_hash == "3cb20c49b2"
    assert MODELS["LGBM_nonrec"].config_hash == "d66abcd109"
    assert MODELS["LGBM_blend"].config_hash == "c4955678aa"
    assert not {"feedback", "drop_features"} & set(MODELS["LGBM_rec"].config)
    assert LgbmConfig(strategy="recursive", feedback="round").as_dict()["feedback"] == "round"


def test_each_variant_is_lgbm_rec_with_one_change() -> None:
    assert RECURSIVE == LGBM_RECURSIVE
    assert {name for name, spec in SPECS.items() if not spec.components} == set(VARIANT_CHANGE)
    base = MODELS["LGBM_rec"].config
    for name, (field, value) in VARIANT_CHANGE.items():
        spec = MODELS[name]
        assert spec is SPECS[name] and spec.description and spec.config_hash != MODELS["LGBM_rec"].config_hash
        config = dict(spec.config)
        assert config.pop(field) == value
        assert config == base


def test_config_rejects_bad_feedback_and_unknown_dropped_features() -> None:
    with pytest.raises(ValueError, match="unknown feedback"):
        LgbmConfig(strategy="recursive", feedback="median")
    with pytest.raises(ValueError, match="recursive strategy only"):
        replace(NONREC, feedback="round")
    with pytest.raises(ValueError, match="unknown features"):
        replace(REC, drop_features=("rnonzero_7",))


def test_fed_back_values() -> None:
    rng = np.random.default_rng(0)
    means = np.array([0.2, 0.49, 0.5, 1.4, 2.6])
    assert fed_back(means, "mean", rng) is means
    np.testing.assert_array_equal(fed_back(means, "round", rng), [0.0, 0.0, 0.0, 1.0, 3.0])
    np.testing.assert_array_equal(fed_back(means, "zero_lt_half", rng), [0.0, 0.0, 0.5, 1.4, 2.6])
    draws = fed_back(np.full(10_000, 1.4), "sample", np.random.default_rng(0))
    assert draws.dtype == np.float64 and draws.min() >= 0 and np.array_equal(draws, np.rint(draws))
    assert draws.mean() == pytest.approx(1.4, abs=0.05)  # standard error 0.012
    np.testing.assert_array_equal(draws, fed_back(np.full(10_000, 1.4), "sample", np.random.default_rng(0)))
    with pytest.raises(ValueError, match="unknown feedback"):
        fed_back(means, "median", rng)


def test_dropping_a_feature_removes_only_its_column() -> None:
    panel = make_panel()
    days = np.array([100, 120])
    without = replace(REC, drop_features=("rnonzero_28",))
    assert "rnonzero_28" not in without.feature_names
    assert len(without.feature_names) == len(REC.feature_names) - 1
    keep = [i for i, name in enumerate(REC.sales_feature_names) if name != "rnonzero_28"]
    full = sales_features(panel.sales, days, REC)
    np.testing.assert_array_equal(sales_features(panel.sales, days, without), full[:, :, keep])
    x, _ = training_matrix(panel, replace(without, train_days=20))
    assert x.shape[1] == len(without.feature_names)


class _Stub:
    """Stands in for a fitted booster: one constant per call, keeping a copy of every feature matrix
    (``predict`` reuses the matrix in place, so the copy is needed)."""

    def __init__(self, values: list[float]) -> None:
        self.values, self.seen = values, []

    def predict(self, x: np.ndarray) -> np.ndarray:
        self.seen.append(x.copy())
        return np.full(len(x), self.values[len(self.seen) - 1])


EXPECTED_FEEDBACK = {
    "mean": lambda v, rng: np.full(6, v),
    "round": lambda v, rng: np.full(6, float(round(v))),
    "zero_lt_half": lambda v, rng: np.full(6, 0.0 if v < 0.5 else v),
    "sample": lambda v, rng: rng.poisson(np.full(6, v)).astype(float),
}


@pytest.mark.parametrize("feedback", FEEDBACK_MODES)
def test_feedback_changes_only_what_enters_the_lag_buffer(feedback: str) -> None:
    cfg = replace(REC, feedback=feedback)
    panel = make_panel().truncate(112)
    stub = _Stub([0.3, 0.7, 1.6])
    forecast = predict(stub, panel, 3, cfg)
    # The returned forecasts are the raw means in every mode.
    np.testing.assert_array_equal(forecast, np.tile([0.3, 0.7, 1.6], (6, 1)))
    rng = np.random.default_rng(cfg.seed)
    fed = [EXPECTED_FEEDBACK[feedback](v, rng) for v in (0.3, 0.7)]
    col = cfg.sales_feature_names.index
    sales = panel.sales
    # Day 1 sees real sales only: its lag_1 is day 112 whatever the mode.
    np.testing.assert_array_equal(stub.seen[0][:, col("lag_1")], sales[:, 111])
    # Day 2's lag_1 is day 1's fed-back forecast, day 3's is day 2's.
    np.testing.assert_allclose(stub.seen[1][:, col("lag_1")], fed[0], rtol=1e-6)
    np.testing.assert_allclose(stub.seen[2][:, col("lag_1")], fed[1], rtol=1e-6)
    # Day 3's count of non-zero days covers days 87-114: 26 real days plus the two fed-back
    # values, each counted only when it is above zero.
    real = (sales[:, 86:112] > 0).sum(axis=1)
    expected = (real + (fed[0] > 0) + (fed[1] > 0)) / 28
    np.testing.assert_allclose(stub.seen[2][:, col("rnonzero_28")], expected, rtol=1e-6)


def test_feedback_modes_agree_on_day_one_with_a_fitted_model() -> None:
    small = replace(REC, train_days=80, n_rounds=5, num_leaves=4, min_data_in_leaf=5, max_bin=15)
    panel = make_panel().truncate(112)
    model = fit(*training_matrix(panel, small), small, threads=1)
    forecasts = {mode: predict(model, panel, 28, replace(small, feedback=mode)) for mode in FEEDBACK_MODES}
    for forecast in forecasts.values():
        assert forecast.shape == (6, 28) and (forecast >= 0).all()
        np.testing.assert_array_equal(forecast[:, 0], forecasts["mean"][:, 0])
    # The non-recursive path does not read feedback at all: the field cannot even be set for it.
    nonrec = replace(NONREC, train_days=80, n_rounds=5, num_leaves=4, min_data_in_leaf=5, max_bin=15)
    assert predict(fit(*training_matrix(panel, nonrec), nonrec, threads=1), panel, 28, nonrec).shape == (
        6,
        28,
    )


# --- equal averages of each variant with LGBM_nonrec --------------------------------------------

VARIANT_HASH = {
    "LGBM_rec_round": "d0454e2472",
    "LGBM_rec_zero_lt_half": "88250075fd",
    "LGBM_rec_no_nonzero_feat": "eb47fdb9f1",
    "LGBM_rec_sample": "6bfdbb07bd",
}
BLEND_HASH = {
    "LGBM_blend_round": "e8125ebcc7",
    "LGBM_blend_zero_lt_half": "d5ff9585a2",
    "LGBM_blend_no_nonzero_feat": "668d092c0b",
    "LGBM_blend_sample": "839122c151",
}


def test_variant_hashes_are_pinned() -> None:
    """The cached variant backtests carry these hashes; the blends' configs embed them."""
    for name, expected in VARIANT_HASH.items():
        assert MODELS[name].config_hash == expected, name


def test_each_variant_blend_mirrors_lgbm_blend() -> None:
    """Every ``LGBM_blend_<suffix>`` is LGBM_blend with LGBM_rec swapped for ``LGBM_rec_<suffix>``:
    no forecast function, the same configuration shape, and the components' live hashes."""
    assert NONRECURSIVE == LGBM_NONRECURSIVE
    assert set(SPECS) == set(VARIANT_CHANGE) | set(BLEND_HASH)
    reference = MODELS["LGBM_blend"]
    assert reference.config_hash == "c4955678aa"
    assert reference.config == {
        "family": "blend",
        "components": {
            "LGBM_nonrec": MODELS["LGBM_nonrec"].config_hash,
            "LGBM_rec": MODELS["LGBM_rec"].config_hash,
        },
    }
    for name, expected_hash in BLEND_HASH.items():
        variant = name.replace("LGBM_blend_", "LGBM_rec_")
        spec = MODELS[name]
        assert spec is SPECS[name] and spec.fn is None and spec.description
        assert spec.components == (variant, "LGBM_nonrec")
        swapped = {k: v for k, v in reference.config["components"].items() if k != "LGBM_rec"}
        swapped[variant] = MODELS[variant].config_hash
        assert spec.config == {**reference.config, "components": swapped}
        assert spec.config["components"]["LGBM_nonrec"] == MODELS["LGBM_nonrec"].config_hash == "d66abcd109"
        assert spec.config_hash == expected_hash, name
    assert len(set(BLEND_HASH.values())) == len(BLEND_HASH)
    assert not set(BLEND_HASH.values()) & {MODELS[n].config_hash for n in ("LGBM_blend", *VARIANT_HASH)}

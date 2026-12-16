"""Causal forest learner on a synthetic randomised experiment with a known effect (synthetic only)."""

from __future__ import annotations

import numpy as np
import pytest

from liftcast.hte.forest import DEFAULT_PARAMS, PREDICT_CHUNK, CausalForest
from liftcast.hte.learners import UpliftLearner

E = 0.85
SMALL = {"n_estimators": 40, "min_samples_leaf": 20, "n_jobs": 1, "random_state": 0}


def true_cate(X: np.ndarray) -> np.ndarray:
    """Effect: a step in ``x0`` plus a ramp in ``x1``; ``x2`` and ``x3`` carry no effect."""
    return 1.0 * (X[:, 0] > 0) + 0.5 * np.clip(X[:, 1], -1, 1)


def make_experiment(seed: int, n: int = 6_000, share: float = E):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    t = (rng.random(n) < share).astype(np.int8)
    y = (X[:, 2] + true_cate(X) * t + rng.normal(size=n)).astype(np.float32)
    return X, t, y


@pytest.fixture(scope="module")
def fitted():
    X, t, y = make_experiment(0)
    return CausalForest(SMALL, propensity=E).fit(X, t, y)


class TestEffectRecovery:
    def test_predictions_follow_the_true_effect_on_fresh_data(self, fitted):
        X_new, _, _ = make_experiment(1)
        pred = fitted.predict_uplift(X_new)
        tau = true_cate(X_new)
        assert pred.shape == (X_new.shape[0],) and pred.dtype == np.float32
        assert np.isfinite(pred).all()
        assert np.corrcoef(pred, tau)[0, 1] > 0.7
        # Right scale as well as right order: the mean effect is 0.5 by construction.
        assert pred.mean() == pytest.approx(tau.mean(), abs=0.1)

    def test_the_step_in_x0_is_found(self, fitted):
        X_new, _, _ = make_experiment(2)
        pred = fitted.predict_uplift(X_new)
        assert pred[X_new[:, 0] > 0].mean() - pred[X_new[:, 0] <= 0].mean() > 0.6

    def test_raw_treatment_equals_centred_treatment(self):
        # The leaf model has an intercept, so shifting T by the propensity and y by its mean cannot
        # change theta: the learner (raw 0/1 T, raw y) must match EconML fed the centred inputs.
        from econml.grf import CausalForest as EconCausalForest

        X, t, y = make_experiment(3, n=2_000)
        learner = CausalForest(SMALL, propensity=E).fit(X, t, y)
        raw = learner.predict_uplift(X)
        t_centred = EconCausalForest(**learner.params).fit(X, t.astype(np.float64) - E, y)
        np.testing.assert_allclose(t_centred.predict(X).reshape(-1), raw, atol=1e-9)
        # Shifting y too is invariant in exact arithmetic; in floating point it can flip a split
        # whose criterion ties to rounding, so only near-equality is asserted.
        both = EconCausalForest(**learner.params).fit(X, t.astype(np.float64) - E, y - y.mean())
        delta = both.predict(X).reshape(-1) - raw
        assert np.abs(delta).mean() < 1e-2 and np.corrcoef(both.predict(X).reshape(-1), raw)[0, 1] > 0.999


class TestInterface:
    def test_is_an_uplift_learner_named_cf(self, fitted):
        assert isinstance(fitted, UpliftLearner) and CausalForest.name == "CF"

    def test_predict_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            CausalForest(SMALL, propensity=E).predict_uplift(np.zeros((3, 4), dtype=np.float32))

    def test_shape_and_arm_validation(self):
        X, t, y = make_experiment(4, n=500)
        with pytest.raises(ValueError):
            CausalForest(SMALL, propensity=E).fit(X, t[:-1], y)
        with pytest.raises(ValueError):
            CausalForest(SMALL, propensity=E).fit(X, np.ones_like(t), y)

    def test_feature_count_is_checked_at_prediction(self, fitted):
        with pytest.raises(ValueError):
            fitted.predict_uplift(np.zeros((5, 3), dtype=np.float32))

    @pytest.mark.parametrize("bad", [0.0, 1.0, 1.5])
    def test_propensity_is_validated(self, bad):
        with pytest.raises(ValueError):
            CausalForest(SMALL, propensity=bad)

    def test_same_seed_same_predictions(self):
        X, t, y = make_experiment(5, n=1_500)
        a = CausalForest(SMALL, propensity=E).fit(X, t, y).predict_uplift(X)
        b = CausalForest(SMALL, propensity=E).fit(X, t, y).predict_uplift(X)
        np.testing.assert_array_equal(a, b)

    def test_chunked_prediction_matches_one_call(self, fitted, monkeypatch):
        import liftcast.hte.forest as forest_module

        X_new, _, _ = make_experiment(6, n=1_000)
        whole = fitted.predict_uplift(X_new)
        monkeypatch.setattr(forest_module, "PREDICT_CHUNK", 256)
        np.testing.assert_array_equal(fitted.predict_uplift(X_new), whole)
        assert PREDICT_CHUNK > 256

    def test_params_merge_over_defaults_and_full_params_include_econml_defaults(self):
        learner = CausalForest({"n_estimators": 8}, propensity=E)
        assert learner.params["n_estimators"] == 8
        assert learner.params["min_samples_leaf"] == DEFAULT_PARAMS["min_samples_leaf"] == 200
        full = learner.forest_params()
        assert full["n_estimators"] == 8 and full["honest"] is True and full["fit_intercept"] is True
        assert full["inference"] is False and full["criterion"] == "mse"

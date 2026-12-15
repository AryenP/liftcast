"""Meta-learners on a synthetic randomised experiment with a known effect (synthetic data only)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from liftcast.hte import metrics as m
from liftcast.hte.learners import (
    LEARNERS,
    Nuisance,
    cross_fit_outcomes,
    doubly_robust_outcome,
    make_learner,
    transformed_outcome,
)

E = 0.85
PARAMS = {"n_estimators": 60, "num_leaves": 8, "min_child_samples": 100, "n_jobs": 1, "random_state": 0}


def true_cate(X: np.ndarray) -> np.ndarray:
    """Effect on the visit probability: large where ``x0 > 0``, growing with ``x1``, never negative."""
    return 0.02 + 0.20 * (X[:, 0] > 0) + 0.10 * np.clip(X[:, 1], 0, 1)


def baseline(X: np.ndarray) -> np.ndarray:
    """Control visit probability, driven by ``x2``: who visits anyway is unrelated to the effect."""
    return 0.10 + 0.40 / (1 + np.exp(-2 * X[:, 2]))


def make_experiment(seed: int, n: int = 30_000, share: float = E, binary: bool = True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    t = (rng.random(n) < share).astype(np.int8)
    mean = baseline(X) + true_cate(X) * t
    y = (rng.random(n) < mean).astype(np.int8) if binary else (mean + rng.normal(size=n)).astype(np.float32)
    fold = rng.integers(0, 3, n)
    return X, t, y, fold


@pytest.fixture(scope="module")
def experiment():
    return make_experiment(0), make_experiment(1)


class TestEveryLearner:
    @pytest.mark.parametrize("name", sorted(LEARNERS))
    def test_recovers_the_ranking_of_the_true_effect(self, name, experiment):
        (X, t, y, fold), (X_new, t_new, y_new, _) = experiment
        learner = make_learner(name, PARAMS, propensity=E).fit(X, t, y, fold=fold)
        pred = learner.predict_uplift(X_new)
        tau = true_cate(X_new)
        assert pred.shape == (X_new.shape[0],)
        assert np.corrcoef(pred, tau)[0, 1] > 0.5
        # The estimated effects are on the right scale, not just in the right order.
        assert pred.mean() == pytest.approx(tau.mean(), abs=0.03)
        # Targeting by the prediction beats random targeting on fresh data.
        random_score = np.random.default_rng(5).random(y_new.size)
        qini = m.qini_coefficient(y_new, pred, t_new)
        assert qini > 0.03
        assert qini > m.qini_coefficient(y_new, random_score, t_new) + 0.03

    @pytest.mark.parametrize("name", ["T", "DR"])
    def test_continuous_outcome(self, name):
        X, t, y, fold = make_experiment(2, n=20_000, binary=False)
        learner = make_learner(name, PARAMS, propensity=E, binary=False).fit(X, t, y, fold=fold)
        assert np.corrcoef(learner.predict_uplift(X), true_cate(X))[0, 1] > 0.4

    def test_baseline_only_score_does_not_rank_the_effect(self, experiment):
        # "Likely to visit" (x2) is unrelated to "changed by treatment" (x0, x1) in this design.
        _, (X_new, t_new, y_new, _) = experiment
        assert abs(m.qini_coefficient(y_new, baseline(X_new), t_new)) < 0.03


class TestPseudoOutcomes:
    def test_transformed_outcome_values(self):
        y, t = np.array([1.0, 1.0, 0.0, 0.0]), np.array([1, 0, 1, 0])
        np.testing.assert_allclose(transformed_outcome(y, t, E), [1 / E, -1 / (1 - E), 0.0, 0.0])

    @pytest.mark.parametrize("share", [0.5, E])
    def test_transformed_outcome_is_unbiased_for_the_ate(self, share):
        # Average of mean(Z) over independent experiments against the known ATE, within 4 Monte
        # Carlo standard errors.
        means, ate = [], []
        for seed in range(40):
            X, t, y, _ = make_experiment(seed, n=20_000, share=share)
            means.append(transformed_outcome(y, t, share).mean())
            ate.append(true_cate(X).mean())
        se = np.std(means, ddof=1) / np.sqrt(len(means))
        assert abs(np.mean(means) - np.mean(ate)) < 4 * se

    def test_wrong_propensity_biases_the_transformed_outcome(self):
        # Guards the test above: it would also pass for a transform that ignored ``e``.
        X, t, y, _ = make_experiment(3, n=200_000)
        assert abs(transformed_outcome(y, t, 0.5).mean() - true_cate(X).mean()) > 0.1

    def test_doubly_robust_outcome_is_unbiased_even_with_wrong_outcome_models(self):
        means, ate = [], []
        for seed in range(40):
            X, t, y, _ = make_experiment(seed, n=20_000)
            wrong = Nuisance(mu0=np.full(len(y), 0.9, np.float32), mu1=np.full(len(y), 0.1, np.float32))
            means.append(doubly_robust_outcome(y, t, wrong, E).mean())
            ate.append(true_cate(X).mean())
        se = np.std(means, ddof=1) / np.sqrt(len(means))
        assert abs(np.mean(means) - np.mean(ate)) < 4 * se

    def test_good_outcome_models_shrink_the_variance(self):
        X, t, y, _ = make_experiment(4)
        oracle = Nuisance(
            mu0=baseline(X).astype(np.float32), mu1=(baseline(X) + true_cate(X)).astype(np.float32)
        )
        assert doubly_robust_outcome(y, t, oracle, E).var() < transformed_outcome(y, t, E).var()


class TestCrossFitting:
    def test_a_unit_never_informs_its_own_nuisance(self):
        # Flip every outcome in fold 0. Its own predictions must not move: they come from models
        # trained on folds 1 and 2 only. The other folds' predictions must move.
        X, t, y, fold = make_experiment(5, n=6000)
        flipped = np.where(fold == 0, 1 - y, y).astype(y.dtype)
        a = cross_fit_outcomes(X, t, y, fold, params=PARAMS)
        b = cross_fit_outcomes(X, t, flipped, fold, params=PARAMS)
        np.testing.assert_array_equal(a.mu0[fold == 0], b.mu0[fold == 0])
        np.testing.assert_array_equal(a.mu1[fold == 0], b.mu1[fold == 0])
        assert not np.allclose(a.mu1[fold != 0], b.mu1[fold != 0])

    def test_each_arm_model_only_sees_its_own_arm(self):
        # Changing treated outcomes must leave mu0 untouched everywhere, and vice versa.
        X, t, y, fold = make_experiment(6, n=6000)
        a = cross_fit_outcomes(X, t, y, fold, params=PARAMS)
        b = cross_fit_outcomes(X, t, np.where(t == 1, 1 - y, y).astype(y.dtype), fold, params=PARAMS)
        np.testing.assert_array_equal(a.mu0, b.mu0)
        assert not np.allclose(a.mu1, b.mu1)

    def test_precomputed_nuisance_gives_the_same_model(self):
        X, t, y, fold = make_experiment(7, n=6000)
        nuisance = cross_fit_outcomes(X, t, y, fold, params=PARAMS)
        direct = make_learner("DR", PARAMS, propensity=E).fit(X, t, y, fold=fold)
        shared = make_learner("DR", PARAMS, propensity=E).fit(X, t, y, nuisance=nuisance)
        np.testing.assert_array_equal(direct.predict_uplift(X), shared.predict_uplift(X))


class TestValidation:
    def test_errors(self):
        X, t, y, fold = make_experiment(8, n=2000)
        with pytest.raises(ValueError, match="unknown learner"):
            make_learner("Z", propensity=E)
        with pytest.raises(ValueError, match="propensity"):
            make_learner("TO", propensity=1.0)
        with pytest.raises(RuntimeError, match="must be fitted"):
            make_learner("T", propensity=E).predict_uplift(X)
        with pytest.raises(ValueError, match="needs `fold`"):
            make_learner("X", PARAMS, propensity=E).fit(X, t, y)
        with pytest.raises(ValueError, match="both arms"):
            make_learner("T", PARAMS, propensity=E).fit(X, np.ones_like(t), y)
        with pytest.raises(ValueError, match="at least two folds"):
            cross_fit_outcomes(X, t, y, np.zeros_like(fold), params=PARAMS)
        with pytest.raises(ValueError, match="same number of rows"):
            make_learner("T", PARAMS, propensity=E).fit(X, t[:-1], y)

    def test_importing_the_module_does_not_import_lightgbm(self):
        # LightGBM and torch must not share a process on macOS (two OpenMP runtimes).
        code = "import sys, liftcast.hte.learners, liftcast.hte.metrics; sys.exit('lightgbm' in sys.modules)"
        assert subprocess.run([sys.executable, "-c", code]).returncode == 0

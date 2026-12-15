"""Conjugate updates, empirical-Bayes priors and expected loss (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from liftcast.exp import bayes


class TestNormalNormal:
    def test_update_matches_precision_weighting(self):
        post = bayes.normal_normal_update(0.8, 0.2, 0.1, 0.3)
        precision = 1 / 0.2**2 + 1 / 0.3**2
        assert float(post.mean) == pytest.approx((0.8 / 0.2**2 + 0.1 / 0.3**2) / precision)
        assert float(post.sd) == pytest.approx(precision**-0.5)

    def test_shrinks_toward_prior_mean_and_more_when_noisier(self):
        precise = bayes.normal_normal_update(1.0, 0.1, 0.0, 0.3)
        noisy = bayes.normal_normal_update(1.0, 1.0, 0.0, 0.3)
        assert 0 < float(noisy.mean) < float(precise.mean) < 1.0

    def test_degenerate_prior_returns_prior_mean(self):
        post = bayes.normal_normal_update([0.5, -2.0], [0.2, 0.2], 0.1, 0.0)
        assert post.mean == pytest.approx([0.1, 0.1]) and post.sd == pytest.approx([0.0, 0.0])
        assert post.prob_positive() == pytest.approx([1.0, 1.0])

    def test_interval_and_probability(self):
        post = bayes.NormalPosterior(np.array([0.2]), np.array([0.1]))
        low, high = post.interval(0.90)
        assert low[0] == pytest.approx(stats.norm.ppf(0.05, 0.2, 0.1))
        assert high[0] == pytest.approx(stats.norm.ppf(0.95, 0.2, 0.1))
        assert post.prob_positive()[0] == pytest.approx(stats.norm.sf(0, 0.2, 0.1))
        with pytest.raises(ValueError, match="level"):
            post.interval(1.0)

    def test_fit_normal_prior_recovers_known_prior(self):
        rng = np.random.default_rng(0)
        theta = rng.normal(0.3, 0.5, 20_000)
        se = rng.uniform(0.2, 0.8, theta.size)
        mean, sd = bayes.fit_normal_prior(theta + rng.normal(size=theta.size) * se, se)
        assert mean == pytest.approx(0.3, abs=0.02)
        assert sd == pytest.approx(0.5, rel=0.05)

    def test_fit_normal_prior_returns_zero_sd_for_pure_noise(self):
        rng = np.random.default_rng(1)
        se = np.full(500, 0.3)
        y = rng.normal(size=500) * se * 0.8  # less spread than the noise alone would give
        assert bayes.fit_normal_prior(y, se)[1] == 0.0

    def test_rejects_non_positive_se(self):
        with pytest.raises(ValueError, match="se must be"):
            bayes.normal_normal_update(0.1, 0.0, 0.0, 1.0)


class TestBetaBinomial:
    def test_update_adds_counts(self):
        post = bayes.beta_binomial_update(30, 1000, 2.0, 98.0)
        assert float(post.a) == 32.0 and float(post.b) == 1068.0
        assert float(post.mean) == pytest.approx(32 / 1100)
        raw, prior_mean = 30 / 1000, 0.02
        assert prior_mean < float(post.mean) < raw

    def test_interval_matches_scipy(self):
        post = bayes.beta_binomial_update(np.array([5]), np.array([200]), 1.0, 1.0)
        low, high = post.interval(0.90)
        assert low[0] == pytest.approx(stats.beta.ppf(0.05, 6, 196))
        assert high[0] == pytest.approx(stats.beta.ppf(0.95, 6, 196))

    def test_fit_beta_prior_recovers_known_prior(self):
        rng = np.random.default_rng(2)
        p = rng.beta(3.0, 180.0, 6000)
        n = rng.integers(1000, 4000, p.size)
        a, b = bayes.fit_beta_prior(rng.binomial(n, p), n)
        assert a / (a + b) == pytest.approx(3 / 183, rel=0.03)
        assert a + b == pytest.approx(183, rel=0.12)

    def test_rejects_impossible_counts(self):
        with pytest.raises(ValueError, match="clicks"):
            bayes.beta_binomial_update(11, 10, 1.0, 1.0)
        with pytest.raises(ValueError, match="clicks"):
            bayes.fit_beta_prior([5, 3], [4, 10])


class TestExpectedLoss:
    def test_normal_closed_form_matches_monte_carlo(self):
        rng = np.random.default_rng(3)
        chosen = rng.normal(0.10, 0.08, 2_000_000)
        other = rng.normal(0.04, 0.05, 2_000_000)
        simulated = np.maximum(other - chosen, 0).mean()
        assert float(bayes.expected_loss_normal(0.10, 0.08, 0.04, 0.05)) == pytest.approx(simulated, rel=0.01)

    def test_normal_against_fixed_baseline_and_point_mass(self):
        rng = np.random.default_rng(4)
        simulated = np.maximum(-rng.normal(0.05, 0.1, 2_000_000), 0).mean()
        assert float(bayes.expected_loss_normal(0.05, 0.1)) == pytest.approx(simulated, rel=0.01)
        assert bayes.expected_loss_normal([0.3, -0.3], [0.0, 0.0]) == pytest.approx([0.0, 0.3])

    def test_normal_loss_falls_as_the_choice_gets_better_or_surer(self):
        assert bayes.expected_loss_normal(0.2, 0.1) < bayes.expected_loss_normal(0.1, 0.1)
        assert bayes.expected_loss_normal(0.1, 0.05) < bayes.expected_loss_normal(0.1, 0.1)

    def test_beta_closed_form_matches_monte_carlo(self):
        rng = np.random.default_rng(5)
        chosen = rng.beta(42.0, 2960.0, 2_000_000)
        other = rng.beta(36.0, 2966.0, 2_000_000)
        assert bayes.prob_beta_greater(42.0, 2960.0, 36.0, 2966.0) == pytest.approx(
            (chosen > other).mean(), abs=2e-3
        )
        simulated = np.maximum(other - chosen, 0).mean()
        assert bayes.expected_loss_beta(42.0, 2960.0, 36.0, 2966.0) == pytest.approx(simulated, rel=0.02)

    def test_beta_losses_of_the_two_choices_differ_by_the_mean_gap(self):
        # E[(o - c)+] - E[(c - o)+] = E[o] - E[c]
        forward = bayes.expected_loss_beta(12.0, 600.0, 15.0, 580.0)
        backward = bayes.expected_loss_beta(15.0, 580.0, 12.0, 600.0)
        assert forward - backward == pytest.approx(15 / 595 - 12 / 612, rel=1e-6)

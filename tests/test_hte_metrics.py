"""Uplift metrics: parity with scikit-uplift (gate G9) and bootstrap checks (synthetic data only)."""

from __future__ import annotations

import numpy as np
import pytest
from sklift.metrics import qini_auc_score, uplift_auc_score
from sklift.metrics import qini_curve as sk_qini_curve
from sklift.metrics import uplift_at_k as sk_uplift_at_k
from sklift.metrics import uplift_curve as sk_uplift_curve

from liftcast.hte import metrics as m

E = 0.85


def make_data(seed: int, n: int = 20_000, share: float = E, signal: float = 1.0):
    """Randomised binary-outcome experiment whose effect grows with ``x``; score = noisy ``x``."""
    rng = np.random.default_rng(seed)
    x = rng.random(n)
    t = (rng.random(n) < share).astype(np.int8)
    y = (rng.random(n) < 0.05 + 0.10 * x * t).astype(np.int8)
    score = signal * x + (1 - signal) * rng.random(n)
    bucket = rng.integers(0, 60, n)
    return y, score, t, bucket


SCORES = {
    "continuous": lambda rng, score: score,
    "heavily_tied": lambda rng, score: np.round(score, 1),
    "three_levels": lambda rng, score: np.digitize(score, [0.3, 0.6]).astype(float),
    "anti_ranked": lambda rng, score: -score,
    "noise": lambda rng, score: rng.random(score.size),
}


class TestParityWithScikitUplift:
    """Gate G9 on synthetic data: equal to sklift to 1e-6 relative, including tied scores."""

    @pytest.mark.parametrize("kind", SCORES)
    @pytest.mark.parametrize("share", [0.5, E])
    def test_qini_and_auuc(self, kind, share):
        y, score, t, _ = make_data(1, share=share)
        s = SCORES[kind](np.random.default_rng(7), score)
        assert m.qini_coefficient(y, s, t) == pytest.approx(qini_auc_score(y, s, t), rel=1e-6)
        assert m.auuc(y, s, t) == pytest.approx(uplift_auc_score(y, s, t), rel=1e-6)

    def test_auuc_when_control_responders_outnumber_treated_non_responders(self):
        # Flips the order of the last two groups in the perfect uplift ordering.
        rng = np.random.default_rng(3)
        t = (rng.random(5000) < 0.2).astype(int)
        y = (rng.random(5000) < 0.9).astype(int)
        s = rng.random(5000)
        assert ((y == 1) & (t == 0)).sum() > ((y == 0) & (t == 1)).sum()
        assert m.auuc(y, s, t) == pytest.approx(uplift_auc_score(y, s, t), rel=1e-6)

    @pytest.mark.parametrize("kind", ["continuous", "heavily_tied"])
    def test_curves(self, kind):
        y, score, t, _ = make_data(2)
        s = SCORES[kind](np.random.default_rng(7), score)
        for ours, theirs in ((m.qini_curve, sk_qini_curve), (m.uplift_curve, sk_uplift_curve)):
            x, v = ours(y, s, t)
            x_ref, v_ref = theirs(y, s, t)
            np.testing.assert_array_equal(x, x_ref)
            np.testing.assert_allclose(v, v_ref, rtol=1e-10, atol=1e-10)

    @pytest.mark.parametrize("k", m.TOP_FRACTIONS)
    def test_uplift_at_k(self, k):
        y, score, t, _ = make_data(4)
        ref = sk_uplift_at_k(y, score, t, strategy="overall", k=k)
        assert m.uplift_at_k(y, score, t, k) == pytest.approx(ref, rel=1e-10)


class TestMeaning:
    def test_informative_score_beats_noise_and_its_reverse(self):
        y, score, t, _ = make_data(5, n=100_000)
        noise = np.random.default_rng(0).random(score.size)
        assert m.qini_coefficient(y, score, t) > 0.02
        assert m.qini_coefficient(y, -score, t) < -0.02
        assert abs(m.qini_coefficient(y, noise, t)) < 0.02
        assert m.uplift_at_k(y, score, t, 0.1) > m.uplift_at_k(y, -score, t, 0.1)

    def test_policy_value_is_unbiased_for_known_truth(self):
        # True values: treat-none 0.05, treat-all 0.10, top 20% by x: 0.05 + 0.2 * 0.10 * 0.9.
        values = [m.policy_value(*make_data(s, n=50_000)[:3], propensity=E) for s in range(30)]
        mean = {f: np.mean([getattr(v, f) for v in values]) for f in ("top_k", "treat_all", "treat_none")}
        assert mean["treat_none"] == pytest.approx(0.05, abs=0.002)
        assert mean["treat_all"] == pytest.approx(0.10, abs=0.002)
        assert mean["top_k"] == pytest.approx(0.068, abs=0.002)
        share = np.mean([v.captured_share for v in values])
        assert share == pytest.approx(0.36, abs=0.03)

    def test_policy_endpoints_bracket_the_top_k_policy(self):
        y, score, t, _ = make_data(6, n=100_000)
        v = m.policy_value(y, score, t, propensity=E)
        assert v.treat_none < v.top_k < v.treat_all
        assert 0.2 < v.captured_share < 1.0  # better than the 20% a random fifth would capture

    def test_validation(self):
        y, score, t, bucket = make_data(7, n=500)
        with pytest.raises(ValueError, match="same length"):
            m.qini_coefficient(y[:-1], score, t)
        with pytest.raises(ValueError, match="0 .control. / 1"):
            m.qini_coefficient(y, score, t + 1)
        with pytest.raises(ValueError, match="both arms"):
            m.qini_coefficient(y, score, np.ones_like(t))
        with pytest.raises(ValueError, match="NaN"):
            m.qini_coefficient(y, np.where(score > 0.5, np.nan, score), t)
        with pytest.raises(ValueError, match="0/1 outcome"):
            m.auuc(y * 2.5, score, t)
        with pytest.raises(ValueError, match="propensity"):
            m.policy_value(y, score, t, propensity=1.0)
        with pytest.raises(ValueError, match="fraction"):
            m.uplift_at_k(y, score, t, 1.5)
        with pytest.raises(ValueError, match="one label per row"):
            m.bucket_grid_stats(y, score, t, bucket[:-1])


class TestBucketBootstrap:
    def test_grid_equals_exact_metrics_of_the_binned_score(self):
        y, score, t, bucket = make_data(8)
        binned = np.round(score, 1)  # 11 levels: the grid cannot be coarser than the score
        stats = m.bucket_grid_stats(y, binned, t, bucket, n_bins=200)
        grid = m.grid_metrics(stats, propensity=E)
        assert grid["qini"] == pytest.approx(m.qini_coefficient(y, binned, t), rel=1e-9)
        assert grid["auuc"] == pytest.approx(m.auuc(y, binned, t), rel=1e-9)

    def test_fine_grid_is_close_to_row_resolution(self):
        y, score, t, bucket = make_data(9, n=200_000)
        stats = m.bucket_grid_stats(y, score, t, bucket, n_bins=1000)
        grid, exact = m.grid_metrics(stats, propensity=E), m.point_metrics(y, score, t, propensity=E)
        assert stats.counts.shape == (60, 1000, 4)
        assert stats.counts[..., [0, 2]].sum() == y.size
        for name, value in exact.items():
            assert grid[name] == pytest.approx(value, rel=0.02, abs=1e-4), name
        assert grid["qini_curve"].shape == m.CURVE_FRACTIONS.shape

    def test_interval_covers_the_population_value(self):
        # The population Qini of this design is the average over many independent samples.
        truth = np.mean([m.qini_coefficient(*make_data(100 + s)[:3]) for s in range(40)])
        covered = 0
        for s in range(40):
            y, score, t, bucket = make_data(200 + s)
            stats = m.bucket_grid_stats(y, score, t, bucket, n_bins=200)
            reps = m.bootstrap_replicates(stats, propensity=E, n_boot=300, seed=s)["qini"]
            low, high = m.percentile_interval(reps)
            covered += low <= truth <= high
        assert covered >= 33  # nominal 95%; 33/40 allows for binomial noise at 40 trials

    def test_replicates_are_reproducible_and_shaped(self):
        y, score, t, bucket = make_data(10)
        stats = m.bucket_grid_stats(y, score, t, bucket, n_bins=100)
        a = m.bootstrap_replicates(stats, propensity=E, n_boot=50, seed=3)
        b = m.bootstrap_replicates(stats, propensity=E, n_boot=50, seed=3)
        assert a["qini"].shape == (50,) and a["qini_curve"].shape == (50, m.CURVE_FRACTIONS.size)
        np.testing.assert_array_equal(a["auuc"], b["auuc"])
        weights = m.bootstrap_weights(60, 50, seed=3)
        assert (weights.sum(axis=1) == 60).all()

    def test_paired_difference_is_tighter_than_unpaired(self):
        y, score, t, bucket = make_data(11, n=60_000)
        rng = np.random.default_rng(0)
        other = score + 0.05 * rng.normal(size=score.size)  # nearly the same ranking
        a = m.bucket_grid_stats(y, score, t, bucket, n_bins=200)
        b = m.bucket_grid_stats(y, other, t, bucket, n_bins=200)
        diff = m.paired_difference(a, b, propensity=E, n_boot=400, seed=1)["qini"]
        ra = m.bootstrap_replicates(a, propensity=E, n_boot=400, seed=1)["qini"]
        rb = m.bootstrap_replicates(b, propensity=E, n_boot=400, seed=2)["qini"]
        assert diff.std() < 0.5 * np.hypot(ra.std(), rb.std())
        same = m.paired_difference(a, a, propensity=E, n_boot=20, seed=1)
        assert all(np.all(v == 0) for v in same.values())

    def test_paired_difference_needs_the_same_buckets(self):
        y, score, t, bucket = make_data(12, n=5000)
        a = m.bucket_grid_stats(y, score, t, bucket, n_bins=20)
        b = m.bucket_grid_stats(y, score, t, bucket + 1, n_bins=20)
        with pytest.raises(ValueError, match="same buckets"):
            m.paired_difference(a, b, propensity=E)

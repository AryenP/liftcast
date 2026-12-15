"""Gate G12 on synthetic data: every backend returns the same p-values for the same assignments."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from liftcast.sim import engine_bench as eb


@pytest.fixture(scope="module")
def population():
    rng = np.random.default_rng(0)
    n = 20_000
    visit = (rng.random(n) < 0.05).astype(np.float64)
    conv = visit * (rng.random(n) < 0.1)
    return visit, conv, eb.draw_masks(n, 8, seed=1)


@pytest.mark.parametrize("backend", ["pandas", "polars", "duckdb", "numba", "gemm"])
def test_float64_backends_agree_with_numpy(population, backend):
    visit, conv, masks = population
    np.testing.assert_allclose(
        eb.BACKENDS[backend](visit, conv, masks), eb.run_numpy(visit, conv, masks), rtol=1e-9
    )


@pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="MLX is Apple-Silicon only")
def test_mlx_agrees_to_float32_precision(population):
    visit, conv, masks = population
    np.testing.assert_allclose(eb.run_mlx(visit, conv, masks), eb.run_numpy(visit, conv, masks), rtol=1e-4)


def test_bucketed_path_is_calibrated():
    rng = np.random.default_rng(2)
    n = 400_000
    visit = (rng.random(n) < 0.05).astype(np.float64)
    conv = visit * (rng.random(n) < 0.1)
    per_bucket = eb.bucket_sums(visit, conv, rng.integers(0, 1000, n))
    assert per_bucket[:, 0].sum() == n
    p = eb.run_bucketed(per_bucket, 20_000, seed=3)
    fpr = (p < 0.05).mean(axis=0)
    assert np.all((fpr > 0.044) & (fpr < 0.056))

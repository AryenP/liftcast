"""A/A throughput across backends, and the bucketed fast path.

The task is fixed: given a population of users with two binary outcomes (visit, conversion),
draw a 50/50 assignment and return the Welch p-value for each outcome. Backends differ only in
how they turn an assignment into per-arm sums:

``pandas``    a groupby per simulated experiment (the obvious first implementation)
``numpy``     boolean-mask sums per experiment
``polars``    a filtered aggregation per experiment
``duckdb``    a SQL aggregation per experiment over an Arrow table
``numba``     one parallel pass over users per experiment
``gemm``      a batch of assignments as a matrix, all sums from one BLAS matrix product
``mlx``       the same product on the Apple GPU (float32)
``bucketed``  re-randomise 1,000 hash buckets instead of users: every experiment is one row of
              a (sims x 1,000) @ (1,000 x k) product, with bucket-level (delta-method) variance

Gate G12 checks that, given identical assignments, every user-level backend returns the same
p-values (1e-9 for float64 backends, 1e-4 for float32/MLX).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from liftcast.exp import batch

Array = NDArray[np.float64]
Mask = NDArray[np.bool_]


def p_from_sums(n_t: Array, v_t: Array, c_t: Array, n: float, v: float, c: float) -> Array:
    """Welch p-values for visit and conversion from treated-arm sums and population totals."""
    out = []
    for s_t, s in ((v_t, v), (c_t, c)):
        s_c = s - s_t
        eff, se = batch.welch_batch(n - n_t, s_c, s_c, n_t, s_t, s_t)  # binary: sum(y^2) == sum(y)
        out.append(batch.two_sided_p(eff, se))
    return np.column_stack(out)


def run_pandas(visit: Array, conv: Array, masks: Mask) -> Array:
    """One ``groupby`` per experiment."""
    import pandas as pd

    frame = pd.DataFrame({"visit": visit, "conversion": conv})
    sums = np.empty((masks.shape[0], 3))
    for i, mask in enumerate(masks):
        frame["arm"] = mask
        g = frame.groupby("arm").agg(n=("visit", "size"), v=("visit", "sum"), c=("conversion", "sum"))
        sums[i] = g.loc[True, ["n", "v", "c"]].to_numpy()
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def run_numpy(visit: Array, conv: Array, masks: Mask) -> Array:
    """Boolean-mask sums per experiment."""
    sums = np.array([(mask.sum(), visit[mask].sum(), conv[mask].sum()) for mask in masks], dtype=np.float64)
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def run_polars(visit: Array, conv: Array, masks: Mask) -> Array:
    """A filtered aggregation per experiment."""
    import polars as pl

    frame = pl.DataFrame({"visit": visit, "conversion": conv})
    sums = np.empty((masks.shape[0], 3))
    for i, mask in enumerate(masks):
        row = frame.filter(pl.Series(mask)).select(
            pl.len(), pl.col("visit").sum(), pl.col("conversion").sum()
        )
        sums[i] = row.row(0)
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def run_duckdb(visit: Array, conv: Array, masks: Mask) -> Array:
    """A SQL aggregation per experiment over Arrow data."""
    import duckdb
    import pyarrow as pa

    con = duckdb.connect()
    sums = np.empty((masks.shape[0], 3))
    for i, mask in enumerate(masks):
        users = pa.table({"visit": visit, "conversion": conv, "arm": mask})  # noqa: F841 (read by DuckDB)
        sums[i] = con.execute("SELECT count(*), sum(visit), sum(conversion) FROM users WHERE arm").fetchone()
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def _numba_kernel() -> Callable[[Array, Array, Mask], Array]:
    import numba

    @numba.njit(parallel=True, cache=True)
    def kernel(visit: Array, conv: Array, masks: Mask) -> Array:
        sims, n = masks.shape
        out = np.zeros((sims, 3))
        for i in numba.prange(sims):
            cnt = v = c = 0.0
            for j in range(n):
                if masks[i, j]:
                    cnt += 1.0
                    v += visit[j]
                    c += conv[j]
            out[i, 0], out[i, 1], out[i, 2] = cnt, v, c
        return out

    return kernel


def run_numba(visit: Array, conv: Array, masks: Mask) -> Array:
    """One compiled pass per experiment, experiments in parallel."""
    sums = _numba_kernel()(visit, conv, masks)
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def run_gemm(visit: Array, conv: Array, masks: Mask) -> Array:
    """All experiments' sums from one matrix product (float32 storage, exact for 0/1 data)."""
    cols = np.column_stack([np.ones_like(visit), visit, conv]).astype(np.float32)
    sums = (masks.astype(np.float32) @ cols).astype(np.float64)
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


def run_mlx(visit: Array, conv: Array, masks: Mask) -> Array:
    """The same matrix product on the Apple GPU through MLX (float32)."""
    import mlx.core as mx

    cols = mx.array(np.column_stack([np.ones_like(visit), visit, conv]).astype(np.float32))
    sums = np.array(mx.matmul(mx.array(masks.astype(np.float32)), cols)).astype(np.float64)
    return p_from_sums(sums[:, 0], sums[:, 1], sums[:, 2], visit.size, visit.sum(), conv.sum())


BACKENDS: dict[str, Callable[[Array, Array, Mask], Array]] = {
    "pandas": run_pandas, "numpy": run_numpy, "polars": run_polars, "duckdb": run_duckdb,
    "numba": run_numba, "gemm": run_gemm, "mlx": run_mlx,
}  # fmt: skip


def draw_masks(n: int, sims: int, seed: int) -> Mask:
    """``sims`` independent 50/50 Bernoulli assignments over ``n`` users."""
    rng = np.random.default_rng(seed)
    return rng.random((sims, n), dtype=np.float32) < 0.5


def bucket_sums(visit: Array, conv: Array, bucket: NDArray[np.integer], n_buckets: int = 1000) -> Array:
    """Per-bucket ``[users, visits, conversions]``; computed once per population."""
    out = np.zeros((n_buckets, 3))
    np.add.at(out[:, 0], bucket, 1.0)
    np.add.at(out[:, 1], bucket, visit)
    np.add.at(out[:, 2], bucket, conv)
    return out


def run_bucketed(per_bucket: Array, sims: int, seed: int, backend: str = "numpy") -> Array:
    """Re-randomise buckets; p-values use the delta method with buckets as the units.

    Each arm's metric is ``sum(outcome) / sum(users)`` over its buckets, a ratio of two bucket
    totals, so its variance must come from bucket-to-bucket variation. This trades effective
    sample size (1,000 units instead of millions) for a matrix product that is thousands of
    times smaller.
    """
    rng = np.random.default_rng(seed)
    assign = (rng.random((sims, per_bucket.shape[0]), dtype=np.float32) < 0.5).astype(np.float64)
    users, visits, convs = per_bucket.T
    stat_cols = np.column_stack([np.ones_like(users), users, visits, convs, users**2, visits**2, convs**2,
                                 users * visits, users * convs])  # fmt: skip
    if backend == "mlx":
        import mlx.core as mx

        t = np.array(mx.matmul(mx.array(assign.astype(np.float32)), mx.array(stat_cols.astype(np.float32))))
        t = t.astype(np.float64)
    else:
        t = assign @ stat_cols
    c = stat_cols.sum(0) - t
    out = []
    for num, num2, nd in ((2, 5, 7), (3, 6, 8)):
        eff, se = batch.delta_batch(c[:, 0], c[:, num], c[:, 1], c[:, num2], c[:, 4], c[:, nd],
                                    t[:, 0], t[:, num], t[:, 1], t[:, num2], t[:, 4], t[:, nd])  # fmt: skip
        out.append(batch.two_sided_p(eff, se))
    return np.column_stack(out)


def _population() -> tuple[Array, Array]:
    """Visit and conversion for the 11.9M treated Criteo users (a genuine A/A population)."""
    from liftcast.sim import columns as col

    cols = np.load(col.population_path("treated"), mmap_mode="r")
    return np.ascontiguousarray(cols[:, col.V]), np.ascontiguousarray(cols[:, col.C])


def main() -> None:
    """Time one backend in this process and print a JSON line (called once per fresh process)."""
    import argparse
    import json
    import time

    from liftcast.report.record import peak_rss_mb

    parser = argparse.ArgumentParser(description="Time one A/A backend on the treated Criteo population.")
    parser.add_argument(
        "--backend", required=True, choices=[*BACKENDS, "bucketed", "bucketed-mlx", "draw-masks"]
    )
    parser.add_argument("--sims", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    visit, conv = _population()
    if args.backend.startswith("bucketed"):
        import polars as pl

        from liftcast.data import criteo

        bucket = (
            criteo.scan().filter(pl.col("treatment") == 1).select("bucket").collect()["bucket"].to_numpy()
        )
        per_bucket = bucket_sums(visit, conv, bucket)
        kind = "mlx" if args.backend.endswith("mlx") else "numpy"
        run_bucketed(per_bucket, 100, args.seed, kind)  # warm-up
        start = time.perf_counter_ns()
        p = run_bucketed(per_bucket, args.sims, args.seed, kind)
        wall = (time.perf_counter_ns() - start) / 1e9
        fpr = (p < 0.05).mean(axis=0).tolist()
    elif args.backend == "draw-masks":
        start = time.perf_counter_ns()
        draw_masks(visit.size, args.sims, args.seed)
        wall = (time.perf_counter_ns() - start) / 1e9
        fpr = None
    else:
        fn = BACKENDS[args.backend]
        fn(visit[:100_000], conv[:100_000], draw_masks(100_000, 2, 99))  # warm-up (JIT, imports)
        masks = draw_masks(visit.size, args.sims, args.seed)
        start = time.perf_counter_ns()
        p = fn(visit, conv, masks)
        wall = (time.perf_counter_ns() - start) / 1e9
        fpr = None
    print(json.dumps({"backend": args.backend, "sims": args.sims, "n": int(visit.size), "wall_s": wall,
                      "sims_per_s": args.sims / wall, "peak_rss_mb": peak_rss_mb(), "fpr": fpr}))  # fmt: skip


if __name__ == "__main__":
    main()

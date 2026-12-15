"""A/A calibration on real users.

Within one arm of the Criteo experiment every user received the same treatment, so any split
of those users into fake "treatment" and "control" groups has a true effect of exactly zero.
Running the engine on thousands of such splits measures its real false-positive rate on real,
skewed, rare-event data instead of assuming it.

Full-population cells draw a batch of Bernoulli assignment vectors and obtain every arm's
sufficient statistics from a single matrix product. Subsample cells draw ``n`` users (with
replacement, i.e. from the empirical population) afresh for every run.
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from liftcast.data.paths import DATA_ROOT
from liftcast.report.record import peak_rss_mb, record
from liftcast.sim import columns as col
from liftcast.sim.estimators import GRID, p_values

Array = NDArray[np.float64]
ALPHA = 0.05


@dataclass(frozen=True)
class Cell:
    """One simulation cell: population, split and (optional) subsample size."""

    population: str
    treat_share: float
    n: int | None  # None means the full population

    @property
    def name(self) -> str:
        """Stable identifier used in file names and the results table."""
        size = "full" if self.n is None else str(self.n)
        return (
            f"{self.population}_{round(self.treat_share * 100)}-{round((1 - self.treat_share) * 100)}_{size}"
        )


def band(rate: float, runs: int, z: float = 2.576) -> tuple[float, float]:
    """99% binomial Monte Carlo band around a nominal rate for ``runs`` simulations."""
    half = z * np.sqrt(rate * (1 - rate) / runs)
    return rate - half, rate + half


def _chunk(args: tuple[Cell, int, int, int]) -> dict[tuple[str, str], Array]:
    """Run seeds ``[seed_start, seed_end)`` of one cell in a worker process."""
    cell, seed_start, seed_end, batch_size = args
    cols = np.load(col.population_path(cell.population), mmap_mode="r")
    n_pop = cols.shape[0]
    out: dict[tuple[str, str], list[Array]] = {key: [] for key in GRID}
    if cell.n is None:
        data = np.ascontiguousarray(cols)
        total = data.sum(0)
        for start in range(seed_start, seed_end, batch_size):
            seeds = range(start, min(start + batch_size, seed_end))
            assign = np.empty((len(seeds), n_pop), dtype=np.float64)
            for i, seed in enumerate(seeds):
                rng = np.random.default_rng(seed)
                assign[i] = rng.random(n_pop, dtype=np.float32) < cell.treat_share
            for key, p in p_values(assign @ data, total, cell.treat_share).items():
                out[key].append(p)
    else:
        treat = np.empty((seed_end - seed_start, col.N_COLS))
        total = np.empty_like(treat)
        for i, seed in enumerate(range(seed_start, seed_end)):
            rng = np.random.default_rng(seed)
            sample = cols[np.sort(rng.integers(0, n_pop, cell.n))]
            mask = rng.random(cell.n, dtype=np.float32) < cell.treat_share
            treat[i], total[i] = sample[mask].sum(0), sample.sum(0)
        for key, p in p_values(treat, total, cell.treat_share).items():
            out[key].append(p)
    return {key: np.concatenate(parts) for key, parts in out.items()}


def run_cell(
    cell: Cell, runs: int, workers: int, batch_size: int = 16, seed_start: int = 0
) -> dict[tuple[str, str], Array]:
    """Simulate ``runs`` A/A experiments for one cell; seeds are ``seed_start .. seed_start + runs - 1``."""
    edges = seed_start + np.linspace(0, runs, workers + 1).astype(int)
    jobs = [(cell, int(a), int(b), batch_size) for a, b in zip(edges[:-1], edges[1:], strict=True) if b > a]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_chunk, jobs))
    return {key: np.concatenate([part[key] for part in parts]) for key in GRID}


def summarise(
    cell: Cell, pvals: dict[tuple[str, str], Array], runs: int, wall: float, seed_start: int = 0
) -> list[dict[str, object]]:
    """Turn p-value arrays into result rows: FPR with CI, KS uniformity p, degenerate share."""
    rows: list[dict[str, object]] = []
    n_pop = np.load(col.population_path(cell.population), mmap_mode="r").shape[0]
    for (estimator, metric), p in pvals.items():
        valid = p[np.isfinite(p)]
        rejections = int((valid < ALPHA).sum())
        fpr = rejections / runs  # degenerate runs (no events in an arm) count as non-rejections
        lo, hi = stats.binomtest(rejections, runs).proportion_ci(0.95)
        ks_p = float(stats.kstest(valid, "uniform").pvalue) if valid.size else float("nan")
        common = {
            "phase": "P1", "dataset": "criteo", "subset": cell.name,
            "n": n_pop if cell.n is None else cell.n, "estimator_or_model": estimator,
            "sims": runs, "seed_start": seed_start, "seed_end": seed_start + runs - 1, "backend": "numpy-gemm",
            "wall_s": wall, "peak_rss_mb": peak_rss_mb(),
        }  # fmt: skip
        rows.append({**common, "metric": f"aa_fpr:{metric}", "value": fpr, "ci_low": lo, "ci_high": hi,
                     "notes": f"degenerate_runs={runs - valid.size}"})  # fmt: skip
        rows.append({**common, "metric": f"aa_ks_p:{metric}", "value": ks_p,
                     "notes": "KS test of p-value uniformity (raw p; Holm applied in the report)"})  # fmt: skip
    return rows


def default_cells() -> list[Cell]:
    """The cells of Table 1."""
    cells = [Cell(pop, share, None) for pop in ("control", "treated") for share in (0.5, 0.85)]
    cells += [Cell("control", 0.5, n) for n in (1_000, 10_000, 100_000, 1_000_000)]
    cells += [Cell("control", 0.85, n) for n in (1_000, 10_000, 100_000, 1_000_000)]
    return cells


def main() -> None:
    """Run the requested cells and write rows plus cached p-values."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="cell names to run (default: all)")
    parser.add_argument(
        "--seed-start", type=int, default=0, help="first seed; use a disjoint range to confirm"
    )
    args = parser.parse_args()
    cache = DATA_ROOT / "cache" / "aa_pvalues"
    cache.mkdir(parents=True, exist_ok=True)
    for cell in default_cells():
        if args.only and cell.name not in args.only:
            continue
        out = cache / f"{cell.name}_{args.runs}_seed{args.seed_start}.npz"
        start = time.perf_counter()
        if out.exists():
            loaded = np.load(out)
            pvals = {key: loaded[f"{key[0]}|{key[1]}"] for key in GRID}
            wall = float(loaded["wall_s"])
        else:
            pvals = run_cell(cell, args.runs, args.workers, seed_start=args.seed_start)
            wall = time.perf_counter() - start
            np.savez_compressed(out, wall_s=wall, **{f"{k[0]}|{k[1]}": v for k, v in pvals.items()})
        rows = summarise(cell, pvals, args.runs, wall, args.seed_start)
        record(f"p1_aa_{cell.name}_{args.runs}", rows)
        fprs = {f"{r['estimator_or_model']}:{str(r['metric'])[7:]}": round(float(r["value"]), 4)  # type: ignore[arg-type]
                for r in rows if str(r["metric"]).startswith("aa_fpr")}  # fmt: skip
        print(cell.name, f"{wall:.0f}s", fprs, flush=True)


if __name__ == "__main__":
    main()

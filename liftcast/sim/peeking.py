"""Peeking simulations on real users: false-positive rate, power and expected sample size.

An experiment that is inspected while it runs is a sequence of tests on growing prefixes of the
same data. These simulations replay that process on the Criteo control population (every user
received the same treatment, so any random split has a true effect of exactly zero):

* **A/A** (:func:`simulate_aa`): all control users arrive in a fresh random order and are assigned
  50/50 at random; the cumulative difference in visit rate is recorded at every look.
* **Power** (:func:`simulate_power`): ``n`` users are drawn from the control population, assigned
  50/50, and a known effect is injected into the treated arm.

Simulation and inference are separated. A simulation stores only the cumulative per-arm
sufficient statistics at a fixed set of look boundaries (the union of a 100-look and a 28-look
equally spaced schedule, which also contains the 1-, 2-, 5- and 10-look schedules); every
sequential method is then a vectorised function of those arrays (:func:`decide`), so adding or
changing a method never requires re-simulating.

Injected effect. A treated user's outcome is ``visit OR Bernoulli(q)`` with
``q = effect / (1 - control_rate)``: ``P(y = 1) = p + (1 - p) q = p + effect``, so the treated mean
rises by exactly ``effect`` while the outcome stays binary and keeps the real users' covariates.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats

from liftcast.data import criteo
from liftcast.data.paths import DATA_ROOT
from liftcast.exp import sequential as seq
from liftcast.exp.batch import cuped_batch, welch_batch
from liftcast.sim import columns as col

Array = NDArray[np.float64]
CACHE = DATA_ROOT / "cache" / "p4"
GRIDS = (100, 28)
GST_LOOKS = 5
TREAT_SHARE = 0.5
# Seeds of the power simulation live on their own stream so they are independent of the A/A runs.
POWER_STREAM = 1


def look_edges(n: int, looks: int) -> NDArray[np.int64]:
    """Cumulative user counts at ``looks`` equally spaced looks: ``round(k n / looks)``."""
    if looks < 1 or looks > n:
        raise ValueError(f"looks must be between 1 and n={n}, got {looks}")
    return np.rint(np.arange(1, looks + 1) * (n / looks)).astype(np.int64)


def union_edges(n: int) -> NDArray[np.int64]:
    """Sorted union of the look boundaries of every schedule in :data:`GRIDS`."""
    return np.unique(np.concatenate([look_edges(n, k) for k in GRIDS]))


def control_population() -> tuple[Path, Path, str]:
    """Cache the control users' visit flag and CUPED covariate; return their paths and the source.

    The visit flag is stored as ``uint8`` and the covariate (``columns.SINGLE_FEATURE["visit"]``)
    as ``float64``, both in the dataset's row order. They are taken from the cached column matrix
    of :mod:`liftcast.sim.columns` when it exists and otherwise read from the Criteo Parquet file
    filtered to ``treatment == 0``; the two sources hold the same values.
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    visit_path, x_path, source_path = (
        CACHE / "control_visit.npy",
        CACHE / "control_x.npy",
        CACHE / "source.txt",
    )
    if not (visit_path.exists() and x_path.exists() and source_path.exists()):
        matrix = Path(col.population_path("control"))
        if matrix.exists():
            cols = np.load(matrix, mmap_mode="r")
            visit, x, source = (
                cols[:, col.V].astype(np.uint8),
                np.array(cols[:, col.XV]),
                "aa_cols_control.npy",
            )
        else:
            feature = col.SINGLE_FEATURE["visit"]
            frame = criteo.load(["visit", "treatment", feature]).filter(pl.col("treatment") == 0)
            visit = frame["visit"].to_numpy().astype(np.uint8)
            x = frame[feature].to_numpy().astype(np.float64)
            source = "criteo.parquet (treatment == 0)"
        np.save(visit_path, visit)
        np.save(x_path, x)
        source_path.write_text(source)
    return visit_path, x_path, source_path.read_text()


@dataclass(frozen=True)
class Cumulative:
    """Cumulative per-arm statistics of many simulated experiments at the union look boundaries.

    Arrays are ``(runs, len(edges))``. ``x`` moments are those of the pre-experiment covariate and
    are ``None`` for the A/A simulation, which only needs the binary outcome.
    """

    n: int
    edges: NDArray[np.int64]
    control_rate: float
    n_t: Array
    sy_t: Array
    sy_c: Array
    sx_t: Array | None = None
    sxx_t: Array | None = None
    sxy_t: Array | None = None
    sx_c: Array | None = None
    sxx_c: Array | None = None
    sxy_c: Array | None = None

    @property
    def runs(self) -> int:
        """Number of simulated experiments."""
        return int(self.n_t.shape[0])

    def columns(self, looks: int) -> NDArray[np.int64]:
        """Positions in ``edges`` of an equally spaced ``looks``-look schedule."""
        wanted = look_edges(self.n, looks)
        pos = np.searchsorted(self.edges, wanted)
        if np.any(pos >= self.edges.size) or np.any(self.edges[pos] != wanted):
            raise ValueError(f"a {looks}-look schedule is not contained in the stored look boundaries")
        return pos

    def welch(self, cols: NDArray[np.int64]) -> tuple[Array, Array]:
        """Difference in means and its Welch variance at the given look columns."""
        n_t, sy_t, sy_c = self.n_t[:, cols], self.sy_t[:, cols], self.sy_c[:, cols]
        n_c = self.edges[cols] - n_t
        with np.errstate(divide="ignore", invalid="ignore"):
            effect, se = welch_batch(n_c, sy_c, sy_c, n_t, sy_t, sy_t)  # binary outcome: y^2 = y
        return effect, se**2

    def cuped(self, cols: NDArray[np.int64]) -> tuple[Array, Array]:
        """CUPED-adjusted difference in means and its variance at the given look columns.

        The adjustment coefficient is re-estimated from the pooled within-arm moments at every
        look, exactly as :func:`liftcast.exp.batch.cuped_batch` does for a fixed-horizon analysis.
        """
        if self.sx_t is None:
            raise ValueError("this simulation did not record covariate moments")
        pick = [a[:, cols] for a in (self.n_t, self.sy_t, self.sy_c, self.sx_t, self.sxx_t, self.sxy_t,
                                     self.sx_c, self.sxx_c, self.sxy_c)]  # fmt: skip
        n_t, sy_t, sy_c, sx_t, sxx_t, sxy_t, sx_c, sxx_c, sxy_c = pick
        n_c = self.edges[cols] - n_t
        with np.errstate(divide="ignore", invalid="ignore"):
            effect, se, _ = cuped_batch(
                n_c, sy_c, sy_c, sx_c, sxx_c, sxy_c, n_t, sy_t, sy_t, sx_t, sxx_t, sxy_t
            )
        return effect, se**2


def _aa_chunk(args: tuple[str, int, int]) -> tuple[Array, Array, Array]:
    """A/A runs for seeds ``[seed_start, seed_end)``: cumulative ``n_t``, ``sy_t``, ``sy_all``."""
    visit_path, seed_start, seed_end = args
    visit = np.load(visit_path)
    n = visit.size
    edges = union_edges(n)
    starts = np.concatenate(([0], edges[:-1]))
    out = np.empty((3, seed_end - seed_start, edges.size), dtype=np.float64)
    for i, seed in enumerate(range(seed_start, seed_end)):
        rng = np.random.default_rng(seed)
        arrived = rng.permutation(visit)  # outcomes in arrival order
        treated = (rng.random(n, dtype=np.float32) < TREAT_SHARE).view(np.uint8)
        for j, values in enumerate((treated, arrived & treated, arrived)):
            out[j, i] = np.cumsum(np.add.reduceat(values, starts, dtype=np.int64))
    return out[0], out[1], out[2]


def _split(runs: int, workers: int) -> list[tuple[int, int]]:
    cuts = np.linspace(0, runs, workers * 8 + 1).astype(int)
    return [(int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if b > a]


def simulate_aa(runs: int, workers: int = 4) -> Cumulative:
    """Simulate ``runs`` A/A experiments on the whole control population (seeds ``0 .. runs-1``).

    Run ``s`` uses ``numpy.random.default_rng(s)`` to draw first the arrival order (a permutation
    of all users) and then each arriving user's arm.
    """
    visit_path, _, _ = control_population()
    visit = np.load(visit_path, mmap_mode="r")
    jobs = [(str(visit_path), a, b) for a, b in _split(runs, workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_aa_chunk, jobs))
    n_t, sy_t, sy_all = (np.concatenate([p[j] for p in parts]) for j in range(3))
    return Cumulative(visit.size, union_edges(visit.size), float(visit.mean()), n_t, sy_t, sy_all - sy_t)


def _power_chunk(args: tuple[str, str, int, tuple[float, ...], int, int]) -> Array:
    """Power runs for seeds ``[seed_start, seed_end)``; see :func:`simulate_power` for the layout."""
    visit_path, x_path, n, uplift_probs, seed_start, seed_end = args
    visit, x_all = np.load(visit_path), np.load(x_path)
    edges = union_edges(n) - 1
    out = np.empty((7 + 2 * len(uplift_probs), seed_end - seed_start, edges.size), dtype=np.float64)
    for i, seed in enumerate(range(seed_start, seed_end)):
        rng = np.random.default_rng([POWER_STREAM, seed])
        users = rng.integers(0, visit.size, n)
        y, x = visit[users].astype(np.float64), x_all[users]
        t = (rng.random(n) < TREAT_SHARE).astype(np.float64)
        c = 1.0 - t
        u = rng.random(n)
        shared = (t, x * t, x * x * t, x * c, x * x * c, y * c, x * y * c)
        for j, values in enumerate(shared):
            out[j, i] = np.cumsum(values)[edges]
        for e, q in enumerate(uplift_probs):
            y_t = np.maximum(y, u < q) * t  # treated outcome: visit OR Bernoulli(q)
            out[7 + 2 * e, i] = np.cumsum(y_t)[edges]
            out[8 + 2 * e, i] = np.cumsum(x * y_t)[edges]
    return out


def simulate_power(n: int, effects: tuple[float, ...], runs: int, workers: int = 4) -> list[Cumulative]:
    """Simulate ``runs`` experiments of ``n`` users for each absolute effect in ``effects``.

    Run ``s`` uses ``numpy.random.default_rng([1, s])`` to draw, in order: ``n`` users with
    replacement from the control population (i.i.d. draws from the empirical distribution), each
    user's arm, and one uniform per user that decides the injected uplift. The same users, arms
    and uniforms are reused for every effect (common random numbers), so differences between
    effect sizes are not blurred by simulation noise; an effect of 0 gives an A/A experiment.
    """
    visit_path, x_path, _ = control_population()
    rate = float(np.load(visit_path, mmap_mode="r").mean())
    for effect in effects:
        if not 0.0 <= effect < 1.0 - rate:
            raise ValueError(f"effect must be in [0, {1.0 - rate:.4f}), got {effect}")
    probs = tuple(effect / (1.0 - rate) for effect in effects)
    jobs = [(str(visit_path), str(x_path), n, probs, a, b) for a, b in _split(runs, workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        full = np.concatenate(list(pool.map(_power_chunk, jobs)), axis=1)
    n_t, sx_t, sxx_t, sx_c, sxx_c, sy_c, sxy_c = full[:7]
    return [
        Cumulative(n, union_edges(n), rate, n_t, full[7 + 2 * e], sy_c,
                   sx_t, sxx_t, full[8 + 2 * e], sx_c, sxx_c, sxy_c)
        for e in range(len(effects))
    ]  # fmt: skip


def save(path: Path, sims: list[Cumulative], **meta: float) -> None:
    """Write simulations (sharing ``n`` and ``edges``) and scalar metadata to one ``.npz`` file."""
    arrays: dict[str, object] = {"n": sims[0].n, "edges": sims[0].edges, "control_rate": sims[0].control_rate}
    for i, sim in enumerate(sims):
        for name in ("n_t", "sy_t", "sy_c", "sx_t", "sxx_t", "sxy_t", "sx_c", "sxx_c", "sxy_c"):
            value = getattr(sim, name)
            if value is not None:
                arrays[f"{i}|{name}"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, count=len(sims), **meta, **arrays)


def load(path: Path) -> tuple[list[Cumulative], dict[str, float]]:
    """Inverse of :func:`save`."""
    data = np.load(path)
    sims = []
    for i in range(int(data["count"])):
        fields = {key.split("|")[1]: data[key] for key in data.files if key.startswith(f"{i}|")}
        sims.append(Cumulative(int(data["n"]), data["edges"], float(data["control_rate"]), **fields))
    reserved = {"n", "edges", "control_rate", "count"}
    meta = {key: float(data[key]) for key in data.files if "|" not in key and key not in reserved}
    return sims, meta


@dataclass(frozen=True)
class Decision:
    """What one method decided in each simulated experiment."""

    rejected: NDArray[np.bool_]
    stop_fraction: Array  # share of the planned sample used: at the first rejection, else 1

    @property
    def rate(self) -> float:
        """Share of experiments rejected."""
        return float(self.rejected.mean())

    def rate_ci(self, level: float = 0.95) -> tuple[float, float]:
        """Exact (Clopper-Pearson) binomial interval for the rejection rate."""
        ci = stats.binomtest(int(self.rejected.sum()), self.rejected.size).proportion_ci(level)
        return float(ci.low), float(ci.high)


def _decision(result: seq.SequentialResult, fractions: Array) -> Decision:
    stop = np.where(result.rejected, fractions[np.maximum(result.first_rejection, 0)], 1.0)
    return Decision(result.rejected, stop)


def planned_variance(control_rate: float, n: int) -> float:
    """Variance of the difference in means expected at the planned end of a 50/50 experiment.

    Uses the binomial variance of the pre-experiment control rate, ``p (1 - p)``, which is what
    a power calculation made before the experiment would use.
    """
    return control_rate * (1.0 - control_rate) / (n * TREAT_SHARE * (1.0 - TREAT_SHARE))


def naive_decision(sim: Cumulative, looks: int, alpha: float = 0.05) -> Decision:
    """Uncorrected peeking at ``looks`` equally spaced looks."""
    cols = sim.columns(looks)
    result = seq.critical_value_test(*sim.welch(cols), seq.naive_boundaries(looks, alpha))
    return _decision(result, sim.edges[cols] / sim.n)


def decide(sim: Cumulative, looks: int, alpha: float = 0.05, cuped: bool = False) -> dict[str, Decision]:
    """Apply every method to a simulation monitored at ``looks`` equally spaced looks.

    Tuning parameters are fixed by the design, never by the simulated outcomes:

    * mSPRT: ``tau^2 = MDE^2`` of the fixed-horizon test at the planned ``n`` (alpha, 80% power)
      with the pre-experiment variance ``p (1 - p)`` of the control rate;
    * confidence sequence: ``rho`` optimised for ``t* = n``, the planned total sample size;
    * group-sequential tests: information fraction = share of the planned ``n`` observed.

    The two ``*_k5`` designs analyse at 20/40/60/80/100% of ``n`` with the classic boundaries and
    do not depend on ``looks``. With ``cuped=True`` an extra ``msprt_cuped`` entry feeds the
    CUPED-adjusted estimate and variance into the same mSPRT (same ``tau^2``).
    """
    cols = sim.columns(looks)
    fractions = sim.edges[cols] / sim.n
    estimate, variance = sim.welch(cols)
    tau2 = float(seq.tau2_from_design(planned_variance(sim.control_rate, sim.n), alpha))
    out = {
        "naive_peeking": naive_decision(sim, looks, alpha),
        "fixed_horizon": _decision(
            seq.critical_value_test(estimate, variance, seq.fixed_horizon_boundaries(looks, alpha)), fractions
        ),
    }
    k5 = sim.columns(GST_LOOKS)
    for shape in ("obf", "pocock"):
        bounds = seq.classic_boundaries(GST_LOOKS, alpha, shape)
        out[f"gst_{shape}_k5"] = _decision(
            seq.critical_value_test(*sim.welch(k5), bounds), sim.edges[k5] / sim.n
        )
    for spending in ("obf", "pocock"):
        result = seq.gst_test(estimate, variance, sim.edges[cols], alpha=alpha, spending=spending)
        out[f"gst_{spending}_spending"] = _decision(result, fractions)
    out["msprt"] = _decision(seq.msprt_test(estimate, variance, tau2=tau2, alpha=alpha), fractions)
    out["cs"] = _decision(
        seq.cs_test(estimate, variance, sim.edges[cols], t_star=sim.n, alpha=alpha), fractions
    )
    if cuped:
        adjusted = seq.msprt_test(*sim.cuped(cols), tau2=tau2, alpha=alpha)
        out["msprt_cuped"] = _decision(adjusted, fractions)
    return out

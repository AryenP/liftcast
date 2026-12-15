# Contributing

## Setup

```bash
uv sync --all-extras     # on Linux: uv sync --extra dev (MLX is Apple-Silicon only)
uv run pre-commit install
make test
```

## Ground rules

1. **Every estimator ships with a test against a known answer.** Use a closed form, a reference
   library (statsmodels, scikit-uplift), or a simulation with known truth and a stated Monte
   Carlo tolerance. "It runs" is not a test.
2. **Numbers are measured, never typed.** A script writes rows through
   `liftcast.report.record.record`; `make report` builds every table and plot from
   `results/rows/`. If a number in the docs cannot be traced to a row with its seed range and
   sample size, it does not belong in the docs.
3. **Held-out data is scored once.** The M5 evaluation window, the Criteo test buckets and the
   Upworthy confirmatory set each have a log of every scoring run (`results/m5_final_log.csv`,
   `results/p6_test_log.csv`, the preregistration commit). Do not tune on them.
4. **A failed gate is written up, not hidden.** See `docs/METHOD.md`.
5. **No data in the repository.** Tests generate their data in-process; real datasets live in
   `$LIFTCAST_DATA` (default `~/data/liftcast`).

## Style

- Type hints on public functions, numpy-style docstrings that say *why* as well as *what*.
- `make lint` (ruff lint + format) must pass.
- Tests mirror the package layout: `liftcast/exp/cuped.py` is tested in `tests/test_exp_*.py`.

## Commits and pull requests

Branch from `main` as `feat/...`, `fix/...` or `docs/...`. PR titles follow
[Conventional Commits](https://www.conventionalcommits.org/) and PRs are squash-merged, so the
title becomes the changelog entry.

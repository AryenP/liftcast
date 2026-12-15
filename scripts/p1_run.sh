#!/usr/bin/env bash
# Phase P1 simulations: cache populations, A/A calibration, real-effect power.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -c "from liftcast.sim.columns import cache_populations; print(cache_populations())"
uv run python -m liftcast.sim.aa --runs "${AA_RUNS:-10000}" --workers "${WORKERS:-4}"
uv run python -m liftcast.sim.power_real --draws "${POWER_DRAWS:-10000}" --workers "${WORKERS:-4}"

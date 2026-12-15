#!/usr/bin/env bash
# Backtest every model on BT1-BT4, one process per model so a crash loses only that model.
# The evaluation window is not touched here; see scripts/m5_final.py.
set -uo pipefail
cd "$(dirname "$0")/.."
LOGS="${LIFTCAST_DATA:-$HOME/data/liftcast}/logs"
mkdir -p "$LOGS"
for model in "${@:-Naive SeasonalNaive ES_bu LGBM_nonrec LGBM_rec LGBM_blend}"; do
  for m in $model; do
    echo "== $m $(date +%H:%M:%S)"
    uv run python scripts/m5_backtest.py --model "$m" 2>&1 | grep -v -E "Bytecode|Warning|warn" | tee "$LOGS/m5_bt_$m.log" | tail -6
  done
done

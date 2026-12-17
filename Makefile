# Every number in the README comes from `make report`, which reads results/rows/*.csv.
# Targets skip work whose cached outputs already exist under $(LIFTCAST_DATA).
export PYTORCH_ENABLE_MPS_FALLBACK := 1
UV := uv run
WORKERS ?= 4

.PHONY: help setup env-check data test lint p1 p2 m5-final p3 p4 p5 p5b p6 p7 p8 p9 p9-scaling plots-data report clean

help:  ## List targets
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup:  ## Create the virtual environment from uv.lock
	uv sync --all-extras

env-check:  ## Record hardware, OS and package versions under results/env/
	scripts/env_check.sh

data:  ## Download and convert every dataset (to ~/data/liftcast by default)
	scripts/fetch_all.sh

lint:  ## Ruff lint and format check
	$(UV) ruff check liftcast tests scripts
	$(UV) ruff format --check liftcast tests scripts

test:  ## Unit, parity and property tests (synthetic fixtures only)
	$(UV) pytest -q

p1:  ## Engine validation: Criteo fidelity, CUPAC fit, A/A calibration, real-effect power
	$(UV) python scripts/criteo_fidelity.py
	$(UV) python scripts/criteo_cupac.py
	WORKERS=$(WORKERS) scripts/p1_run.sh
	$(UV) python scripts/p1_g3.py
	$(UV) python scripts/p1_control_rho2.py

p2:  ## M5: scorer parity (G2) and backtests BT1-BT4 for every model. Never reads the evaluation window
	$(UV) python scripts/m5_g2.py
	scripts/m5_run_backtests.sh
	$(UV) python scripts/m5_backtest.py --model Chronos_bolt_small
	$(UV) python scripts/m5_backtest.py --model Chronos_bolt_small_median
	$(UV) python scripts/m5_diagnostics.py

m5-final:  ## Score ONE model on the M5 evaluation window, once: make m5-final MODEL=LGBM_nonrec (every run is logged)
	@test -n "$(MODEL)" || (echo "usage: make m5-final MODEL=<name>" && exit 1)
	$(UV) python scripts/m5_final.py --model $(MODEL)
	$(UV) python scripts/m5_diagnostics.py

p3:  ## Scorecards from YAML specs: Hillstrom, Hillstrom HTE, Criteo (14M rows)
	$(UV) python scripts/p3_hillstrom.py
	$(UV) python scripts/p3_hillstrom_hte.py
	$(UV) python scripts/p3_criteo.py

p4:  ## Sequential testing: boundaries (G7a), peeking A/A (G7b), power, ASOS replay
	$(UV) python scripts/p4_gates.py
	$(UV) python scripts/p4_peeking.py --workers $(WORKERS)
	$(UV) python scripts/p4_power.py --workers $(WORKERS)
	$(UV) python scripts/p4_asos.py

p5:  ## Forecasts as experiment covariates on M5 item-store units (G8)
	$(UV) python scripts/p5_forecasts.py --model chronos
	$(UV) python scripts/p5_forecasts.py --model lgbm
	$(UV) python scripts/p5_bridge.py --runs 5000

p5b:  ## Panel B: forecasts as experiment covariates on Online Retail II customers (G8)
	$(UV) python scripts/p5_panel_b_forecasts.py --model ets
	$(UV) python scripts/p5_panel_b_forecasts.py --model chronos
	$(UV) python scripts/p5_panel_b.py --runs 5000

p6:  ## Uplift learners on Criteo visit; each learner is scored once on test buckets 700-999 (G9)
	$(UV) python scripts/p6_cv.py
	$(UV) python scripts/p6_g9.py
	for learner in T TO X DR random; do $(UV) python scripts/p6_criteo.py --learner $$learner || exit 1; done
	$(UV) python scripts/p6_forest.py
	$(UV) python scripts/p6_paired.py
	$(UV) python scripts/p6_curves.py

p7:  ## Forecasting depth: Chronos-3 zero-shot, NHITS and reconciled LightGBM on the backtests; FM throughput. Never reads the evaluation window
	$(UV) python scripts/m5_backtest.py --model Chronos3_small
	$(UV) python scripts/m5_backtest.py --model Chronos3_small_cov
	$(UV) python scripts/m5_backtest.py --model NHITS
	for m in LGBM_nonrec_WLSs LGBM_nonrec_WLSv LGBM_nonrec_MinT LGBM_blend_WLSs LGBM_blend_WLSv LGBM_blend_MinT; do $(UV) python scripts/m5_backtest.py --model $$m || exit 1; done
	$(UV) python scripts/m5_diagnostics.py
	$(UV) python scripts/p7_fm_throughput.py

p8:  ## Upworthy winner's curse: exploratory stage, then the preregistered confirmatory stage (G11)
	test -f results/rows/p8_upworthy_exploratory.csv || $(UV) python scripts/p8_upworthy.py --stage exploratory
	test -f results/rows/p8_upworthy_confirmatory.csv || $(UV) python scripts/p8_upworthy.py --stage confirmatory

p9:  ## A/A throughput per backend and backend equality (G12); run on an otherwise idle machine
	$(UV) python scripts/p9_bench.py

p9-scaling:  ## LightGBM and AutoETS wall time against thread count; run on an otherwise idle machine
	$(UV) python scripts/p9_scaling.py

plots-data:  ## Plots that read the data sets (fan charts, Upworthy priors); `report` never needs them
	$(UV) python scripts/m5_plots.py
	$(UV) python scripts/p8_plots.py

report:  ## Rebuild results/results.csv, every table and every plot
	$(UV) python scripts/p4_report.py
	$(UV) python scripts/m5_report.py
	$(UV) python scripts/p6_report.py
	$(UV) python -m liftcast.report.build

clean:  ## Remove caches (never touches data or results)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis

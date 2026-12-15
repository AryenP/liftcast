# Every number in the README comes from `make report`, which reads results/rows/*.csv.
# Targets skip work whose cached outputs already exist under $(LIFTCAST_DATA).
export PYTORCH_ENABLE_MPS_FALLBACK := 1
UV := uv run
WORKERS ?= 4

.PHONY: help setup env-check data test lint p1 report clean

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

report:  ## Rebuild results/results.csv, every table and every plot
	$(UV) python -m liftcast.report.build

clean:  ## Remove caches (never touches data or results)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .hypothesis

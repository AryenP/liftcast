#!/usr/bin/env bash
# Download every dataset into $LIFTCAST_DATA/raw (default ~/data/liftcast/raw). Idempotent.
# Nothing here needs an account. The Upworthy confirmatory set is deliberately NOT fetched:
# liftcast.data.upworthy downloads it only after docs/PREREGISTRATION.md is in a pushed commit.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${LIFTCAST_DATA:-$HOME/data/liftcast}/raw"
mkdir -p "$R/asos" "$R/upworthy" && cd "$R"

# 1. Criteo Uplift v2.1 (CC BY-NC-SA 4.0). The original go.criteo.net link redirects to a
#    storage host that no longer resolves (checked 2026-12-14), so this uses Criteo's own
#    Hugging Face dataset repository. Gate G1 verifies row count and published rates.
[ -f criteo-research-uplift-v2.1.csv.gz ] || curl -fL -C - -o criteo-research-uplift-v2.1.csv.gz \
  https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz
# 2. Hillstrom MineThatData e-mail experiment.
[ -f hillstrom.csv ] || curl -fL -o hillstrom.csv \
  http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv
# 3. UCI Online Retail II (CC BY 4.0).
[ -f online_retail_ii.zip ] || curl -fL -o online_retail_ii.zip \
  "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
# 4. ASOS Digital Experiments Dataset (CC BY 4.0), from OSF 64jsb.
[ -f asos/asos_digital_experiments_dataset.parquet ] || curl -fL -o asos/asos_digital_experiments_dataset.parquet https://osf.io/download/62t7f/
# 5. Upworthy Research Archive, exploratory packages only (CC BY 4.0), from OSF jd64p.
[ -f upworthy/upworthy-archive-exploratory-packages-03.12.2020.csv ] || curl -fL \
  -o upworthy/upworthy-archive-exploratory-packages-03.12.2020.csv https://osf.io/download/3vqmp/
# 6. M5 via datasetsforecast, then convert Criteo to Parquet.
cd - > /dev/null
uv run python -c "from datasetsforecast.m5 import M5; M5.load('$R/m5')"
uv run python -c "from liftcast.data import criteo; criteo.convert()"

#!/usr/bin/env bash
# Record the machine this run was measured on. Outputs go to results/env/.
set -euo pipefail
cd "$(dirname "$0")/.."
out=results/env; mkdir -p "$out"
{
  sw_vers 2>/dev/null || uname -a
  sysctl -n machdep.cpu.brand_string 2>/dev/null || true
  system_profiler SPHardwareDataType 2>/dev/null | grep -E "Model Name|Model Identifier|Chip|Memory" || true
  sysctl -n hw.ncpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu 2>/dev/null || nproc
  df -h "$HOME" | tail -1
  pmset -g batt 2>/dev/null | head -1 || true
  pmset -g therm 2>/dev/null || true
  uname -m
} > "$out/hardware.txt"
# The editable install of this repo is listed as "-e ." so no local path is recorded.
uv pip freeze | sed 's|^-e file://.*|-e .|' > "$out/freeze.txt"
echo "Thermal check (three back-to-back runs, seconds):" > "$out/thermal.txt"
for _ in 1 2 3; do
  uv run python -c "import numpy as n,time;a=n.random.rand(4000,4000);t=time.time();[a@a for _ in range(20)];print(round(time.time()-t,2))" >> "$out/thermal.txt"
done
cat "$out/hardware.txt" "$out/thermal.txt"

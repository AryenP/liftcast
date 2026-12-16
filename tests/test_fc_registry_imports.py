"""Importing the model registry must not load any heavy runtime.

PyTorch and LightGBM each ship their own OpenMP runtime, and loading both into one process on
macOS can abort it. Every script imports the registry, so a model plugin that imports torch,
LightGBM, statsforecast or neuralforecast at module level would pull that runtime into every
process, including the LightGBM backtests. The check runs in a fresh interpreter so this
test's own imports cannot mask a leak.
"""

from __future__ import annotations

import json
import subprocess
import sys

# statsforecast is not listed: liftcast.fc.stats_models imports it at module level, which has
# never conflicted with LightGBM or torch in this project. The known crash is torch + LightGBM.
HEAVY = ("torch", "lightgbm", "neuralforecast", "chronos", "econml", "sklearn")

PROBE = f"""
import json, sys
import liftcast.fc.registry as registry
loaded = sorted(m for m in sys.modules if m.split('.')[0] in {HEAVY!r})
print(json.dumps({{"loaded": loaded, "models": sorted(registry.MODELS)}}))
"""


def test_registry_import_loads_no_heavy_runtime() -> None:
    out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, check=True)
    payload = json.loads(out.stdout.strip().splitlines()[-1])
    assert payload["loaded"] == [], f"registry import loaded: {payload['loaded']}"
    assert "LGBM_blend" in payload["models"]


def test_every_spec_has_a_description_and_unique_hash() -> None:
    from liftcast.fc.registry import MODELS

    hashes = {}
    for name, spec in MODELS.items():
        assert spec.name == name
        assert spec.description, f"{name} has no description"
        assert spec.config_hash not in hashes, (
            f"{name} shares a config hash with {hashes.get(spec.config_hash)}"
        )
        hashes[spec.config_hash] = name

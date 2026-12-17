"""Phase P7: zero-shot foundation-model throughput on one store.

Chronos3_small and Chronos_bolt_small forecast the 3,049 series of store CA_1 (history to d_1913,
the BT4 origin; 28 days ahead, 512 days of context) on MPS and on CPU at one batch size. Every
timing runs in a fresh process: a warm-up call on 64 series is discarded, then the registered
forecast function is timed once on all 3,049 series. The timed span includes loading the
checkpoint from the local Hugging Face cache (both forecast functions load it inside the call);
the load is also timed on its own and recorded. The median over repeats is reported with the
min-max spread. Run with nothing else heavy on the machine.

Usage: ``uv run python scripts/p7_fm_throughput.py [--repeats 2] [--batch-size 128]``
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np

from liftcast.data import m5
from liftcast.report.record import record

STORE = "CA_1"
CUTOFF = 1913
HORIZON = 28
WARMUP = 64
MODELS = ("Chronos3_small", "Chronos_bolt_small")
DEVICES = ("mps", "cpu")


def store_panel(store: str = STORE, cutoff: int = CUTOFF) -> m5.Panel:
    """The series of one store with sales truncated at ``cutoff``."""
    panel = m5.load_history()
    rows = np.flatnonzero((panel.static["store_id"] == store).to_numpy())
    return replace(
        panel,
        static=panel.static.iloc[rows].reset_index(drop=True),
        sales=panel.sales[rows, :cutoff],
        prices=panel.prices[rows],
    )


def _head(panel: m5.Panel, n: int) -> m5.Panel:
    return replace(panel, static=panel.static.iloc[:n].reset_index(drop=True), sales=panel.sales[:n],
                   prices=panel.prices[:n])  # fmt: skip


def worker(model: str, device: str, batch_size: int) -> dict:
    """Time one model on one device in this process; returns the measurement as a dict."""
    import torch

    from liftcast.fc.chronos3_model import chronos3_forecast, load_pipeline, parameter_count
    from liftcast.fc.chronos_model import MODEL_ID as BOLT_ID
    from liftcast.fc.chronos_model import chronos_forecast

    panel = store_panel()
    out = {"model": model, "device_requested": device, "device": device, "n": len(panel.static),
           "batch_size": batch_size, "torch_threads": torch.get_num_threads(), "error": None}  # fmt: skip
    quiet = {"log": lambda _: None}
    if model == "Chronos3_small":
        pipeline, used = load_pipeline(device=device)
        out["device"] = used
        t0 = time.perf_counter()
        load_pipeline(device=used)
        out["load_s"] = time.perf_counter() - t0
        out["load_includes"] = "checkpoint load plus a one-item smoke forecast (load_pipeline)"
        out["params"] = parameter_count(pipeline)
        del pipeline

        def run(p: m5.Panel) -> np.ndarray:
            return chronos3_forecast(p, HORIZON, batch_size=batch_size, device=used, **quiet)

    else:
        from chronos import BaseChronosPipeline

        t0 = time.perf_counter()
        pipeline = BaseChronosPipeline.from_pretrained(BOLT_ID, device_map=device)
        out["load_s"] = time.perf_counter() - t0
        out["load_includes"] = "checkpoint load (from_pretrained)"
        out["params"] = parameter_count(pipeline)
        del pipeline

        def run(p: m5.Panel) -> np.ndarray:
            return chronos_forecast(p, HORIZON, batch_size=batch_size, device=device)

    run(_head(panel, WARMUP))  # warm-up: shader compilation, file cache; discarded
    if out["device"] == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    forecast = run(panel)
    if out["device"] == "mps":
        torch.mps.synchronize()
    wall = time.perf_counter() - t0
    out.update(
        wall_s=wall,
        series_per_s=len(panel.static) / wall,
        forecast_sum=float(forecast.sum()),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        mps_driver_mb=torch.mps.driver_allocated_memory() / 2**20 if out["device"] == "mps" else 0.0,
    )
    return out


def _run_worker(model: str, device: str, batch_size: int) -> dict:
    cmd = [sys.executable, __file__, "--worker", "--model", model, "--device", device,
           "--batch-size", str(batch_size)]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.startswith("{")]
    if proc.returncode != 0 or not lines:
        tail = proc.stderr.strip().splitlines()[-3:]
        return {
            "model": model,
            "device_requested": device,
            "device": device,
            "error": " | ".join(tail)[-400:],
        }
    return json.loads(lines[-1])


def _system_state() -> str:
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    therm = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return f"{up} | {' '.join(therm.split())[:160]}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=MODELS, help=argparse.SUPPRESS)
    parser.add_argument("--device", choices=DEVICES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.model, args.device, args.batch_size)), flush=True)
        return

    before = _system_state()
    rows = []
    base = {"phase": "P7", "dataset": "m5", "subset": STORE, "n": 3049}
    for model in MODELS:
        for device in DEVICES:
            runs = [_run_worker(model, device, args.batch_size) for _ in range(args.repeats)]
            failed = [r for r in runs if r.get("error")]
            if failed:
                rows.append({**base, "estimator_or_model": model, "metric": "series_per_second",
                             "value": float("nan"), "backend": device,
                             "notes": f"failed: {failed[0]['error']}"})  # fmt: skip
                print(f"{model} on {device}: failed ({failed[0]['error'][:120]})", flush=True)
                continue
            rate = np.array([r["series_per_s"] for r in runs])
            used = runs[0]["device"]
            note = (
                f"batch_size={args.batch_size}; context_days=512; horizon={HORIZON}; history to d_{CUTOFF}; "
                f"repeats={args.repeats}, fresh process each, warm-up on {WARMUP} series discarded; "
                f"timed span includes checkpoint load; torch_threads={runs[0]['torch_threads']}; "
                f"mps_driver_mb={max(r['mps_driver_mb'] for r in runs):.0f}; "
                f"device requested {device}, used {used}"
            )
            common = {**base, "estimator_or_model": model, "backend": used, "seed_start": 0,
                      "seed_end": args.repeats - 1, "peak_rss_mb": max(r["peak_rss_mb"] for r in runs)}  # fmt: skip
            rows.append({**common, "metric": "series_per_second", "value": float(np.median(rate)),
                         "ci_low": float(rate.min()), "ci_high": float(rate.max()),
                         "wall_s": float(np.median([r["wall_s"] for r in runs])), "notes": note})  # fmt: skip
            rows.append({**common, "metric": "checkpoint_load_s",
                         "value": float(np.median([r["load_s"] for r in runs])),
                         "notes": f"from the local Hugging Face cache: {runs[0]['load_includes']}"})  # fmt: skip
            rows.append({**common, "metric": "parameter_count", "value": float(runs[0]["params"]),
                         "notes": "sum of parameter tensor sizes of the loaded model"})  # fmt: skip
            print(f"{model} on {used}: {np.median(rate):.1f} series/s "
                  f"(min {rate.min():.1f}, max {rate.max():.1f}); load {runs[0]['load_s']:.1f}s; "
                  f"{runs[0]['params']:,} parameters", flush=True)  # fmt: skip
    rows.append({**base, "estimator_or_model": "system_state", "metric": "uptime_and_thermal",
                 "value": float("nan"), "notes": f"before: {before} | after: {_system_state()}"})  # fmt: skip
    record("p7_fm_throughput", rows)


if __name__ == "__main__":
    main()

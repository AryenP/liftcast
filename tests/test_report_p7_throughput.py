"""Foundation-model throughput table (P7): built from hand-made rows only, no model is loaded."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from liftcast.report.p7_throughput import build, format_parameters, note_fields
from liftcast.report.record import COLUMNS

NOTE = (
    "batch_size=128; context_days=512; horizon=28; history to d_1913; repeats=2, fresh process each, "
    "warm-up on 64 series discarded; timed span includes checkpoint load; torch_threads=8; "
    "mps_driver_mb={mps}; device requested {requested}, used {used}"
)
SYSTEM = {
    "phase": "P7", "dataset": "m5", "subset": "CA_1", "n": 3049, "estimator_or_model": "system_state",
    "metric": "uptime_and_thermal", "value": float("nan"),
    "notes": "before: 3:37  up 26 days,  3:59, 1 user, load averages: 0.85 1.39 2.05 | Note: No thermal warning "
             "level has been recorded | after: 3:41  up 26 days,  4:04, 1 user, load averages: 3.39 2.23 2.19 | "
             "Note: No thermal warning level has been recorded",
}  # fmt: skip


def _base(model: str, device: str, **extra) -> dict:
    return {"phase": "P7", "dataset": "m5", "subset": "CA_1", "n": 3049, "estimator_or_model": model,
            "backend": device, "seed_start": 0, "seed_end": 1, **extra}  # fmt: skip


def _measurement(
    model: str,
    device: str,
    rate: tuple[float, float, float],
    load: float,
    params: float,
    rss: float,
    requested: str | None = None,
) -> list[dict]:
    """The three rows the script writes for one model on one device."""
    note = NOTE.format(mps=2641 if device == "mps" else 0, requested=requested or device, used=device)
    return [
        _base(model, device, metric="series_per_second", value=rate[0], ci_low=rate[1], ci_high=rate[2],
              wall_s=3049 / rate[0], peak_rss_mb=rss, notes=note),
        _base(model, device, metric="checkpoint_load_s", value=load, peak_rss_mb=rss,
              notes="from the local Hugging Face cache: checkpoint load (from_pretrained)"),
        _base(model, device, metric="parameter_count", value=params, peak_rss_mb=rss,
              notes="sum of parameter tensor sizes of the loaded model"),
    ]  # fmt: skip


def _unrelated() -> list[dict]:
    return [
        {"phase": "P7", "dataset": "m5", "subset": "BT1", "estimator_or_model": "Chronos3_small",
         "metric": "wrmsse", "value": 1.07, "window": "BT1"},
        {"phase": "P9", "dataset": "criteo", "subset": "treated_users", "estimator_or_model": "aa_welch",
         "metric": "sims_per_second", "value": 3.8, "backend": "pandas"},
    ]  # fmt: skip


def _frame(rows: list[dict]) -> pd.DataFrame:
    """Round-trip through CSV so dtypes match ``results.csv``."""
    frame = pd.DataFrame(rows).reindex(columns=COLUMNS)
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)))


def throughput_rows() -> pd.DataFrame:
    """Four measurements in shuffled order, the system-state row and two rows the table must ignore."""
    return _frame(
        [
            *_measurement("Chronos3_small", "cpu", (49.5456, 44.9573, 54.1338), 0.277, 155_645_134, 3389.94),
            *_unrelated(),
            *_measurement(
                "Chronos_bolt_small", "mps", (1011.79, 940.78, 1082.80), 0.7307, 47_718_016, 1843.22
            ),
            SYSTEM,
            *_measurement("Chronos3_small", "mps", (72.7378, 69.4026, 76.0729), 0.4168, 155_645_134, 1974.19),
            *_measurement(
                "Chronos_bolt_small", "cpu", (557.213, 471.646, 642.780), 0.902, 47_718_016, 2134.88
            ),
        ]
    )


def _body(text: str) -> list[list[str]]:
    """Table rows as lists of cells, without the header and delimiter lines."""
    lines = [line for line in text.splitlines() if line.startswith("| ") and not line.startswith("| Model")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]


def test_format_parameters_uses_three_significant_figures() -> None:
    assert format_parameters(47_718_016) == "47.7M"
    assert format_parameters(155_645_134) == "156M"
    assert format_parameters(8_400_000) == "8.40M"
    assert format_parameters(1_234_567_890) == "1.23B"
    assert format_parameters(512_000) == "512,000"
    assert format_parameters(float("nan")) == "—"


def test_note_fields_reads_the_settings_the_script_writes() -> None:
    fields = note_fields(NOTE.format(mps=0, requested="mps", used="cpu"))
    assert fields == {"batch_size": "128", "context_days": "512", "horizon": "28", "repeats": "2",
                      "warmup": "64", "torch_threads": "8", "requested": "mps"}  # fmt: skip
    assert "requested" not in note_fields(NOTE.format(mps=0, requested="cpu", used="cpu"))
    assert note_fields(float("nan")) == {}


def test_table_has_one_row_per_model_and_device_in_a_fixed_order(tmp_path: Path) -> None:
    build(throughput_rows(), root=tmp_path)
    text = (tmp_path / "tables" / "p7_fm_throughput.md").read_text()
    body = _body(text)
    assert [(row[0], row[1]) for row in body] == [
        ("Chronos_bolt_small (Chronos-Bolt small)", "MPS (Apple GPU)"),
        ("Chronos_bolt_small (Chronos-Bolt small)", "CPU (8 threads)"),
        ("Chronos3_small (Chronos-3 small)", "MPS (Apple GPU)"),
        ("Chronos3_small (Chronos-3 small)", "CPU (8 threads)"),
    ]
    assert [row[2] for row in body] == ["47.7M", "47.7M", "156M", "156M"]
    assert body[0][3:] == ["0.73", "1,012 [941-1,083]", "1.8 GiB"]
    assert body[1][3:] == ["0.90", "557 [472-643]", "2.1 GiB"]
    assert body[2][3:] == ["0.42", "72.7 [69.4-76.1]", "1.9 GiB"]
    assert body[3][3:] == ["0.28", "49.5 [45.0-54.1]", "3.3 GiB"]


def test_caption_and_system_line_come_from_the_rows(tmp_path: Path) -> None:
    build(throughput_rows(), root=tmp_path)
    lines = (tmp_path / "tables" / "p7_fm_throughput.md").read_text().splitlines()
    caption = lines[0]
    assert caption.startswith("**Zero-shot throughput of the Chronos checkpoints on store CA_1 of M5**")
    assert "(3,049 series; batch size 128, 512 days of context, 28 days ahead)" in caption
    assert "median of 2 repeats, each in a fresh process with a warm-up on 64 series discarded" in caption
    assert "brackets give the min-max" in caption and "includes loading the checkpoint" in caption
    assert lines[-2] == ""  # a blank line keeps the pipes of the system note out of the table
    assert lines[-1].startswith("Machine state from `uptime` and `pmset -g therm`, before: 3:37 up 26 days,")
    assert "load averages: 3.39 2.23 2.19; Note: No thermal warning level has been recorded." in lines[-1]


def test_failed_and_fallback_measurements_render_without_crashing(tmp_path: Path) -> None:
    failure = _base("Chronos3_small", "cpu", metric="series_per_second", value=float("nan"),
                    notes="failed: RuntimeError: out of memory")  # fmt: skip
    rows = _frame(
        [
            failure,
            *_measurement(
                "Chronos_bolt_small", "cpu", (557.2, 471.6, 642.8), 0.9, 47_718_016, 2134.9, requested="mps"
            ),
        ]
    )
    build(rows, root=tmp_path)
    text = (tmp_path / "tables" / "p7_fm_throughput.md").read_text()
    body = _body(text)
    assert body[0] == ["Chronos_bolt_small (Chronos-Bolt small)", "CPU (8 threads), requested mps", "47.7M", "0.90",
                       "557 [472-643]", "2.1 GiB"]  # fmt: skip
    assert body[1] == ["Chronos3_small (Chronos-3 small)", "CPU", "—", "—", "—", "—"]
    assert text.rstrip().endswith("was not recorded for this run.")


def test_build_writes_nothing_without_throughput_rows(tmp_path: Path) -> None:
    build(_frame([*_unrelated(), SYSTEM]), root=tmp_path)
    assert not (tmp_path / "tables").exists()

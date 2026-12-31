"""Tests for the grid time estimator in `scripts/estimate_grid.py` (Requirement 16)."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "estimate_grid.py"
_spec = importlib.util.spec_from_file_location("estimate_grid", SCRIPT)
estimate_grid = importlib.util.module_from_spec(_spec)
# dataclasses looks the module up in sys.modules while building PlannedRun.
sys.modules["estimate_grid"] = estimate_grid
_spec.loader.exec_module(estimate_grid)

# Per-process values for one group, d_model 64 and layout 2x6. The mean rate of each entry
# is given on the right; `1x6` without injection has a different rate from `1x6` with it.
HAND_RATES = {
    ("6x1", True): ("1.0;1.0", 1.0),
    ("1x6", True): ("1.5;2.5", 2.0),
    ("2x3", True): ("2.0;2.0", 2.0),
    ("3x2", True): ("2.0;2.0", 2.0),
    ("1x1", True): ("10.0;10.0", 10.0),
    ("2x1", True): ("5.0;5.0", 5.0),
    ("3x1", True): ("4.0;4.0", 4.0),
    ("1x6", False): ("4.0;4.0", 4.0),
}


def _hand_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model_name": name,
                "input_injection": injection,
                "d_model": 64,
                "n_procs": 2,
                "n_threads": 6,
                "steps_per_sec_per_process": values,
                "batch_size": 128,
                "seq_len": 17,
                "vocab_size": 64,
                "n_classes": 64,
            }
            for (name, injection), (values, _) in HAND_RATES.items()
        ]
    )


def test_run_plan_counts() -> None:
    """Requirement 16, criteria 2 and 3: 69 planned runs and 10 optional runs."""
    plan = estimate_grid.run_plan()
    assert len(plan) == 69
    assert sum(run.input_injection for run in plan) == 61
    assert Counter(run.purpose for run in plan) == {
        "tuning": 21,
        "final": 35,
        "random_loops": 5,
        "injection_off": 8,
    }
    assert all(run.model_name == "1x6" for run in plan if not run.input_injection)
    extra = estimate_grid.optional_runs()
    assert Counter(run.model_name for run in extra) == {"2x3": 5, "3x2": 5}
    assert all(run.input_injection for run in extra)


def test_total_hours_by_hand() -> None:
    """Requirement 16, criteria 5 and 12: total hours, with injection-off runs at their rate."""
    rates = {config: rate for config, (_, rate) in HAND_RATES.items()}
    # Sum of 1/r over the 69 runs: 8 runs each of 6x1 (8 · 1), 2x3 (8 · 0.5), 3x2 (8 · 0.5),
    # 1x1 (8 · 0.1), 2x1 (8 · 0.2), 3x1 (8 · 0.25) and 1x6 off (8 · 0.25), plus 13 runs of
    # 1x6 on (13 · 0.5), gives 28.9. With S = 5000 and P = 1: 5000 · 28.9 / 3600 = 40.14.
    assert estimate_grid.total_hours(estimate_grid.run_plan(), rates, 5000, 1) == 40.1


def test_report_lines_two_step_values() -> None:
    """Requirement 16, criteria 1, 3, 5, 6, 7 and 11: one block per S, in the given order."""
    lines, costed = estimate_grid.report_lines(_hand_rows(), [5000, 20000])
    assert costed
    headers = [index for index, line in enumerate(lines) if line.startswith("S = ")]
    assert [lines[index] for index in headers] == [
        "S = 5000 training steps per Task B run",
        "S = 20000 training steps per Task B run",
    ]
    block_5000 = lines[headers[0] : headers[1]]
    block_20000 = lines[headers[1] :]
    # Sum of 1/r is 28.9 (see test_total_hours_by_hand) and P = 2:
    # 5000 · 28.9 / 2 / 3600 = 20.07 and 20000 · 28.9 / 2 / 3600 = 80.28.
    assert any("69 planned runs take 20.1 h" in line for line in block_5000), block_5000
    assert any("69 planned runs take 80.3 h" in line for line in block_20000), block_20000
    # Optional runs: 10 · 1/2 = 5, so 5000 · 5 / 2 / 3600 = 3.47 and 20000 · 5 / 2 / 3600 = 13.89.
    assert any("optional random-loop runs (2x3, 3x2) take 3.5 h" in line for line in block_5000)
    assert any("optional random-loop runs (2x3, 3x2) take 13.9 h" in line for line in block_20000)
    # The slowest rate is 1.0: 5000 / 1.0 / 3600 = 1.39 h and 20000 / 1.0 / 3600 = 5.56 h.
    assert not any("EXCEEDS 2 h LIMIT" in line for line in block_5000)
    assert any(
        line.startswith("  6x1 input_injection=True d_model=64 layout=2x6") and "EXCEEDS" in line
        for line in block_20000
    ), block_20000
    rate_lines = [line for line in lines if "steps in 15 min" in line]
    assert len(rate_lines) == len(HAND_RATES)
    assert all(index < headers[0] for index, line in enumerate(lines) if "steps in 15 min" in line)
    assert "900 steps in 15 min, 2400 steps in 40 min" in rate_lines[0]
    assert lines[-1] == "Estimate leaves out evaluation time and process start-up time."


def test_main_rejects_bad_steps_before_reading(capsys: pytest.CaptureFixture[str]) -> None:
    """Requirement 16, criterion 9: one out-of-range S exits 2 and prints no estimate."""
    with pytest.raises(SystemExit) as raised:
        estimate_grid.main(["--bench-csv", "unused.csv", "--steps", "5000", "0"])
    assert raised.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "--steps" in captured.err
    assert "0 is outside the allowed range" in captured.err

"""Tests for the Task B step-count rule, width rule and stop gate in `pilot.py`."""

import importlib.util
import json
import math
import random
from pathlib import Path

import pandas as pd
import pytest
import yaml

from looped_vs_stacked.pilot import (
    choose_steps,
    pilot_steps,
    plateau_step,
    step_cap,
    stop_gate,
    width_ok,
)
from looped_vs_stacked.run_config import load_config
from looped_vs_stacked.stats import wilson_interval

ROOT = Path(__file__).resolve().parents[1]
BENCH_CSV = ROOT / "results" / "bench" / "bench_20261231T153335Z_task_b.csv"
PILOT_SUMMARY = ROOT / "results" / "task_b_pilot" / "pilot_summary.json"
TASK_B_CONFIG = ROOT / "configs" / "task_b.yaml"

_spec = importlib.util.spec_from_file_location("choose_steps", ROOT / "scripts" / "choose_steps.py")
choose_steps_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(choose_steps_script)

SHAPES = [(6, 1), (1, 6), (2, 3), (3, 2), (1, 1), (2, 1), (3, 1)]


def random_bench(rng: random.Random) -> pd.DataFrame:
    """A bench table with rows that match the Step_Cap filter for d 128 and rows that do not."""
    rows = []
    for _ in range(rng.randint(1, 30)):
        k, loops = rng.choice(SHAPES)
        procs = rng.choice([1, 2, 5])
        rates = [rng.uniform(0.5, 40.0) for _ in range(procs)]
        rows.append(
            {
                "n_layers": k,
                "n_loops": loops,
                "input_injection": rng.random() < 0.8,
                "d_model": rng.choice([64, 128]),
                "n_procs": procs,
                "n_threads": rng.choice([1, 2]),
                "steps_per_sec_per_process": ";".join(str(r) for r in rates),
            }
        )
    return pd.DataFrame(rows)


# Feature: m3-pointer-chasing, Property 12: Step_Cap follows its formula on any rate table
def test_step_cap_formula() -> None:
    """Validates: Requirements 9.1."""
    rng = random.Random(12)
    checked = 0
    for i in range(300):
        bench = random_bench(rng)
        rates = [
            float(value)
            for _, row in bench.iterrows()
            if row["n_procs"] == 5
            and row["n_threads"] == 1
            and row["d_model"] == 128
            and row["input_injection"]
            and row["n_layers"] * row["n_loops"] == 6
            for value in row["steps_per_sec_per_process"].split(";")
        ]
        if not rates:
            try:
                step_cap(bench, 128)
            except ValueError:
                continue
            raise AssertionError(f"iteration {i}: no matching row but no ValueError")
        expected = 200 * math.floor(2400 * min(rates) * 0.9 / 200)
        got = step_cap(bench, 128)
        assert got == expected, f"iteration {i}, rates {rates}"
        assert got % 200 == 0, f"iteration {i}, cap {got}"
        checked += 1
    assert checked >= 100


# Feature: m3-pointer-chasing, Property 13: Plateau, step choice and width rule
def test_plateau_choice_and_width_rule() -> None:
    """Validates: Requirements 9.2, 9.3, 9.4, 9.5, 9.6."""
    rng = random.Random(13)
    for i in range(300):
        n = rng.randint(1, 60)
        curve = [(200 * (j + 1), rng.random()) for j in range(n)]
        best = max(a for _, a in curve)
        expected_plateau = min(s for s, a in curve if a >= best - 0.01)
        assert plateau_step(curve) == expected_plateau, f"iteration {i}, curve {curve}"

        plateaus = [200 * rng.randint(1, 100) for _ in range(rng.randint(1, 3))]
        cap = 200 * rng.randint(1, 100)
        uncapped = 200 * math.ceil(1.5 * max(plateaus) / 200)
        steps, binds = choose_steps(plateaus, cap)
        assert steps == min(cap, uncapped), f"iteration {i}, plateaus {plateaus}, cap {cap}"
        assert steps % 200 == 0, f"iteration {i}, steps {steps}"
        assert binds == (uncapped > cap), f"iteration {i}, plateaus {plateaus}, cap {cap}"
        assert width_ok(plateaus, cap) == (max(plateaus) <= cap), f"iteration {i}"
        assert pilot_steps(cap) == 200 * math.ceil(1.5 * cap / 200), f"iteration {i}, cap {cap}"


# Feature: m3-pointer-chasing, Property 14: The stop gate passes exactly at the threshold
def test_stop_gate_threshold_and_monotone() -> None:
    """Validates: Requirements 10.1, 10.2."""
    rng = random.Random(14)
    for i in range(100):
        n = rng.randint(1, 10_000)
        previous = False
        for correct in sorted(rng.sample(range(n + 1), min(n + 1, 50))):
            gate = stop_gate(correct, n)
            low, high = wilson_interval(correct, n)
            assert gate["passed"] == (low >= 0.25), f"iteration {i}, {correct}/{n}"
            assert (gate["wilson_low"], gate["wilson_high"]) == (low, high), f"iteration {i}"
            assert gate["accuracy"] == correct / n, f"iteration {i}, {correct}/{n}"
            assert gate["passed"] or not previous, f"iteration {i}, {correct}/{n} not monotone"
            previous = gate["passed"]


def write_pilot(root: Path, d_model: int, plateau: int, gate_correct: int) -> None:
    """Write hand-made Pilot metrics.json files whose curves peak at `plateau`."""
    curve = [[step, 0.9 if step >= plateau else 0.1] for step in range(200, plateau + 401, 200)]
    for model in ("6x1", "1x6"):
        folder = root / model / f"fixed_d{d_model}" / "seed_1000"
        folder.mkdir(parents=True)
        record = {
            "val_curve": curve,
            "val": {"per_hop": {"1": {"correct": gate_correct, "n": 5000}}},
        }
        (folder / "metrics.json").write_text(json.dumps(record), encoding="utf-8")


def test_summarize_exit_codes(tmp_path: Path) -> None:
    """Gate pass gives 0, gate fail gives 1, a d 128 plateau above the cap gives 3."""
    cap = step_cap(pd.read_csv(BENCH_CSV), 128)
    passed, failed, wide = tmp_path / "passed", tmp_path / "failed", tmp_path / "wide"
    write_pilot(passed, 128, 400, 5000)
    write_pilot(failed, 128, 400, 0)
    write_pilot(wide, 128, cap + 200, 5000)
    common = ["--bench-csv", str(BENCH_CSV), "--pilot-root"]
    assert choose_steps_script.main(["summarize", *common, str(passed)]) == 0
    summary = json.loads((passed / "pilot_summary.json").read_text(encoding="utf-8"))
    assert summary["chosen"] == {"d_model": 128, "steps": 600, "cap_binds": False}
    assert summary["gate"]["passed"]
    assert choose_steps_script.main(["summarize", *common, str(failed)]) == 1
    assert choose_steps_script.main(["summarize", *common, str(wide)]) == 3
    assert not (wide / "pilot_summary.json").exists()
    assert choose_steps_script.main(["summarize", *common, str(tmp_path / "empty")]) == 1


def test_task_b_config_matches_pilot_summary() -> None:
    """`configs/task_b.yaml` uses the chosen steps and width of the committed Pilot_Summary."""
    if not PILOT_SUMMARY.exists():
        pytest.skip("results/task_b_pilot/pilot_summary.json does not exist until the Pilot")
    if not TASK_B_CONFIG.exists():
        pytest.skip("configs/task_b.yaml is added with the Task B training loop")
    chosen = json.loads(PILOT_SUMMARY.read_text(encoding="utf-8"))["chosen"]
    config = yaml.safe_load(TASK_B_CONFIG.read_text(encoding="utf-8"))
    assert (config["steps"], config["d_model"]) == (chosen["steps"], chosen["d_model"])


@pytest.mark.parametrize(
    ("name", "d_model"), [("task_b_pilot.yaml", 128), ("task_b_pilot_d64.yaml", 64)]
)
def test_pilot_configs_use_the_pilot_length(name: str, d_model: int) -> None:
    """Validates: Requirement 9.2. Pilot configs run `pilot_steps(step_cap(bench, d))` steps."""
    config = load_config(ROOT / "configs" / name)
    expected = pilot_steps(step_cap(pd.read_csv(BENCH_CSV), d_model))
    assert (config.steps, config.d_model) == (expected, d_model), name
    assert (config.schedule, config.warmup_steps) == ("warmup_constant", 200), name


def test_long_pilot_config_differs_only_in_steps() -> None:
    """Requirement 16.2: the Diagnostic_Pilot config is the Pilot config with 12,000 steps."""
    configs = ROOT / "configs"
    short = yaml.safe_load((configs / "task_b_pilot.yaml").read_text(encoding="utf-8"))
    long = yaml.safe_load((configs / "task_b_pilot_long.yaml").read_text(encoding="utf-8"))
    assert long["steps"] == 12_000
    assert set(long) == set(short)
    assert {key for key in short if short[key] != long[key]} == {"steps"}


def test_step_cap_on_committed_bench() -> None:
    """The committed bench CSV gives a positive multiple of 200 at d 128 and d 64."""
    bench = pd.read_csv(BENCH_CSV)
    for d in (128, 64):
        cap = step_cap(bench, d)
        assert cap > 0 and cap % 200 == 0, f"d {d}, cap {cap}"

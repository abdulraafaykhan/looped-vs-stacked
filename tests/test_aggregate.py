"""Tests for the Task B main-grid aggregator, on synthetic records under tmp_path."""

import json
import random
import statistics
from pathlib import Path

import pandas as pd
import pytest

from looped_vs_stacked.aggregate import (
    HOP_FIELDS,
    HOPS,
    AggregationError,
    ExpectedRun,
    check_records,
    coverage_frame,
    expected_runs,
    load_records,
    per_hop_frame,
    per_seed_frame,
)
from looped_vs_stacked.metrics import CHANCE_TASK_B, per_hop_summary
from looped_vs_stacked.models import MODEL_GRID

PLAN = Path(__file__).resolve().parents[1] / "configs" / "plans" / "main.yaml"
EVAL_PER_HOP = 5000
# Parameters of one layer and of the embedder and head, and FLOPs of one layer pass, at
# d = 128 (from the pilot records); the synthetic counts only need to be fixed per model.
LAYER_PARAMS = 196864
OUTSIDE_PARAMS = 26240
LAYER_FLOPS = 6879061

COPIED_FIELDS = {
    "lr": ("hparams", "lr"),
    "steps": ("hparams", "steps"),
    "d_model": ("hparams", "d_model"),
    "val_in_range": ("val", "in_range_mean"),
    "best_step": ("best_step",),
    "steps_to_90": ("steps_to_90",),
    "diverged": ("diverged",),
    "diverged_step": ("diverged_step",),
    "loss_spikes": ("loss_spikes",),
    "params_block": ("parameters", "block"),
    "params_total": ("parameters", "total"),
    "flops_forward_per_example": ("flops", "forward_per_example"),
    "train_seconds": ("wall_clock", "train_seconds"),
    "inference_seconds_per_1000": ("wall_clock", "inference_seconds_per_1000"),
    "under_load": ("wall_clock", "under_load"),
    "git_commit": ("environment", "git_commit"),
    "git_dirty": ("environment", "git_dirty"),
}

READ_FIELDS = [
    "role",
    "hparams.lr",
    "hparams.steps",
    "hparams.d_model",
    "hparams.batch_size",
    "hparams.warmup_steps",
    "hparams.schedule",
    "hparams.input_injection",
    "config.eval_per_hop",
    "parameters.block",
    "parameters.total",
    "flops.forward_per_example",
    "wall_clock.train_seconds",
    "wall_clock.inference_seconds_per_1000",
    "wall_clock.under_load",
    "environment.git_commit",
    "environment.git_dirty",
    "best_step",
    "steps_to_90",
    "diverged",
    "diverged_step",
    "loss_spikes",
    "val.in_range_mean",
    "test.in_range_mean",
    "test.out_of_range_mean",
    *[f"test.per_hop.{k}.{name}" for k in HOPS for name in HOP_FIELDS],
    *[f"val.per_hop.{k}.accuracy" for k in HOPS],
]


def _per_hop_block(rng: random.Random) -> dict:
    # Counts of 0 and n are drawn often, so accuracies of exactly 0 and 1 are covered.
    counts = {
        k: (rng.choice((0, EVAL_PER_HOP, rng.randint(0, EVAL_PER_HOP))), EVAL_PER_HOP) for k in HOPS
    }
    summary = per_hop_summary(counts)
    summary["per_hop"] = {str(k): value for k, value in summary["per_hop"].items()}
    return summary


def fake_final_record(model: str, seed: int, rng: random.Random, **overrides: object) -> dict:
    """Return a final-Run record with the field layout of the real pilot record plus `test`.

    Settings are fixed, parameters and FLOPs depend on the model only, and accuracies,
    training outcomes and timings are drawn from `rng`. `overrides` replace top-level
    fields.
    """
    layers, loops = MODEL_GRID[model]
    config = {
        "task": "task_b",
        "d_model": 128,
        "n_heads": 4,
        "steps": 4600,
        "warmup_steps": 200,
        "schedule": "warmup_constant",
        "batch_size": 128,
        "weight_decay": 0.1,
        "grad_clip": 1.0,
        "eval_every": 200,
        "eval_per_hop": EVAL_PER_HOP,
        "val_fast_per_hop": 1000,
        "eval_batch_size": 1000,
    }
    diverged_step = rng.choice((None, None, rng.randrange(1, 4600)))
    forward = LAYER_FLOPS * layers * loops
    record = {
        "schema_version": 1,
        "task": "task_b",
        "task_dir": "task_b",
        "role": "final",
        "model": model,
        "variant": "fixed",
        "variant_dir": "fixed",
        "seed": seed,
        "config_path": "configs/task_b.yaml",
        "config": config,
        "environment": {
            "git_commit": f"{rng.getrandbits(160):040x}",
            "git_dirty": rng.choice((False, True, "unknown")),
            "python": "3.12.13",
            "torch": "2.16.0+cpu",
            "numpy": "2.6.0",
            "platform": "Windows-11-10.0.26200-SP0",
        },
        "device": "cpu",
        "threads": 1,
        "hparams": {
            "lr": rng.choice((0.0003, 0.001, 0.003)),
            "weight_decay": 0.1,
            "steps": 4600,
            "warmup_steps": 200,
            "schedule": "warmup_constant",
            "batch_size": 128,
            "d_model": 128,
            "n_heads": 4,
            "input_injection": True,
        },
        "parameters": {
            "block": LAYER_PARAMS * layers,
            "total": LAYER_PARAMS * layers + OUTSIDE_PARAMS,
        },
        "flops": {
            "forward_per_example": forward,
            "counted_forward_per_example": forward,
            "train_flops_estimate": 3 * forward * 128 * 4600,
        },
        "wall_clock": {
            "train_seconds": rng.uniform(500.0, 5000.0),
            "eval_seconds": rng.uniform(50.0, 300.0),
            "total_seconds": rng.uniform(600.0, 6000.0),
            "inference_seconds_per_1000": rng.uniform(0.1, 3.0),
            "under_load": rng.random() < 0.8,
            "validation_seconds": rng.uniform(40.0, 200.0),
            "final_eval_seconds": rng.uniform(10.0, 100.0),
        },
        "data": {
            "n_nodes": 64,
            "n_edges": 16,
            "train_hops": [1, 2, 3, 4, 5, 6],
            "eval_hops": list(HOPS),
            "val_seed": 1000001,
            "test_seed": 2000002,
            "eval_per_hop": EVAL_PER_HOP,
            "val_fast_per_hop": 1000,
        },
        "steps_run": 4600 if diverged_step is None else diverged_step,
        "stop_reason": "max_steps" if diverged_step is None else "diverged",
        "val_curve": [[step, rng.random()] for step in range(200, 4601, 200)],
        "best_step": rng.randrange(200, 4601, 200),
        "best_val_fast_accuracy": rng.random(),
        "steps_to_90": rng.choice((None, rng.randrange(200, 4601, 200))),
        "diverged": diverged_step is not None,
        "diverged_step": diverged_step,
        "loss_spikes": rng.choice((0, 0, rng.randint(1, 5))),
        "val": _per_hop_block(rng),
        "test": _per_hop_block(rng),
        "chance_accuracy": CHANCE_TASK_B,
    }
    record.update(overrides)
    return record


def write_record(results_dir: Path, record: dict, variant: str = "fixed") -> Path:
    path = (
        results_dir / "task_b" / record["model"] / variant / f"seed_{record['seed']}"
    ) / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def _delete(record: dict, dotted: str) -> None:
    *parents, last = dotted.split(".")
    target = record
    for key in parents:
        target = target[key]
    del target[last]


def _cell(value: object) -> object:
    """Turn the empty cell of a nullable column into None, for comparison with JSON null."""
    return None if value is pd.NA or (isinstance(value, float) and value != value) else value


@pytest.fixture(scope="module")
def expected() -> list[ExpectedRun]:
    return expected_runs(PLAN)


# Feature: m4-main-grid, Property 1: Loading is a round trip of the records
def test_loading_is_a_round_trip(tmp_path: Path, expected: list[ExpectedRun]) -> None:
    """Validates: Requirements 1.2, 1.3, 2.4, 4.3."""
    rng = random.Random(1)
    for i in range(100):
        results = tmp_path / f"iter_{i}"
        chosen = rng.sample(expected, rng.randint(0, 5))
        paths = {
            run: write_record(results, fake_final_record(run.model, run.seed, rng))
            for run in chosen
        }
        present, extras = load_records(results, expected)
        check_records(present, results)
        drawn = sorted((run.model, run.seed) for run in chosen)
        assert set(present) == set(chosen), f"iteration {i}, runs {drawn}"
        assert extras == [], f"iteration {i}, runs {drawn}"

        on_disk = {run: json.loads(path.read_text(encoding="utf-8")) for run, path in paths.items()}
        per_hop = per_hop_frame(present).set_index(["model", "variant", "seed", "hop"])
        assert len(per_hop) == 12 * len(chosen), f"iteration {i}, runs {drawn}"
        assert per_hop.index.is_unique, f"iteration {i}, runs {drawn}"
        for run, record in on_disk.items():
            for k in HOPS:
                row = per_hop.loc[(run.model, run.variant, run.seed, k)]
                where = f"iteration {i}, run {run}, hop {k}"
                for name in HOP_FIELDS:
                    assert row[name] == record["test"]["per_hop"][str(k)][name], where
                assert row["val_accuracy"] == record["val"]["per_hop"][str(k)]["accuracy"], where
                assert row["in_range"] == (k <= 6), where
                assert row["chance"] == CHANCE_TASK_B, where

        per_seed = per_seed_frame(present).set_index(["model", "variant", "seed"])
        assert len(per_seed) == len(chosen), f"iteration {i}, runs {drawn}"
        for run, record in on_disk.items():
            row = per_seed.loc[(run.model, run.variant, run.seed)]
            for column, field in COPIED_FIELDS.items():
                value = record
                for key in field:
                    value = value[key]
                assert _cell(row[column]) == value, f"iteration {i}, run {run}, {column}"
            steps_to_90 = record["steps_to_90"]
            flops_to_90 = None
            if steps_to_90 is not None:
                flops_to_90 = 3 * record["flops"]["forward_per_example"] * 128 * steps_to_90
            assert _cell(row["train_flops_to_90"]) == flops_to_90, f"iteration {i}, run {run}"


# Feature: m4-main-grid, Property 2: Range means and gap follow their formulas
def test_range_means_and_gap_follow_their_formulas(expected: list[ExpectedRun]) -> None:
    """Validates: Requirements 2.1."""
    rng = random.Random(2)
    for i in range(100):
        run = rng.choice(expected)
        record = fake_final_record(run.model, run.seed, rng)
        accuracies = {k: record["test"]["per_hop"][str(k)]["accuracy"] for k in HOPS}
        in_range = statistics.fmean(accuracies[k] for k in range(1, 7))
        out_of_range = statistics.fmean(accuracies[k] for k in range(7, 13))
        row = per_seed_frame({run: record}).iloc[0]
        where = f"iteration {i}, run {run}, accuracies {accuracies}"
        assert abs(row["in_range"] - in_range) <= 1e-12, where
        assert abs(row["out_of_range"] - out_of_range) <= 1e-12, where
        assert abs(row["gap"] - (in_range - out_of_range)) <= 1e-12, where


# Feature: m4-main-grid, Property 8: Malformed records are rejected
def test_malformed_records_are_rejected(tmp_path: Path, expected: list[ExpectedRun]) -> None:
    """Validates: Requirements 1.4."""
    rng = random.Random(8)
    hop_keys = [f"test.per_hop.{k}" for k in HOPS]
    for i in range(100):
        results = tmp_path / f"iter_{i}"
        runs = rng.sample(expected, rng.randint(1, 3))
        records = [fake_final_record(run.model, run.seed, rng) for run in runs]
        broken = rng.randrange(len(records))
        kind = rng.choice(("field", "field", "hop key", "role", "injection"))
        if kind == "field":
            field = rng.choice(READ_FIELDS)
            _delete(records[broken], field)
        elif kind == "hop key":
            dotted = rng.choice(hop_keys)
            _delete(records[broken], dotted)
            field = "test.per_hop"
        elif kind == "role":
            records[broken]["role"] = "tuning"
            field = "role"
        else:
            records[broken]["hparams"]["input_injection"] = False
            field = "hparams.input_injection"
        paths = [write_record(results, record) for record in records]
        present, _ = load_records(results, expected)
        with pytest.raises(AggregationError) as error:
            check_records(present, results)
        where = f"iteration {i}, runs {runs}, broken {runs[broken]}, {kind} {field}"
        assert str(paths[broken]) in str(error.value), where
        assert field in str(error.value), where


def test_expected_runs_reads_final_grid_in_plan_order(expected: list[ExpectedRun]) -> None:
    assert len(expected) == 35
    assert expected == [
        ExpectedRun(model, "fixed", seed) for model in MODEL_GRID for seed in range(5)
    ]


def test_plan_without_final_grid_raises(tmp_path: Path) -> None:
    plan = tmp_path / "plan.yaml"
    plan.write_text(
        "processes: 5\n"
        "threads: 1\n"
        "stages:\n"
        "  - name: tune_grid\n"
        "    kind: task_b\n"
        "    role: tuning\n"
        "    config: configs/task_b.yaml\n"
        "    models: [6x1]\n"
        "    variant: fixed\n"
        "    lrs: [0.001]\n"
        "    seeds: [1000]\n",
        encoding="utf-8",
    )
    with pytest.raises(AggregationError, match="final_grid"):
        expected_runs(plan)


def test_mixed_steps_raise_naming_field_and_files(
    tmp_path: Path, expected: list[ExpectedRun]
) -> None:
    rng = random.Random(0)
    first = write_record(tmp_path, fake_final_record("6x1", 0, rng))
    other = fake_final_record("1x6", 0, rng)
    other["hparams"]["steps"] = 3000
    second = write_record(tmp_path, other)
    present, _ = load_records(tmp_path, expected)
    with pytest.raises(AggregationError) as error:
        check_records(present, tmp_path)
    message = str(error.value)
    for part in ("hparams.steps", "4600", "3000", str(first), str(second)):
        assert part in message


def test_block_parameters_differing_within_a_model_raise(
    tmp_path: Path, expected: list[ExpectedRun]
) -> None:
    rng = random.Random(0)
    write_record(tmp_path, fake_final_record("6x1", 0, rng))
    other = fake_final_record("6x1", 1, rng)
    other["parameters"]["block"] += 1
    write_record(tmp_path, other)
    present, _ = load_records(tmp_path, expected)
    with pytest.raises(AggregationError) as error:
        check_records(present, tmp_path)
    assert "6x1" in str(error.value)
    assert "parameters.block" in str(error.value)


def test_extra_fixed_seed_is_reported_and_not_loaded(
    tmp_path: Path, expected: list[ExpectedRun]
) -> None:
    rng = random.Random(0)
    write_record(tmp_path, fake_final_record("6x1", 0, rng))
    extra = write_record(tmp_path, fake_final_record("6x1", 7, rng))
    # A later-stage Variant lives in the same tree and is neither loaded nor an extra.
    write_record(tmp_path, fake_final_record("1x6", 0, rng), variant="random")
    present, extras = load_records(tmp_path, expected)
    assert list(present) == [ExpectedRun("6x1", "fixed", 0)]
    assert extras == [extra]


def test_coverage_marks_a_removed_record_missing(
    tmp_path: Path, expected: list[ExpectedRun]
) -> None:
    rng = random.Random(0)
    paths = {
        run: write_record(tmp_path, fake_final_record(run.model, run.seed, rng)) for run in expected
    }
    removed = ExpectedRun("2x3", "fixed", 3)
    paths[removed].unlink()
    present, _ = load_records(tmp_path, expected)
    check_records(present, tmp_path)
    coverage = coverage_frame(expected, present)
    assert len(coverage) == 35
    missing = coverage[coverage["status"] == "missing"]
    assert list(zip(missing["model"], missing["seed"], strict=True)) == [("2x3", 3)]
    assert set(coverage["status"]) == {"present", "missing"}
    for frame in (per_hop_frame(present), per_seed_frame(present)):
        rows = frame[(frame["model"] == "2x3") & (frame["seed"] == 3)]
        assert rows.empty

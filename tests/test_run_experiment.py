"""Tests for `scripts/run_experiment.py`: the Smoke_Test and the script's input handling.

Every test writes its configs, results and logs under pytest's `tmp_path`, so no test
leaves files in the repository (Requirements 5.10, 7.3 to 7.6, 8.1, 8.4, 9, 12.1).
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest
import torch
import yaml

from looped_vs_stacked.run_config import load_task_a_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_experiment.py"
_spec = importlib.util.spec_from_file_location("run_experiment", SCRIPT)
run_experiment = importlib.util.module_from_spec(_spec)
sys.modules["run_experiment"] = run_experiment
_spec.loader.exec_module(run_experiment)

SMOKE_CONFIG = {
    "task": "task_a",
    "model": "1x1",
    "variant": "smoke",
    "d_model": 16,
    "n_heads": 2,
    "input_injection": True,
    "modulus": 113,
    "train_fraction": 0.3,
    "lr": 0.001,
    "weight_decay": 1.0,
    "grad_clip": 1.0,
    "max_steps": 30,
    "eval_every": 10,
    "stop_when_grokked": True,
    "threads": 1,
    "device": "cpu",
}

RECORD_KEYS = {
    "schema_version",
    "task",
    "model",
    "variant",
    "seed",
    "config_path",
    "config",
    "environment",
    "device",
    "threads",
    "parameters",
    "flops",
    "wall_clock",
    "data",
    "steps_run",
    "stop_reason",
    "history",
    "final",
    "grokking",
    "chance_accuracy",
}
NESTED_KEYS = {
    "environment": {"git_commit", "git_dirty", "python", "torch", "numpy", "platform"},
    "parameters": {"block", "total"},
    "flops": {"forward_per_example", "train_flops_estimate"},
    "wall_clock": {
        "train_seconds",
        "eval_seconds",
        "total_seconds",
        "inference_seconds_per_1000",
        "under_load",
    },
    "data": {"modulus", "train_fraction", "n_train", "n_test"},
    "final": {"step", "train", "test"},
    "grokking": {"threshold", "train_step", "test_step", "delay", "grokked"},
}
EVAL_KEYS = {"correct", "total", "accuracy", "loss", "wilson_95"}
SHIPPED = (
    "task_a_1x1.yaml",
    "task_a_1x6.yaml",
    "task_a_1x1_frac50.yaml",
    "task_a_1x6_frac50.yaml",
    "task_a_sanity.yaml",
)


@pytest.fixture(autouse=True)
def restore_threads():
    # main() sets the PyTorch thread count of the whole pytest process; later tests
    # would otherwise run with one thread.
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    path = tmp_path / f"config_{overrides.get('model', 'base')}.yaml"
    path.write_text(yaml.safe_dump({**SMOKE_CONFIG, **overrides}), encoding="utf-8")
    return path


def _argv(tmp_path: Path, config: Path, *extra: str) -> list[str]:
    return [
        "--config",
        str(config),
        "--seed",
        "0",
        "--results-dir",
        str(tmp_path / "results"),
        "--logs-dir",
        str(tmp_path / "logs"),
        *extra,
    ]


def _run_dir(root: Path, model: str) -> Path:
    return root / "task_a" / model / "smoke" / "seed_0"


def test_smoke_runs_both_models_end_to_end(tmp_path):
    """Requirements 9.1 to 9.3: a tiny run of 1x1 and 1x6 writes a full record and log."""
    start = time.perf_counter()
    for model in ("1x1", "1x6"):
        config = _write_config(tmp_path, model=model)
        assert run_experiment.main(_argv(tmp_path, config)) == 0
    elapsed = time.perf_counter() - start

    for model in ("1x1", "1x6"):
        metrics = _run_dir(tmp_path / "results", model) / "metrics.json"
        assert metrics.exists(), metrics
        record = json.loads(metrics.read_text(encoding="utf-8"))
        assert set(record) == RECORD_KEYS, model
        for key, expected in NESTED_KEYS.items():
            assert set(record[key]) == expected, (model, key)
        assert set(record["final"]["train"]) == EVAL_KEYS, model
        assert set(record["final"]["test"]) == EVAL_KEYS, model
        assert record["history"]["step"][-1] == record["steps_run"], model
        assert record["final"]["step"] == record["steps_run"], model
        assert record["chance_accuracy"] == 1 / 113, model
        assert (_run_dir(tmp_path / "logs", model) / "train_log.csv").exists(), model
    assert elapsed < 60, f"smoke test took {elapsed:.1f} s"


def test_existing_record_is_skipped(tmp_path, monkeypatch, capsys):
    """Requirement 8.4: an existing metrics.json means nothing is trained."""
    metrics = _run_dir(tmp_path / "results", "1x1") / "metrics.json"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("{}", encoding="utf-8")

    def fail(*_args: object) -> None:
        raise RuntimeError("train_task_a must not run")

    monkeypatch.setattr(run_experiment, "train_task_a", fail)
    assert run_experiment.main(_argv(tmp_path, _write_config(tmp_path))) == 0
    assert str(metrics) in capsys.readouterr().out


@pytest.mark.parametrize(
    ("overrides", "extra"),
    [
        ({"lr": "1e-3"}, ()),
        ({"variant": "Bad-Name"}, ()),
        ({}, ("--threads", str((os.cpu_count() or 1) + 1))),
        ({}, ("--threads", "0")),
    ],
)
def test_bad_input_exits_2_before_writing(tmp_path, overrides, extra):
    """Requirements 7.4 and 7.5: bad config or thread count exit 2 and write nothing."""
    config = _write_config(tmp_path, **overrides)
    with pytest.raises(SystemExit) as info:
        run_experiment.main(_argv(tmp_path, config, *extra))
    assert info.value.code == 2
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "logs").exists()


def test_cuda_without_cuda_exits_2(tmp_path, monkeypatch, capsys):
    """Requirement 5.10: device cuda without CUDA exits 2 and names the device."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = _write_config(tmp_path, device="cuda")
    with pytest.raises(SystemExit) as info:
        run_experiment.main(_argv(tmp_path, config))
    assert info.value.code == 2
    assert "cuda" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_threads_option_sets_torch_threads(tmp_path, monkeypatch):
    """Requirements 7.3 and 7.5: `--threads` overrides the config value."""
    calls: list[int] = []
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    threads = min(2, os.cpu_count() or 1)
    config = _write_config(tmp_path, max_steps=2, eval_every=1)
    assert run_experiment.main(_argv(tmp_path, config, "--threads", str(threads))) == 0
    assert calls == [threads]


def test_shipped_configs_load():
    """Requirements 7.6 and 12.1: all five configs load; the sanity config has its values."""
    configs = {name: load_task_a_config(REPO_ROOT / "configs" / name) for name in SHIPPED}
    sanity = configs["task_a_sanity.yaml"]
    assert (sanity.model, sanity.variant, sanity.d_model) == ("1x1", "sanity", 128)
    assert (sanity.train_fraction, sanity.max_steps, sanity.eval_every) == (0.3, 2000, 50)
    assert sanity.threads == 5
    assert sanity.stop_when_grokked is False
    for name, config in configs.items():
        assert config.lr == 0.001, name
        assert config.weight_decay == 1.0, name
        assert config.modulus == 113, name

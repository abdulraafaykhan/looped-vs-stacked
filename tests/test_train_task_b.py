"""Tests for the Task B training loop and its wiring into `scripts/run_experiment.py`."""

import csv
import dataclasses
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from looped_vs_stacked import train as train_module
from looped_vs_stacked.data.pointer import TEST_SEED
from looped_vs_stacked.eval import answer_loss
from looped_vs_stacked.loops import loop_range
from looped_vs_stacked.run_config import TaskBRun, load_config
from looped_vs_stacked.train import (
    TASK_B_LOG_COLUMNS,
    build_task_b_model,
    in_range_accuracy,
    lr_multiplier,
    per_hop_accuracies,
    train_task_b,
    validation_steps,
)

ROOT = Path(__file__).resolve().parents[1]
TINY_PATH = ROOT / "configs" / "task_b_tiny.yaml"
TINY = load_config(TINY_PATH)
SHORT = dataclasses.replace(TINY, steps=6, warmup_steps=2, eval_every=3)

_spec = importlib.util.spec_from_file_location(
    "run_experiment_task_b", ROOT / "scripts" / "run_experiment.py"
)
run_experiment = importlib.util.module_from_spec(_spec)
sys.modules["run_experiment_task_b"] = run_experiment
_spec.loader.exec_module(run_experiment)

M2_KEYS = {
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
    "chance_accuracy",
}
TASK_B_KEYS = {
    "task_dir",
    "role",
    "variant_dir",
    "hparams",
    "val_curve",
    "val_curve_per_hop",
    "best_step",
    "best_val_fast_accuracy",
    "steps_to_90",
    "diverged",
    "diverged_step",
    "loss_spikes",
    "val",
}
NESTED_KEYS = {
    "environment": {"git_commit", "git_dirty", "python", "torch", "numpy", "platform"},
    "parameters": {"block", "total"},
    "flops": {"forward_per_example", "counted_forward_per_example", "train_flops_estimate"},
    "wall_clock": {
        "train_seconds",
        "eval_seconds",
        "total_seconds",
        "inference_seconds_per_1000",
        "under_load",
        "validation_seconds",
        "final_eval_seconds",
    },
    "hparams": {
        "lr",
        "weight_decay",
        "steps",
        "warmup_steps",
        "schedule",
        "batch_size",
        "d_model",
        "n_heads",
        "input_injection",
    },
}
SUMMARY_KEYS = {"per_hop", "in_range_mean", "out_of_range_mean", "chance"}
HOP_KEYS = {"correct", "n", "accuracy", "wilson_low", "wilson_high"}


@pytest.fixture(autouse=True)
def restore_threads():
    # main() sets the PyTorch thread count of the whole pytest process; later tests
    # would otherwise run with one thread.
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _argv(tmp_path: Path, model: str, variant: str, role: str, seed: int, lr: str) -> list[str]:
    return [
        "--config",
        str(TINY_PATH),
        "--model",
        model,
        "--variant",
        variant,
        "--lr",
        lr,
        "--seed",
        str(seed),
        "--role",
        role,
        "--threads",
        "1",
        "--results-dir",
        str(tmp_path / "results"),
        "--logs-dir",
        str(tmp_path / "logs"),
    ]


def _read_record(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_log(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Feature: m3-pointer-chasing, Property 7: Learning-rate schedules have the documented shape
def test_lr_multiplier_shape() -> None:
    """Validates: Requirements 6.3, 6.4."""
    rng = random.Random(7)
    warmup = 200
    for i in range(100):
        total = rng.randint(201, 20_000)
        cosine = [lr_multiplier(t, total, warmup, "warmup_cosine") for t in range(total)]
        constant = [lr_multiplier(t, total, warmup, "warmup_constant") for t in range(total)]
        info = f"iteration {i}, S {total}"
        assert all(0.0 <= m <= 1.0 for m in cosine), info
        for t in range(warmup):
            assert cosine[t] == constant[t] == (t + 1) / warmup, f"{info}, t {t}"
        rises = [t for t in range(warmup - 1, total - 1) if cosine[t + 1] > cosine[t]]
        assert not rises, f"{info}, cosine rises after t {rises[:1]}"
        assert cosine[total - 1] == 0.0, f"{info}, last value {cosine[total - 1]}"
        assert all(m == 1.0 for m in constant[warmup - 1 :]), info


def test_lr_multiplier_rejects_bad_settings() -> None:
    with pytest.raises(ValueError, match="200"):
        lr_multiplier(0, 200, 200, "warmup_cosine")
    with pytest.raises(ValueError, match="linear"):
        lr_multiplier(0, 400, 200, "linear")


# Feature: m3-pointer-chasing, Property 8: Validation happens at multiples of the interval and at the last step  # noqa: E501
def test_validation_steps_definition() -> None:
    """Validates: Requirements 7.1."""
    rng = random.Random(8)
    for i in range(100):
        total, every = rng.randint(1, 20_000), rng.randint(1, 500)
        info = f"iteration {i}, S {total}, interval {every}"
        steps = validation_steps(total, every)
        assert all(a < b for a, b in zip(steps, steps[1:], strict=False)), info
        expected = [s for s in range(1, total + 1) if s % every == 0 or s == total]
        assert steps == expected, info


# Feature: m3-pointer-chasing, Property 17: The per-hop curve agrees with the pooled curve
def test_per_hop_accuracies_agree_with_pooled_accuracy() -> None:
    """Validates: Requirements 16.4."""
    rng = random.Random(17)
    for i in range(100):
        n = rng.randint(1, 500)
        hops = sorted(rng.sample(range(1, 7), rng.randint(1, 6)))
        counts = {k: (rng.randint(0, n), n) for k in hops}
        info = f"iteration {i}, n {n}, counts {counts}"
        accuracies = per_hop_accuracies(counts)
        assert list(accuracies) == [str(k) for k in hops], info
        for k in hops:
            assert accuracies[str(k)] == counts[k][0] / n, info
        mean = sum(accuracies.values()) / len(accuracies)
        assert abs(mean - in_range_accuracy(counts)) <= 1e-12, info


def test_smoke_run_writes_full_record(tmp_path: Path) -> None:
    """Requirements 1.2, 5.2, 8.5, 8.6, 14.4: a tiny final Run writes every field."""
    start = time.perf_counter()
    assert run_experiment.main(_argv(tmp_path, "1x6", "fixed", "final", 0, "0.001")) == 0
    elapsed = time.perf_counter() - start

    folder = Path("task_b", "1x6", "fixed", "seed_0")
    record = _read_record(tmp_path / "results" / folder / "metrics.json")
    assert set(record) == M2_KEYS | TASK_B_KEYS | {"test"}
    for key, expected in NESTED_KEYS.items():
        assert set(record[key]) == expected, key
    for name in ("val", "test"):
        assert set(record[name]) == SUMMARY_KEYS, name
        assert set(record[name]["per_hop"]) == {str(k) for k in range(1, 13)}, name
        for k, hop in record[name]["per_hop"].items():
            assert set(hop) == HOP_KEYS, (name, k)
            assert hop["n"] == TINY.eval_per_hop, (name, k)
    assert (record["task"], record["task_dir"], record["role"]) == ("task_b", "task_b", "final")
    assert record["steps_run"] == TINY.steps
    assert [step for step, _ in record["val_curve"]] == [10, 20]
    accuracies = [accuracy for _, accuracy in record["val_curve"]]
    first_best = record["val_curve"][accuracies.index(max(accuracies))]
    assert [record["best_step"], record["best_val_fast_accuracy"]] == first_best
    per_hop_curve = record["val_curve_per_hop"]
    assert [entry["step"] for entry in per_hop_curve] == [10, 20]
    for entry, (step, pooled) in zip(per_hop_curve, record["val_curve"], strict=True):
        assert list(entry["accuracy"]) == [str(k) for k in range(1, 7)], step
        mean = sum(entry["accuracy"].values()) / len(entry["accuracy"])
        assert abs(mean - pooled) <= 1e-12, (step, mean, pooled)
    assert record["diverged"] is False and record["diverged_step"] is None
    d = TINY.d_model
    assert record["parameters"]["block"] == 12 * d * d + 2 * d
    assert record["parameters"]["total"] == 140 * d + 12 * d * d + 2 * d + d + 64 * d
    assert record["chance_accuracy"] == 1 / 64
    assert record["hparams"]["lr"] == 0.001
    assert record["hparams"]["input_injection"] is True
    log = _read_log(tmp_path / "logs" / folder / "train_log.csv")
    assert tuple(log[0]) == TASK_B_LOG_COLUMNS
    assert len(log) == TINY.steps
    assert elapsed < 60, f"smoke run took {elapsed:.1f} s"


def test_tuning_role_never_builds_the_test_set(tmp_path: Path, monkeypatch) -> None:
    """Requirement 7.5: a tuning Run writes no `test` key and never builds the Test_Set."""
    real = train_module.make_eval_set

    def guarded(seed: int, *args: object, **kwargs: object):
        if seed == TEST_SEED:
            raise AssertionError("the Test_Set was built in a tuning Run")
        return real(seed, *args, **kwargs)

    monkeypatch.setattr(train_module, "make_eval_set", guarded)
    assert run_experiment.main(_argv(tmp_path, "1x1", "fixed", "tuning", 1000, "0.001")) == 0
    path = tmp_path / "results" / "task_b_tuning" / "1x1" / "fixed_lr1e-03" / "seed_1000"
    record = _read_record(path / "metrics.json")
    assert "test" not in record
    assert record["variant_dir"] == "fixed_lr1e-03"


def test_loss_ignores_edge_positions() -> None:
    """Requirements 4.5, 6.2: new logits at positions 0 to 15 leave the loss unchanged."""
    generator = torch.Generator().manual_seed(45)
    logits = torch.randn(32, 17, 64, generator=generator)
    labels = torch.randint(0, 64, (32,), generator=generator)
    changed = logits.clone()
    changed[:, :16] = torch.randn(32, 16, 64, generator=generator)
    assert torch.equal(answer_loss(changed, labels), answer_loss(logits, labels))
    assert torch.equal(answer_loss(logits, labels), F.cross_entropy(logits[:, 16], labels))


def test_noinj_turns_injection_off() -> None:
    """Requirement 6.6: only the `noinj` Variant builds `input_injection = False`."""
    variants = ("fixed", "random", "noinj")
    flags = {v: build_task_b_model(TINY, "1x6", v).config.input_injection for v in variants}
    assert flags == {"fixed": True, "random": True, "noinj": False}


def test_random_variant_draws_from_loop_range(tmp_path: Path, monkeypatch) -> None:
    """Requirement 6.5: loop counts come from `loop_range(L0)`; validation runs at L0."""
    draws: list[int] = []
    eval_loops: list[int] = []
    real_draw, real_eval = train_module.draw_loops, train_module.evaluate_pointer

    def recording_draw(l0: int, generator: torch.Generator) -> int:
        draws.append(real_draw(l0, generator))
        return draws[-1]

    def recording_eval(model, data, n_loops, batch_size):
        eval_loops.append(n_loops)
        return real_eval(model, data, n_loops, batch_size)

    monkeypatch.setattr(train_module, "draw_loops", recording_draw)
    monkeypatch.setattr(train_module, "evaluate_pointer", recording_eval)
    run = TaskBRun(model="1x6", variant="random", lr=0.001, seed=3, role="final")
    train_task_b(TINY, run, tmp_path / "log.csv")
    assert len(draws) == TINY.steps
    assert set(draws) <= set(loop_range(6)), draws
    assert eval_loops == [6] * len(eval_loops) and len(eval_loops) == 4
    logged = [int(row["n_loops"]) for row in _read_log(tmp_path / "log.csv")]
    assert logged == draws


def test_same_seed_gives_same_batches_for_two_models(tmp_path: Path, monkeypatch) -> None:
    """Requirement 6.7: two models with one seed receive identical training batches."""
    batches: list = []
    real = train_module.sample_train_batch

    def recording(batch_size: int, generator: torch.Generator):
        batches.append(real(batch_size, generator))
        return batches[-1]

    monkeypatch.setattr(train_module, "sample_train_batch", recording)
    for model in ("6x1", "1x6"):
        run = TaskBRun(model=model, variant="fixed", lr=0.001, seed=4, role="tuning")
        train_task_b(SHORT, run, tmp_path / f"{model}.csv")
    first, second = batches[: SHORT.steps], batches[SHORT.steps :]
    for step, (a, b) in enumerate(zip(first, second, strict=True)):
        for name in ("edge_src", "edge_dst", "start", "hops", "target"):
            assert torch.equal(getattr(a, name), getattr(b, name)), (step, name)


def test_non_finite_loss_marks_divergence(tmp_path: Path, monkeypatch) -> None:
    """Requirement 6.8: a non-finite loss stops training and still writes the record."""
    calls: list[int] = []

    def nan_at_call_3(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 3:
            return torch.tensor(float("nan"))
        return answer_loss(logits, labels)

    monkeypatch.setattr(train_module, "answer_loss", nan_at_call_3)
    assert run_experiment.main(_argv(tmp_path, "1x1", "fixed", "final", 0, "1000000")) == 0
    folder = tmp_path / "results" / "task_b" / "1x1" / "fixed" / "seed_0"
    record = _read_record(folder / "metrics.json")
    assert record["diverged"] is True
    assert record["stop_reason"] == "diverged"
    assert record["diverged_step"] <= 3
    assert record["diverged_step"] == record["steps_run"] + 1
    assert record["val_curve"] == [] and record["best_step"] == 0
    assert record["best_val_fast_accuracy"] is None
    assert "test" in record


def test_gradient_norm_is_clipped(tmp_path: Path, monkeypatch) -> None:
    """Requirement 6.1: the gradient norm at each update is at most 1.0 + 1e-6."""
    norms: list[float] = []

    class RecordingAdamW(torch.optim.AdamW):
        def step(self, closure=None):
            grads = [p.grad for group in self.param_groups for p in group["params"]]
            norm = torch.stack([g.norm() for g in grads if g is not None]).norm()
            norms.append(norm.item())
            return super().step(closure)

    def recording_optimizer(model, lr: float, weight_decay: float) -> torch.optim.AdamW:
        return RecordingAdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Scaling the loss makes the raw gradient norm far above 1, so clipping must act.
    monkeypatch.setattr(train_module, "answer_loss", lambda lg, lb: 1000.0 * answer_loss(lg, lb))
    monkeypatch.setattr(train_module, "build_optimizer", recording_optimizer)
    run = TaskBRun(model="2x3", variant="fixed", lr=0.001, seed=0, role="tuning")
    train_task_b(SHORT, run, tmp_path / "log.csv")
    raw = [float(row["grad_norm"]) for row in _read_log(tmp_path / "log.csv")]
    assert len(norms) == SHORT.steps
    assert min(raw) > 1.0, raw
    assert all(n <= 1.0 + 1e-6 for n in norms), norms
    assert all(math.isfinite(n) for n in norms), norms

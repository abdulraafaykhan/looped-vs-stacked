"""Tests for the Task A training loop (M2 Requirements 5 and 6)."""

import csv
import dataclasses
import math
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from looped_vs_stacked import train as train_module
from looped_vs_stacked.eval import EvalResult, answer_loss
from looped_vs_stacked.models import MODEL_GRID
from looped_vs_stacked.run_config import TaskAConfig
from looped_vs_stacked.train import (
    LOG_COLUMNS,
    build_task_a_model,
    eval_points,
    resolve_device,
    train_task_a,
)

SMALL = TaskAConfig(
    task="task_a",
    model="1x1",
    variant="test",
    d_model=16,
    n_heads=2,
    input_injection=True,
    modulus=113,
    train_fraction=0.3,
    lr=0.001,
    weight_decay=1.0,
    grad_clip=1.0,
    max_steps=5,
    eval_every=2,
    stop_when_grokked=False,
    threads=1,
    device="cpu",
)

CPU = torch.device("cpu")


def _read_log(path: Path) -> list[list[str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))


# Feature: m2-modular-addition, Property 7: The loss reads only the answer position
def test_answer_loss_reads_only_the_answer_position() -> None:
    """Requirement 5.3: the loss equals cross-entropy at the last position, bitwise.

    100 seeded logits `(B, 3, V)`; new values at positions 0 and 1 leave the loss unchanged.
    """
    rng = random.Random(5300)
    for case in range(100):
        batch, classes = rng.randint(1, 64), rng.randint(2, 113)
        generator = torch.Generator().manual_seed(case)
        logits = torch.randn(batch, 3, classes, generator=generator)
        labels = torch.randint(0, classes, (batch,), generator=generator)
        info = f"case {case}: B={batch} V={classes}"
        loss = answer_loss(logits, labels)
        assert torch.equal(loss, F.cross_entropy(logits[:, -1], labels)), info
        changed = logits.clone()
        changed[:, :2] = torch.randn(batch, 2, classes, generator=generator)
        assert torch.equal(answer_loss(changed, labels), loss), info


# Feature: m2-modular-addition, Property 8: Eval points are step 0, every eval_every steps, and the last step  # noqa: E501
def test_eval_points_follow_definition() -> None:
    """Requirement 5.5: eval points are 0, the multiples of `eval_every` and `max_steps`.

    200 seeded draws of `max_steps` from 1 to 5,000 and `eval_every` from 1 to 6,000.
    """
    rng = random.Random(5500)
    for case in range(200):
        max_steps, eval_every = rng.randint(1, 5000), rng.randint(1, 6000)
        info = f"case {case}: max_steps={max_steps} eval_every={eval_every}"
        points = eval_points(max_steps, eval_every)
        assert points[0] == 0, info
        assert points[-1] == max_steps, info
        assert all(a < b for a, b in zip(points, points[1:], strict=False)), info
        expected = {s for s in range(max_steps + 1) if s % eval_every == 0} | {max_steps}
        assert set(points) == expected, info


@pytest.mark.parametrize("name", list(MODEL_GRID))
def test_build_task_a_model(name: str) -> None:
    """Requirement 5.1: grid shape, 113 classes, 114 embedding rows, causal attention."""
    model = build_task_a_model(dataclasses.replace(SMALL, model=name))
    assert (model.config.n_layers, model.config.n_loops) == MODEL_GRID[name]
    assert model.config.n_classes == 113
    assert model.embedder.table.num_embeddings == 114
    assert model.config.causal


def test_optimizer_holds_every_parameter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Requirement 5.2: one AdamW group with the configured lr and weight decay."""
    optimizers: list[torch.optim.AdamW] = []
    models: list[torch.nn.Module] = []

    class RecordingAdamW(torch.optim.AdamW):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)
            optimizers.append(self)

    real_build = train_module.build_task_a_model

    def recording_build(config: TaskAConfig) -> torch.nn.Module:
        model = real_build(config)
        models.append(model)
        return model

    monkeypatch.setattr(torch.optim, "AdamW", RecordingAdamW)
    monkeypatch.setattr(train_module, "build_task_a_model", recording_build)
    config = dataclasses.replace(SMALL, max_steps=3, lr=0.002, weight_decay=0.5)
    train_task_a(config, 0, CPU, tmp_path / "log.csv")
    (optimizer,) = optimizers
    (group,) = optimizer.param_groups
    assert group["lr"] == 0.002
    assert group["weight_decay"] == 0.5
    assert {id(p) for p in group["params"]} == {id(p) for p in models[0].parameters()}


def test_same_seed_gives_equal_losses(tmp_path: Path) -> None:
    """Requirement 5.4: two CPU runs with one config and seed log equal per-step losses."""
    losses = []
    for run in range(2):
        path = tmp_path / f"log_{run}.csv"
        train_task_a(SMALL, 7, CPU, path)
        losses.append([row[1] for row in _read_log(path)[1:]])
    assert losses[0] == losses[1]
    assert len(losses[0]) == SMALL.max_steps


def test_perfect_accuracy_stops_as_grokked(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Requirement 5.6: the run stops at the first eval point after step 0."""

    def perfect(model: torch.nn.Module, tokens: torch.Tensor, labels: torch.Tensor) -> EvalResult:
        return EvalResult(correct=labels.shape[0], total=labels.shape[0], loss=0.0)

    monkeypatch.setattr(train_module, "evaluate", perfect)
    config = dataclasses.replace(SMALL, max_steps=10, stop_when_grokked=True)
    result = train_task_a(config, 0, CPU, tmp_path / "log.csv")
    assert result.stop_reason == "grokked"
    assert result.steps_run == 2
    assert result.history["step"] == [0, 2]


def test_nan_loss_stops_as_diverged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Requirement 5.7: a NaN loss at step 3 stops the run with finite history only."""
    calls = []

    def nan_at_step_3(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 3:
            return torch.tensor(float("nan"))
        return answer_loss(logits, labels)

    monkeypatch.setattr(train_module, "answer_loss", nan_at_step_3)
    config = dataclasses.replace(SMALL, max_steps=10)
    result = train_task_a(config, 0, CPU, tmp_path / "log.csv")
    assert result.stop_reason == "diverged"
    assert result.steps_run == 2
    assert result.history["step"] == [0, 2]
    assert all(math.isfinite(v) for values in result.history.values() for v in values)
    assert len(_read_log(tmp_path / "log.csv")) == 1 + 3


def test_full_run_log_and_timers(tmp_path: Path) -> None:
    """Requirements 5.8, 5.11, 6.1, 6.3: reason, history end, timers and the log layout."""
    path = tmp_path / "log.csv"
    path.write_text("junk that must be overwritten\n", encoding="utf-8")
    result = train_task_a(SMALL, 0, CPU, path)
    assert result.stop_reason == "max_steps"
    assert result.steps_run == SMALL.max_steps
    assert result.history["step"] == [0, 2, 4, 5]
    assert (result.n_train, result.n_test) == (3831, 8938)
    for seconds in (result.train_seconds, result.eval_seconds, result.inference_seconds_per_1000):
        assert isinstance(seconds, float)
        assert seconds >= 0.0
    rows = _read_log(path)
    assert tuple(rows[0]) == LOG_COLUMNS
    assert [int(row[0]) for row in rows[1:]] == [1, 2, 3, 4, 5]
    for row in rows[1:]:
        filled = [cell != "" for cell in row[4:7]]
        assert filled == [int(row[0]) in (2, 4, 5)] * 3, row
        assert all(row[i] != "" for i in (0, 1, 2, 3, 7)), row


def test_resolve_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirements 5.9, 5.10: `auto` follows CUDA availability; `cuda` without it raises."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")
    with pytest.raises(ValueError, match="cuda"):
        resolve_device("cuda")

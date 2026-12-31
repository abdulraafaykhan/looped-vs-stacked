"""The Task A training loop: full-batch AdamW on modular addition with periodic evaluation.

`train_task_a` trains one model of the grid on one seeded split, evaluates train and test
accuracy at every evaluation point, writes a per-step CSV log and returns the history and
timings. `scripts/run_experiment.py` calls it and turns the result into `metrics.json`.
See docs/METHODS.md section 14.
"""

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from looped_vs_stacked.data import make_task_a_split
from looped_vs_stacked.eval import EvalResult, answer_loss, evaluate
from looped_vs_stacked.metrics import GROK_THRESHOLD
from looped_vs_stacked.models import MODEL_GRID, LoopedTransformer, ModelConfig, TokenEmbedder
from looped_vs_stacked.run_config import TaskAConfig
from looped_vs_stacked.seeding import seed_everything

LOG_COLUMNS = (
    "step",
    "train_loss",
    "grad_norm",
    "lr",
    "train_acc",
    "test_acc",
    "test_loss",
    "elapsed_seconds",
)
"""Columns of the per-step training log (docs/METHODS.md section 16)."""

HISTORY_KEYS = ("step", "train_loss", "train_acc", "test_loss", "test_acc")
"""Keys of the evaluation history returned by `train_task_a`."""


def eval_points(max_steps: int, eval_every: int) -> list[int]:
    """List the evaluation steps: 0, every `eval_every` steps, and `max_steps`.

    See docs/METHODS.md section 14.

    Args:
        max_steps: Last training step.
        eval_every: Steps between evaluations.

    Returns:
        `sorted({0, eval_every, 2·eval_every, ...} ∪ {max_steps})`, all at most
        `max_steps`.
    """
    return sorted(set(range(0, max_steps + 1, eval_every)) | {max_steps})


def resolve_device(name: str) -> torch.device:
    """Turn a config device name into a `torch.device`.

    `auto` gives CUDA when `torch.cuda.is_available()` is true and CPU otherwise. See
    docs/METHODS.md section 14.

    Args:
        name: `auto`, `cpu` or `cuda`.

    Returns:
        The device to train on.

    Raises:
        ValueError: If `name` is `cuda` and CUDA is not available, or `name` is unknown.
    """
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("device cuda requested but CUDA is not available")
        return torch.device("cuda")
    raise ValueError(f"device must be one of auto, cpu, cuda, got {name!r}")


def build_task_a_model(config: TaskAConfig) -> LoopedTransformer:
    """Build the grid model named in `config` for Task A.

    The embedder is `TokenEmbedder(d_model, p + 1)` for the `p` residues and the `=`
    token, the head has `p` classes, and attention is causal. The caller seeds the
    generators first. See docs/METHODS.md sections 5 and 14.

    Args:
        config: The run settings.

    Returns:
        The untrained model on the CPU.
    """
    n_layers, n_loops = MODEL_GRID[config.model]
    model_config = ModelConfig(
        n_layers=n_layers,
        n_loops=n_loops,
        n_classes=config.modulus,
        d_model=config.d_model,
        n_heads=config.n_heads,
        input_injection=config.input_injection,
        causal=True,
    )
    return LoopedTransformer(model_config, TokenEmbedder(config.d_model, config.modulus + 1))


@dataclass(frozen=True)
class TaskAResult:
    """What one Task A training run returns. See docs/METHODS.md section 14.

    Attributes:
        n_train: Number of train examples.
        n_test: Number of test examples.
        steps_run: Last step whose update was applied.
        stop_reason: `max_steps`, `grokked` or `diverged`.
        history: Lists keyed by `HISTORY_KEYS`, one entry per kept evaluation point.
        final_train: Train result at the last kept evaluation point.
        final_test: Test result at the last kept evaluation point.
        train_seconds: Wall-clock seconds spent in training steps.
        eval_seconds: Wall-clock seconds spent in train and test evaluations.
        inference_seconds_per_1000: Test evaluation seconds per 1,000 test examples.
    """

    n_train: int
    n_test: int
    steps_run: int
    stop_reason: str
    history: dict[str, list[float]]
    final_train: EvalResult
    final_test: EvalResult
    train_seconds: float
    eval_seconds: float
    inference_seconds_per_1000: float


def _clock(device: torch.device) -> float:
    # CUDA kernels run asynchronously; without a synchronize the timer would stop before
    # the queued work has finished.
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _train_step(
    model: LoopedTransformer,
    optimizer: torch.optim.Optimizer,
    tokens: Tensor,
    labels: Tensor,
    grad_clip: float,
) -> tuple[float, float | None]:
    """Run one full-batch update and return the loss and the gradient norm before clipping.

    A non-finite loss returns `(loss, None)` without a backward pass or an update.
    """
    # Only the answer position has a target; positions 0 and 1 hold the inputs a and b.
    loss = answer_loss(model(tokens), labels)
    if not torch.isfinite(loss):
        return loss.item(), None
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), grad_norm.item()


def _evaluate_both(
    model: LoopedTransformer, tensors: tuple[Tensor, Tensor, Tensor, Tensor], device: torch.device
) -> tuple[EvalResult, EvalResult, float, float]:
    """Evaluate on train then test; return both results, total seconds and test seconds."""
    train_tokens, train_labels, test_tokens, test_labels = tensors
    start = _clock(device)
    train = evaluate(model, train_tokens, train_labels)
    middle = _clock(device)
    test = evaluate(model, test_tokens, test_labels)
    end = _clock(device)
    return train, test, end - start, end - middle


def _append(
    history: dict[str, list[float]], step: int, train: EvalResult, test: EvalResult
) -> None:
    for key, value in zip(
        HISTORY_KEYS, (step, train.loss, train.accuracy, test.loss, test.accuracy), strict=True
    ):
        history[key].append(value)


def train_task_a(
    config: TaskAConfig, seed: int, device: torch.device, log_path: Path
) -> TaskAResult:
    """Train one Task A model and evaluate it at every evaluation point.

    Each step is one full-batch AdamW update on all train examples with the gradient norm
    clipped to `grad_clip`. The run stops at `max_steps`, at the first evaluation point
    with train and test accuracy both at least 0.99 when `stop_when_grokked` is set, or at
    the first non-finite train or evaluation loss. The log at `log_path` is overwritten and
    gets one row per step. See docs/METHODS.md sections 14 and 16.

    Args:
        config: The run settings.
        seed: Seed of the split and of `seed_everything` before the model is built.
        device: Device to train on.
        log_path: Path of the per-step CSV log.

    Returns:
        The history, final results, stop reason and timings.

    Raises:
        RuntimeError: If the loss of the untrained model at step 0 is not finite.
    """
    split = make_task_a_split(config.modulus, config.train_fraction, seed)
    tensors = (
        split.train_tokens.to(device),
        split.train_labels.to(device),
        split.test_tokens.to(device),
        split.test_labels.to(device),
    )
    seed_everything(seed)
    model = build_task_a_model(config).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    points = set(eval_points(config.max_steps, config.eval_every))
    history: dict[str, list[float]] = {key: [] for key in HISTORY_KEYS}
    n_test = split.test_labels.shape[0]

    # The step-0 evaluation records the accuracy of the untrained model, so every curve
    # starts from the same reference point.
    train, test, eval_seconds, test_seconds = _evaluate_both(model, tensors, device)
    if not (math.isfinite(train.loss) and math.isfinite(test.loss)):
        raise RuntimeError("loss of the untrained model at step 0 is not finite")
    _append(history, 0, train, test)
    final_train, final_test = train, test
    test_examples = n_test
    train_seconds = 0.0
    steps_run = 0
    stop_reason = "max_steps"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(LOG_COLUMNS)
        run_start = time.perf_counter()
        for step in range(1, config.max_steps + 1):
            start = _clock(device)
            loss, grad_norm = _train_step(
                model, optimizer, tensors[0], tensors[1], config.grad_clip
            )
            train_seconds += _clock(device) - start
            row: list[object] = [step, loss, "" if grad_norm is None else grad_norm]
            row += [optimizer.param_groups[0]["lr"], "", "", ""]
            if grad_norm is None:
                stop_reason = "diverged"
            else:
                steps_run = step
            if grad_norm is not None and step in points:
                train, test, seconds, test_part = _evaluate_both(model, tensors, device)
                eval_seconds += seconds
                test_seconds += test_part
                test_examples += n_test
                if math.isfinite(train.loss) and math.isfinite(test.loss):
                    _append(history, step, train, test)
                    final_train, final_test = train, test
                    row[4:7] = [train.accuracy, test.accuracy, test.loss]
                    solved = min(train.accuracy, test.accuracy) >= GROK_THRESHOLD
                    if config.stop_when_grokked and solved:
                        stop_reason = "grokked"
                else:
                    stop_reason = "diverged"
            writer.writerow([*row, time.perf_counter() - run_start])
            file.flush()
            if stop_reason != "max_steps":
                break

    return TaskAResult(
        n_train=split.train_labels.shape[0],
        n_test=n_test,
        steps_run=steps_run,
        stop_reason=stop_reason,
        history=history,
        final_train=final_train,
        final_test=final_test,
        train_seconds=train_seconds,
        eval_seconds=eval_seconds,
        inference_seconds_per_1000=1000.0 * test_seconds / test_examples,
    )

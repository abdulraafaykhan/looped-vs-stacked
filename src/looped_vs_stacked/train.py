"""The training loops of Task A (modular addition) and Task B (pointer chasing).

`train_task_a` trains one model of the grid on one seeded split, evaluates train and test
accuracy at every evaluation point, writes a per-step CSV log and returns the history and
timings. See docs/METHODS.md section 14.

`train_task_b` trains one model on batches drawn on the fly, validates on Val_Fast every
`eval_every` steps, keeps the best weights, evaluates them on the full Val_Set and, for
final Runs only, on the Test_Set. See docs/METHODS.md section 18.

`build_optimizer`, `clip_and_step` and `TrainLog` hold the parts of the update and the
per-step log that both tasks share. `scripts/run_experiment.py` calls the two loops and
turns their results into `metrics.json`.
"""

import copy
import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from looped_vs_stacked.data import make_task_a_split
from looped_vs_stacked.data.pointer import (
    N_NODES,
    TEST_SEED,
    TRAIN_HOPS,
    VAL_SEED,
    PointerBatch,
    make_eval_set,
    sample_train_batch,
    val_fast,
)
from looped_vs_stacked.eval import EvalResult, answer_loss, evaluate, evaluate_pointer
from looped_vs_stacked.loops import draw_loops
from looped_vs_stacked.metrics import GROK_THRESHOLD
from looped_vs_stacked.models import (
    MODEL_GRID,
    LoopedTransformer,
    ModelConfig,
    PointerEmbedder,
    TokenEmbedder,
)
from looped_vs_stacked.run_config import SCHEDULES, TaskAConfig, TaskBConfig, TaskBRun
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


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """Build AdamW over every parameter of `model` in one group.

    Weight decay applies to every parameter, including norms and embeddings, so every
    model of the grid is regularized the same way. Task A and Task B both call this. See
    docs/METHODS.md sections 14 and 18.

    Args:
        model: The model to optimize.
        lr: Learning rate (the peak rate when a schedule scales it).
        weight_decay: Decoupled AdamW weight decay.

    Returns:
        The optimizer.
    """
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def clip_and_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, loss: Tensor, grad_clip: float
) -> float:
    """Backpropagate `loss`, clip the gradient norm to `grad_clip`, update and clear grads.

    The norm is the L2 norm over all parameter gradients taken together. Task A and
    Task B both call this. See docs/METHODS.md sections 14 and 18.

    Args:
        model: The model whose parameters receive the update.
        optimizer: The optimizer of `model`.
        loss: A finite scalar loss.
        grad_clip: Largest gradient norm used for the update.

    Returns:
        The gradient norm before clipping.
    """
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return grad_norm.item()


class TrainLog:
    """A per-step CSV log that is overwritten on open and flushed after every row.

    Flushing each row means a killed run still leaves every step it finished in the log.
    Task A and Task B both use it as a context manager. See docs/METHODS.md section 16.

    Args:
        path: Location of the CSV file; parent directories are created.
        columns: Header row.
    """

    def __init__(self, path: Path, columns: tuple[str, ...]) -> None:
        self._path = Path(path)
        self._columns = columns

    def __enter__(self) -> "TrainLog":
        """Create the parent directories, open the file and write the header."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self._columns)
        return self

    def write(self, row: list[object]) -> None:
        """Append one row and flush it to disk."""
        self._writer.writerow(row)
        self._file.flush()

    def __exit__(self, *exc_info: object) -> None:
        """Close the file; exceptions propagate."""
        self._file.close()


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
    return loss.item(), clip_and_step(model, optimizer, loss, grad_clip)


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
    optimizer = build_optimizer(model, config.lr, config.weight_decay)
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

    with TrainLog(log_path, LOG_COLUMNS) as log:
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
            log.write([*row, time.perf_counter() - run_start])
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


TASK_B_LOG_COLUMNS = (
    "step",
    "train_loss",
    "grad_norm",
    "lr",
    "n_loops",
    "val_fast_accuracy",
    "elapsed_seconds",
)
"""Columns of the Task B per-step training log (docs/METHODS.md section 18)."""

LOOP_SEED_OFFSET = 100_000
"""The loop-count generator of a Run is seeded `seed + LOOP_SEED_OFFSET`."""


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, schedule: str) -> float:
    """Return the factor applied to the peak learning rate at update `step` (0-based).

    During warmup (`t < W`) the factor is `(t + 1) / W`, so update `W − 1` runs at the
    peak. After warmup it is 1 for `warmup_constant` and
    `0.5 · (1 + cos(π · (t + 1 − W) / (S − W)))` for `warmup_cosine`, which reaches 0 at
    the last update `t = S − 1`. `torch.optim.lr_scheduler.LambdaLR` calls this once more
    with `t = S` after the last update; that value is never used. See docs/METHODS.md
    section 18.

    Args:
        step: Update index t.
        total_steps: Number of training steps S.
        warmup_steps: Warmup length W, below S.
        schedule: `warmup_cosine` or `warmup_constant`.

    Returns:
        The factor, in [0, 1] for `t` from 0 to `S − 1`.

    Raises:
        ValueError: If `W ≥ S` or `schedule` is unknown.
    """
    if warmup_steps >= total_steps:
        raise ValueError(f"warmup_steps ({warmup_steps}) must be below steps ({total_steps})")
    if schedule not in SCHEDULES:
        raise ValueError(f"schedule must be one of {list(SCHEDULES)}, got {schedule!r}")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if schedule == "warmup_constant":
        return 1.0
    progress = (step + 1 - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def validation_steps(total_steps: int, every: int) -> list[int]:
    """List the Task B validation steps: every multiple of `every` up to S, and S.

    See docs/METHODS.md section 18.

    Args:
        total_steps: Number of training steps S.
        every: Steps between validations.

    Returns:
        The steps in ascending order.
    """
    return sorted(set(range(every, total_steps + 1, every)) | {total_steps})


def build_task_b_model(config: TaskBConfig, model: str, variant: str) -> LoopedTransformer:
    """Build the grid model `model` for Task B with the Pointer_Embedder.

    The head has 64 classes, one per node id, and attention is causal. The `noinj`
    Variant turns input injection off; `fixed` and `random` keep it on. The caller seeds
    the generators first. See docs/METHODS.md sections 17 and 18.

    Args:
        config: The Task B settings; reads `d_model` and `n_heads`.
        model: A key of `MODEL_GRID`.
        variant: `fixed`, `random` or `noinj`.

    Returns:
        The untrained model on the CPU.
    """
    n_layers, n_loops = MODEL_GRID[model]
    model_config = ModelConfig(
        n_layers=n_layers,
        n_loops=n_loops,
        n_classes=N_NODES,
        d_model=config.d_model,
        n_heads=config.n_heads,
        input_injection=variant != "noinj",
        causal=True,
    )
    return LoopedTransformer(model_config, PointerEmbedder(config.d_model))


def in_range_accuracy(counts: dict[int, tuple[int, int]]) -> float:
    """Return Val_Accuracy: correct over Examples, pooled over the hops 1 to 6 present.

    See docs/METHODS.md section 18.

    Args:
        counts: `{k: (correct, n)}` from `eval.evaluate_pointer`.

    Returns:
        The pooled accuracy.
    """
    present = [counts[k] for k in TRAIN_HOPS if k in counts]
    return sum(correct for correct, _ in present) / sum(n for _, n in present)


def per_hop_accuracies(counts: dict[int, tuple[int, int]]) -> dict[str, float]:
    """Return `correct / n` for each of the hops 1 to 6 present, keyed by the hop as text.

    Val_Fast holds the same number of Examples for every hop, so the mean of these values
    equals `in_range_accuracy` of the same counts. See docs/METHODS.md section 18.

    Args:
        counts: `{k: (correct, n)}` from `eval.evaluate_pointer`.

    Returns:
        `{str(k): accuracy}` in hop order.
    """
    return {str(k): counts[k][0] / counts[k][1] for k in TRAIN_HOPS if k in counts}


@dataclass(frozen=True)
class TaskBResult:
    """What one Task B training run returns. See docs/METHODS.md section 18.

    Attributes:
        steps_run: Last step whose update was applied.
        diverged_step: Step whose loss was not finite, or None.
        losses: Training loss of every applied step, in order.
        val_curve: `(step, Val_Fast accuracy)` at every validation step reached.
        val_curve_per_hop: `{"step": step, "accuracy": {"1": a_1, ..., "6": a_6}}` on
            Val_Fast, one entry per `val_curve` entry.
        best_step: Step of the Best_State; 0 when no validation ran.
        best_val_fast_accuracy: Val_Fast accuracy of the Best_State, or None when no
            validation ran.
        val_counts: `{k: (correct, n)}` of the Best_State on the full Val_Set.
        test_counts: The same on the Test_Set for final Runs, otherwise None.
        train_seconds: Wall-clock seconds of batch draws and updates.
        validation_seconds: Wall-clock seconds of the Val_Fast passes.
        final_eval_seconds: Wall-clock seconds of the full Val_Set and Test_Set passes.
        inference_seconds_per_1000: Full Val_Set pass seconds per 1,000 Examples.
    """

    steps_run: int
    diverged_step: int | None
    losses: list[float]
    val_curve: list[tuple[int, float]]
    val_curve_per_hop: list[dict[str, object]]
    best_step: int
    best_val_fast_accuracy: float | None
    val_counts: dict[int, tuple[int, int]]
    test_counts: dict[int, tuple[int, int]] | None
    train_seconds: float
    validation_seconds: float
    final_eval_seconds: float
    inference_seconds_per_1000: float


def _final_evaluation(
    model: LoopedTransformer, val_set: PointerBatch, config: TaskBConfig, role: str
) -> tuple[dict[int, tuple[int, int]], dict[int, tuple[int, int]] | None, float, float]:
    """Evaluate on the full Val_Set and, for final Runs, the Test_Set.

    Returns the Val_Set counts, the Test_Set counts or None, the seconds of both passes
    and the Val_Set pass seconds per 1,000 Examples.
    """
    n_loops = model.config.n_loops
    start = time.perf_counter()
    val_counts = evaluate_pointer(model, val_set, n_loops, config.eval_batch_size)
    val_seconds = time.perf_counter() - start
    test_counts = None
    # Pilot and tuning Runs never build the Test_Set, so no selection step can read it.
    if role == "final":
        test_set = make_eval_set(TEST_SEED, config.eval_per_hop)
        test_counts = evaluate_pointer(model, test_set, n_loops, config.eval_batch_size)
    total_seconds = time.perf_counter() - start
    return val_counts, test_counts, total_seconds, 1000.0 * val_seconds / len(val_set)


def train_task_b(config: TaskBConfig, run: TaskBRun, log_path: Path) -> TaskBResult:
    """Train one Task B Run, select its Best_State on Val_Fast and evaluate it.

    Each step draws a batch of `batch_size` Examples, computes cross-entropy at position
    16, clips the gradient norm to `grad_clip` and updates with AdamW under the
    `lr_multiplier` schedule. `random` Runs draw the loop count of each batch with
    `loops.draw_loops`; every Run validates and evaluates at the configured loop count
    L0. At each step of `validation_steps` the in-range Val_Fast accuracy is appended to
    the curve, and a strictly higher value replaces the Best_State. A non-finite loss
    stops training. The Best_State is then evaluated on the full Val_Set and, for role
    `final` only, on the Test_Set. Task B runs on the CPU. The log at `log_path` is
    overwritten. See docs/METHODS.md section 18.

    Args:
        config: The Task B settings.
        run: Model, Variant, learning rate, seed and role.
        log_path: Path of the per-step CSV log.

    Returns:
        The curve, the Best_State results, the stability record and the timings.
    """
    seed_everything(run.seed)
    model = build_task_b_model(config, run.model, run.variant)
    model.train()
    optimizer = build_optimizer(model, run.lr, config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda t: lr_multiplier(t, config.steps, config.warmup_steps, config.schedule),
    )
    data_gen = torch.Generator().manual_seed(run.seed)
    # Loop counts get their own generator, so drawing them does not shift the data draws
    # and every Variant of one seed sees the same Train_Stream.
    loop_gen = torch.Generator().manual_seed(run.seed + LOOP_SEED_OFFSET)
    val_set = make_eval_set(VAL_SEED, config.eval_per_hop)
    fast = val_fast(val_set, config.val_fast_per_hop)
    l0 = model.config.n_loops
    points = set(validation_steps(config.steps, config.eval_every))

    # The initial weights are the Best_State until the first validation, so a Run that
    # diverges before it still has weights to evaluate.
    best_state = copy.deepcopy(model.state_dict())
    best_accuracy: float | None = None
    best_step = 0
    losses: list[float] = []
    curve: list[tuple[int, float]] = []
    per_hop_curve: list[dict[str, object]] = []
    diverged_step = None
    steps_run = 0
    train_seconds = 0.0
    validation_seconds = 0.0

    with TrainLog(log_path, TASK_B_LOG_COLUMNS) as log:
        run_start = time.perf_counter()
        for step in range(1, config.steps + 1):
            start = time.perf_counter()
            batch = sample_train_batch(config.batch_size, data_gen)
            n_loops = draw_loops(l0, loop_gen) if run.variant == "random" else l0
            lr = optimizer.param_groups[0]["lr"]
            # Only the query at position 16 has a target; positions 0 to 15 hold Edges.
            loss = answer_loss(model(batch.inputs(), n_loops=n_loops), batch.target)
            if not torch.isfinite(loss):
                diverged_step = step
                log.write([step, loss.item(), "", lr, n_loops, "", time.perf_counter() - run_start])
                break
            grad_norm = clip_and_step(model, optimizer, loss, config.grad_clip)
            scheduler.step()
            train_seconds += time.perf_counter() - start
            losses.append(loss.item())
            steps_run = step
            row: list[object] = [step, losses[-1], grad_norm, lr, n_loops, ""]
            if step in points:
                start = time.perf_counter()
                counts = evaluate_pointer(model, fast, l0, config.eval_batch_size)
                accuracy = in_range_accuracy(counts)
                validation_seconds += time.perf_counter() - start
                curve.append((step, accuracy))
                # The pooled curve hides which hops are learned; the per-hop entry shows
                # when hops 2 to 6 rise above guessing (docs/METHODS.md section 19).
                per_hop_curve.append({"step": step, "accuracy": per_hop_accuracies(counts)})
                row[-1] = accuracy
                if best_accuracy is None or accuracy > best_accuracy:
                    best_state = copy.deepcopy(model.state_dict())
                    best_accuracy, best_step = accuracy, step
            log.write([*row, time.perf_counter() - run_start])

    model.load_state_dict(best_state)
    val_counts, test_counts, final_seconds, per_1000 = _final_evaluation(
        model, val_set, config, run.role
    )
    return TaskBResult(
        steps_run=steps_run,
        diverged_step=diverged_step,
        losses=losses,
        val_curve=curve,
        val_curve_per_hop=per_hop_curve,
        best_step=best_step,
        best_val_fast_accuracy=best_accuracy,
        val_counts=val_counts,
        test_counts=test_counts,
        train_seconds=train_seconds,
        validation_seconds=validation_seconds,
        final_eval_seconds=final_seconds,
        inference_seconds_per_1000=per_1000,
    )

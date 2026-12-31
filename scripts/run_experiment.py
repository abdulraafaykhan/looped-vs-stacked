"""Run one experiment: one YAML config and one seed give one `metrics.json`.

The script checks the config and the command-line values, skips the run if its
`metrics.json` already exists, trains while an `ActivityMonitor` records whether another
run was active, and writes the run record atomically. The `task` key of the YAML file
picks the task.

Task A (`task: task_a`) trains with `train.train_task_a` and writes
`results/task_a/<model>/<variant>/seed_<n>/metrics.json`; the per-step log goes to
`logs/task_a/<model>/<variant>/seed_<n>/train_log.csv`. See docs/METHODS.md sections 14
and 16.

Task B (`task: task_b`) also needs `--model`, `--variant`, `--lr`, `--role` and
`--threads`, trains with `train.train_task_b` and writes to the role's folder from
`runs.task_b_folder`, for example `results/task_b_tuning/1x6/fixed_lr1e-03/seed_1000/`.
See docs/METHODS.md sections 18 and 20.

Run from the repository root:

    uv run python scripts/run_experiment.py --config configs/task_a_sanity.yaml --seed 0 --threads 5
    uv run python scripts/run_experiment.py --config configs/task_b.yaml --model 1x6 --variant fixed --lr 0.001 --seed 0 --role final --threads 1
"""  # noqa: E501
# The noqa above lets the run command stay on one line, so it can be copied into
# PowerShell as is; ruff reads a noqa for a multi-line string at the end of the string.

import argparse
import dataclasses
import os
import sys
import time
from pathlib import Path, PurePath

import torch

from looped_vs_stacked.data import pointer
from looped_vs_stacked.eval import EvalResult
from looped_vs_stacked.flops import counted_flops, formula_flops
from looped_vs_stacked.loops import loop_range
from looped_vs_stacked.metrics import (
    CHANCE_TASK_B,
    GROK_THRESHOLD,
    count_loss_spikes,
    grokking_steps,
    per_hop_summary,
    threshold_step,
)
from looped_vs_stacked.models import MODEL_GRID, count_parameters
from looped_vs_stacked.run_config import (
    ROLES,
    TASK_B_VARIANTS,
    TaskAConfig,
    TaskBConfig,
    TaskBRun,
    load_config,
)
from looped_vs_stacked.runs import (
    ActivityMonitor,
    TaskBFolder,
    environment_info,
    run_paths,
    task_b_folder,
    write_json_atomic,
)
from looped_vs_stacked.stats import wilson_interval
from looped_vs_stacked.train import (
    TaskAResult,
    TaskBResult,
    build_task_a_model,
    build_task_b_model,
    resolve_device,
    train_task_a,
    train_task_b,
)

SCHEMA_VERSION = 1
# Task A inputs are always the three tokens a, b and =.
SEQ_LEN = 3
STEPS_TO_90_THRESHOLD = 0.90
# A Task A config names its model and variant itself; these arguments are for Task B only.
TASK_B_ONLY_ARGS = ("model", "variant", "lr", "role")


def _int_at_least(minimum: int):
    """Return an argparse type that accepts integers of at least `minimum`."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from error
        if value < minimum:
            raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {value}")
        return value

    return parse


def _positive_float(text: str) -> float:
    """Parse a float above 0 for argparse."""
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number, got {text!r}") from error
    if not value > 0:
        raise argparse.ArgumentTypeError(f"must be above 0, got {value}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one Task A or Task B config with one seed.")
    parser.add_argument("--config", type=Path, required=True, help="YAML config file")
    parser.add_argument("--seed", type=_int_at_least(0), required=True, help="run seed")
    parser.add_argument(
        "--threads",
        type=_int_at_least(1),
        help="PyTorch CPU threads; overrides the Task A config, required for Task B",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    task_b = parser.add_argument_group("Task B")
    task_b.add_argument("--model", choices=list(MODEL_GRID))
    task_b.add_argument("--variant", choices=TASK_B_VARIANTS)
    task_b.add_argument("--lr", type=_positive_float, help="peak learning rate")
    task_b.add_argument("--role", choices=ROLES)
    return parser


def _check_threads(parser: argparse.ArgumentParser, threads: int) -> None:
    max_threads = os.cpu_count() or 1
    if not 1 <= threads <= max_threads:
        parser.error(f"threads must be between 1 and {max_threads}, got {threads}")


def _eval_record(result: EvalResult) -> dict[str, object]:
    return {
        "correct": result.correct,
        "total": result.total,
        "accuracy": result.accuracy,
        "loss": result.loss,
        "wilson_95": list(wilson_interval(result.correct, result.total)),
    }


def build_record(
    config: TaskAConfig,
    config_path: Path,
    seed: int,
    device: torch.device,
    threads: int,
    result: TaskAResult,
    total_seconds: float,
    under_load: bool,
) -> dict[str, object]:
    """Assemble the `metrics.json` content of one finished run.

    The training FLOP estimate is `3 · forward_per_example · n_train · steps_run`, with the
    backward pass counted as twice the forward pass. See docs/METHODS.md sections 14
    and 16.

    Args:
        config: The run settings.
        config_path: The config file as given on the command line.
        seed: The run seed.
        device: The device the run trained on.
        threads: The PyTorch CPU thread count in effect.
        result: What `train_task_a` returned.
        total_seconds: Wall-clock seconds of the whole `train_task_a` call.
        under_load: Whether another run was active at any check during the run.

    Returns:
        A JSON-serializable dict in the layout of docs/METHODS.md section 16.
    """
    model = build_task_a_model(config)
    parameters = count_parameters(model)
    forward = formula_flops(model.config, SEQ_LEN)
    grokking = grokking_steps(
        result.history["step"], result.history["train_acc"], result.history["test_acc"]
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "task": config.task,
        "model": config.model,
        "variant": config.variant,
        "seed": seed,
        "config_path": PurePath(config_path).as_posix(),
        "config": dataclasses.asdict(config),
        "environment": environment_info(),
        "device": str(device),
        "threads": threads,
        "parameters": {"block": parameters.block, "total": parameters.total},
        "flops": {
            "forward_per_example": forward,
            "train_flops_estimate": 3 * forward * result.n_train * result.steps_run,
        },
        "wall_clock": {
            "train_seconds": result.train_seconds,
            "eval_seconds": result.eval_seconds,
            "total_seconds": total_seconds,
            "inference_seconds_per_1000": result.inference_seconds_per_1000,
            "under_load": under_load,
        },
        "data": {
            "modulus": config.modulus,
            "train_fraction": config.train_fraction,
            "n_train": result.n_train,
            "n_test": result.n_test,
        },
        "steps_run": result.steps_run,
        "stop_reason": result.stop_reason,
        "history": result.history,
        "final": {
            "step": result.history["step"][-1],
            "train": _eval_record(result.final_train),
            "test": _eval_record(result.final_test),
        },
        "grokking": {
            "threshold": GROK_THRESHOLD,
            "train_step": grokking.train_step,
            "test_step": grokking.test_step,
            "delay": grokking.delay,
            "grokked": grokking.grokked,
        },
        "chance_accuracy": 1 / config.modulus,
    }


def _hparams(config: TaskBConfig, run: TaskBRun, l0: int, input_injection: bool) -> dict:
    hparams = {
        "lr": run.lr,
        "weight_decay": config.weight_decay,
        "steps": config.steps,
        "warmup_steps": config.warmup_steps,
        "schedule": config.schedule,
        "batch_size": config.batch_size,
        "d_model": config.d_model,
        "n_heads": config.n_heads,
        "input_injection": input_injection,
    }
    if run.variant == "random":
        hparams["loop_range"] = loop_range(l0)
    return hparams


def build_task_b_record(
    config: TaskBConfig,
    config_path: Path,
    run: TaskBRun,
    folder: TaskBFolder,
    threads: int,
    result: TaskBResult,
    total_seconds: float,
    under_load: bool,
) -> dict[str, object]:
    """Assemble the `metrics.json` content of one finished Task B Run.

    The record keeps the M2 fields (section 16) and adds the Task B fields of section 18.
    `flops.forward_per_example` is `formula_flops` at T = 17 and L0 loops, also for
    `random` Runs, whose mean loop count is L0. The training FLOP estimate is
    `3 · forward_per_example · batch_size · steps_run`. `test` is present for role
    `final` only. See docs/METHODS.md sections 16 and 18.

    Args:
        config: The Task B settings.
        config_path: The config file as given on the command line.
        run: Model, Variant, learning rate, seed and role.
        folder: The folder names the record is written under.
        threads: The PyTorch CPU thread count in effect.
        result: What `train_task_b` returned.
        total_seconds: Wall-clock seconds of the whole `train_task_b` call.
        under_load: Whether another run was active at any check during the run.

    Returns:
        A JSON-serializable dict.
    """
    model = build_task_b_model(config, run.model, run.variant)
    parameters = count_parameters(model)
    forward = formula_flops(model.config, pointer.SEQ_LEN)
    steps = [step for step, _ in result.val_curve]
    accuracies = [accuracy for _, accuracy in result.val_curve]
    record: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "task": config.task,
        "task_dir": folder.task,
        "role": run.role,
        "model": run.model,
        "variant": run.variant,
        "variant_dir": folder.variant,
        "seed": run.seed,
        "config_path": PurePath(config_path).as_posix(),
        "config": dataclasses.asdict(config),
        "environment": environment_info(),
        "device": "cpu",
        "threads": threads,
        "hparams": _hparams(config, run, model.config.n_loops, model.config.input_injection),
        "parameters": {"block": parameters.block, "total": parameters.total},
        "flops": {
            "forward_per_example": forward,
            "counted_forward_per_example": counted_flops(
                model.config, pointer.SEQ_LEN, 1, pointer.N_NODES
            ),
            "train_flops_estimate": 3 * forward * config.batch_size * result.steps_run,
        },
        "wall_clock": {
            "train_seconds": result.train_seconds,
            "eval_seconds": result.validation_seconds + result.final_eval_seconds,
            "total_seconds": total_seconds,
            "inference_seconds_per_1000": result.inference_seconds_per_1000,
            "under_load": under_load,
            "validation_seconds": result.validation_seconds,
            "final_eval_seconds": result.final_eval_seconds,
        },
        "data": {
            "n_nodes": pointer.N_NODES,
            "n_edges": pointer.N_EDGES,
            "train_hops": list(pointer.TRAIN_HOPS),
            "eval_hops": list(pointer.EVAL_HOPS),
            "val_seed": pointer.VAL_SEED,
            "test_seed": pointer.TEST_SEED,
            "eval_per_hop": config.eval_per_hop,
            "val_fast_per_hop": config.val_fast_per_hop,
        },
        "steps_run": result.steps_run,
        "stop_reason": "max_steps" if result.diverged_step is None else "diverged",
        "val_curve": [[step, accuracy] for step, accuracy in result.val_curve],
        "val_curve_per_hop": result.val_curve_per_hop,
        "best_step": result.best_step,
        "best_val_fast_accuracy": result.best_val_fast_accuracy,
        "steps_to_90": threshold_step(steps, accuracies, STEPS_TO_90_THRESHOLD),
        "diverged": result.diverged_step is not None,
        "diverged_step": result.diverged_step,
        "loss_spikes": count_loss_spikes(result.losses),
        "val": per_hop_summary(result.val_counts),
        "chance_accuracy": CHANCE_TASK_B,
    }
    if result.test_counts is not None:
        record["test"] = per_hop_summary(result.test_counts)
    return record


def _main_task_b(
    parser: argparse.ArgumentParser, args: argparse.Namespace, config: TaskBConfig
) -> int:
    required = (*TASK_B_ONLY_ARGS, "threads")
    missing = [f"--{name}" for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"a task_b config needs {', '.join(missing)}")
    _check_threads(parser, args.threads)
    torch.set_num_threads(args.threads)
    run = TaskBRun(
        model=args.model, variant=args.variant, lr=args.lr, seed=args.seed, role=args.role
    )
    folder = task_b_folder(run.role, run.model, run.variant, run.lr, config.d_model)
    paths = run_paths(args.results_dir, args.logs_dir, folder, run.seed)
    if paths.metrics.exists():
        print(f"skip: {paths.metrics} exists")
        return 0

    with ActivityMonitor(paths.active_dir, paths.run_name) as monitor:
        start = time.perf_counter()
        result = train_task_b(config, run, paths.train_log)
        total_seconds = time.perf_counter() - start
    record = build_task_b_record(
        config, args.config, run, folder, args.threads, result, total_seconds, monitor.under_load
    )
    write_json_atomic(paths.metrics, record)
    print(
        f"wrote {paths.metrics}: stop_reason={record['stop_reason']}, "
        f"in-range val accuracy {record['val']['in_range_mean']:.4f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Check the inputs, train one run unless its record exists, and write the record.

    Every input error exits with code 2 before a model is built or a file is written.

    Args:
        argv: Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns:
        0 when the run was trained or skipped.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    if isinstance(config, TaskBConfig):
        return _main_task_b(parser, args, config)
    given = [f"--{name}" for name in TASK_B_ONLY_ARGS if getattr(args, name) is not None]
    if given:
        parser.error(f"{', '.join(given)} only apply to task_b configs")
    threads = config.threads if args.threads is None else args.threads
    _check_threads(parser, threads)
    try:
        device = resolve_device(config.device)
    except ValueError as error:
        parser.error(str(error))

    paths = run_paths(args.results_dir, args.logs_dir, config, args.seed)
    if paths.metrics.exists():
        print(f"skip: {paths.metrics} exists")
        return 0

    torch.set_num_threads(threads)
    with ActivityMonitor(paths.active_dir, paths.run_name) as monitor:
        start = time.perf_counter()
        result = train_task_a(config, args.seed, device, paths.train_log)
        total_seconds = time.perf_counter() - start
    record = build_record(
        config, args.config, args.seed, device, threads, result, total_seconds, monitor.under_load
    )
    write_json_atomic(paths.metrics, record)
    print(
        f"wrote {paths.metrics}: stop_reason={result.stop_reason}, "
        f"final test accuracy {result.final_test.accuracy:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

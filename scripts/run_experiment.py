"""Run one Task A experiment: one YAML config and one seed give one `metrics.json`.

The script checks the config and the command-line values, skips the run if its
`metrics.json` already exists, trains with `train.train_task_a` while an `ActivityMonitor`
records whether another run was active, and writes the run record atomically to
`results/task_a/<model>/<variant>/seed_<n>/metrics.json`. The per-step log goes to
`logs/task_a/<model>/<variant>/seed_<n>/train_log.csv`. See docs/METHODS.md sections 14
and 16.

Run from the repository root:

    uv run python scripts/run_experiment.py --config configs/task_a_sanity.yaml --seed 0 --threads 5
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

from looped_vs_stacked.eval import EvalResult
from looped_vs_stacked.flops import formula_flops
from looped_vs_stacked.metrics import GROK_THRESHOLD, grokking_steps
from looped_vs_stacked.models import count_parameters
from looped_vs_stacked.run_config import TaskAConfig, load_task_a_config
from looped_vs_stacked.runs import ActivityMonitor, environment_info, run_paths, write_json_atomic
from looped_vs_stacked.stats import wilson_interval
from looped_vs_stacked.train import TaskAResult, build_task_a_model, resolve_device, train_task_a

SCHEMA_VERSION = 1
# Task A inputs are always the three tokens a, b and =.
SEQ_LEN = 3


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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run one Task A config with one seed.")
    parser.add_argument("--config", type=Path, required=True, help="YAML config file")
    parser.add_argument("--seed", type=_int_at_least(0), required=True, help="run seed")
    parser.add_argument(
        "--threads", type=_int_at_least(1), help="PyTorch CPU threads; overrides the config"
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    return parser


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
        config = load_task_a_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    threads = config.threads if args.threads is None else args.threads
    max_threads = os.cpu_count() or 1
    if not 1 <= threads <= max_threads:
        parser.error(f"threads must be between 1 and {max_threads}, got {threads}")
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

"""Time training steps on the CPU for every benchmark model, width and thread layout.

The benchmark measures training steps per second for the seven grid models with input
injection on, plus `1x6` with input injection off, at each `d_model` and thread layout
`PxN` (P processes at the same time, each limited to N PyTorch threads). Every step uses
the same stand-in batch in the Task B shape (default) or the Task A shape. The results go
to a new CSV under `results/bench/`, which `scripts/estimate_grid.py` turns into a time
estimate for the planned runs and which the M1 report quotes. Columns are listed in the
design of the M1 spec (Bench_CSV columns).

Run from the repository root (Task B shape, 10 warm-up and 50 timed steps):

    uv run python scripts/bench_speed.py

Task A shape (10 warm-up and 200 timed steps):

    uv run python scripts/bench_speed.py --shape task_a

The Task A batch needs about 0.75 GB per process, estimated by hand and possibly off by a
factor of 2, so before a Task A run check that P times 1.5 GB stays below the free RAM.
"""

import argparse
import csv
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing.context import SpawnContext
from multiprocessing.queues import Queue
from multiprocessing.synchronize import Barrier
from pathlib import Path

import torch
import torch.nn.functional as F

from looped_vs_stacked.flops import counted_flops, formula_flops
from looped_vs_stacked.models import (
    MODEL_GRID,
    LoopedTransformer,
    ModelConfig,
    TokenEmbedder,
    count_parameters,
)
from looped_vs_stacked.seeding import seed_everything

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "results" / "bench"
BARRIER_TIMEOUT_S = 600
DEVICE = torch.device("cpu")
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1


@dataclass(frozen=True)
class BenchShape:
    """Input shape of the stand-in batch and the default step counts for that shape.

    Attributes:
        batch_size: Examples per training step.
        seq_len: Sequence length T.
        vocab_size: Rows of the stand-in embedder table; token ids are in
            `0..vocab_size-1`.
        n_classes: Output classes V; targets are in `0..V-1`.
        default_warmup: Warm-up steps when `--warmup` is not given.
        default_steps: Timed steps when `--steps` is not given.
    """

    batch_size: int
    seq_len: int
    vocab_size: int
    n_classes: int
    default_warmup: int
    default_steps: int


# Task A: 3,831 is 30% of the 113² pairs, and the 114 ids are the 113 residues plus `=`.
SHAPES = {
    "task_b": BenchShape(128, 17, 64, 64, 10, 50),
    "task_a": BenchShape(3831, 3, 114, 113, 10, 200),
}

# The injection-off `1x6` entry lets the grid estimate cost the injection ablation at a
# measured rate instead of assuming it equals the injection-on rate.
BENCH_CONFIGS = [(name, True) for name in MODEL_GRID] + [("1x6", False)]

DEFAULT_LAYOUTS = [(1, 12), (3, 4), (4, 3)]

CSV_COLUMNS = [
    "model_name",
    "n_layers",
    "n_loops",
    "input_injection",
    "d_model",
    "n_procs",
    "n_threads",
    "steps_per_sec_per_process",
    "steps_per_sec_sum",
    "block_params",
    "total_params_incl_stand_in_embedder",
    "flops_formula",
    "flops_counted",
    "batch_size",
    "seq_len",
    "vocab_size",
    "n_classes",
    "warmup_steps",
    "timed_steps",
    "cpu_model",
    "os_name",
    "os_version",
    "python_version",
    "torch_version",
    "git_commit",
]


def _int_in_range(text: str, low: int, high: int) -> int:
    value = int(text)
    if not low <= value <= high:
        raise argparse.ArgumentTypeError(f"{value} is outside the allowed range {low} to {high}")
    return value


def warmup_count(text: str) -> int:
    """Parse a warm-up step count from 0 to 1,000."""
    return _int_in_range(text, 0, 1000)


def step_count(text: str) -> int:
    """Parse a timed step count from 1 to 10,000."""
    return _int_in_range(text, 1, 10000)


def layout(text: str) -> tuple[int, int]:
    """Parse a thread layout `PxN` into `(P, N)` with both values at least 1."""
    parts = text.split("x")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise argparse.ArgumentTypeError(f"{text!r} is not of the form PxN, for example 3x4")
    n_procs, n_threads = int(parts[0]), int(parts[1])
    if n_procs < 1 or n_threads < 1:
        raise argparse.ArgumentTypeError(f"{text!r} needs P and N of at least 1")
    return n_procs, n_threads


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and check the arguments, exiting with code 2 on any rejected value.

    A missing `--warmup` or `--steps` is replaced by the selected shape's default, so the
    range checks apply only to values typed on the command line.
    """
    parser = argparse.ArgumentParser(description="Time CPU training steps per model.")
    parser.add_argument("--warmup", type=warmup_count, default=None, help="0 to 1000")
    parser.add_argument("--steps", type=step_count, default=None, help="1 to 10000")
    parser.add_argument(
        "--d-model", type=int, nargs="+", choices=(64, 128), default=[64, 128], dest="d_model"
    )
    parser.add_argument(
        "--layouts", type=layout, nargs="+", default=DEFAULT_LAYOUTS, help="PxN values"
    )
    parser.add_argument("--shape", choices=tuple(SHAPES), default="task_b")
    args = parser.parse_args(argv)
    cores = os.cpu_count() or 1
    for n_procs, n_threads in args.layouts:
        if n_procs * n_threads > cores:
            parser.error(
                f"layout {n_procs}x{n_threads} needs {n_procs * n_threads} threads, "
                f"more than the {cores} logical cores reported by the operating system"
            )
    shape = SHAPES[args.shape]
    if args.warmup is None:
        args.warmup = shape.default_warmup
    if args.steps is None:
        args.steps = shape.default_steps
    return args


def bench_config(
    model_name: str, input_injection: bool, d_model: int, n_classes: int
) -> ModelConfig:
    """Build the config of one benchmark model: 4 heads, causal, fixed loop count."""
    n_layers, n_loops = MODEL_GRID[model_name]
    return ModelConfig(
        n_layers=n_layers,
        n_loops=n_loops,
        n_classes=n_classes,
        d_model=d_model,
        n_heads=4,
        input_injection=input_injection,
        causal=True,
    )


def training_step(
    model: LoopedTransformer,
    optimizer: torch.optim.Optimizer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
) -> None:
    """Run one forward, backward, gradient clip and AdamW update.

    Args:
        model: Model being timed.
        optimizer: AdamW over the model parameters.
        tokens: Token ids, shape `(batch, T)`.
        targets: Class ids, shape `(batch,)`.
    """
    logits = model(tokens)
    # Both tasks read the answer at the last position, so the loss uses only that position.
    loss = F.cross_entropy(logits[:, -1, :], targets)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def _worker(
    model_name: str,
    input_injection: bool,
    d_model: int,
    n_threads: int,
    shape: BenchShape,
    warmup: int,
    steps: int,
    barrier: Barrier,
    queue: Queue,
) -> None:
    # The thread limit must be set before any tensor work, or PyTorch may already have
    # started its full thread pool.
    torch.set_num_threads(n_threads)
    seed_everything(0)
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(
        0, shape.vocab_size, (shape.batch_size, shape.seq_len), generator=generator
    ).to(DEVICE)
    targets = torch.randint(0, shape.n_classes, (shape.batch_size,), generator=generator).to(DEVICE)
    config = bench_config(model_name, input_injection, d_model, shape.n_classes)
    model = LoopedTransformer(config, TokenEmbedder(d_model, shape.vocab_size)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(warmup):
        training_step(model, optimizer, tokens, targets)
    # All P processes start timing together, so each rate is measured while the other
    # P - 1 processes also run, as they will in a parallel sweep.
    barrier.wait(timeout=BARRIER_TIMEOUT_S)
    start = time.perf_counter()
    for _ in range(steps):
        training_step(model, optimizer, tokens, targets)
    end = time.perf_counter()
    queue.put(steps / (end - start))


def measure(
    context: SpawnContext,
    model_name: str,
    input_injection: bool,
    d_model: int,
    layout_pn: tuple[int, int],
    shape: BenchShape,
    warmup: int,
    steps: int,
) -> list[float] | None:
    """Run P worker processes on one model and return their steps per second.

    Returns:
        The P per-process rates, or `None` if any worker exited with a non-zero code.
    """
    n_procs, n_threads = layout_pn
    barrier = context.Barrier(n_procs)
    queue = context.Queue()
    args = (model_name, input_injection, d_model, n_threads, shape, warmup, steps, barrier, queue)
    processes = [context.Process(target=_worker, args=args) for _ in range(n_procs)]
    for process in processes:
        process.start()
    # Each worker puts one small float, which fits in the pipe buffer, so joining before
    # reading the queue cannot deadlock.
    for process in processes:
        process.join()
    exit_codes = [process.exitcode for process in processes]
    if any(code != 0 for code in exit_codes):
        print(
            f"failed: {model_name} input_injection={input_injection} d_model={d_model} "
            f"layout={n_procs}x{n_threads} (exit codes {exit_codes})",
            file=sys.stderr,
        )
        return None
    return [queue.get() for _ in processes]


def cpu_model() -> str:
    """Return the CPU product name, or `unknown` if the system does not report one."""
    name = ""
    try:
        if sys.platform == "win32":
            # winreg exists only on Windows, so it is imported inside this branch.
            import winreg

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        else:
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                for line in cpuinfo:
                    if line.startswith("model name"):
                        name = line.split(":", 1)[1].strip()
                        break
    except OSError:
        name = ""
    return name or platform.processor() or "unknown"


def git_commit() -> str:
    """Return the current git commit hash, or `unknown` if git cannot report it."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO_ROOT
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def environment() -> dict[str, str]:
    """Return the machine and software fields written to every CSV row."""
    return {
        "cpu_model": cpu_model(),
        "os_name": platform.system(),
        "os_version": platform.version(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "git_commit": git_commit(),
    }


def write_csv(rows: list[dict[str, object]], shape_name: str) -> Path:
    """Write the rows to a new `results/bench/bench_<UTC timestamp>_<shape>.csv`.

    The file is opened with mode `"x"`, which fails instead of overwriting, so a CSV from
    an earlier run is never changed.
    """
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = BENCH_DIR / f"bench_{stamp}_{shape_name}.csv"
    with open(path, "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def main(argv: list[str] | None = None) -> None:
    """Run every benchmark combination, write the CSV and exit 1 if any failed."""
    args = parse_args(argv)
    shape = SHAPES[args.shape]
    env = environment()
    context = multiprocessing.get_context("spawn")
    rows = []
    failed = False
    for model_name, input_injection in BENCH_CONFIGS:
        n_layers, n_loops = MODEL_GRID[model_name]
        for d_model in args.d_model:
            config = bench_config(model_name, input_injection, d_model, shape.n_classes)
            model = LoopedTransformer(config, TokenEmbedder(d_model, shape.vocab_size))
            counts = count_parameters(model)
            flops = formula_flops(config, shape.seq_len)
            counted = counted_flops(config, shape.seq_len, 1, shape.vocab_size)
            for layout_pn in args.layouts:
                rates = measure(
                    context,
                    model_name,
                    input_injection,
                    d_model,
                    layout_pn,
                    shape,
                    args.warmup,
                    args.steps,
                )
                if rates is None:
                    failed = True
                    continue
                n_procs, n_threads = layout_pn
                print(
                    f"{model_name} input_injection={input_injection} d_model={d_model} "
                    f"layout={n_procs}x{n_threads}: {sum(rates):.2f} steps/s summed"
                )
                rows.append(
                    {
                        "model_name": model_name,
                        "n_layers": n_layers,
                        "n_loops": n_loops,
                        "input_injection": input_injection,
                        "d_model": d_model,
                        "n_procs": n_procs,
                        "n_threads": n_threads,
                        "steps_per_sec_per_process": ";".join(repr(rate) for rate in rates),
                        "steps_per_sec_sum": repr(sum(rates)),
                        "block_params": counts.block,
                        "total_params_incl_stand_in_embedder": counts.total,
                        "flops_formula": flops,
                        "flops_counted": counted,
                        "batch_size": shape.batch_size,
                        "seq_len": shape.seq_len,
                        "vocab_size": shape.vocab_size,
                        "n_classes": shape.n_classes,
                        "warmup_steps": args.warmup,
                        "timed_steps": args.steps,
                        **env,
                    }
                )
    path = write_csv(rows, args.shape)
    print(f"wrote {len(rows)} rows to {path.relative_to(REPO_ROOT).as_posix()}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

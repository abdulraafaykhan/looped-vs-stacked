"""Estimate the wall-clock time of the planned Task B runs from measured step rates.

The script reads one or more CSVs written by `scripts/bench_speed.py`, takes the
per-process training steps per second of each benchmark model, width and thread layout,
and prints how long the 69 planned Task B runs (tuning, final seeds, random-loop and
injection-off runs) take for each given number S of training steps per run. It also prints
how many steps fit in a 15-minute and a 40-minute run, the 10 optional random-loop runs on
a separate line, and marks every single run longer than 2 hours. The M1 report quotes its
output to choose sizes and step counts for M3. Task A rows are printed on their own lines
and never enter the Task B total.

Run from the repository root:

    uv run python scripts/estimate_grid.py --bench-csv results/bench/bench_<timestamp>_task_b.csv --steps 5000 10000 20000

The values 5,000, 10,000 and 20,000 are planning inputs, not results.
"""  # noqa: E501
# The noqa above lets the run command stay on one line, so it can be copied into
# PowerShell as is; ruff reads a noqa for a multi-line string at the end of the string.

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from looped_vs_stacked.models.config import MODEL_GRID

MAX_STEPS = 1_000_000
LEARNING_RATES = (3e-4, 1e-3, 3e-3)
N_FINAL_SEEDS = 5
SINGLE_RUN_LIMIT_H = 2.0
LEAVE_OUT_STATEMENT = "Estimate leaves out evaluation time and process start-up time."

# Shapes are (batch size, T, vocab_size, V), the same values bench_speed.py writes.
TASK_B_SHAPE = (128, 17, 64, 64)
TASK_A_SHAPE = (3831, 3, 114, 113)
SHAPE_COLUMNS = ["batch_size", "seq_len", "vocab_size", "n_classes"]


@dataclass(frozen=True)
class PlannedRun:
    """One planned Task B training run.

    Attributes:
        model_name: Grid model name `<k>x<L>`.
        input_injection: Whether the run uses input injection; selects which measured
            rate the run is costed at.
        purpose: One of `tuning`, `final`, `random_loops` or `injection_off`.
    """

    model_name: str
    input_injection: bool
    purpose: str


def run_plan() -> list[PlannedRun]:
    """Return the 69 planned Task B runs.

    The plan holds 21 tuning runs (7 models at 3 learning rates), 35 final runs (7 models
    at 5 seeds), 5 random-loop `1x6` runs, and 8 injection-off `1x6` runs (3 tuning and
    5 final). Only the injection-off runs have `input_injection` false. Random-loop runs
    are costed at the fixed-loop rate of the same model, because the mean loop count of
    the random-loop range equals the configured L.
    """
    plan = [PlannedRun(name, True, "tuning") for name in MODEL_GRID for _ in LEARNING_RATES]
    plan += [PlannedRun(name, True, "final") for name in MODEL_GRID for _ in range(N_FINAL_SEEDS)]
    plan += [PlannedRun("1x6", True, "random_loops") for _ in range(N_FINAL_SEEDS)]
    plan += [PlannedRun("1x6", False, "injection_off") for _ in LEARNING_RATES]
    plan += [PlannedRun("1x6", False, "injection_off") for _ in range(N_FINAL_SEEDS)]
    return plan


def optional_runs() -> list[PlannedRun]:
    """Return the 10 optional random-loop runs: 5 for `2x3` and 5 for `3x2`."""
    return [
        PlannedRun(name, True, "random_loops")
        for name in ("2x3", "3x2")
        for _ in range(N_FINAL_SEEDS)
    ]


def per_process_rate(row: pd.Series) -> float:
    """Return the mean of the P per-process steps-per-second values of one CSV row.

    The CSV joins the P values with `;` in the `steps_per_sec_per_process` column.
    """
    values = [float(value) for value in str(row["steps_per_sec_per_process"]).split(";")]
    return sum(values) / len(values)


def total_hours(
    plan: list[PlannedRun], rates: dict[tuple[str, bool], float], steps: int, n_procs: int
) -> float:
    """Return the wall-clock hours of `plan` when P runs share the machine at a time.

    The total is `(sum over runs of S / r) / P / 3600`, rounded to one decimal place,
    where r is the per-process rate of the run's `(model_name, input_injection)`.

    Args:
        plan: Runs to cost.
        rates: Per-process steps per second keyed by `(model_name, input_injection)`.
        steps: S, training steps per run.
        n_procs: P, runs that execute at the same time.
    """
    seconds = sum(steps / rates[(run.model_name, run.input_injection)] for run in plan)
    return round(seconds / n_procs / 3600, 1)


def steps_count(text: str) -> int:
    """Parse one steps-per-run value S from 1 to 1,000,000."""
    value = int(text)
    if not 1 <= value <= MAX_STEPS:
        raise argparse.ArgumentTypeError(f"{value} is outside the allowed range 1 to {MAX_STEPS}")
    return value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse the arguments, exiting with code 2 before any file is read on a bad value."""
    parser = argparse.ArgumentParser(description="Estimate Task B grid time from bench CSVs.")
    parser.add_argument("--bench-csv", type=Path, nargs="+", required=True, dest="bench_csv")
    parser.add_argument(
        "--steps", type=steps_count, nargs="+", required=True, help="S values, 1 to 1000000"
    )
    return parser.parse_args(argv)


def _shape(row: pd.Series) -> tuple[int, ...]:
    return tuple(int(row[column]) for column in SHAPE_COLUMNS)


def _layout(row: pd.Series) -> str:
    return f"{int(row['n_procs'])}x{int(row['n_threads'])}"


def _label(model_name: str, input_injection: bool, d_model: int, layout: str) -> str:
    return f"{model_name} input_injection={input_injection} d_model={d_model} layout={layout}"


def _row_label(row: pd.Series) -> str:
    return _label(
        row["model_name"], bool(row["input_injection"]), int(row["d_model"]), _layout(row)
    )


def _rate_line(row: pd.Series) -> str:
    rate = per_process_rate(row)
    return (
        f"  {_row_label(row)}: r = {rate:.3f} steps/s per process, "
        f"{math.floor(rate * 900)} steps in 15 min, {math.floor(rate * 2400)} steps in 40 min"
    )


def report_lines(rows: pd.DataFrame, steps_values: list[int]) -> tuple[list[str], bool]:
    """Build the full report for the given bench rows and S values.

    Groups are `(d_model, layout)` pairs of Task B rows. A group is costed only if it has
    a rate for every `(model_name, input_injection)` in the run plan. If two rows give the
    same combination, the later row is used for the totals.

    Args:
        rows: Bench CSV rows, with `input_injection` as bool.
        steps_values: S values in the order given on the command line.

    Returns:
        The report lines, and a flag that is true when at least one group was costed.
    """
    plan = run_plan()
    extra = optional_runs()
    needed = list(dict.fromkeys((run.model_name, run.input_injection) for run in plan))
    all_rows = [row for _, row in rows.iterrows()]
    task_b = [row for row in all_rows if _shape(row) == TASK_B_SHAPE]
    task_a = [row for row in all_rows if _shape(row) == TASK_A_SHAPE]

    groups: dict[tuple[int, str], dict[tuple[str, bool], float]] = {}
    group_rows: dict[tuple[int, str], list[pd.Series]] = {}
    for row in task_b:
        key = (int(row["d_model"]), _layout(row))
        groups.setdefault(key, {})[(row["model_name"], bool(row["input_injection"]))] = (
            per_process_rate(row)
        )
        group_rows.setdefault(key, []).append(row)

    lines = ["Task B shape (batch 128, T 17, vocab_size 64, V 64), steps per run of 15 and 40 min:"]
    lines += [_rate_line(row) for row in task_b]
    if not task_b:
        lines.append("  no Task B rows found")
    costable = []
    for (d_model, layout), rates in groups.items():
        missing = [config for config in needed if config not in rates]
        for model_name, input_injection in missing:
            lines.append(f"missing rate: {_label(model_name, input_injection, d_model, layout)}")
        if not missing:
            costable.append((d_model, layout))

    if task_a:
        lines.append(
            "Task A shape (batch 3831, T 3, vocab_size 114, V 113), not part of the Task B total:"
        )
        lines += [_rate_line(row) for row in task_a]

    for steps in steps_values:
        lines.append(f"S = {steps} training steps per Task B run")
        for (d_model, layout), rates in groups.items():
            n_procs = int(layout.split("x")[0])
            if (d_model, layout) in costable:
                lines.append(
                    f"  d_model={d_model} layout={layout}: {len(plan)} planned runs take "
                    f"{total_hours(plan, rates, steps, n_procs)} h"
                )
                lines.append(
                    f"  d_model={d_model} layout={layout}: {len(extra)} optional random-loop "
                    f"runs (2x3, 3x2) take {total_hours(extra, rates, steps, n_procs)} h, "
                    f"not added to the {len(plan)}-run total"
                )
            else:
                lines.append(
                    f"  d_model={d_model} layout={layout}: {len(plan)}-run total left out, "
                    "rates missing"
                )
            for row in group_rows[(d_model, layout)]:
                hours = steps / per_process_rate(row) / 3600
                if hours > SINGLE_RUN_LIMIT_H:
                    lines.append(
                        f"  {_row_label(row)}: one run takes {hours:.2f} h, "
                        "EXCEEDS 2 h LIMIT, needs approval"
                    )

    lines.append(LEAVE_OUT_STATEMENT)
    return lines, bool(costable)


def read_rows(paths: list[Path]) -> pd.DataFrame | None:
    """Read and stack the bench CSVs, or return `None` if none can be read.

    A path that cannot be read is named on stderr and skipped.
    """
    frames = []
    for path in paths:
        try:
            # Read as text so a single per-process value keeps every digit `repr` wrote.
            frame = pd.read_csv(path, dtype={"steps_per_sec_per_process": str})
        except OSError as error:
            print(f"cannot read bench CSV {path}: {error}", file=sys.stderr)
            continue
        frame["input_injection"] = frame["input_injection"].astype(str) == "True"
        frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def main(argv: list[str] | None = None) -> None:
    """Print the estimate, and exit 1 if no CSV can be read or no group can be costed."""
    args = parse_args(argv)
    rows = read_rows(args.bench_csv)
    if rows is None:
        sys.exit(1)
    lines, costed = report_lines(rows, args.steps)
    print("\n".join(lines))
    if not costed:
        sys.exit(1)


if __name__ == "__main__":
    main()

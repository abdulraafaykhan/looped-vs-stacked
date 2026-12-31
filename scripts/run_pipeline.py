r"""Run the stages of a Plan_File in order, several Runs at a time, and resume after a stop.

Each Run is one `scripts/run_experiment.py` process. Stages run one after another; inside
a stage up to P Runs run at the same time, each with N PyTorch threads and
`OMP_NUM_THREADS` and `MKL_NUM_THREADS` set to N. Before the first Run starts, every
selected stage is checked against the thread budget P·N ≤ 5. A Run whose metrics.json
exists is skipped, so starting the same command again after a stop or a crash finishes
only the missing Runs and leaves every metrics.json unchanged. After a stage marked
`selects: true`, `results/task_b_tuning/selected_hparams.json` is rewritten from every
tuning record. Each Run's output goes to `<logs-dir>/pipeline/<stage>__<run name>.log`;
start, finish and failure lines with a UTC time go to this script's stdout. See
docs/METHODS.md section 20.

Stage selection:

- Without `--stages`, every stage runs except stages with `run_by_default: false` and,
  unless `--include-optional` is given, stages with `optional: true`. In
  `configs/plans/main.yaml` the default launch runs tune_grid, final_grid, variants_a,
  variants_b and task_a. optional_random needs `--include-optional`.
- task_a_more_seeds has `run_by_default: false`, so no launch without `--stages` runs it,
  with or without `--include-optional`. It runs only when named in `--stages`.
- With `--stages`, exactly the named stages run, in plan order.

`--processes` and `--threads` replace the plan's P and N. Stages with their own
`processes` keep it, and Task A Runs take their threads from their config.

Exit codes: 0 when every selected stage finished; 1 when a Run failed (the other Runs of
its stage finish first and no later stage starts) or a stage could not be expanded, for
example a missing selected learning rate; 2 for a bad argument, a bad plan file, or a
stage over the thread budget, before any Run starts.

Launch the main plan in the background, from the repository root in PowerShell:

    New-Item -ItemType Directory -Force logs\pipeline
    Start-Process -FilePath "uv" -ArgumentList "run python scripts/run_pipeline.py --plan configs/plans/main.yaml" -RedirectStandardOutput "logs\pipeline\pipeline.out.log" -RedirectStandardError "logs\pipeline\pipeline.err.log" -WindowStyle Hidden -PassThru

Stop it, with the Id that Start-Process printed; /T also stops the Run processes:

    taskkill /T /F /PID <Id>

Resume by running the same Start-Process command again. Start-Process overwrites the two
log files, so copy them first if the old log is needed.

Run the Task A seeds 1 to 4 later, by name, with their own log files:

    Start-Process -FilePath "uv" -ArgumentList "run python scripts/run_pipeline.py --plan configs/plans/main.yaml --stages task_a_more_seeds" -RedirectStandardOutput "logs\pipeline\task_a_more_seeds.out.log" -RedirectStandardError "logs\pipeline\task_a_more_seeds.err.log" -WindowStyle Hidden -PassThru
"""  # noqa: E501
# The noqa above lets the commands stay on one line each, so they can be copied into
# PowerShell as is.

import argparse
import dataclasses
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from looped_vs_stacked.pipeline import (
    RunSpec,
    build_command,
    check_thread_budget,
    expand_stage,
    load_plan,
    pending_runs,
    read_selected,
    select_stages,
    selected_hparams_path,
    stage_layout,
    write_selection,
)

RUN_EXPERIMENT = Path(__file__).resolve().with_name("run_experiment.py")


@dataclasses.dataclass
class ActiveRun:
    """A Run whose process has been started and not yet collected."""

    name: str
    log_path: Path
    log_file: IO[str]
    process: subprocess.Popen


def _say(message: str) -> None:
    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"{stamp} {message}", flush=True)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the stages of a plan file with resume.")
    parser.add_argument("--plan", type=Path, required=True, help="YAML plan file")
    parser.add_argument("--stages", nargs="+", help="run exactly these stages")
    parser.add_argument(
        "--include-optional", action="store_true", help="also run stages marked optional"
    )
    parser.add_argument("--processes", type=int, help="replace the plan's P")
    parser.add_argument("--threads", type=int, help="replace the plan's N")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs"))
    parser.add_argument(
        "--poll-seconds", type=float, default=5.0, help="seconds between process checks"
    )
    return parser


def _start(run: RunSpec, stage: str, results_dir: Path, logs_dir: Path) -> ActiveRun:
    name = run.paths(results_dir, logs_dir).run_name
    log_path = logs_dir / "pipeline" / f"{stage}__{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    # Some BLAS and OpenMP builds read these at import time, before set_num_threads runs.
    env = {**os.environ, "OMP_NUM_THREADS": str(run.threads), "MKL_NUM_THREADS": str(run.threads)}
    process = subprocess.Popen(
        build_command(run, RUN_EXPERIMENT, results_dir, logs_dir),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )
    _say(f"start {name} (pid {process.pid}, {run.threads} threads), log {log_path}")
    return ActiveRun(name, log_path, log_file, process)


def run_stage(
    stage: str,
    runs: list[RunSpec],
    processes: int,
    results_dir: Path,
    logs_dir: Path,
    poll_seconds: float,
) -> list[ActiveRun]:
    """Run `runs` with at most `processes` at a time and return the failed ones."""
    waiting = list(runs)
    active: list[ActiveRun] = []
    failed: list[ActiveRun] = []
    while waiting or active:
        while waiting and len(active) < processes:
            active.append(_start(waiting.pop(0), stage, results_dir, logs_dir))
        time.sleep(poll_seconds)
        still_running = []
        for item in active:
            code = item.process.poll()
            if code is None:
                still_running.append(item)
                continue
            item.log_file.close()
            if code == 0:
                _say(f"done {item.name}")
            else:
                _say(f"FAILED {item.name} with exit code {code}, log {item.log_path}")
                failed.append(item)
        active = still_running
    return failed


def main(argv: list[str] | None = None) -> int:
    """Check the plan and the thread budget, then run the selected stages in order.

    Args:
        argv: Command-line arguments without the program name; `None` reads `sys.argv`.

    Returns:
        0, 1 or 2 as described in the module docstring.
    """
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        plan = load_plan(args.plan)
        stages = select_stages(plan, args.stages, args.include_optional)
    except (OSError, ValueError) as error:
        parser.error(f"{args.plan}: {error}")
    if args.processes is not None:
        plan = dataclasses.replace(plan, processes=args.processes)
    if args.threads is not None:
        plan = dataclasses.replace(plan, threads=args.threads)

    layouts = {}
    for stage in stages:
        try:
            layouts[stage.name] = stage_layout(plan, stage)
            check_thread_budget(*layouts[stage.name])
        except (OSError, ValueError) as error:
            print(f"stage {stage.name}: {error}", file=sys.stderr)
            return 2

    for stage in stages:
        processes, threads = layouts[stage.name]
        try:
            runs = expand_stage(stage, read_selected(args.results_dir), threads)
        except (KeyError, OSError, ValueError) as error:
            _say(f"stage {stage.name}: cannot list its runs: {error}")
            return 1
        pending = pending_runs(runs, args.results_dir, args.logs_dir)
        _say(
            f"stage {stage.name}: {len(runs)} runs, {len(runs) - len(pending)} finished, "
            f"{len(pending)} to start, {processes} x {threads} threads"
        )
        failed = run_stage(
            stage.name, pending, processes, args.results_dir, args.logs_dir, args.poll_seconds
        )
        if failed:
            _say(f"stage {stage.name}: {len(failed)} runs failed; no later stage starts")
            return 1
        if stage.selects:
            selection = write_selection(args.results_dir)
            path = selected_hparams_path(args.results_dir)
            _say(f"wrote {path} with {len(selection)} configurations")
        _say(f"stage {stage.name}: finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())

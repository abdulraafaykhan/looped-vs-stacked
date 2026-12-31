"""Print the Task B pilot length and turn the Pilot Runs into the Pilot_Summary.

`pilot-length` prints the Step_Cap and the Pilot length for one width, which go into the
Pilot configs. `summarize` reads the Pilot metrics.json files under
`<pilot-root>/<model>/fixed_d<d>/seed_1000/`, applies the width rule, the step-count rule
and the stop gate from `looped_vs_stacked.pilot`, prints the result and writes
`<pilot-root>/pilot_summary.json`. See docs/METHODS.md section 19.

Run from the repository root:

    uv run python scripts/choose_steps.py pilot-length --d-model 128
    uv run python scripts/choose_steps.py summarize

Exit codes of `summarize`: 0 when the gate passed, 1 when it failed or a d = 128 Pilot
metrics.json is missing, 3 when a d = 128
Plateau_Step is above the cap and no d = 64 Pilot exists yet (run the `pilot_d64` stage).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from looped_vs_stacked.pilot import (
    GATE_LOW,
    choose_steps,
    pilot_steps,
    plateau_step,
    step_cap,
    stop_gate,
    width_ok,
)
from looped_vs_stacked.runs import write_json_atomic

BENCH_CSV = Path("results/bench/bench_20261231T153335Z_task_b.csv")
PILOT_ROOT = Path("results/task_b_pilot")
PILOT_MODELS = ("6x1", "1x6")
PILOT_SEED = 1000
GATE_MODEL = "6x1"
GATE_HOP = 1
EXIT_GATE_FAILED = 1
EXIT_NEEDS_D64 = 3


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Task B pilot length and Pilot_Summary.")
    commands = parser.add_subparsers(dest="command", required=True)
    length = commands.add_parser("pilot-length", help="print Step_Cap and pilot length")
    length.add_argument("--d-model", type=int, required=True)
    length.add_argument("--bench-csv", type=Path, default=BENCH_CSV)
    summarize = commands.add_parser("summarize", help="write the Pilot_Summary")
    summarize.add_argument("--pilot-root", type=Path, default=PILOT_ROOT)
    summarize.add_argument("--bench-csv", type=Path, default=BENCH_CSV)
    return parser


def _missing_runs(pilot_root: Path, d_model: int) -> list[Path]:
    """Return the Pilot Run folders at `d_model` that have no metrics.json."""
    folders = [pilot_root / m / f"fixed_d{d_model}" / f"seed_{PILOT_SEED}" for m in PILOT_MODELS]
    return [folder for folder in folders if not (folder / "metrics.json").exists()]


def _load_pilot(pilot_root: Path, d_model: int) -> dict[str, dict]:
    """Return `{model: metrics}` for both Pilot Runs at `d_model`."""
    records = {}
    for model in PILOT_MODELS:
        path = pilot_root / model / f"fixed_d{d_model}" / f"seed_{PILOT_SEED}" / "metrics.json"
        records[model] = json.loads(path.read_text(encoding="utf-8"))
    return records


def _width_entry(records: dict[str, dict], cap: int) -> dict:
    """Step_Cap, pilot length, Plateau_Steps and width rule of one width."""
    plateaus = {
        model: plateau_step([tuple(point) for point in record["val_curve"]])
        for model, record in records.items()
    }
    return {
        "step_cap": cap,
        "pilot_steps": pilot_steps(cap),
        "plateau_steps": plateaus,
        "width_ok": width_ok(list(plateaus.values()), cap),
    }


def summarize(pilot_root: Path, bench_csv: Path) -> int:
    """Write the Pilot_Summary and return the exit code described in the module docstring.

    Missing d = 128 Pilot Runs also give exit code 1, with the missing folders printed.
    """
    missing = _missing_runs(pilot_root, 128)
    if missing:
        print("missing Pilot metrics.json in: " + ", ".join(f.as_posix() for f in missing))
        return EXIT_GATE_FAILED
    bench = pd.read_csv(bench_csv)
    runs = {128: _load_pilot(pilot_root, 128)}
    if not _missing_runs(pilot_root, 64):
        runs[64] = _load_pilot(pilot_root, 64)
    widths = {str(d): _width_entry(r, step_cap(bench, d)) for d, r in runs.items()}
    if widths["128"]["width_ok"]:
        chosen_d = 128
    elif 64 in runs:
        chosen_d = 64
    else:
        print("d = 128 Plateau_Step above Step_Cap; run:")
        print(
            "uv run python scripts/run_pipeline.py --plan configs/plans/task_b_pilot.yaml"
            " --stages pilot_d64"
        )
        return EXIT_NEEDS_D64
    entry = widths[str(chosen_d)]
    steps, cap_binds = choose_steps(list(entry["plateau_steps"].values()), entry["step_cap"])
    # JSON stores the hop keys of per_hop as strings.
    hop = runs[chosen_d][GATE_MODEL]["val"]["per_hop"][str(GATE_HOP)]
    gate = {"model": GATE_MODEL, "hop": GATE_HOP, "correct": hop["correct"], "n": hop["n"]}
    gate.update(stop_gate(hop["correct"], hop["n"]))
    gate["threshold"] = GATE_LOW
    summary = {
        "bench_csv": bench_csv.as_posix(),
        "widths": widths,
        "chosen": {"d_model": chosen_d, "steps": steps, "cap_binds": cap_binds},
        "gate": gate,
    }
    write_json_atomic(pilot_root / "pilot_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0 if gate["passed"] else EXIT_GATE_FAILED


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments and run one subcommand; return the exit code."""
    args = _parser().parse_args(argv)
    if args.command == "pilot-length":
        cap = step_cap(pd.read_csv(args.bench_csv), args.d_model)
        print(f"step_cap {cap}")
        print(f"pilot_steps {pilot_steps(cap)}")
        return 0
    return summarize(args.pilot_root, args.bench_csv)


if __name__ == "__main__":
    sys.exit(main())

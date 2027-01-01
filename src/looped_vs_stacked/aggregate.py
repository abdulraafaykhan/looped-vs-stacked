"""Load the final Runs of the Task B main grid and turn them into record-level tables.

The M3 Pipeline writes one `metrics.json` per final Run under
`results/task_b/<model>/fixed/seed_<n>/`. This module sits between those records and the
RQ1 and RQ4 tables: `expected_runs` reads the Runs the `final_grid` stage of the plan
should produce, `load_records` reads the records that exist, `check_records` stops on a
record that is incomplete or does not belong to the grid, and `per_hop_frame`,
`per_seed_frame` and `coverage_frame` copy the record values into pandas DataFrames.
Later steps summarise these frames over seeds and write them to `results/aggregated/`.
See docs/METHODS.md section 21.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from looped_vs_stacked.metrics import CHANCE_TASK_B
from looped_vs_stacked.pipeline import load_plan
from looped_vs_stacked.runs import TASK_B_DIRS, run_paths, task_b_folder

FINAL_STAGE = "final_grid"
HOPS = tuple(range(1, 13))
IN_RANGE = (1, 2, 3, 4, 5, 6)
OUT_OF_RANGE = (7, 8, 9, 10, 11, 12)
PAIRS = (
    ("1x6", "6x1"),
    ("1x6", "1x1"),
    ("2x3", "6x1"),
    ("3x2", "6x1"),
    ("2x3", "2x1"),
    ("3x2", "3x1"),
)
CLOSE_MARGIN = 0.05
FLOP_RATIO_MIN = 0.95
SETTING_FIELDS = (
    ("hparams", "steps"),
    ("hparams", "d_model"),
    ("hparams", "batch_size"),
    ("hparams", "warmup_steps"),
    ("hparams", "schedule"),
    ("config", "eval_per_hop"),
)
"""Settings that must agree over the whole main grid (docs/METHODS.md section 21)."""

MODEL_FIELDS = (("parameters", "block"), ("parameters", "total"), ("flops", "forward_per_example"))
"""Values that must agree between the seeds of one model."""

RECORD_FIELDS = (
    ("role",),
    *SETTING_FIELDS,
    *MODEL_FIELDS,
    ("hparams", "lr"),
    ("hparams", "input_injection"),
    ("wall_clock", "train_seconds"),
    ("wall_clock", "inference_seconds_per_1000"),
    ("wall_clock", "under_load"),
    ("environment", "git_commit"),
    ("environment", "git_dirty"),
    ("best_step",),
    ("steps_to_90",),
    ("diverged",),
    ("diverged_step",),
    ("loss_spikes",),
    ("val", "in_range_mean"),
    ("test", "in_range_mean"),
    ("test", "out_of_range_mean"),
)
"""Fields outside `per_hop` that the frames read; `check_records` requires each one."""

HOP_FIELDS = ("correct", "n", "accuracy", "wilson_low", "wilson_high")
"""Fields of each `test.per_hop` entry copied into the per-hop frame."""

RANGE_MEAN_TOLERANCE = 1e-12

OUTPUT_FILES = {
    "per_hop": "task_b_main_per_hop.csv",
    "per_seed": "task_b_main_per_seed.csv",
    "summary": "task_b_main_summary.csv",
    "paired": "task_b_main_paired.csv",
    "cost": "task_b_main_cost.csv",
    "coverage": "task_b_main_coverage.csv",
    "hypotheses": "task_b_main_hypotheses.csv",
}

PER_HOP_COLUMNS = (
    "model",
    "variant",
    "seed",
    "hop",
    "in_range",
    "correct",
    "n",
    "accuracy",
    "wilson_low",
    "wilson_high",
    "val_accuracy",
    "chance",
)
PER_SEED_COLUMNS = (
    "model",
    "variant",
    "seed",
    "lr",
    "steps",
    "d_model",
    "in_range",
    "out_of_range",
    "gap",
    "val_in_range",
    "best_step",
    "steps_to_90",
    "diverged",
    "diverged_step",
    "loss_spikes",
    "params_block",
    "params_total",
    "flops_forward_per_example",
    "train_flops_to_90",
    "train_seconds",
    "inference_seconds_per_1000",
    "under_load",
    "git_commit",
    "git_dirty",
    "chance",
)
# These may be null in a record; the pandas Int64 type writes them as integers with
# empty cells, where a float column would write 1200.0 and NaN.
NULLABLE_INT_COLUMNS = ("steps_to_90", "diverged_step", "train_flops_to_90")
COVERAGE_COLUMNS = ("model", "variant", "seed", "status")


class AggregationError(ValueError):
    """A plan or record the aggregator cannot use; the message names the file and field."""


@dataclass(frozen=True)
class ExpectedRun:
    """One Run the `final_grid` stage should produce.

    Attributes:
        model: Model name, for example `1x6`.
        variant: Variant, `fixed` for the main grid.
        seed: Final seed.
    """

    model: str
    variant: str
    seed: int


def expected_runs(plan_path: Path, stage: str = FINAL_STAGE) -> list[ExpectedRun]:
    """Return the Runs of one final stage of a Plan_File, models in plan order, then seeds.

    The plan is the only list of models and seeds, so the aggregator cannot disagree
    with the Pipeline about which Runs exist. See docs/METHODS.md section 21.

    Args:
        plan_path: Path of the Plan_File, usually `configs/plans/main.yaml`.
        stage: Name of the stage.

    Returns:
        One `ExpectedRun` per (model, seed), seeds ascending within each model.

    Raises:
        AggregationError: If the stage is missing, has more than one group, or its role
            is not `final`.
    """
    plan = load_plan(plan_path)
    stages = {s.name: s for s in plan.stages}
    if stage not in stages:
        raise AggregationError(f"{plan_path}: no stage named {stage}")
    groups = stages[stage].groups
    if len(groups) != 1:
        raise AggregationError(f"{plan_path}: stage {stage} must have one group, has {len(groups)}")
    group = groups[0]
    if group.get("role") != "final":
        raise AggregationError(
            f"{plan_path}: stage {stage} has role {group.get('role')!r}, expected final"
        )
    return [
        ExpectedRun(model=model, variant=group["variant"], seed=seed)
        for model in group["models"]
        for seed in sorted(group["seeds"])
    ]


def record_path(results_dir: Path, run: ExpectedRun) -> Path:
    """Return the record location of `run`.

    The path is `<results_dir>/task_b/<model>/<variant>/seed_<n>/metrics.json`, from
    `runs.run_paths` and `runs.task_b_folder` with role `final`, the same functions the
    run script writes with. A final folder name holds neither the learning rate nor the
    width, so both are passed as 0. See docs/METHODS.md section 21.
    """
    folder = task_b_folder("final", run.model, run.variant, 0.0, 0)
    return run_paths(results_dir, Path("logs"), folder, run.seed).metrics


def _read_json(path: Path) -> dict:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise AggregationError(f"{path}: not valid JSON ({error})") from error
    if not isinstance(record, dict):
        raise AggregationError(f"{path}: expected a JSON object")
    return record


def load_records(
    results_dir: Path, expected: Sequence[ExpectedRun]
) -> tuple[dict[ExpectedRun, dict], list[Path]]:
    """Read the records of the Expected_Runs that exist, and find the extra Runs.

    An extra Run is a `metrics.json` under `<results_dir>/task_b/*/<variant>/seed_*/` for a
    Variant of the expected set that is not itself expected, for example a `fixed` seed 7.
    Folders of other Variants (`random`, `noinj`) belong to later stages and are not
    extras. See docs/METHODS.md section 21.

    Args:
        results_dir: Root of the results, usually `results`.
        expected: The Expected_Runs.

    Returns:
        The parsed records of the present Runs, in the order of `expected`, and the
        sorted paths of the extra Runs, which are not read.

    Raises:
        AggregationError: If a record is not valid JSON or not a JSON object.
    """
    present = {}
    for run in expected:
        path = record_path(results_dir, run)
        if path.exists():
            present[run] = _read_json(path)
    expected_paths = {record_path(results_dir, run) for run in expected}
    final_dir = Path(results_dir) / TASK_B_DIRS["final"]
    found = {
        path
        for variant in sorted({run.variant for run in expected})
        for path in final_dir.glob(f"*/{variant}/seed_*/metrics.json")
    }
    return present, sorted(found - expected_paths)


def _field(record: Mapping, field: Sequence[str], source: Path) -> object:
    value: object = record
    for key in field:
        if not isinstance(value, Mapping) or key not in value:
            raise AggregationError(f"{source}: missing field {'.'.join(field)}")
        value = value[key]
    return value


def _test_accuracies(record: Mapping, hops: Sequence[int]) -> list[float]:
    return [record["test"]["per_hop"][str(k)]["accuracy"] for k in hops]


def _mean(values: Sequence[float]) -> float:
    # Same summation order as metrics.per_hop_summary, so a record written by the run
    # script matches the recomputed value exactly.
    return sum(values) / len(values)


def _check_one(record: Mapping, run: ExpectedRun, source: Path) -> None:
    for field in RECORD_FIELDS:
        _field(record, field, source)
    if record["role"] != "final":
        raise AggregationError(f"{source}: field role is {record['role']!r}, expected final")
    if run.variant == "fixed" and record["hparams"]["input_injection"] is not True:
        raise AggregationError(
            f"{source}: field hparams.input_injection must be true for Variant fixed"
        )
    hop_keys = _field(record, ("test", "per_hop"), source)
    wanted = [str(k) for k in HOPS]
    if not isinstance(hop_keys, Mapping) or set(hop_keys) != set(wanted):
        raise AggregationError(f"{source}: field test.per_hop must hold hop keys 1 to 12")
    for k in wanted:
        for name in HOP_FIELDS:
            _field(record, ("test", "per_hop", k, name), source)
        _field(record, ("val", "per_hop", k, "accuracy"), source)
    for name, hops in (("in_range_mean", IN_RANGE), ("out_of_range_mean", OUT_OF_RANGE)):
        stored = record["test"][name]
        recomputed = _mean(_test_accuracies(record, hops))
        if not isinstance(stored, int | float) or abs(stored - recomputed) > RANGE_MEAN_TOLERANCE:
            raise AggregationError(
                f"{source}: field test.{name} is {stored!r}, recomputed {recomputed!r}"
            )


def _check_agree(
    records: Mapping[ExpectedRun, dict], field: Sequence[str], results_dir: Path, scope: str
) -> None:
    by_value: dict[str, list[str]] = {}
    for run, record in records.items():
        value = repr(_field(record, field, record_path(results_dir, run)))
        by_value.setdefault(value, []).append(str(record_path(results_dir, run)))
    if len(by_value) > 1:
        values = "; ".join(f"{value} in {', '.join(files)}" for value, files in by_value.items())
        raise AggregationError(f"{scope}: field {'.'.join(field)} differs: {values}")


def check_records(records: Mapping[ExpectedRun, dict], results_dir: Path) -> None:
    """Stop on a record that is incomplete, not final, or inconsistent with the others.

    Per record: every field the frames read exists, `role` is `final`,
    `hparams.input_injection` is true for Variant `fixed`, `test.per_hop` holds the keys
    `"1"` to `"12"`, and the stored `test.in_range_mean` and `test.out_of_range_mean`
    equal the means of the test accuracies over k = 1 to 6 and k = 7 to 12 within 1e-12.
    Across the grid, each `SETTING_FIELDS` value agrees; within a model, each
    `MODEL_FIELDS` value agrees. See docs/METHODS.md section 21.

    Args:
        records: Parsed records of the present Runs, from `load_records`.
        results_dir: The root they were read from, used to name files in messages.

    Raises:
        AggregationError: At the first failed check. The message names the file and the
            field; for a disagreement it names the field and each value with its files,
            and for a disagreement within a model it also names the model.
    """
    for run, record in records.items():
        _check_one(record, run, record_path(results_dir, run))
    for field in SETTING_FIELDS:
        _check_agree(records, field, results_dir, "main grid")
    for model in dict.fromkeys(run.model for run in records):
        of_model = {run: record for run, record in records.items() if run.model == model}
        for field in MODEL_FIELDS:
            _check_agree(of_model, field, results_dir, f"model {model}")


def _frame(rows: list[dict], columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(columns))
    for column in NULLABLE_INT_COLUMNS:
        if column in frame.columns and rows:
            frame[column] = pd.array(frame[column].tolist(), dtype="Int64")
    return frame


def per_hop_frame(records: Mapping[ExpectedRun, dict]) -> pd.DataFrame:
    """Copy the per-hop test counts and accuracies of each record into one frame.

    One row per (model, variant, seed, hop) for hops 1 to 12, in the order of `records`
    and then hop. `correct`, `n`, `accuracy` (`correct / n`), `wilson_low` and
    `wilson_high` come from `test.per_hop`, `val_accuracy` from `val.per_hop`; `in_range`
    is true for k = 1 to 6 and `chance` is 1/64. See docs/METHODS.md section 21.

    Args:
        records: Checked records, from `load_records` and `check_records`.

    Returns:
        A frame with the columns `PER_HOP_COLUMNS`; header only when `records` is empty.
    """
    rows = []
    for run, record in records.items():
        for k in HOPS:
            test = record["test"]["per_hop"][str(k)]
            rows.append(
                {
                    "model": run.model,
                    "variant": run.variant,
                    "seed": run.seed,
                    "hop": k,
                    "in_range": k in IN_RANGE,
                    **{name: test[name] for name in HOP_FIELDS},
                    "val_accuracy": record["val"]["per_hop"][str(k)]["accuracy"],
                    "chance": CHANCE_TASK_B,
                }
            )
    return _frame(rows, PER_HOP_COLUMNS)


def per_seed_frame(records: Mapping[ExpectedRun, dict]) -> pd.DataFrame:
    """Write one row per record with its range accuracies, training record and cost.

    `in_range` is the mean of the test accuracies over k = 1 to 6, `out_of_range` the
    mean over k = 7 to 12, each hop with equal weight, and `gap = in_range -
    out_of_range`. `train_flops_to_90 = 3 · F · B · steps_to_90` with F the forward FLOPs
    per example and B the batch size, empty when `steps_to_90` is null. Every other
    column is copied from the record: `lr`, `steps`, `d_model` from `hparams`,
    `val_in_range` from `val.in_range_mean`, the parameter, FLOP and wall-clock fields,
    and the git commit and dirty flag. See docs/METHODS.md section 21.

    Args:
        records: Checked records, from `load_records` and `check_records`.

    Returns:
        A frame with the columns `PER_SEED_COLUMNS`; header only when `records` is empty.
    """
    rows = []
    for run, record in records.items():
        in_range = _mean(_test_accuracies(record, IN_RANGE))
        out_of_range = _mean(_test_accuracies(record, OUT_OF_RANGE))
        hparams, wall_clock = record["hparams"], record["wall_clock"]
        forward = record["flops"]["forward_per_example"]
        steps_to_90 = record["steps_to_90"]
        flops_to_90 = None
        if steps_to_90 is not None:
            flops_to_90 = 3 * forward * hparams["batch_size"] * steps_to_90
        rows.append(
            {
                "model": run.model,
                "variant": run.variant,
                "seed": run.seed,
                "lr": hparams["lr"],
                "steps": hparams["steps"],
                "d_model": hparams["d_model"],
                "in_range": in_range,
                "out_of_range": out_of_range,
                "gap": in_range - out_of_range,
                "val_in_range": record["val"]["in_range_mean"],
                "best_step": record["best_step"],
                "steps_to_90": steps_to_90,
                "diverged": record["diverged"],
                "diverged_step": record["diverged_step"],
                "loss_spikes": record["loss_spikes"],
                "params_block": record["parameters"]["block"],
                "params_total": record["parameters"]["total"],
                "flops_forward_per_example": forward,
                "train_flops_to_90": flops_to_90,
                "train_seconds": wall_clock["train_seconds"],
                "inference_seconds_per_1000": wall_clock["inference_seconds_per_1000"],
                "under_load": wall_clock["under_load"],
                "git_commit": record["environment"]["git_commit"],
                "git_dirty": record["environment"]["git_dirty"],
                "chance": CHANCE_TASK_B,
            }
        )
    return _frame(rows, PER_SEED_COLUMNS)


def coverage_frame(
    expected: Sequence[ExpectedRun], records: Mapping[ExpectedRun, dict]
) -> pd.DataFrame:
    """List every Expected_Run as `present` or `missing`, in the order of `expected`.

    This is the only frame with a row for a Missing_Run; every other frame is built from
    the present records alone. See docs/METHODS.md section 21.

    Args:
        expected: The Expected_Runs, from `expected_runs`.
        records: Present records, from `load_records`.

    Returns:
        A frame with the columns `model`, `variant`, `seed` and `status`.
    """
    rows = [
        {
            "model": run.model,
            "variant": run.variant,
            "seed": run.seed,
            "status": "present" if run in records else "missing",
        }
        for run in expected
    ]
    return pd.DataFrame(rows, columns=list(COVERAGE_COLUMNS))

"""Plan files and the pure logic of the experiment pipeline.

A Plan_File under `configs/plans/` lists stages, and each stage lists groups of Runs.
`load_plan` reads and checks a Plan_File, `select_stages` picks the stages of one launch,
`stage_layout` and `check_thread_budget` check how many processes and threads a stage
uses, `expand_stage` turns a stage into `RunSpec`s, `pending_runs` keeps the Runs without
a metrics.json (this is the resume rule), `build_command` gives the
`scripts/run_experiment.py` command of one Run, and `select_learning_rates` turns the
tuning records into the Selected_Hparams_File. `scripts/run_pipeline.py` starts the
processes and calls everything here. See docs/METHODS.md section 20.
"""

import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from looped_vs_stacked.run_config import TaskAConfig, TaskBConfig, load_config, load_task_a_config
from looped_vs_stacked.runs import (
    TASK_B_DIRS,
    RunFolder,
    RunPaths,
    run_paths,
    task_b_folder,
    write_json_atomic,
)

THREAD_BUDGET = 5
"""Largest P·N: the machine has 8 logical CPUs and 3 are kept free (section 20)."""

TASK_A = "task_a"
TASK_B = "task_b"

_PLAN_KEYS = {"processes", "threads", "stages"}
_STAGE_KEYS = {"name", "selects", "optional", "run_by_default", "processes", "groups"}
# Keys every group of a kind needs, and the keys it may hold besides them.
_GROUP_KEYS = {
    TASK_A: ({"kind", "configs", "seeds"}, set()),
    TASK_B: ({"kind", "role", "config", "models", "variant", "seeds"}, {"lrs", "lr_from"}),
}


@dataclass(frozen=True)
class RunSpec:
    """One Run of the pipeline: the arguments of one `run_experiment.py` call.

    Attributes:
        stage: Name of the stage the Run belongs to.
        kind: `task_a` or `task_b`.
        config: Path of the YAML settings file, as written in the plan.
        seed: Run seed.
        threads: PyTorch CPU threads of the Run's process.
        model: Model name; for Task A it is copied from the config.
        variant: Variant; for Task A it is the config's variant, for example `frac30`.
        lr: Peak learning rate of a Task B Run; None for Task A, whose config holds it.
        role: `pilot`, `tuning` or `final` for Task B; None for Task A.
        d_model: Width of a Task B Run, which names the Pilot folder; None for Task A.
    """

    stage: str
    kind: str
    config: str
    seed: int
    threads: int
    model: str
    variant: str
    lr: float | None = None
    role: str | None = None
    d_model: int | None = None

    def folder(self) -> RunFolder:
        """Return the folder names `run_experiment.py` will use for this Run.

        Task B folders come from `runs.task_b_folder`, Task A folders from the config, so
        the pipeline and the run script cannot disagree about where a Run writes.
        """
        if self.kind == TASK_B:
            return task_b_folder(self.role, self.model, self.variant, self.lr, self.d_model)
        return load_task_a_config(Path(self.config))

    def paths(self, results_dir: Path, logs_dir: Path) -> RunPaths:
        """Return the metrics.json, train log and activity marker locations of this Run."""
        return run_paths(results_dir, logs_dir, self.folder(), self.seed)


@dataclass(frozen=True)
class Stage:
    """One stage of a Plan_File, with defaults filled in.

    Attributes:
        name: Unique stage name, used by `--stages`.
        groups: Run groups; each is a mapping with a `kind` key (see `load_plan`).
        selects: Rewrite the Selected_Hparams_File after the stage finishes.
        optional: Run by default only with `--include-optional`.
        run_by_default: False means the stage runs only when named in `--stages`.
        processes: Processes of this stage; None means the plan's value.
    """

    name: str
    groups: tuple[Mapping[str, object], ...]
    selects: bool = False
    optional: bool = False
    run_by_default: bool = True
    processes: int | None = None


@dataclass(frozen=True)
class Plan:
    """A checked Plan_File.

    Attributes:
        processes: P, Runs at the same time in stages without their own `processes`.
        threads: N, threads per Task B Run; Task A Runs take theirs from the config.
        stages: The stages in plan order.
    """

    processes: int
    threads: int
    stages: tuple[Stage, ...]


def _check_group(stage_name: str, group: object) -> Mapping[str, object]:
    if not isinstance(group, Mapping) or group.get("kind") not in _GROUP_KEYS:
        raise ValueError(f"stage {stage_name}: each group needs kind task_a or task_b")
    required, extra = _GROUP_KEYS[group["kind"]]
    missing = sorted(required - set(group))
    unknown = sorted(set(group) - required - extra)
    if missing or unknown:
        raise ValueError(f"stage {stage_name}: missing keys {missing}, unknown keys {unknown}")
    if group["kind"] == TASK_B and len(extra & set(group)) != 1:
        raise ValueError(f"stage {stage_name}: a task_b group needs exactly one of lrs, lr_from")
    return group


def _parse_stage(raw: object) -> Stage:
    if not isinstance(raw, Mapping) or "name" not in raw:
        raise ValueError(f"each stage must be a mapping with a name, got {raw!r}")
    name = raw["name"]
    settings = {key: raw[key] for key in _STAGE_KEYS - {"name", "groups"} if key in raw}
    if "groups" in raw:
        unknown = sorted(set(raw) - _STAGE_KEYS)
        if unknown:
            raise ValueError(f"stage {name}: unknown keys {unknown} next to groups")
        groups = raw["groups"]
    else:
        # A stage with one group may write the group keys at stage level.
        groups = [{key: value for key, value in raw.items() if key not in _STAGE_KEYS}]
    if not isinstance(groups, list) or not groups:
        raise ValueError(f"stage {name}: groups must be a non-empty list")
    return Stage(name=name, groups=tuple(_check_group(name, g) for g in groups), **settings)


def load_plan(path: Path) -> Plan:
    """Read a Plan_File and check its structure.

    The file holds `processes`, `threads` and a list of `stages`. A stage has a unique
    `name`, optional flags `selects`, `optional` and `run_by_default`, an optional
    `processes`, and either one group written at stage level or a list of `groups`. A
    `task_b` group has `role`, `config`, `models`, `variant`, `seeds` and exactly one of
    `lrs` (learning rates to run) or `lr_from` (a Variant whose selected rate to reuse).
    A `task_a` group has `configs` and `seeds`. Model names, roles and values inside the
    configs are checked by `run_experiment.py` and the config loader, not here. See
    docs/METHODS.md section 20.

    Args:
        path: Path of the YAML file.

    Returns:
        The plan with stage defaults filled in.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If a key is missing or unknown, or two stages share a name.
    """
    with Path(path).open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    if not isinstance(raw, Mapping) or set(raw) != _PLAN_KEYS:
        raise ValueError(f"a plan needs exactly the keys {sorted(_PLAN_KEYS)}")
    stages = tuple(_parse_stage(stage) for stage in raw["stages"])
    names = [stage.name for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError(f"stage names must be unique, got {names}")
    return Plan(processes=raw["processes"], threads=raw["threads"], stages=stages)


def select_stages(plan: Plan, names: list[str] | None, include_optional: bool) -> list[Stage]:
    """Pick the stages of one launch, in plan order.

    With `names`, exactly the named stages run, whatever their flags. Without `names`,
    every stage with `run_by_default` runs, and stages marked `optional` run only when
    `include_optional` is set. See docs/METHODS.md section 20.

    Args:
        plan: The checked plan.
        names: Stage names from `--stages`, or None.
        include_optional: Whether `--include-optional` was given.

    Returns:
        The stages to run.

    Raises:
        ValueError: If a name is not a stage of the plan.
    """
    known = [stage.name for stage in plan.stages]
    if names:
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(f"unknown stages {unknown}; the plan has {known}")
        return [stage for stage in plan.stages if stage.name in names]
    return [
        stage
        for stage in plan.stages
        if stage.run_by_default and (include_optional or not stage.optional)
    ]


def _group_threads(group: Mapping[str, object], plan_threads: int) -> int:
    if group["kind"] == TASK_B:
        return plan_threads
    return max(load_task_a_config(Path(path)).threads for path in group["configs"])


def stage_layout(plan: Plan, stage: Stage) -> tuple[int, int]:
    """Return (P, N) of a stage: processes at the same time and threads per process.

    P is the stage's own `processes` or the plan's. N is the plan's `threads` for Task B
    groups and the largest `threads` value of the configs for Task A groups, so a Task A
    stage with `processes: 1` uses at most the threads of its largest config. See
    docs/METHODS.md section 20.

    Args:
        plan: The checked plan.
        stage: One of its stages.

    Returns:
        `(P, N)`; `check_thread_budget(P, N)` decides whether it is allowed.
    """
    processes = plan.processes if stage.processes is None else stage.processes
    threads = max(_group_threads(group, plan.threads) for group in stage.groups)
    return processes, threads


def check_thread_budget(processes: int, threads: int) -> None:
    """Reject a layout whose P·N is above the thread budget of 5.

    Args:
        processes: P.
        threads: N.

    Raises:
        ValueError: If P or N is below 1 or P·N is above 5; the message names P and N.
    """
    if processes < 1 or threads < 1:
        raise ValueError(f"P={processes} and N={threads} must both be at least 1")
    if processes * threads > THREAD_BUDGET:
        raise ValueError(
            f"P={processes} processes x N={threads} threads = {processes * threads} "
            f"is above the thread budget of {THREAD_BUDGET}"
        )


def _expand_task_b(
    stage: str, group: Mapping[str, object], selected: Mapping[str, dict], threads: int
) -> list[RunSpec]:
    config = load_config(Path(group["config"]))
    if not isinstance(config, TaskBConfig):
        raise ValueError(f"stage {stage}: {group['config']} is not a task_b config")
    runs = []
    for model in group["models"]:
        if "lr_from" in group:
            key = f"{model}/{group['lr_from']}"
            if key not in selected:
                raise KeyError(f"stage {stage}: no selected learning rate for {key}")
            lrs = [selected[key]["lr"]]
        else:
            lrs = group["lrs"]
        for lr in lrs:
            for seed in group["seeds"]:
                runs.append(
                    RunSpec(
                        stage=stage,
                        kind=TASK_B,
                        config=group["config"],
                        seed=seed,
                        threads=threads,
                        model=model,
                        variant=group["variant"],
                        lr=float(lr),
                        role=group["role"],
                        d_model=config.d_model,
                    )
                )
    return runs


def _expand_task_a(stage: str, group: Mapping[str, object]) -> list[RunSpec]:
    configs: list[tuple[str, TaskAConfig]] = [
        (path, load_task_a_config(Path(path))) for path in group["configs"]
    ]
    # Seeds are the outer loop: a launch stopped part-way then leaves whole seeds finished
    # for every config, so the finished Task A runs stay paired across models.
    return [
        RunSpec(
            stage=stage,
            kind=TASK_A,
            config=path,
            seed=seed,
            threads=config.threads,
            model=config.model,
            variant=config.variant,
        )
        for seed in group["seeds"]
        for path, config in configs
    ]


def expand_stage(stage: Stage, selected: Mapping[str, dict], threads: int) -> list[RunSpec]:
    """Turn a stage into its Runs, in a fixed order.

    Groups keep their plan order. Inside a Task B group the order is models, then
    learning rates, then seeds; `lr_from: <variant>` reads
    `selected["<model>/<variant>"]["lr"]`. Inside a Task A group the order is seeds,
    then configs, and each Run takes its thread count from its config. See
    docs/METHODS.md section 20.

    Args:
        stage: The stage.
        selected: Content of the Selected_Hparams_File, empty if it does not exist.
        threads: N for Task B Runs.

    Returns:
        The Runs of the stage.

    Raises:
        KeyError: If an `lr_from` entry is missing; the message names the key.
        OSError: If a config file cannot be read.
        ValueError: If a config file is invalid or of the wrong task.
    """
    runs = []
    for group in stage.groups:
        if group["kind"] == TASK_B:
            runs += _expand_task_b(stage.name, group, selected, threads)
        else:
            runs += _expand_task_a(stage.name, group)
    return runs


def pending_runs(runs: list[RunSpec], results_dir: Path, logs_dir: Path) -> list[RunSpec]:
    """Keep the Runs whose metrics.json does not exist, in their input order.

    `runs.write_json_atomic` writes metrics.json in one rename at the end of a Run, so a
    Run killed part-way has no metrics.json and is started again from step 0. See
    docs/METHODS.md section 20.

    Args:
        runs: Runs of one stage.
        results_dir: Root of the results.
        logs_dir: Root of the logs.

    Returns:
        The unfinished Runs.
    """
    return [run for run in runs if not run.paths(results_dir, logs_dir).metrics.exists()]


def build_command(run: RunSpec, script: Path, results_dir: Path, logs_dir: Path) -> list[str]:
    """Return the command that trains `run` in its own process.

    Every Run gets `--threads`, so `torch.set_num_threads` is called with the layout's
    value. No load flag is passed: `run_experiment.py` sets `under_load` itself through
    the activity markers in `<logs_dir>/active` (docs/METHODS.md section 16), which every
    Run of a launch shares.

    Args:
        run: The Run.
        script: Path of `scripts/run_experiment.py`.
        results_dir: Root of the results.
        logs_dir: Root of the logs.

    Returns:
        The argument list for `subprocess.Popen`.
    """
    command = [
        sys.executable,
        str(script),
        "--config",
        run.config,
        "--seed",
        str(run.seed),
        "--threads",
        str(run.threads),
        "--results-dir",
        str(results_dir),
        "--logs-dir",
        str(logs_dir),
    ]
    if run.kind == TASK_B:
        command += ["--model", run.model, "--variant", run.variant, "--lr", repr(run.lr)]
        command += ["--role", run.role]
    return command


def _lr(record: Mapping[str, dict]) -> float:
    return record["hparams"]["lr"]


def select_learning_rates(records: list[Mapping[str, object]]) -> dict[str, dict]:
    """Pick the learning rate of each configuration from its tuning records.

    Records are grouped by `"<model>/<variant>"`. Only records with role `tuning` are
    read, and of those only `val.in_range_mean`, the in-range accuracy of the Best_State
    on the full Val_Set; test fields are never read. The highest accuracy wins, and the
    smaller learning rate wins a tie. See docs/METHODS.md section 20.

    Args:
        records: metrics.json contents.

    Returns:
        For each configuration: `lr`, `weight_decay` and `tuning_seed` of the selected
        record and `candidates`, the accuracy of every rate keyed by the rate in `.0e`
        format, for example `1e-03`.
    """
    groups: dict[str, list[Mapping[str, dict]]] = {}
    for record in records:
        if record.get("role") == "tuning":
            groups.setdefault(f"{record['model']}/{record['variant']}", []).append(record)
    selected = {}
    for key in sorted(groups):
        group = sorted(groups[key], key=_lr)
        best = max(group, key=lambda record: (record["val"]["in_range_mean"], -_lr(record)))
        selected[key] = {
            "lr": _lr(best),
            "weight_decay": best["hparams"]["weight_decay"],
            "tuning_seed": best["seed"],
            "candidates": {
                f"{_lr(record):.0e}": record["val"]["in_range_mean"] for record in group
            },
        }
    return selected


def selected_hparams_path(results_dir: Path) -> Path:
    """Return the location of the Selected_Hparams_File under `results_dir`."""
    return Path(results_dir) / TASK_B_DIRS["tuning"] / "selected_hparams.json"


def read_selected(results_dir: Path) -> dict[str, dict]:
    """Read the Selected_Hparams_File, or return an empty dict if it does not exist."""
    path = selected_hparams_path(results_dir)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def write_selection(results_dir: Path) -> dict[str, dict]:
    """Select from every tuning metrics.json and write the Selected_Hparams_File atomically.

    Args:
        results_dir: Root of the results; tuning records are read from
            `<results_dir>/task_b_tuning/`.

    Returns:
        The selection that was written.
    """
    tuning_dir = Path(results_dir) / TASK_B_DIRS["tuning"]
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(tuning_dir.rglob("metrics.json"))
    ]
    selection = select_learning_rates(records)
    write_json_atomic(selected_hparams_path(results_dir), selection)
    return selection

"""Tests of the plan logic in `pipeline.py` and of `scripts/run_pipeline.py`."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest
import torch

from looped_vs_stacked.models import MODEL_GRID
from looped_vs_stacked.pipeline import (
    TASK_A,
    TASK_B,
    build_command,
    check_thread_budget,
    expand_stage,
    load_plan,
    pending_runs,
    read_selected,
    select_learning_rates,
    select_stages,
    stage_layout,
)
from looped_vs_stacked.run_config import load_task_a_config

ROOT = Path(__file__).resolve().parents[1]
PLANS = ROOT / "configs" / "plans"
LRS = (0.0003, 0.001, 0.003)
FINAL_SEEDS = [0, 1, 2, 3, 4]
MAIN_ORDER = [
    "tune_grid",
    "final_grid",
    "variants_a",
    "variants_b",
    "optional_random",
    "task_a",
    "task_a_more_seeds",
]
MAIN_COUNTS = {
    "tune_grid": 21,
    "final_grid": 35,
    "variants_a": 8,
    "variants_b": 5,
    "optional_random": 10,
    "task_a": 4,
    "task_a_more_seeds": 16,
}
TASK_A_CONFIGS = [
    "configs/task_a_1x1.yaml",
    "configs/task_a_1x6.yaml",
    "configs/task_a_1x1_frac50.yaml",
    "configs/task_a_1x6_frac50.yaml",
]
# Distinct rates per configuration, so a test can tell which entry `lr_from` read.
SELECTED = {
    **{f"{model}/fixed": {"lr": 0.001 + i * 1e-4} for i, model in enumerate(MODEL_GRID)},
    "1x6/noinj": {"lr": 0.0003},
}

_spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts" / "run_pipeline.py")
run_pipeline = importlib.util.module_from_spec(_spec)
sys.modules["run_pipeline"] = run_pipeline
_spec.loader.exec_module(run_pipeline)

_spec_b = importlib.util.spec_from_file_location(
    "run_experiment_pipeline", ROOT / "scripts" / "run_experiment.py"
)
run_experiment = importlib.util.module_from_spec(_spec_b)
sys.modules["run_experiment_pipeline"] = run_experiment
_spec_b.loader.exec_module(run_experiment)


@pytest.fixture(autouse=True)
def at_repo_root(monkeypatch):
    # Plan files name configs relative to the repository root, where the pipeline runs.
    monkeypatch.chdir(ROOT)
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _main_plan():
    return load_plan(PLANS / "main.yaml")


def _stage(plan, name):
    return next(stage for stage in plan.stages if stage.name == name)


def _record(model: str, variant: str, lr: float, accuracy: float, role: str) -> dict:
    record = {
        "role": role,
        "model": model,
        "variant": variant,
        "seed": 1000 if role == "tuning" else 0,
        "hparams": {"lr": lr, "weight_decay": 0.1},
        "val": {"in_range_mean": accuracy},
    }
    if role == "final":
        record["test"] = {"in_range_mean": 1.0}
    return record


# Feature: m3-pointer-chasing, Property 15: Learning-rate selection takes the best validation accuracy  # noqa: E501
def test_select_learning_rates_takes_best_validation_accuracy() -> None:
    """Validates: Requirements 11.3, 11.4."""
    rng = random.Random(15)
    configurations = [
        f"{model}/{variant}" for model in MODEL_GRID for variant in ("fixed", "noinj")
    ]
    for i in range(100):
        keys = rng.sample(configurations, rng.randint(1, len(configurations)))
        records = []
        expected = {}
        for key in keys:
            model, variant = key.split("/")
            # Few distinct values, so ties between learning rates are common.
            accuracies = {lr: rng.choice([0.25, 0.5, 0.75, 1.0]) for lr in LRS}
            records += [_record(model, variant, lr, accuracies[lr], "tuning") for lr in LRS]
            # A final record would win on validation and adds a fourth rate if it were read.
            records.append(_record(model, variant, 0.01, 2.0, "final"))
            best = max(accuracies.values())
            expected[key] = {
                "lr": min(lr for lr in LRS if accuracies[lr] == best),
                "weight_decay": 0.1,
                "tuning_seed": 1000,
                "candidates": {f"{lr:.0e}": accuracies[lr] for lr in LRS},
            }
        rng.shuffle(records)
        assert select_learning_rates(records) == expected, (i, keys)


# Feature: m3-pointer-chasing, Property 16: Resume starts exactly the unfinished Runs
def test_pending_runs_are_exactly_the_unfinished(tmp_path: Path) -> None:
    """Validates: Requirements 13.2."""
    rng = random.Random(16)
    plan = _main_plan()
    stages = {stage.name: expand_stage(stage, SELECTED, plan.threads) for stage in plan.stages}
    for i in range(100):
        name = rng.choice(MAIN_ORDER)
        runs = stages[name]
        finished = set(rng.sample(range(len(runs)), rng.randint(0, len(runs))))
        results, logs = tmp_path / f"results_{i}", tmp_path / f"logs_{i}"
        for index in finished:
            metrics = runs[index].paths(results, logs).metrics
            metrics.parent.mkdir(parents=True, exist_ok=True)
            metrics.write_text("{}", encoding="utf-8")
        expected = [run for index, run in enumerate(runs) if index not in finished]
        assert pending_runs(runs, results, logs) == expected, (i, name, sorted(finished))


def test_thread_budget_accepts_exactly_five_threads() -> None:
    """Requirement 13.5."""
    for processes in range(1, 7):
        for threads in range(1, 7):
            if processes * threads <= 5:
                check_thread_budget(processes, threads)
            else:
                with pytest.raises(ValueError, match=f"P={processes}.*N={threads}"):
                    check_thread_budget(processes, threads)
    for processes, threads in ((0, 1), (1, 0)):
        with pytest.raises(ValueError):
            check_thread_budget(processes, threads)


def test_script_exits_2_over_budget(tmp_path: Path, capsys) -> None:
    """Requirement 13.5: P·N above 5 exits 2 before any Run starts."""
    argv = ["--plan", str(PLANS / "main.yaml"), "--processes", "3", "--threads", "2"]
    argv += ["--results-dir", str(tmp_path / "results"), "--logs-dir", str(tmp_path / "logs")]
    assert run_pipeline.main(argv) == 2
    err = capsys.readouterr().err
    assert "P=3" in err and "N=2" in err, err
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "logs").exists()


def test_main_plan_stage_order_and_run_counts() -> None:
    """Requirements 11.1, 11.2, 12.1 to 12.3, 13.1."""
    plan = _main_plan()
    assert [stage.name for stage in plan.stages] == MAIN_ORDER
    counts = {stage.name: len(expand_stage(stage, SELECTED, plan.threads)) for stage in plan.stages}
    assert counts == MAIN_COUNTS
    task_b = [s for s in plan.stages if s.groups[0]["kind"] == TASK_B and not s.optional]
    assert sum(counts[stage.name] for stage in task_b) == 69
    assert [stage.name for stage in plan.stages if stage.selects] == ["tune_grid", "variants_a"]


def test_default_launch_excludes_more_seeds() -> None:
    """Requirement 13.1: task_a_more_seeds runs only when named."""
    plan = _main_plan()
    default = [stage.name for stage in select_stages(plan, None, include_optional=False)]
    assert default == ["tune_grid", "final_grid", "variants_a", "variants_b", "task_a"]
    with_optional = [stage.name for stage in select_stages(plan, None, include_optional=True)]
    assert with_optional == MAIN_ORDER[:-1]
    named = select_stages(plan, ["task_a_more_seeds"], include_optional=False)
    assert [stage.name for stage in named] == ["task_a_more_seeds"]
    with pytest.raises(ValueError, match="no_such_stage"):
        select_stages(plan, ["no_such_stage"], include_optional=False)


def test_task_a_stages_use_at_most_three_threads() -> None:
    """Task A runs one process at a time with each config's thread count."""
    plan = _main_plan()
    for name, seeds in (("task_a", [0]), ("task_a_more_seeds", [1, 2, 3, 4])):
        stage = _stage(plan, name)
        processes, threads = stage_layout(plan, stage)
        assert (processes, threads) == (1, 3), name
        check_thread_budget(processes, threads)
        runs = expand_stage(stage, {}, plan.threads)
        assert all(run.kind == TASK_A for run in runs), name
        assert [(run.seed, run.config) for run in runs] == [
            (seed, path) for seed in seeds for path in TASK_A_CONFIGS
        ], name
        for run in runs:
            assert run.threads == load_task_a_config(Path(run.config)).threads, run
            assert run.threads == {"1x1": 2, "1x6": 3}[run.model], run
    for stage in plan.stages:
        if stage.groups[0]["kind"] == TASK_B:
            assert stage_layout(plan, stage) == (5, 1), stage.name


def test_main_plan_seeds_and_learning_rates() -> None:
    """Requirements 11.1, 11.2, 11.5, 12.1, 12.2, 12.4."""
    plan = _main_plan()
    runs = {s.name: expand_stage(s, SELECTED, plan.threads) for s in plan.stages}
    tuning = [run for name in ("tune_grid", "variants_a") for run in runs[name]]
    tuning = [run for run in tuning if run.role == "tuning"]
    assert {run.seed for run in tuning} == {1000}
    assert sorted((run.model, run.variant, run.lr) for run in tuning) == sorted(
        [(model, "fixed", lr) for model in MODEL_GRID for lr in LRS]
        + [("1x6", "noinj", lr) for lr in LRS]
    )
    finals = [run for name in MAIN_ORDER[:5] for run in runs[name] if run.role == "final"]
    by_config: dict[tuple[str, str], list[int]] = {}
    for run in finals:
        by_config.setdefault((run.model, run.variant), []).append(run.seed)
        source = "noinj" if run.variant == "noinj" else "fixed"
        assert run.lr == SELECTED[f"{run.model}/{source}"]["lr"], run
    assert all(seeds == FINAL_SEEDS for seeds in by_config.values()), by_config
    assert set(by_config) == {
        *((model, "fixed") for model in MODEL_GRID),
        ("1x6", "random"),
        ("1x6", "noinj"),
        ("2x3", "random"),
        ("3x2", "random"),
    }
    assert _stage(plan, "optional_random").optional


def test_lr_from_missing_entry_names_the_key() -> None:
    """A final stage cannot start before its learning rate is selected."""
    plan = _main_plan()
    with pytest.raises(KeyError, match="6x1/fixed"):
        expand_stage(_stage(plan, "final_grid"), {}, plan.threads)


def test_pilot_plan_layout_and_folders(tmp_path: Path) -> None:
    """Pilot plan: 2 x 2 threads, two Runs per width, pilot_d64 only when named."""
    plan = load_plan(PLANS / "task_b_pilot.yaml")
    assert (plan.processes, plan.threads) == (2, 2)
    assert [s.name for s in select_stages(plan, None, False)] == ["pilot_d128"]
    for name, d_model in (("pilot_d128", 128), ("pilot_d64", 64)):
        stage = _stage(plan, name)
        assert stage_layout(plan, stage) == (2, 2)
        runs = expand_stage(stage, {}, plan.threads)
        assert [(run.model, run.lr, run.seed, run.role) for run in runs] == [
            ("6x1", 0.001, 1000, "pilot"),
            ("1x6", 0.001, 1000, "pilot"),
        ]
        metrics = runs[0].paths(tmp_path, tmp_path).metrics
        assert metrics == tmp_path / "task_b_pilot" / "6x1" / f"fixed_d{d_model}" / "seed_1000" / (
            "metrics.json"
        )


def test_long_pilot_plan_layout_and_folders(tmp_path: Path) -> None:
    """Requirements 16.1, 16.3: one default stage, 2 x 2, records under results/pilot_long."""
    plan = load_plan(PLANS / "task_b_pilot_long.yaml")
    assert (plan.processes, plan.threads) == (2, 2)
    assert [s.name for s in select_stages(plan, None, False)] == ["pilot_long"]
    stage = _stage(plan, "pilot_long")
    assert stage_layout(plan, stage) == (2, 2)
    runs = expand_stage(stage, {}, plan.threads)
    assert [(run.model, run.variant, run.lr, run.seed, run.role) for run in runs] == [
        ("6x1", "fixed", 0.001, 1000, "pilot"),
        ("1x6", "fixed", 0.001, 1000, "pilot"),
    ]
    root = tmp_path / "results" / "pilot_long"
    for run in runs:
        metrics = run.paths(root, tmp_path / "logs").metrics
        assert metrics == root / "task_b_pilot" / run.model / "fixed_d128" / "seed_1000" / (
            "metrics.json"
        )


def test_build_command_flags(tmp_path: Path) -> None:
    """Requirement 13.4: every Run gets its thread count; no load flag is passed."""
    plan = _main_plan()
    script = ROOT / "scripts" / "run_experiment.py"
    task_b = expand_stage(_stage(plan, "tune_grid"), {}, plan.threads)[0]
    command = build_command(task_b, script, tmp_path / "r", tmp_path / "l")
    assert command[:2] == [sys.executable, str(script)]
    assert command[2:] == [
        "--config",
        "configs/task_b.yaml",
        "--seed",
        "1000",
        "--threads",
        "1",
        "--results-dir",
        str(tmp_path / "r"),
        "--logs-dir",
        str(tmp_path / "l"),
        "--model",
        "6x1",
        "--variant",
        "fixed",
        "--lr",
        "0.0003",
        "--role",
        "tuning",
    ]
    task_a = expand_stage(_stage(plan, "task_a"), {}, plan.threads)[1]
    command = build_command(task_a, script, tmp_path / "r", tmp_path / "l")
    assert command[2:8] == ["--config", "configs/task_a_1x6.yaml", "--seed", "0", "--threads", "3"]
    assert "--model" not in command and "--role" not in command
    assert "--under-load" not in command


def test_unknown_stage_name_exits_2(tmp_path: Path) -> None:
    argv = ["--plan", str(PLANS / "tiny.yaml"), "--stages", "nope"]
    argv += ["--results-dir", str(tmp_path), "--logs-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as caught:
        run_pipeline.main(argv)
    assert caught.value.code == 2


def test_load_plan_rejects_bad_groups(tmp_path: Path) -> None:
    path = tmp_path / "plan.yaml"
    path.write_text(
        "processes: 1\nthreads: 1\nstages:\n  - name: s\n    kind: task_b\n    role: final\n"
        "    config: c.yaml\n    models: [1x1]\n    variant: fixed\n    seeds: [0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="exactly one of lrs, lr_from"):
        load_plan(path)


def _pipeline_argv(plan: Path, tmp_path: Path) -> list[str]:
    return [
        "--plan",
        str(plan),
        "--results-dir",
        str(tmp_path / "results"),
        "--logs-dir",
        str(tmp_path / "logs"),
        "--poll-seconds",
        "0.2",
    ]


def _started(out: str) -> list[str]:
    return [line for line in out.splitlines() if " start " in line]


def test_tiny_plan_resumes_only_missing_runs(tmp_path: Path, capsys) -> None:
    """Requirements 13.2, 13.3, 13.7, 14.5."""
    results, logs = tmp_path / "results", tmp_path / "logs"
    plan = load_plan(PLANS / "tiny.yaml")
    tune = expand_stage(plan.stages[0], {}, plan.threads)
    done, half = tune
    argv = ["--config", done.config, "--model", done.model, "--variant", done.variant]
    argv += ["--lr", repr(done.lr), "--seed", str(done.seed), "--role", done.role]
    argv += ["--threads", "1", "--results-dir", str(results), "--logs-dir", str(logs)]
    assert run_experiment.main(argv) == 0
    done_metrics = done.paths(results, logs).metrics
    before = done_metrics.read_bytes()
    # A Run killed part-way leaves a folder with a temp file but no metrics.json.
    half_metrics = half.paths(results, logs).metrics
    half_metrics.parent.mkdir(parents=True)
    half_metrics.with_name("metrics.json.tmp").write_text('{"partial', encoding="utf-8")
    capsys.readouterr()

    assert run_pipeline.main(_pipeline_argv(PLANS / "tiny.yaml", tmp_path)) == 0
    started = _started(capsys.readouterr().out)
    assert len(started) == 2, started
    assert done_metrics.read_bytes() == before
    selected = read_selected(results)
    assert set(selected) == {"1x1/fixed"}
    assert set(selected["1x1/fixed"]["candidates"]) == {"1e-03", "3e-03"}
    final = expand_stage(plan.stages[1], selected, plan.threads)
    assert len(final) == 1
    record = json.loads(final[0].paths(results, logs).metrics.read_text(encoding="utf-8"))
    assert record["hparams"]["lr"] == selected["1x1/fixed"]["lr"]
    for stage, run in (("tiny_tune", half), ("tiny_final", final[0])):
        log = logs / "pipeline" / f"{stage}__{run.paths(results, logs).run_name}.log"
        assert log.read_text(encoding="utf-8"), log
    snapshot = {path: path.read_bytes() for path in results.rglob("*.json")}

    assert run_pipeline.main(_pipeline_argv(PLANS / "tiny.yaml", tmp_path)) == 0
    assert _started(capsys.readouterr().out) == []
    assert {path: path.read_bytes() for path in results.rglob("*.json")} == snapshot


def test_failed_run_stops_before_next_stage(tmp_path: Path, capsys) -> None:
    """Requirement 13.6: other Runs of the stage finish, the next stage never starts."""
    tiny = (ROOT / "configs" / "task_b_tiny.yaml").as_posix()
    plan = tmp_path / "broken.yaml"
    plan.write_text(
        "processes: 2\nthreads: 1\nstages:\n"
        f"  - name: broken\n    kind: task_b\n    role: final\n    config: {tiny}\n"
        "    models: [1x1, 9x9]\n    variant: fixed\n    lrs: [0.001]\n    seeds: [0]\n"
        f"  - name: after\n    kind: task_b\n    role: final\n    config: {tiny}\n"
        "    models: [2x1]\n    variant: fixed\n    lrs: [0.001]\n    seeds: [0]\n",
        encoding="utf-8",
    )
    assert run_pipeline.main(_pipeline_argv(plan, tmp_path)) == 1
    out = capsys.readouterr().out
    assert "FAILED task_b_9x9_fixed_seed0" in out, out
    results = tmp_path / "results" / "task_b"
    assert (results / "1x1" / "fixed" / "seed_0" / "metrics.json").exists()
    assert not (results / "2x1").exists()
    assert not list((tmp_path / "logs" / "pipeline").glob("after__*"))

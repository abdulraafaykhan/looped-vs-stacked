"""Tests for run paths, the atomic JSON writer, the environment record and the monitor.

Covers M2 Requirements 6.2 and 8.2 to 8.7.
"""

import json
import os
import random
import subprocess
import time
from pathlib import Path

import pytest

from looped_vs_stacked import runs
from looped_vs_stacked.run_config import parse_task_a_config
from looped_vs_stacked.runs import ActivityMonitor, environment_info, run_paths, write_json_atomic

CONFIG = {
    "task": "task_a",
    "model": "1x6",
    "variant": "frac30",
    "d_model": 128,
    "n_heads": 4,
    "input_injection": True,
    "modulus": 113,
    "train_fraction": 0.3,
    "lr": 0.001,
    "weight_decay": 1.0,
    "grad_clip": 1.0,
    "max_steps": 30000,
    "eval_every": 100,
    "stop_when_grokked": True,
    "threads": 3,
    "device": "auto",
}


def _random_value(rng: random.Random, depth: int) -> object:
    kinds = ["int", "float", "str", "bool", "none"]
    if depth < 3:
        kinds += ["list", "dict"]
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.randint(-(10**12), 10**12)
    if kind == "float":
        return rng.uniform(-1e6, 1e6)
    if kind == "str":
        return "".join(rng.choice('abcxyz _-/"\\é') for _ in range(rng.randint(0, 8)))
    if kind == "bool":
        return rng.choice([True, False])
    if kind == "none":
        return None
    if kind == "list":
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return _random_dict(rng, depth + 1)


def _random_dict(rng: random.Random, depth: int = 0) -> dict[str, object]:
    return {f"k{i}": _random_value(rng, depth) for i in range(rng.randint(0, 5))}


# Feature: m2-modular-addition, Property 10: The atomic writer round-trips and leaves no temp file
def test_atomic_writer_round_trips(tmp_path: Path) -> None:
    """Requirement 8.2: 150 seeded nested dicts read back equal, with no `.tmp` file left."""
    rng = random.Random(100000)
    for case in range(150):
        data = _random_dict(rng)
        path = tmp_path / f"case_{case}" / "metrics.json"
        write_json_atomic(path, data)
        read_back = json.loads(path.read_text(encoding="utf-8"))
        assert read_back == data, f"case {case}: data={data!r}"
        assert list(path.parent.glob("*.tmp")) == [], f"case {case}: temp file left"


@pytest.mark.parametrize(
    ("bad", "error"), [({"x": object()}, TypeError), ({"x": float("nan")}, ValueError)]
)
def test_failed_write_keeps_old_file(
    tmp_path: Path, bad: dict[str, object], error: type[Exception]
) -> None:
    """Requirement 8.3: a failed write raises, keeps the old content and leaves no temp file."""
    path = tmp_path / "metrics.json"
    write_json_atomic(path, {"old": 1})
    before = path.read_text(encoding="utf-8")
    with pytest.raises(error):
        write_json_atomic(path, bad)
    assert path.read_text(encoding="utf-8") == before
    assert list(tmp_path.glob("*.tmp")) == []


def test_run_paths_layout() -> None:
    """Requirement 6.2: results, log, marker directory and run name of seed 3."""
    paths = run_paths(Path("res"), Path("lg"), parse_task_a_config(CONFIG), 3)
    assert paths.metrics == Path("res/task_a/1x6/frac30/seed_3/metrics.json")
    assert paths.train_log == Path("lg/task_a/1x6/frac30/seed_3/train_log.csv")
    assert paths.active_dir == Path("lg/active")
    assert paths.run_name == "task_a_1x6_frac30_seed3"


def test_environment_info_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirement 8.7: a git failure gives `unknown` for both git fields."""

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("git not found")

    monkeypatch.setattr(runs.subprocess, "run", fail)
    info = environment_info()
    assert info["git_commit"] == "unknown"
    assert info["git_dirty"] == "unknown"
    assert set(info) == {"git_commit", "git_dirty", "python", "torch", "numpy", "platform"}


def test_environment_info_git_error_is_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Requirement 8.7: a non-zero git exit, as outside a repository, gives `unknown`."""

    def fail(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(128, ["git"])

    monkeypatch.setattr(runs.subprocess, "run", fail)
    info = environment_info()
    assert (info["git_commit"], info["git_dirty"]) == ("unknown", "unknown")


def test_two_monitors_see_each_other(tmp_path: Path) -> None:
    """Requirement 8.5: two runs active together both report `under_load`."""
    with ActivityMonitor(tmp_path, "run_a", refresh_seconds=0.05) as first:
        with ActivityMonitor(tmp_path, "run_b", refresh_seconds=0.05) as second:
            time.sleep(0.3)
        assert first.under_load
        assert second.under_load


def test_lone_monitor_is_not_under_load(tmp_path: Path) -> None:
    """Requirement 8.5: a run alone reports `under_load` false."""
    with ActivityMonitor(tmp_path, "run_a", refresh_seconds=0.05) as monitor:
        time.sleep(0.3)
    assert not monitor.under_load


def test_stale_marker_is_ignored(tmp_path: Path) -> None:
    """Requirement 8.5: a marker last refreshed 700 s ago does not count."""
    foreign = tmp_path / "old_run.marker"
    foreign.touch()
    old = time.time() - 700
    os.utime(foreign, (old, old))
    with ActivityMonitor(tmp_path, "run_a", refresh_seconds=0.05) as monitor:
        time.sleep(0.3)
    assert not monitor.under_load


def test_marker_removed_after_normal_exit(tmp_path: Path) -> None:
    """Requirement 8.6: the own marker exists during the run and is gone after it."""
    marker = tmp_path / "active" / "run_a.marker"
    with ActivityMonitor(tmp_path / "active", "run_a", refresh_seconds=0.05):
        assert marker.exists()
    assert not marker.exists()


def test_marker_removed_after_exception(tmp_path: Path) -> None:
    """Requirement 8.6: an exception still removes the marker and propagates."""
    marker = tmp_path / "run_a.marker"
    with pytest.raises(RuntimeError, match="boom"):
        with ActivityMonitor(tmp_path, "run_a", refresh_seconds=0.05):
            raise RuntimeError("boom")
    assert not marker.exists()

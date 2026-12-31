"""Where a run writes its files, how its record is written, and what it records about itself.

`run_paths` gives the result and log locations of one `(config, seed)` run,
`write_json_atomic` writes `metrics.json` so a killed run never leaves a partial file,
`environment_info` records the code version and library versions, and `ActivityMonitor`
records whether another run was active at the same time, which would slow the wall-clock
timings. `scripts/run_experiment.py` uses all four. See docs/METHODS.md section 16.

`task_b_folder` gives the folder names of a Task B Run, whose results folder and variant
folder depend on its role (docs/METHODS.md section 20).
"""

import json
import os
import platform
import subprocess
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch


@dataclass(frozen=True)
class RunPaths:
    """File locations of one run. See docs/METHODS.md section 16.

    Attributes:
        metrics: `<results>/<task>/<model>/<variant>/seed_<n>/metrics.json`, committed.
        train_log: `<logs>/<task>/<model>/<variant>/seed_<n>/train_log.csv`, git-ignored.
        active_dir: `<logs>/active`, where running runs keep their activity markers.
        run_name: `<task>_<model>_<variant>_seed<n>`, the name of the activity marker.
    """

    metrics: Path
    train_log: Path
    active_dir: Path
    run_name: str


class RunFolder(Protocol):
    """Anything that names the three folders above `seed_<n>`.

    A `TaskAConfig` names them directly; a Task B Run gets a `TaskBFolder` from
    `task_b_folder`. See docs/METHODS.md section 16.
    """

    @property
    def task(self) -> str:
        """First folder below the results root."""

    @property
    def model(self) -> str:
        """Second folder, the model name."""

    @property
    def variant(self) -> str:
        """Third folder."""


@dataclass(frozen=True)
class TaskBFolder:
    """The folder names of one Task B Run. See docs/METHODS.md section 20.

    Attributes:
        task: `task_b_pilot`, `task_b_tuning` or `task_b`.
        model: The model name.
        variant: `fixed_d<d>` for the Pilot, `<variant>_lr<lr>` for tuning, `<variant>`
            for final Runs.
    """

    task: str
    model: str
    variant: str


TASK_B_DIRS = {"pilot": "task_b_pilot", "tuning": "task_b_tuning", "final": "task_b"}
"""Results folder of each Task B role; keeping them apart stops tables built from
`results/task_b/` from picking up a pilot or tuning Run (docs/METHODS.md section 20)."""


def task_b_folder(role: str, model: str, variant: str, lr: float, d_model: int) -> TaskBFolder:
    """Return the folder names of a Task B Run, for `run_paths`.

    The Pilot runs one learning rate at two widths, so its variant folder names the width,
    for example `fixed_d128`. Tuning runs three learning rates of one Variant, so its
    folder names the rate in `.0e` format, for example `fixed_lr1e-03`. Final Runs use
    the Variant alone. See docs/METHODS.md section 20.

    Args:
        role: `pilot`, `tuning` or `final`.
        model: The model name.
        variant: `fixed`, `random` or `noinj`.
        lr: Peak learning rate.
        d_model: Model width.

    Returns:
        The three folder names.

    Raises:
        KeyError: If `role` is not one of the three roles.
    """
    if role == "pilot":
        variant_dir = f"{variant}_d{d_model}"
    elif role == "tuning":
        variant_dir = f"{variant}_lr{lr:.0e}"
    else:
        variant_dir = variant
    return TaskBFolder(task=TASK_B_DIRS[role], model=model, variant=variant_dir)


def run_paths(results_dir: Path, logs_dir: Path, config: RunFolder, seed: int) -> RunPaths:
    """Return the file locations of the run of `config` with `seed`.

    See docs/METHODS.md section 16.

    Args:
        results_dir: Root of the committed results, usually `results`.
        logs_dir: Root of the git-ignored logs, usually `logs`.
        config: A `TaskAConfig` or a `TaskBFolder`; `task`, `model` and `variant` name
            the directories.
        seed: The run seed.

    Returns:
        The paths and the run name.
    """
    run_dir = Path(config.task, config.model, config.variant, f"seed_{seed}")
    return RunPaths(
        metrics=Path(results_dir) / run_dir / "metrics.json",
        train_log=Path(logs_dir) / run_dir / "train_log.csv",
        active_dir=Path(logs_dir) / "active",
        run_name=f"{config.task}_{config.model}_{config.variant}_seed{seed}",
    )


def write_json_atomic(path: Path, data: Mapping[str, object]) -> None:
    """Write `data` as indented JSON to `path` so that `path` is never left half-written.

    The JSON goes to `<path>.tmp` in the same directory, is flushed and synced to disk, and
    then `os.replace` moves it onto `path`, which is atomic within one directory on
    Windows and Linux. The temp file is removed whether or not the write succeeded, so a
    failed write leaves any existing file at `path` unchanged. NaN and infinity are
    rejected, so a non-finite value can never reach a committed record. See
    docs/METHODS.md section 16.

    Args:
        path: Final location of the JSON file; parent directories are created.
        data: A JSON-serializable mapping with finite floats only.

    Raises:
        TypeError: If `data` holds a value JSON cannot represent.
        ValueError: If `data` holds NaN or infinity.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as file:
            file.write(json.dumps(data, indent=2, allow_nan=False))
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _git(*args: str) -> str:
    # Run in the package directory so the record names the code that ran, wherever the
    # script was started from.
    result = subprocess.run(
        ["git", *args],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def environment_info() -> dict[str, object]:
    """Describe the code version and software the run used. See docs/METHODS.md section 16.

    `git_dirty` is true when a tracked file differs from the commit; untracked files are
    ignored. If git is missing or the code is not in a repository, both git fields are
    the string `"unknown"`.

    Returns:
        A dict with `git_commit`, `git_dirty`, `python`, `torch`, `numpy` and `platform`.
    """
    try:
        git_commit: object = _git("rev-parse", "HEAD")
        git_dirty: object = _git("status", "--porcelain", "--untracked-files=no") != ""
    except (OSError, subprocess.CalledProcessError):
        git_commit, git_dirty = "unknown", "unknown"
    return {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


class ActivityMonitor:
    """Record whether another run was active at any time while this run was active.

    On entry the monitor creates `<active_dir>/<run_name>.marker`, then a background
    thread refreshes the marker's modification time every `refresh_seconds` and looks at
    the other markers. If any other marker was refreshed less than `stale_seconds` ago,
    `under_load` becomes true and stays true. On exit, normal or by an exception, the
    marker is deleted and the exception is not suppressed. Only runs that use this
    monitor are seen. See docs/METHODS.md section 16.

    Args:
        active_dir: Directory of the activity markers, created if missing.
        run_name: Name of this run's marker file, without the `.marker` suffix.
        refresh_seconds: Seconds between refreshes and checks.
        stale_seconds: Age in seconds after which another marker no longer counts.
    """

    # Markers are judged by file modification time, not by process id: checking a process
    # id with os.kill(pid, 0) terminates the process on Windows, and the marker of a
    # crashed run stops being refreshed and goes stale on its own.

    def __init__(
        self,
        active_dir: Path,
        run_name: str,
        refresh_seconds: float = 30.0,
        stale_seconds: float = 600.0,
    ) -> None:
        self._active_dir = Path(active_dir)
        self._marker = self._active_dir / f"{run_name}.marker"
        self._refresh_seconds = refresh_seconds
        self._stale_seconds = stale_seconds
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._refresh_loop, daemon=True)
        self._under_load = False

    @property
    def under_load(self) -> bool:
        """Whether another run's marker was fresh at any check so far."""
        return self._under_load

    def __enter__(self) -> "ActivityMonitor":
        """Create the marker, check once, and start the refresh thread."""
        self._active_dir.mkdir(parents=True, exist_ok=True)
        self._touch_and_check()
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Stop the refresh thread and delete the marker; exceptions propagate."""
        self._stop.set()
        self._thread.join()
        self._marker.unlink(missing_ok=True)

    def _refresh_loop(self) -> None:
        while not self._stop.wait(self._refresh_seconds):
            self._touch_and_check()

    def _touch_and_check(self) -> None:
        self._marker.touch()
        now = time.time()
        for other in self._active_dir.glob("*.marker"):
            if other == self._marker:
                continue
            try:
                age = now - other.stat().st_mtime
            except FileNotFoundError:
                # The other run ended between glob and stat.
                continue
            if age < self._stale_seconds:
                self._under_load = True

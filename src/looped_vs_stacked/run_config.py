"""Load and check the YAML settings of one Task A run.

Each Task A experiment is described by one YAML file in `configs/`. `load_task_a_config`
reads the file and `parse_task_a_config` checks it: every key is required, unknown keys are
rejected and there are no hidden defaults, so the file alone describes the run. The run
script `scripts/run_experiment.py` turns any `ValueError` raised here into a command-line
error before anything is trained or written. The module is named `run_config` so it is not
confused with the model settings in `models/config.py`. See docs/METHODS.md sections 14
and 16.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from looped_vs_stacked.models import MODEL_GRID, ModelConfig, validate_config


@dataclass(frozen=True)
class TaskAConfig:
    """The validated settings of one Task A run. See docs/METHODS.md sections 14 and 16.

    Attributes:
        task: Always `task_a`.
        model: A key of `MODEL_GRID`, for example `1x6`.
        variant: Short name of the setting, matching `[a-z0-9_]+`; it names the results
            directory `results/task_a/<model>/<variant>/`.
        d_model: Model width d.
        n_heads: Number of attention heads.
        input_injection: Whether the embedding is added before every loop.
        modulus: p, the modulus of the sums.
        train_fraction: Share of the `p²` pairs in the train set.
        lr: Constant AdamW learning rate.
        weight_decay: AdamW weight decay, applied to every parameter.
        grad_clip: Maximum gradient norm before each update.
        max_steps: Number of training steps if the run does not stop earlier.
        eval_every: Steps between evaluations.
        stop_when_grokked: Whether to stop once train and test accuracy both reach 0.99.
        threads: Number of PyTorch CPU threads.
        device: `auto`, `cpu` or `cuda`.
    """

    task: str
    model: str
    variant: str
    d_model: int
    n_heads: int
    input_injection: bool
    modulus: int
    train_fraction: float
    lr: float
    weight_decay: float
    grad_clip: float
    max_steps: int
    eval_every: int
    stop_when_grokked: bool
    threads: int
    device: str


CONFIG_KEYS: tuple[str, ...] = tuple(field.name for field in fields(TaskAConfig))
"""The config keys in the order of the `TaskAConfig` fields."""

_DEVICES = ("auto", "cpu", "cuda")


def _check_keys(raw: object) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f"config must be a mapping of keys to values, got {raw!r}")
    missing = sorted(set(CONFIG_KEYS) - set(raw), key=str)
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    unknown = sorted(set(raw) - set(CONFIG_KEYS), key=str)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")


def _check_type(key: str, value: object, expected: type) -> object:
    # bool is a subclass of int in Python, so True would otherwise pass as the number 1.
    if expected is bool:
        valid = isinstance(value, bool)
    elif expected is float:
        valid = isinstance(value, int | float) and not isinstance(value, bool)
    elif expected is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    else:
        valid = isinstance(value, str)
    if not valid:
        raise ValueError(f"{key} must be of type {expected.__name__}, got {value!r}")
    return float(value) if expected is float else value


def _require(condition: bool, key: str, rule: str, value: object) -> None:
    if not condition:
        raise ValueError(f"{key} must {rule}, got {value!r}")


def _check_values(config: TaskAConfig) -> None:
    _require(config.task == "task_a", "task", "be 'task_a'", config.task)
    _require(config.model in MODEL_GRID, "model", f"be one of {list(MODEL_GRID)}", config.model)
    _require(
        re.fullmatch(r"[a-z0-9_]+", config.variant) is not None,
        "variant",
        "match [a-z0-9_]+",
        config.variant,
    )
    _require(config.device in _DEVICES, "device", f"be one of {list(_DEVICES)}", config.device)
    _require(config.modulus >= 2, "modulus", "be at least 2", config.modulus)
    _require(
        0 < config.train_fraction < 1,
        "train_fraction",
        "be strictly between 0 and 1",
        config.train_fraction,
    )
    _require(config.lr > 0, "lr", "be above 0", config.lr)
    _require(config.weight_decay >= 0, "weight_decay", "be at least 0", config.weight_decay)
    _require(config.grad_clip > 0, "grad_clip", "be above 0", config.grad_clip)
    _require(config.max_steps >= 1, "max_steps", "be at least 1", config.max_steps)
    _require(config.eval_every >= 1, "eval_every", "be at least 1", config.eval_every)
    _require(config.threads >= 1, "threads", "be at least 1", config.threads)
    n_layers, n_loops = MODEL_GRID[config.model]
    model_config = ModelConfig(
        n_layers=n_layers,
        n_loops=n_loops,
        n_classes=config.modulus,
        d_model=config.d_model,
        n_heads=config.n_heads,
        input_injection=config.input_injection,
    )
    # The M1 check gives the model's own messages, for example a d_model that n_heads does
    # not divide; its TypeError becomes a ValueError so the run script catches one type.
    try:
        validate_config(model_config)
    except TypeError as error:
        raise ValueError(str(error)) from error


def parse_task_a_config(raw: Mapping[str, object]) -> TaskAConfig:
    """Check a mapping of Task A settings and return it as a `TaskAConfig`.

    The checks run in three stages, and the first failure raises: (1) `raw` is a mapping
    with exactly the keys of `CONFIG_KEYS`; (2) each value has its field's type, where a
    bool never counts as a number and an int is accepted and stored for a float key;
    (3) each value is in its range, and the model the run will build passes the M1
    `validate_config`. See docs/METHODS.md sections 14 and 16.

    Args:
        raw: The settings, for example as read from a YAML file.

    Returns:
        The checked settings.

    Raises:
        ValueError: On the first missing key, unknown key, wrong type or out-of-range
            value. The message names the key and the value.
    """
    _check_keys(raw)
    values = {
        field.name: _check_type(field.name, raw[field.name], field.type)
        for field in fields(TaskAConfig)
    }
    config = TaskAConfig(**values)
    _check_values(config)
    return config


def load_task_a_config(path: Path) -> TaskAConfig:
    """Read a YAML file with `yaml.safe_load` and check it with `parse_task_a_config`.

    PyYAML follows YAML 1.1, which reads `1e-3` as a string because a float needs a dot;
    such a value is rejected with the key named. The shipped configs write `0.001`. See
    docs/METHODS.md section 16.

    Args:
        path: Path of the YAML file.

    Returns:
        The checked settings.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the content is not a valid Task A config.
    """
    with Path(path).open(encoding="utf-8") as file:
        raw = yaml.safe_load(file)
    return parse_task_a_config(raw)

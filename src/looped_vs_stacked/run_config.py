"""Load and check the YAML settings of one Task A run or one group of Task B runs.

Each Task A experiment is described by one YAML file in `configs/`. `load_task_a_config`
reads the file and `parse_task_a_config` checks it: every key is required, unknown keys are
rejected and there are no hidden defaults, so the file alone describes the run. The run
script `scripts/run_experiment.py` turns any `ValueError` raised here into a command-line
error before anything is trained or written. The module is named `run_config` so it is not
confused with the model settings in `models/config.py`. See docs/METHODS.md sections 14
and 16.

Task B settings files (`task: task_b`) hold only what every Run of a stage shares and are
checked by `parse_task_b_config` with the same rules. `load_config` reads a file once and
picks the parser from its `task` key. `TaskBRun` holds the per-Run values that come from
the command line. See docs/METHODS.md section 18.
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


def _check_keys(raw: object, keys: tuple[str, ...]) -> None:
    if not isinstance(raw, Mapping):
        raise ValueError(f"config must be a mapping of keys to values, got {raw!r}")
    missing = sorted(set(keys) - set(raw), key=str)
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    unknown = sorted(set(raw) - set(keys), key=str)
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
    _check_model(
        ModelConfig(
            n_layers=n_layers,
            n_loops=n_loops,
            n_classes=config.modulus,
            d_model=config.d_model,
            n_heads=config.n_heads,
            input_injection=config.input_injection,
        )
    )


def _check_model(model_config: ModelConfig) -> None:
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
    _check_keys(raw, CONFIG_KEYS)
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
    return parse_task_a_config(_read_yaml(path))


def _read_yaml(path: Path) -> object:
    with Path(path).open(encoding="utf-8") as file:
        return yaml.safe_load(file)


SCHEDULES = ("warmup_cosine", "warmup_constant")
"""Learning-rate schedules of Task B (docs/METHODS.md section 18)."""

TASK_B_VARIANTS = ("fixed", "random", "noinj")
"""Task B Variants: loop count fixed, loop count drawn per batch, input injection off."""

ROLES = ("pilot", "tuning", "final")
"""What a Task B Run is for; only `final` Runs evaluate the Test_Set."""


@dataclass(frozen=True)
class TaskBConfig:
    """The validated settings shared by every Task B Run of one settings file.

    The model, Variant, learning rate, seed and role are command-line values of
    `scripts/run_experiment.py`, so one file serves the whole grid. See docs/METHODS.md
    sections 18 and 19.

    Attributes:
        task: Always `task_b`.
        d_model: Model width d.
        n_heads: Number of attention heads.
        steps: Number of training steps S.
        warmup_steps: Steps of linear warmup W, below S.
        schedule: `warmup_cosine` or `warmup_constant`.
        batch_size: Examples per training batch.
        weight_decay: AdamW weight decay, applied to every parameter.
        grad_clip: Maximum gradient norm before each update.
        eval_every: Steps between validations on Val_Fast.
        eval_per_hop: Examples per hop count in the Val_Set and the Test_Set.
        val_fast_per_hop: Examples per in-range hop count in Val_Fast, at most
            `eval_per_hop`.
        eval_batch_size: Examples per forward pass during evaluation.
    """

    task: str
    d_model: int
    n_heads: int
    steps: int
    warmup_steps: int
    schedule: str
    batch_size: int
    weight_decay: float
    grad_clip: float
    eval_every: int
    eval_per_hop: int
    val_fast_per_hop: int
    eval_batch_size: int


TASK_B_KEYS: tuple[str, ...] = tuple(field.name for field in fields(TaskBConfig))
"""The Task B config keys in the order of the `TaskBConfig` fields."""


def _check_task_b_values(config: TaskBConfig) -> None:
    _require(config.task == "task_b", "task", "be 'task_b'", config.task)
    _require(config.steps >= 1, "steps", "be at least 1", config.steps)
    _require(
        1 <= config.warmup_steps < config.steps,
        "warmup_steps",
        f"be at least 1 and below steps ({config.steps})",
        config.warmup_steps,
    )
    _require(
        config.schedule in SCHEDULES, "schedule", f"be one of {list(SCHEDULES)}", config.schedule
    )
    _require(config.batch_size >= 1, "batch_size", "be at least 1", config.batch_size)
    _require(config.weight_decay >= 0, "weight_decay", "be at least 0", config.weight_decay)
    _require(config.grad_clip > 0, "grad_clip", "be above 0", config.grad_clip)
    _require(config.eval_every >= 1, "eval_every", "be at least 1", config.eval_every)
    _require(config.eval_per_hop >= 1, "eval_per_hop", "be at least 1", config.eval_per_hop)
    _require(
        1 <= config.val_fast_per_hop <= config.eval_per_hop,
        "val_fast_per_hop",
        f"be between 1 and eval_per_hop ({config.eval_per_hop})",
        config.val_fast_per_hop,
    )
    _require(
        config.eval_batch_size >= 1, "eval_batch_size", "be at least 1", config.eval_batch_size
    )
    _check_model(
        ModelConfig(
            n_layers=1, n_loops=1, n_classes=64, d_model=config.d_model, n_heads=config.n_heads
        )
    )


def parse_task_b_config(raw: Mapping[str, object]) -> TaskBConfig:
    """Check a mapping of Task B settings and return it as a `TaskBConfig`.

    The checks follow `parse_task_a_config`: exact key set, then types, then ranges,
    then the M1 `validate_config` on the width and head count. See docs/METHODS.md
    sections 16 and 18.

    Args:
        raw: The settings, for example as read from a YAML file.

    Returns:
        The checked settings.

    Raises:
        ValueError: On the first missing key, unknown key, wrong type or out-of-range
            value. The message names the key and the value.
    """
    _check_keys(raw, TASK_B_KEYS)
    values = {
        field.name: _check_type(field.name, raw[field.name], field.type)
        for field in fields(TaskBConfig)
    }
    config = TaskBConfig(**values)
    _check_task_b_values(config)
    return config


def load_config(path: Path) -> TaskAConfig | TaskBConfig:
    """Read a YAML file once and check it as Task B if `task` is `task_b`, else as Task A.

    See docs/METHODS.md section 16.

    Args:
        path: Path of the YAML file.

    Returns:
        The checked settings of the task the file names.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If the content is not a valid config of that task.
    """
    raw = _read_yaml(path)
    if isinstance(raw, Mapping) and raw.get("task") == "task_b":
        return parse_task_b_config(raw)
    return parse_task_a_config(raw)


@dataclass(frozen=True)
class TaskBRun:
    """Which Task B Run to train: the command-line part of its settings.

    See docs/METHODS.md sections 18 and 20.

    Attributes:
        model: A key of `MODEL_GRID`.
        variant: One of `TASK_B_VARIANTS`.
        lr: Peak AdamW learning rate.
        seed: Run seed for initialization, the Train_Stream and the loop generator.
        role: One of `ROLES`.
    """

    model: str
    variant: str
    lr: float
    seed: int
    role: str

"""Tests for loading and checking Task A run configs (M2 Requirement 7)."""

import dataclasses
import random
import re
from pathlib import Path

import pytest

from looped_vs_stacked.run_config import (
    CONFIG_KEYS,
    TaskAConfig,
    load_task_a_config,
    parse_task_a_config,
)

VALID = {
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

KEY_TYPES = {field.name: field.type for field in dataclasses.fields(TaskAConfig)}


def _out_of_range(key: str, rng: random.Random) -> object:
    if key == "modulus":
        return rng.randint(-50, 1)
    if key == "train_fraction":
        return rng.choice([0.0, 1.0, rng.uniform(-2.0, 0.0), rng.uniform(1.0, 3.0)])
    if key == "lr":
        return rng.choice([0.0, rng.uniform(-1.0, 0.0)])
    if key == "weight_decay":
        return rng.uniform(-5.0, -1e-6)
    if key == "grad_clip":
        return rng.choice([0.0, rng.uniform(-5.0, 0.0)])
    return rng.randint(-50, 0)


def _draw_fault(rng: random.Random) -> tuple[str, dict[str, object], object]:
    """Return the changed key, the changed dict and the bad value (None for key faults)."""
    raw = dict(VALID)
    key = rng.choice(CONFIG_KEYS)
    expected = KEY_TYPES[key]
    kinds = ["remove", "unknown", "bool", "string", "none"]
    if expected in (int, float):
        kinds.append("range")
    kind = rng.choice(kinds)
    if kind == "remove":
        del raw[key]
        return key, raw, None
    if kind == "unknown":
        extra = f"extra_{rng.randint(0, 10**6)}"
        raw[extra] = rng.randint(0, 9)
        return extra, raw, None
    if kind == "bool":
        # A bool is valid for a bool key, so an int stands in as the wrong type there.
        value = rng.randint(0, 1) if expected is bool else rng.choice([True, False])
    elif kind == "string":
        # For str keys the string is of the right type but no valid value: it has
        # upper case and a space, so no task, model, variant or device matches it.
        value = f"Bad Value {rng.randint(0, 999)}" if expected is str else str(rng.random())
    elif kind == "none":
        value = None
    else:
        value = _out_of_range(key, rng)
    raw[key] = value
    return key, raw, value


# Feature: m2-modular-addition, Property 9: A config with one fault is rejected with the key named
def test_single_fault_is_rejected_naming_the_key() -> None:
    """Requirement 7.2: one missing, unknown, mistyped or out-of-range key is named.

    200 seeded single changes of a valid dict; for a changed value the message also holds
    the value. The unchanged dict parses, and an int for `lr` parses to an equal float.
    """
    assert parse_task_a_config(VALID) == TaskAConfig(**VALID)
    as_int = parse_task_a_config({**VALID, "lr": 1})
    assert as_int.lr == 1.0
    assert isinstance(as_int.lr, float)

    rng = random.Random(90000)
    for case in range(200):
        key, raw, value = _draw_fault(rng)
        info = f"case {case}: key={key} value={value!r}"
        with pytest.raises(ValueError) as caught:
            parse_task_a_config(raw)
        message = str(caught.value)
        assert key in message, f"{info} message={message}"
        if key in VALID and key in raw:
            assert str(value) in message, f"{info} message={message}"


def test_fields_match_the_required_keys() -> None:
    """Requirement 7.1: the config holds exactly the 16 keys, in the documented order."""
    keys_7_1 = [
        "task",
        "model",
        "variant",
        "d_model",
        "n_heads",
        "input_injection",
        "modulus",
        "train_fraction",
        "lr",
        "weight_decay",
        "grad_clip",
        "max_steps",
        "eval_every",
        "stop_when_grokked",
        "threads",
        "device",
    ]
    names = [field.name for field in dataclasses.fields(TaskAConfig)]
    assert names == list(CONFIG_KEYS) == keys_7_1


def test_yaml_exponent_without_dot_is_rejected(tmp_path: Path) -> None:
    """Requirement 7.2: PyYAML reads `1e-3` as a string, which is rejected naming `lr`."""
    lines = [f"{key}: {value}" for key, value in VALID.items() if key != "lr"]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join([*lines, "lr: 1e-3"]), encoding="utf-8")
    with pytest.raises(ValueError, match="lr.*'1e-3'"):
        load_task_a_config(path)


def test_yaml_file_loads(tmp_path: Path) -> None:
    """Requirement 7.2: a valid YAML file gives the same config as the dict."""
    lines = [f"{key}: {value}" for key, value in VALID.items()]
    path = tmp_path / "config.yaml"
    path.write_text("\n".join(lines), encoding="utf-8")
    assert load_task_a_config(path) == TaskAConfig(**VALID)


def test_model_check_gives_the_m1_message() -> None:
    """Requirement 7.2: `d_model = 30` with `n_heads = 4` raises with the M1 message."""
    message = "d_model (30) must be divisible by n_heads (4)"
    with pytest.raises(ValueError, match=re.escape(message)):
        parse_task_a_config({**VALID, "d_model": 30, "n_heads": 4})

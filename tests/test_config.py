"""Tests for the model settings and the model grid (Requirement 1, Requirement 4.7)."""

import dataclasses
import random

import pytest

from looped_vs_stacked.models import MODEL_GRID, ModelConfig, validate_config
from looped_vs_stacked.seeding import seed_everything

COUNT_SETTINGS = ("n_layers", "n_loops", "n_classes", "d_model", "n_heads")
CASE_KINDS = ("valid", "wrong_type", "below_one", "not_divisible", "odd_head_dim")
BAD_TYPE_VALUES = (True, False, 2.0, 0.5, "4", None)


def _valid_settings() -> dict:
    n_heads = random.randint(1, 8)
    return {
        "n_layers": random.randint(1, 6),
        "n_loops": random.randint(1, 12),
        "n_classes": random.randint(1, 120),
        "d_model": n_heads * 2 * random.randint(1, 16),
        "n_heads": n_heads,
        "input_injection": random.random() < 0.5,
        "causal": random.random() < 0.5,
    }


# Feature: m1-core-model, Property 1: Invalid configurations are rejected
def test_validate_config_rejects_each_broken_rule() -> None:
    """Requirement 1, criteria 3, 4, 5, 6 and 8: broken settings raise, valid ones pass.

    200 iterations cycle through five kinds of config: one that breaks no rule, and one
    each that breaks exactly one rule (a bool, float, string or None for a count setting;
    a count setting below 1; d_model not divisible by n_heads; an odd head dimension).
    Construction through LoopedTransformer is checked separately once the model exists.
    """
    seed_everything(0)
    for iteration in range(200):
        kind = CASE_KINDS[iteration % len(CASE_KINDS)]
        settings = _valid_settings()
        if kind == "wrong_type":
            name = random.choice(COUNT_SETTINGS)
            value = random.choice(BAD_TYPE_VALUES)
            settings[name] = value
        elif kind == "below_one":
            name = random.choice(COUNT_SETTINGS)
            value = random.randint(-10, 0)
            settings[name] = value
        elif kind == "not_divisible":
            n_heads = random.randint(2, 8)
            d_model = random.choice([d for d in range(1, 257) if d % n_heads != 0])
            settings.update(d_model=d_model, n_heads=n_heads)
        elif kind == "odd_head_dim":
            n_heads = random.randint(1, 8)
            head_dim = 2 * random.randint(0, 15) + 1
            settings.update(d_model=n_heads * head_dim, n_heads=n_heads)
        config = ModelConfig(**settings)
        context = f"iteration {iteration}, kind {kind}, settings {settings}"

        if kind == "valid":
            validate_config(config)
        elif kind == "wrong_type":
            with pytest.raises(TypeError) as error:
                validate_config(config)
            message = str(error.value)
            assert name in message and repr(value) in message, f"{context}: {message}"
        elif kind == "below_one":
            with pytest.raises(ValueError) as error:
                validate_config(config)
            message = str(error.value)
            assert name in message and f"got {value}" in message, f"{context}: {message}"
        elif kind == "not_divisible":
            with pytest.raises(ValueError) as error:
                validate_config(config)
            message = str(error.value)
            assert f"d_model ({d_model})" in message, f"{context}: {message}"
            assert f"n_heads ({n_heads})" in message, f"{context}: {message}"
        else:
            with pytest.raises(ValueError) as error:
                validate_config(config)
            message = str(error.value)
            assert "RoPE needs an even head dimension" in message, f"{context}: {message}"
            assert f"= {head_dim}" in message, f"{context}: {message}"


def test_config_has_exactly_seven_typed_settings() -> None:
    """Requirement 1, criterion 1: five int settings and two bool settings, nothing else."""
    found = [(field.name, field.type) for field in dataclasses.fields(ModelConfig)]
    assert found == [
        ("n_layers", int),
        ("n_loops", int),
        ("n_classes", int),
        ("d_model", int),
        ("n_heads", int),
        ("input_injection", bool),
        ("causal", bool),
    ]


def test_config_defaults_and_required_settings() -> None:
    """Requirement 1, criterion 2: defaults for d, h and the flags; k, L and V are required."""
    required = [
        field.name
        for field in dataclasses.fields(ModelConfig)
        if field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING
    ]
    assert required == ["n_layers", "n_loops", "n_classes"]
    config = ModelConfig(n_layers=1, n_loops=6, n_classes=64)
    assert config.d_model == 128
    assert config.n_heads == 4
    assert config.input_injection is True
    with pytest.raises(TypeError):
        ModelConfig(n_layers=1, n_loops=6)


def test_causal_defaults_to_true() -> None:
    """Requirement 4, criterion 7: a config made without a causal value is causal."""
    assert ModelConfig(n_layers=2, n_loops=3, n_classes=113).causal is True


@pytest.mark.parametrize(("d_model", "head_dim"), [(64, 16), (128, 32)])
def test_four_heads_accepted_at_both_widths(d_model: int, head_dim: int) -> None:
    """Requirement 1, criterion 3: h = 4 with d 64 or 128 passes, head dimension 16 or 32."""
    config = ModelConfig(n_layers=1, n_loops=6, n_classes=64, d_model=d_model, n_heads=4)
    validate_config(config)
    assert config.d_model // config.n_heads == head_dim


def test_model_grid_has_seven_named_entries() -> None:
    """Requirement 1, criterion 7: the seven grid models, each key equal to f"{k}x{L}"."""
    assert set(MODEL_GRID) == {"6x1", "1x6", "2x3", "3x2", "1x1", "2x1", "3x1"}
    assert len(MODEL_GRID) == 7
    for name, (n_layers, n_loops) in MODEL_GRID.items():
        assert name == f"{n_layers}x{n_loops}", f"key {name} holds ({n_layers}, {n_loops})"

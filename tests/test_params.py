"""Tests for the parameter counts (Requirement 6.4, Requirement 9.4, Requirement 10)."""

import random

import pytest

from looped_vs_stacked.models import MODEL_GRID, Layer, count_parameters
from looped_vs_stacked.seeding import seed_everything

SHAPES = ((64, 64), (114, 113))


def _layer_formula(d_model: int) -> int:
    return 12 * d_model**2 + 2 * d_model


def _total_formula(n_layers: int, d_model: int, vocab_size: int, n_classes: int) -> int:
    return vocab_size * d_model + n_layers * _layer_formula(d_model) + d_model + d_model * n_classes


def _unique_trainable_numel(model) -> int:
    """Sum `numel()` over unique trainable tensors, found module by module."""
    unique = {
        id(p): p
        for module in model.modules()
        for p in module.parameters(recurse=False)
        if p.requires_grad
    }
    return sum(p.numel() for p in unique.values())


# Feature: m1-core-model, Property 14: Parameter counts follow the formula
def test_parameter_counts_follow_formula(make_model) -> None:
    """Requirement 6, criterion 4; Requirement 10, criteria 1 to 6.

    k 1 to 6, n_loops 1 to 12, d in {16, 32, 64, 128} with h = 4, both input shapes and
    both injection settings. A second model that differs only in `n_loops` and
    `input_injection` must give the same counts.
    """
    for iteration in range(100):
        seed_everything(30000 + iteration)
        n_layers = random.randint(1, 6)
        n_loops = random.randint(1, 12)
        d_model = random.choice([16, 32, 64, 128])
        vocab_size, n_classes = random.choice(SHAPES)
        injection = random.random() < 0.5
        other_loops = random.randint(1, 12)
        other_injection = random.random() < 0.5
        info = (
            f"iteration {iteration}: k={n_layers} L={n_loops} d={d_model} "
            f"vocab_size={vocab_size} V={n_classes} injection={injection} "
            f"other L={other_loops} other injection={other_injection}"
        )
        common = {"n_layers": n_layers, "n_classes": n_classes, "d_model": d_model}
        model = make_model(
            seed=iteration,
            vocab_size=vocab_size,
            n_loops=n_loops,
            input_injection=injection,
            **common,
        )
        other = make_model(
            seed=iteration,
            vocab_size=vocab_size,
            n_loops=other_loops,
            input_injection=other_injection,
            **common,
        )
        counts = count_parameters(model)
        block_expected = n_layers * _layer_formula(d_model)
        total_expected = _total_formula(n_layers, d_model, vocab_size, n_classes)
        assert counts.block == block_expected, f"{info}: block {counts.block}"
        assert counts.total == total_expected, f"{info}: total {counts.total}"
        assert counts.total == _unique_trainable_numel(model), info
        assert count_parameters(other) == counts, f"{info}: {count_parameters(other)}"


@pytest.mark.parametrize("d_model", [64, 128])
def test_layer_parameter_count(d_model: int) -> None:
    """Requirement 10, criterion 3: each Layer has `12·d² + 2·d` parameters with h = 4."""
    actual = sum(p.numel() for p in Layer(d_model, 4, causal=True).parameters())
    expected = _layer_formula(d_model)
    assert actual == expected, f"d={d_model}: expected {expected}, got {actual}"


@pytest.mark.parametrize("d_model", [64, 128])
@pytest.mark.parametrize(("vocab_size", "n_classes"), SHAPES)
def test_grid_counts_match_formulas(
    make_model, d_model: int, vocab_size: int, n_classes: int
) -> None:
    """Requirement 10, criteria 4, 5 and 7: all 7 grid entries against both formulas.

    Failure messages name Model_Name, d, `vocab_size`, V, the expected and actual count.
    """
    for name, (n_layers, n_loops) in MODEL_GRID.items():
        model = make_model(
            vocab_size=vocab_size,
            n_layers=n_layers,
            n_loops=n_loops,
            n_classes=n_classes,
            d_model=d_model,
        )
        counts = count_parameters(model)
        info = f"{name} d={d_model} vocab_size={vocab_size} V={n_classes}"
        block_expected = n_layers * _layer_formula(d_model)
        total_expected = _total_formula(n_layers, d_model, vocab_size, n_classes)
        assert counts.block == block_expected, (
            f"{info}: block expected {block_expected}, got {counts.block}"
        )
        assert counts.total == total_expected, (
            f"{info}: total expected {total_expected}, got {counts.total}"
        )


@pytest.mark.parametrize(("n_layers", "n_loops"), [(1, 6), (2, 3), (3, 2)])
def test_equivalence_pairs_have_equal_counts(make_model, n_layers: int, n_loops: int) -> None:
    """Requirement 9, criterion 4: `(k⊗L)` and `(k⊗1)` have equal block-only and totals.

    Each total also equals the sum of `numel()` over the Model's unique parameter tensors.
    """
    looped = make_model(n_layers=n_layers, n_loops=n_loops)
    stacked = make_model(n_layers=n_layers, n_loops=1)
    looped_counts = count_parameters(looped)
    stacked_counts = count_parameters(stacked)
    pair = f"{n_layers}x{n_loops} vs {n_layers}x1"
    assert looped_counts == stacked_counts, f"{pair}: {looped_counts} vs {stacked_counts}"
    assert looped_counts.total == _unique_trainable_numel(looped), pair
    assert stacked_counts.total == _unique_trainable_numel(stacked), pair

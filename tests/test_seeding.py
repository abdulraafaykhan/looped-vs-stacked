"""Tests for seed_everything (Requirement 14, criterion 1)."""

import random

import numpy as np
import torch

from looped_vs_stacked.seeding import seed_everything


def _draw_all() -> tuple[list[float], np.ndarray, torch.Tensor]:
    return (
        [random.random() for _ in range(5)],
        np.random.random(5),
        torch.rand(5),
    )


def test_same_seed_gives_same_draws() -> None:
    """Requirement 14, criterion 1: one seed fixes random, NumPy and torch draws."""
    for seed in (0, 1, 12345):
        seed_everything(seed)
        first = _draw_all()
        seed_everything(seed)
        second = _draw_all()
        assert first[0] == second[0], f"random differs for seed {seed}"
        assert np.array_equal(first[1], second[1]), f"numpy differs for seed {seed}"
        assert torch.equal(first[2], second[2]), f"torch differs for seed {seed}"


def test_different_seeds_give_different_draws() -> None:
    """Requirement 14, criterion 1: two different seeds change at least one generator."""
    seed_everything(0)
    first = _draw_all()
    seed_everything(1)
    second = _draw_all()
    same = (
        first[0] == second[0]
        and np.array_equal(first[1], second[1])
        and torch.equal(first[2], second[2])
    )
    assert not same, "seeds 0 and 1 gave identical draws from random, numpy and torch"

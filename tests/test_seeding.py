"""Tests for seed_everything and seeded model builds (Requirement 14, criteria 1, 2, 4)."""

import random

import numpy as np
import torch
import torch.nn.functional as F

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


# Feature: m1-core-model, Property 19: The same seed builds the same model and loss
def test_same_seed_builds_same_model_and_loss(make_model) -> None:
    """Requirement 14, criteria 2 and 4: seeded builds of `1x1` and `1x6`.

    Iterations cycle through both models and both injection settings. Two builds with the
    same seed have `torch.equal` parameters and final-position cross-entropy; a build
    with a different seed differs in at least one parameter tensor.
    """
    cases = [(n_loops, injection) for n_loops in (1, 6) for injection in (True, False)]
    for iteration in range(100):
        rng = random.Random(40000 + iteration)
        seed = rng.randint(0, 2**31 - 1)
        other_seed = seed + rng.randint(1, 1000)
        n_loops, injection = cases[iteration % len(cases)]
        info = (
            f"iteration {iteration}: 1x{n_loops} injection={injection} "
            f"seed={seed} other seed={other_seed}"
        )
        settings = {"n_loops": n_loops, "input_injection": injection, "d_model": 32}
        first = make_model(seed=seed, **settings)
        second = make_model(seed=seed, **settings)
        third = make_model(seed=other_seed, **settings)
        generator = torch.Generator().manual_seed(40000 + iteration)
        tokens = torch.randint(0, 64, (4, 17), generator=generator)
        targets = torch.randint(0, 64, (4,), generator=generator)
        first_params = dict(first.named_parameters())
        for name, param in second.named_parameters():
            assert torch.equal(param, first_params[name]), f"{info}: {name} differs"
        first_loss = F.cross_entropy(first(tokens)[:, -1, :], targets)
        second_loss = F.cross_entropy(second(tokens)[:, -1, :], targets)
        assert torch.equal(first_loss, second_loss), f"{info}: {first_loss} vs {second_loss}"
        differs = any(
            not torch.equal(param, first_params[name]) for name, param in third.named_parameters()
        )
        assert differs, f"{info}: a different seed built identical parameters"

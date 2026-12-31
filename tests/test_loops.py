"""Tests for the random-loop range (Requirement 13)."""

import math
import random
from collections import Counter

import torch

from looped_vs_stacked.loops import draw_loops, expected_loops, loop_range
from looped_vs_stacked.seeding import seed_everything


def _draws(l0: int, seed: int, count: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    return [draw_loops(l0, generator) for _ in range(count)]


# Feature: m1-core-model, Property 17: Loop_Range is a consecutive range centred on L0
def test_loop_range_is_consecutive_and_centred() -> None:
    """Requirement 13, criteria 1 and 6: consecutive ints from ceil(L0/2) to floor(3·L0/2).

    Every L0 from 1 to 200 is checked, and the mean of the range must equal L0.
    """
    for iteration, l0 in enumerate(range(1, 201)):
        values = loop_range(l0)
        expected = list(range(math.ceil(l0 / 2), math.floor(3 * l0 / 2) + 1))
        assert values == expected, f"iteration {iteration}, L0={l0}: got {values}"
        assert all(type(v) is int for v in values), f"iteration {iteration}, L0={l0}"
        mean = expected_loops(l0)
        assert isinstance(mean, float), f"iteration {iteration}, L0={l0}: {mean!r}"
        assert mean == l0, f"iteration {iteration}, L0={l0}: mean {mean}"


# Feature: m1-core-model, Property 18: Loop draws are members, repeatable and isolated
# from the global RNG
def test_loop_draws_are_members_repeatable_and_isolated() -> None:
    """Requirement 13, criteria 3, 5 and 7: valid, repeatable draws that spare the global RNG.

    120 iterations cycle L0 through 1 to 12 with a seed drawn per iteration. Two generators
    with that seed each give 100 draws.
    """
    seed_everything(0)
    seeds = [random.randrange(2**31) for _ in range(120)]
    for iteration, seed in enumerate(seeds):
        l0 = 1 + iteration % 12
        allowed = loop_range(l0)
        global_state = torch.get_rng_state()
        first = _draws(l0, seed, 100)
        second = _draws(l0, seed, 100)
        assert torch.equal(global_state, torch.get_rng_state()), (
            f"iteration {iteration}, L0={l0}, seed={seed}: global RNG state changed"
        )
        for value in first:
            assert type(value) is int and value in allowed, (
                f"iteration {iteration}, L0={l0}, seed={seed}: drew {value!r}"
            )
        assert first == second, f"iteration {iteration}, L0={l0}, seed={seed}"


def test_loop_range_fixed_values() -> None:
    """Requirement 13, criterion 2: Loop_Range for L0 = 1 to 6."""
    expected = {
        1: [1],
        2: [1, 2, 3],
        3: [2, 3, 4],
        4: [2, 3, 4, 5, 6],
        5: [3, 4, 5, 6, 7],
        6: [3, 4, 5, 6, 7, 8, 9],
    }
    for l0, values in expected.items():
        assert loop_range(l0) == values, f"L0={l0}: got {loop_range(l0)}"


def test_draw_loops_is_uniform_for_l0_6() -> None:
    """Requirement 13, criterion 4: 70,000 draws for L0 = 6 cover 3 to 9 near 1/7 each."""
    counts = Counter(_draws(6, 0, 70_000))
    assert set(counts) == set(range(3, 10)), f"values drawn: {sorted(counts)}"
    for value, count in sorted(counts.items()):
        frequency = count / 70_000
        assert abs(frequency - 1 / 7) <= 0.01, f"value {value}: frequency {frequency}"


def test_draw_loops_repeats_with_seed() -> None:
    """Requirement 13, criterion 5: 1,000 draws repeat per seed and differ across seeds."""
    for l0 in range(1, 13):
        assert _draws(l0, 0, 1000) == _draws(l0, 0, 1000), f"L0={l0}"
    assert _draws(6, 0, 1000) != _draws(6, 1, 1000), "seeds 0 and 1 gave the same draws"

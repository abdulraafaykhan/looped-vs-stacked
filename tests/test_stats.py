"""Tests for the confidence-interval helpers (M2 Requirement 3)."""

import math
import random
import statistics

import pytest
from scipy import stats as scipy_stats

from looped_vs_stacked.stats import mean_t_interval, paired_difference, wilson_interval


# Feature: m2-modular-addition, Property 3: Wilson intervals contain the observed proportion
def test_wilson_interval_contains_proportion() -> None:
    """Requirement 3.1: `0 ≤ low ≤ k/n ≤ high ≤ 1` for n from 1 to 1,000 and k from 0 to n.

    150 seeded draws plus the edge counts k = 0 and k = n for each drawn n.
    """
    rng = random.Random(30000)
    cases = []
    for _ in range(150):
        n = rng.randint(1, 1000)
        cases += [(rng.randint(0, n), n), (0, n), (n, n)]
    for case, (k, n) in enumerate(cases):
        low, high = wilson_interval(k, n)
        assert 0.0 <= low <= k / n <= high <= 1.0, f"case {case}: k={k} n={n} got {low, high}"


# Feature: m2-modular-addition, Property 4: T-intervals and paired differences match an independent computation  # noqa: E501
def test_t_interval_and_paired_difference_match_reference() -> None:
    """Requirements 3.3 and 3.5: compare with the `statistics` module and the scipy quantile.

    150 seeded lists of 2 to 20 values; each is also paired with a second list of the same
    length, and swapping the pair must negate the mean and swap the negated bounds.
    """
    rng = random.Random(30001)
    for case in range(150):
        n = rng.randint(2, 20)
        a = [rng.uniform(-10.0, 10.0) for _ in range(n)]
        b = [rng.uniform(-10.0, 10.0) for _ in range(n)]
        info = f"case {case}: n={n} a={a} b={b}"
        t = scipy_stats.t.ppf(0.975, n - 1)
        mean = statistics.mean(a)
        half = t * statistics.stdev(a) / math.sqrt(n)
        result = mean_t_interval(a)
        assert result.n == n, info
        assert result.mean == pytest.approx(mean, abs=1e-9), info
        assert result.low == pytest.approx(mean - half, abs=1e-9), info
        assert result.high == pytest.approx(mean + half, abs=1e-9), info
        assert result.low <= result.mean <= result.high, info

        diff = paired_difference(a, b)
        expected = mean_t_interval([x - y for x, y in zip(a, b, strict=True)])
        assert diff.mean == pytest.approx(expected.mean, abs=1e-9), info
        assert diff.low == pytest.approx(expected.low, abs=1e-9), info
        assert diff.high == pytest.approx(expected.high, abs=1e-9), info
        swapped = paired_difference(b, a)
        assert swapped.mean == pytest.approx(-diff.mean, abs=1e-9), info
        assert swapped.low == pytest.approx(-diff.high, abs=1e-9), info
        assert swapped.high == pytest.approx(-diff.low, abs=1e-9), info


@pytest.mark.parametrize(
    ("k", "n", "expected"),
    [(8, 10, (0.4902, 0.9433)), (0, 10, (0.0, 0.2775)), (10, 10, (0.7225, 1.0))],
)
def test_wilson_hand_values(k: int, n: int, expected: tuple[float, float]) -> None:
    """Requirement 3.2: Wilson intervals for 8/10, 0/10 and 10/10."""
    low, high = wilson_interval(k, n)
    assert low == pytest.approx(expected[0], abs=5e-4)
    assert high == pytest.approx(expected[1], abs=5e-4)


def test_t_interval_hand_values() -> None:
    """Requirement 3.4: `[1, 2, 3, 4, 5]` gives mean 3.0 and bounds (1.0368, 4.9632)."""
    result = mean_t_interval([1, 2, 3, 4, 5])
    assert result.mean == 3.0
    assert result.n == 5
    assert result.low == pytest.approx(1.0368, abs=5e-4)
    assert result.high == pytest.approx(4.9632, abs=5e-4)
    assert round(scipy_stats.t.ppf(0.975, 4), 3) == 2.776


def test_paired_difference_hand_values() -> None:
    """Requirement 3.5: the paired example has mean 0.3 and bounds (0.2122, 0.3878)."""
    a = [0.9, 0.8, 0.85, 0.95, 0.7]
    b = [0.5, 0.6, 0.55, 0.65, 0.4]
    result = paired_difference(a, b)
    assert result.mean == pytest.approx(0.3, abs=1e-9)
    assert result.low == pytest.approx(0.2122, abs=5e-4)
    assert result.high == pytest.approx(0.3878, abs=5e-4)


@pytest.mark.parametrize(
    ("k", "n", "name"), [(0, 0, "total"), (-1, 10, "successes"), (11, 10, "successes")]
)
def test_wilson_bad_input_names_argument(k: int, n: int, name: str) -> None:
    """Requirement 3.6: `n < 1`, `k < 0` or `k > n` raise naming the argument."""
    with pytest.raises(ValueError, match=name):
        wilson_interval(k, n)


def test_t_interval_needs_two_values() -> None:
    """Requirement 3.6: fewer than 2 values raise naming `values`."""
    with pytest.raises(ValueError, match="values"):
        mean_t_interval([1.0])


def test_paired_difference_needs_equal_lengths() -> None:
    """Requirement 3.6: lists of different lengths raise naming `a` and `b`."""
    with pytest.raises(ValueError, match="a and b"):
        paired_difference([1.0, 2.0, 3.0], [1.0, 2.0])

"""Confidence intervals for accuracies and per-seed results.

Every reported accuracy carries an interval. A single run uses the Wilson score interval
for its proportion of correct answers; results over seeds use a t-interval of the mean,
and two models trained on the same data seeds are compared with the t-interval of their
per-seed differences. The run script and the figure script call these helpers so that
every number is computed one way. See docs/METHODS.md section 15.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats as scipy_stats


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Wilson score 95% interval for the proportion `successes / total`.

    With `p̂ = k / n` and `z` the 0.975 quantile of the standard normal distribution, the
    centre is `(p̂ + z²/(2n)) / (1 + z²/n)` and the half-width is
    `z · sqrt(p̂(1 − p̂)/n + z²/(4n²)) / (1 + z²/n)`. See docs/METHODS.md section 15.

    Args:
        successes: Number of correct answers `k`, between 0 and `total`.
        total: Number of examples `n`, at least 1.

    Returns:
        The bounds `(low, high)`, clipped to `[0, 1]`; `low` is exactly 0 when `k = 0`
        and `high` is exactly 1 when `k = n`.

    Raises:
        ValueError: If `total < 1` or `successes` is outside `0 .. total`.
    """
    if total < 1:
        raise ValueError(f"total must be at least 1, got {total!r}")
    if not 0 <= successes <= total:
        raise ValueError(f"successes must be between 0 and total={total}, got {successes!r}")
    z = scipy_stats.norm.ppf(0.975)
    p_hat = successes / total
    denominator = 1 + z * z / total
    centre = (p_hat + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(p_hat * (1 - p_hat) / total + z * z / (4 * total**2)) / denominator
    # At k = 0 the exact lower bound is 0, and at k = n the exact upper bound is 1, but
    # floating-point rounding can land a few ulps away, so those edges are set exactly.
    low = 0.0 if successes == 0 else max(0.0, float(centre - half_width))
    high = 1.0 if successes == total else min(1.0, float(centre + half_width))
    return low, high


@dataclass(frozen=True)
class MeanInterval:
    """A sample mean with its 95% t-interval. See docs/METHODS.md section 15.

    Attributes:
        mean: The sample mean.
        low: Lower bound of the interval.
        high: Upper bound of the interval.
        n: Number of values.
    """

    mean: float
    low: float
    high: float
    n: int


def mean_t_interval(values: Sequence[float]) -> MeanInterval:
    """Mean and 95% t-interval `mean ± t · s / sqrt(n)` of per-seed values.

    `s` is the sample standard deviation with divisor `n − 1`, and `t` is the 0.975
    quantile of the t distribution with `n − 1` degrees of freedom (2.776 for 5 seeds).
    See docs/METHODS.md section 15.

    Args:
        values: At least 2 finite values, for example one accuracy per seed.

    Returns:
        The mean, the interval bounds and the count.

    Raises:
        ValueError: If `values` has fewer than 2 entries.
    """
    n = len(values)
    if n < 2:
        raise ValueError(f"values must hold at least 2 entries, got {n}")
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    t = scipy_stats.t.ppf(0.975, n - 1)
    half_width = float(t * np.std(array, ddof=1) / math.sqrt(n))
    return MeanInterval(mean=mean, low=mean - half_width, high=mean + half_width, n=n)


def paired_difference(a: Sequence[float], b: Sequence[float]) -> MeanInterval:
    """Mean and 95% t-interval of the per-seed differences `a_i − b_i`.

    Both models of a pair are trained with the same data seeds, so taking differences per
    seed removes the variation that the two runs of one seed share. See docs/METHODS.md
    section 15.

    Args:
        a: Per-seed values of the first model.
        b: Per-seed values of the second model, in the same seed order as `a`.

    Returns:
        The t-interval of the differences, as from `mean_t_interval`.

    Raises:
        ValueError: If `a` and `b` have different lengths, or fewer than 2 entries.
    """
    if len(a) != len(b):
        raise ValueError(f"a and b must have equal lengths, got {len(a)} and {len(b)}")
    return mean_t_interval([x - y for x, y in zip(a, b, strict=True)])

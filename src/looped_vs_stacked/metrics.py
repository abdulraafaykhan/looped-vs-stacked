"""Grokking step metrics computed from the accuracy history of one Task A run.

`threshold_step` finds the first evaluation point at which an accuracy reaches 0.99, and
`grokking_steps` turns the train and test histories into the two threshold steps, the
grokking delay and the `grokked` flag. `scripts/run_experiment.py` writes these into
`metrics.json`. See docs/METHODS.md section 14.

For Task B, `per_hop_summary` turns per-hop correct counts into accuracies with Wilson
bounds, and `count_loss_spikes` counts loss spikes in a training run. Steps to 90%
validation accuracy use `threshold_step` with a threshold of 0.90. See docs/METHODS.md
section 18.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from looped_vs_stacked.data.pointer import TRAIN_HOPS
from looped_vs_stacked.stats import wilson_interval

CHANCE_TASK_B = 1 / 64
"""Accuracy of a uniform guess over the 64 node ids (docs/METHODS.md section 18)."""

GROK_THRESHOLD = 0.99
"""Accuracy that counts as solved for the threshold steps (docs/METHODS.md section 14)."""


def threshold_step(
    steps: Sequence[int], accuracies: Sequence[float], threshold: float = GROK_THRESHOLD
) -> int | None:
    """Return the first evaluation step whose accuracy is at least `threshold`.

    The resolution is the spacing of the evaluation points. See docs/METHODS.md
    section 14.

    Args:
        steps: Evaluation steps in increasing order.
        accuracies: Accuracy at each step, same length as `steps`.
        threshold: Accuracy to reach.

    Returns:
        The first step with `accuracy >= threshold`, or None if no step reaches it.

    Raises:
        ValueError: If `steps` and `accuracies` differ in length.
    """
    for step, accuracy in zip(steps, accuracies, strict=True):
        if accuracy >= threshold:
            return step
    return None


@dataclass(frozen=True)
class GrokkingSteps:
    """Threshold steps of train and test accuracy and the delay between them.

    See docs/METHODS.md section 14.

    Attributes:
        train_step: First evaluation step with train accuracy at least 0.99, or None.
        test_step: First evaluation step with test accuracy at least 0.99, or None.
        delay: `test_step - train_step` when both exist, otherwise None. A negative value
            is kept as computed.
        grokked: Whether test accuracy reached 0.99.
    """

    train_step: int | None
    test_step: int | None
    delay: int | None
    grokked: bool


def grokking_steps(
    steps: Sequence[int], train_acc: Sequence[float], test_acc: Sequence[float]
) -> GrokkingSteps:
    """Compute the threshold steps, the grokking delay and the `grokked` flag.

    See docs/METHODS.md section 14.

    Args:
        steps: Evaluation steps in increasing order.
        train_acc: Train accuracy at each step.
        test_acc: Test accuracy at each step.

    Returns:
        The grokking step metrics of the run.

    Raises:
        ValueError: If the three sequences differ in length.
    """
    train_step = threshold_step(steps, train_acc)
    test_step = threshold_step(steps, test_acc)
    both = train_step is not None and test_step is not None
    return GrokkingSteps(
        train_step=train_step,
        test_step=test_step,
        delay=test_step - train_step if both else None,
        grokked=test_step is not None,
    )


def _mean_accuracy(per_hop: dict[int, dict], hops: Sequence[int]) -> float | None:
    """Mean of the per-hop accuracies over the hops in `hops` that are present."""
    present = [per_hop[k]["accuracy"] for k in hops if k in per_hop]
    return sum(present) / len(present) if present else None


def per_hop_summary(
    counts: dict[int, tuple[int, int]], in_range: tuple[int, ...] = TRAIN_HOPS
) -> dict:
    """Turn per-hop correct counts into accuracies, Wilson bounds and range means.

    Accuracy is `correct / n` per hop count k. The in-range mean averages the accuracies
    of the present hops in `in_range` with equal weight per hop; the out-of-range mean
    does the same for the present hops above `max(in_range)`. See docs/METHODS.md
    section 18.

    Args:
        counts: `{k: (correct, n)}` as returned by `eval.evaluate_pointer`.
        in_range: Hop counts used in training.

    Returns:
        `{"per_hop": {k: {"correct", "n", "accuracy", "wilson_low", "wilson_high"}},
        "in_range_mean", "out_of_range_mean", "chance"}`. `out_of_range_mean` is None when
        no hop above `max(in_range)` is present.
    """
    per_hop: dict[int, dict] = {}
    for k in sorted(counts):
        correct, n = counts[k]
        low, high = wilson_interval(correct, n)
        per_hop[k] = {
            "correct": correct,
            "n": n,
            "accuracy": correct / n,
            "wilson_low": low,
            "wilson_high": high,
        }
    beyond = [k for k in per_hop if k > max(in_range)]
    return {
        "per_hop": per_hop,
        "in_range_mean": _mean_accuracy(per_hop, in_range),
        "out_of_range_mean": _mean_accuracy(per_hop, beyond),
        "chance": CHANCE_TASK_B,
    }


def count_loss_spikes(losses: Sequence[float], window: int = 100, factor: float = 3.0) -> int:
    """Count loss spikes in a per-step training loss list.

    Step t (0-based, `t >= window`) is marked when `losses[t] > factor * median(losses[t -
    window : t])`. A run of consecutive marked steps counts as one spike, so a slow
    recovery after one jump is not counted many times. See docs/METHODS.md section 18.

    Args:
        losses: Training loss at each step.
        window: Number of preceding steps in the median.
        factor: Ratio to the median above which a step is marked.

    Returns:
        The number of runs of consecutive marked steps.
    """
    values = np.asarray(losses, dtype=np.float64)
    if values.shape[0] <= window:
        return 0
    medians = np.median(np.lib.stride_tricks.sliding_window_view(values[:-1], window), axis=1)
    marked = values[window:] > factor * medians
    starts = marked & ~np.concatenate(([False], marked[:-1]))
    return int(starts.sum())

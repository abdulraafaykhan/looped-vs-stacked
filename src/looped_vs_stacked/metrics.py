"""Grokking step metrics computed from the accuracy history of one Task A run.

`threshold_step` finds the first evaluation point at which an accuracy reaches 0.99, and
`grokking_steps` turns the train and test histories into the two threshold steps, the
grokking delay and the `grokked` flag. `scripts/run_experiment.py` writes these into
`metrics.json`. See docs/METHODS.md section 14.
"""

from collections.abc import Sequence
from dataclasses import dataclass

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

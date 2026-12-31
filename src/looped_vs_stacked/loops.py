"""Loop-count range for random-loop training.

A model configured with `n_loops = L0` and trained with random loop counts draws its loop
count per batch from the Loop_Range around L0. This module defines that range, draws from
it with a caller-supplied generator, and gives its mean. Training code in M5 calls these
functions; `flops.py` relies on the mean being L0. See docs/METHODS.md section 10.
"""

import torch


def loop_range(l0: int) -> list[int]:
    """Return the loop counts allowed for random-loop training around `l0`.

    The range runs from the ceiling of half of L0 up to the floor of three halves of L0,
    in steps of one: `{ceil(L0/2), ..., floor(3·L0/2)}`. Integer division gives the ceiling
    as `(L0 + 1) // 2`, so no float rounding is involved. `l0` comes from a validated
    model config, so it is not checked here. See docs/METHODS.md section 10.

    Args:
        l0: Configured loop count, an integer of 1 or more.

    Returns:
        The loop counts in ascending order, for example `[3, 4, 5, 6, 7, 8, 9]` for 6.
    """
    return list(range((l0 + 1) // 2, (3 * l0) // 2 + 1))


def draw_loops(l0: int, generator: torch.Generator) -> int:
    """Draw one loop count uniformly from `loop_range(l0)`.

    Each value in the range has probability one over the range length. The draw uses only
    `generator`, so the PyTorch global generator is left untouched and draws from it, such
    as model initialization, do not depend on how many loop counts were drawn. See
    docs/METHODS.md section 10.

    Args:
        l0: Configured loop count, an integer of 1 or more.
        generator: Seeded `torch.Generator` owned by the caller.

    Returns:
        One loop count as a Python int.
    """
    values = loop_range(l0)
    index = torch.randint(len(values), (1,), generator=generator)
    return values[int(index)]


def expected_loops(l0: int) -> float:
    """Return the mean of `loop_range(l0)`.

    For a range of consecutive integers the mean is the average of its two ends,
    `(ceil(L0/2) + floor(3·L0/2)) / 2`, which equals L0 for every positive integer L0.
    FLOPs for random-loop models are therefore reported at L0 loops. See docs/METHODS.md
    section 10.

    Args:
        l0: Configured loop count, an integer of 1 or more.

    Returns:
        The mean loop count as a float.
    """
    values = loop_range(l0)
    return sum(values) / len(values)

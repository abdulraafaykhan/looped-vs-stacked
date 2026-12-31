"""Seed every random number generator the project uses from one integer.

Python `random`, NumPy and the PyTorch global generator each keep their own state, so a
run is only repeatable when all three start from a known seed. The tests, the callers of
`flops.counted_flops` and the workers of `scripts/bench_speed.py` call `seed_everything`
before building a model.
"""

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python `random`, NumPy and the PyTorch global generator with the same integer.

    The seed is passed unchanged to `random.seed`, `numpy.random.seed` and
    `torch.manual_seed`. No range check is done here; each library rejects values it cannot
    use. See docs/METHODS.md section 11 for what is and is not repeatable.

    Args:
        seed: Integer seed shared by all three generators.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

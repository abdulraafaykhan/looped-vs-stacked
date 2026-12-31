"""Public names of the task data code, so callers import from `looped_vs_stacked.data`.

This module re-exports the Task A dataset and split from `data/modular_addition.py`. The
training loop in `train.py` and the tests import these names from here. See
docs/METHODS.md section 13.
"""

from looped_vs_stacked.data.modular_addition import (
    TaskASplit,
    make_task_a_split,
    modular_addition_pairs,
    split_indices,
)

__all__ = [
    "TaskASplit",
    "make_task_a_split",
    "modular_addition_pairs",
    "split_indices",
]

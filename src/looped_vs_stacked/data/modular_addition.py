"""Task A data: every pair `(a, b)` with its sum `(a + b) mod p`, and a seeded split.

Task A is the grokking control task of the study. Each example is three tokens
`[a, b, =]`, where `=` is the token id `p`, and the label is `(a + b) mod p`. All `p²` pairs
are built once and split at random into a train and a test set. The training loop in
`train.py` reads the split from `make_task_a_split`. See docs/METHODS.md section 13.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


def _check_modulus(p: object) -> None:
    # bool is a subclass of int, so it must be rejected before the int check passes it.
    if isinstance(p, bool) or not isinstance(p, int) or p < 2:
        raise ValueError(f"modulus must be an int of at least 2, got {p!r}")


def modular_addition_pairs(p: int) -> tuple[Tensor, Tensor]:
    """Build all `p²` Task A examples in a fixed order.

    Row `i` holds `a = i // p`, `b = i % p` and the equals token `p`; its label is
    `(a + b) mod p`. See docs/METHODS.md section 13.

    Args:
        p: The modulus, an int of at least 2.

    Returns:
        Tokens of shape `(p², 3)` and labels of shape `(p²,)`, both int64.

    Raises:
        ValueError: If `p` is not an int or is below 2.
    """
    _check_modulus(p)
    index = torch.arange(p * p)
    a = index // p
    b = index % p
    equals = torch.full_like(index, p)
    tokens = torch.stack([a, b, equals], dim=1)
    labels = (a + b) % p
    return tokens, labels


def split_indices(p: int, train_fraction: float, seed: int) -> tuple[Tensor, Tensor]:
    """Split the `p²` example indices at random into sorted train and test indices.

    The train set holds `round(train_fraction · p²)` indices (Python `round`). The
    permutation comes from a `torch.Generator` seeded with `seed`, so the split is
    repeatable and the global PyTorch random state is neither read nor changed. See
    docs/METHODS.md section 13.

    Args:
        p: The modulus, an int of at least 2.
        train_fraction: Share of the pairs in the train set, strictly between 0 and 1.
        seed: Seed of the generator that draws the permutation.

    Returns:
        Train indices of shape `(n_train,)` and test indices of shape `(p² - n_train,)`,
        both int64 and sorted ascending.

    Raises:
        ValueError: If `p` is invalid, or if `train_fraction` is not strictly between 0
            and 1 or rounds to an empty train or test set.
    """
    _check_modulus(p)
    n_pairs = p * p
    if not 0 < train_fraction < 1:
        raise ValueError(f"train_fraction must be strictly between 0 and 1, got {train_fraction!r}")
    n_train = round(train_fraction * n_pairs)
    if n_train in (0, n_pairs):
        raise ValueError(
            f"train_fraction {train_fraction!r} gives {n_train} of {n_pairs} pairs in the "
            "train set; both sets must be non-empty"
        )
    # A private generator keeps the split independent of model initialisation, which
    # draws from the global state after seed_everything.
    perm = torch.randperm(n_pairs, generator=torch.Generator().manual_seed(seed))
    return perm[:n_train].sort().values, perm[n_train:].sort().values


@dataclass(frozen=True)
class TaskASplit:
    """The Task A train and test examples for one modulus, fraction and seed.

    See docs/METHODS.md section 13.

    Attributes:
        modulus: p.
        train_tokens: Int64 tokens of shape `(n_train, 3)`.
        train_labels: Int64 labels of shape `(n_train,)`.
        test_tokens: Int64 tokens of shape `(n_test, 3)`.
        test_labels: Int64 labels of shape `(n_test,)`.
    """

    modulus: int
    train_tokens: Tensor
    train_labels: Tensor
    test_tokens: Tensor
    test_labels: Tensor

    @property
    def vocab_size(self) -> int:
        """Number of input token ids: the `p` residues plus the equals token."""
        return self.modulus + 1

    @property
    def n_classes(self) -> int:
        """Number of output classes: the `p` residues."""
        return self.modulus

    @property
    def equals_token(self) -> int:
        """Token id of `=`, which marks the answer position."""
        return self.modulus


def make_task_a_split(p: int, train_fraction: float, seed: int) -> TaskASplit:
    """Build the Task A examples and split them with `split_indices`.

    See docs/METHODS.md section 13.

    Args:
        p: The modulus, an int of at least 2.
        train_fraction: Share of the pairs in the train set, strictly between 0 and 1.
        seed: Seed of the split generator.

    Returns:
        The `TaskASplit` holding the train and test tensors.

    Raises:
        ValueError: If `p` or `train_fraction` is invalid.
    """
    tokens, labels = modular_addition_pairs(p)
    train_index, test_index = split_indices(p, train_fraction, seed)
    return TaskASplit(
        modulus=p,
        train_tokens=tokens[train_index],
        train_labels=labels[train_index],
        test_tokens=tokens[test_index],
        test_labels=labels[test_index],
    )

"""Tests for the Task A dataset and split (M2 Requirements 1 and 2)."""

import random

import pytest
import torch

from looped_vs_stacked.data import make_task_a_split, modular_addition_pairs, split_indices


# Feature: m2-modular-addition, Property 1: Every example has its true sum
def test_every_example_has_its_true_sum() -> None:
    """Requirements 1.1 and 1.2: rows, labels and token counts for p from 2 to 120.

    Each row is compared with a Python double loop over a and b, and the split reports
    `vocab_size = p + 1`, `n_classes = p` and `equals_token = p`.
    """
    for case, p in enumerate(range(2, 121)):
        tokens, labels = modular_addition_pairs(p)
        assert tokens.shape == (p * p, 3), f"case {case}, p={p}: tokens {tuple(tokens.shape)}"
        assert labels.shape == (p * p,), f"case {case}, p={p}: labels {tuple(labels.shape)}"
        expected_rows = [[a, b, p] for a in range(p) for b in range(p)]
        expected_labels = [(a + b) % p for a in range(p) for b in range(p)]
        assert tokens.tolist() == expected_rows, f"case {case}, p={p}: token rows differ"
        assert labels.tolist() == expected_labels, f"case {case}, p={p}: labels differ"
        split = make_task_a_split(p, 0.5, case)
        sizes = (split.vocab_size, split.n_classes, split.equals_token)
        assert sizes == (p + 1, p, p), f"case {case}, p={p}: got {sizes}"


# Feature: m2-modular-addition, Property 2: The split is a seeded partition that leaves the global RNG alone  # noqa: E501
def test_split_is_seeded_partition() -> None:
    """Requirements 2.1, 2.2 and 2.4: disjoint, covering, sized, repeatable, RNG untouched.

    Draws p from 2 to 120, a fraction f with `0 < round(f·p²) < p²` and a seed from 0 to
    10⁶, 150 times.
    """
    rng = random.Random(20000)
    for case in range(150):
        p = rng.randint(2, 120)
        n_pairs = p * p
        f = rng.random()
        while not 0 < round(f * n_pairs) < n_pairs:
            f = rng.random()
        seed = rng.randint(0, 10**6)
        info = f"case {case}: p={p} f={f} seed={seed}"
        state_before = torch.get_rng_state()
        train, test = split_indices(p, f, seed)
        train_again, test_again = split_indices(p, f, seed)
        assert torch.equal(torch.get_rng_state(), state_before), f"{info}: global RNG changed"
        train_set, test_set = set(train.tolist()), set(test.tolist())
        assert not train_set & test_set, f"{info}: train and test overlap"
        assert train_set | test_set == set(range(n_pairs)), f"{info}: union is not all pairs"
        assert len(train) == round(f * n_pairs), f"{info}: train size {len(train)}"
        assert len(train) + len(test) == n_pairs, f"{info}: duplicate indices"
        assert torch.equal(train, train_again), f"{info}: train differs on repeat"
        assert torch.equal(test, test_again), f"{info}: test differs on repeat"


@pytest.mark.parametrize("p", [0, 1, -3, 2.5, True])
def test_bad_modulus_raises_naming_value(p: object) -> None:
    """Requirement 1.3: a non-int or a modulus below 2 raises naming the value."""
    with pytest.raises(ValueError, match=f"got {p!r}"):
        modular_addition_pairs(p)
    with pytest.raises(ValueError, match=f"got {p!r}"):
        make_task_a_split(p, 0.3, 0)


@pytest.mark.parametrize("f", [0.3, 0.5])
def test_different_seeds_give_different_train_sets(f: float) -> None:
    """Requirement 2.3: seeds 0 to 4 at p = 113 give pairwise different train sets."""
    train_sets = [split_indices(113, f, seed)[0] for seed in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not torch.equal(train_sets[i], train_sets[j]), f"f={f}: seeds {i} and {j}"


@pytest.mark.parametrize("f", [0, 1, -0.1, 1.5, 1e-6])
def test_bad_train_fraction_raises_naming_it(f: float) -> None:
    """Requirement 2.5: a fraction outside (0, 1) or one giving an empty set raises."""
    with pytest.raises(ValueError, match="train_fraction"):
        split_indices(113, f, 0)


@pytest.mark.parametrize(("f", "n_train", "n_test"), [(0.3, 3831, 8938), (0.5, 6384, 6385)])
def test_split_sizes_at_p_113(f: float, n_train: int, n_test: int) -> None:
    """Requirement 2.6: the split sizes at p = 113 for fractions 0.3 and 0.5."""
    split = make_task_a_split(113, f, 0)
    assert split.train_tokens.shape == (n_train, 3)
    assert split.train_labels.shape == (n_train,)
    assert split.test_tokens.shape == (n_test, 3)
    assert split.test_labels.shape == (n_test,)

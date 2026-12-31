"""Tests for the Task B pointer chasing generator in `data/pointer.py` (METHODS section 17)."""

import random
from functools import partial

import pytest
import torch

from looped_vs_stacked.data.pointer import (
    EVAL_HOPS,
    MAX_HOPS,
    N_EDGES,
    N_NODES,
    SEQ_LEN,
    TEST_SEED,
    TRAIN_HOPS,
    VAL_SEED,
    PointerBatch,
    make_eval_set,
    sample_batch,
    sample_train_batch,
    val_fast,
)

ITERATIONS = 100


def _draw_case(rng: random.Random) -> tuple[int, int, tuple[int, ...], bool]:
    """Draw a seed, batch size, non-empty hop set inside 1..16 and the sampler to use."""
    seed = rng.randrange(2**31)
    batch_size = rng.randint(1, 256)
    hop_set = tuple(sorted(rng.sample(range(1, MAX_HOPS + 1), rng.randint(1, MAX_HOPS))))
    use_train_sampler = rng.random() < 0.5
    return seed, batch_size, hop_set, use_train_sampler


def _sample(seed: int, batch_size: int, hop_set: tuple[int, ...], use_train: bool):
    generator = torch.Generator().manual_seed(seed)
    if use_train:
        return sample_train_batch(batch_size, generator, hop_set)
    hop_rng = random.Random(seed)
    hops = torch.tensor([hop_rng.choice(hop_set) for _ in range(batch_size)])
    return sample_batch(hops, generator)


def _assert_batches_equal(a: PointerBatch, b: PointerBatch, message: str) -> None:
    for name in ("edge_src", "edge_dst", "start", "hops", "target", "path", "start_index"):
        assert torch.equal(getattr(a, name), getattr(b, name)), f"{message}, field {name}"


def _example_keys(batch: PointerBatch) -> set[tuple]:
    """Return one hashable key per Example: the presented edges and the query."""
    rows = zip(
        batch.edge_src.tolist(),
        batch.edge_dst.tolist(),
        batch.start.tolist(),
        batch.hops.tolist(),
        strict=True,
    )
    return {(tuple(src), tuple(dst), s, k) for src, dst, s, k in rows}


def test_examples_are_valid() -> None:
    # Feature: m3-pointer-chasing, Property 1: Generated Examples are valid
    """Paths, edges, hops, j, start and target follow the definition.

    Validates Requirements 2.1, 2.2, 2.3, 2.4, 2.7, 14.2.
    """
    rng = random.Random(0)
    for i in range(ITERATIONS):
        seed, batch_size, hop_set, use_train = _draw_case(rng)
        batch = _sample(seed, batch_size, hop_set, use_train)
        case = f"iteration {i}, seed {seed}, B {batch_size}, hops {hop_set}, train {use_train}"
        assert len(batch) == batch_size, case
        assert batch.path.shape == (batch_size, SEQ_LEN), case
        assert batch.edge_src.shape == (batch_size, N_EDGES), case
        assert int(batch.path.min()) >= 0 and int(batch.path.max()) < N_NODES, case
        for row in range(batch_size):
            path = batch.path[row].tolist()
            k = int(batch.hops[row])
            j = int(batch.start_index[row])
            row_case = f"{case}, row {row}, path {path}, k {k}, j {j}"
            assert len(set(path)) == SEQ_LEN, row_case
            presented = sorted(
                zip(batch.edge_src[row].tolist(), batch.edge_dst[row].tolist(), strict=True)
            )
            assert presented == sorted(zip(path[:-1], path[1:], strict=True)), row_case
            assert k in hop_set, row_case
            assert 0 <= j <= N_EDGES - k, row_case
            assert int(batch.start[row]) == path[j], row_case
            assert int(batch.target[row]) == path[j + k], row_case


def test_target_is_brute_force_answer() -> None:
    # Feature: m3-pointer-chasing, Property 2: The target is the brute-force answer from the presented Edges  # noqa: E501
    """Following the presented edges k times from the start node reaches the target.

    The lookup is built from `edge_src` and `edge_dst` only, never from `path`.
    Validates Requirements 2.3, 14.1.
    """
    rng = random.Random(1)
    for i in range(ITERATIONS):
        seed, batch_size, hop_set, use_train = _draw_case(rng)
        batch = _sample(seed, batch_size, hop_set, use_train)
        rows = zip(
            batch.edge_src.tolist(),
            batch.edge_dst.tolist(),
            batch.start.tolist(),
            batch.hops.tolist(),
            batch.target.tolist(),
            strict=True,
        )
        for row, (src, dst, start, k, target) in enumerate(rows):
            successor = dict(zip(src, dst, strict=True))
            node = start
            for _ in range(k):
                node = successor[node]
            assert node == target, (
                f"iteration {i}, seed {seed}, row {row}, start {start}, k {k}, "
                f"brute force {node}, target {target}"
            )


def test_sampling_is_repeatable_and_isolated() -> None:
    # Feature: m3-pointer-chasing, Property 3: Sampling is repeatable and isolated from the global generator  # noqa: E501
    """Equal seeds give equal batches and the global RNG state does not change.

    Validates Requirements 2.5, 6.7.
    """
    rng = random.Random(2)
    for i in range(ITERATIONS):
        seed, batch_size, hop_set, use_train = _draw_case(rng)
        case = f"iteration {i}, seed {seed}, B {batch_size}, hops {hop_set}, train {use_train}"
        state_before = torch.get_rng_state()
        first = _sample(seed, batch_size, hop_set, use_train)
        second = _sample(seed, batch_size, hop_set, use_train)
        assert torch.equal(state_before, torch.get_rng_state()), case
        _assert_batches_equal(first, second, case)


def test_invalid_arguments_are_rejected() -> None:
    # Feature: m3-pointer-chasing, Property 4: Invalid generator arguments are rejected
    """Bad hop counts, sizes and empty hop sets raise ValueError naming the value.

    Validates Requirement 2.6.
    """
    rng = random.Random(3)
    generator = torch.Generator().manual_seed(0)
    small_set = make_eval_set(0, 2)
    for i in range(ITERATIONS):
        bad_hop = rng.choice([rng.randint(-20, 0), rng.randint(MAX_HOPS + 1, 40)])
        bad_size = rng.randint(-20, 0)
        case = f"iteration {i}, bad hop {bad_hop}, bad size {bad_size}"
        calls = [
            (partial(sample_batch, torch.tensor([1, bad_hop, 2]), generator), str(bad_hop)),
            (partial(sample_train_batch, 4, generator, (bad_hop,)), str(bad_hop)),
            (partial(make_eval_set, 0, 2, (1, bad_hop)), str(bad_hop)),
            (partial(sample_batch, torch.zeros(0, dtype=torch.long), generator), "0"),
            (partial(sample_train_batch, bad_size, generator), str(bad_size)),
            (partial(make_eval_set, 0, bad_size), str(bad_size)),
            (partial(val_fast, small_set, bad_size), str(bad_size)),
            (partial(sample_train_batch, 4, generator, ()), "()"),
            (partial(make_eval_set, 0, 2, ()), "()"),
            (partial(val_fast, small_set, 1, ()), "()"),
        ]
        for number, (call, value) in enumerate(calls):
            with pytest.raises(ValueError) as error:
                call()
            assert value in str(error.value), f"{case}, call {number}, message {error.value}"


def test_edge_order_differs_from_path_order() -> None:
    """At least 99% of 1,000 Examples show their edges out of path order."""
    batch = sample_train_batch(1000, torch.Generator().manual_seed(0))
    in_path_order = (batch.edge_src == batch.path[:, :N_EDGES]).all(dim=1)
    assert int(in_path_order.sum()) <= 10


def test_hop_and_start_frequencies_are_uniform() -> None:
    """Hop counts over Train_Hops and j over 0..15 (for k = 1) are within 0.01 of uniform."""
    n = 60_000
    batch = sample_train_batch(n, torch.Generator().manual_seed(1))
    hop_freq = torch.bincount(batch.hops, minlength=MAX_HOPS + 1)[1:7].double() / n
    assert torch.all((hop_freq - 1 / len(TRAIN_HOPS)).abs() < 0.01), hop_freq
    one_hop = sample_batch(torch.ones(n, dtype=torch.long), torch.Generator().manual_seed(2))
    j_freq = torch.bincount(one_hop.start_index, minlength=N_EDGES).double() / n
    assert j_freq.shape == (N_EDGES,)
    assert torch.all((j_freq - 1 / N_EDGES).abs() < 0.01), j_freq


def test_eval_set_blocks_are_sorted_by_hop() -> None:
    """`make_eval_set` gives `per_hop` rows per hop in hop-set order."""
    per_hop = 50
    eval_set = make_eval_set(VAL_SEED, per_hop)
    expected = torch.tensor(EVAL_HOPS).repeat_interleave(per_hop)
    assert torch.equal(eval_set.hops, expected)
    assert len(eval_set) == per_hop * len(EVAL_HOPS)


def test_val_set_is_fixed() -> None:
    """Building the Val_Set twice gives equal tensors."""
    _assert_batches_equal(make_eval_set(VAL_SEED, 200), make_eval_set(VAL_SEED, 200), "val")


def test_val_fast_takes_first_rows_of_each_block() -> None:
    """`val_fast` keeps the first `per_hop` rows of each Train_Hops block."""
    val_set = make_eval_set(VAL_SEED, 50)
    fast = val_fast(val_set, 20)
    index = torch.cat([torch.arange(20) + 50 * (k - 1) for k in TRAIN_HOPS])
    _assert_batches_equal(fast, val_set.select(index), "val_fast")
    assert torch.equal(fast.hops, torch.tensor(TRAIN_HOPS).repeat_interleave(20))


def test_train_val_and_test_share_no_example() -> None:
    """First training batches of seeds 0 to 4 and 1000, Val_Set and Test_Set are disjoint.

    Validates Requirements 3.4, 14.3.
    """
    val_keys = _example_keys(make_eval_set(VAL_SEED, 200))
    test_keys = _example_keys(make_eval_set(TEST_SEED, 200))
    assert not val_keys & test_keys
    for seed in (0, 1, 2, 3, 4, 1000):
        train_keys = _example_keys(sample_train_batch(128, torch.Generator().manual_seed(seed)))
        assert not train_keys & val_keys, f"seed {seed}"
        assert not train_keys & test_keys, f"seed {seed}"

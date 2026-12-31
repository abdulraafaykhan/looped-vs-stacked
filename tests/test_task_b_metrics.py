"""Tests for Task B evaluation and metric helpers: per-hop counts, steps to 90% and spikes."""

import random
import statistics

import pytest
import torch
from torch import Tensor, nn

from looped_vs_stacked.data.pointer import EVAL_HOPS, N_EDGES, N_NODES, PointerBatch
from looped_vs_stacked.eval import evaluate_pointer
from looped_vs_stacked.metrics import (
    CHANCE_TASK_B,
    count_loss_spikes,
    per_hop_summary,
    threshold_step,
)
from looped_vs_stacked.stats import wilson_interval


class FixedRuleModel(nn.Module):
    """Stub model whose answer at the last position is `(start + 5 * hops) % 64`."""

    def forward(self, inputs: tuple[Tensor, Tensor, Tensor, Tensor], n_loops: int) -> Tensor:
        """Return one-hot logits of shape `(B, 17, 64)` for the rule's answer."""
        _, _, start, hops = inputs
        logits = torch.zeros(start.shape[0], N_EDGES + 1, N_NODES)
        logits[torch.arange(start.shape[0]), -1, stub_answer(start, hops)] = 1.0
        return logits


def stub_answer(start: Tensor, hops: Tensor) -> Tensor:
    """The answer `FixedRuleModel` gives for each Example."""
    return (start + 5 * hops) % N_NODES


def random_batch(rng: random.Random, gen: torch.Generator) -> PointerBatch:
    """A batch with random hops from a random subset of 1..12 and partly correct targets.

    The graph fields are random and not valid paths; `evaluate_pointer` only reads the
    inputs and the target.
    """
    size = rng.randint(1, 300)
    hop_subset = torch.tensor(rng.sample(EVAL_HOPS, rng.randint(1, len(EVAL_HOPS))))
    hops = hop_subset[torch.randint(len(hop_subset), (size,), generator=gen)]
    start = torch.randint(N_NODES, (size,), generator=gen)
    right = torch.rand(size, generator=gen) < rng.random()
    other = torch.randint(N_NODES, (size,), generator=gen)
    return PointerBatch(
        edge_src=torch.randint(N_NODES, (size, N_EDGES), generator=gen),
        edge_dst=torch.randint(N_NODES, (size, N_EDGES), generator=gen),
        start=start,
        hops=hops,
        target=torch.where(right, stub_answer(start, hops), other),
        path=torch.zeros(size, N_EDGES + 1, dtype=torch.long),
        start_index=torch.zeros(size, dtype=torch.long),
    )


# Feature: m3-pointer-chasing, Property 9: Per-hop summaries match direct counting
def test_per_hop_summary_matches_direct_counting() -> None:
    """Validates: Requirements 8.1, 8.2."""
    rng = random.Random(9)
    gen = torch.Generator().manual_seed(9)
    model = FixedRuleModel()
    for i in range(100):
        data = random_batch(rng, gen)
        chunk = rng.randint(1, 64)
        counts = evaluate_pointer(model, data, n_loops=1, batch_size=chunk)
        hits = stub_answer(data.start, data.hops) == data.target
        present = sorted(set(data.hops.tolist()))
        assert sorted(counts) == present, f"iteration {i}, chunk {chunk}"
        for k in present:
            mask = data.hops == k
            expected = (int(hits[mask].sum()), int(mask.sum()))
            assert counts[k] == expected, f"iteration {i}, hop {k}, chunk {chunk}"
        summary = per_hop_summary(counts)
        for k, row in summary["per_hop"].items():
            correct, n = counts[k]
            assert row["accuracy"] == correct / n, f"iteration {i}, hop {k}"
            assert (row["wilson_low"], row["wilson_high"]) == wilson_interval(correct, n), (
                f"iteration {i}, hop {k}"
            )
        inside = [counts[k][0] / counts[k][1] for k in present if k <= 6]
        outside = [counts[k][0] / counts[k][1] for k in present if k > 6]
        expected_in = sum(inside) / len(inside) if inside else None
        expected_out = sum(outside) / len(outside) if outside else None
        assert summary["in_range_mean"] == pytest.approx(expected_in), f"iteration {i}"
        assert summary["out_of_range_mean"] == pytest.approx(expected_out), f"iteration {i}"
        assert summary["chance"] == CHANCE_TASK_B


def test_evaluate_pointer_restores_training_mode() -> None:
    """The model's train mode is the same before and after evaluation."""
    data = random_batch(random.Random(0), torch.Generator().manual_seed(0))
    model = FixedRuleModel()
    evaluate_pointer(model, data, n_loops=1)
    assert model.training


def test_per_hop_summary_hand_computed_wilson() -> None:
    """45 of 50 correct gives Wilson bounds 0.7864 and 0.9565 (z = 1.96, by hand)."""
    row = per_hop_summary({3: (45, 50)})["per_hop"][3]
    assert row["accuracy"] == 0.9
    assert row["wilson_low"] == pytest.approx(0.7864, abs=1e-4)
    assert row["wilson_high"] == pytest.approx(0.9565, abs=1e-4)


# Feature: m3-pointer-chasing, Property 10: Steps to 90% is the first crossing
def test_steps_to_90_is_first_crossing() -> None:
    """Validates: Requirements 8.3."""
    rng = random.Random(10)
    for i in range(200):
        n = rng.randint(0, 40)
        steps = sorted(rng.sample(range(1, 10_000), n))
        accuracies = [rng.choice([0.9, rng.random()]) for _ in range(n)]
        expected = next((s for s, a in zip(steps, accuracies, strict=True) if a >= 0.90), None)
        got = threshold_step(steps, accuracies, 0.90)
        assert got == expected, f"iteration {i}, steps {steps}, accuracies {accuracies}"


def reference_spikes(losses: list[float], window: int, factor: float) -> int:
    """Count spikes with an explicit loop and `statistics.median`."""
    spikes = 0
    previous = False
    for t in range(window, len(losses)):
        marked = losses[t] > factor * statistics.median(losses[t - window : t])
        if marked and not previous:
            spikes += 1
        previous = marked
    return spikes


# Feature: m3-pointer-chasing, Property 11: Loss spikes match a reference count
def test_loss_spikes_match_reference() -> None:
    """Validates: Requirements 8.4."""
    rng = random.Random(11)
    for i in range(100):
        n = rng.randint(1, 2000)
        losses = [rng.uniform(0.5, 1.5) for _ in range(n)]
        for _ in range(rng.randint(0, 8)):
            begin = rng.randrange(n)
            for t in range(begin, min(n, begin + rng.randint(1, 5))):
                losses[t] *= rng.uniform(2.0, 20.0)
        expected = reference_spikes(losses, 100, 3.0)
        got = count_loss_spikes(losses)
        assert got == expected, f"iteration {i}, length {n}"
        if n <= 100:
            assert got == 0, f"iteration {i}, length {n}"


def test_one_jump_in_flat_losses_is_one_spike() -> None:
    """A flat loss with one jump of 10 times the level gives one spike."""
    losses = [1.0] * 300
    losses[200] = 10.0
    assert count_loss_spikes(losses) == 1

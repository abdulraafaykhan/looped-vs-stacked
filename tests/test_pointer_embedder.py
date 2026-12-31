"""Tests for the Task B `PointerEmbedder` and Task B parameter counts (METHODS sections 7, 17)."""

import random

import torch

from looped_vs_stacked.data.pointer import EVAL_HOPS, N_EDGES, N_NODES, SEQ_LEN, sample_batch
from looped_vs_stacked.models import (
    MODEL_GRID,
    LoopedTransformer,
    ModelConfig,
    PointerEmbedder,
    count_parameters,
)

ITERATIONS = 100
WIDTHS = (16, 32, 64, 128)


# Feature: m3-pointer-chasing, Property 5: The Pointer_Embedder follows its formula
def test_pointer_embedder_follows_formula() -> None:
    """Rows 0..15 are `src[u] + dst[v]` and row 16 is `src[s] + hop[k − 1]`.

    Validates: Requirements 4.1, 4.2, 4.3.
    """
    rng = random.Random(5)
    for i in range(ITERATIONS):
        d = rng.choice(WIDTHS)
        batch_size = rng.randint(1, 32)
        seed = rng.randrange(2**31)
        generator = torch.Generator().manual_seed(seed)
        embedder = PointerEmbedder(d)
        with torch.no_grad():
            for table in (embedder.src, embedder.dst, embedder.hop):
                table.weight.copy_(torch.randn(table.weight.shape, generator=generator))
        edge_src = torch.randint(0, N_NODES, (batch_size, N_EDGES), generator=generator)
        edge_dst = torch.randint(0, N_NODES, (batch_size, N_EDGES), generator=generator)
        start = torch.randint(0, N_NODES, (batch_size,), generator=generator)
        hops = torch.randint(1, max(EVAL_HOPS) + 1, (batch_size,), generator=generator)
        case = f"iteration {i}, d={d}, batch={batch_size}, seed={seed}"

        with torch.no_grad():
            out = embedder((edge_src, edge_dst, start, hops))
            src, dst, hop = embedder.src.weight, embedder.dst.weight, embedder.hop.weight
            expected_edges = src[edge_src] + dst[edge_dst]
            expected_query = src[start] + hop[hops - 1]

        assert out.shape == (batch_size, SEQ_LEN, d), f"{case}, shape {tuple(out.shape)}"
        assert out.dtype.is_floating_point, f"{case}, dtype {out.dtype}"
        assert torch.allclose(out[:, :N_EDGES], expected_edges, atol=1e-6), f"{case}, edges"
        assert torch.allclose(out[:, N_EDGES], expected_query, atol=1e-6), f"{case}, query"


# Feature: m3-pointer-chasing, Property 6: Task B parameter counts follow the formula
def test_task_b_parameter_counts_follow_formula() -> None:
    """Block-only `k·(12·d² + 2·d)`, embedder `140·d`, total `140·d + block + d + 64·d`.

    Validates: Requirements 4.4, 5.1, 5.2.
    """
    rng = random.Random(6)
    names = sorted(MODEL_GRID)
    for i in range(ITERATIONS):
        name = rng.choice(names)
        n_layers, n_loops = MODEL_GRID[name]
        d = rng.choice(WIDTHS)
        injection = rng.random() < 0.5
        config = ModelConfig(
            n_layers, n_loops, n_classes=N_NODES, d_model=d, n_heads=4, input_injection=injection
        )
        model = LoopedTransformer(config, PointerEmbedder(d))
        counts = count_parameters(model)
        embedder_count = sum(p.numel() for p in model.embedder.parameters())
        block = n_layers * (12 * d * d + 2 * d)
        case = f"iteration {i}, model={name}, d={d}, injection={injection}"

        assert counts.block == block, f"{case}, block {counts.block} != {block}"
        assert embedder_count == 140 * d, f"{case}, embedder {embedder_count} != {140 * d}"
        expected_total = 140 * d + block + d + 64 * d
        assert counts.total == expected_total, f"{case}, total {counts.total} != {expected_total}"


def test_looped_transformer_accepts_pointer_batch() -> None:
    """A Task B model reads `PointerBatch.inputs()` and returns `(B, 17, 64)` logits."""
    generator = torch.Generator().manual_seed(0)
    batch = sample_batch(torch.tensor(list(EVAL_HOPS)), generator)
    torch.manual_seed(0)
    model = LoopedTransformer(ModelConfig(1, 6, n_classes=N_NODES, d_model=32), PointerEmbedder(32))

    logits = model(batch.inputs())

    assert logits.shape == (len(EVAL_HOPS), SEQ_LEN, N_NODES)

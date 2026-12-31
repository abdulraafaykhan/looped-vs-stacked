"""Forward FLOPs per example: an analytic formula and a PyTorch count as a cross-check.

`formula_flops` is the headline compute number for iso-FLOP comparisons, because it does
not depend on how a profiler counts. `counted_flops` runs the model once under
`torch.utils.flop_counter.FlopCounterMode` so that a mistake in the formula shows up in
the tests. `scripts/bench_speed.py` records both values for every benchmarked model. See
docs/METHODS.md sections 8 and 9.
"""

import torch
from torch.utils.flop_counter import FlopCounterMode

from looped_vs_stacked.models import LoopedTransformer, ModelConfig, TokenEmbedder


def formula_flops(config: ModelConfig, seq_len: int) -> int:
    """Return analytic forward FLOPs per example: `k·L·(24·T·d² + 4·T²·d) + 2·T·d·V`.

    Each of the `k·L` Layer applications costs `8·T·d²` for the four attention
    projections, `16·T·d²` for the MLP and `4·T²·d` for the two attention products
    `Q·Kᵀ` and `weights·V` (the Attention_Score_Term). The Output_Head adds `2·T·d·V` once,
    after the final loop; readouts after earlier loops are not counted.

    Conventions:

    - the Output_Head is applied at all T positions;
    - the full T by T attention score matrix is counted, whether or not attention is
      causal;
    - each multiply-add counts as 2 FLOPs;
    - embedding lookups count 0 FLOPs.

    RMSNorm, GELU, softmax, RoPE, residual additions and input-injection additions are
    left out. The value does not depend on `n_heads`, `causal`, `input_injection` or the
    batch size. Random-loop models use this same function with the configured `n_loops`,
    because the mean of the Loop_Range (Expected_Loops) equals the configured loop count.
    See docs/METHODS.md sections 8 and 9.

    Args:
        config: Model settings; reads `n_layers` (k), `n_loops` (L), `d_model` (d) and
            `n_classes` (V).
        seq_len: Sequence length T.

    Returns:
        Forward FLOPs for one example as a Python int.
    """
    k, loops, d, n_classes = config.n_layers, config.n_loops, config.d_model, config.n_classes
    layer = 24 * seq_len * d**2 + 4 * seq_len**2 * d
    head = 2 * seq_len * d * n_classes
    return k * loops * layer + head


def counted_flops(config: ModelConfig, seq_len: int, batch_size: int, vocab_size: int) -> int:
    """Count forward FLOPs per example with `FlopCounterMode` on one forward pass.

    Builds the model with `TokenEmbedder(d_model, vocab_size)` on CPU, draws token ids of
    shape `(batch_size, seq_len)` from a generator seeded 0, and runs one forward pass with
    the configured `n_loops` and only the final readout, under `torch.no_grad()`. Every
    counted operation scales linearly with the batch size, so the total divided by
    `batch_size` is exact. Embedding lookups are not counted, so `vocab_size` changes the
    model's parameters but not this value. Building the model consumes the global RNG;
    seed before the call if a fixed global state is needed. See docs/METHODS.md section 9.

    Args:
        config: Model settings.
        seq_len: Sequence length T.
        batch_size: Number of examples B in the counted forward pass, 1 to 128.
        vocab_size: Number of token ids in the stand-in embedder.

    Returns:
        Counted forward FLOPs for one example as a Python int.
    """
    model = LoopedTransformer(config, TokenEmbedder(config.d_model, vocab_size))
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len), generator=generator)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        model(tokens)
    return counter.get_total_flops() // batch_size

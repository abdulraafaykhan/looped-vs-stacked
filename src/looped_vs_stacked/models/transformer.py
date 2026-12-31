"""The `(k⊗L)` model: one k-layer block applied L times, and its parameter counts.

`LoopedTransformer` covers both model types of the study. With `n_loops = 1` it is the
plain stacked model `(k⊗1)`; with `n_loops > 1` it reuses the same block weights in every
loop. `count_parameters` reports the block-only count, which is the headline parameter
number, and the total count. The tests, the FLOP code in `flops.py` and
`scripts/bench_speed.py` build models from here, and the M2 to M6 training and evaluation
code will too. See docs/METHODS.md sections 5, 6 and 7.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from looped_vs_stacked.models.config import ModelConfig, validate_config
from looped_vs_stacked.models.layers import Block, RMSNorm


class LoopedTransformer(nn.Module):
    """A k-layer Block applied L times with shared weights, then a readout.

    With `e = embedder(x)`, the state after loop t is:

    - input injection on: `h_0 = 0` and `h_t = Block(h_{t-1} + e)`;
    - input injection off: `h_0 = e` and `h_t = Block(h_{t-1})`.

    The logits after loop t are `head(final_norm(h_t))`, one Final_Norm and one untied
    Output_Head shared by every loop. With L = 1 both settings compute `Block(e)`, so the
    model is the stacked model `(k⊗1)`. Every linear weight and embedding table starts
    from N(0, 0.02²) and every RMSNorm weight from ones. See docs/METHODS.md sections 5
    and 6.

    Args:
        config: The model settings; checked with `validate_config` before any module is
            built.
        embedder: Module that maps the forward input to a tensor of shape `(batch, T, d)`.

    Raises:
        TypeError: If a count setting in `config` is a bool or not an int.
        ValueError: If a count setting is below 1, `d_model` is not divisible by
            `n_heads`, or the head dimension is odd.
    """

    def __init__(self, config: ModelConfig, embedder: nn.Module) -> None:
        validate_config(config)
        super().__init__()
        self.config = config
        self.embedder = embedder
        self.block = Block(config.n_layers, config.d_model, config.n_heads, config.causal)
        self.final_norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.n_classes, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Draw every linear weight and embedding table from N(0, 0.02²).

        No depth or loop-count scaling is applied, so every grid model starts from the
        same distribution. RMSNorm weights keep their value of ones. See docs/METHODS.md
        section 6.
        """
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _check_loops(self, n_loops: int | None) -> int:
        """Return the loop count for one call, or raise before any computation runs."""
        if n_loops is None:
            return self.config.n_loops
        # bool is a subclass of int in Python, so True would otherwise pass as 1.
        if isinstance(n_loops, bool) or not isinstance(n_loops, int):
            raise TypeError(f"n_loops must be an int or None, got {n_loops!r}")
        if n_loops < 1:
            raise ValueError(f"n_loops must be at least 1, got {n_loops}")
        return n_loops

    def readout(self, state: Tensor) -> Tensor:
        """Turn a state into logits: `head(final_norm(state))`.

        The same Final_Norm and Output_Head serve every loop. See docs/METHODS.md
        section 5.

        Args:
            state: Block output `h_t` of shape `(batch, T, d)`.

        Returns:
            Logits of shape `(batch, T, V)`.
        """
        return self.head(self.final_norm(state))

    def forward(
        self,
        x: Tensor | tuple[Tensor, ...],
        n_loops: int | None = None,
        return_all_loops: bool = False,
    ) -> Tensor | tuple[list[Tensor], list[Tensor]]:
        """Embed the input once, apply the Block m times and read out logits.

        m is `n_loops` when given, otherwise `config.n_loops`. There is no upper limit on
        m, so a model can run more loops at test time than it was trained with. See
        docs/METHODS.md section 5.

        Args:
            x: Input passed unchanged to the embedder; for `TokenEmbedder`, integer ids of
                shape `(batch, T)`.
            n_loops: Loop count m for this call, or None for the configured value.
            return_all_loops: If true, read out logits after every loop.

        Returns:
            If `return_all_loops` is false, the logits after loop m, shape
            `(batch, T, V)`. If true, a pair of lists of length m: the logits after each
            loop, each `(batch, T, V)`, and the states `h_1 .. h_m` before Final_Norm,
            each `(batch, T, d)`. Index t-1 holds loop t.

        Raises:
            TypeError: If `n_loops` is not None and not an int (a bool counts as not an
                int).
            ValueError: If `n_loops` is an int below 1.
        """
        loops = self._check_loops(n_loops)
        embedding = self.embedder(x)
        state = torch.zeros_like(embedding) if self.config.input_injection else embedding
        readouts: list[Tensor] = []
        states: list[Tensor] = []
        for _ in range(loops):
            # Input injection re-adds the embedding so every loop sees the original input,
            # not only what earlier loops kept in the state.
            block_input = state + embedding if self.config.input_injection else state
            state = self.block(block_input)
            if return_all_loops:
                states.append(state)
                readouts.append(self.readout(state))
        if return_all_loops:
            return readouts, states
        return self.readout(state)


@dataclass(frozen=True)
class ParameterCounts:
    """Block-only and total parameter counts of one model.

    The block-only count is the headline number: with the stand-in embedder the total
    also holds the embedding table, which changes when the task embedder arrives in M3.
    See docs/METHODS.md section 7.

    Attributes:
        block: Scalar parameters in the Block, `k·(12·d² + 2·d)`.
        total: Scalar trainable parameters in the whole model, each tensor counted once.
            With `TokenEmbedder` this is `vocab_size·d + k·(12·d² + 2·d) + d + d·V`.
    """

    block: int
    total: int


def count_parameters(model: LoopedTransformer) -> ParameterCounts:
    """Count the parameters of the Block and of the whole model.

    `nn.Module.parameters()` yields each tensor once however many loops reuse it, and
    RoPE angle buffers are not parameters, so neither count depends on the loop count.
    The embedder is in the total and not in the block-only count. See docs/METHODS.md
    section 7.

    Args:
        model: The model to count.

    Returns:
        The block-only and total counts.
    """
    block = sum(p.numel() for p in model.block.parameters())
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParameterCounts(block=block, total=total)

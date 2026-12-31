"""Input embedders that turn a task input into the starting tensor of the model.

The model in `models/transformer.py` takes its embedder as a constructor argument, so each
task can bring its own. `TokenEmbedder` is the stand-in used in M1: the model tests, the
FLOP counter in `flops.py` and `scripts/bench_speed.py` build models with it. Task A uses
`TokenEmbedder` with `vocab_size = p + 1 = 114`. Task B uses `PointerEmbedder`, which
reads the tuple from `data.pointer.PointerBatch.inputs()`. See docs/METHODS.md sections 5
and 17.
"""

import torch
from torch import Tensor, nn


class TokenEmbedder(nn.Module):
    """Map integer token ids to learned vectors with one lookup table.

    Each id selects one row of a `vocab_size × d` table, so the embedder holds
    `vocab_size·d` parameters. M1 uses `vocab_size = 64` for the Task B shape and
    `vocab_size = 114` for the Task A shape (113 residues plus the `=` token). See
    docs/METHODS.md section 5.

    Args:
        d_model: d, the width of each embedding vector.
        vocab_size: Number of token ids; valid ids are `0 .. vocab_size-1`.
    """

    def __init__(self, d_model: int, vocab_size: int) -> None:
        super().__init__()
        self.table = nn.Embedding(vocab_size, d_model)

    def forward(self, tokens: Tensor) -> Tensor:
        """Look up the vector of every token id.

        Args:
            tokens: Integer ids of shape `(batch, T)`, each in `0 .. vocab_size-1`.

        Returns:
            Float tensor of shape `(batch, T, d)`.
        """
        return self.table(tokens)


class PointerEmbedder(nn.Module):
    """Embed one pointer chasing Example as 16 edge positions and one query position.

    An edge `(u, v)` at positions 0 to 15 becomes `E_src[u] + E_dst[v]`, and the query
    `(s, k)` at position 16 becomes `E_src[s] + E_hop[k − 1]`. The query reuses `E_src`
    for s, so "node s as a source" has one vector in both edge and query positions. With
    the defaults the embedder holds `(64 + 64 + 12)·d = 140·d` parameters. See
    docs/METHODS.md section 17.

    Args:
        d_model: d, the width of each embedding vector.
        n_nodes: Number of node ids, the rows of `E_src` and `E_dst`.
        max_hops: Largest hop count k that can be embedded, the rows of `E_hop`.
    """

    def __init__(self, d_model: int, n_nodes: int = 64, max_hops: int = 12) -> None:
        super().__init__()
        self.src = nn.Embedding(n_nodes, d_model)
        self.dst = nn.Embedding(n_nodes, d_model)
        self.hop = nn.Embedding(max_hops, d_model)

    def forward(self, inputs: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
        """Build the 17 input vectors of each Example.

        Args:
            inputs: `(edge_src, edge_dst, start, hops)` as returned by
                `PointerBatch.inputs()`: two `(batch, 16)` and two `(batch,)` long
                tensors, with hops in `1 .. max_hops`.

        Returns:
            Float tensor of shape `(batch, 17, d)`; position 16 is the query.
        """
        edge_src, edge_dst, start, hops = inputs
        edges = self.src(edge_src) + self.dst(edge_dst)
        # Row k − 1 holds hop count k, so no row is spent on the unused hop count 0.
        query = self.src(start) + self.hop(hops - 1)
        return torch.cat([edges, query.unsqueeze(1)], dim=1)

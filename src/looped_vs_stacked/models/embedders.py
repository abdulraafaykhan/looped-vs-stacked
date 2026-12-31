"""Input embedders that turn a task input into the starting tensor of the model.

The model in `models/transformer.py` takes its embedder as a constructor argument, so each
task can bring its own. `TokenEmbedder` is the stand-in used in M1: the model tests, the
FLOP counter in `flops.py` and `scripts/bench_speed.py` build models with it. Task A uses
`TokenEmbedder` with `vocab_size = p + 1 = 114`; the Task B embedder arrives in M3. See
docs/METHODS.md section 5.
"""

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

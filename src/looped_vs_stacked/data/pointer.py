"""Task B data: k-hop pointer chasing over a random path of node ids.

Each Example is a random path `v_0 -> v_1 -> ... -> v_16` of 17 distinct ids from
`0..63`. Its 16 edges are shown in a shuffled order, one edge per position (positions 0
to 15), and position 16 holds the query `(v_j, k)`. The answer is `v_{j+k}`. The
training loop in `train.py` draws training batches from a caller-owned generator, and
the fixed validation and test sets come from `make_eval_set`. See docs/METHODS.md
section 17.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

N_NODES = 64
N_EDGES = 16
SEQ_LEN = N_EDGES + 1
MAX_HOPS = N_EDGES
TRAIN_HOPS = (1, 2, 3, 4, 5, 6)
EVAL_HOPS = tuple(range(1, 13))
VAL_SEED = 1_000_001
TEST_SEED = 2_000_002


@dataclass(frozen=True)
class PointerBatch:
    """A batch of pointer chasing Examples. B is the batch size.

    Attributes:
        edge_src: `(B, 16)` long, source u of each shuffled edge.
        edge_dst: `(B, 16)` long, destination v of each shuffled edge.
        start: `(B,)` long, start node `s = v_j`.
        hops: `(B,)` long, hop count k.
        target: `(B,)` long, answer `v_{j+k}`.
        path: `(B, 17)` long, the path `v_0 .. v_16` in path order.
        start_index: `(B,)` long, the index j of the start node on the path.
    """

    edge_src: Tensor
    edge_dst: Tensor
    start: Tensor
    hops: Tensor
    target: Tensor
    path: Tensor
    start_index: Tensor

    def inputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return `(edge_src, edge_dst, start, hops)`, the tuple the Task B embedder reads.

        `path`, `start_index` and `target` are left out so that the model never sees them.
        """
        return self.edge_src, self.edge_dst, self.start, self.hops

    def __len__(self) -> int:
        """Return the number of Examples B."""
        return self.hops.shape[0]

    def select(self, index: Tensor) -> "PointerBatch":
        """Return the Examples at `index`, a `(n,)` long tensor of row numbers."""
        return PointerBatch(
            edge_src=self.edge_src[index],
            edge_dst=self.edge_dst[index],
            start=self.start[index],
            hops=self.hops[index],
            target=self.target[index],
            path=self.path[index],
            start_index=self.start_index[index],
        )


def _check_hop_set(hop_set: tuple[int, ...]) -> None:
    if len(hop_set) == 0:
        raise ValueError(f"hop_set must not be empty, got {hop_set!r}")


def sample_batch(hops: Tensor, generator: torch.Generator) -> PointerBatch:
    """Sample one Example per entry of `hops`, drawing only from `generator`.

    Args:
        hops: `(B,)` long, the hop count k of each Example, each in `1..16`.
        generator: caller-owned generator; the global PyTorch generator is not used.

    Returns:
        A `PointerBatch` of size B.

    The draw order is fixed so that a seed always gives the same batch (METHODS
    section 17): the path as the first 17 ids of a random permutation of `0..63`, then
    the edge order as a random permutation of `0..15`, then j uniform on `0..16-k` as
    `floor(u * (17 - k))` with u uniform on [0, 1).

    Raises:
        ValueError: if B < 1 or any hop count is outside `1..16`.
    """
    batch_size = hops.shape[0]
    if batch_size < 1:
        raise ValueError(f"batch size must be at least 1, got {batch_size}")
    low, high = int(hops.min()), int(hops.max())
    if low < 1:
        raise ValueError(f"hop count must be at least 1, got {low}")
    if high > MAX_HOPS:
        raise ValueError(f"hop count must be at most {MAX_HOPS}, got {high}")
    hops = hops.long()

    path = torch.rand(batch_size, N_NODES, generator=generator).argsort(dim=1)[:, :SEQ_LEN]
    # Shuffling the edges removes any link between position and path order, so the
    # model has to find each next node by content.
    order = torch.rand(batch_size, N_EDGES, generator=generator).argsort(dim=1)
    edge_src = path[:, :N_EDGES].gather(1, order)
    edge_dst = path[:, 1:].gather(1, order)
    uniform = torch.rand(batch_size, generator=generator)
    start_index = (uniform * (SEQ_LEN - hops)).floor().long()
    start = path.gather(1, start_index.unsqueeze(1)).squeeze(1)
    target = path.gather(1, (start_index + hops).unsqueeze(1)).squeeze(1)
    return PointerBatch(
        edge_src=edge_src,
        edge_dst=edge_dst,
        start=start,
        hops=hops,
        target=target,
        path=path,
        start_index=start_index,
    )


def sample_train_batch(
    batch_size: int,
    generator: torch.Generator,
    hop_set: tuple[int, ...] = TRAIN_HOPS,
) -> PointerBatch:
    """Sample a training batch with each hop count drawn uniformly from `hop_set`.

    Args:
        batch_size: number of Examples B, at least 1.
        generator: caller-owned generator; the hop counts are drawn first, then
            `sample_batch` draws the rest from the same generator.
        hop_set: hop counts to draw from, each in `1..16`.

    Returns:
        A `PointerBatch` of size B. See METHODS section 17.

    Raises:
        ValueError: if `hop_set` is empty, B < 1, or a hop count is outside `1..16`.
    """
    _check_hop_set(hop_set)
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    choice = torch.randint(len(hop_set), (batch_size,), generator=generator)
    hops = torch.tensor(hop_set, dtype=torch.long)[choice]
    return sample_batch(hops, generator)


def make_eval_set(
    seed: int,
    per_hop: int = 5000,
    hop_set: tuple[int, ...] = EVAL_HOPS,
) -> PointerBatch:
    """Build a fixed evaluation set with `per_hop` Examples of each hop count.

    Args:
        seed: seed of the one generator used for the whole set (`VAL_SEED` for the
            Val_Set, `TEST_SEED` for the Test_Set).
        per_hop: Examples per hop count, at least 1.
        hop_set: hop counts in the order their blocks appear, each in `1..16`.

    Returns:
        A `PointerBatch` of size `len(hop_set) * per_hop`, sorted by hop in `hop_set`
        order, with block i holding the Examples of `hop_set[i]`. See METHODS section 17.

    Raises:
        ValueError: if `hop_set` is empty, `per_hop` < 1, or a hop count is outside
            `1..16`.
    """
    _check_hop_set(hop_set)
    if per_hop < 1:
        raise ValueError(f"per_hop must be at least 1, got {per_hop}")
    generator = torch.Generator().manual_seed(seed)
    blocks = [sample_batch(torch.full((per_hop,), k, dtype=torch.long), generator) for k in hop_set]
    return PointerBatch(
        edge_src=torch.cat([b.edge_src for b in blocks]),
        edge_dst=torch.cat([b.edge_dst for b in blocks]),
        start=torch.cat([b.start for b in blocks]),
        hops=torch.cat([b.hops for b in blocks]),
        target=torch.cat([b.target for b in blocks]),
        path=torch.cat([b.path for b in blocks]),
        start_index=torch.cat([b.start_index for b in blocks]),
    )


def val_fast(
    val_set: PointerBatch,
    per_hop: int = 1000,
    hop_set: tuple[int, ...] = TRAIN_HOPS,
) -> PointerBatch:
    """Return the first `per_hop` Examples of each hop count in `hop_set`.

    Periodic validation during training uses this slice of the Val_Set because a full
    Val_Set pass costs ten times more forward passes (METHODS section 17).

    Args:
        val_set: a set from `make_eval_set`.
        per_hop: Examples kept per hop count, at least 1.
        hop_set: hop counts kept, in output order.

    Returns:
        A `PointerBatch` of up to `len(hop_set) * per_hop` Examples, sorted by hop.

    Raises:
        ValueError: if `hop_set` is empty or `per_hop` < 1.
    """
    _check_hop_set(hop_set)
    if per_hop < 1:
        raise ValueError(f"per_hop must be at least 1, got {per_hop}")
    rows = [torch.nonzero(val_set.hops == k).squeeze(1)[:per_hop] for k in hop_set]
    return val_set.select(torch.cat(rows))

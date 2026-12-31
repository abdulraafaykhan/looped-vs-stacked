"""Loss and accuracy of a model at the answer position of Task A and Task B.

Task A reads the prediction at the last position, where the `=` token sits. `answer_loss`
is the training loss used by `train.py`, and `evaluate` measures the correct count and the
mean loss on a whole token set at every evaluation point. See docs/METHODS.md section 14.

Task B reads the prediction at the query position 16, also the last position.
`evaluate_pointer` counts correct answers per hop count on a fixed evaluation set. See
docs/METHODS.md section 18.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor

from looped_vs_stacked.data.pointer import PointerBatch
from looped_vs_stacked.models import LoopedTransformer


def answer_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Mean cross-entropy of the logits at the answer position (the last position).

    Positions before the answer hold the inputs `a` and `b`, which have no target, so they
    do not enter the loss. See docs/METHODS.md section 14.

    Args:
        logits: Model output of shape `(batch, T, V)`.
        labels: Int64 class ids of shape `(batch,)`.

    Returns:
        A scalar tensor: `cross_entropy(logits[:, -1, :], labels)`.
    """
    return F.cross_entropy(logits[:, -1, :], labels)


@dataclass(frozen=True)
class EvalResult:
    """Correct count, example count and mean answer loss on one token set.

    See docs/METHODS.md section 14.

    Attributes:
        correct: Rows whose arg-max logit at the answer position equals the label.
        total: Number of rows evaluated.
        loss: Mean cross-entropy at the answer position.
    """

    correct: int
    total: int
    loss: float

    @property
    def accuracy(self) -> float:
        """Exact-match accuracy `correct / total`."""
        return self.correct / self.total


def evaluate(model: LoopedTransformer, tokens: Tensor, labels: Tensor) -> EvalResult:
    """Run one forward pass on all rows and score the prediction at the answer position.

    The model runs in eval mode under `torch.no_grad()`, and its previous train or eval
    mode is restored before returning. See docs/METHODS.md section 14.

    Args:
        model: The model to evaluate.
        tokens: Int64 token ids of shape `(n, T)`.
        labels: Int64 class ids of shape `(n,)`.

    Returns:
        The correct count, `n` and the mean answer loss.
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(tokens)
        correct = int((logits[:, -1, :].argmax(dim=-1) == labels).sum().item())
        loss = answer_loss(logits, labels).item()
    model.train(was_training)
    return EvalResult(correct=correct, total=labels.shape[0], loss=loss)


def evaluate_pointer(
    model: LoopedTransformer, data: PointerBatch, n_loops: int, batch_size: int = 1000
) -> dict[int, tuple[int, int]]:
    """Count correct answers per hop count on a pointer chasing set.

    The prediction is the arg-max of the logits at position 16, the query position. The
    set is processed in chunks of `batch_size` Examples so that a 60,000-Example set does
    not need one large forward pass. The model runs in eval mode under `torch.no_grad()`,
    and its previous mode is restored before returning. See docs/METHODS.md section 18.

    Args:
        model: The model to evaluate.
        data: The Examples, B of them; `data.inputs()` has `(B, 16)` and `(B,)` tensors.
        n_loops: Loop count used for every forward pass.
        batch_size: Number of Examples per forward pass.

    Returns:
        `{k: (correct, n)}` for every hop count k present in `data.hops`.
    """
    was_training = model.training
    model.eval()
    hits = torch.zeros(len(data), dtype=torch.bool)
    with torch.no_grad():
        for begin in range(0, len(data), batch_size):
            chunk = data.select(torch.arange(begin, min(begin + batch_size, len(data))))
            logits = model(chunk.inputs(), n_loops=n_loops)
            hits[begin : begin + len(chunk)] = logits[:, -1, :].argmax(dim=-1) == chunk.target
    model.train(was_training)
    counts: dict[int, tuple[int, int]] = {}
    for k in torch.unique(data.hops).tolist():
        mask = data.hops == k
        counts[int(k)] = (int(hits[mask].sum().item()), int(mask.sum().item()))
    return counts

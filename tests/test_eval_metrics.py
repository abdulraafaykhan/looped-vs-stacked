"""Tests for the Task A evaluator and the grokking step metrics (M2 Requirement 4)."""

import random
from collections.abc import Callable

import torch
import torch.nn.functional as F

from looped_vs_stacked.eval import evaluate
from looped_vs_stacked.metrics import GROK_THRESHOLD, grokking_steps, threshold_step
from looped_vs_stacked.models import MODEL_GRID, LoopedTransformer


# Feature: m2-modular-addition, Property 5: The Evaluator counts arg-max matches at the answer position  # noqa: E501
def test_evaluate_matches_direct_computation(make_model: Callable[..., LoopedTransformer]) -> None:
    """Requirement 4.1: correct count, total and loss match a direct computation.

    100 seeded models at d = 16 from `1x1`, `1x6` and `2x1` with random tokens and labels.
    """
    rng = random.Random(4100)
    for case in range(100):
        name = rng.choice(["1x1", "1x6", "2x1"])
        n_layers, n_loops = MODEL_GRID[name]
        n_classes = rng.randint(2, 20)
        n = rng.randint(1, 50)
        model = make_model(
            seed=case,
            vocab_size=n_classes + 1,
            n_layers=n_layers,
            n_loops=n_loops,
            n_classes=n_classes,
            d_model=16,
            n_heads=2,
        )
        generator = torch.Generator().manual_seed(case)
        tokens = torch.randint(0, n_classes + 1, (n, 3), generator=generator)
        labels = torch.randint(0, n_classes, (n,), generator=generator)
        result = evaluate(model, tokens, labels)
        with torch.no_grad():
            answer = model(tokens)[:, -1]
        expected_correct = int((answer.argmax(-1) == labels).sum())
        expected_loss = F.cross_entropy(answer, labels).item()
        info = f"case {case}: model={name} V={n_classes} n={n}"
        assert result.correct == expected_correct, info
        assert result.total == n, info
        assert abs(result.loss - expected_loss) <= 1e-6, info


def _scan(steps: list[int], accuracies: list[float]) -> int | None:
    for index in range(len(steps)):
        if accuracies[index] >= 0.99:
            return steps[index]
    return None


# Feature: m2-modular-addition, Property 6: Threshold steps and grokking delay follow their definitions  # noqa: E501
def test_threshold_steps_follow_definitions() -> None:
    """Requirements 4.3, 4.4, 4.5: threshold steps, delay and `grokked` match a plain scan.

    200 seeded histories with values below, at exactly and above 0.99, including histories
    that never reach 0.99.
    """
    assert GROK_THRESHOLD == 0.99
    rng = random.Random(4300)
    for case in range(200):
        length = rng.randint(1, 30)
        steps = [0]
        for _ in range(length - 1):
            steps.append(steps[-1] + rng.randint(1, 200))
        # A ceiling of 0.98 gives a history that never reaches the threshold.
        ceiling = rng.choice([0.98, 1.0])
        values = [v for v in (0.0, 0.5, 0.98, 0.99, 0.995, 1.0) if v <= ceiling]
        train_acc = [rng.choice(values) for _ in range(length)]
        test_acc = [rng.choice(values) for _ in range(length)]
        info = f"case {case}: steps={steps} train={train_acc} test={test_acc}"
        train_step = _scan(steps, train_acc)
        test_step = _scan(steps, test_acc)
        assert threshold_step(steps, train_acc) == train_step, info
        result = grokking_steps(steps, train_acc, test_acc)
        assert result.train_step == train_step, info
        assert result.test_step == test_step, info
        assert result.grokked == (test_step is not None), info
        if train_step is not None and test_step is not None:
            assert result.delay == test_step - train_step, info
        else:
            assert result.delay is None, info


def test_exactly_at_threshold_counts() -> None:
    """Requirement 4.3: an accuracy of exactly 0.99 reaches the threshold."""
    assert threshold_step([0, 10, 20], [0.5, 0.99, 1.0]) == 10
    assert threshold_step([0, 10], [0.5, 0.9899]) is None


def test_evaluate_restores_mode(make_model: Callable[..., LoopedTransformer]) -> None:
    """Requirement 4.2: the previous mode is restored and outputs carry no gradient."""
    model = make_model(d_model=16, n_heads=2, n_classes=5, vocab_size=6)
    tokens = torch.randint(0, 6, (4, 3))
    labels = torch.randint(0, 5, (4,))
    model.train()
    result = evaluate(model, tokens, labels)
    assert model.training
    assert isinstance(result.loss, float)
    assert isinstance(result.correct, int)
    assert all(parameter.grad is None for parameter in model.parameters())
    model.eval()
    evaluate(model, tokens, labels)
    assert not model.training

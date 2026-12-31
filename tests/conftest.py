"""Shared pytest fixtures for the model tests."""

from collections.abc import Callable

import pytest

from looped_vs_stacked.models import LoopedTransformer, ModelConfig, TokenEmbedder
from looped_vs_stacked.seeding import seed_everything


@pytest.fixture
def make_model() -> Callable[..., LoopedTransformer]:
    """Return a builder for seeded models with the stand-in embedder.

    The builder takes `seed` (default 0), `vocab_size` (default 64) and keyword overrides
    of `ModelConfig`. Unset required settings default to `n_layers = 1`, `n_loops = 1`
    and `n_classes = 64`. Seeding right before the build makes every initialization
    repeatable (Requirement 20, criterion 6).
    """

    def build(seed: int = 0, vocab_size: int = 64, **overrides: object) -> LoopedTransformer:
        config = ModelConfig(**{"n_layers": 1, "n_loops": 1, "n_classes": 64, **overrides})
        seed_everything(seed)
        return LoopedTransformer(config, TokenEmbedder(config.d_model, vocab_size))

    return build

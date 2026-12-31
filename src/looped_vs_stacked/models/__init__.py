"""Public names of the model code, so callers import from `looped_vs_stacked.models`.

This module re-exports the model settings and grid from `models/config.py`, the layer
building blocks from `models/layers.py`, the embedders from `models/embedders.py`
and the model and parameter counts from `models/transformer.py`. The tests, the FLOP code
in `flops.py` and the scripts under `scripts/` import these names from here.
"""

from looped_vs_stacked.models.config import MODEL_GRID, ModelConfig, validate_config
from looped_vs_stacked.models.embedders import PointerEmbedder, TokenEmbedder
from looped_vs_stacked.models.layers import (
    MLP,
    Attention,
    Block,
    Layer,
    RMSNorm,
    apply_rope,
    rope_frequencies,
)
from looped_vs_stacked.models.transformer import (
    LoopedTransformer,
    ParameterCounts,
    count_parameters,
)

__all__ = [
    "MLP",
    "MODEL_GRID",
    "Attention",
    "Block",
    "Layer",
    "LoopedTransformer",
    "ModelConfig",
    "ParameterCounts",
    "PointerEmbedder",
    "RMSNorm",
    "TokenEmbedder",
    "apply_rope",
    "count_parameters",
    "rope_frequencies",
    "validate_config",
]

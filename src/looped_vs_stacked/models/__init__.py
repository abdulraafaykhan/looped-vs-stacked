"""Public names of the model code, so callers import from `looped_vs_stacked.models`.

This module re-exports the model settings and grid from `models/config.py`. The tests, the
FLOP code in `flops.py` and the scripts under `scripts/` import these names from here.
"""

from looped_vs_stacked.models.config import MODEL_GRID, ModelConfig, validate_config

__all__ = ["MODEL_GRID", "ModelConfig", "validate_config"]

"""Model settings, the seven-model grid and the checks on settings.

`ModelConfig` names the seven settings that define one `(k⊗L)` model, `MODEL_GRID` lists
the seven models at effective depth 6, and `validate_config` rejects settings the model
cannot be built with. `models/transformer.py` calls `validate_config` before building any
layer, and the FLOP code, the speed benchmark and the grid time estimator read the grid
from here so the model list is written once. See docs/METHODS.md section 2.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Settings that define one `(k⊗L)` model: a k-layer block applied L times.

    A config with `n_loops = 1` describes the plain stacked model `(k⊗1)`. The dataclass
    is frozen, so a forward pass that runs a different number of loops cannot change the
    configured value. The settings are checked by `validate_config`, not here, so tests
    can build invalid configs and pass them to the model. See docs/METHODS.md section 2.

    Attributes:
        n_layers: k, the number of separate layers in the block.
        n_loops: L, the number of times the block is applied when no loop count is given.
        n_classes: V, the width of the output head.
        d_model: d, the model width.
        n_heads: h, the number of attention heads; each head has `d_model / n_heads`
            components.
        input_injection: Whether the embedding is added to the state before every loop.
        causal: Whether each position attends only to itself and earlier positions.
    """

    n_layers: int
    n_loops: int
    n_classes: int
    d_model: int = 128
    n_heads: int = 4
    input_injection: bool = True
    causal: bool = True


MODEL_GRID: dict[str, tuple[int, int]] = {
    "6x1": (6, 1),
    "1x6": (1, 6),
    "2x3": (2, 3),
    "3x2": (3, 2),
    "1x1": (1, 1),
    "2x1": (2, 1),
    "3x1": (3, 1),
}
"""Model name `<k>x<L>` mapped to `(n_layers, n_loops)`.

The first four models have effective depth k·L = 6. `1x1`, `2x1` and `3x1` are the
iso-param baselines: they hold the same layers as `1x6`, `2x3` and `3x2` but apply them
once. See docs/METHODS.md section 2.
"""

_COUNT_SETTINGS = ("n_layers", "n_loops", "n_classes", "d_model", "n_heads")


def validate_config(config: ModelConfig) -> None:
    """Check that a model can be built from `config`, and raise on the first problem.

    The checks run in this order: each count setting is an int and not a bool; each count
    setting is at least 1; `d_model` is divisible by `n_heads`; the head dimension
    `d_model / n_heads` is even, because RoPE rotates head components in pairs. See
    docs/METHODS.md section 2.

    Args:
        config: The settings to check.

    Raises:
        TypeError: If `n_layers`, `n_loops`, `n_classes`, `d_model` or `n_heads` is a bool
            or not an int. The message names the setting and its value.
        ValueError: If one of those settings is below 1, if `d_model` is not divisible by
            `n_heads`, or if the head dimension is odd. The message names the settings and
            values involved.
    """
    for name in _COUNT_SETTINGS:
        value = getattr(config, name)
        # bool is a subclass of int in Python, so True would otherwise pass as 1.
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an int, got {value!r}")
    for name in _COUNT_SETTINGS:
        value = getattr(config, name)
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    if config.d_model % config.n_heads != 0:
        raise ValueError(
            f"d_model ({config.d_model}) must be divisible by n_heads ({config.n_heads})"
        )
    head_dim = config.d_model // config.n_heads
    if head_dim % 2 == 1:
        raise ValueError(f"RoPE needs an even head dimension, got d_model / n_heads = {head_dim}")

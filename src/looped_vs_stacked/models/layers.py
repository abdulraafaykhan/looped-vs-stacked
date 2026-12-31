"""Building blocks of one transformer layer: RMSNorm, RoPE, attention, MLP, Layer, Block.

A Layer is pre-norm: attention and the MLP each read a normalized copy of the state and
add their output back to it. A Block is k Layers with separate weights applied in order.
`models/transformer.py` builds one Block and applies it once per loop, so a stacked model
`(k⊗1)` and a looped model `(k⊗L)` use the same code here. The tests in
`tests/test_layers.py` check each equation. See docs/METHODS.md sections 3 and 4.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned weight and no bias.

    Each position is divided by the square root of the mean of its squared components
    plus eps, then multiplied element-wise by the weight:
    `x / sqrt(mean(x²) + eps) * weight`, with the mean over the last dimension and
    `eps = 1e-6`. The weight starts at ones. See docs/METHODS.md section 3.

    Args:
        d_model: d, the length of the last dimension and of the weight vector.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = 1e-6

    def forward(self, x: Tensor) -> Tensor:
        """Normalize each position of `x` by its root mean square.

        An all-zero position gives `0 · rsqrt(eps) = 0`, so the output has no NaN.

        Args:
            x: Input of shape `(batch, T, d)`.

        Returns:
            Tensor of shape `(batch, T, d)` with the dtype of `x`.
        """
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def rope_frequencies(head_dim: int) -> Tensor:
    """Return the RoPE rotation frequency of each component pair of a head vector.

    Pair i, made of components 2i and 2i+1, turns by `θ_i = 10000^(-2i / head_dim)`
    radians per position, for `i = 0 .. head_dim/2 - 1`. See docs/METHODS.md section 4.

    Args:
        head_dim: d/h, the number of components per head; must be even.

    Returns:
        Float32 tensor of shape `(head_dim/2,)`.
    """
    return 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)


def apply_rope(x: Tensor, inv_freq: Tensor) -> Tensor:
    """Rotate each component pair of each head vector by an angle set by its position.

    At position m, the pair `(x_2i, x_2i+1)` is rotated by the angle `m · θ_i`:
    `(x_2i·cos − x_2i+1·sin, x_2i·sin + x_2i+1·cos)`. Positions are `0 .. T-1`, built
    from the length of the second-to-last dimension, so they do not depend on which Layer
    or loop calls this function. The dot product of a rotated query and a rotated key
    then depends only on the distance between their positions. See docs/METHODS.md
    section 4.

    Args:
        x: Queries or keys of shape `(batch, h, T, d/h)`.
        inv_freq: Frequencies `θ_i` from `rope_frequencies`, shape `(d/h / 2,)`.

    Returns:
        Tensor of shape `(batch, h, T, d/h)` with the dtype of `x`.
    """
    positions = torch.arange(x.shape[-2], device=x.device, dtype=inv_freq.dtype)
    angles = positions[:, None] * inv_freq[None, :]
    cos = angles.cos().to(x.dtype)
    sin = angles.sin().to(x.dtype)
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    rotated = torch.stack((x_even * cos - x_odd * sin, x_even * sin + x_odd * cos), dim=-1)
    return rotated.flatten(-2)


class Attention(nn.Module):
    """Multi-head self-attention with RoPE on queries and keys.

    The input is projected to queries, keys and values, split into h heads of size d/h,
    and attention weights are `softmax(q·kᵀ / sqrt(d/h))`, with positions after the
    query masked out when `causal` is true. The heads are joined and projected back to
    d. All four projections are d by d with no bias, so the module holds `4·d²`
    parameters. RoPE angles are a buffer, not parameters. See docs/METHODS.md section 3.

    Args:
        d_model: d, the model width.
        n_heads: h, the number of heads; `d_model / n_heads` must be an even integer.
        causal: If true, position i attends only to positions 0 to i.
    """

    def __init__(self, d_model: int, n_heads: int, causal: bool) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Non-persistent: the angles follow from head_dim alone, so they are neither
        # learned nor saved, and state-dict keys stay the same as without RoPE.
        self.register_buffer("inv_freq", rope_frequencies(self.head_dim), persistent=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        """Reshape `(batch, T, d)` to `(batch, h, T, d/h)`."""
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor) -> Tensor:
        """Attend over the sequence and return one output vector per position.

        Args:
            x: Input of shape `(batch, T, d)`.

        Returns:
            Tensor of shape `(batch, T, d)`.
        """
        batch, seq_len, _ = x.shape
        q = apply_rope(self._split_heads(self.q_proj(x)), self.inv_freq)
        k = apply_rope(self._split_heads(self.k_proj(x)), self.inv_freq)
        # Values are not rotated: position should shape which tokens are attended to,
        # not the content that is copied from them.
        v = self._split_heads(self.v_proj(x))
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=self.causal, scale=self.head_dim**-0.5
        )
        return self.out_proj(out.transpose(1, 2).reshape(batch, seq_len, self.d_model))


class MLP(nn.Module):
    """Position-wise feed-forward map d → 4d → d with exact GELU and no bias.

    Computes `down(GELU(up(x)))`, where `GELU(u) = u · Φ(u)` and Φ is the standard normal
    cumulative distribution function (not the tanh approximation). The two linear maps
    hold `4·d²` parameters each, `8·d²` in total. See docs/METHODS.md section 3.

    Args:
        d_model: d, the model width.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.up = nn.Linear(d_model, 4 * d_model, bias=False)
        self.act = nn.GELU(approximate="none")
        self.down = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the feed-forward map to every position independently.

        Args:
            x: Input of shape `(batch, T, d)`.

        Returns:
            Tensor of shape `(batch, T, d)`.
        """
        return self.down(self.act(self.up(x)))


class Layer(nn.Module):
    """One pre-norm transformer layer.

    Computes `y = x + Attention(RMSNorm_1(x))` and then `z = y + MLP(RMSNorm_2(y))`, with
    two separate RMSNorm modules and no normalization after the second residual addition.
    The layer has `12·d² + 2·d` parameters and no dropout, so training and eval mode give
    the same output. See docs/METHODS.md section 3.

    Args:
        d_model: d, the model width.
        n_heads: h, the number of attention heads.
        causal: Whether attention is causal.
    """

    def __init__(self, d_model: int, n_heads: int, causal: bool) -> None:
        super().__init__()
        self.norm_attn = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, causal)
        self.norm_mlp = RMSNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the attention and MLP sublayers, each with a residual connection.

        Args:
            x: State of shape `(batch, T, d)`.

        Returns:
            Tensor of shape `(batch, T, d)`.
        """
        y = x + self.attn(self.norm_attn(x))
        return y + self.mlp(self.norm_mlp(y))


class Block(nn.Module):
    """k Layers with separate weights, applied in index order.

    `Block(x) = Layer_k(...Layer_1(x))`. The looped model applies this one Block once per
    loop; the Block itself has no input injection term. See docs/METHODS.md section 3.

    Args:
        n_layers: k, the number of Layers.
        d_model: d, the model width.
        n_heads: h, the number of attention heads.
        causal: Whether attention is causal in every Layer.
    """

    def __init__(self, n_layers: int, d_model: int, n_heads: int, causal: bool) -> None:
        super().__init__()
        self.layers = nn.ModuleList(Layer(d_model, n_heads, causal) for _ in range(n_layers))

    def forward(self, x: Tensor) -> Tensor:
        """Apply the Layers one after another.

        Args:
            x: State of shape `(batch, T, d)`.

        Returns:
            Tensor of shape `(batch, T, d)`.
        """
        for layer in self.layers:
            x = layer(x)
        return x

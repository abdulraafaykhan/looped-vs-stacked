"""Tests for RMSNorm, RoPE, Attention, MLP, Layer and Block (Requirements 2 to 5)."""

import random

import torch

from looped_vs_stacked.models import (
    MLP,
    Attention,
    Block,
    Layer,
    RMSNorm,
    apply_rope,
    rope_frequencies,
)
from looped_vs_stacked.seeding import seed_everything


def _split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    batch, seq_len, d_model = x.shape
    return x.view(batch, seq_len, n_heads, d_model // n_heads).transpose(1, 2)


# Feature: m1-core-model, Property 2: Every module preserves the documented shapes
def test_modules_preserve_shapes() -> None:
    """Requirement 3, criterion 1; Requirement 4, criterion 1; Requirement 5, criteria 1, 7.

    Module part of Property 2: RoPE keeps shape and dtype of `(batch, h, T, d/h)`, and
    Attention, MLP, Layer and Block map `(batch, T, d)` to `(batch, T, d)`.
    """
    for iteration in range(100):
        seed_everything(2000 + iteration)
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        n_heads = random.choice([1, 2, 4])
        head_dim = 2 * random.randint(1, 32 // n_heads)
        d_model = n_heads * head_dim
        n_layers = random.randint(1, 3)
        causal = random.random() < 0.5
        dtype = torch.float32 if iteration % 2 == 0 else torch.float64
        info = (
            f"iteration {iteration}: batch={batch} T={seq_len} h={n_heads} d={d_model} "
            f"k={n_layers} causal={causal} dtype={dtype}"
        )
        heads = torch.randn(batch, n_heads, seq_len, head_dim, dtype=dtype)
        rotated = apply_rope(heads, rope_frequencies(head_dim))
        assert rotated.shape == heads.shape, info
        assert rotated.dtype == dtype, info
        x = torch.randn(batch, seq_len, d_model)
        modules = {
            "Attention": Attention(d_model, n_heads, causal),
            "MLP": MLP(d_model),
            "Layer": Layer(d_model, n_heads, causal),
            "Block": Block(n_layers, d_model, n_heads, causal),
        }
        with torch.no_grad():
            for name, module in modules.items():
                shape = module(x).shape
                assert shape == (batch, seq_len, d_model), f"{info}: {name} gave {shape}"


# Feature: m1-core-model, Property 3: RMSNorm follows its formula
def test_rmsnorm_follows_formula() -> None:
    """Requirement 2, criteria 1, 4 and 5: formula, scale invariance and zero rows.

    Every tenth iteration uses shape `(4, 17, 128)`, so at least 10 inputs of that shape
    are checked for scale invariance. About one row in five is set to zeros.
    """
    for iteration in range(100):
        seed_everything(3000 + iteration)
        if iteration % 10 == 0:
            batch, seq_len, d_model = 4, 17, 128
        else:
            batch = random.randint(1, 4)
            seq_len = random.randint(1, 17)
            d_model = random.choice([16, 32, 64, 128])
        scale = random.uniform(1.0, 100.0)
        info = f"iteration {iteration}: shape=({batch}, {seq_len}, {d_model}) c={scale}"
        x = torch.randn(batch, seq_len, d_model)
        zero_rows = torch.rand(batch, seq_len) < 0.2
        x[zero_rows] = 0.0
        norm = RMSNorm(d_model)
        with torch.no_grad():
            norm.weight.copy_(torch.rand(d_model) + 0.5)
            out = norm(x)
            expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
            plain = RMSNorm(d_model)
            scale_gap = (plain(scale * x) - plain(x)).abs().max().item()
        assert out.shape == x.shape, info
        assert out.dtype == x.dtype, info
        assert torch.isfinite(out).all(), info
        assert torch.equal(out[zero_rows], torch.zeros_like(out[zero_rows])), info
        gap = (out - expected).abs().max().item()
        assert gap <= 1e-6, f"{info}: formula gap {gap}"
        assert scale_gap <= 1e-5, f"{info}: scale gap {scale_gap}"


# Feature: m1-core-model, Property 4: RoPE is a norm-preserving rotation that is the
# identity at position 0
def test_rope_is_rotation_and_identity_at_zero() -> None:
    """Requirement 3, criteria 2, 3 and 4: frequencies, norm preservation, position 0.

    Head dimensions cycle through every even value from 2 to 64; positions are 0 to 63.
    """
    for iteration in range(100):
        seed_everything(4000 + iteration)
        head_dim = 2 + 2 * (iteration % 32)
        batch = random.randint(1, 3)
        n_heads = random.choice([1, 2, 4])
        info = f"iteration {iteration}: head_dim={head_dim} batch={batch} h={n_heads}"
        inv_freq = rope_frequencies(head_dim)
        expected = torch.tensor(
            [10000 ** (-2 * i / head_dim) for i in range(head_dim // 2)], dtype=torch.float32
        )
        assert inv_freq.dtype == torch.float32, info
        assert torch.allclose(inv_freq, expected, rtol=1e-6, atol=0.0), info
        x = torch.randn(batch, n_heads, 64, head_dim)
        out = apply_rope(x, inv_freq)
        norms_in = x.norm(dim=-1)
        relative = ((out.norm(dim=-1) - norms_in).abs() / norms_in).max().item()
        assert relative <= 1e-5, f"{info}: relative norm change {relative}"
        position_zero_gap = (out[..., 0, :] - x[..., 0, :]).abs().max().item()
        assert position_zero_gap <= 1e-6, f"{info}: position 0 changed by {position_zero_gap}"


# Feature: m1-core-model, Property 5: RoPE dot products depend only on relative position
def test_rope_dot_product_depends_on_offset_only() -> None:
    """Requirement 3, criterion 5: q·k at (m, n) equals q·k at (m + s, n + s) within 1e-4.

    q and k are unit-norm; m, n, m + s and n + s all lie in 0 to 63.
    """
    for iteration in range(100):
        seed_everything(5000 + iteration)
        head_dim = random.choice(range(2, 65, 2))
        shift = random.randint(0, 63)
        m = random.randint(0, 63 - shift)
        n = random.randint(0, 63 - shift)
        info = f"iteration {iteration}: head_dim={head_dim} m={m} n={n} s={shift}"
        q = torch.randn(head_dim)
        k = torch.randn(head_dim)
        q = q / q.norm()
        k = k / k.norm()
        inv_freq = rope_frequencies(head_dim)
        # The same vector at all 64 positions gives its rotation at every position at once.
        q_rot = apply_rope(q.expand(1, 1, 64, head_dim), inv_freq)[0, 0]
        k_rot = apply_rope(k.expand(1, 1, 64, head_dim), inv_freq)[0, 0]
        before = torch.dot(q_rot[m], k_rot[n]).item()
        after = torch.dot(q_rot[m + shift], k_rot[n + shift]).item()
        assert abs(before - after) <= 1e-4, f"{info}: {before} vs {after}"


# Feature: m1-core-model, Property 7: Layer, MLP and Block match their equations
def test_layer_mlp_and_block_match_equations() -> None:
    """Requirement 5, criteria 1, 2 and 4: MLP, Layer and Block against their equations.

    The MLP reference uses `torch.special.ndtr` for Φ in `u · Φ(u)`. Block depth k cycles
    through 1 to 6.
    """
    for iteration in range(100):
        seed_everything(7000 + iteration)
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 8)
        n_heads = random.choice([1, 2, 4])
        d_model = random.choice([8, 16, 32])
        causal = random.random() < 0.5
        n_layers = 1 + iteration % 6
        info = (
            f"iteration {iteration}: batch={batch} T={seq_len} h={n_heads} d={d_model} "
            f"causal={causal} k={n_layers}"
        )
        x = torch.randn(batch, seq_len, d_model)
        mlp = MLP(d_model)
        layer = Layer(d_model, n_heads, causal)
        block = Block(n_layers, d_model, n_heads, causal)
        with torch.no_grad():
            u = mlp.up(x)
            mlp_gap = (mlp(x) - mlp.down(u * torch.special.ndtr(u))).abs().max().item()
            y = x + layer.attn(layer.norm_attn(x))
            z = y + layer.mlp(layer.norm_mlp(y))
            layer_gap = (layer(x) - z).abs().max().item()
            state = x
            for sublayer in block.layers:
                state = sublayer(state)
            block_gap = (block(x) - state).abs().max().item()
        assert mlp_gap <= 1e-6, f"{info}: MLP gap {mlp_gap}"
        assert layer_gap <= 1e-6, f"{info}: Layer gap {layer_gap}"
        assert len(block.layers) == n_layers, info
        assert block_gap <= 1e-6, f"{info}: Block gap {block_gap}"


# Feature: m1-core-model, Property 8: The forward pass draws no random numbers
def test_layer_train_and_eval_outputs_are_identical() -> None:
    """Requirement 5, criteria 3 and 5: Layer output is bit-identical in train and eval mode.

    Layer part of Property 8; the global RNG part is tested with the Model.
    """
    for iteration in range(100):
        seed_everything(8000 + iteration)
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        n_heads = random.choice([1, 2, 4])
        d_model = random.choice([8, 16, 32])
        causal = random.random() < 0.5
        info = (
            f"iteration {iteration}: batch={batch} T={seq_len} h={n_heads} d={d_model} "
            f"causal={causal}"
        )
        layer = Layer(d_model, n_heads, causal)
        x = torch.randn(batch, seq_len, d_model)
        with torch.no_grad():
            layer.train()
            train_out = layer(x)
            layer.eval()
            eval_out = layer(x)
        assert torch.equal(train_out, eval_out), info


def test_rmsnorm_holds_one_weight_of_ones() -> None:
    """Requirement 2, criteria 2 and 3: one weight vector of length d, set to ones."""
    for d_model in (64, 128):
        params = dict(RMSNorm(d_model).named_parameters())
        assert list(params) == ["weight"], f"d={d_model}: {list(params)}"
        assert torch.equal(params["weight"], torch.ones(d_model)), f"d={d_model}"
        assert sum(p.numel() for p in params.values()) == d_model, f"d={d_model}"


def test_attention_passes_rotated_queries_and_keys_to_sdpa(monkeypatch) -> None:
    """Requirement 3, criterion 1; Requirement 4, criterion 2: SDPA inputs and arguments.

    `v` must equal the value projection, `q` and `k` the RoPE-rotated projections, with
    scale `(d/h) ** -0.5` and dropout probability 0.
    """
    seed_everything(0)
    d_model, n_heads = 32, 4
    attention = Attention(d_model, n_heads, causal=True)
    x = torch.randn(2, 5, d_model)
    calls = []
    original = torch.nn.functional.scaled_dot_product_attention

    def recording_sdpa(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
    with torch.no_grad():
        attention(x)
        q_expected = apply_rope(_split_heads(attention.q_proj(x), n_heads), attention.inv_freq)
        k_expected = apply_rope(_split_heads(attention.k_proj(x), n_heads), attention.inv_freq)
        v_expected = _split_heads(attention.v_proj(x), n_heads)
    assert len(calls) == 1, f"{len(calls)} SDPA calls"
    (q, k, v), kwargs = calls[0]
    assert torch.equal(q, q_expected)
    assert torch.equal(k, k_expected)
    assert torch.equal(v, v_expected)
    assert kwargs["scale"] == (d_model / n_heads) ** -0.5, kwargs
    assert kwargs["dropout_p"] == 0.0, kwargs


def test_attention_holds_four_square_weights_and_no_rope_state() -> None:
    """Requirement 3, criterion 2; Requirement 4, criterion 6: 4·d² parameters, no RoPE keys.

    RoPE angles live in a non-persistent buffer, so neither the parameters nor the state
    dict contain anything beyond the four projection weights.
    """
    names = ["k_proj.weight", "out_proj.weight", "q_proj.weight", "v_proj.weight"]
    for d_model in (64, 128):
        attention = Attention(d_model, 4, causal=True)
        params = dict(attention.named_parameters())
        assert sorted(params) == names, f"d={d_model}: {sorted(params)}"
        for name, param in params.items():
            assert param.shape == (d_model, d_model), f"d={d_model}: {name} {param.shape}"
        total = sum(p.numel() for p in params.values())
        assert total == 4 * d_model**2, f"d={d_model}: expected {4 * d_model**2}, got {total}"
        assert sorted(attention.state_dict()) == names, f"d={d_model}"
        assert "inv_freq" in dict(attention.named_buffers()), f"d={d_model}"


def test_mlp_holds_8_d_squared_parameters() -> None:
    """Requirement 5, criterion 1: two linear maps, no bias, 8·d² parameters."""
    for d_model in (64, 128):
        params = dict(MLP(d_model).named_parameters())
        assert sorted(params) == ["down.weight", "up.weight"], f"d={d_model}: {sorted(params)}"
        total = sum(p.numel() for p in params.values())
        assert total == 8 * d_model**2, f"d={d_model}: expected {8 * d_model**2}, got {total}"


def test_block_layers_share_no_tensor() -> None:
    """Requirement 5, criterion 6: k Layers with k times the tensors of one, none shared."""
    per_layer = len(list(Layer(32, 4, causal=True).parameters()))
    for n_layers in range(1, 7):
        block = Block(n_layers, 32, 4, causal=True)
        assert len(block.layers) == n_layers, f"k={n_layers}"
        count = len(list(block.parameters()))
        assert count == n_layers * per_layer, f"k={n_layers}: {count} tensors"
        for a in range(n_layers):
            for b in range(a + 1, n_layers):
                shared = [
                    pa
                    for pa in block.layers[a].parameters()
                    for pb in block.layers[b].parameters()
                    if pa is pb
                ]
                assert not shared, f"k={n_layers}: Layers {a} and {b} share a tensor"

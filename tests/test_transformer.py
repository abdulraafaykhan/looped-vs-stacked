"""Tests for the looped model: forward pass, injection, readouts, equivalence and init.

Covers Requirements 1.3 to 1.8 (through construction), 3.6, 4.3 to 4.5, 6 to 9, 14.3 and
14.6.
"""

import random

import pytest
import torch
from torch import nn

from looped_vs_stacked.models import (
    MODEL_GRID,
    LoopedTransformer,
    ModelConfig,
    RMSNorm,
    TokenEmbedder,
    validate_config,
)
from looped_vs_stacked.seeding import seed_everything

EQUIVALENCE_PAIRS = ((1, 6), (2, 3), (3, 2))


def _small_settings() -> dict:
    n_heads = random.choice([1, 2, 4])
    return {
        "n_layers": random.randint(1, 3),
        "n_loops": random.randint(1, 6),
        "n_classes": random.randint(2, 113),
        "d_model": n_heads * random.choice([2, 4, 8]),
        "n_heads": n_heads,
        "input_injection": random.random() < 0.5,
    }


def _tokens(batch: int, seq_len: int, seed: int, vocab_size: int = 64) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab_size, (batch, seq_len), generator=generator)


def _future_change_gap(model: LoopedTransformer, x: torch.Tensor, cut: int, seed: int) -> float:
    """Largest logit change at positions 0..cut after replacing every later id."""
    vocab_size = model.embedder.table.num_embeddings
    generator = torch.Generator().manual_seed(seed)
    offset = torch.randint(1, vocab_size, x[:, cut + 1 :].shape, generator=generator)
    changed = x.clone()
    changed[:, cut + 1 :] = (x[:, cut + 1 :] + offset) % vocab_size
    with torch.no_grad():
        before = model(x)[:, : cut + 1]
        after = model(changed)[:, : cut + 1]
    return (before - after).abs().max().item()


def _reference_rope(x: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Rotate pair (2i, 2i+1) at position m by m·θ_i, with positions 0..T-1."""
    positions = torch.arange(x.shape[-2], dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos, sin = angles.cos(), angles.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


# Feature: m1-core-model, Property 2: Every module preserves the documented shapes
def test_embedder_and_model_preserve_shapes(make_model) -> None:
    """Requirement 6, criterion 2; Requirement 7, criterion 4; Requirement 8, criterion 5.

    TokenEmbedder and Model part of Property 2: ids `(batch, T)` including 0 and
    `vocab_size - 1` give a float `(batch, T, d)` embedding, and the Model gives
    `(batch, T, V)` logits for V from 2 to 113.
    """
    for iteration in range(100):
        seed_everything(20000 + iteration)
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        n_heads = random.choice([1, 2, 4])
        d_model = n_heads * 2 * random.randint(1, 32 // n_heads)
        vocab_size = random.choice([64, 114])
        n_classes = random.randint(2, 113)
        n_layers = random.randint(1, 3)
        n_loops = random.randint(1, 4)
        info = (
            f"iteration {iteration}: batch={batch} T={seq_len} h={n_heads} d={d_model} "
            f"vocab_size={vocab_size} V={n_classes} k={n_layers} L={n_loops}"
        )
        x = _tokens(batch, seq_len, 20000 + iteration, vocab_size)
        x.view(-1)[0] = 0
        x.view(-1)[-1] = vocab_size - 1
        embedder = TokenEmbedder(d_model, vocab_size)
        model = make_model(
            seed=iteration,
            vocab_size=vocab_size,
            n_layers=n_layers,
            n_loops=n_loops,
            n_classes=n_classes,
            d_model=d_model,
            n_heads=n_heads,
        )
        with torch.no_grad():
            embedding = embedder(x)
            logits = model(x)
        assert embedding.shape == (batch, seq_len, d_model), f"{info}: {embedding.shape}"
        assert embedding.dtype.is_floating_point, f"{info}: {embedding.dtype}"
        assert logits.shape == (batch, seq_len, n_classes), f"{info}: {logits.shape}"


# Feature: m1-core-model, Property 6: Causal attention does not leak future tokens
def test_causal_model_does_not_leak_future_tokens(make_model) -> None:
    """Requirement 4, criteria 3 and 4: later ids do not change earlier logits.

    Random k, L, injection setting, input and cut position t; logits at positions 0 to t
    stay within 1e-6 after every id at positions t + 1 to T − 1 is replaced.
    """
    for iteration in range(100):
        seed_everything(21000 + iteration)
        settings = _small_settings()
        batch = random.randint(1, 4)
        seq_len = random.randint(2, 17)
        cut = random.randint(0, seq_len - 2)
        info = f"iteration {iteration}: {settings} batch={batch} T={seq_len} t={cut}"
        model = make_model(seed=iteration, **settings).eval()
        x = _tokens(batch, seq_len, 21000 + iteration)
        gap = _future_change_gap(model, x, cut, 21500 + iteration)
        assert gap <= 1e-6, f"{info}: logits changed by {gap}"


# Feature: m1-core-model, Property 8: The forward pass draws no random numbers
def test_model_forward_leaves_global_rng_unchanged(make_model) -> None:
    """Requirement 5, criteria 3 and 5: a train-mode Model forward pass draws no numbers.

    Model part of Property 8: `torch.get_rng_state()` is equal before and after.
    """
    for iteration in range(100):
        seed_everything(22000 + iteration)
        settings = _small_settings()
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        info = f"iteration {iteration}: {settings} batch={batch} T={seq_len}"
        model = make_model(seed=iteration, **settings).train()
        x = _tokens(batch, seq_len, 22000 + iteration)
        before = torch.get_rng_state()
        model(x)
        assert torch.equal(before, torch.get_rng_state()), info


# Feature: m1-core-model, Property 9: The Model computes the documented recurrence
def test_model_matches_reference_recurrence(make_model) -> None:
    """Requirement 7, criteria 1, 2 and 6; Requirement 8, criteria 1 and 2.

    The reference loop uses the Model's own embedder, Block and readout:
    `h_0 = 0, h_t = Block(h_{t-1} + e)` with injection on and `h_0 = e,
    h_t = Block(h_{t-1})` with injection off. The first six iterations are the fixed
    cases L in {1, 2, 6} for both injection settings with the configured loop count.
    """
    fixed_cases = [(n_loops, injection) for n_loops in (1, 2, 6) for injection in (True, False)]
    for iteration in range(102):
        seed_everything(23000 + iteration)
        settings = _small_settings()
        if iteration < len(fixed_cases):
            settings["n_loops"], settings["input_injection"] = fixed_cases[iteration]
            loop_arg = None
        else:
            loop_arg = random.choice([None, *range(1, 13)])
        loops = settings["n_loops"] if loop_arg is None else loop_arg
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        info = f"iteration {iteration}: {settings} n_loops arg={loop_arg} batch={batch} T={seq_len}"
        model = make_model(seed=iteration, **settings).eval()
        x = _tokens(batch, seq_len, 23000 + iteration)
        with torch.no_grad():
            logits = model(x, n_loops=loop_arg)
            embedding = model.embedder(x)
            if settings["input_injection"]:
                state = torch.zeros_like(embedding)
                for _ in range(loops):
                    state = model.block(state + embedding)
            else:
                state = embedding
                for _ in range(loops):
                    state = model.block(state)
            expected = model.readout(state)
        gap = (logits - expected).abs().max().item()
        assert gap <= 1e-6, f"{info}: gap {gap}"


# Feature: m1-core-model, Property 10: One Embedder call and m calls to one shared Block
def test_one_embedder_call_and_m_calls_to_one_block(make_model) -> None:
    """Requirement 6, criterion 3; Requirement 7, criterion 3.

    Forward hooks record each call; the Block receives exactly m calls, all to the same
    object with the same parameter tensor objects, and the embedder exactly one.
    """
    for iteration in range(100):
        seed_everything(24000 + iteration)
        settings = _small_settings()
        loops = random.randint(1, 12)
        info = f"iteration {iteration}: {settings} m={loops}"
        model = make_model(seed=iteration, **settings)
        block_params = list(model.block.parameters())
        embedder_calls = []
        block_calls = []
        model.embedder.register_forward_hook(
            lambda module, args, out, record=embedder_calls: record.append(module)
        )
        model.block.register_forward_hook(
            lambda module, args, out, record=block_calls: record.append(
                (module, list(module.parameters()))
            )
        )
        with torch.no_grad():
            model(_tokens(2, 5, 24000 + iteration), n_loops=loops)
        assert len(embedder_calls) == 1, f"{info}: {len(embedder_calls)} embedder calls"
        assert len(block_calls) == loops, f"{info}: {len(block_calls)} Block calls"
        for call, (module, params) in enumerate(block_calls):
            assert module is model.block, f"{info}: call {call} went to another module"
            assert len(params) == len(block_params), f"{info}: call {call}"
            assert all(a is b for a, b in zip(params, block_params, strict=True)), (
                f"{info}: call {call} used other parameter tensors"
            )


# Feature: m1-core-model, Property 11: Per-loop readouts are consistent with shorter runs
def test_per_loop_readouts_match_shorter_runs(make_model) -> None:
    """Requirement 8, criteria 6, 7 and 9.

    For m from 1 to 12: two lists of length m with shapes `(batch, T, V)` and
    `(batch, T, d)`; the last readout is `torch.equal` to the default output; readout t
    matches `forward(x, n_loops=t)` with `atol = 1e-6, rtol = 0`.
    """
    for iteration in range(100):
        seed_everything(25000 + iteration)
        settings = _small_settings()
        loops = 1 + iteration % 12
        batch = random.randint(1, 4)
        seq_len = random.randint(1, 17)
        info = f"iteration {iteration}: {settings} m={loops} batch={batch} T={seq_len}"
        model = make_model(seed=iteration, **settings).eval()
        x = _tokens(batch, seq_len, 25000 + iteration)
        with torch.no_grad():
            readouts, states = model(x, n_loops=loops, return_all_loops=True)
            default = model(x, n_loops=loops)
            assert len(readouts) == loops and len(states) == loops, info
            for t in range(1, loops + 1):
                logits_shape = readouts[t - 1].shape
                state_shape = states[t - 1].shape
                assert logits_shape == (batch, seq_len, settings["n_classes"]), (
                    f"{info}: loop {t} logits {logits_shape}"
                )
                assert state_shape == (batch, seq_len, settings["d_model"]), (
                    f"{info}: loop {t} state {state_shape}"
                )
                shorter = model(x, n_loops=t)
                assert torch.allclose(readouts[t - 1], shorter, atol=1e-6, rtol=0.0), (
                    f"{info}: loop {t} readout differs from a {t}-loop run"
                )
        assert torch.equal(readouts[-1], default), f"{info}: last readout differs"


# Feature: m1-core-model, Property 12: Bad loop arguments fail before any computation and
# leave the config unchanged
def test_bad_loop_arguments_fail_before_computation(make_model) -> None:
    """Requirement 8, criteria 3, 4 and 10.

    Iterations cycle through bools, floats, strings, ints below 1 and valid ints. Bad
    values raise with the value in the message and no embedder or Block call; the
    configured `n_loops` is unchanged after every call.
    """
    kinds = ("bool", "float", "string", "below_one", "valid")
    for iteration in range(100):
        seed_everything(26000 + iteration)
        settings = _small_settings()
        kind = kinds[iteration % len(kinds)]
        value = {
            "bool": random.choice([True, False]),
            "float": random.choice([1.0, 2.0, 0.5, -3.0, random.uniform(-5.0, 15.0)]),
            "string": str(random.randint(-3, 12)),
            "below_one": random.randint(-100, 0),
            "valid": random.randint(1, 12),
        }[kind]
        info = f"iteration {iteration}: {settings} kind={kind} n_loops arg={value!r}"
        model = make_model(seed=iteration, **settings)
        calls = []
        model.embedder.register_forward_pre_hook(
            lambda module, args, record=calls: record.append("embedder")
        )
        model.block.register_forward_pre_hook(
            lambda module, args, record=calls: record.append("block")
        )
        x = _tokens(2, 5, 26000 + iteration)
        with torch.no_grad():
            if kind == "valid":
                model(x, n_loops=value)
            elif kind == "below_one":
                with pytest.raises(ValueError) as error:
                    model(x, n_loops=value)
                assert str(value) in str(error.value), f"{info}: {error.value}"
            else:
                with pytest.raises(TypeError) as error:
                    model(x, n_loops=value)
                assert repr(value) in str(error.value), f"{info}: {error.value}"
        if kind != "valid":
            assert calls == [], f"{info}: computation ran: {calls}"
        assert model.config.n_loops == settings["n_loops"], f"{info}: config changed"


# Feature: m1-core-model, Property 13: One loop of a looped model is the stacked model
def test_one_loop_of_looped_model_equals_stacked_model(make_model) -> None:
    """Requirement 7, criterion 7; Requirement 9, criteria 1 and 2.

    Pairs `1x1`/`1x6`, `2x1`/`2x3` and `3x1`/`3x2`, both injection settings, 17 seeded
    inputs each (102 cases). The stacked Model gets the looped Model's weights through a
    strict state-dict load; its logits must be `torch.equal` to the loop-1 readout. A
    stacked Model with the other injection setting and the same weights must give
    `torch.equal` logits too, since both compute `Block(e)` at L = 1.
    """
    case = 0
    for n_layers, n_loops in EQUIVALENCE_PAIRS:
        for injection in (True, False):
            looped = make_model(
                seed=27000 + case, n_layers=n_layers, n_loops=n_loops, input_injection=injection
            ).eval()
            stacked = make_model(
                seed=27500 + case, n_layers=n_layers, n_loops=1, input_injection=injection
            ).eval()
            flipped = make_model(
                seed=27900 + case, n_layers=n_layers, n_loops=1, input_injection=not injection
            ).eval()
            for target in (stacked, flipped):
                result = target.load_state_dict(looped.state_dict(), strict=True)
                assert result.missing_keys == [] and result.unexpected_keys == [], result
            for input_index in range(17):
                info = (
                    f"case {case}: {n_layers}x1 vs {n_layers}x{n_loops} "
                    f"injection={injection} input {input_index}"
                )
                x = _tokens(4, 17, 28000 + case)
                with torch.no_grad():
                    stacked_logits = stacked(x)
                    loop_one = looped(x, return_all_loops=True)[0][0]
                    flipped_logits = flipped(x)
                assert torch.equal(stacked_logits, loop_one), info
                assert torch.equal(stacked_logits, flipped_logits), f"{info}: injection flip"
                case += 1
    assert case == 102


@pytest.mark.parametrize(
    ("overrides", "error_type"),
    [
        ({"n_layers": True}, TypeError),
        ({"n_loops": 0}, ValueError),
        ({"d_model": 30, "n_heads": 4}, ValueError),
        ({"d_model": 12, "n_heads": 4}, ValueError),
    ],
)
def test_construction_rejects_invalid_config(overrides: dict, error_type: type) -> None:
    """Requirement 1, criteria 4, 5, 6 and 8: construction raises what validate_config raises.

    One case per rule: a bool count, a count below 1, d not divisible by h, odd head
    dimension.
    """
    config = ModelConfig(**{"n_layers": 1, "n_loops": 1, "n_classes": 64, **overrides})
    with pytest.raises(error_type) as expected:
        validate_config(config)
    with pytest.raises(error_type) as error:
        LoopedTransformer(config, TokenEmbedder(16, 64))
    assert str(error.value) == str(expected.value), overrides


@pytest.mark.parametrize(("d_model", "head_dim"), [(64, 16), (128, 32)])
def test_construction_with_four_heads(make_model, d_model: int, head_dim: int) -> None:
    """Requirement 1, criterion 3: h = 4 at d 64 and 128 builds, head dimension 16 or 32."""
    model = make_model(d_model=d_model, n_heads=4)
    assert model.block.layers[0].attn.head_dim == head_dim


def test_rope_positions_same_in_every_layer_and_loop(make_model, monkeypatch) -> None:
    """Requirement 3, criterion 6: every Layer and loop of `2x3` rotates with positions 0..T-1.

    A forward hook on each `q_proj` records the unrotated queries, and a wrapper around
    `scaled_dot_product_attention` records the rotated ones; each rotated query must match
    a reference rotation with positions 0 to T − 1.
    """
    model = make_model(n_layers=2, n_loops=3, d_model=32, n_heads=4).eval()
    projections = []
    rotated = []
    for layer in model.block.layers:
        layer.attn.q_proj.register_forward_hook(lambda module, args, out: projections.append(out))
    original = torch.nn.functional.scaled_dot_product_attention

    def recording_sdpa(*args, **kwargs):
        rotated.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recording_sdpa)
    with torch.no_grad():
        model(_tokens(2, 17, 0))
    assert len(projections) == len(rotated) == 6
    inv_freq = model.block.layers[0].attn.inv_freq
    for call, (projection, q) in enumerate(zip(projections, rotated, strict=True)):
        heads = projection.view(2, 17, 4, 8).transpose(1, 2)
        expected = _reference_rope(heads, inv_freq)
        assert torch.allclose(q, expected, atol=1e-6, rtol=0.0), f"call {call}"


@pytest.mark.parametrize("name", ["1x1", "2x3"])
@pytest.mark.parametrize("injection", [True, False])
def test_causal_fixed_cut_positions(make_model, name: str, injection: bool) -> None:
    """Requirement 4, criterion 4: every cut t from 0 to 15 at T = 17 leaks nothing."""
    n_layers, n_loops = MODEL_GRID[name]
    model = make_model(n_layers=n_layers, n_loops=n_loops, input_injection=injection).eval()
    x = _tokens(4, 17, 1)
    for cut in range(16):
        gap = _future_change_gap(model, x, cut, 100 + cut)
        assert gap <= 1e-6, f"{name} injection={injection} t={cut}: gap {gap}"


def test_non_causal_model_sees_the_last_token(make_model) -> None:
    """Requirement 4, criterion 5: with causal false, the last id changes position 0 logits."""
    model = make_model(n_layers=1, n_loops=1, causal=False).eval()
    x = _tokens(4, 17, 2)
    changed = x.clone()
    changed[:, -1] = (x[:, -1] + 1) % 64
    with torch.no_grad():
        gap = (model(x)[:, 0] - model(changed)[:, 0]).abs().max().item()
    assert gap > 1e-6, f"position 0 logits changed by only {gap}"


class PairEmbedder(nn.Module):
    """Embed a pair of id tensors as the sum of two table lookups."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.first = nn.Embedding(64, d_model)
        self.second = nn.Embedding(64, d_model)

    def forward(self, pair: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.first(pair[0]) + self.second(pair[1])


def test_pair_input_embedder_needs_no_model_change() -> None:
    """Requirement 6, criterion 1: the forward input reaches the embedder unchanged."""
    seed_everything(0)
    config = ModelConfig(n_layers=1, n_loops=2, n_classes=64, d_model=32)
    model = LoopedTransformer(config, PairEmbedder(32))
    with torch.no_grad():
        logits = model((_tokens(3, 9, 0), _tokens(3, 9, 1)))
    assert logits.shape == (3, 9, 64)


def test_block_has_no_injection_term(make_model) -> None:
    """Requirement 7, criterion 5: the Block alone gives equal output for both settings."""
    with_injection = make_model(n_layers=2, n_loops=3, input_injection=True)
    without = make_model(seed=1, n_layers=2, n_loops=3, input_injection=False)
    without.load_state_dict(with_injection.state_dict(), strict=True)
    state = torch.randn(2, 17, 128, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(with_injection.block(state), without.block(state))


def test_one_final_norm_and_one_head_serve_every_readout(make_model) -> None:
    """Requirement 8, criterion 8: one Final_Norm and one Output_Head, reused every loop."""
    model = make_model(n_layers=1, n_loops=6)
    block_modules = set(model.block.modules())
    outside = [m for m in model.modules() if m not in block_modules]
    assert [m for m in outside if isinstance(m, RMSNorm)] == [model.final_norm]
    assert [m for m in outside if isinstance(m, nn.Linear)] == [model.head]
    calls = []
    for module in (model.final_norm, model.head):
        module.register_forward_hook(lambda m, args, out: calls.append((m, m.weight)))
    with torch.no_grad():
        model(_tokens(2, 17, 0), return_all_loops=True)
    assert len(calls) == 12
    for call, (module, weight) in enumerate(calls):
        expected = model.final_norm if call % 2 == 0 else model.head
        assert module is expected, f"call {call}"
        assert weight is expected.weight, f"call {call}"


@pytest.mark.parametrize(("n_layers", "n_loops"), EQUIVALENCE_PAIRS)
def test_strict_load_and_perturbation(make_model, n_layers: int, n_loops: int) -> None:
    """Requirement 9, criteria 3 and 7: strict load has no missing or unexpected keys, and
    a perturbed weight breaks the equality, so the equivalence check can fail.
    """
    looped = make_model(seed=0, n_layers=n_layers, n_loops=n_loops).eval()
    stacked = make_model(seed=1, n_layers=n_layers, n_loops=1).eval()
    result = stacked.load_state_dict(looped.state_dict(), strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == [], result
    x = _tokens(4, 17, 0)
    with torch.no_grad():
        loop_one = looped(x, return_all_loops=True)[0][0]
        assert torch.equal(stacked(x), loop_one)
        stacked.block.layers[0].mlp.up.weight[0, 0] += 1.0
        assert not torch.equal(stacked(x), loop_one)


def test_1x6_calls_one_block_six_times(make_model) -> None:
    """Requirement 9, criterion 5: six calls, one Block object, same parameter objects."""
    model = make_model(n_layers=1, n_loops=6)
    calls = []
    model.block.register_forward_hook(
        lambda module, args, out: calls.append((module, list(module.parameters())))
    )
    with torch.no_grad():
        model(_tokens(4, 17, 0))
    assert len(calls) == 6
    first_module, first_params = calls[0]
    for call, (module, params) in enumerate(calls):
        assert module is first_module, f"call {call}"
        assert all(a is b for a, b in zip(params, first_params, strict=True)), f"call {call}"


def test_6x1_layers_share_no_tensor(make_model) -> None:
    """Requirement 9, criterion 6: 15 Layer pairs of `6x1`, no shared tensor object."""
    model = make_model(n_layers=6, n_loops=1)
    layers = model.block.layers
    pairs = 0
    for a in range(6):
        for b in range(a + 1, 6):
            shared = [
                pa for pa in layers[a].parameters() for pb in layers[b].parameters() if pa is pb
            ]
            assert not shared, f"Layers {a} and {b} share a tensor"
            pairs += 1
    assert pairs == 15


def test_init_draws_every_weight_from_the_same_normal(make_model, monkeypatch) -> None:
    """Requirement 14, criterion 3: N(0, 0.02²) for every linear and embedding weight.

    `nn.init.normal_` is wrapped to record each call. For every grid entry, the last call
    on each linear and embedding weight uses mean 0 and std 0.02 with no depth or loop
    scaling, no other tensor is drawn, and every RMSNorm weight is ones.
    """
    original = torch.nn.init.normal_
    for name, (n_layers, n_loops) in MODEL_GRID.items():
        last_call = {}

        def recording_normal(tensor, mean=0.0, std=1.0, generator=None, _calls=last_call):
            _calls[id(tensor)] = (mean, std)
            return original(tensor, mean=mean, std=std, generator=generator)

        monkeypatch.setattr(torch.nn.init, "normal_", recording_normal)
        model = make_model(n_layers=n_layers, n_loops=n_loops, d_model=32)
        monkeypatch.setattr(torch.nn.init, "normal_", original)
        weights = [m.weight for m in model.modules() if isinstance(m, nn.Linear | nn.Embedding)]
        assert set(last_call) == {id(w) for w in weights}, name
        for weight in weights:
            assert last_call[id(weight)] == (0.0, 0.02), f"{name}: {last_call[id(weight)]}"
        for module in model.modules():
            if isinstance(module, RMSNorm):
                assert torch.equal(module.weight, torch.ones_like(module.weight)), name


@pytest.mark.parametrize("name", ["6x1", "1x6"])
def test_init_sample_statistics(make_model, name: str) -> None:
    """Requirement 14, criterion 6: sample mean within 0.002 of 0, std within 0.002 of 0.02.

    `d = 128`, h = 4, V = 64, `vocab_size = 64`, built after `seed_everything(0)`.
    """
    n_layers, n_loops = MODEL_GRID[name]
    model = make_model(seed=0, n_layers=n_layers, n_loops=n_loops)
    for module_name, module in model.named_modules():
        if isinstance(module, nn.Linear | nn.Embedding):
            weight = module.weight.detach()
            mean, std = weight.mean().item(), weight.std().item()
            assert abs(mean) <= 0.002, f"{name} {module_name}: mean {mean}"
            assert abs(std - 0.02) <= 0.002, f"{name} {module_name}: std {std}"
        elif isinstance(module, RMSNorm):
            assert torch.all(module.weight == 1.0), f"{name} {module_name}"

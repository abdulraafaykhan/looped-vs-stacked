"""Tests for the analytic and counted FLOPs (Requirement 11, Requirement 12)."""

import inspect
import random
from dataclasses import replace

from looped_vs_stacked.flops import counted_flops, formula_flops
from looped_vs_stacked.loops import expected_loops
from looped_vs_stacked.models import MODEL_GRID, ModelConfig
from looped_vs_stacked.seeding import seed_everything

SEQ_LEN = 17


def _score_term(n_layers: int, n_loops: int, seq_len: int, d_model: int) -> int:
    """Attention_Score_Term summed over all `k·L` Layer applications."""
    return n_layers * n_loops * 4 * seq_len**2 * d_model


# Feature: m1-core-model, Property 15: The FLOP formula has the documented structure
def test_formula_has_documented_structure() -> None:
    """Requirement 11, criteria 1, 2, 3 and 4.

    Random valid configs and T from 1 to 64. The formula equals the sum of its terms
    computed here, does not change with `n_heads`, `causal` or `input_injection`, has no
    embedding term, and gives the same value at `n_loops = expected_loops(n_loops)`.
    """
    # The formula takes no vocab_size, so no embedding term can enter it.
    assert list(inspect.signature(formula_flops).parameters) == ["config", "seq_len"]
    for iteration in range(200):
        seed_everything(40000 + iteration)
        n_heads = random.choice([1, 2, 4, 8])
        other_heads = random.choice([1, 2, 4, 8])
        d_model = 8 * random.randint(1, 32)
        config = ModelConfig(
            n_layers=random.randint(1, 6),
            n_loops=random.randint(1, 12),
            n_classes=random.randint(2, 113),
            d_model=d_model,
            n_heads=n_heads,
            input_injection=random.random() < 0.5,
            causal=random.random() < 0.5,
        )
        seq_len = random.randint(1, 64)
        info = f"iteration {iteration}: {config} T={seq_len}"
        k, loops, d, n_classes = config.n_layers, config.n_loops, d_model, config.n_classes
        per_layer = (
            8 * seq_len * d**2  # attention projections
            + 16 * seq_len * d**2  # MLP
            + 4 * seq_len**2 * d  # Attention_Score_Term
        )
        expected = k * loops * per_layer + 2 * seq_len * d * n_classes
        value = formula_flops(config, seq_len)
        assert type(value) is int, f"{info}: type {type(value)}"
        assert value == expected, f"{info}: expected {expected}, got {value}"
        variants = {
            "n_heads": replace(config, n_heads=other_heads),
            "causal": replace(config, causal=not config.causal),
            "input_injection": replace(config, input_injection=not config.input_injection),
            "expected_loops": replace(config, n_loops=expected_loops(loops)),
        }
        for changed, variant in variants.items():
            other = formula_flops(variant, seq_len)
            assert other == value, f"{info}: {changed} changed value {value} to {other}"


# Feature: m1-core-model, Property 16: The FLOP counter agrees with the formula in one consistent case  # noqa: E501
def test_counter_matches_formula_in_one_case() -> None:
    """Requirement 12, criteria 1 to 5.

    All 56 configs: 7 grid entries × d {64, 128} × injection × causal, with h = 4,
    T = 17, `vocab_size` 64, V 64 and B = 2. Two outcomes are accepted, compared with
    integer equality only:

    - "formula": the counter equals `formula_flops`, which happens when PyTorch counts the
      SDPA call it dispatched to, including the full T by T score products;
    - "formula minus score term": the counter equals `formula_flops − k·L·4·T²·d`, which
      happens when the SDPA kernel is not in the counter's registry, so only the
      projection, MLP and head matmuls are counted.

    Any other value fails. If every config matches but the configs split between the two
    outcomes, the test fails and lists each group. The test writes no file.
    """
    groups: dict[str, list[str]] = {"formula": [], "formula minus score term": []}
    mismatches = []
    for name, (n_layers, n_loops) in MODEL_GRID.items():
        for d_model in (64, 128):
            for injection in (True, False):
                for causal in (True, False):
                    config = ModelConfig(
                        n_layers=n_layers,
                        n_loops=n_loops,
                        n_classes=64,
                        d_model=d_model,
                        n_heads=4,
                        input_injection=injection,
                        causal=causal,
                    )
                    full = formula_flops(config, SEQ_LEN)
                    without_scores = full - _score_term(n_layers, n_loops, SEQ_LEN, d_model)
                    counted = counted_flops(config, SEQ_LEN, batch_size=2, vocab_size=64)
                    label = f"{name} d={d_model} injection={injection} causal={causal}"
                    if counted == full:
                        groups["formula"].append(label)
                    elif counted == without_scores:
                        groups["formula minus score term"].append(label)
                    else:
                        mismatches.append(
                            f"{label}: formula {full}, formula minus score term "
                            f"{without_scores}, counted {counted}"
                        )
    assert not mismatches, "counted FLOPs match neither integer:\n" + "\n".join(mismatches)
    used = [case for case, labels in groups.items() if labels]
    assert len(used) == 1, "configs split between the two cases:\n" + "\n".join(
        f"{case}: {', '.join(labels)}" for case, labels in groups.items()
    )


def test_formula_value_for_1x6() -> None:
    """Requirement 11, criterion 7: `(1⊗6)` at d 128, T 17, V 64 gives 41,274,368."""
    config = ModelConfig(n_layers=1, n_loops=6, n_classes=64, d_model=128)
    value = formula_flops(config, SEQ_LEN)
    assert value == 41_274_368, f"1x6 d=128 T=17 V=64: got {value}"


def test_formula_equal_at_effective_depth_six() -> None:
    """Requirement 11, criterion 7: equal values at k·L = 6, and a six times smaller Block.

    `6x1`, `1x6`, `2x3` and `3x2` give one value. The Block term of `1x1` (the value minus
    the Output_Head term) is one sixth of theirs.
    """
    head = 2 * SEQ_LEN * 128 * 64
    values = {
        name: formula_flops(
            ModelConfig(n_layers=k, n_loops=loops, n_classes=64, d_model=128), SEQ_LEN
        )
        for name, (k, loops) in MODEL_GRID.items()
    }
    depth_six = {name: values[name] for name in ("6x1", "1x6", "2x3", "3x2")}
    assert len(set(depth_six.values())) == 1, f"values differ: {depth_six}"
    block_six = values["1x6"] - head
    block_one = values["1x1"] - head
    assert 6 * block_one == block_six, f"1x1 block term {block_one}, 1x6 block term {block_six}"


def test_formula_conventions() -> None:
    """Requirement 11, criterion 8: the four conventions of the FLOP formula.

    - The Output_Head is applied at all T positions.
    - The full T by T attention score matrix is counted, whether or not attention is
      causal.
    - Each multiply-add counts as 2 FLOPs.
    - Embedding lookups count 0 FLOPs.

    For `(1⊗1)` at d 64, T 17, V 64 the formula equals
    `8·T·d² + 16·T·d² + 4·T²·d + 2·T·d·V`.
    """
    d, seq_len, n_classes = 64, SEQ_LEN, 64
    config = ModelConfig(n_layers=1, n_loops=1, n_classes=n_classes, d_model=d)
    projections = 8 * seq_len * d**2
    mlp = 16 * seq_len * d**2
    scores = 4 * seq_len**2 * d
    head = 2 * seq_len * d * n_classes
    expected = projections + mlp + scores + head
    value = formula_flops(config, seq_len)
    assert value == expected, f"1x1 d=64 T=17 V=64: expected {expected}, got {value}"

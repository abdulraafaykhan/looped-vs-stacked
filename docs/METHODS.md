# Methods

## 1 Hypotheses

- **H1.** On pointer chasing, `(1⊗6)` reaches accuracy close to `(6⊗1)` and clearly above `(1⊗1)`.

  Verdict: not yet tested

- **H2.** On modular addition, looping gives little or no benefit, because the task does not need depth. Grokking speed is exploratory; no direction is predicted.

  Verdict: not yet tested

- **H3.** With random-loop-count training, looped models solve hop counts beyond the trained range when given more loops at test time. Stacked models cannot, since they have fixed depth.

  Verdict: not yet tested

- **H4.** Input injection improves stability and accuracy of looped models.

  Verdict: not yet tested

- **H5.** Looped models are not cheaper in compute. Their advantage is parameters, not FLOPs.

  Verdict: not yet tested

## 2 Notation

Symbols used in this document and in the code docstrings:

- `d`: model width (`d_model`).
- `h`: number of attention heads; each head has `d/h` components.
- `T`: sequence length.
- `V`: number of output classes (`n_classes`).
- `vocab_size`: number of token ids in the stand-in embedder table.
- `k`: number of layers in the block (`n_layers`).
- `L`: number of loops (`n_loops`).

`(k⊗L)` is a block of k layers applied L times with the same weights. The notation follows Saunshi et al. [1]. `(k⊗1)` is a plain stacked model of k layers. The effective depth of `(k⊗L)` is `k·L`, the number of layer applications in one forward pass.

In code, file names and CSV files the same model is written `<k>x<L>`, for example `1x6` for `(1⊗6)`.

The model grid holds seven models of equal width:

| Model | Name | k | L | Effective depth |
|---|---|---|---|---|
| `(6⊗1)` | `6x1` | 6 | 1 | 6 |
| `(1⊗6)` | `1x6` | 1 | 6 | 6 |
| `(2⊗3)` | `2x3` | 2 | 3 | 6 |
| `(3⊗2)` | `3x2` | 3 | 2 | 6 |
| `(1⊗1)` | `1x1` | 1 | 1 | 1 |
| `(2⊗1)` | `2x1` | 2 | 1 | 2 |
| `(3⊗1)` | `3x1` | 3 | 1 | 3 |

Two baselines are compared with each looped model `(k⊗L)`, as in Saunshi et al. [1]:

- Iso-param baseline `(k⊗1)`: the same layers applied once. It has the same parameters as `(k⊗L)` and L times fewer layer applications. For `(1⊗6)`, `(2⊗3)` and `(3⊗2)` these are `(1⊗1)`, `(2⊗1)` and `(3⊗1)`.
- Iso-FLOP baseline `(kL⊗1)`: k·L separate layers applied once. It has the same forward FLOPs as `(k⊗L)` (section 8) and L times more block parameters (section 7). For all three looped models this is `(6⊗1)`.

A model is defined by seven settings: `n_layers`, `n_loops`, `n_classes`, `d_model` (default 128), `n_heads` (default 4), `input_injection` (default true) and `causal` (default true). A model cannot be built if a count setting is not an integer or is below 1, if `d` is not divisible by `h`, or if `d/h` is odd, because RoPE rotates head components in pairs (section 4).

## 3 RMSNorm and the transformer layer

**RMSNorm** (Zhang and Sennrich [3]). For one position `x` of length d:

```
RMSNorm(x) = x / sqrt(mean(x²) + eps) * weight
```

The mean is over the d components, `eps = 1e-6`, and `weight` is a learned vector of length d that starts at ones. There is no bias, so one RMSNorm holds d parameters. An all-zero position maps to zeros.

**Attention.** The input `(batch, T, d)` is projected to queries, keys and values by three d by d matrices and split into h heads of size `d/h`. Queries and keys are rotated by RoPE (section 4); values are not. Each head computes

```
softmax(q·kᵀ / sqrt(d/h)) · v
```

with `torch.nn.functional.scaled_dot_product_attention`, dropout 0 and the scale `1/sqrt(d/h)` passed explicitly. When `causal` is true, position i attends only to positions 0 to i. The heads are joined and projected back to d by a fourth d by d matrix. None of the four projections has a bias, so attention holds `4·d²` parameters.

**MLP.** Two linear maps without bias, d to 4d and 4d to d, with the exact GELU between them:

```
MLP(x) = W_down · GELU(W_up · x),   GELU(u) = u · Φ(u)
```

Φ is the standard normal cumulative distribution function. The tanh approximation is not used. The MLP holds `8·d²` parameters.

**Layer.** Each layer is pre-norm. Attention and the MLP each read a normalized copy of the state and add their output back to it:

```
y = x + Attention(RMSNorm_1(x))
z = y + MLP(RMSNorm_2(y))
```

`RMSNorm_1` and `RMSNorm_2` are separate modules with separate weights. No normalization follows the second residual addition; the model applies one final RMSNorm before the output head (section 5). The layer has no dropout, so training and evaluation mode give the same output.

**Block.** A block is k layers with separate weights, applied in order: `Block(x) = Layer_k(...Layer_1(x))`. The block takes one state tensor of shape `(batch, T, d)` and returns one of the same shape. It has no input injection term; injection is applied by the loop around it (section 5).

## 4 Rotary position embedding

RoPE (Su et al. [2]) encodes position by rotating queries and keys. A head vector of `d/h` components is split into the pairs `(2i, 2i+1)` for `i = 0 .. (d/h)/2 - 1`. Pair i rotates by

```
θ_i = 10000^(-2i / (d/h))
```

radians per position. At position m the pair `(x_2i, x_2i+1)` becomes

```
(x_2i · cos(m·θ_i) - x_2i+1 · sin(m·θ_i),  x_2i · sin(m·θ_i) + x_2i+1 · cos(m·θ_i))
```

Properties used in the tests:

- A rotation keeps the length of each head vector.
- Position 0 has angle 0, so the vector is unchanged.
- The dot product of a query rotated to position m and a key rotated to position n depends only on `m - n`. Attention scores therefore see relative position.

Positions are `0, 1, ..., T-1`, computed from T in every attention call. They are the same in every layer and every loop, so the position index does not grow with depth or loop count.

Values are not rotated. Position should shape which tokens are attended to, not the content copied from them.

The frequencies `θ_i` follow from `d/h` alone. They are stored as a buffer that is neither learned nor saved, so RoPE adds no parameters.

## 5 Looped forward pass and input injection

The model has five parts: an embedder, one block, the loop around the block, one final RMSNorm (Final_Norm) and one output head. The output head is a d by V linear map without bias, not tied to the embedder.

The embedder maps the input x to `e = Embedder(x)` of shape `(batch, T, d)`. It is called once per forward pass, before the first loop, and `e` is reused in every loop. The embedder is a constructor argument, so each task can bring its own. M1 uses a stand-in: one learned table of `vocab_size × d` entries indexed by integer token ids of shape `(batch, T)`.

The state after loop t is `h_t`, of shape `(batch, T, d)`. With input injection on:

```
h_0 = 0
h_t = Block(h_{t-1} + e)    for t = 1..L
```

With input injection off:

```
h_0 = e
h_t = Block(h_{t-1})        for t = 1..L
```

Input injection re-adds the embedding before every loop, so each loop sees the original input and not only what earlier loops kept in the state. Starting from a zero state makes loop 1 compute `Block(e)` in both modes. A `(k⊗L)` model run for one loop is therefore exactly the stacked model `(k⊗1)` with the same weights, with or without injection.

The same block object, with the same parameter tensors, is applied in every loop. The weights of a looped model are shared across loops; the k layers inside the block are not shared with each other.

The logits after loop t are the readout of `h_t`:

```
logits_t = OutputHead(Final_Norm(h_t))     shape (batch, T, V)
```

One Final_Norm and one output head serve every loop.

**Test-time loop count.** A call may pass a loop count m. It then runs m loops whatever `n_loops` the model was built with. With no loop count, it runs the configured `n_loops`. There is no upper limit on m, so a model can run more loops at test time than it was trained with. A loop count that is not an integer, or is below 1, is rejected before any computation.

**Per-loop readout.** With `return_all_loops` set, the forward pass returns the logits after every loop, `logits_1 .. logits_m`, and the states `h_1 .. h_m` before Final_Norm. Index `t - 1` holds loop t. The readout after loop t equals the output of a call with loop count t.

## 6 Weight initialization

Every linear weight is drawn from N(0, 0.02²), a normal distribution with mean 0 and standard deviation 0.02. This covers the attention query, key, value and output projections, both MLP linear maps and the output head. Every embedder table is drawn from the same distribution. Every RMSNorm weight starts at ones, including Final_Norm.

The scheme is the same for every model in the grid. No weight is scaled by depth or loop count; there is no factor such as `1/sqrt(2·n_layers)`. A looped model and its iso-param baseline therefore start from the same distribution over the same set of tensors.

The starting state `h_0` is not a parameter and is not drawn at random. It is the zero tensor with input injection on and the embedding `e` with injection off (section 5).

## 7 Parameter counts

One layer holds `4·d²` (attention) + `8·d²` (MLP) + `2·d` (two RMSNorm weights):

```
per layer   = 12·d² + 2·d
block-only  = k·(12·d² + 2·d)
total       = vocab_size·d + k·(12·d² + 2·d) + d + d·V
```

In the total, `vocab_size·d` is the stand-in embedder table, `d` is the Final_Norm weight and `d·V` is the output head. Each parameter tensor is counted once, however many loops reuse it. RoPE frequencies are a buffer, not parameters, and are not counted. Neither count depends on `n_loops`, `input_injection` or the loop count passed at call time.

The block-only count is the headline parameter number. The total depends on the stand-in embedder. It will be recomputed in M3, when the Task B embedder exists.

Worked example at d = 128 with the stand-in embedder in the Task B shape (`vocab_size = 64`, V = 64), computed from the formulas above. One layer has `12·128² + 2·128 = 196,864` parameters.

| Models | k | Block-only | Total (stand-in embedder, recomputed in M3) |
|---|---|---|---|
| `(1⊗1)`, `(1⊗6)` | 1 | 196,864 | 213,376 |
| `(2⊗1)`, `(2⊗3)` | 2 | 393,728 | 410,240 |
| `(3⊗1)`, `(3⊗2)` | 3 | 590,592 | 607,104 |
| `(6⊗1)` | 6 | 1,181,184 | 1,197,696 |

## 8 Forward FLOPs

The analytic count is the headline compute number. Forward FLOPs per example (one sequence of T positions) are

```
FLOPs = k·L·(24·T·d² + 4·T²·d) + 2·T·d·V
```

Each multiply-add counts as 2 FLOPs, so a product of an `(m × n)` and an `(n × p)` matrix costs `2·m·n·p`. The per-layer term splits into:

- `8·T·d²` for the four attention projections (`4 × 2·T·d·d`);
- `16·T·d²` for the MLP (`2 × 2·T·d·4d`);
- `4·T²·d` for the two attention products `Q·Kᵀ` and `weights·V` (`2 × 2·T·T·d`, summed over heads). This is called the Attention_Score_Term.

The layer term is paid once per layer application, `k·L` times. The output head adds `2·T·d·V` once.

Conventions:

1. The output head is applied at all T positions.
2. The full T by T attention score matrix is counted, whether or not attention is causal.
3. Each multiply-add counts as 2 FLOPs.
4. Embedding lookups count 0 FLOPs.

Readouts after earlier loops are not counted. Only the readout after the final loop is part of the formula. A per-loop readout over m loops costs `2·T·d·V` more for each of the `m - 1` extra readouts.

The value does not depend on `h`, `causal`, `input_injection` or the batch size. Models with equal `k·L` have equal FLOPs. A model trained with random loop counts is counted at Expected_Loops in place of L. Expected_Loops equals L0 (section 10), so the value equals the fixed-loop value.

Worked example for `(1⊗6)` at d = 128, T = 17, V = 64, computed by hand from the formula:

```
8·T·d²   = 8 · 17 · 16,384    =  2,228,224
16·T·d²  = 16 · 17 · 16,384   =  4,456,448
4·T²·d   = 4 · 289 · 128      =    147,968
layer term                    =  6,832,640
k·L · layer term = 6 · 6,832,640 = 40,995,840
2·T·d·V  = 2 · 17 · 128 · 64  =    278,528
FLOPs                         = 41,274,368
```

The same formula at d = 128, T = 17, V = 64 gives:

| Models | k·L | Forward FLOPs per example |
|---|---|---|
| `(6⊗1)`, `(1⊗6)`, `(2⊗3)`, `(3⊗2)` | 6 | 41,274,368 |
| `(3⊗1)` | 3 | 20,776,448 |
| `(2⊗1)` | 2 | 13,943,808 |
| `(1⊗1)` | 1 | 7,111,168 |

## 9 What the FLOP counts leave out

**Analytic formula.** The formula counts only matrix products. It leaves out:

- RMSNorm, including Final_Norm;
- GELU;
- softmax;
- RoPE;
- residual additions;
- input-injection additions;
- embedding lookups.

Per layer application, each of these grows with `T·d` (softmax with `T²·h`), while the matrix products grow with `24·T·d²`.

**Counted FLOPs.** As a cross-check, the model is run once under `torch.utils.flop_counter.FlopCounterMode`. The counted model uses the stand-in embedder on CPU, the configured `n_loops` and only the final readout, with gradients off. The total is divided by the batch size. The counter adds FLOPs only for operations that have a formula in its registry, such as matrix multiplications and scaled dot-product attention kernels. It counts 0 for:

- embedding lookups;
- RMSNorm;
- GELU;
- softmax;
- RoPE;
- residual additions;
- input-injection additions.

The two attention products run inside the scaled dot-product attention call. They are counted only if the attention kernel PyTorch dispatches to has a registered formula. The test therefore accepts exactly two counted values for each model: the formula value, or the formula value minus `k·L·4·T²·d`, the Attention_Score_Term of all `k·L` layer applications. It requires every checked model to match the same one of the two, with integer equality and no tolerance.

**Observed case.** The first case occurred. In the committed Task B benchmark, `results/bench/bench_20261231T153335Z_task_b.csv`, the counted value equals the formula value in every row. The counter therefore does not leave out the Attention_Score_Term. The PyTorch version pinned in `uv.lock` is 2.16.0+cpu. On CPU, scaled dot-product attention dispatches to `aten._scaled_dot_product_flash_attention_for_cpu`, which has a registered formula in the counter. That formula counts `Q·Kᵀ` and `weights·V` over the full `T × T` matrix and ignores the causal flag. This matches convention 2 of the analytic formula (section 8).

## 10 Random loop count range

A model built with `n_loops = L0` and trained with random loop counts draws its loop count from the Loop_Range:

```
Loop_Range(L0) = {ceil(L0/2), ..., floor(3·L0/2)}
```

The range holds consecutive integers in ascending order. Each draw picks one value uniformly, using a `torch.Generator` passed by the caller, so the global PyTorch generator is not touched.

Expected_Loops is the mean of the Loop_Range. The mean of consecutive integers is the average of the two ends:

```
Expected_Loops(L0) = (ceil(L0/2) + floor(3·L0/2)) / 2
```

This equals L0 for every positive integer L0:

- Even `L0 = 2j`: `(j + 3j) / 2 = 2j = L0`.
- Odd `L0 = 2j + 1`: `ceil(L0/2) = j + 1` and `floor(3·L0/2) = floor((6j + 3)/2) = 3j + 1`, so the mean is `(j + 1 + 3j + 1) / 2 = 2j + 1 = L0`.

Worked example, L0 = 6: `ceil(6/2) = 3` and `floor(18/2) = 9`, so the Loop_Range is `{3, 4, 5, 6, 7, 8, 9}`. Each value has probability 1/7 and the mean is `(3 + 9) / 2 = 6`. For the other looped models in the grid, L0 = 3 gives `{2, 3, 4}` and L0 = 2 gives `{1, 2, 3}`.

This rule is a simplified version of the adaptive-depth idea in Fan et al. [4] and differs from their algorithm. Fan et al. train looped Transformers with an adaptive number of steps using their own learning algorithm. The rule here only draws the loop count uniformly from a fixed range around L0. It does not tie the loop count to the input and does not choose when to stop.

## 11 Repeatability

One function seeds Python `random`, NumPy and the PyTorch global generator from the same integer. The tests check, on CPU, that two models built after the same seed have bitwise equal parameters and bitwise equal final-position cross-entropy losses on the same input, and that two different seeds give at least one different parameter tensor.

Loop-count draws (section 10) and the FLOP counter's input ids (section 9) use their own `torch.Generator` objects, so drawing them does not shift the global generator. Building a model does draw its initial weights from the global generator.

Bitwise repeatability is tested on CPU only. Some GPU operations are not deterministic by default; for GPU behaviour see the PyTorch reproducibility notes at https://pytorch.org/docs/stable/notes/randomness.html. Wall-clock timings are not repeatable across runs or machines.

## 12 References

[1] Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, Sashank J. Reddi. "Reasoning with Latent Thoughts: On the Power of Looped Transformers". ICLR 2025. arXiv:2502.17416.

[2] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu. "RoFormer: Enhanced Transformer with Rotary Position Embedding". arXiv:2104.09864.

[3] Biao Zhang, Rico Sennrich. "Root Mean Square Layer Normalization". NeurIPS 2019. arXiv:1910.07467.

[4] Ying Fan, Yilun Du, Kannan Ramchandran, Kangwook Lee. "Looped Transformers for Length Generalization". ICLR 2025. arXiv:2409.15647.

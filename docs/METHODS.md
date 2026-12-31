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

The block-only count is the headline parameter number, because the total depends on the embedder. Task B models use the Pointer_Embedder (section 17), whose tables `E_src`, `E_dst` and `E_hop` hold `(64 + 64 + 12)·d = 140·d` parameters, and an output head with V = 64. Their total is:

```
total (Task B) = 140·d + k·(12·d² + 2·d) + d + 64·d
```

`count_parameters` computes the total from the model itself; the per-model values are read from the code and the run records, not typed here.

Worked example at d = 128 with the stand-in embedder in the Task B shape (`vocab_size = 64`, V = 64), computed from the formulas above. One layer has `12·128² + 2·128 = 196,864` parameters.

| Models | k | Block-only | Total (stand-in embedder) |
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

[5] Alethea Power, Yuri Burda, Harri Edwards, Igor Babuschkin, Vedant Misra. "Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets". arXiv:2201.02177.

[6] Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt. "Progress measures for grokking via mechanistic interpretability". arXiv:2301.05217.

[7] Ilya Loshchilov, Frank Hutter. "Decoupled Weight Decay Regularization". ICLR 2019. arXiv:1711.05101.

## 13 Task A: modular addition data

Task A asks for `(a + b) mod p` with `p = 113`. Power et al. [5] reported grokking on small algorithmic tasks that include modular addition, and Nanda et al. [6] studied it on addition modulo 113.

**Tokens.** Each example is the three tokens `[a, b, =]`, with `a` and `b` in `0 .. p-1`. The `=` sign is the Equals_Token with id `p` (113). The vocabulary therefore holds `p + 1 = 114` ids. The input goes through the stand-in token embedder of section 5 with `vocab_size = 114`.

**Answer.** The prediction is read at the last position (index 2), the answer position, where the Equals_Token sits. The output head has `V = p = 113` classes, one per residue. The Equals_Token is never a target.

**Dataset.** The dataset holds all `N = p² = 12,769` pairs, each once. Row i holds

```
a = i // p,   b = i % p,   label = (a + b) mod p
```

A modulus that is not an integer, is a bool, or is below 2 is rejected.

**Split.** With train fraction f, the train set holds

```
n_train = round(f · p²)
```

pairs, with Python `round` (half to even). A `torch.Generator` seeded with the run seed draws a random permutation of `0 .. p²-1`. The first `n_train` entries are the train indices and the rest are the test indices. Both index sets are sorted ascending; their order has no effect, because every training step uses the whole train set (section 14). The fraction must lie strictly between 0 and 1, and `n_train` must be neither 0 nor `p²`.

| f | n_train | n_test |
|---|---|---|
| 0.3 | 3,831 | 8,938 |
| 0.5 | 6,384 | 6,385 |

At f = 0.5, `0.5 · 12,769 = 6,384.5`, which rounds to the even value 6,384.

**Why the split depends on the seed.** The split seed is the run seed. Every model trained with seed n sees the same split, so a comparison of two models at the same seed is paired (section 15). Different seeds give different splits, so the spread over seeds includes which pairs are in the train set, not only the initial weights. The split uses its own generator, so it does not read or change the global PyTorch generator (section 11).

## 14 Task A training protocol

**Model.** `(n_layers, n_loops)` come from the model grid (section 2). The model has the token embedder of section 13, `V = p`, causal attention, and `d_model`, `n_heads` and `input_injection` from the run config. `seed_everything(seed)` (section 11) runs after the split is made and before the model is built.

**Training step.** Every step is one full-batch update on all `n_train` train examples:

1. Forward pass on all train examples.
2. Loss: the mean cross-entropy between the logits at the answer position and the labels. Positions 0 and 1 hold the inputs `a` and `b` and have nothing to predict, so they do not enter the loss. The head still computes logits at all three positions, as counted in section 8.
3. Backward pass.
4. Clip the global gradient norm to `grad_clip = 1.0`. The logged `grad_norm` is the norm before clipping.
5. One AdamW update.

**Optimizer.** `torch.optim.AdamW` (Loshchilov and Hutter [7]) with the PyTorch default betas `(0.9, 0.999)` and eps `1e-8`. There is one parameter group, so weight decay applies to every parameter, including RMSNorm weights and embedding tables. The learning rate is constant at `0.001` with no warm-up, and the weight decay is `1.0`, as fixed by the brief for Task A. No setting is tuned for Task A.

**Configs.** All five shipped configs use `d_model = 128`, `n_heads = 4`, `input_injection = true`, `p = 113`, `lr = 0.001`, `weight_decay = 1.0`, `grad_clip = 1.0` and `device = auto`.

| File | Model | Variant | f | max_steps | eval_every | stop_when_grokked | Threads |
|---|---|---|---|---|---|---|---|
| `configs/task_a_1x1.yaml` | `1x1` | `frac30` | 0.3 | 30,000 | 100 | true | 2 |
| `configs/task_a_1x6.yaml` | `1x6` | `frac30` | 0.3 | 30,000 | 100 | true | 3 |
| `configs/task_a_1x1_frac50.yaml` | `1x1` | `frac50` | 0.5 | 30,000 | 100 | true | 2 |
| `configs/task_a_1x6_frac50.yaml` | `1x6` | `frac50` | 0.5 | 30,000 | 100 | true | 3 |
| `configs/task_a_sanity.yaml` | `1x1` | `sanity` | 0.3 | 2,000 | 50 | false | 5 |

`max_steps = 30,000` is a cap, not a prediction of when grokking happens. The thread counts let the `1x1` and `1x6` runs of one seed run side by side within 5 threads.

**Eval_Points.** Train and test accuracy and loss are measured at step 0, at every multiple of `eval_every`, and at the last step. Each evaluation uses all train or all test examples, in eval mode, without gradients. Accuracy is the fraction of examples whose arg-max logit at the answer position equals the label. Loss is the mean cross-entropy at the answer position. Step 0 records the untrained model, so every curve starts from the same reference point. These values form the run history.

**Threshold_Step.** For one accuracy series, the Threshold_Step is the first Eval_Point with accuracy at least 0.99, or none. Its resolution is `eval_every`: the accuracy first reached 0.99 after the previous Eval_Point and at or before the Threshold_Step.

**Grokking_Delay.**

```
delay = test Threshold_Step - train Threshold_Step
```

when both exist, and none otherwise. A negative delay is kept as computed. The `grokked` flag is true when the test Threshold_Step exists. A run whose test accuracy never reaches 0.99 is recorded as never grokked, with no delay. Such runs are counted separately in figures, not dropped and not given a delay.

**Early stop.** With `stop_when_grokked` set, the run stops at the first Eval_Point where train and test accuracy are both at least 0.99, with stop reason `grokked`. Without it, or if that never happens, the run stops at `max_steps` with stop reason `max_steps`.

**Divergence.** If the training loss of a step is NaN or infinite, no update is applied and the run stops with stop reason `diverged`. If a train or test loss at an Eval_Point is non-finite, that point is left out of the history and the run stops with stop reason `diverged`. `steps_run` is the last step whose update was applied. The record is still written; a diverged run is a result. If the untrained model already has a non-finite loss at step 0, the run raises an error and writes no record.

**Final metrics.** The final train and test accuracy and loss are those of the last Eval_Point in the history. No checkpoint is selected.

**Test monitoring.** Task A has no validation set. Test accuracy is monitored during training in order to measure grokking, as in the grokking literature (Power et al. [5], Nanda et al. [6]), which follows accuracy on held-out pairs over training. No setting and no checkpoint is chosen from test accuracy. The one use of test accuracy inside a run is the early stop above, which ends a run once both accuracies have reached the threshold.

**Timing.** Timers use `time.perf_counter`. When the device is CUDA, `torch.cuda.synchronize` runs before every timer read, because CUDA work runs asynchronously.

- `train_seconds`: the sum over training steps.
- `eval_seconds`: the sum over train and test evaluations.
- `total_seconds`: the whole training call, including the split, model building and log writes.
- `inference_seconds_per_1000`: `1000 · (test evaluation seconds) / (test examples evaluated)`, summed over every test evaluation of the run, step 0 included.

Wall-clock values are not repeatable across runs or machines (section 11), and other work on the machine slows them (section 16).

**FLOP convention.** `forward_per_example` is the formula of section 8 with `T = 3` and `V = p`. The training estimate is

```
train_flops_estimate = 3 · forward_per_example · n_train · steps_run
```

The factor 3 counts the backward pass as twice the forward pass. This is a convention, not a measurement. It leaves out the optimizer update, the evaluation passes, and the operations listed in section 9.

**Devices and threads.** With `device = auto`, the run uses CUDA when `torch.cuda.is_available()` is true and the CPU otherwise. With `device = cuda` and no CUDA, the run script exits with code 2 before any training step. `torch.set_num_threads` is called with the `--threads` value, or the config value when `--threads` is not given; it must lie between 1 and `os.cpu_count()`.

**Repeatability.** The tests check that two CPU runs with the same config and seed, in one process, give bitwise equal per-step training losses. Runs with a different thread count or on a GPU may differ in the last bits (section 11).

## 15 Statistics

Every reported accuracy carries an interval. The three formulas below are computed by `src/looped_vs_stacked/stats.py`.

**Wilson_Interval** for one run, with `k` correct answers out of `n`, `p̂ = k/n`, and `z` the 0.975 quantile of the standard normal distribution (`scipy.stats.norm.ppf(0.975)`, about 1.96):

```
centre     = (p̂ + z²/(2n)) / (1 + z²/n)
half-width = z · sqrt(p̂(1 - p̂)/n + z²/(4n²)) / (1 + z²/n)
interval   = (centre - half-width, centre + half-width)
```

The bounds are clipped to `[0, 1]`. At `k = 0` the lower bound is exactly 0, and at `k = n` the upper bound is exactly 1. The interval is defined for `n ≥ 1` and `0 ≤ k ≤ n`. Unlike the normal approximation `p̂ ± z·sqrt(p̂(1 - p̂)/n)`, it does not collapse to a single point at 0% or 100% accuracy. The tests check that 8/10, 0/10 and 10/10 give `(0.4902, 0.9433)`, `(0.0, 0.2775)` and `(0.7225, 1.0)` to within 5e-4.

**T_Interval** for the mean of `n ≥ 2` per-seed values `x_1 .. x_n`:

```
mean ± t_{0.975, n-1} · s / sqrt(n)
s = sqrt( Σ (x_i - mean)² / (n - 1) )
```

`t_{0.975, n-1}` is `scipy.stats.t.ppf(0.975, n - 1)`: 2.776 for 5 seeds and 4.303 for 3 seeds, rounded to three decimals. The tests check that `[1, 2, 3, 4, 5]` gives mean 3.0 and `(1.0368, 4.9632)` to within 5e-4.

**Paired_Difference** of two models A and B trained with the same seeds:

```
d_i = a_i - b_i       for each seed i
```

followed by the T_Interval of `d_1 .. d_n`. The two lists must have the same length, in the same seed order. Runs of the same seed share the split (section 13) and the `seed_everything` value, so taking differences per seed removes the part of the variation that the two runs of a seed share, such as which pairs are in the train set. Models of different sizes still draw different initial weights from the same seed. An interval of the differences that excludes 0 indicates a difference between the two models at the 95% level for this set of seeds. The tests check that `a = [0.9, 0.8, 0.85, 0.95, 0.7]` and `b = [0.5, 0.6, 0.55, 0.65, 0.4]` give mean 0.3 and `(0.2122, 0.3878)` to within 5e-4.

**Which interval each report uses.**

| Quantity | Interval |
|---|---|
| Final train and test accuracy of one run (`wilson_95` in `metrics.json`) | Wilson_Interval |
| Mean over seeds, for example the mean Grokking_Delay in the Task A figure | T_Interval, drawn only when at least 2 values exist |
| Difference between two models over the same seeds (later milestones) | Paired_Difference |

The mean Grokking_Delay is taken over the seeds that grokked. Seeds that never grokked are reported as a count next to it (section 14), so that the mean is not read as covering every seed.

## 16 Run records

**Run config.** One YAML file in `configs/` describes one run. It must hold exactly these keys: `task`, `model`, `variant`, `d_model`, `n_heads`, `input_injection`, `modulus`, `train_fraction`, `lr`, `weight_decay`, `grad_clip`, `max_steps`, `eval_every`, `stop_when_grokked`, `threads` and `device`. There are no defaults: a missing key, an unknown key, a wrong type (a bool is not a number; an integer is accepted for a float key) or a value out of range is rejected with a message naming the key and the value. PyYAML reads `1e-3` as a string, so the shipped configs write the learning rate as `0.001`. The seed is not in the file; it is the `--seed` argument of `scripts/run_experiment.py`, so one config serves every seed. An invalid config or argument exits with code 2 before a model is built or a file is written.

**Metrics_File.** Each finished run writes one committed file at

```
results/task_a/<model>/<variant>/seed_<n>/metrics.json
```

with these fields:

| Field | Content |
|---|---|
| `schema_version` | Layout version, 1 |
| `task`, `model`, `variant`, `seed` | Identify the run |
| `config_path`, `config` | The config file as given on the command line, with forward slashes, and every config value |
| `environment` | `git_commit`, `git_dirty`, Python, PyTorch and NumPy versions, platform string |
| `device`, `threads` | Where the run trained and the thread count in effect |
| `parameters` | `block` and `total` counts (section 7) |
| `flops` | `forward_per_example` and `train_flops_estimate` (section 14) |
| `wall_clock` | `train_seconds`, `eval_seconds`, `total_seconds`, `inference_seconds_per_1000`, `under_load` |
| `data` | `modulus`, `train_fraction`, `n_train`, `n_test` |
| `steps_run`, `stop_reason` | Last applied step; `max_steps`, `grokked` or `diverged` (section 14) |
| `history` | `step`, `train_loss`, `train_acc`, `test_loss`, `test_acc` at every kept Eval_Point |
| `final` | Step, then for train and test: `correct`, `total`, `accuracy`, `loss`, `wilson_95` |
| `grokking` | `threshold` (0.99), `train_step`, `test_step`, `delay`, `grokked` |
| `chance_accuracy` | `1/p`, the accuracy of a uniform random guess |

`git_dirty` is true when a tracked file differs from the commit; untracked files do not count. If git cannot be read, both git fields are the string `unknown` and the run continues. A record with `git_dirty` true does not name the exact code that ran.

**Atomic write.** The JSON is written to `metrics.json.tmp` in the same directory, flushed and synced to disk, then moved onto `metrics.json` with `os.replace`, which is atomic within one directory on Windows and Linux. The temp file is removed whether or not the write succeeded, so a failed write leaves any earlier `metrics.json` unchanged. NaN and infinity are rejected, so a non-finite value cannot reach a committed record. A run that is killed leaves at most a temp file, never a partial `metrics.json`.

**Skip rule.** If the `metrics.json` of a run already exists, the run script prints a skip message naming the path, trains nothing and exits with code 0. A stale temp file does not count and is overwritten. To rerun a finished run, its `metrics.json` must be moved away first.

**under_load rule.** Every run keeps an activity marker `<logs-dir>/active/<run_name>.marker`, with `run_name = task_a_<model>_<variant>_seed<n>`. At the start, and then every 30 seconds, the run refreshes the modification time of its marker and looks at the other markers. If any other marker was refreshed less than 600 seconds ago, `under_load` becomes true and stays true for the rest of the run. The marker is deleted when the run ends, whether normally or by an exception. Markers are judged by file time, not by process id, because checking a process id with `os.kill(pid, 0)` terminates the process on Windows, and the marker of a crashed run goes stale on its own.

Limits of `under_load`:

- It sees only runs of `scripts/run_experiment.py` that use the same `<logs-dir>`. A benchmark, a test run, another program or a run with a different `--logs-dir` does not set it.
- It records whether another run was seen, not how many runs, for how long, or how many threads they used.
- A run that crashed less than 600 seconds ago still counts until its marker is 600 seconds old.
- Checks are 30 seconds apart. If another run starts and ends between two checks, this run does not see it, although the other run sees this one.

A record with `under_load` false therefore does not prove that the machine was idle. Timings from records with `under_load` true are slowed by an unknown amount.

**Train_Log.** The per-step log is written to

```
<logs-dir>/task_a/<model>/<variant>/seed_<n>/train_log.csv
```

with `<logs-dir>` defaulting to `logs`, which is git-ignored. It has one row per training step from step 1 and the columns `step`, `train_loss`, `grad_norm`, `lr`, `train_acc`, `test_acc`, `test_loss` and `elapsed_seconds`. The three evaluation columns are filled only at Eval_Points; the step-0 evaluation goes into the history only. A run that starts overwrites any earlier log at the same path. The log is for inspection; no reported number is read from it.

## 17 Task B: pointer chasing data

**Example.** One Example is built from a Path of `E + 1 = 17` distinct node ids `v_0 → v_1 → … → v_16`, drawn uniformly from the `N = 64` ids. The Path is the first 17 entries of a uniform random permutation of `0..63`, so no id repeats and no rejection step is needed. The Path has `E = 16` Edges `(v_i, v_{i+1})`. The Edges are presented in an order drawn uniformly at random per Example, one Edge per position, at positions 0 to 15. Position 16 holds the query `(s, k)`: the hop count `k` and the start node `s = v_j`, with `j` drawn uniformly from `0..16−k`. The target is `v_{j+k}`, the node reached by following the Edges `k` times from `s`.

**Hop counts.** Train_Hops are `{1, …, 6}`. In training, `k` is drawn uniformly from Train_Hops for each Example. Eval_Hops are `{1, …, 12}`; hops 7 to 12 are out of range.

**Draw order.** All random numbers of a batch come from one `torch.Generator` passed by the caller, in this order: the hop counts, the Paths, the Edge orders, then `j`. The fixed order makes batches repeatable from the seed, and sampling leaves the PyTorch global generator unchanged. A hop count below 1 or above 16, a batch size below 1 or an empty hop set raises a `ValueError` that names the value.

**Train_Stream.** Training batches are drawn on the fly from a generator seeded with the run seed. No training set is stored, so a model cannot overfit a fixed set of Examples.

**Val_Set and Test_Set.** Both hold 5,000 Examples for each hop count in Eval_Hops, 60,000 Examples per set, in blocks ordered by hop count. The Val_Set is built from seed 1,000,001 and the Test_Set from seed 2,000,002. Every Task B run uses the same two sets, so comparisons between models are paired. The two seeds are far from the run seeds 0 to 4 and the Tuning_Seed 1000.

**Val_Fast.** Val_Fast is the first 1,000 Val_Set Examples of each hop count in Train_Hops, 6,000 Examples. It is used for validation during training because a pass over it costs a tenth of a pass over the full Val_Set.

**Pointer_Embedder.** The embedder has three learned tables: `E_src` and `E_dst` with 64 rows each, and `E_hop` with 12 rows, one per hop count in Eval_Hops. An Edge `(u, v)` at positions 0 to 15 becomes `E_src[u] + E_dst[v]`. The query `(s, k)` at position 16 becomes `E_src[s] + E_hop[k − 1]`. The output has shape `(batch, 17, d)` and the embedder holds `(64 + 64 + 12)·d = 140·d` parameters. Task B models have 64 output classes and read logits at position 16 only.

**Why one Edge per position.** Putting a whole Edge in one position keeps the sequence at 17 positions, so a run is cheap enough for a CPU. It also makes each hop one lookup: the query position has to find the position whose `E_src` part matches the current node and read its `E_dst` part. The cost is a less natural input than plain text tokens, where an Edge would span several positions and a model would first have to group them. Results on this input may not carry over to text.

**Why the query is last.** Attention is causal, so only the last position sees every Edge. The Edge order is random, so position carries no information about the Path. RoPE is still applied, as in every other model of the study (section 4).

**Untrained hop rows.** Training draws `k` only from Train_Hops, so the `E_hop` rows for hops 7 to 12 receive no gradient in training. They keep their initial values, apart from the decay that AdamW applies to every parameter. Out-of-range evaluation therefore asks the model to read a hop embedding it never learned. This limits what out-of-range accuracy can show about extrapolation (H3).

## 18 Task B training and evaluation

**Loss.** The loss is cross-entropy over the 64 node ids at position 16 only. Positions 0 to 15 hold Edges and have no target, so a loss there would train the model to predict something the task does not ask for.

**Optimizer.** AdamW with weight decay 0.1, gradient-norm clipping at 1.0 and batch size 128. Every model and Variant trains for the same number of steps S (section 19) with the same batch size.

**Schedules.** Both schedules raise the learning rate linearly from 0 to its peak over the first 200 steps. `warmup_cosine` then decays it along a cosine to 0 at step S. `warmup_constant` holds it at the peak. Final and tuning runs use `warmup_cosine`. The Pilot uses `warmup_constant`, because under a cosine schedule the step at which accuracy stops rising would depend on the pilot length.

**Validation.** At every step that is a multiple of 200, and at step S, the model is evaluated on Val_Fast. The step and the in-range accuracy are appended to the run's validation curve. Val_Accuracy is the exact-match accuracy pooled over the in-range hop counts.

**Best_State.** Before training, the Best_State is a copy of the initial weights with accuracy −1, so a run that diverges before its first validation still has a defined final evaluation. When a validation result is strictly higher than every earlier result of the run, the weights are copied to the Best_State, which is kept in memory.

**Final evaluation.** When training ends, the Best_State is loaded and evaluated on the full Val_Set for every hop count in Eval_Hops. The inference wall-clock per 1,000 Examples is measured during this pass. Runs of a final or variant stage then evaluate the Best_State on the Test_Set once. Pilot and tuning runs never build or evaluate the Test_Set and write no test fields, so selection cannot touch test data.

**Divergence.** If the training loss is not finite at a step, training stops, the run is marked diverged with that step, and the final evaluation of the Best_State still runs.

**Variants.**

- `fixed`: input injection on, `L0` loops at every step.
- `random`: input injection on. Each training batch uses a loop count drawn with `loops.draw_loops(L0, generator)` from Loop_Range (section 10), using a generator owned by the run. Validation and test run at `L0` loops.
- `noinj`: input injection off (`input_injection = false`), `L0` loops at every step.

**Seeds.** Model initialization uses the global generator seeded with the run seed. The Train_Stream uses its own generator seeded with the run seed. The loop-count generator of `random` runs is seeded with the run seed plus 100,000, so loop draws do not shift the data stream. Two runs with the same seed and different models or Variants therefore see the same training batches.

**Metrics.** Each run writes, for every hop count in Eval_Hops and every evaluated set: the number correct, the number of Examples, the accuracy and the Wilson 95% interval bounds (section 15). It also writes:

- the in-range mean accuracy (mean over hops 1 to 6), the out-of-range mean accuracy (mean over hops 7 to 12) and the chance level 1/64;
- the validation curve, the step of the Best_State and its Val_Fast accuracy;
- the per-hop validation curve `val_curve_per_hop`: at every validation step, the Val_Fast accuracy of each hop count 1 to 6, taken from the same pass as the validation curve. Val_Fast holds the same number of Examples per hop, so the mean of one entry equals the matching validation curve value;
- steps to 90%: the first validation step at which Val_Fast accuracy is 0.90 or higher, or null if no step reaches 0.90;
- the diverged flag and the divergence step or null;
- the number of loss spikes. A step `t > 100` is a spike step when its training loss is more than 3 times the median of the losses at steps `t − 100` to `t − 1`. Consecutive spike steps count as one spike;
- the analytic forward FLOPs per example from `flops.formula_flops` at `T = 17` (section 8) as the primary compute measure, the training wall-clock in seconds and the inference wall-clock per 1,000 Examples;
- the learning rate, weight decay, S, warmup steps, schedule, batch size, `d`, Variant, stage and seed;
- the block-only parameter count `k·(12·d² + 2·d)` as the headline number and the total count (section 7).

Records are written through the M2 run-record code (section 16), with the same git, version, wall-clock and `under_load` fields.

## 19 Pilot, step count and stop gate

The step count S and the width `d` are fixed by the rule below, written before any Pilot run.

**Step_Cap.** For a width `d`, let `r` be the lowest per-process steps-per-second value among depth-6 models with input injection on, at width `d`, with 5 processes and 1 thread each, in the committed benchmark file `results/bench/bench_20261231T153335Z_task_b.csv`. Then

```
Step_Cap(d) = 200·⌊2400·r·0.9 / 200⌋
```

2400 seconds is the 40-minute limit for one run. The factor 0.9 reserves a tenth of that time for validation and the final evaluation. The 5 × 1 layout is the one the Pipeline uses.

**Pilot.** The Pilot trains `6x1` and `1x6` with Variant `fixed`, learning rate 1e-3, the `warmup_constant` schedule and the Tuning_Seed 1000, for

```
pilot_steps(d) = 200·⌈1.5·Step_Cap(d) / 200⌉
```

steps. Any Plateau_Step up to Step_Cap is then followed by at least half as many steps again. The Pilot runs two processes with two threads each.

**Plateau_Step.** The first validation step at which a Pilot run's Val_Fast accuracy is within 0.01 of that run's maximum Val_Fast accuracy.

**Step choice.** When the Pilot at width `d` finishes,

```
S = min(Step_Cap(d), 200·⌈1.5·max(Plateau_Steps) / 200⌉)
```

where the maximum is over the two Pilot runs.

**Width rule.** If both Pilot runs at `d = 128` have a Plateau_Step at or below Step_Cap(128), `d = 128` is chosen. Otherwise the Pilot is run again at `d = 64`, `d = 64` is chosen, and the step choice is applied at `d = 64`.

**cap_binds.** The flag is true when S equals Step_Cap and `1.5·max(Plateau_Steps)` is above Step_Cap. In that case the runs are shorter than the rule would want, and the report says so.

**Pilot outcome.** The Pilot at `d = 128` set `cap_binds` to true, so S equals Step_Cap(128) and the Task B runs are shorter than the step choice would want; the values are in `results/task_b_pilot/pilot_summary.json`.

**Stop_Gate.** The gate passes when the Wilson 95% lower bound of the `6x1` Pilot run's Best_State accuracy on the full Val_Set at `k = 1` is at least 0.25, which is 16 times the chance level 1/64. The gate uses validation data, not test data. If it fails, at most three fix attempts are made, each limited to code bugs, the learning rate within `{3e-4, 1e-3, 3e-3}` or the warmup length, with no change to the task definitions, the model grid or the metrics. The `6x1` Pilot run is repeated after each attempt. If the gate still fails, the Pipeline is not launched.

**Pilot_Summary.** `results/task_b_pilot/pilot_summary.json` holds Step_Cap, the Plateau_Step of each Pilot run, the chosen S and `d`, `cap_binds`, and the Stop_Gate result with the accuracy and both Wilson bounds. `configs/task_b.yaml` takes its `steps` and `d_model` from this file, and a test checks that the two agree.

**Diagnostic pilot.** In the Pilot both runs learned only `k = 1`. Their full Val_Set accuracies for `k = 2` to 6 stayed close to 1/16, the score of guessing one of the 16 Edge destinations (`val.per_hop` in `results/task_b_pilot/6x1/fixed_d128/seed_1000/metrics.json` and `results/task_b_pilot/1x6/fixed_d128/seed_1000/metrics.json`). The validation curve pools `k = 1` with hops 2 to 6, so its Plateau_Step measured the 1-hop gain and not multi-hop learning. The Diagnostic_Pilot checks whether hops 2 to 6 are learned with more steps before the grid runs. It trains `6x1` and `1x6` with the Pilot settings (`d = 128`, Variant `fixed`, learning rate 1e-3, `warmup_constant`, Tuning_Seed 1000, two processes with two threads each) for 12,000 steps, from `configs/task_b_pilot_long.yaml` and `configs/plans/task_b_pilot_long.yaml`. Each run also records the per-hop validation curve `val_curve_per_hop` (section 18). The Multi_Hop_Mean of one validation step is the mean Val_Fast accuracy over hops 2 to 6. The report gives, per run, the first validation step at which the Multi_Hop_Mean is above 0.25, which is 4 times the 1/16 guessing score, or "never" when no step is. Re-pick rule: with the Plateau_Step of each run computed on its `val_curve` as above,

```
proposed S = 200·⌈1.5·max(Plateau_Steps) / 200⌉
```

with no Step_Cap applied. The proposed S and a Step_Cap then go to the user, and only the values the user approves are used. The records are written under `results/pilot_long/task_b_pilot/`, and the summary with the proposed and approved values to `results/pilot_long/pilot_long_summary.json`. Nothing under `results/task_b_pilot/` changes.

## 20 Tuning protocol and run plan

**Search.** Every configuration gets the same search: one run per learning rate in `{3e-4, 1e-3, 3e-3}` with the Tuning_Seed 1000. Weight decay is fixed at 0.1 and is not searched. The tuning seed is separate from the final seeds, so selection noise does not enter the final runs.

**Selection.** For each configuration, the learning rate whose Best_State has the highest in-range Val_Accuracy on the full Val_Set is selected. On a tie the smaller learning rate is chosen. Selection never reads hops 7 to 12, because that would select on extrapolation, and never reads the Test_Set. The selected rates, weight decay 0.1, the in-range Val_Accuracy of each candidate and the Tuning_Seed are written to `results/task_b_tuning/selected_hparams.json`, computed from the tuning records only.

**Configurations.** The seven models of the grid with Variant `fixed` are tuned. `1x6` with Variant `noinj` is tuned separately, because removing input injection may change the best rate. `random` runs reuse the rate selected for `fixed` of the same model.

**Final seeds.** Final runs use seeds 0, 1, 2, 3 and 4. Every model receives the same seed values, so runs with equal seeds see the same Train_Stream and paired differences are possible (section 15).

**Stage order.** The Pipeline (`scripts/run_pipeline.py` with `configs/plans/main.yaml`) runs its stages one after another. Runs inside a Task B stage run in parallel, 5 processes with 1 thread each. The Task A stages run one process at a time, with the thread count of each config: 2 for `1x1` and 3 for `1x6`, so at most 3 threads.

| Stage | Runs | Runs in stage |
|---|---|---|
| 1 `tune_grid` | 7 models × 3 learning rates, `fixed`, seed 1000 | 21 |
| 2 `final_grid` | 7 models × 5 seeds, `fixed`, selected rates | 35 |
| 3 `variants_a` | `1x6 random` × 5 seeds at the `1x6 fixed` rate; `1x6 noinj` tuning × 3 learning rates | 5 + 3 |
| 4 `variants_b` | `1x6 noinj` × 5 seeds | 5 |
| 5 `optional_random` | `2x3 random` and `3x2 random` × 5 seeds, only with `--include-optional` | 10 |
| 6 `task_a` | the 4 Task A configs of section 14 (`1x1` and `1x6`, f = 0.3 and 0.5) × seed 0 | 4 |
| 7 `task_a_more_seeds` | the same 4 configs × seeds 1 to 4, only when named in `--stages` | 16 |

Stages 1 to 4 hold 21 + 35 + 5 + 3 + 5 = 69 Task B runs, and the optional stage adds 10. The Task A stages come after every Task B stage, so Task A never delays Task B. The default launch runs stages 1 to 4 and 6; `task_a_more_seeds` is marked not to run by default and runs only when named, so that a later launch can complete five Task A seeds. A run counts as finished when its `metrics.json` exists. A restarted Pipeline skips finished runs and reruns the others from step 0. If a run fails, the other runs of its stage finish and the Pipeline stops before the next stage.

**Single-seed Task A curves.** Task A seed-0 curves are single-seed. They must not be used for comparative claims between models until seeds 1 to 4 have run.

**Results folders.** Pilot runs go to `results/task_b_pilot/`, with variant folder `fixed_d<d>`. Tuning runs go to `results/task_b_tuning/`, with variant folder `<variant>_lr<lr>`, for example `fixed_lr1e-03`. Final and variant runs go to `results/task_b/`. Keeping the three apart means tables built from `results/task_b/` cannot include a pilot or tuning run by mistake.

## 21 Main grid aggregation and verdict rules

These rules were written and committed before the aggregator ran on any final Run of the main grid. They fix how the RQ1 and RQ4 tables, Figures 3 and 6, and the H1 and H5 verdicts are computed, so that the verdicts cannot be fitted to the results. The code is `src/looped_vs_stacked/aggregate.py` with `scripts/aggregate_results.py`, then `scripts/make_tables.py` and `scripts/make_figures.py`.

**Expected Runs.** The main grid is the `final_grid` stage of `configs/plans/main.yaml`, read through `pipeline.load_plan`: the seven models of section 2, Variant `fixed`, seeds 0 to 4. That gives 35 Expected_Runs. The aggregator holds no second list of models or seeds. A stage that is missing, has more than one group or has a role other than `final` stops the aggregation.

**Source records.** The record of an Expected_Run is

```
results/task_b/<model>/fixed/seed_<n>/metrics.json
```

with the folder from `runs.task_b_folder` with role `final`. An Expected_Run without this file is a Missing_Run. A record under `results/task_b/*/fixed/seed_*/` that is not an Expected_Run is printed as an extra Run and left out of every aggregate. The `random` and `noinj` folders of later stages are not read.

**Record checks.** The aggregator exits with code 1 and a message naming the file and the field when a record:

- is not valid JSON or lacks a field the aggregator reads;
- has a role other than `final`;
- has `hparams.input_injection` false for Variant `fixed`;
- has `test.per_hop` keys other than `"1"` to `"12"`;
- has a stored `test.in_range_mean` or `test.out_of_range_mean` that differs by more than 1e-12 from the value recomputed below.

Across the main grid, `hparams.steps`, `hparams.d_model`, `hparams.batch_size`, `hparams.warmup_steps`, `hparams.schedule` and `config.eval_per_hop` must agree. This guards against Runs from before and after a change of the step count. A mismatch exits with code 1, naming the field and each value with its files. Within one model, `parameters.block`, `parameters.total` and `flops.forward_per_example` must agree, or the aggregator exits naming the model and the field. The learning rate is recorded per Run and not checked, because each model has its own selected rate (section 20).

**Reported split.** Every RQ1 and RQ4 accuracy is test-set accuracy, read from `test.per_hop`. The learning rate and the Best_State were chosen on validation data (sections 18 and 20), and each final Run evaluates the Test_Set once. The validation accuracy per hop is kept as a column of the per-hop file and enters no table, figure or check.

**Accuracy of one Run.** With `correct_k` and `n_k` the test counts at hop count k:

```
acc_k                 = correct_k / n_k                      for k = 1..12
In_Range_Accuracy     = (1/6) · Σ_{k=1..6}  acc_k
Out_Of_Range_Accuracy = (1/6) · Σ_{k=7..12} acc_k
Gap                   = In_Range_Accuracy − Out_Of_Range_Accuracy
```

Each hop count has equal weight. The Test_Set holds 5,000 Examples per hop count (section 17), so the equal-weight mean equals the accuracy pooled over the six hop counts. Hops 7 to 12 use `E_hop` rows that receive no gradient in training (section 17), which limits what Out_Of_Range_Accuracy shows about extrapolation.

**Across seeds.** For each model, the Seed_Interval is the mean and T_Interval of section 15 (`stats.mean_t_interval`) over the present seeds. It is computed for In_Range_Accuracy, Out_Of_Range_Accuracy, Gap and `acc_k` at each k from 1 to 12. The interval of the Gap comes from the per-seed Gap values, not from the two range intervals. The number of seeds and the seed list are written next to each interval. With one present seed the mean is written and both bounds are left empty, because the T_Interval needs at least 2 values. Every per-seed value is also written on its own row, so tables and figures can show each seed.

**Paired differences.** For each Paired_Pair `(a, b)` the aggregator computes the Paired_Difference of section 15 (`stats.paired_difference`), `d_i = a_i − b_i`, over the Shared_Seeds: the seeds with a record for both models, in ascending order. It does so for In_Range_Accuracy and for Out_Of_Range_Accuracy, and writes the number of Shared_Seeds and their list. With one Shared_Seed the single difference is written with empty bounds. A pair with no Shared_Seed gets no row.

| a | b | Baseline type (section 2) |
|---|---|---|
| `1x6` | `6x1` | iso-FLOP |
| `1x6` | `1x1` | iso-param |
| `2x3` | `6x1` | iso-FLOP |
| `3x2` | `6x1` | iso-FLOP |
| `2x3` | `2x1` | iso-param |
| `3x2` | `3x1` | iso-param |

**Steps to 90%.** Steps_To_90 is the `steps_to_90` field of a record: the first validation step at which the Val_Fast in-range accuracy is 0.90 or higher, or null (section 18). Per model the aggregator writes the median Steps_To_90 over the present seeds whose value is not null, the number of those seeds, and the fraction of present seeds whose value is null. As with the Grokking_Delay (section 15), the median covers only the seeds that reached the threshold, and the count beside it shows how many did. The median of an even count can be a half step. When no seed reached 0.90 the median is empty. Per model the aggregator also writes the number of present seeds with `diverged` true and the sum of `loss_spikes` (section 18).

**Compute to reach 90%.** For one record with forward FLOPs per example F (`flops.forward_per_example`), batch size B (`hparams.batch_size`) and a Steps_To_90 that is not null:

```
Train_FLOPs_To_90 = 3 · F · B · Steps_To_90
```

The factor 3 is the convention of `train_flops_estimate` (section 14): the backward pass counts as twice the forward pass. The value leaves out validation passes, the optimizer update and the operations of section 9. Per model the median is taken over the seeds whose Steps_To_90 is not null, and is empty when there are none.

**Cost.** The headline parameter number is the block-only count `parameters.block` (section 7), with `parameters.total` beside it. The primary compute measure is the analytic `flops.forward_per_example` at T = 17 (section 8). The aggregator writes the ratio of each model's block-only count and of its forward FLOPs to those of `6x1`, left empty when no `6x1` record is present. It also writes the Seed_Interval of `wall_clock.train_seconds` and of `wall_clock.inference_seconds_per_1000`, with the number of present seeds whose `wall_clock.under_load` is true.

Under-load caveat: the Pipeline runs 5 processes with 1 thread each (section 20), so every final Run overlaps other Runs and `under_load` is expected to be true for most or all of them. Their timings are slowed by an unknown amount (section 16). Wall-clock values can be compared between models only because every model ran in the same layout. They are not comparable with the benchmark or with other machines, and they enter no hypothesis check.

**Partial results.** The aggregator can run while the grid is still running. The Coverage file lists every Expected_Run as `present` or `missing`. Every aggregate is computed from the present records only. No value is estimated, filled in or carried over for a Missing_Run, and outside the Coverage no file holds a row for one. A model with no present record has no row in the summary, paired or cost files. The script prints `Runs present: n of 35` and each Missing_Run as `missing: <model> seed <n>`, and exits with code 0. With no record present, the Coverage lists every Run as missing and the other files hold only their header rows. Each markdown table file starts with the coverage line, and each figure title names the number of present Runs.

**H1 rule.** H1 (section 1) has two parts. Both use the paired In_Range_Accuracy difference with its 95% interval `[low, high]`.

- H1a, close to `(6⊗1)`: the difference `1x6 − 6x1`. `pass` when `low ≥ −0.05`, `fail` when `high < −0.05`, `unclear` otherwise. The margin 0.05 (5 accuracy points) was fixed here, before any final result. The check is one-sided: it asks whether `(1⊗6)` falls more than 0.05 below `(6⊗1)`, so a `(1⊗6)` above `(6⊗1)` passes.
- H1b, clearly above `(1⊗1)`: the difference `1x6 − 1x1`. `pass` when `low > 0`, `fail` when `high ≤ 0`, `unclear` otherwise. "Clearly above" means the interval excludes 0.

A check whose bounds are empty, because fewer than 2 Shared_Seeds exist, is `unclear`.

**H5 rule.** H5 (section 1) has a compute part and a parameter part.

- H5a, not cheaper in compute: for each of `1x6`, `2x3` and `3x2`, the ratio of its forward FLOPs per example to that of `6x1`. `pass` when every ratio is at least 0.95, `fail` otherwise. The analytic count depends only on `k·L` (section 8), so this check confirms that the recorded FLOPs follow the formula. It does not measure a new effect.
- H5b, the advantage is parameters: `pass` when the block-only count of `1x6` is below that of `6x1` and H1a is `pass`; `fail` when H1a is `fail`; `unclear` otherwise. A parameter saving counts as an advantage only if `(1⊗6)` is also close to `(6⊗1)` in accuracy.

The paired difference of `wall_clock.train_seconds` for `1x6 − 6x1`, with its interval, is written to the hypothesis file as a `reported` value. It enters no check, because the timings are taken under load.

**Verdicts.** H1 is combined from H1a and H1b, and H5 from H5a and H5b:

| Checks | Verdict |
|---|---|
| both `pass` | `supported` |
| at least one `fail` | `not supported` |
| any other combination | `inconclusive` |
| at least one Missing_Run in the Coverage | `pending` |

The `pending` rule takes precedence: while any Run is missing, each check that can be computed from the present Runs is written, and both verdicts are `pending`. A verdict other than `pending` replaces only the `Verdict:` line of that hypothesis in section 1, with the check values copied from the hypothesis file and its file name. The hypothesis text stays unchanged.

**Output files.** The aggregator writes these files to `results/aggregated/`:

| File | One row per |
|---|---|
| `task_b_main_per_hop.csv` | Run and hop count |
| `task_b_main_per_seed.csv` | Run |
| `task_b_main_summary.csv` | model, metric and hop count |
| `task_b_main_paired.csv` | Paired_Pair and metric |
| `task_b_main_cost.csv` | model |
| `task_b_main_coverage.csv` | Expected_Run |
| `task_b_main_hypotheses.csv` | check or verdict |

The per-hop, per-seed, summary, paired and cost files hold a `chance` column with the chance level 1/64. Each file is written to a temporary file in the same folder and moved into place with `os.replace`, so a failed write leaves the earlier file unchanged. Two runs on the same records give byte-identical files.

`scripts/make_tables.py` reads only `results/aggregated/` and writes `docs/tables/rq1_accuracy.md` and `docs/tables/rq4_cost.md`. Each numeric cell is the formatted value of one CSV cell, with no arithmetic in the table script; ratios, medians and counts come from the aggregator. Every table ends with a `chance (1/64)` row. `scripts/make_figures.py` reads the same folder and writes Figure 3 to `docs/figures/task_b_accuracy_by_hop.png` and Figure 6 to `docs/figures/task_b_accuracy_vs_cost.png`.

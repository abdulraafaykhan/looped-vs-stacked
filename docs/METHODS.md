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

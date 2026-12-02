# Simplifying and improving the model: from v5 to C6

This study turned the previous model, v5, into the current one, C6, testing one change at a time.

**Result:** a simpler model, `C6_K2048_c8`, is also more accurate than v5
(`v5_K512_w103`, described on [its page](../models/v5/README.md)). It has 12% fewer parameters (65,186), one
learned vector per expert instead of two, a fixed $`\beta`$, 4 active experts per query instead of 8,
and an output that never jumps. Its validation error is 21–33% lower. It does use 4× more anchors (2,048).

**Everything here is validation data.** No test metrics were computed for any model in this study
(checked: none of the 270 development runs or the 12 new 10,000-step runs contains test metrics).

## 1. What v5 is actually doing

v5 was retrained with checkpoints (seed 0, 10,000 steps); it reproduces the stored
test results exactly. Script: `moe/diag.py`; numbers: [diagnostics.txt](../comparison/diagnostics.txt).

- **$`\beta`$ barely moves.** It ends at 80.6–84 after starting at 80, so learning it is pointless.
- **The learned routing does most of the work.** In the score $`\ell_j`$, the query–key part varies about 6× more across the 8 neighbours than the distance part. The highest-weighted expert is not the nearest one for 70% of points. Removing the routing after training makes the error 20× worse.
- **The output jumps.** The 8th neighbour still carries 6.6% of the weight on average, so $`\hat f`$ jumps wherever the set of 8 nearest anchors changes: median 0.00015, and 0.0016 or more for the worst 10% of crossings, which is larger than the average error. These are real discontinuities: when the step shrinks tenfold, the big jumps stay exactly as large, on all six shapes.
- **Gradients are fine:** mean $`\big|\|\nabla \hat f\| - 1\big|`$ near the surface is 0.134 (same-size MLP: 0.149).
- **Inference is about 8–9× slower than the same-size MLP** on one CPU thread.

## 2. Simplifications: what can go and what must stay

Validation, 3,000 steps, one change at a time from v5. Numbers are changes in error,
so negative is better. The reference's three seeds differ by about 5%, so smaller changes are noise.
Source: [study_validation_3000steps.txt](study_validation_3000steps.txt).

| Change | Variant | Near-surface | Overall | Verdict |
|---|---|---|---|---|
| Fix $`\beta = 80`$ instead of learning it | `S4_fixbeta` | −3% | −4% | ✅ drop it |
| 4 neighbours instead of 8 | `S5_k4` | −4% | 0% | ✅ simplify; ~40% faster training |
| Random anchors instead of FPS | `S6_random` | +7% | +5% | ❌ keep FPS |
| Correction network gets only $`[x-p_j;\,c_j]`$ | `S3_offsetcode` | +24% | +21% | ❌ keep $`p_j, n_j`$ as inputs |
| Drop the query–key routing | `S1_noqk` | +25% | +22% | ❌ keep routing |
| Same, with the freed parameters in a wider network | `I2_noqk_w143` | +11% | +9% | ❌ width doesn't replace routing |
| Drop the tangent-plane term | `S2_notangent` | +35% | +41% | ❌ keep it: the handout's core idea pays off |

Two related checks: the continuity fix (below) applied to v5 costs nothing
(`I3_qk_shifted`: −4% / −2%), and a cosine learning-rate schedule *alone* made v5's
near-surface error worse (`L1_cosine`: +21% / +4%).

## 3. Improvements, applied one after another

| Step | Variant | Params | Near-surface | Overall |
|---|---|---|---|---|
| 4 neighbours + fixed $`\beta`$ | `C1_k4_fixb` | 73,946 | −4% | −3% |
| + one vector per expert (key $`= W c_j`$) | `C2_tied` | 58,074 | 0% | 0% |
| + continuity fix | `C3_tied_shift` | 58,074 | −7% | −3% |
| + cosine learning-rate decay (a training change) | `C4_tied_shift_cos` | 58,074 | −10% | −13% |
| + 1,024 anchors | `C5_tied_shift_cos_K1024` | 66,266 | −25% | −25% |
| **2,048 anchors, 8-number codes** | **`C6_K2048_c8`** | **65,186** | **−29%** | **−28%** |

## 4. The new model (C6, now the current model)

C6 has its own page with results and pictures: [models/c6](../models/c6/README.md).

```math
\hat f(x)=\sum_{j\in\mathcal N(x)} a_j(x)\Big[n_j^\top(x-p_j)+r_\psi\big([\,x-p_j;\ p_j;\ n_j;\ c_j\,]\big)\Big]
```

```math
w_j(x)=\exp\!\Big(\frac{q_\phi(x)^\top W c_j}{\tau}\Big)\Big(e^{-\beta d_j(x)^2}-e^{-\beta d_{(5)}(x)^2}\Big),
\qquad
a_j(x)=\frac{w_j(x)}{\sum_{l\in\mathcal N(x)}w_l(x)}
```

Changes from [v5](../models/v5/README.md):

- $`K = 2048`$ FPS anchors.
- $`\mathcal N(x)`$: the **4** nearest anchors (was 8).
- $`d_{(5)}(x)`$: distance from $`x`$ to its 5th-nearest anchor, the closest one *not* used.
- $`w_j(x)`$: the unnormalised weight of expert $`j`$; dividing by the sum gives $`a_j(x)`$.
- $`c_j \in \mathbb{R}^8`$: the only learned vector per expert. Its key is $`W c_j`$, where $`W \in \mathbb{R}^{32\times 8}`$ is one learned matrix shared by all experts, replacing 2,048 separate keys.
- $`\beta = 80`$, fixed.

Unchanged: $`p_j`$, $`n_j`$, $`q_\phi`$, $`\tau = 1`$, and $`r_\psi`$ (width 103, now 17 inputs).
In the code, both exponentials are computed relative to the nearest anchor and the largest routing
score for numerical stability; the normalisation cancels those common factors.

**Why it can't jump.** As anchor $`j`$ drifts out of the nearest 4, $`d_j(x)`$ approaches
$`d_{(5)}(x)`$, so its distance factor shrinks to exactly 0 before it is swapped out. The routing
factor can scale a weight up or down, but it can't make that zero nonzero. This still fits the
handout's "attention score renormalised by a learnable function of distance": the distance function
just reaches zero at the edge of the neighbourhood.

**Parameters (65,186):** correction network 34,094; query network 14,452; codes 2,048 × 8 = 16,384; $`W`$ 256.

**Training:** as before, except the learning rate decays on a cosine schedule from step $`t = 0`$ to $`T`$:

```math
\eta_t = 10^{-5} + \tfrac12\,\big(10^{-3}-10^{-5}\big)\,\big(1+\cos(\pi t/T)\big)
```

## 5. How C6 holds up (validation only)

**3 seeds, 3,000 steps** ([c6_three_seeds.txt](../comparison/c6_three_seeds.txt)): near-surface error 0.00176 vs. 0.00260 for
v5 (−33%), overall 0.00162 vs. 0.00230 (−30%). Better in all 18 shape-seed pairs, and
less seed-to-seed spread.

**10,000 steps, seed 0** ([confirm_10k_validation.txt](../comparison/confirm_10k_validation.txt)):

| Model | Params | Near-surface | Overall |
|---|---|---|---|
| Same-size MLP, constant learning rate | 74k | 0.00226 | 0.00242 |
| Same-size MLP, cosine learning rate | 74k | 0.00178 | 0.00166 |
| v5 | 74k | 0.00154 | 0.00138 |
| **C6** | **65k** | **0.00121** | **0.00100** |

**Diagnostics** ([diagnostics.txt](../comparison/diagnostics.txt)):

- **No jumps.** Where neighbours change, the median change over a tiny step is 0.000002, the same as at random points. The 2% of crossings that change by more than 0.0001 shrink tenfold when the step does (ratio 0.11), so they are steep but continuous slopes; in v5 the ratio is 1.00.
- **Training is 23% faster** than v5 (133 s vs. 173 s per 10,000-step run).

## 6. Caveats

- **The baseline needs the same schedule.** With a cosine schedule the plain MLP improves a lot: v5's lead shrinks from 32–43% to 13–17%, while C6 still leads by 32–40%. The earlier "roughly halves the error" claim was against the constant-learning-rate MLP.
- **Gradient quality slipped slightly.** Near-surface $`\big|\|\nabla \hat f\| - 1\big|`$ is 0.157 for C6 vs. 0.134 for v5 (MLPs: 0.149 constant, 0.136 cosine). A few neighbourhood edges have steep but continuous transitions; squaring the distance factor should smooth them.
- **Inference is still about 9× slower than the MLP on CPU.** Brute-force search over 2,048 anchors now costs about as much as the experts save; a grid or k-d tree for the neighbour search is the fix. GPU timing hasn't been measured.

## 7. Next steps

1. **Confirm C6 on test data** with the cosine-trained MLP as the baseline: the six dev shapes, plus the six held-out candidates that have never been used (`paths.HELDOUT_FRESH`):

   ```bash
   moe/run_final.sh C6_K2048_c8 B0_wide_cosine
   SHAPES="416683 130030 472190 161093 1273630 136639" moe/run_heldout.sh C6_K2048_c8 B0_wide_cosine v5_K512_w103
   ```

2. **Stronger baselines**, e.g. an MLP with Fourier-feature inputs, before claiming improvement over neural SDFs in general.
3. **Faster neighbour search** (uniform grid or k-d tree) and a GPU timing study.
4. **Smoother cut-off** (square the distance factor) to recover gradient quality.

# v5: the previous model

v5 (variant `v5_K512_w103` in `moe/train_dev.py`) was the model before C6, and it is the only one
evaluated on test data so far. It has been replaced by the current model, [C6](../c6/README.md),
which is simpler and more accurate on validation data. The [study](../../experiments/simplification_study.md)
shows how C6 came out of v5.

In one sentence: each query point blends the distance estimates of its 8 nearest *experts*, which sit on the surface.

## 0. Notation

- $`x \in \mathbb{R}^3`$: a query point.
- $`\Omega`$: the solid object; $`S = \partial\Omega`$: its surface (a closed triangle mesh).
- $`f_S(x) = \sigma(x)\,\min_{y \in S}\|x-y\|`$: the true signed distance, where $`y`$ ranges over surface points and $`\sigma(x) = -1`$ inside $`\Omega`$, $`+1`$ outside.
- $`\hat f(x)`$: the model's prediction of $`f_S(x)`$.
- Each shape is centred and scaled so its longest side is 1.6 (it fits in $`[-0.8, 0.8]^3`$). Query points come from $`[-1,1]^3`$.

## 1. Anchors (fixed, computed once per shape)

- **Candidate pool** $`\{(y_i, \nu_i)\}_{i=1}^{M}`$ with $`M = 8192`$: points $`y_i`$ sampled uniformly over the surface area, each with the outward unit normal $`\nu_i`$ of its triangle. This is the same pool the team's baselines use.
- **Farthest-point sampling (FPS)** picks $`K = 512`$ of them. Start from a seeded random index $`i_1`$, then repeatedly add the candidate farthest from everything already chosen:

```math
i_{t+1} = \arg\max_{1\le i\le M}\ \min_{1\le s\le t}\ \|y_i - y_{i_s}\|, \qquad t = 1, \dots, K-1.
```

- **Anchor $`j`$** ($`j = 1, \dots, K`$): position $`p_j = y_{i_j}`$ and outward unit normal $`n_j = \nu_{i_j}`$. These are stored, not learned.

## 2. Routing: only the nearest experts are used

- $`d_j(x) = \|x - p_j\|`$: distance from the query to anchor $`j`$.
- $`\mathcal{N}(x)`$: the 8 anchors with the smallest $`d_j(x)`$. Only these experts are evaluated for $`x`$; the other 504 are skipped.

## 3. Experts

Expert $`j`$'s estimate of the signed distance at $`x`$:

```math
e_j(x) = \underbrace{n_j^\top (x - p_j)}_{\text{tangent plane}} + \underbrace{r_\psi\big([\,x - p_j;\ p_j;\ n_j;\ c_j\,]\big)}_{\text{learned correction}}
```

- $`n_j^\top(x-p_j)`$: signed distance from $`x`$ to the tangent plane at $`p_j`$. Since $`f_S(p_j) = 0`$ and $`\nabla f_S(p_j) = n_j`$, this is the first-order Taylor approximation of $`f_S`$ around $`p_j`$.
- $`c_j \in \mathbb{R}^{16}`$: a learned **code** for expert $`j`$, initialised to zero. It lets one shared network behave differently for each expert.
- $`[a;\,b;\,\dots]`$: the vectors stacked into one; here $`3+3+3+16 = 25`$ numbers.
- $`r_\psi : \mathbb{R}^{25} \to \mathbb{R}`$: one **correction network** shared by all experts (4 hidden ReLU layers of width 103), with parameters $`\psi`$. It learns what the tangent plane gets wrong, such as curvature and edges.

## 4. Attention weights

For each neighbour $`j \in \mathcal{N}(x)`$, a score (logit) and the softmax over the neighbours:

```math
\ell_j(x) = \frac{q_\phi(x)^\top k_j}{\tau} - \beta\, d_j(x)^2,
\qquad
a_j(x) = \begin{cases} \dfrac{\exp \ell_j(x)}{\sum_{l \in \mathcal{N}(x)} \exp \ell_l(x)} & j \in \mathcal{N}(x), \\ 0 & \text{otherwise.} \end{cases}
```

- $`q_\phi : \mathbb{R}^3 \to \mathbb{R}^{32}`$: **query network** (2 hidden ReLU layers of width 103), with parameters $`\phi`$.
- $`k_j \in \mathbb{R}^{32}`$: learned **key** of expert $`j`$, initialised from $`\mathcal{N}(0, I/32)`$.
- $`\tau = 1`$: temperature.
- $`\beta = \log(1 + e^{\rho}) > 0`$: learned **distance-penalty strength**. The raw parameter $`\rho`$ starts at the value that gives $`\beta = 80`$.
- The weights satisfy $`a_j(x) \ge 0`$ and $`\sum_j a_j(x) = 1`$.

Equivalently, each attention score $`\exp\big(q_\phi(x)^\top k_j/\tau\big)`$ is multiplied by a learned function of distance, $`g_\beta(d) = e^{-\beta d^2}`$, and set to zero beyond the 8th neighbour. That is the handout's "modulated" attention, made sparse.

## 5. Output

```math
\hat f(x) = \sum_{j \in \mathcal{N}(x)} a_j(x)\, e_j(x)
```

This is the handout's eq. (2) with $`\mathrm{MLP}_j(x) = r_\psi([\,x - p_j;\ p_j;\ n_j;\ c_j\,])`$: one shared MLP conditioned on each expert's context, which the handout explicitly allows.

## 6. Parameters: 73,947 trainable

| Component | Parameters | Share |
|---|---|---|
| Correction network $`r_\psi`$ | 34,918 | 47% |
| Keys $`k_j`$ (512 × 32) | 16,384 | 22% |
| Query network $`q_\phi`$ | 14,452 | 20% |
| Codes $`c_j`$ (512 × 16) | 8,192 | 11% |
| $`\rho`$ (for $`\beta`$) | 1 | — |

Plus fixed geometry: 512 anchor positions and normals. For comparison, the team's dense MoE (B1) has 74,145 parameters and the same-size plain MLP (width 156) has 74,257.

## 7. Training (per shape; same protocol as the team's baselines)

- **Data:** 65,536 training pairs $`(x_b, s_b)`$ with $`s_b = f_S(x_b)`$. Half of the $`x_b`$ are uniform in $`[-1,1]^3`$; a quarter are surface points plus Gaussian noise with standard deviation 0.02, and a quarter with 0.10. Validation (8,192) and test (16,384) sets are drawn the same way, independently.
- **Loss:** mean absolute error over a batch of $`B = 512`$ pairs,

```math
\mathcal{L}(\theta) = \frac{1}{B}\sum_{b=1}^{B} \big|\hat f_\theta(x_b) - s_b\big|, \qquad \theta = \{\phi,\ \psi,\ \{k_j\},\ \{c_j\},\ \rho\}.
```

- **Optimiser:** Adam with a constant learning rate of $`10^{-3}`$, 10,000 steps. Validation error is checked every 250 steps and the best checkpoint is kept.

## 8. Cost per query

Find the 8 nearest anchors (brute force over 512 in this code; $`O(\log K)`$ with a k-d tree), then 1 pass of $`q_\phi`$ and 8 passes of $`r_\psi`$. That's about 4× the arithmetic of the same-size plain MLP. Measured on one CPU thread: training takes 162 s vs. 40 s per run, and inference runs at roughly 70–80k vs. 600k queries per second. The team's dense MoE needs 64 passes of its correction network per query.

## 9. How it differs from the team's B1

Six changes: (1) attention restricted to the 8 nearest anchors; (2) a strong learned distance penalty ($`\beta`$ starting at 80); (3) FPS instead of random anchors; (4) $`K`$ raised from 64 to 512, affordable because of (1); (5) a learned code per expert; (6) width 128 → 103 so the total matches B1's parameter count.

## 10. Results

Test points, 10,000 steps, 3 seeds, averaged over shapes. Near-surface means $`|f_S(x)| \le 0.05`$.
Source: [final_test_dev_shapes.txt](../../comparison/final_test_dev_shapes.txt) and [final_test_heldout_shapes.txt](../../comparison/final_test_heldout_shapes.txt).

| Model | Params | Dev shapes: MAE / near-surface | Unseen shapes: MAE / near-surface |
|---|---|---|---|
| Plain MLP (B0) | 50k | 0.00259 / 0.00257 | 0.00228 / 0.00214 |
| Plain MLP, width 156 | 74k | 0.00251 / 0.00240 | 0.00223 / 0.00198 |
| Team's dense MoE (B1, their reported numbers) | 74k | 0.00237 / 0.00270 | — |
| **Local MoE (this model)** | **74k** | **0.00137 / 0.00154** | **0.00103 / 0.00120** |

The unseen shapes are six Thingi10K meshes chosen by `scripts/select_heldout.py` and never used during development. This model wins on all 12 shapes.

> **Caveat: these baselines use a constant learning rate.** With a cosine learning-rate decay, the same-size MLP improves a lot, and this model's lead over it shrinks to 13–17% (validation, 10,000 steps, seed 0; [confirm_10k_validation.txt](../../comparison/confirm_10k_validation.txt)). Every model in a comparison should get the same schedule. See the [simplification study](../../experiments/simplification_study.md).

## 11. Why it works

- **It's a partition of unity.** Because $`a_j \ge 0`$ and $`\sum_j a_j = 1`$, $`\hat f(x)`$ is a weighted average of local distance estimates. That's the structure of classical partition-of-unity implicit surfaces (MPU; Ohtake et al., SIGGRAPH 2003), here with learned local estimates and learned blending.
- **Tangent planes are only used where they're accurate.** On smooth parts, the tangent-plane error near anchor $`j`$ is about $`\tfrac12 \kappa_j\, d_j(x)^2`$, where $`\kappa_j`$ is the surface curvature near $`p_j`$. The distance penalty makes close experts dominate, and the spacing between anchors shrinks like $`1/\sqrt{K}`$.
- **Capacity is local.** Code $`c_j`$ only affects $`\hat f`$ near $`p_j`$, so training can fix one region without disturbing the rest. In a plain MLP, every weight affects every point. Local latent-code SDFs (e.g. DeepLS; Chabra et al., ECCV 2020) use the same idea on a regular grid; here the codes sit on adaptively chosen surface points.

## Known weak spots

Measured in the [simplification study](../../experiments/simplification_study.md), which led to C6:

- The output jumps where the set of 8 nearest anchors changes, because the 8th neighbour still carries about 6.6% of the weight.
- Most weights are decided by the learned routing ($`q_\phi(x)^\top k_j`$), not by distance.
- $`\beta`$ barely moves from its starting value of 80.

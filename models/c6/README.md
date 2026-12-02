# C6: the recommended model

C6 is a local mixture-of-experts signed distance function. 2,048 *experts* sit at points spread over
the shape's surface, and each query point blends the estimates of its 4 nearest ones. An expert's
estimate is the tangent plane at its point plus a small learned correction. The blending weights fall
to exactly zero at the edge of each neighbourhood, so the predicted distance field has no jumps.

With 65k parameters it beats the earlier mixture-of-experts model and same-size plain MLPs, including
one trained with the same learning-rate schedule. It came out of a one-change-at-a-time study of the
earlier model ([simplification study](../../docs/simplification_study.md)) and has been checked on
validation data only so far.

| Model | Params | Near-surface error | Overall error | Chamfer distance | F-score at 0.01 |
|---|---|---|---|---|---|
| **C6** | **65,186** | **0.00121** | **0.00100** | **0.00122** | **0.987** |
| Current model (`v5_K512_w103`) | 73,947 | 0.00154 | 0.00138 | 0.00170 | 0.979 |
| Plain MLP with cosine learning rate | 74,257 | 0.00178 | 0.00166 | 0.00183 | 0.964 |
| Plain MLP | 74,257 | 0.00226 | 0.00242 | 0.00241 | 0.964 |

Averages over the six development shapes after 10,000 training steps, seed 0. The errors are mean
absolute differences between predicted and true signed distance on validation points (near-surface:
within 0.05 of the surface). Chamfer distance and F-score compare the surface each model generates
with the true one (lower and higher are better).

![C6's generated surface on each of the six development shapes, coloured by distance to the true surface](figures/overview.png)

## The model

**Notation.**

- $`x \in \mathbb{R}^3`$: a query point in $`[-1,1]^3`$. Each shape is centred and scaled so its longest side is 1.6.
- $`f_S(x)`$: the true signed distance to the shape's surface $`S`$, negative inside; $`\hat f(x)`$: C6's prediction of it.

**Anchors (fixed, computed once per shape).** From 8,192 points sampled evenly over the surface,
farthest-point sampling picks $`K = 2048`$ that are spread out as evenly as possible. Anchor $`j`$
has position $`p_j`$ and outward unit normal $`n_j`$; both are stored, not learned.

- $`d_j(x) = \|x - p_j\|`$: distance from the query to anchor $`j`$.
- $`\mathcal N(x)`$: the 4 anchors with the smallest $`d_j(x)`$. Only their experts are evaluated.
- $`d_{(5)}(x)`$: distance to the 5th-nearest anchor, the closest one not used.

**Experts.** Expert $`j`$'s estimate of the signed distance at $`x`$:

```math
e_j(x) = \underbrace{n_j^\top (x - p_j)}_{\text{tangent plane}} + \underbrace{r_\psi\big([\,x - p_j;\ p_j;\ n_j;\ c_j\,]\big)}_{\text{learned correction}}
```

- $`n_j^\top(x - p_j)`$: signed distance from $`x`$ to the tangent plane at $`p_j`$, the first-order Taylor approximation of $`f_S`$ around $`p_j`$.
- $`c_j \in \mathbb{R}^8`$: a learned code, the only learned vector per expert (initialised to zero).
- $`[a;\,b;\,\dots]`$: the vectors stacked into one, here $`3 + 3 + 3 + 8 = 17`$ numbers.
- $`r_\psi : \mathbb{R}^{17} \to \mathbb{R}`$: one correction network shared by all experts, with 4 hidden ReLU layers of width 103 and parameters $`\psi`$.

**Blending weights.** For each neighbour $`j \in \mathcal N(x)`$:

```math
w_j(x) = \underbrace{\exp\!\Big(\frac{q_\phi(x)^\top W c_j}{\tau}\Big)}_{\text{routing}}\ \underbrace{\Big(e^{-\beta d_j(x)^2} - e^{-\beta d_{(5)}(x)^2}\Big)}_{\text{distance}},
\qquad
a_j(x) = \frac{w_j(x)}{\sum_{l \in \mathcal N(x)} w_l(x)}
```

- $`q_\phi : \mathbb{R}^3 \to \mathbb{R}^{32}`$: query network with 2 hidden ReLU layers of width 103 and parameters $`\phi`$.
- $`W \in \mathbb{R}^{32 \times 8}`$: one learned matrix shared by all experts; $`W c_j`$ is expert $`j`$'s key.
- $`\tau = 1`$: temperature. $`\beta = 80`$: distance-penalty strength, fixed.
- $`a_j(x) \ge 0`$ and the four weights sum to 1.

**Output.**

```math
\hat f(x) = \sum_{j \in \mathcal N(x)} a_j(x)\, e_j(x)
```

**Why it has no jumps.** As anchor $`j`$ drifts out of the nearest four, $`d_j(x)`$ approaches
$`d_{(5)}(x)`$, so its distance factor shrinks to exactly 0 before it is swapped for the next anchor.
The routing factor can scale a weight up or down, but it can't make that zero nonzero. In the code,
both exponentials are computed relative to the nearest anchor and the largest routing score for
numerical stability; the normalisation cancels those common factors.

### Parameters: 65,186

| Component | Parameters |
|---|---|
| Correction network $`r_\psi`$ | 34,094 |
| Codes $`c_j`$ (2,048 × 8) | 16,384 |
| Query network $`q_\phi`$ | 14,452 |
| Key matrix $`W`$ (32 × 8) | 256 |

Plus fixed geometry: 2,048 anchor positions and normals.

### Training

Each shape gets its own model, trained with the same protocol as the team's baselines:

- **Data:** 65,536 training pairs $`(x_b, s_b)`$ with $`s_b = f_S(x_b)`$. Half the points are uniform in $`[-1,1]^3`$, a quarter are surface points plus Gaussian noise with standard deviation 0.02, and a quarter with 0.10. Validation (8,192) and test (16,384) sets are drawn the same way, independently.
- **Loss:** mean absolute error over a batch of $`B = 512`$ pairs, $`\mathcal L = \frac1B \sum_b |\hat f(x_b) - s_b|`$.
- **Optimiser:** Adam for $`T = 10{,}000`$ steps, with the learning rate decaying on a cosine schedule from $`10^{-3}`$ to $`10^{-5}`$:

```math
\eta_t = 10^{-5} + \tfrac12\,\big(10^{-3} - 10^{-5}\big)\,\big(1 + \cos(\pi t / T)\big), \qquad t = 0, \dots, T
```

- Validation error is checked every 250 steps and the best checkpoint is kept.

## Results (validation only)

**Three seeds, 3,000 steps** ([c6_three_seeds.txt](../../results/c6_three_seeds.txt)): near-surface
error 0.00176 vs. 0.00260 for the current model (33% lower), overall 0.00162 vs. 0.00230 (30% lower).
C6 is better in all 18 shape-seed pairs, with less spread between seeds.

**Generated surfaces, per shape** ([surface_metrics.txt](../../results/surface_metrics.txt)), after
10,000 steps, seed 0:

| Shape | Chamfer distance | F-score at 0.01 | F-score at 0.005 | 95th-percentile distance |
|---|---|---|---|---|
| FIBIAC computer | 0.00089 | 0.993 | 0.960 | 0.0046 |
| MotorBoat V8 | 0.00038 | 1.000 | 0.996 | 0.0023 |
| Noisemaker | 0.00107 | 0.998 | 0.961 | 0.0053 |
| Advent calendar | 0.00065 | 0.999 | 0.991 | 0.0022 |
| Toyota 22RE engine | 0.00225 | 0.954 | 0.859 | 0.0112 |
| Rocket engine | 0.00205 | 0.980 | 0.886 | 0.0085 |
| **Average** | **0.00122** | **0.987** | **0.942** | **0.0057** |

C6 has the lowest Chamfer distance and the highest F-score of the four models on every shape.

**Diagnostics** ([diagnostics.txt](../../results/diagnostics.txt)):

- **No jumps.** Where the set of neighbours changes, the median change over a tiny step is 0.000002, the same as at random points. The 2% of crossings that change by more than 0.0001 shrink tenfold when the step does (ratio 0.11), so they are steep but continuous; in the current model the ratio is 1.00.
- **Training is 23% faster** than the current model: 133 s vs. 173 s per 10,000-step run.

### Each shape: the true surface and C6's

![FIBIAC computer](figures/surfaces_69880.png)
![MotorBoat V8](figures/surfaces_51808.png)
![Noisemaker](figures/surfaces_400237.png)
![Advent calendar](figures/surfaces_105414.png)
![Toyota 22RE engine](figures/surfaces_1036318.png)
![Rocket engine](figures/surfaces_96779.png)

## Known weak spots

- **No test-set numbers yet.** Everything above is validation data, which also guided the design.
- **Gradient quality slipped slightly.** Near the surface, $`\big|\|\nabla \hat f\| - 1\big|`$ averages 0.157 for C6 vs. 0.134 for the current model. A few neighbourhood edges have steep but continuous transitions; squaring the distance factor should smooth them.
- **Inference is about 8–9× slower than the plain MLP on CPU.** The brute-force search over 2,048 anchors now costs about as much as the experts save; a grid or k-d tree would fix that. GPU speed hasn't been measured.

## Running it

C6 is the `C6_K2048_c8` variant of the shared code: the `LocalMoE` class in
[moe/local_moe.py](../../moe/local_moe.py) with these settings from
[moe/train_dev.py](../../moe/train_dev.py):

```python
anchors="fps", n_anchors=2048, k_top=4, base="tangent", residual_input="raw_code", code_dim=8,
keys="code", weighting="shifted", beta_init=80.0, learn_beta=False, width=103, lr_schedule="cosine"
```

From the repo root, after the setup in the [main README](../../README.md#setup):

```bash
# One run: shape 69880, seed 0, 10,000 steps; writes validation error (add --test for test error)
python moe/train_dev.py 69880 C6_K2048_c8 0 10000 c6_69880.json --save c6_69880.pt

# Test protocol: 3 seeds on the six dev shapes, then the six shapes never used so far
moe/run_final.sh C6_K2048_c8
SHAPES="416683 130030 472190 161093 1273630 136639" moe/run_heldout.sh C6_K2048_c8

# Saved weights on the dev shapes, the surfaces extracted from them, then this page's pictures
moe/run_diag.sh C6_K2048_c8
moe/run_surfaces.sh
python moe/surface_eval.py --reuse-metrics --no-figures --model-figures c6 models/c6/figures
```

## Next steps

1. Confirm C6 on test data, with the cosine-trained MLP as the baseline (the commands above).
2. A stronger baseline, such as an MLP with Fourier-feature inputs.
3. Faster neighbour search (uniform grid or k-d tree) and a GPU timing study.
4. A smoother cut-off (square the distance factor) to recover gradient quality.

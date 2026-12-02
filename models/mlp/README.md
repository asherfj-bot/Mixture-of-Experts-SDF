# The plain MLP baselines

A plain neural SDF: one MLP maps a query point $`x \in \mathbb{R}^3`$ straight to its predicted
signed distance $`\hat f(x)`$, with no experts and no surface geometry as input. It is the team's
`CoordinateMLP`: 4 hidden ReLU layers of the same width and a linear output. These are the models the
project sets out to beat.

| Variant | Width | Params | Learning rate | Role |
|---|---|---|---|---|
| `B0_mlp` | 128 | 50,177 | constant $`10^{-3}`$ | The team's baseline (B0) |
| `B0_wide` | 156 | 74,257 | constant $`10^{-3}`$ | Same size as v5, to compare at equal parameter counts |
| `B0_wide_cosine` | 156 | 74,257 | cosine, $`10^{-3}`$ to $`10^{-5}`$ | Same schedule as C6: the fairest baseline |

Training is the same protocol as every other model in the repo: per shape, mean absolute error on
batches of 512, Adam for 10,000 steps, best validation checkpoint kept (see
[C6's page](../c6/README.md#training) for the data).

## Results

**Test** ([final_test_dev_shapes.txt](../../comparison/final_test_dev_shapes.txt),
[final_test_heldout_shapes.txt](../../comparison/final_test_heldout_shapes.txt)): 10,000 steps,
3 seeds, averaged over shapes, overall / near-surface error.

| Model | Dev shapes | Unseen shapes |
|---|---|---|
| `B0_mlp` | 0.00259 / 0.00257 | 0.00228 / 0.00214 |
| `B0_wide` | 0.00251 / 0.00240 | 0.00223 / 0.00198 |
| v5, for reference | 0.00137 / 0.00154 | 0.00103 / 0.00120 |

**Validation, 10,000 steps, seed 0** ([confirm_10k_validation.txt](../../comparison/confirm_10k_validation.txt))
and the generated surfaces ([surface_metrics.txt](../../comparison/surface_metrics.txt)):

| Model | Near-surface error | Overall error | Chamfer distance | F-score at 0.01 |
|---|---|---|---|---|
| `B0_wide` | 0.00226 | 0.00242 | 0.00241 | 0.964 |
| `B0_wide_cosine` | 0.00178 | 0.00166 | 0.00183 | 0.964 |
| C6, for reference | 0.00121 | 0.00100 | 0.00122 | 0.987 |

## What to take from them

- **The learning-rate schedule matters a lot.** The cosine schedule cuts the MLP's near-surface error by 21% and its overall error by 31%. Comparisons that give the MLP a constant rate overstate the other models' lead, so C6 is compared against `B0_wide_cosine`.
- **The MLP is fast.** It answers about 650,000 queries per second on one CPU thread, about 9× more than C6 ([diagnostics.txt](../../comparison/diagnostics.txt)).
- **Its surfaces are the least accurate.** The constant-rate MLP's generated surfaces are the farthest from the true ones of the four models; in the [comparison pictures](../../comparison/README.md#generated-surfaces) the error shows up most along sharp edges.

## Running them

```bash
python moe/train_dev.py 69880 B0_wide_cosine 0 10000 mlp_69880.json   # one shape, seed 0, validation error
moe/run_final.sh B0_wide_cosine                                       # test protocol: 3 seeds, six dev shapes
```

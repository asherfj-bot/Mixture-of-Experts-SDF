# Comparing the models

The four models compared here are C6 (the current model, [page](../models/c6/README.md)), v5 (the
previous model, [page](../models/v5/README.md)) and two same-size plain MLPs ([page](../models/mlp/README.md)).

Errors are mean absolute signed-distance errors in normalised units (each shape scaled so its longest
side is 1.6). "Near-surface" means test or validation points with |true SDF| ≤ 0.05.

## Summary tables

Each table is produced by a script in `moe/` reading the run files in [runs/](../runs). The tables
from the study, `dev_all_variants_3000steps.txt` and `study_validation_3000steps.txt`, are in
[experiments/](../experiments/README.md).

| File | Contents | Command |
|---|---|---|
| `final_test_dev_shapes.txt` | v5 vs. MLPs and the team's B1: test, 10k steps, 3 seeds, 6 dev shapes | `python moe/summarize_final.py` |
| `final_test_heldout_shapes.txt` | Same on 6 unseen shapes | `python moe/summarize_heldout.py` |
| `c6_three_seeds.txt` | C6 vs. v5 over 3 seeds | `python moe/compare_seeds.py` |
| `confirm_10k_validation.txt` | 10k-step validation: MLPs, v5, C6 | `python moe/compare_10k.py B0_wide_cosine C6_K2048_c8` |
| `diagnostics.txt` | Routing, jumps, gradient norms, speed | `python moe/diag.py v5_K512_w103 B0_wide B0_wide_cosine C6_K2048_c8` |
| `surface_metrics.txt` | Each model's generated surface vs. the true mesh: Chamfer, F-score, normals, HD95, MMD² | `moe/run_surfaces.sh` |

`summarize_final.py` also reads the team's reported results from their repo (`SDF_BASELINE`).
`diag.py` and `run_surfaces.sh` need the saved checkpoints, which are not in git: rerun `moe/run_diag.sh` first.

## Generated surfaces

`moe/run_surfaces.sh` extracts each model's surface, the set of points where its predicted distance
is 0, with marching cubes on a 192³ grid over $`[-1,1]^3`$ (spacing 0.0105). It uses the seed-0,
10k-step checkpoints on the six dev shapes and compares each surface with the true mesh:

- **Chamfer distance**: the mean distance from points on one surface to the other surface, averaged
  over both directions. 20,000 points spread evenly over each surface, measured to the other surface
  itself rather than to its points.
- **F-score at 0.01**: the harmonic mean of the share of generated points within 0.01 of the true
  surface and the share of true points within 0.01 of the generated one.
- **MMD²**: unbiased squared maximum mean discrepancy between 8,192 points on each surface, with a
  Gaussian kernel of width 0.02, averaged over 3 draws. It is centred on 0 for a perfect surface, so
  it can dip just below 0. The shaded band is two standard deviations of that average when both point
  sets come from the true surface: inside it, a model can't be told apart from the true surface.

`surface_metrics.txt` also has the F-score at 0.005, normal agreement and the 95th-percentile distance.

![Chamfer distance, F-score and MMD² for each model on each shape](figures/surface_metrics.png)

C6's surface is the closest on every shape by both Chamfer distance and F-score (on the Advent
calendar all four F-scores are within 0.001), and its MMD² is inside the noise band on 4 of the 6
shapes; the other models manage 1 or 2. v5 has the highest MMD² on the Noisemaker even though its Chamfer
distance there beats both MLPs.

In the pictures below, grey is the true surface and each model's surface is coloured by its distance
to the true one; the colour scale stops at 0.005.

![FIBIAC computer](figures/surfaces_69880.png)
![MotorBoat V8](figures/surfaces_51808.png)
![Noisemaker](figures/surfaces_400237.png)
![Advent calendar](figures/surfaces_105414.png)
![Toyota 22RE engine](figures/surfaces_1036318.png)
![Rocket engine](figures/surfaces_96779.png)

## Run files

One JSON per training run, in the top-level [runs/](../runs) folder:

| Folder | Naming | What |
|---|---|---|
| `dev/` | `VARIANT_SHAPE_sSEED_nSTEPS.json` | Development runs: validation metrics only |
| `final/` | `VARIANT_SHAPE_sSEED.json` | 10k steps, test metrics, dev shapes |
| `heldout/` | `VARIANT_SHAPE_sSEED.json` | 10k steps, test metrics, unseen shapes |
| `diag/` | `VARIANT_SHAPE.json`, `diag_VARIANT.json` | 10k steps, seed 0, weights saved locally; per-shape diagnostics |
| `recon/` | `VARIANT_SHAPE.json` | Facts about each extracted surface (grid, faces, time); the `.ply` meshes stay local |
| `surface/` | `metrics.json` | Surface metrics for every shape and model; `surface_eval.py --reuse-metrics --no-figures` redraws the chart from it |

Each run file records the variant, shape, seed, steps, best step, parameter count, training seconds,
validation metrics (`mae`, `near_mae`, `far_mae`, `sign_acc`), test metrics when computed, and the
learned or fixed $`\beta`$.

Timings come from a 2-core cloud CPU running two trainings at a time, so compare them only with each other.

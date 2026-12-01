# Results

Errors are mean absolute signed-distance errors in normalised units (each shape scaled so its longest
side is 1.6). "Near-surface" means test or validation points with |true SDF| ≤ 0.05.

## Summary tables

Each table is produced by a script in `moe/` reading the run files below.

| File | Contents | Command |
|---|---|---|
| `final_test_dev_shapes.txt` | Current model vs. MLPs and the team's B1: test, 10k steps, 3 seeds, 6 dev shapes | `python moe/summarize_final.py` |
| `final_test_heldout_shapes.txt` | Same on 6 unseen shapes | `python moe/summarize_heldout.py` |
| `dev_all_variants_3000steps.txt` | Every development variant vs. the plain MLP (validation, 3k steps) | `python moe/summarize.py 3000` |
| `study_validation_3000steps.txt` | Simplification study vs. the current model, with the seed noise band | `python moe/summarize_round.py` |
| `c6_three_seeds.txt` | C6 vs. the current model over 3 seeds | `python moe/compare_seeds.py` |
| `confirm_10k_validation.txt` | 10k-step validation: MLPs, current model, C6 | `python moe/compare_10k.py B0_wide_cosine C6_K2048_c8` |
| `diagnostics.txt` | Routing, jumps, gradient norms, speed | `python moe/diag.py v5_K512_w103 B0_wide B0_wide_cosine C6_K2048_c8` |

`summarize_final.py` also reads the team's reported results from their repo (`SDF_BASELINE`).
`diag.py` needs the saved checkpoints, which are not in git: rerun `moe/run_diag.sh` first.

## Run files

One JSON per training run:

| Folder | Naming | What |
|---|---|---|
| `runs/dev/` | `VARIANT_SHAPE_sSEED_nSTEPS.json` | Development runs: validation metrics only |
| `runs/final/` | `VARIANT_SHAPE_sSEED.json` | 10k steps, test metrics, dev shapes |
| `runs/heldout/` | `VARIANT_SHAPE_sSEED.json` | 10k steps, test metrics, unseen shapes |
| `runs/diag/` | `VARIANT_SHAPE.json`, `diag_VARIANT.json` | 10k steps, seed 0, weights saved locally; per-shape diagnostics |

Each run file records the variant, shape, seed, steps, best step, parameter count, training seconds,
validation metrics (`mae`, `near_mae`, `far_mae`, `sign_acc`), test metrics when computed, and the
learned or fixed $`\beta`$.

Timings come from a 2-core cloud CPU running two trainings at a time, so compare them only with each other.

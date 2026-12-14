# Experiments

The development studies below track the variants from the first local mixture of experts to v5
and C6 using validation data. The [model write-ups](../models) report the finished models’ test
results. The separate integration study includes its own held-out comparisons.

| File | What it is |
|---|---|
| [simplification_study.md](simplification_study.md) | The study that turned v5 into C6, one change at a time, with diagnostics and caveats |
| [study_validation_3000steps.txt](study_validation_3000steps.txt) | The study's numbers: each change's effect on v5's error, with the seed noise band |
| [dev_all_variants_3000steps.txt](dev_all_variants_3000steps.txt) | Every variant ever trained, against the team's plain MLP |
| [exploration/](exploration) | Checks done before any training: curvature-based experts, anchor selection methods |
| [C6–sparse integration](c6_sparse_integration/README.md) | Indexed sparse hybrid, controlled training comparisons, continuity, surface reconstruction, stability and QK analysis |

The run files behind both tables are in [runs/dev/](../runs/dev). Each table is rebuilt from them by
`python moe/summarize_round.py` and `python moe/summarize.py 3000`.

## The variant families

Every variant is a named entry in `VARIANTS` in [moe/train_dev.py](../moe/train_dev.py).

| Variants | What was tried | Outcome |
|---|---|---|
| `v1_*` | The first local mixture of experts (8 nearest experts, tangent-plane experts), then one change each: number of neighbours, anchor count, routing, $`\beta`$, per-expert codes, random or spectral anchors | More anchors, a strong distance penalty ($`\beta = 80`$) and per-expert codes helped; dropping the routing hurt most |
| `v2`–`v4` | Quadric (Taubin) experts instead of tangent planes, and local instead of raw inputs to the correction network | Tangent planes with raw inputs stayed |
| `v5_*` | The round-2 winners combined, then sweeps of anchor count and network width | `v5_K512_w103` became v5 |
| `S1`–`S6` | One simplification each, removed from v5 | Fixing $`\beta`$ and using 4 neighbours cost nothing; the tangent plane and learned routing are essential |
| `I1`–`I3`, `L1` | One improvement each, added to v5 | The continuity fix cost nothing; a cosine schedule alone made v5 worse at 3,000 steps |
| `C1`–`C6` | A cumulative chain: each step keeps the one before | `C6_K2048_c8` became C6, the current model |

## Reading the tables

- **Errors** are mean absolute differences between predicted and true signed distance, averaged over the six development shapes; lower is better. Near-surface counts points within 0.05 of the surface.
- **3,000 steps** is a quick screen, not the full 10,000-step budget, so these numbers are higher than the finished models' and should only be compared with each other.
- **Noise:** retraining v5 with other seeds moves its error by about 5%, so a change smaller than ±5% is noise.
- **Won:** the number of shapes, out of 6, where the variant beat the comparison model.

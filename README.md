# Mixture-of-Experts SDF

Local mixture-of-experts signed distance fields for Data Mining Project 2, evaluated on Thingi10K.
The goal is a model that beats a plain neural SDF, an MLP of the same size.

## The current model: C6

C6 places 2,048 experts on the shape's surface. Each query point blends the estimates of its 4
nearest experts, each a tangent plane plus a small learned correction, and the blending weights fall
to exactly zero at the edge of the neighbourhood, so the distance field has no jumps.

**[models/c6](models/c6/README.md)** has the full model page: the math with every term defined, the
settings, the results, pictures of each shape and how to run it.

| Model | Params | Near-surface error | Overall error | Chamfer distance | F-score at 0.01 |
|---|---|---|---|---|---|
| **C6 (current model)** | **65,186** | **0.00121** | **0.00100** | **0.00122** | **0.987** |
| v5 (previous model) | 73,947 | 0.00154 | 0.00138 | 0.00170 | 0.979 |
| Plain MLP with cosine learning rate | 74,257 | 0.00178 | 0.00166 | 0.00183 | 0.964 |
| Plain MLP | 74,257 | 0.00226 | 0.00242 | 0.00241 | 0.964 |

Validation data, averaged over the six development shapes after 10,000 training steps (seed 0).
The errors compare predicted and true signed distance; Chamfer distance and F-score compare each
model's generated surface with the true one. C6 has not been run on test data yet.

![C6's generated surface on each of the six development shapes, coloured by distance to the true surface](models/c6/figures/overview.png)

## The repo, by model

| Folder | Contents |
|---|---|
| [models/c6](models/c6/README.md) | **C6, the current model**: page, results and pictures |
| [models/v5](models/v5/README.md) | v5, the previous model, with its test results |
| [models/mlp](models/mlp/README.md) | The plain MLP baselines |
| [experiments](experiments/README.md) | The study that turned v5 into C6, and the earlier versions v1 to v5 |
| [comparison](comparison/README.md) | Tables and charts comparing the models, with what each file means |
| `runs/` | One JSON file per training run, which the scripts read |
| `moe/` | Shared code for every model: the model class, training, evaluation, table scripts |
| `scripts/` | Downloading the meshes and building the datasets |

## All results

Mean absolute SDF error (normalised units), averaged over shapes. Near-surface: $`|f_S(x)| \le 0.05`$,
where $`f_S(x)`$ is the true signed distance at query point $`x`$.

| Model | Params | Near-surface | Overall | Data |
|---|---|---|---|---|
| Plain MLP, width 156 | 74k | 0.00240 | 0.00251 | test, 6 dev shapes, 3 seeds |
| v5 (previous model) | 74k | 0.00154 | 0.00137 | test, 6 dev shapes, 3 seeds |
| v5, 6 unseen shapes | 74k | 0.00120 | 0.00103 | test, 3 seeds |
| Plain MLP with cosine learning rate | 74k | 0.00178 | 0.00166 | validation, 10k steps, seed 0 |
| v5 | 74k | 0.00154 | 0.00138 | validation, 10k steps, seed 0 |
| **C6 (current model)** | **65k** | **0.00121** | **0.00100** | validation, 10k steps, seed 0 |

The plain MLP improves a lot with a cosine learning rate, so comparisons should give every model the
same schedule (details in the [study](experiments/simplification_study.md)).

### Generated surfaces

Each model's surface (where its predicted distance is 0, extracted with marching cubes at 192³)
compared with the true mesh, averaged over the six dev shapes (seed 0, 10k steps):

| Model | Chamfer distance ↓ | F-score at 0.01 ↑ | MMD² ×10⁻⁴ ↓ |
|---|---|---|---|
| Plain MLP | 0.00241 | 0.964 | 0.370 |
| Plain MLP with cosine learning rate | 0.00183 | 0.964 | 0.346 |
| v5 (previous model) | 0.00170 | 0.979 | 0.392 |
| **C6 (current model)** | **0.00122** | **0.987** | **0.096** |

Charts for every shape, pictures comparing all four models and the metric definitions are in
[comparison/README.md](comparison/README.md#generated-surfaces).

## Setup

```bash
git clone https://github.com/asherfj-bot/Mixture-of-Experts-SDF.git
git clone https://github.com/njr2149-dev/sdf-mixture-of-experts.git   # team repo: data loading, FPS, baselines
cd Mixture-of-Experts-SDF
python -m venv .venv && source .venv/bin/activate
pip install torch numpy scipy trimesh==5.2.0 rtree==1.4.1
pip install scikit-image==0.26.0 point-cloud-utils==0.34.0 matplotlib   # only for the surface pictures
```

The code imports the team's `sdf_baseline` package from `../sdf-mixture-of-experts/baseline`. If the
team repo is somewhere else, set `SDF_BASELINE` to its `baseline/` folder. Other locations
(`SDF_DATA_ROOT`, `SDF_RUNS`) are documented in [moe/paths.py](moe/paths.py).

## Data

Meshes, datasets and model weights are not in git. Rebuild them with:

```bash
scripts/fetch_meshes.sh                     # 18 STL files (~17 MB) from the Thingi10K dataset on Hugging Face
python scripts/prepare_datasets.py dev      # -> data/thingi10k_dev_v1/  (team's exact settings, seed 2026)
python scripts/prepare_datasets.py heldout  # -> data/heldout_v1/        (12 unseen candidates)
```

The rebuilt dev datasets match the ones behind the team's baseline numbers. `scripts/select_heldout.py`
re-derives the held-out shapes from the Thingi10K metadata.

## Running

```bash
python moe/train_dev.py 69880 C6_K2048_c8 0 3000 out.json   # one shape, validation metrics
moe/run_jobs.sh 3000 C6_K2048_c8:0                           # all six dev shapes (validation)
python moe/summarize_round.py                                # compare with v5, as in the study
moe/run_final.sh C6_K2048_c8                                 # final protocol: 10k steps, 3 seeds, TEST metrics
moe/run_surfaces.sh                                          # surface pictures and metrics (after run_diag.sh)
```

Every model is a named variant in `VARIANTS` in [moe/train_dev.py](moe/train_dev.py):

| Variant | What it is |
|---|---|
| `B0_mlp` | Team's plain MLP (width 128, 50k parameters) |
| `B0_wide`, `B0_wide_cosine` | Same-size plain MLP (width 156, 74k), constant or cosine learning rate |
| `v5_K512_w103` | v5, the previous model ([models/v5](models/v5/README.md)) |
| `C6_K2048_c8` | **C6, the current model** ([models/c6](models/c6/README.md)) |
| `S*`, `I*`, `L1_*`, `C*` | One-change ablations and the improvement chain from the [study](experiments/README.md) |
| `v1_*` … `v5_*` | Earlier development variants ([experiments](experiments/README.md)) |

Development runs only ever compute validation metrics. Test metrics come from `run_final.sh` and
`run_heldout.sh`, run once a recipe is frozen.

## Layout

| Path | Contents |
|---|---|
| `models/c6/` | **C6, the current model**: page and pictures |
| `models/v5/` | v5, the previous model |
| `models/mlp/` | The plain MLP baselines |
| `experiments/` | The simplification study, the tables of every variant, and early no-training checks |
| `comparison/` | Summary tables, the surface-metrics chart and pictures comparing all four models |
| `runs/` | One JSON per training run: `dev/`, `final/`, `heldout/`, `diag/`, `recon/`, `surface/` |
| `moe/local_moe.py` | The model class (`LocalMoE`) and per-anchor geometry; C6 and v5 are settings of it |
| `moe/anchors.py` | Anchor selection: random, FPS, spectral clustering, k-DPP |
| `moe/train_dev.py` | Training and evaluation (the team's protocol) and all variants |
| `moe/diag.py` | Diagnostics: routing, jumps, gradient norms, speed |
| `moe/reconstruct.py`, `moe/surface_eval.py` | Surface extraction (marching cubes); surface metrics and pictures |
| `moe/summarize*.py`, `moe/compare_*.py` | Summary tables |
| `moe/run_*.sh` | Batch runners |
| `scripts/` | Mesh download, dataset preparation, held-out selection |

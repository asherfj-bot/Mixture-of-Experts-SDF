# Mixture-of-Experts SDF

Local mixture-of-experts signed distance fields for Data Mining Project 2, evaluated on Thingi10K.

Each query point blends the estimates of a few nearby *experts* anchored on the surface. Each expert
is a tangent plane plus a learned correction, as in the project handout's eq. (2):
$`\hat f(x) = \sum_j a_j(x)\,\big[n_j^\top(x-p_j) + \mathrm{MLP}_j(x)\big]`$.

| Document | Contents |
|---|---|
| [docs/model.md](docs/model.md) | The current model with all math, parameters, training and test results |
| [docs/simplification_study.md](docs/simplification_study.md) | Diagnostics, ablations, and the simpler recommended model (C6) |
| [results/README.md](results/README.md) | What every results file is and which script makes it |

## Results so far

Mean absolute SDF error (normalised units), averaged over shapes. Near-surface: $`|f_S(x)| \le 0.05`$.

| Model | Params | Near-surface | Overall | Data |
|---|---|---|---|---|
| Plain MLP, width 156 | 74k | 0.00240 | 0.00251 | test, 6 dev shapes, 3 seeds |
| Current model (`v5_K512_w103`) | 74k | 0.00154 | 0.00137 | test, 6 dev shapes, 3 seeds |
| Current model, 6 unseen shapes | 74k | 0.00120 | 0.00103 | test, 3 seeds |
| Plain MLP with cosine learning rate | 74k | 0.00178 | 0.00166 | validation, 10k steps, seed 0 |
| Current model | 74k | 0.00154 | 0.00138 | validation, 10k steps, seed 0 |
| **Recommended model (`C6_K2048_c8`)** | **65k** | **0.00121** | **0.00100** | validation, 10k steps, seed 0 |

C6 has not been run on test data yet. The plain MLP improves a lot with a cosine learning rate, so
comparisons should give every model the same schedule (details in the study).

### Generated surfaces

Each model's surface (where its predicted distance is 0, extracted with marching cubes at 192³)
compared with the true mesh, averaged over the six dev shapes (seed 0, 10k steps):

| Model | Chamfer distance ↓ | F-score at 0.01 ↑ | MMD² ×10⁻⁴ ↓ |
|---|---|---|---|
| Plain MLP | 0.00241 | 0.964 | 0.370 |
| Plain MLP with cosine learning rate | 0.00183 | 0.964 | 0.346 |
| Current model | 0.00170 | 0.979 | 0.392 |
| **Recommended model (C6)** | **0.00122** | **0.987** | **0.096** |

![The MotorBoat V8 part: the true surface, then each model's surface coloured by its distance to the true one](results/figures/surfaces_51808.png)

Charts for every shape, pictures of all six shapes and the metric definitions are in
[results/README.md](results/README.md#generated-surfaces).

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
python moe/summarize_round.py                                # compare with the current model
moe/run_final.sh C6_K2048_c8                                 # final protocol: 10k steps, 3 seeds, TEST metrics
moe/run_surfaces.sh                                          # surface pictures and metrics (after run_diag.sh)
```

Every model is a named variant in `VARIANTS` in [moe/train_dev.py](moe/train_dev.py):

| Variant | What it is |
|---|---|
| `B0_mlp` | Team's plain MLP (width 128, 50k parameters) |
| `B0_wide`, `B0_wide_cosine` | Same-size plain MLP (width 156, 74k), constant or cosine learning rate |
| `v5_K512_w103` | Current model ([docs/model.md](docs/model.md)) |
| `C6_K2048_c8` | Recommended simplified model ([docs/simplification_study.md](docs/simplification_study.md)) |
| `S*`, `I*`, `L1_*`, `C*` | One-change ablations and the improvement chain from the study |
| `v1_*` … `v5_*` | Earlier development variants |

Development runs only ever compute validation metrics. Test metrics come from `run_final.sh` and
`run_heldout.sh`, run once a recipe is frozen.

## Layout

| Path | Contents |
|---|---|
| `moe/local_moe.py` | The model (`LocalMoE`) and per-anchor geometry |
| `moe/anchors.py` | Anchor selection: random, FPS, spectral clustering, k-DPP |
| `moe/train_dev.py` | Training and evaluation (the team's protocol) and all variants |
| `moe/diag.py` | Diagnostics: routing, jumps, gradient norms, speed |
| `moe/reconstruct.py`, `moe/surface_eval.py` | Surface extraction (marching cubes); surface metrics and pictures |
| `moe/summarize*.py`, `moe/compare_*.py` | Summary tables |
| `moe/run_*.sh` | Batch runners |
| `scripts/` | Mesh download, dataset preparation, held-out selection |
| `scripts/exploration/` | Early no-training checks (curvature experts, anchor methods) |
| `results/` | Summary tables and one JSON per training run |
| `results/figures/` | Surface pictures and the surface-metrics chart |
| `docs/` | Write-ups |

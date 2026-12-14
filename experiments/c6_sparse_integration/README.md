# C6-style boundary-aware routing in a sparse learned SDF

This study transfers **Asher’s shifted geometric weighting** into **Nate’s indexed sparse learned router**. The goal is to retain a small active set as the anchor bank grows while reducing prediction jumps when an anchor enters or leaves that set. The contribution here is the hybrid implementation, controlled comparisons, boundary and surface evaluation, numerical stabilization, and analysis of learned content scores.

The strongest result is a reduction in typical expert-switching jumps. The original hybrid also exposed rare numeric failures. Stable weighting removed the measured weight invariant violations without materially changing held-out MAE, but steep local transitions and elevated autograd Eikonal error remained. Surface reconstruction showed mixed results.

## What was transferred

| Component | Asher’s original C6 | Nate’s original sparse learned router | This study |
|---|---|---|---|
| Anchor lookup | Dense distance scan, four active sites and the fifth as cutoff | Exact indexed retrieval, four active sites in this protocol | Same index as the sparse router, retrieving a fifth site only for the shifted arm |
| Geometry and content | Shifted exponential distance factor, fixed beta 80, learned query and projected per-anchor codes | Inverse squared distance and learned 32-dimensional keys, combined in softmax | Replace the sparse geometry factor with C6’s shifted factor, keeping the sparse queries and learned keys |
| Expert values | Tangent plane plus shared correction with per-anchor codes | Tangent plane plus a shared spline residual using offset, center, and normal | Reuse the sparse expert values and training protocol |
| Training | C6’s own compact bank and cosine schedule | Fixed-update benchmark with validation-MAE checkpoint selection | Controlled fixed-update runs with Adam at a constant learning rate |

See [Asher’s C6 write-up](../../models/c6/README.md) and the [local integration code](../../moe/mia_experiments/routing.py). The bank name `c6` in the reports means the **2,048-site FPS bank**. Every arm in the controlled comparison uses sparse learned-router expert values.

## Protocol and scaling

All fitted comparisons here use Thingi10K mesh **69880**, training seed **0**, one CPU thread, **four** active experts, batch size **512**, Adam at **0.001**, and minibatch SDF L1 loss. Data preparation uses seed **2026**. The anchor-selection ablation uses selection seed **0**. The controlled compact run uses FPS seed **2026**. The registered large banks start with the same 8,192 prepared sites ordered by FPS, then add nested area-sampled sites from the raw mesh with face normals. Changing from compact to a large bank changes site composition as well as count.

The [synthetic scaling script](../../moe/mia_experiments/speed.py) varies bank size from 128 to 4,096 at four active experts, varies active experts from 2 to 32 at 2,048 sites, and times brute-force top-five lookup separately, all on 2,000 synthetic queries. No stdout timing table from that sweep was saved with the study outputs. The reproducible timing evidence below comes from the saved run reports. Dense lookup scans every anchor per query, while indexed retrieval avoids materializing that full distance matrix. Active expert evaluation stays fixed at four, but key storage and index costs still grow with the bank.

| Anchors | Learned parameters | Anchor bank bytes | Sparse / shifted training seconds, 20k | Shifted / stable inference ms, including lookup |
|---:|---:|---:|---:|---:|
| 2,048 | 139,373 | 311,296 | — | — |
| 32,768 | 1,122,413 | 4,980,736 | 85.1 / 86.2 | 58.0 / 58.4 |
| 131,072 | 4,268,141 | 19,922,944 | 175.9 / 197.5 | 135.3 / 136.6 |

Inference is the median of nine warmed timings on 8,192 validation queries, one CPU thread. Forward-only stable overhead was 9.6% and 4.7% at 32k and 131k. With exact retrieval included it was 0.74% and 0.93%. These are local measurements. Training seconds exclude setup and validation time. Anchor bank bytes count centers, normals, and keys, without optimizer state or the retrieval index.

## Anchor selection and controlled training results

At 2,048 sites and 2,000 updates, the sparse random/FPS comparison gave test field MAE **0.002775 / 0.002645**, near-surface MAE **0.002347 / 0.002065**, and RMSE **0.005388 / 0.004500**. The [coverage figure](figures/anchor_coverage_69880_k2048.png) separates candidate-pool coverage from independent surface samples. FPS reduced test field MAE by about 4.7% in this single-seed ablation. Its bank seed differs from that of the controlled compact arms. See the [anchor-selection report](results/anchor_selection.json).

The 2,000-update pilot is a 2×2 over 2,048 and 32,768 anchors and sparse versus shifted routing. It evaluates the final update. The 20,000-update pilot instead uses 32,768 and 131,072 anchors. It runs the full budget, checks validation MAE every 250 updates, picks the first lowest-MAE checkpoint, and also reports the final checkpoint.

| Anchors | Routing | 2k final field MAE | 20k selected step | 20k selected field MAE | 20k final field MAE |
|---:|---|---:|---:|---:|---:|
| 2,048 | Sparse | 0.002329 | — | — | — |
| 2,048 | Shifted, beta 80 | 0.002390 | — | — | — |
| 32,768 | Sparse | 0.001814 | 17,500 | 0.000580 | 0.000719 |
| 32,768 | Shifted, beta 80 | 0.001540 | 17,250 | 0.000624 | 0.000635 |
| 131,072 | Sparse | — | 15,750 | 0.000544 | 0.000529 |
| 131,072 | Shifted, beta 80 | — | 17,250 | 0.000518 | 0.000613 |

Shifted routing worsened 2k field MAE at the compact bank and worsened 20k best-validation field MAE at 32k. At 131k the shifted best-validation checkpoint had the lowest field MAE, but its final update was worse than the sparse final update. Compare identical checkpoint policies when interpreting the routing effect. See the [complete training table](results/combo_69880_steps2000_vs_20000.csv), [per-arm metadata](results/training_runs.json), and [2k parameter/MAE figure](figures/combo_69880_steps2000_params_vs_mae.png).

## Continuity, gradients, and surfaces

All four 20k best-validation checkpoints reproduced every saved field metric before evaluation. The boundary study projects validation queries onto fourth/fifth-site bisectors and verifies the isolated rank exchange by exact indexed retrieval on both sides at every separation. It uses the same retained locations and FP32 probe coordinates for both routers within each bank. There were 6,241 valid locations at 32k and 5,946 at 131k. Coincident and multiple cutoff ties are excluded. Sparse p95 stays nearly flat as separation decreases, while legacy shifted p95 falls by roughly three orders of magnitude across the probe range. The [log-log continuity plot](figures/diagnostics_69880_continuity.png) also shows that rare shifted outliers keep the mean from following the same trend.

| Anchors | Routing | Switch gap p95 at 2e-7 | Eikonal MAE, AD / FD | Chamfer L1 | F-score, points / triangles |
|---:|---|---:|---:|---:|---:|
| 32,768 | Sparse | 2.21e-3 | 0.0143 / 0.0887 | 0.021819 | 0.1462 / 0.9798 |
| 32,768 | Shifted | 5.27e-7 | 0.0729 / 0.0758 | 0.021645 | 0.1514 / 0.9778 |
| 131,072 | Sparse | 1.31e-3 | 0.0116 / 0.0673 | 0.021804 | 0.1334 / 0.9807 |
| 131,072 | Shifted | 3.58e-7 | 0.0511 / 0.0432 | 0.021785 | 0.1355 / 0.9791 |

Eikonal error is mean absolute deviation of the gradient norm from one on 8,192 validation queries. Autograd differentiates the selected branch. Central differences use step `1e-4` and refresh retrieval at each perturbation, so a stencil may cross a switch. Shifted routing worsened within-branch Eikonal MAE and the one-sided gradient difference, while improving finite-difference Eikonal MAE. Prediction continuity does not imply gradient continuity.

The team reconstruction methods used a `64³` marching-cubes grid on `[-1, 1]³`, 4,096 surface samples, fixed seeds, and threshold `0.01` in normalized units. All four reconstructions were watertight and clear of the grid bounds. Shifted routing slightly improved point-sample Chamfer and point-sample F-score at both bank sizes, but its triangle-distance F-score fell in both cases. The two protocols use different distance targets. See the [diagnostics table](results/diagnostics_69880.csv) and [full diagnostics report](results/diagnostics_69880.json) for seeds, precision, recall, HD95, and directional triangle distances. Stable shifted weighting and QK normalization were not evaluated for surface reconstruction.

## Numerical instability and the stable formulation

In the largest legacy FP32 failures, exact retrieval assigned a positive fourth-to-fifth squared-distance gap of roughly `2–4e-9`, while subtracting separately rounded squared distances yielded zero or `-1.19e-7`. The geometry error could give an active expert a negative weight. Exponential cancellation contributed in some probes, but changing only the exponential subtraction to `expm1` left gaps of 0.609 and 0.0460 in the two worst examples. Correcting geometry on those probes reduced the gaps to 0.000653 and 0.00689.

The original `1e-12` denominator floor caused a separate same-coordinate branch mismatch in FP64. An outgoing expert could set the maximum learned score even when its geometric weight vanished. Swapping it rescaled the remaining numerator and denominator terms, but did not rescale the fixed floor.

The stable router computes `gap_j = dot(c5 - cj, c5 + cj - 2x)` in FP64. The geometric factor is `exp(-beta * (dj² - d1²)) * -expm1(-beta * gap_j)`. The implementation adds the log of that factor to the content score and normalizes jointly with softmax. Exactly tied experts receive zero weight. An all-zero geometric neighborhood raises an error, since the normalized mixture is undefined there. Positive gaps keep their derivative. At an exact tie autograd uses the masked branch convention.

| Anchors | Legacy / stable failed boundaries at 2e-7 | Legacy / stable same-point FP64 maximum | Legacy / stable finite-step maximum at 2e-7 |
|---:|---:|---:|---:|
| 32,768 | 341 / 0 | 3.17e-5 / 2.20e-10 | 0.812 / 0.0178 |
| 131,072 | 399 / 0 | 1.50e-3 / 6.41e-11 | 0.0460 / 0.0938 |

A boundary failed if an endpoint had a negative or nonfinite weight or a weight sum error above `1e-5`. Stable had zero failures at all four standard separations, and maximum weight sum error below `5e-8`. The stable 131k finite-step maximum **increased**. At that location the legacy FP32 geometry rounded both outgoing weights to zero, masking a steep transition. Refinement with fresh FP64 retrieval reached a gap of `7.07e-5` at separation `2e-12`. Held-out field MAE changed by less than `1e-10` and Eikonal error remained close to the legacy shifted values. See the [stability comparison](results/stability_69880.csv), [replays](results/stability_69880.json), and [updated continuity plot](figures/stability_69880_continuity.png).

## Content scores and pending QK experiment

On the 32k and 131k stable shifted checkpoints, the top 1% boundary-gap endpoints had median content-logit ranges of **12.06 / 10.37**, compared with **3.77 / 3.17** on ordinary held-out queries. Median effective expert count fell from **1.80 / 1.94** to **1.45 / 1.62**, using inverse summed squared weights. Held-out logit range correlated with autograd Eikonal error (Spearman **0.34 / 0.43**). Query norm alone had little association with crossing gap. These results are observational and the worst subset is selected by gap. See the [QK report](results/qk_analysis_69880.json) and [attention plot](figures/qk_analysis_69880.png).

The local checkouts and available Git refs confirmed original dot-product scoring at fixed temperature 1.0. They did not establish the team member’s exact QK normalization or tuned temperature behind the reported improvements. The pending factorial pilot uses L2-normalized queries and keys and fixes the denominator temperature at 1.0 as a controlled setting. A matched backward sanity check verified identical initial state dictionaries, finite gradients, and in-memory checkpoint round trips for all four arms. A synthetic cutoff check verified finite derivatives into the positive side. This is an implementation check. No QK training result is available.

The study is limited to one mesh and one training seed. Charted crossings sample nondegenerate boundaries near projected validation queries. The tests do not prove global continuity, gradient continuity, or behavior at all-anchor ties. Surface scores are resolution- and sampling-dependent and have no uncertainty estimates. Future comparisons should repeat across seeds and meshes, check reconstruction at multiple grid resolutions, and measure the QK/routing interaction before any temperature tuning.

## Reproduction

Run from the root of Asher’s checkout. Use the team-authorized sibling checkout of Nate’s repository at revision `488f1220f9056ccfcff3dad54c586758cb1345ec`, or set `SDF_BASELINE` to the `baseline/` directory of an equivalent checkout. The experiment package imports the reference code in place. No copy of that code is included here. The recorded environment used macOS arm64, Python 3.11.4, PyTorch 2.15.0, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, Trimesh 5.2.0, scikit-image 0.26.0 and Rtree 1.4.1. Follow the [repository setup](../../README.md#setup) for package installation. Set `MPLCONFIGDIR` to a writable location if needed.

Use the original prepared archive and mesh when reproducing checkpoint metrics. The archived input SHA-256 values are recorded in the [training metadata](results/training_runs.json). A fresh checkout can prepare only the required mesh using the repo’s existing preparation settings:

```sh
mkdir -p data/raw_meshes
curl -fL -o data/raw_meshes/69880.stl \
  https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0/raw_meshes/69880.stl
.venv/bin/python - <<'PYTHON'
from moe.paths import DEV_DATA
from scripts.prepare_datasets import prepare

DEV_DATA.mkdir(parents=True, exist_ok=True)
print(prepare(("69880", DEV_DATA)))
PYTHON
```

Verify hashes before mixing any rebuilt assets with archived checkpoints. Use a clean output area to regenerate completed runs. The commands below are for reproduction by readers. They were not executed while curating this directory.

```sh
.venv/bin/python -m moe.mia_experiments.speed
.venv/bin/python -m moe.mia_experiments.anchor_coverage --mesh 69880
.venv/bin/python -m moe.mia_experiments.anchor_pilot --mesh 69880 --steps 2000

combo() {
  .venv/bin/python -m moe.mia_experiments.combo_pilot --mesh 69880 --beta 80 "$@"
}
for bank in c6 sparse32k; do
  for routing in sparse shifted; do
    combo --bank "$bank" --routing "$routing" --steps 2000 --checkpoint-selection final_update
  done
done
for bank in sparse32k sparse128k; do
  for routing in sparse shifted; do
    combo --bank "$bank" --routing "$routing" --steps 20000 --checkpoint-selection best_validation
  done
done
.venv/bin/python -m moe.mia_experiments.combo_summary --mesh 69880 --steps 2000
.venv/bin/python -m moe.mia_experiments.combo_comparison
```

Rerun diagnostics without fitting when the four original `best.pt` files exist at the repo-relative paths recorded in [training_runs.json](results/training_runs.json) and the matching per-arm reports are present in `mia_outputs/`. Team members with checkpoint access can unpack the published metadata into that local directory without replacing existing reports:

```sh
.venv/bin/python - <<'PYTHON'
import json
from pathlib import Path

output = Path("mia_outputs")
output.mkdir(exist_ok=True)
reports = json.loads(Path("experiments/c6_sparse_integration/results/training_runs.json").read_text())
for name, report in reports.items():
    path = output / name
    if not path.exists():
        with path.open("x") as stream:
            json.dump(report, stream, indent=2)
PYTHON
.venv/bin/python -m moe.mia_experiments.diagnostics --surface-resolution 64
.venv/bin/python -m moe.mia_experiments.stability
.venv/bin/python -m moe.mia_experiments.qk_analysis
```

The diagnostics intentionally verify saved field metrics before proceeding. A hardware or dependency change can affect bitwise reproduction. The local training commands write checkpoints and loss trajectories under ignored `mia_runs/` and reports under ignored `mia_outputs/`. The shared report copies use repository-relative paths and omit individual probe coordinates and neighbor IDs. The snapshot excludes checkpoint weights, datasets, reconstruction meshes and run logs.

To run the pending QK 2×2 when approved, use the same mesh, bank, seed, budget and checkpoint selection for each arm. The tag separates the new files from the completed pilot.

```sh
pilot() {
  .venv/bin/python -m moe.mia_experiments.combo_pilot \
    --mesh 69880 --bank sparse32k --steps 2000 --beta 80 \
    --checkpoint-selection best_validation --run-tag qk_pilot "$@"
}
pilot --routing sparse
pilot --routing sparse --qk-temperature 1.0
pilot --routing shifted --stable-shifted
pilot --routing shifted --stable-shifted --qk-temperature 1.0
```

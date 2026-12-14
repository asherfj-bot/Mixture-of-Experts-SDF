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

The original development studies and the QK temperature, budget, and density comparisons use Thingi10K mesh **69880**. The later cross-geometry study applies the frozen routing settings to **400237** and **1036318** at 131,072 anchors. All fitted arms use training seed **0**, one CPU thread per arm, **four** active experts, batch size **512**, Adam at **0.001**, and minibatch SDF L1 loss. Data preparation uses seed **2026**. The anchor-selection ablation uses selection seed **0**. The controlled compact run uses FPS seed **2026**. Within each mesh, the large banks start with the same 8,192 prepared sites ordered by FPS, then add nested area-sampled sites from the raw mesh with face normals. Changing from compact to a large bank changes site composition as well as count.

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

The team reconstruction methods used a `64³` marching-cubes grid on `[-1, 1]³`, 4,096 surface samples, fixed seeds, and threshold `0.01` in normalized units. All four reconstructions were watertight and clear of the grid bounds. Shifted routing slightly improved point-sample Chamfer and point-sample F-score at both bank sizes, but its triangle-distance F-score fell in both cases. The two protocols use different distance targets. See the [diagnostics table](results/diagnostics_69880.csv) and [full diagnostics report](results/diagnostics_69880.json) for seeds, precision, recall, HD95, and directional triangle distances. The two-resolution surface follow-up below evaluates stable shifted weighting and QK normalization separately.

## Numerical instability and the stable formulation

In the largest legacy FP32 failures, exact retrieval assigned a positive fourth-to-fifth squared-distance gap of roughly `2–4e-9`, while subtracting separately rounded squared distances yielded zero or `-1.19e-7`. The geometry error could give an active expert a negative weight. Exponential cancellation contributed in some probes, but changing only the exponential subtraction to `expm1` left gaps of 0.609 and 0.0460 in the two worst examples. Correcting geometry on those probes reduced the gaps to 0.000653 and 0.00689.

The original `1e-12` denominator floor caused a separate same-coordinate branch mismatch in FP64. An outgoing expert could set the maximum learned score even when its geometric weight vanished. Swapping it rescaled the remaining numerator and denominator terms, but did not rescale the fixed floor.

The stable router computes `gap_j = dot(c5 - cj, c5 + cj - 2x)` in FP64. The geometric factor is `exp(-beta * (dj² - d1²)) * -expm1(-beta * gap_j)`. The implementation adds the log of that factor to the content score and normalizes jointly with softmax. Exactly tied experts receive zero weight. An all-zero geometric neighborhood raises an error, since the normalized mixture is undefined there. Positive gaps keep their derivative. At an exact tie autograd uses the masked branch convention.

| Anchors | Legacy / stable failed boundaries at 2e-7 | Legacy / stable same-point FP64 maximum | Legacy / stable finite-step maximum at 2e-7 |
|---:|---:|---:|---:|
| 32,768 | 341 / 0 | 3.17e-5 / 2.20e-10 | 0.812 / 0.0178 |
| 131,072 | 399 / 0 | 1.50e-3 / 6.41e-11 | 0.0460 / 0.0938 |

A boundary failed if an endpoint had a negative or nonfinite weight or a weight sum error above `1e-5`. Stable had zero failures at all four standard separations, and maximum weight sum error below `5e-8`. The stable 131k finite-step maximum **increased**. At that location the legacy FP32 geometry rounded both outgoing weights to zero, masking a steep transition. Refinement with fresh FP64 retrieval reached a gap of `7.07e-5` at separation `2e-12`. Held-out field MAE changed by less than `1e-10` and Eikonal error remained close to the legacy shifted values. See the [stability comparison](results/stability_69880.csv), [replays](results/stability_69880.json), and [updated continuity plot](figures/stability_69880_continuity.png).

## Content scores and QK experiments

On the 32k and 131k stable shifted checkpoints, the top 1% boundary-gap endpoints had median content-logit ranges of **12.06 / 10.37**, compared with **3.77 / 3.17** on ordinary held-out queries. Median effective expert count fell from **1.80 / 1.94** to **1.45 / 1.62**, using inverse summed squared weights. Held-out logit range correlated with autograd Eikonal error (Spearman **0.34 / 0.43**). Query norm alone had little association with crossing gap. These results are observational and the worst subset is selected by gap. See the [QK report](results/qk_analysis_69880.json) and [attention plot](figures/qk_analysis_69880.png).

The local checkouts and available Git refs confirmed original dot-product scoring at fixed temperature 1.0. They did not establish the team member’s exact QK normalization or tuned temperature. The local implementation uses L2-normalized queries and keys with a fixed denominator temperature. Backward checks verified identical initial state dictionaries, finite gradients, and checkpoint round trips for the factorial arms.

### Completed 2,000-update factorial

All arms use mesh 69880, 32,768 anchors, seed 0, k=4, identical initialization and minibatch order, and minimum validation-MAE checkpoint selection every 250 updates. The shifted arms use stable weighting and beta 80.

| Routing | QK temperature | Held-out field MAE | Held-out RMSE | Boundary p95 at 2e-7 | Validation Eikonal AD / FD |
|---|---:|---:|---:|---:|---:|
| Sparse | — | 0.001809 | 0.003919 | 6.26e-3 | 0.0206 / 0.1606 |
| Sparse | 1.0 | 0.001508 | 0.002850 | 4.31e-3 | 0.0265 / 0.1135 |
| Stable shifted | — | 0.001314 | 0.003078 | 2.38e-6 | 0.1127 / 0.1229 |
| Stable shifted | 1.0 | 0.001619 | 0.003772 | 1.64e-7 | 0.0739 / 0.0719 |

QK improved sparse held-out field MAE by 16.7% and RMSE by 27.3%, while the sparse p95 gaps still plateaued at small separations. With stable shifting, QK at 1.0 cut the smallest-probe p95 by 14.5× and the maximum by about 1,080×, but **increased held-out field MAE by 23.2%**. The accuracy penalty also appeared at the final update.

[Factorial table](results/qk_pilot_20261214.csv) · [Full report](results/qk_pilot_20261214.json) · [Continuity](figures/qk_pilot_20261214_continuity.png) · [Loss curves](figures/qk_pilot_20261214_loss.png)

### Completed 2,000-update temperature sensitivity

Only temperatures 0.5 and 0.25 were newly trained. The unnormalized and 1.0 arms were reused. Boundary statistics use 6,241 matched validation-derived crossings.

| Stable shifted configuration | Validation field MAE | Boundary p95 at 2e-7 | Boundary maximum at 2e-7 | Validation Eikonal AD / FD |
|---|---:|---:|---:|---:|
| Unnormalized | 0.001358 | 2.38e-6 | 1.07e-2 | 0.1127 / 0.1229 |
| QK 1.0 | 0.001653 | 1.64e-7 | 9.89e-6 | 0.0739 / 0.0719 |
| QK 0.5 | 0.001543 | 1.79e-7 | 2.02e-5 | 0.0699 / 0.0671 |
| QK 0.25 | 0.001421 | 2.38e-7 | 6.47e-5 | 0.0842 / 0.0808 |

Temperature **0.25 is the exploratory accuracy–continuity compromise**. It was 4.6% worse than the unnormalized reference on validation MAE while cutting boundary p95 10× and maximum 165×. Temperature **0.5 achieved the lowest AD and FD Eikonal errors**. Temperature 1.0 retained the smallest boundary gaps. Lower temperatures increased logit spread and decreased entropy. No weight failures were detected. These comparisons use validation metrics for judging the trade-off.

[Temperature table](results/qk_pilot_tau_20261214.csv) · [Full report](results/qk_pilot_tau_20261214.json) · [Continuity](figures/qk_pilot_tau_20261214_continuity.png) · [Loss curves](figures/qk_pilot_tau_20261214_loss.png) · [Validation trade-off](figures/qk_pilot_tau_20261214_tradeoff.png)

The QK experiments above use one mesh, one seed, and a short 2,000-update budget. They do not establish a generally optimal temperature. Charted crossings sample nondegenerate boundaries near projected validation queries. Surface scores from the earlier study are resolution- and sampling-dependent and have no uncertainty estimates.

### From-scratch 20,000-update follow-up

Three stable shifted arms were trained from scratch at 32,768 anchors. Each run’s first 2,000 minibatch losses and validation history matched its saved short run exactly. Best-validation and final states were saved and reloaded. The comparisons below use best-validation states and the same validation-derived boundary coordinates as the short study.

| Stable shifted configuration | Selected update | Validation field MAE | Held-out field MAE | Boundary p95 / max at 2e-7 | Validation Eikonal AD / FD | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| Unnormalized | 16,250 | 0.000645 | 0.000617 | 7.90e-7 / 8.89e-2 | 0.1008 / 0.0897 | 89.50 |
| QK 0.25 | 18,750 | 0.000602 | 0.000591 | 2.38e-7 / 2.44e-4 | 0.0670 / 0.0609 | 97.02 |
| QK 0.5 | 15,000 | 0.000597 | 0.000591 | 1.79e-7 / 1.15e-5 | 0.0501 / 0.0480 | 92.94 |

All arms have 1,122,413 learned parameters. Both normalized arms improved validation field MAE relative to the long-budget unnormalized control, reversing the short-budget accuracy penalty for these temperatures. At 20,000 updates, temperature 0.5 gave the lowest validation MAE, Eikonal errors and smallest-probe boundary gaps. Its validation MAE advantage over 0.25 was only 0.8%, so the accuracy ranking should be treated cautiously. Its maximum smallest-probe gap was about 21× lower than 0.25. The final-update validation MAEs were 0.000712, 0.000699 and 0.000604 in table order. Held-out scores were recorded for reporting and were not used for checkpoint or temperature selection.

The unnormalized p95 improved with training, but its worst smallest-probe gap grew from 0.0107 to 0.0889. Its same-point FP64 gap remained below 2.1e-11, consistent with steep finite-step behavior. No weight failures appeared. At 20,000 updates, median validation logit ranges were 4.01, 2.88 and 1.79, and mean validation entropy was 0.695, 0.837 and 1.009 nats in table order. This follow-up covers the same single mesh and seed, evaluates no additional temperature, and does not establish performance on other meshes or surface reconstruction.

[Budget comparison](results/qk_pilot_long_20261214_budgets.csv) · [Long-budget metrics](results/qk_pilot_long_20261214.csv) · [Full report](results/qk_pilot_long_20261214.json) · [Learning curves](figures/qk_pilot_long_20261214_loss.png) · [Continuity](figures/qk_pilot_long_20261214_continuity.png) · [Validation trade-off](figures/qk_pilot_long_20261214_tradeoff.png)

### 131,072-anchor density follow-up

Two new arms were fitted from scratch for 20,000 updates. Their 131k anchor bank contains the 32k bank as a prefix. Reconstructed initial states and minibatch sequences matched within the new pair. The historical original sparse and legacy shifted checkpoints share the same 131k bank, data, optimizer, training budget, and best-validation schedule. Their routing differs by design. Original sparse retrieves four neighbors with inverse-distance weighting and no beta. Legacy shifted retrieves five and uses the original FP32 weighting and denominator floor, without QK normalization. Only the new stable pair isolates QK at 131k.

| Anchors | Router | Validation field / near MAE | Validation Eikonal AD / FD | Switch gap p95 / max at 2e-7 | Inference including lookup |
|---:|---|---:|---:|---:|---:|
| 32,768 | Stable shifted | 0.000645 / 0.000444 | 0.1008 / 0.0897 | 7.90e-7 / 8.89e-2 | 61.11 ms |
| 32,768 | Stable shifted + QK 0.5 | 0.000597 / 0.000396 | 0.0501 / 0.0480 | 1.79e-7 / 1.15e-5 | 61.56 ms |
| 131,072 | Original sparse, historical | 0.000524 / 0.000291 | 0.0116 / 0.0673 | 1.31e-3 / 2.91e-2 | 133.36 ms |
| 131,072 | Legacy shifted, historical | 0.000504 / 0.000227 | 0.0511 / 0.0432 | 3.58e-7 / 4.60e-2 | 137.45 ms |
| 131,072 | Stable shifted | 0.000490 / 0.000287 | 0.0348 / 0.0365 | 2.68e-7 / 1.09e-2 | 137.67 ms |
| 131,072 | Stable shifted + QK 0.5 | 0.000491 / 0.000247 | 0.0320 / 0.0264 | 1.19e-7 / 8.26e-6 | 138.60 ms |

The 32k QK validation field-MAE improvement was 7.4%. At 131k that advantage disappeared: QK was 0.2% worse on validation field MAE. It still reduced validation near MAE by about 14%, RMSE by 7%, and finite-difference Eikonal error by 28%. It slightly worsened validation exterior p99. At the smallest probe, QK cut p95 by 2.25× and maximum by about 1,320×. No numerical weight failures appeared for either stable 131k arm. The legacy shifted reference had 399 failed boundaries at the smallest probe. Historical original sparse had the lowest AD Eikonal error at 131k, with much larger typical switch gaps.

The long 131k stable control selected update 16,250, while QK selected its final update at 20,000. Both checkpoints for the control and the shared best/final file for QK were verified. Training took 202.89 and 212.39 seconds for the two 131k arms and used 4,268,141 learned parameters per arm, versus 1,122,413 at 32k. Latency is the median of nine timed predictions on 8,192 shared validation coordinates, one CPU thread, measured for both banks in the same session. End-to-end latency increased about 2.25× with density, while the observed QK difference within each density was below 1%.

Field and Eikonal coordinates are shared across densities. Switch probes are shared within each bank and come from the same candidate split, but anchor changes create different switch surfaces and retained sets (6,241 crossings at 32k, 5,946 at 131k). Cross-density gap comparisons therefore describe each bank's sampled boundary population. Neither training nor temperature selection used the held-out metrics. The density comparison used one mesh, one seed, and only temperature 0.5 at 131k.

[Density comparison](results/qk_pilot_density_20261214.csv) · [Full report](results/qk_pilot_density_20261214.json) · [Density plots](figures/qk_pilot_density_20261214_density.png) · [Continuity](figures/qk_pilot_density_20261214_continuity.png) · [Learning curves](figures/qk_pilot_density_20261214_loss.png)

### Frozen protocol on two additional geometries

The integration’s recorded routing and temperature choices used mesh 69880. The two additional meshes were chosen from existing compatible prepared datasets based on geometry before fitting. These meshes did appear in Asher’s C6 development set, so the study tests transfer of the **integration’s fixed settings** to different geometries. It does not establish performance on meshes unseen by the wider team.

| Mesh | Selection rationale | Raw triangles | Axis extents divided by the largest |
|---|---|---:|---|
| 400237 · Noisemaker | Thin, elongated geometry | 5,308 | 1.000, 0.156, 0.021 |
| 1036318 · Toyota 22RE engine | Densely triangulated geometry with a broad, squat bounding box | 16,942 | 1.000, 1.000, 0.379 |

Both archives passed the baseline loader, contain 65,536 training, 8,192 validation and 16,384 held-out test queries, and include 8,192 oriented anchor candidates and 4,096 independent surface samples. Their raw source digests match the prepared archives and neither raw mesh has zero-area triangles. No local checkpoint matched the frozen protocol for either geometry. The six new runs use 131,072 anchors, seed 0, four active experts, 20,000 updates, batch size 512, Adam at 0.001 and minimum validation MAE checked every 250 updates. Shifted routing uses beta 80 and normalized attention uses temperature 0.5. Within each mesh, all arms use a shared bank, matched initial parameters and minibatch order, and shared evaluation coordinates.

#### Per-mesh results

The table uses best-validation checkpoints. The boundary columns use the smallest nominal separation, 2e-7. Full tables include validation and held-out near MAE, RMSE, exterior p99, and sign accuracy, as well as every boundary probe scale.

| Mesh | Router | Selected update | Validation / held-out field MAE | Validation Eikonal AD / FD | Switch p95 / max | Inference with lookup |
|---|---|---:|---:|---:|---:|---:|
| 400237 | Original sparse | 19,000 | 0.000614 / 0.000597 | 0.0126 / 0.1343 | 9.51e-4 / 3.65e-2 | 25.09 ms |
| 400237 | Stable shifted | 20,000 | 0.000544 / 0.000518 | 0.0727 / 0.0795 | 4.02e-7 / 4.99e-2 | 27.24 ms |
| 400237 | Stable shifted + QK 0.5 | 18,000 | 0.000496 / 0.000464 | 0.0632 / 0.0538 | 1.19e-7 / 4.87e-6 | 28.64 ms |
| 1036318 | Original sparse | 15,750 | 0.000605 / 0.000628 | 0.0125 / 0.1232 | 1.79e-3 / 4.19e-2 | 58.70 ms |
| 1036318 | Stable shifted | 17,500 | 0.000529 / 0.000539 | 0.1714 / 0.0929 | 8.34e-7 / 2.17e-2 | 64.26 ms |
| 1036318 | Stable shifted + QK 0.5 | 17,250 | 0.000519 / 0.000513 | 0.0695 / 0.0661 | 1.54e-7 / 1.39e-5 | 63.63 ms |

- **400237.** Stable shifting cut validation field MAE by 11.4% versus sparse, but worsened validation near MAE by 15.5%, increased autograd Eikonal error about 5.8×, and increased the worst smallest-probe gap despite greatly reducing the p95. Adding QK cut validation field and near MAE another 8.8% and 26.5%, AD and FD Eikonal errors 13.1% and 32.3%, and the maximum smallest-probe gap more than 10,000×.
- **1036318.** Stable shifting cut validation field MAE by 12.5% versus sparse, but raised autograd Eikonal error about 13.7×. Adding QK improved validation field MAE 2.0%, RMSE 15.9%, AD Eikonal error 59.4%, and FD Eikonal error 28.9% relative to unnormalized stable shifting. Its maximum smallest-probe gap fell about 1,565×. Autograd Eikonal error still exceeded sparse on both meshes.
- **Numerics and cost.** All four separations were evaluated at 5,022 verified crossings on 400237 and 5,874 on 1036318. No measured weight failures appeared on validation, held-out or boundary probes in any arm. That check does not detect mathematical jumps in an otherwise normalized sparse mixture. Each fitted model has 4,268,141 learned parameters. Training seconds for sparse, stable and stable + QK were 306.86 / 440.81 / 480.87 on 400237 and 306.89 / 441.47 / 481.69 on 1036318. Mesh series overlapped during training, so these times are descriptive. Inference is a separate single-thread median over nine timed predictions on the 8,192 validation queries, with one warm-up pass per arm. QK increased measured lookup-inclusive latency about 5.2% on 400237 and decreased it about 1.0% on 1036318.

This extends the observed boundary and finite-difference benefits to these two tested geometries. It leaves open the behavior on independently held-out shapes, other seeds and mesh reconstructions. The boundaries and query distributions differ across meshes, and the study measures within-mesh paired effects without pooling them for a general claim. No hyperparameter decisions were made from these test results.

- **400237** · [comparison](results/qk_pilot_geometry_400237_20261214.csv) · [paired effects](results/qk_pilot_geometry_400237_20261214_paired.csv) · [full report](results/qk_pilot_geometry_400237_20261214.json) · [continuity](figures/qk_pilot_geometry_400237_20261214_continuity.png) · [loss](figures/qk_pilot_geometry_400237_20261214_loss.png)
- **1036318** · [comparison](results/qk_pilot_geometry_1036318_20261214.csv) · [paired effects](results/qk_pilot_geometry_1036318_20261214_paired.csv) · [full report](results/qk_pilot_geometry_1036318_20261214.json) · [continuity](figures/qk_pilot_geometry_1036318_20261214_continuity.png) · [loss](figures/qk_pilot_geometry_1036318_20261214_loss.png)

#### Development reference only · mesh 69880

These saved 131k results guided the fixed protocol. Keep them separate from the two additional mesh comparisons. See the [density report](results/qk_pilot_density_20261214.json) for all metrics, including training and latency measurements from that session.

| Router | Validation field MAE | Held-out field MAE | Validation Eikonal AD / FD | Switch p95 / max at 2e-7 |
|---|---:|---:|---:|---:|
| Original sparse | 0.000524 | 0.000544 | 0.0116 / 0.0673 | 1.31e-3 / 2.91e-2 |
| Stable shifted | 0.000490 | 0.000506 | 0.0348 / 0.0365 | 2.68e-7 / 1.09e-2 |
| Stable shifted + QK 0.5 | 0.000491 | 0.000498 | 0.0320 / 0.0264 | 1.19e-7 / 8.26e-6 |

### Surface follow-up at two grid resolutions

This evaluation reuses the nine validation-selected 131k, 20,000-update checkpoints from the stable QK density and two-mesh studies. The original sparse checkpoint on 69880 comes from the compatible historical run. The mesh, bank, seed, schedule, selected update, routing flags, and validation and test metrics were checked on reload. No weights were fitted.

The original team evaluator extracts the zero isosurface at 64³ and 128³ in the fixed normalized cube `[-1,1]³`, with indexed CPU inference in chunks of 2,048. Point metrics retain the 4,096 independent reference points and the team's predicted and reference sampling seeds (8675309 / 8675310). The triangle F-score uses the normalized raw reference mesh and area sampling in each direction (seeds 0 / 1). Both F-scores use threshold 0.01. Point Chamfer and triangle F-score use different distance targets.

The supplementary normal score uses 4,096 area samples per direction (seeds 420 / 421) and the face normals of the source triangle and closest target triangle. The principal normal score is the bidirectional mean absolute cosine, and the reports also give the signed cosine. Face correspondences can be ambiguous at sharp edges or close sheets, and absolute cosine discounts winding. Component counts use face adjacency including isolated faces. The recorded field runtime sums inference calls including exact retrieval. The remaining extraction time includes grid assembly, marching cubes, and PLY export. Metric and figure computation are outside both timings.

#### Reconstruction results

All 18 extractions succeeded, were watertight, and stayed clear of the grid boundaries. None recovered the one-component topology of its reference mesh. The 69880 sparse 64³ extraction exactly reproduced the earlier point and triangle metrics.

| Mesh | Router | 64³ Chamfer L1 | 64³ point / triangle F-score | 128³ Chamfer L1 | 128³ point / triangle F-score | Components, 64³ / 128³ |
|---|---|---:|---:|---:|---:|---:|
| 69880 | Sparse | 0.021804 | 0.1334 / 0.9807 | 0.021433 | 0.1522 / 0.9990 | 13 / 41 |
| 69880 | Stable shifted | 0.021762 | 0.1326 / 0.9757 | 0.021613 | 0.1497 / 0.9996 | 7 / 47 |
| 69880 | Stable shifted + QK | 0.021796 | 0.1420 / 0.9770 | 0.021491 | 0.1567 / 0.9998 | 4 / 25 |
| 400237 | Sparse | 0.010089 | 0.5475 / 0.7899 | 0.008077 | 0.7125 / 0.9792 | 3 / 3 |
| 400237 | Stable shifted | 0.010042 | 0.5512 / 0.7854 | 0.007970 | 0.7233 / 0.9803 | 3 / 3 |
| 400237 | Stable shifted + QK | 0.010231 | 0.5537 / 0.7768 | 0.008036 | 0.7160 / 0.9787 | 3 / 3 |
| 1036318 | Sparse | 0.022720 | 0.1343 / 0.9616 | 0.022825 | 0.1320 / 0.9991 | 5 / 33 |
| 1036318 | Stable shifted | 0.023120 | 0.1280 / 0.9602 | 0.022829 | 0.1207 / 0.9984 | 4 / 25 |
| 1036318 | Stable shifted + QK | 0.023062 | 0.1240 / 0.9638 | 0.022726 | 0.1400 / 0.9994 | 2 / 11 |

- **69880.** QK improved both F-scores relative to unnormalized stable routing at both resolutions and reduced component count. Sparse still had the lowest 128³ Chamfer. At 64³, sparse had the highest triangle F-score.
- **400237.** At 128³, unnormalized stable shifted had the lowest Chamfer and highest point and triangle F-scores. At 64³, QK had the highest point F-score but the worst Chamfer and triangle F-score. All arms extracted three components at both resolutions.
- **1036318.** QK led at 128³ on both F-scores, Chamfer, unsigned normal consistency, and component count. At 64³, its point F-score and Chamfer were worse than sparse, even though its triangle F-score improved and it produced fewer components.

Increasing resolution improved unsigned normal consistency for all nine checkpoints. At 128³, QK had the highest unsigned normal score on each mesh, but some differences were small. The near-saturated 128³ triangle F-scores on 69880 and 1036318 coexist with substantial component fragmentation. These measurements depend on one seed, two grid sizes and a single distance threshold. The error images show sampled prediction-to-reference distances clipped at 0.01, which cannot show reference regions missed by the prediction. The evidence does not support a uniform reconstruction benefit from improved routing continuity.

[Complete comparison, including topology, counts, and timings](results/surface_qk_131k_20261214.csv) · [Protocol and full metrics](results/surface_qk_131k_20261214.json)

- **69880** · [reconstructions](figures/surface_qk_131k_20261214_69880_reconstructions.png) · [geometric errors](figures/surface_qk_131k_20261214_69880_errors.png)
- **400237** · [reconstructions](figures/surface_qk_131k_20261214_400237_reconstructions.png) · [geometric errors](figures/surface_qk_131k_20261214_400237_errors.png)
- **1036318** · [reconstructions](figures/surface_qk_131k_20261214_1036318_reconstructions.png) · [geometric errors](figures/surface_qk_131k_20261214_1036318_errors.png)

## Reproduction

Run from the root of Asher’s checkout. Use the team-authorized sibling checkout of Nate’s repository at revision `488f1220f9056ccfcff3dad54c586758cb1345ec`, or set `SDF_BASELINE` to the `baseline/` directory of an equivalent checkout. The experiment package imports the reference code in place. No copy of that code is included here. The recorded environment used macOS arm64, Python 3.11.4, PyTorch 2.15.0, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, Trimesh 5.2.0, scikit-image 0.26.0 and Rtree 1.4.1. Follow the [repository setup](../../README.md#setup) for package installation. Set `MPLCONFIGDIR` to a writable location if needed.

Use the original prepared archive and mesh when reproducing checkpoint metrics. The archived input SHA-256 values are recorded in the [training metadata](results/training_runs.json). A fresh checkout can prepare only the required mesh using the repo’s existing preparation settings:

```sh
mkdir -p data/raw_meshes
curl -fL -o data/raw_meshes/69880.stl \
  https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0/raw_meshes/69880.stl
.venv/bin/python -B - <<'PYTHON'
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

### Checkpoint-only evaluation

Use a separate local reproduction checkout of this repository and leave the original run directories and outputs in place. Supply the matching prepared archives and raw meshes. Copy the original per-arm training JSON reports into `mia_outputs/` and the corresponding checkpoint files and `loss_trajectory.json` files into `mia_runs/`, preserving the repository-relative paths in the reports. For QK and surface evaluation, retain both best-validation and final checkpoints when the paths differ. Restore the original aggregate reference reports as needed. The temperature evaluator uses `qk_pilot_20261214.json`, the long-budget evaluator uses `qk_pilot_tau_20261214.json`, and the density evaluator uses `qk_pilot_long_20261214.json`. The curated copies omit some inputs, including probe coordinates used to verify replay, so keep the original local reports for evaluation.

Run only the evaluator commands below for checkpoint-only work. For `qk_pilot_eval`, keep `--run-tag` equal to the training tag because the evaluator uses it to locate per-arm training reports. In the reproduction checkout, leave the evaluator's output paths for that tag unused. For example, omit the existing aggregate JSON, CSV, figures and any budget or paired CSVs for the study being regenerated, while keeping the per-arm `combo_*.json` inputs and any prerequisite aggregate reports. The surface evaluator uses its tag for a new output directory and accepts a fresh tag without changing checkpoint lookup.

### QK reproduction

Use clean local output directories for the training commands. For evaluation without fitting, follow the checkpoint-only setup above.

```sh
qk_run() {
  .venv/bin/python -m moe.mia_experiments.combo_pilot \
    --mesh 69880 --bank sparse32k --beta 80 --checkpoint-selection best_validation "$@"
}
qk_run --steps 2000 --run-tag qk_pilot_20261214 --routing sparse
qk_run --steps 2000 --run-tag qk_pilot_20261214 --routing sparse --qk-temperature 1.0
qk_run --steps 2000 --run-tag qk_pilot_20261214 --routing shifted --stable-shifted
qk_run --steps 2000 --run-tag qk_pilot_20261214 --routing shifted --stable-shifted --qk-temperature 1.0
.venv/bin/python -m moe.mia_experiments.qk_pilot_eval --run-tag qk_pilot_20261214

for tau in 0.5 0.25; do
  qk_run --steps 2000 --run-tag qk_pilot_tau_20261214 --routing shifted --stable-shifted --qk-temperature "$tau"
done
.venv/bin/python -m moe.mia_experiments.qk_pilot_eval \
  --run-tag qk_pilot_tau_20261214 --stable-reference-tag qk_pilot_20261214
```

The from-scratch long-budget comparison uses the same runner and validation selection:

```sh
long_qk() {
  .venv/bin/python -m moe.mia_experiments.combo_pilot \
    --mesh 69880 --bank sparse32k --steps 20000 --routing shifted --stable-shifted \
    --beta 80 --checkpoint-selection best_validation --run-tag qk_pilot_long_20261214 "$@"
}
long_qk
long_qk --qk-temperature 0.25
long_qk --qk-temperature 0.5
.venv/bin/python -m moe.mia_experiments.qk_pilot_eval \
  --run-tag qk_pilot_long_20261214 --short-budget-tag qk_pilot_tau_20261214
```

The 131k density follow-up fits only the stable shifted control and QK temperature 0.5. Use existing historical 131k sparse and legacy shifted reports and checkpoints at their original paths. The evaluator also requires the saved 32k long-budget report and compatible checkpoints for the paired latency measurement.

```sh
dense_qk() {
  .venv/bin/python -m moe.mia_experiments.combo_pilot \
    --mesh 69880 --bank sparse128k --steps 20000 --routing shifted --stable-shifted \
    --beta 80 --checkpoint-selection best_validation --run-tag qk_pilot_density_20261214 "$@"
}
dense_qk
dense_qk --qk-temperature 0.5
.venv/bin/python -m moe.mia_experiments.qk_pilot_eval \
  --run-tag qk_pilot_density_20261214 --density-reference-tag qk_pilot_long_20261214
```

For the frozen geometry check, use the matching development archives for `400237` and `1036318`. To prepare missing inputs in a fresh checkout with the default data root, use the same mesh revision and preparation settings as for `69880`. The explicit preparation below writes to `data/thingi10k_dev_v1/`, where the runner expects the archives. Python's `-B` flag prevents bytecode writes in the sibling checkout.

```sh
mkdir -p data/raw_meshes
for mesh in 400237 1036318; do
  if [ ! -f "data/raw_meshes/${mesh}.stl" ]; then
    curl -fL -o "data/raw_meshes/${mesh}.stl" \
      "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0/raw_meshes/${mesh}.stl"
  fi
done
.venv/bin/python -B - <<'PYTHON'
from moe.paths import DEV_DATA
from scripts.prepare_datasets import prepare

DEV_DATA.mkdir(parents=True, exist_ok=True)
for mesh in ("400237", "1036318"):
    if not (DEV_DATA / f"{mesh}.npz").exists():
        print(prepare((mesh, DEV_DATA)))
PYTHON
```

For checkpoint replay, verify the archive and raw mesh digests against the `dataset_sha256` and `source_sha256` fields in the published per-mesh reports. Define the training series once in Bash:

```sh
geometry_series() {
  local mesh="$1"
  local tag="qk_pilot_geometry_${mesh}_20261214"
  geometry_arm() {
    .venv/bin/python -m moe.mia_experiments.combo_pilot \
      --mesh "$mesh" --bank sparse128k --steps 20000 --beta 80 \
      --checkpoint-selection best_validation --run-tag "$tag" "$@"
  }
  geometry_arm --routing sparse
  geometry_arm --routing shifted --stable-shifted
  geometry_arm --routing shifted --stable-shifted --qk-temperature 0.5
}
```

Choose one training layout. The sequential layout uses the same fitting protocol, with no overlap between mesh series:

```sh
geometry_series 400237
geometry_series 1036318
```

The recorded training times came from the concurrent layout below. Each arm used one CPU thread, and the three arms within a mesh ran sequentially. Use clean local output directories for these commands.

```sh
mkdir -p mia_runs
(set -e; geometry_series 400237) > mia_runs/qk_pilot_geometry_400237_20261214.log 2>&1 &
job_400237=$!
(set -e; geometry_series 1036318) > mia_runs/qk_pilot_geometry_1036318_20261214.log 2>&1 &
job_1036318=$!
status=0
wait "$job_400237" || status=1
wait "$job_1036318" || status=1
test "$status" -eq 0
```

Run the evaluators after both series finish. The reported inference latency was measured after all training stopped:

```sh
for mesh in 400237 1036318; do
  .venv/bin/python -m moe.mia_experiments.qk_pilot_eval \
    --geometry-mesh "$mesh" --run-tag "qk_pilot_geometry_${mesh}_20261214"
done
```

Evaluate both surface resolutions from the nine saved checkpoints using a fresh local output tag. The commands above establish the prerequisite checkpoint and report paths. Reconstructed PLY files stay in ignored `mia_runs/`.

```sh
MPLCONFIGDIR="${TMPDIR:-/tmp}/mia-diagnostics-mpl" \
  .venv/bin/python -m moe.mia_experiments.surface_followup --run-tag surface_qk_131k_20261214
```

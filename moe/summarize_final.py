"""Final TEST summary: per-shape mean +/- seed SD, macro means, paired comparison.

Also prints the team's reported B1 (dense MoE) test numbers from the repo for reference
(GPU, same protocol); those runs are theirs, not rerun here.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

SHAPES = paths.DEV_SHAPES
runs = defaultdict(lambda: defaultdict(list))
params = {}
for f in glob.glob(str(paths.RUNS / "final" / "*.json")):
    r = json.load(open(f))
    runs[r["variant"]][r["shape"]].append(r)
    params[r["variant"]] = r["params"]

# team's reported per-shape results (from their repo)
ref = {(r["shape"], r["model"]): r for r in csv.DictReader(open(paths.TEAM_RESULTS / "thingi10k_per_shape.csv"))}

order = [v for v in ("B0_mlp", "B0_wide", "v5_K512_w103") if v in runs]
print("TEST, 10,000 steps. Per shape: mean +/- SD over seeds (n seeds)\n")
print(f"{'shape':8s}" + "".join(f"{v:>34s}" for v in order) + f"{'team B1 (reported)':>26s}")
for metric in ("mae", "near_mae"):
    print(f"-- {metric}")
    for s in SHAPES:
        cells = []
        for v in order:
            vals = [r["test"][metric] for r in runs[v][s]]
            cells.append(f"{np.mean(vals):.5f} +/- {np.std(vals, ddof=1) if len(vals) > 1 else 0:.5f} ({len(vals)})"
                         if vals else "-")
        key = "sdf_mae_mean" if metric == "mae" else "near_sdf_mae_mean"
        print(f"{s:8s}" + "".join(f"{c:>34s}" for c in cells) + f"{float(ref[(s, 'dense_moe')][key]):>26.5f}")

print("\nMACRO (equal weight per shape; SD between shape means)")
shape_means = {}
for v in order:
    if all(runs[v][s] for s in SHAPES):
        shape_means[v] = {m: np.array([np.mean([r["test"][m] for r in runs[v][s]]) for s in SHAPES])
                          for m in ("mae", "near_mae", "far_mae", "sign_acc")}
        sm = shape_means[v]
        n_runs = sum(len(runs[v][s]) for s in SHAPES)
        secs = np.mean([r["train_seconds"] for s in SHAPES for r in runs[v][s]])
        print(f"  {v:14s} params {params[v]:6d}  runs {n_runs:2d}  MAE {sm['mae'].mean():.5f} +/- {sm['mae'].std(ddof=1):.5f}"
              f"  near {sm['near_mae'].mean():.5f}  far {sm['far_mae'].mean():.5f}"
              f"  sign acc {sm['sign_acc'].mean():.4f}  train {secs:.0f}s/run (CPU, 1 thread)")
b1 = {m: np.array([float(ref[(s, 'dense_moe')][k]) for s in SHAPES])
      for m, k in (("mae", "sdf_mae_mean"), ("near_mae", "near_sdf_mae_mean"))}
b0r = {m: np.array([float(ref[(s, 'mlp')][k]) for s in SHAPES])
       for m, k in (("mae", "sdf_mae_mean"), ("near_mae", "near_sdf_mae_mean"))}
print(f"  {'team B0 (rep.)':14s} params  50177  MAE {b0r['mae'].mean():.5f}  near {b0r['near_mae'].mean():.5f}")
print(f"  {'team B1 (rep.)':14s} params  74145  MAE {b1['mae'].mean():.5f}  near {b1['near_mae'].mean():.5f}")

if "v5_K512_w103" in shape_means:
    ours = shape_means["v5_K512_w103"]
    print("\nPAIRED (ours vs comparator, per-shape means): relative MAE reduction, shapes won")
    comps = {v: shape_means[v] for v in ("B0_mlp", "B0_wide") if v in shape_means}
    comps["team B1 (reported)"] = b1
    for name, c in comps.items():
        for m in ("mae", "near_mae"):
            red = 1 - ours[m].mean() / c[m].mean()
            print(f"  vs {name:20s} {m:9s}: {100 * red:5.1f}% lower, wins {(ours[m] < c[m]).sum()}/6")

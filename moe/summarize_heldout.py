"""TEST summary on the six unseen (held-out) shapes."""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

SHAPES = paths.HELDOUT_SHAPES
runs = defaultdict(lambda: defaultdict(list))
params = {}
for f in glob.glob(str(paths.RUNS / "heldout" / "*.json")):
    r = json.load(open(f))
    runs[r["variant"]][r["shape"]].append(r)
    params[r["variant"]] = r["params"]
order = [v for v in ("B0_mlp", "B0_wide", "v5_K512_w103") if v in runs]
for metric in ("mae", "near_mae"):
    print(f"-- {metric}: mean +/- seed SD (n)")
    for s in SHAPES:
        cells = []
        for v in order:
            vals = [r["test"][metric] for r in runs[v][s]]
            cells.append(f"{np.mean(vals):.5f} +/- {np.std(vals, ddof=1) if len(vals) > 1 else 0:.5f} ({len(vals)})"
                         if vals else "-")
        print(f"{s:8s}" + "".join(f"{c:>32s}" for c in cells))
means = {}
print("\nMACRO")
for v in order:
    if all(len(runs[v][s]) == 3 for s in SHAPES):
        means[v] = {m: np.array([np.mean([r["test"][m] for r in runs[v][s]]) for s in SHAPES])
                    for m in ("mae", "near_mae", "far_mae", "sign_acc")}
        sm = means[v]
        print(f"  {v:14s} params {params[v]}  MAE {sm['mae'].mean():.5f}  near {sm['near_mae'].mean():.5f}"
              f"  far {sm['far_mae'].mean():.5f}  sign {sm['sign_acc'].mean():.4f}")
if "v5_K512_w103" in means:
    o = means["v5_K512_w103"]
    for c in ("B0_mlp", "B0_wide"):
        if c in means:
            for m in ("mae", "near_mae"):
                print(f"  ours vs {c:8s} {m:9s}: {100 * (1 - o[m].mean() / means[c][m].mean()):5.1f}% lower, "
                      f"wins {(o[m] < means[c][m]).sum()}/6")

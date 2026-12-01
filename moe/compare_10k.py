"""VALIDATION comparison at the full 10,000-step budget, seed 0, six dev shapes.

Reference = runs/diag/v5_K512_w103_*.json (final recipe, retrained with checkpoints).
usage: python compare_10k.py CANDIDATE [CANDIDATE ...]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

SHAPES = paths.DEV_SHAPES
D = str(paths.RUNS / "diag")


def load(v):
    return {s: json.load(open(f"{D}/{v}_{s}.json")) for s in SHAPES}


ref = load("v5_K512_w103")
print(f"{'model':26s} {'params':>7s} {'near':>8s} {'all':>8s} {'far':>8s} {'won near/all':>12s} {'train s':>8s}")
for v in ["v5_K512_w103", "B0_wide"] + sys.argv[1:]:
    r = load(v)
    m = {k: np.array([r[s]["val"][k] for s in SHAPES]) for k in ("near_mae", "mae", "far_mae")}
    rn = np.array([ref[s]["val"]["near_mae"] for s in SHAPES])
    ra = np.array([ref[s]["val"]["mae"] for s in SHAPES])
    print(f"{v:26s} {r[SHAPES[0]]['params']:7d} {m['near_mae'].mean():.5f} {m['mae'].mean():.5f} "
          f"{m['far_mae'].mean():.5f} {(m['near_mae'] < rn).sum():6d}/{(m['mae'] < ra).sum():d}      "
          f"{np.mean([r[s]['train_seconds'] for s in SHAPES]):6.0f}")

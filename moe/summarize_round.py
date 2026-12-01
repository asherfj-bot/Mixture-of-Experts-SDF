"""Compare variants to the reference recipe on VALIDATION (3000 steps).

For each variant (seed 0): macro near / all / far MAE, % change vs reference seed 0,
shapes improved, parameters, training seconds, learned beta. The reference's seeds 0-2
give a noise band: the spread of macro MAE between seeds.
usage: python summarize_round.py [VARIANT ...]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

REF = "v5_K512_w103"
SHAPES = paths.DEV_SHAPES
runs = defaultdict(dict)
for f in glob.glob(str(paths.RUNS / "dev" / "*_n3000.json")):
    r = json.load(open(f))
    runs[(r["variant"], r["seed"])][r["shape"]] = r


def macro(v, seed, key):
    d = runs.get((v, seed), {})
    if len(d) < 6:
        return None
    return np.array([d[s]["val"][key] for s in SHAPES])


seeds = [s for s in (0, 1, 2) if macro(REF, s, "mae") is not None]
print(f"Reference {REF}: seeds available {seeds}")
for key in ("near_mae", "mae"):
    vals = [macro(REF, s, key).mean() for s in seeds]
    print(f"  {key:9s} by seed: " + "  ".join(f"{v:.5f}" for v in vals)
          + (f"   spread (max-min)/mean = {100 * (max(vals) - min(vals)) / np.mean(vals):.1f}%" if len(vals) > 1 else ""))

STUDY = ("S1", "S2", "S3", "S4", "S5", "S6", "I1", "I2", "I3", "L1", "C1", "C2", "C3", "C4", "C5", "C6")
variants = sys.argv[1:] or sorted({v for v, s in runs if v[:2] in STUDY or v in ("B0_wide", "B0_wide_cosine")})
ref_near, ref_all = macro(REF, 0, "near_mae"), macro(REF, 0, "mae")
print(f"\n{'variant':18s} {'params':>7s} {'near':>8s} {'d_near':>7s} {'all':>8s} {'d_all':>7s} "
      f"{'far':>8s} {'won near/all':>12s} {'s/run':>6s} {'beta':>6s}")
for v in [REF] + [v for v in variants if v != REF]:
    near, al, far = macro(v, 0, "near_mae"), macro(v, 0, "mae"), macro(v, 0, "far_mae")
    if near is None:
        print(f"{v:18s} {len(runs.get((v, 0), {}))}/6 done")
        continue
    d = runs[(v, 0)]
    beta = [d[s].get("beta") for s in SHAPES]
    beta = f"{np.mean(beta):6.1f}" if all(b is not None for b in beta) else "     -"
    print(f"{v:18s} {d[SHAPES[0]]['params']:7d} {near.mean():.5f} {100 * (near.mean() / ref_near.mean() - 1):+6.1f}% "
          f"{al.mean():.5f} {100 * (al.mean() / ref_all.mean() - 1):+6.1f}% {far.mean():.5f} "
          f"{(near < ref_near).sum():5d}/{(al < ref_all).sum():d}      "
          f"{np.mean([d[s]['train_seconds'] for s in SHAPES]):5.0f} {beta}")

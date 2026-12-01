"""Seed-averaged VALIDATION comparison at 3000 steps against the current recipe (v5_K512_w103).

For each variant: macro near-surface and overall MAE per seed, the mean over seeds, the change
in the mean relative to the reference, and in how many (shape, seed) pairs the variant beats
the reference run with the same seed.
usage: python compare_seeds.py VARIANT [VARIANT ...]   (default: C6_K2048_c8)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

REF, SEEDS, KEYS = "v5_K512_w103", (0, 1, 2), ("near_mae", "mae")


def val(v, shape, seed, key):
    return json.load(open(paths.RUNS / "dev" / f"{v}_{shape}_s{seed}_n3000.json"))["val"][key]


def macro(v, seed, key):
    return np.mean([val(v, s, seed, key) for s in paths.DEV_SHAPES])


for v in [REF] + (sys.argv[1:] or ["C6_K2048_c8"]):
    for key in KEYS:
        per_seed = [macro(v, sd, key) for sd in SEEDS]
        line = f"{v:14s} {key:9s} seeds " + " ".join(f"{x:.5f}" for x in per_seed)
        line += f"  mean {np.mean(per_seed):.5f} +/- {np.std(per_seed, ddof=1):.5f}"
        if v != REF:
            ref_mean = np.mean([macro(REF, sd, key) for sd in SEEDS])
            wins = sum(val(v, s, sd, key) < val(REF, s, sd, key) for s in paths.DEV_SHAPES for sd in SEEDS)
            line += f"  change vs {REF}: {100 * (np.mean(per_seed) / ref_mean - 1):+.1f}%, better in {wins}/18"
        print(line)

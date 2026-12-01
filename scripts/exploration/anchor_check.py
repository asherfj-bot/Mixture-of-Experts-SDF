"""No-training comparison of anchor methods (validation queries only).

For each mesh and method: covering radius of the pool, and near-surface / all MAE
of the nearest-anchor Taubin expert. Random and k-DPP are stochastic, so they are
averaged over 5 selection seeds.
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "moe"))
import paths  # noqa: E402

paths.use_baseline()
from sdf_baseline.data import load_dataset  # noqa: E402
from anchors import covering_radius, select  # noqa: E402
from local_moe import anchor_geometry  # noqa: E402

SHAPES = ["69880", "51808", "400237", "105414", "1036318", "96779"]


def taubin_errors(arr, idx):
    pool, pn = arr["surface_points"].astype(float), arr["surface_normals"].astype(float)
    p, n = pool[idx], pn[idx]
    _, A, _ = anchor_geometry(pool, pn, p, n)
    A = A.numpy().astype(float)
    x, s = arr["val_x"].astype(float), arr["val_sdf"].astype(float)
    j = cKDTree(p).query(x)[1]
    d = x - p[j]
    Ad = np.einsum("nij,nj->ni", A[j], d)
    q = (d * n[j]).sum(1) + 0.5 * (d * Ad).sum(1)
    v = q / np.linalg.norm(n[j] + Ad, axis=1)
    near = np.abs(s) <= 0.05
    e = np.abs(v - s)
    return e[near].mean(), e.mean()


def main():
    methods = sys.argv[1:] or ["random", "fps", "spectral", "kdpp"]
    seeds = {"random": range(5), "kdpp": range(5)}
    table = {m: [] for m in methods}
    for sh in SHAPES:
        arr, _ = load_dataset(paths.DEV_DATA / f"{sh}.npz")
        pool, pn = arr["surface_points"].astype(float), arr["surface_normals"].astype(float)
        for m in methods:
            res = []
            for sd in seeds.get(m, [2026]):
                idx = select(pool, pn, 64, m, seed=sd)
                res.append((covering_radius(pool, idx), *taubin_errors(arr, idx)))
            table[m].append(np.mean(res, axis=0))
        print(sh, "  ".join(f"{m}: cov {table[m][-1][0]:.3f} near {table[m][-1][1]:.4f}" for m in methods), flush=True)
    print("\nMEAN over six meshes (validation)")
    for m in methods:
        a = np.array(table[m])
        print(f"  {m:9s} covering radius {a[:, 0].mean():.3f}  near MAE {a[:, 1].mean():.4f}  all MAE {a[:, 2].mean():.4f}")


if __name__ == "__main__":
    main()

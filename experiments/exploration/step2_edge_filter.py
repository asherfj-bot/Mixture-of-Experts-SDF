"""Step 2: curvature fit restricted to normal-consistent neighbours.

Same setup as step 1 (K=64 anchors, nearest-anchor expert, no training), but
each anchor's quadric is fitted only on pool neighbours whose face normal agrees
with the anchor normal: nu_i . n_j >= c. If fewer than MIN_KEEP neighbours
survive, the anchor gets zero curvature (falls back to the tangent plane).

The threshold c is chosen on the VALIDATION queries (mean near-surface MAE over
the six Thingi10K meshes, FPS anchors); test queries are only used for the
final report.
"""
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_quadric_check as s1  # noqa: E402  (reuses loaders, box SDF, expert formulas)

data = s1.data
SEED, K, M_NEIGH, KAPPA_MAX, MIN_KEEP = 2026, 64, 30, 50.0, 6
THRESHOLDS = (None, 0.99, 0.95, 0.9, 0.8)  # None = no filter (step 1)


def load(shape):
    if shape in s1.THINGI_IDS:
        arrays, _ = data.load_dataset(f"{s1.THINGI_DIR}/{shape}.npz")
        return arrays
    sizes = dict(seed=SEED, n_train=16, n_val=8192, n_test=16384, n_surface=8192)
    if shape in ("sphere", "torus"):
        return data.prepare_analytic(shape, **sizes)[0]
    return data._prepare(s1.box_surface, s1.box_sdf, n_surface_eval=None, **sizes)[0]


def fit_frames(pool, pool_n, anchors, normals, c):
    _, idx = cKDTree(pool).query(anchors, k=M_NEIGH)
    A, n_flat = [], 0
    for p, n, nb in zip(anchors, normals, idx):
        if c is not None:
            nb = nb[pool_n[nb] @ n >= c]
        if len(nb) < MIN_KEEP:
            A.append(np.zeros((3, 3)))
            n_flat += 1
            continue
        d = pool[nb] - p
        proj = d - np.outer(d @ n, n)
        _, _, vt = np.linalg.svd(proj - proj.mean(0), full_matrices=False)
        t1 = vt[0] - (vt[0] @ n) * n
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        u1, u2, h = d @ t1, d @ t2, d @ n
        design = -0.5 * np.column_stack([u1 ** 2, 2 * u1 * u2, u2 ** 2])
        (al, ga, de), *_ = np.linalg.lstsq(design, h, rcond=None)
        evals, evecs = np.linalg.eigh(np.array([[al, ga], [ga, de]]))
        evals = np.clip(evals, -KAPPA_MAX, KAPPA_MAX)
        T = np.column_stack([t1, t2])
        A.append(T @ evecs @ np.diag(evals) @ evecs.T @ T.T)
    return np.array(A), n_flat


def near_errors(arr, split, method, c):
    pool, pool_n = arr["surface_points"].astype(float), arr["surface_normals"].astype(float)
    x, s = arr[f"{split}_x"].astype(float), arr[f"{split}_sdf"].astype(float)
    p, n, _ = data.select_anchors(pool, pool_n, K, method=method, seed=SEED)
    A, n_flat = fit_frames(pool, pool_n, p, n, c)
    j = cKDTree(p).query(x)[1]
    vals = s1.expert_values(x, p[j], n[j], A[j])
    near = np.abs(s) <= 0.05
    out = {k: (np.abs(v - s)[near].mean(), np.abs(v - s).mean()) for k, v in vals.items()}
    return out, n_flat


def main():
    meshes = list(s1.THINGI_IDS)
    arrays = {sh: load(sh) for sh in meshes + ["sphere", "torus", "box"]}

    # ---- 1. choose threshold on validation (Thingi10K meshes, FPS, Taubin near MAE)
    print("VALIDATION: mean near-surface MAE over six meshes (FPS anchors)")
    best, best_score = None, np.inf
    for c in THRESHOLDS:
        res = [near_errors(arrays[m], "val", "fps", c)[0] for m in meshes]
        taub = np.mean([r["taubin"][0] for r in res])
        quad = np.mean([r["quadric"][0] for r in res])
        tan = np.mean([r["tangent"][0] for r in res])
        print(f"  c={str(c):5s}  tangent {tan:.4f}  quadric {quad:.4f}  taubin {taub:.4f}")
        if taub < best_score:
            best, best_score = c, taub
    print(f"  -> chosen threshold c = {best}\n")

    # ---- 2. report on test: tangent vs Taubin(step 1, unfiltered) vs filtered quadric/Taubin
    print("TEST: near-surface MAE / all-points MAE")
    for method in ("fps", "random"):
        print(f"[{method} anchors]")
        print(f"  {'shape':8s} {'tangent':>15s} {'taubin step1':>15s} "
              f"{'quadric filt':>15s} {'taubin filt':>15s}  flat anchors")
        wins = 0
        for sh in meshes + ["sphere", "torus", "box"]:
            r0, _ = near_errors(arrays[sh], "test", method, None)
            r1, n_flat = near_errors(arrays[sh], "test", method, best)
            cells = [r0["tangent"], r0["taubin"], r1["quadric"], r1["taubin"]]
            if sh in meshes and r1["taubin"][0] < r0["tangent"][0]:
                wins += 1
            print(f"  {sh:8s} " + " ".join(f"{a:.4f} / {b:.4f}" for a, b in cells)
                  + f"  {n_flat}/{K}")
        print(f"  filtered Taubin beats tangent near-surface on {wins}/6 meshes\n")


if __name__ == "__main__":
    main()

"""Step 1: no-training check of tangent vs. quadric vs. Taubin experts.

Each test query is assigned to its nearest anchor (the beta -> infinity limit of
modulated attention), and that single expert's value is compared with the true
SDF. Curvatures are estimated from the surface pool only (PCA frame + least-
squares quadric fit), exactly as they would be for a real mesh.
"""
import importlib.util
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "moe"))
import paths  # noqa: E402

# Load the team's data.py directly (the package __init__ imports torch, not needed here).
_spec = importlib.util.spec_from_file_location("data", paths.BASELINE / "sdf_baseline" / "data.py")
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)

SEED, K, M, M_NEIGH, KAPPA_MAX = 2026, 64, 8192, 30, 50.0
BOX = np.array([0.6, 0.4, 0.3])  # half-extents of the sharp-edged test box


# ---------- box: analytic SDF and area-uniform surface sampler ----------
def box_sdf(x):
    q = np.abs(x) - BOX
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)


def box_surface(n, rng):
    a, b, c = BOX
    areas = np.array([b * c, b * c, a * c, a * c, a * b, a * b])
    face = rng.choice(6, size=n, p=areas / areas.sum())
    pts = rng.uniform(-1, 1, size=(n, 3)) * BOX
    normals = np.zeros((n, 3))
    axis, sign = face // 2, np.where(face % 2 == 0, 1.0, -1.0)
    pts[np.arange(n), axis] = sign * BOX[axis]
    normals[np.arange(n), axis] = sign
    return pts, normals


THINGI_IDS = tuple(paths.DEV_SHAPES)
THINGI_DIR = str(paths.DEV_DATA)


def load_shape(name):
    if name in THINGI_IDS:
        arrays, _ = data.load_dataset(f"{THINGI_DIR}/{name}.npz")
        return arrays
    sizes = dict(seed=SEED, n_train=16, n_val=16, n_test=16384, n_surface=M)
    if name in ("sphere", "torus"):
        arrays, _ = data.prepare_analytic(name, **sizes)
    else:
        arrays, _ = data._prepare(box_surface, box_sdf, n_surface_eval=None, **sizes)
    return arrays


# ---------- step A + B: local frame and curvature per anchor ----------
def fit_frames(pool, anchors, normals):
    tree = cKDTree(pool)
    _, idx = tree.query(anchors, k=M_NEIGH)
    A, kappas = [], []
    for p, n, nb in zip(anchors, normals, idx):
        d = pool[nb] - p
        # tangent basis: PCA of neighbours projected onto the plane normal to n
        proj = d - np.outer(d @ n, n)
        _, _, vt = np.linalg.svd(proj - proj.mean(0), full_matrices=False)
        t1 = vt[0] - (vt[0] @ n) * n
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        u1, u2, h = d @ t1, d @ t2, d @ n
        # h = -1/2 (alpha u1^2 + 2 gamma u1 u2 + delta u2^2)
        design = -0.5 * np.column_stack([u1 ** 2, 2 * u1 * u2, u2 ** 2])
        (al, ga, de), *_ = np.linalg.lstsq(design, h, rcond=None)
        H = np.array([[al, ga], [ga, de]])
        evals, evecs = np.linalg.eigh(H)
        evals = np.clip(evals, -KAPPA_MAX, KAPPA_MAX)
        T = np.column_stack([t1, t2])
        A.append(T @ evecs @ np.diag(evals) @ evecs.T @ T.T)
        kappas.append(evals[::-1])  # kappa1 >= kappa2
    return np.array(A), np.array(kappas)


def expert_values(x, p, n, A):
    d = x - p
    tangent = np.einsum("ij,ij->i", d, n)
    quad = tangent + 0.5 * np.einsum("ij,ijk,ik->i", d, A, d)
    grad = n + np.einsum("ijk,ik->ij", A, d)
    taubin = quad / np.linalg.norm(grad, axis=1)
    return {"tangent": tangent, "quadric": quad, "taubin": taubin}


def torus_true_kappas(p):
    rxy = np.linalg.norm(p[:, :2], axis=1)
    theta = np.arctan2(p[:, 2], rxy - 0.55)
    k_minor = np.full(len(p), 1 / 0.2)
    k_major = np.cos(theta) / (0.55 + 0.2 * np.cos(theta))
    return np.sort(np.column_stack([k_minor, k_major]), axis=1)[:, ::-1]


def main():
    print(f"K={K} anchors, pool M={M}, {M_NEIGH} neighbours per fit, nearest-anchor assignment\n")
    shapes = sys.argv[1:] or ["sphere", "torus", "box"]
    for shape in shapes:
        arr = load_shape(shape)
        pool, pool_n = arr["surface_points"].astype(float), arr["surface_normals"].astype(float)
        x, s = arr["test_x"].astype(float), arr["test_sdf"].astype(float)
        for method in ("random", "fps"):
            p, n, _ = data.select_anchors(pool, pool_n, K, method=method, seed=SEED)
            A, kap = fit_frames(pool, p, n)
            j = cKDTree(p).query(x)[1]
            vals = expert_values(x, p[j], n[j], A[j])
            near = np.abs(s) <= 0.05
            row = "  ".join(
                f"{k:8s} all {np.abs(v - s).mean():.4f} near {np.abs(v - s)[near].mean():.4f}"
                for k, v in vals.items())
            print(f"{shape:6s} {method:6s} | {row}")
            if method == "random":
                if shape == "sphere":
                    print(f"         curvature check: mean kappa {kap.mean():.3f} (true {1/0.6:.3f})")
                elif shape == "torus":
                    err = np.abs(kap - torus_true_kappas(p)).mean()
                    print(f"         curvature check: mean |kappa_est - kappa_true| = {err:.3f}")
                elif shape == "box":
                    print(f"         curvature check: anchors with max|kappa| > 1: "
                          f"{(np.abs(kap).max(1) > 1).sum()}/{K} (flat faces should give ~0)")
        print()


if __name__ == "__main__":
    main()

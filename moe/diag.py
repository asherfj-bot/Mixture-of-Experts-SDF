"""Diagnostics on trained checkpoints (validation points only).

Needs checkpoints from run_diag.sh (seed 0, 10k steps, saved with --save) in $SDF_RUNS/diag.
For each variant and dev shape:
  1. reproducibility: rerun test MAE minus the stored final run (when both exist)
  2. learned beta
  3. attention: spread of the query-key term vs the distance term over the neighbours,
     effective number of experts, weight on nearest / farthest active neighbour, and (softmax
     models) the error change if the query-key term is dropped at inference (no retraining)
  4. jumps where the set of nearest anchors changes (vs a control at random points)
  5. eikonal error: mean | ||grad f|| - 1 | near the surface and overall
  6. inference throughput (1 CPU thread)
Writes $SDF_RUNS/diag/diag_<VARIANT>.json.
usage: python diag.py [VARIANT ...]   (default: v5_K512_w103 B0_wide)
"""
import json
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import train_dev as td  # noqa: E402
from sdf_baseline.data import load_dataset  # noqa: E402

SHAPES = paths.DEV_SHAPES
DIAG = str(paths.RUNS / "diag")
EPS = 1e-5
torch.set_num_threads(1)


def load(variant, shape, ckpt_dir=DIAG):
    arrays, _ = load_dataset(paths.DEV_DATA / f"{shape}.npz")
    model = td.build(variant, arrays, 0)
    model.load_state_dict(torch.load(f"{ckpt_dir}/{variant}_{shape}.pt")["state"])
    model.eval()
    return model, arrays


def expert_values(m, x, idx):
    p, n = m.centers[idx], m.normals[idx]
    off = x[:, None, :] - p
    base = (off * n).sum(-1) if m.base == "tangent" else torch.zeros(off.shape[:2])
    if m.residual_input == "raw_code":
        z = torch.cat([off, p, n, m.codes[idx]], -1)
    elif m.residual_input == "offset_code":
        z = torch.cat([off, m.codes[idx]], -1)
    else:
        z = torch.cat([off, p, n], -1)
    return base + m.residual(z).squeeze(-1)


@torch.no_grad()
def attention_stats(m, x, s):
    idx, d2, _ = m._neighbours(x)
    beta = F.softplus(m.raw_beta)
    s_d = -beta * d2
    out = {"beta": float(beta), "d1_median": float(d2[:, 0].sqrt().median()),
           "dlast_median": float(d2[:, -1].sqrt().median())}
    _, a = m.attention(x)                       # the model's actual weights (any weighting)
    if m.use_attention_mlp:
        s_qk = m.scores(x, idx)
        out["qk_over_dist_spread"] = float((s_qk.std(1) / s_d.std(1)).median())
        out["dominant_not_nearest"] = float((a.argmax(1) != 0).float().mean())
    if m.use_attention_mlp and m.weighting == "softmax":
        vals = expert_values(m, x, idx)
        full = (a * vals).sum(-1)
        dist_only = (s_d.softmax(-1) * vals).sum(-1)
        near = s.abs() <= 0.05
        out["mae_full"] = float((full - s).abs().mean())
        out["mae_drop_qk_at_inference"] = float((dist_only - s).abs().mean())
        out["near_mae_full"] = float((full - s)[near].abs().mean())
        out["near_mae_drop_qk_at_inference"] = float((dist_only - s)[near].abs().mean())
    out["n_eff"] = float((1 / (a ** 2).sum(1)).median())
    out["w_nearest"] = float(a[:, 0].median())
    out["w_last_mean"] = float(a[:, -1].mean())   # weight on the farthest active neighbour
    return out


@torch.no_grad()
def jump_stats(m, x, rng):
    k = m.k_top
    d2 = torch.cdist(x, m.centers, compute_mode="donot_use_mm_for_euclid_dist").square()
    _, order = torch.topk(d2, k + 1, largest=False)
    pk, pk1 = m.centers[order[:, k - 1]], m.centers[order[:, k]]
    u = F.normalize(pk1 - pk, dim=1)
    mid = (pk + pk1) / 2
    xs = x - ((x - mid) * u).sum(1, keepdim=True) * u        # on the k / k+1 bisector plane
    xp, xm = xs + EPS * u, xs - EPS * u
    ip, im = m._neighbours(xp)[0].sort(1)[0], m._neighbours(xm)[0].sort(1)[0]
    crossed = (ip != im).any(1)                               # neighbour set really changes
    jump = (m(xp) - m(xm)).abs()[crossed]
    # Step-size test: a true jump keeps its size when the step shrinks 10x; a steep but
    # continuous slope shrinks with it (ratio ~0.1).
    small = (m(xs + EPS / 10 * u) - m(xs - EPS / 10 * u)).abs()[crossed]
    big = jump > 1e-4
    shrink = float((small[big] / jump[big]).median()) if big.any() else float("nan")
    v = F.normalize(torch.tensor(rng.standard_normal(x.shape), dtype=torch.float32), dim=1)
    ctrl = (m(x + EPS * v) - m(x - EPS * v)).abs()
    return {"n_boundary": int(crossed.sum()),
            "jump_median": float(jump.median()), "jump_p90": float(jump.quantile(0.9)),
            "jump_frac_gt_1e-4": float((jump > 1e-4).float().mean()),
            "big_jump_size_ratio_at_10x_smaller_step": shrink,
            "ctrl_median": float(ctrl.median()), "ctrl_p90": float(ctrl.quantile(0.9))}


def eikonal(m, x, s):
    x = x.clone().requires_grad_(True)
    g = torch.autograd.grad(m(x).sum(), x)[0].norm(dim=1).detach()
    near = s.abs() <= 0.05
    return {"eik_near": float((g[near] - 1).abs().mean()), "eik_all": float((g - 1).abs().mean())}


@torch.no_grad()
def throughput(m, x):
    best = np.inf
    for _ in range(3):
        t = time.perf_counter()
        for b in x.split(4096):
            m(b)
        best = min(best, time.perf_counter() - t)
    return {"queries_per_s": len(x) / best}


def main():
    variants = sys.argv[1:] or ["v5_K512_w103", "B0_wide"]
    rng = np.random.default_rng(0)
    rows = {}
    for v in variants:
        for sh in SHAPES:
            m, arr = load(v, sh)
            x, s = torch.tensor(arr["val_x"]), torch.tensor(arr["val_sdf"])
            r = {}
            rerun = json.load(open(f"{DIAG}/{v}_{sh}.json"))
            try:
                stored = json.load(open(paths.RUNS / "final" / f"{v}_{sh}_s0.json"))
                r["test_mae_rerun_minus_stored"] = rerun["test"]["mae"] - stored["test"]["mae"]
            except (FileNotFoundError, KeyError):
                pass
            r["val_mae"] = float((m(x).detach() - s).abs().mean())
            if hasattr(m, "centers"):
                r.update(attention_stats(m, x, s))
                r.update(jump_stats(m, x, rng))
            r.update(eikonal(m, x, s))
            r.update(throughput(m, torch.tensor(arr["test_x"])))
            rows[(v, sh)] = r
            print(v, sh, {k: (round(val, 6) if isinstance(val, float) else val) for k, val in r.items()},
                  flush=True)
        keys = rows[(v, SHAPES[0])].keys()
        print(f"\n== {v}: mean over shapes")
        for k in keys:
            print(f"   {k:32s} {np.mean([rows[(v, sh)][k] for sh in SHAPES]):.6g}")
        print()
        with open(f"{DIAG}/diag_{v}.json", "w") as fh:
            json.dump({sh: rows[(v, sh)] for sh in SHAPES}, fh, indent=1)


if __name__ == "__main__":
    main()

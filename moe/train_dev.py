"""Train one (shape, variant, seed) and write metrics JSON.

Mirrors the team's protocol: Adam 1e-3, batch 512, L1 loss, minibatches drawn with
torch.Generator(seed + 1729), validation MAE every 250 steps, best checkpoint kept.
Development runs report VALIDATION metrics only; --test adds test metrics (final runs).
--save PATH also writes the best checkpoint (needed by diag.py).

usage: python train_dev.py SHAPE VARIANT SEED STEPS OUT.json [--test] [--save PATH]
The dataset folder is $SDF_DATA (default: data/thingi10k_dev_v1); see paths.py.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

paths.use_baseline()
from sdf_baseline.data import load_dataset, select_anchors  # noqa: E402
from sdf_baseline.models import build_model  # noqa: E402
from local_moe import LocalMoE, anchor_geometry  # noqa: E402

DATA = os.environ.get("SDF_DATA", str(paths.DEV_DATA))
K, ANCHOR_SEED = 64, 2026

# name -> (kind, kwargs). Anchor method is part of each variant.
VARIANTS = {
    "B0_mlp": ("repo_mlp", {}),
    "B1_dense": ("repo_dense", {"anchors": "random"}),
    # v1: local top-8 routing, tangent experts, raw residual input (closest to B1)
    "v1_top8_tangent_raw": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw")),
    "v2_top8_taubin_raw": ("local", dict(anchors="fps", k_top=8, base="taubin", residual_input="raw")),
    "v3_top8_tangent_local": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="local")),
    "v4_top8_taubin_local": ("local", dict(anchors="fps", k_top=8, base="taubin", residual_input="local")),
    # round 2: ablations around v1
    "v1_random": ("local", dict(anchors="random", k_top=8, base="tangent", residual_input="raw")),
    "v1_k4": ("local", dict(anchors="fps", k_top=4, base="tangent", residual_input="raw")),
    "v1_k16": ("local", dict(anchors="fps", k_top=16, base="tangent", residual_input="raw")),
    "v1_noquery": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw",
                                 use_attention_mlp=False)),
    "v1_beta5": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw", beta_init=5.0)),
    "v1_beta80": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw", beta_init=80.0)),
    "v1_code": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw_code")),
    "v1_global": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw",
                                global_branch=True)),
    "v1_spectral": ("local", dict(anchors="spectral", k_top=8, base="tangent", residual_input="raw")),
    # parameter-matched plain MLP: width 156 -> 74,257 params (v1 has 74,146)
    "B0_wide": ("repo_mlp", {"width": 156}),
    "v1_K128": ("local", dict(anchors="fps", n_anchors=128, k_top=8, base="tangent", residual_input="raw")),
    "v1_K256": ("local", dict(anchors="fps", n_anchors=256, k_top=8, base="tangent", residual_input="raw")),
    # round 3: combine the round-2 winners (strong locality + per-expert code)
    "v5": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw_code", beta_init=80.0)),
    "v5_b200": ("local", dict(anchors="fps", k_top=8, base="tangent", residual_input="raw_code", beta_init=200.0)),
    "v5_K128": ("local", dict(anchors="fps", n_anchors=128, k_top=8, base="tangent", residual_input="raw_code",
                              beta_init=80.0)),
    "v5_K256": ("local", dict(anchors="fps", n_anchors=256, k_top=8, base="tangent", residual_input="raw_code",
                              beta_init=80.0)),
    "v5_K512": ("local", dict(anchors="fps", n_anchors=512, k_top=8, base="tangent", residual_input="raw_code",
                              beta_init=80.0)),
    # parameter-matched (~74k, same as B0_wide / B1): narrower networks
    "v5_K256_w116": ("local", dict(anchors="fps", n_anchors=256, k_top=8, base="tangent",
                                   residual_input="raw_code", beta_init=80.0, width=116)),
    "v5_K512_w103": ("local", dict(anchors="fps", n_anchors=512, k_top=8, base="tangent",
                                   residual_input="raw_code", beta_init=80.0, width=103)),
}

# ---- simplification / improvement study (Dec 2026): one change at a time from the final recipe
REF = dict(anchors="fps", n_anchors=512, k_top=8, base="tangent", residual_input="raw_code",
           beta_init=80.0, width=103)


def _ref(**changes):
    kw = dict(REF)
    kw.update(changes)
    return ("local", kw)


VARIANTS.update({
    "S1_noqk": _ref(use_attention_mlp=False),            # weights from distance only
    "S2_notangent": _ref(base="none"),                   # no n_j^T (x - p_j) term
    "S3_offsetcode": _ref(residual_input="offset_code"),  # correction sees [x - p_j; c_j] only
    "S4_fixbeta": _ref(learn_beta=False),                # beta fixed at 80
    "S5_k4": _ref(k_top=4),                              # 4 nearest experts instead of 8
    "S6_random": _ref(anchors="random"),                 # random anchors instead of FPS
    "I1_noqk_shifted": _ref(use_attention_mlp=False, weighting="shifted"),  # continuous weights
    "I2_noqk_w143": _ref(use_attention_mlp=False, width=143),               # params back to ~74k
    "I3_qk_shifted": _ref(weighting="shifted"),   # keeps learned routing, continuous weights
    "L1_cosine": _ref(lr_schedule="cosine"),      # learning rate 1e-3 -> 1e-5, cosine
    "B0_wide_cosine": ("repo_mlp", {"width": 156, "lr_schedule": "cosine"}),
})

# ---- round 2: cumulative chain from the simplified base (4 neighbours, beta fixed at 80)
SIMPLE = dict(REF, k_top=4, learn_beta=False)
VARIANTS.update({
    "C1_k4_fixb": ("local", dict(SIMPLE)),
    "C2_tied": ("local", dict(SIMPLE, keys="code")),
    "C3_tied_shift": ("local", dict(SIMPLE, keys="code", weighting="shifted")),
    "C4_tied_shift_cos": ("local", dict(SIMPLE, keys="code", weighting="shifted", lr_schedule="cosine")),
    "C5_tied_shift_cos_K1024": ("local", dict(SIMPLE, keys="code", weighting="shifted",
                                              lr_schedule="cosine", n_anchors=1024)),
    # same parameter budget as C5, twice the anchors with half-size codes
    "C6_K2048_c8": ("local", dict(SIMPLE, keys="code", weighting="shifted", lr_schedule="cosine",
                                  n_anchors=2048, code_dim=8)),
})


def build(variant, arrays, seed):
    kind, kw = VARIANTS[variant]
    kw = dict(kw)
    anchors = kw.pop("anchors", "fps")
    n_anchors = kw.pop("n_anchors", K)
    kw.pop("lr_schedule", None)  # training option, handled in main()
    torch.manual_seed(seed)
    if kind == "repo_mlp":
        return build_model("mlp", width=kw.get("width", 128), depth=4)
    if anchors in ("random", "fps"):
        p, n, _ = select_anchors(arrays["surface_points"], arrays["surface_normals"], n_anchors,
                                 method=anchors, seed=ANCHOR_SEED)
    else:  # spectral / kdpp from anchors.py
        from anchors import select
        idx = select(arrays["surface_points"].astype(float), arrays["surface_normals"].astype(float),
                     n_anchors, anchors, seed=ANCHOR_SEED)
        p, n = arrays["surface_points"][idx], arrays["surface_normals"][idx]
    if kind == "repo_dense":
        return build_model("dense_moe", torch.tensor(p), torch.tensor(n), 128, 4, 32, 1.0)
    curvature = kw.get("base", "taubin") in ("quadric", "taubin") or kw.get("residual_input") == "local"
    T, A, kap = anchor_geometry(arrays["surface_points"].astype(float),
                                arrays["surface_normals"].astype(float),
                                p.astype(float), n.astype(float), curvature=curvature)
    torch.manual_seed(seed)  # init independent of geometry code path
    return LocalMoE(torch.tensor(p), torch.tensor(n), T, A, kap, **kw)


@torch.no_grad()
def predict(model, x, bs=4096):
    return torch.cat([model(b) for b in x.split(bs)])


def metrics(pred, y):
    e = (pred - y).abs()
    near = y.abs() <= 0.05
    valid = y.abs() > 1e-6
    return {"mae": float(e.mean()), "near_mae": float(e[near].mean()),
            "far_mae": float(e[~near].mean()),
            "sign_acc": float((torch.sign(pred[valid]) == torch.sign(y[valid])).float().mean())}


def main():
    shape, variant, seed, steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    with_test = "--test" in sys.argv
    torch.set_num_threads(1)
    arrays, _ = load_dataset(f"{DATA}/{shape}.npz")
    t = lambda k: torch.tensor(arrays[k], dtype=torch.float32)
    tx, ty, vx, vy = t("train_x"), t("train_sdf"), t("val_x"), t("val_sdf")
    model = build(variant, arrays, seed)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = VARIANTS[variant][1].get("lr_schedule", "const")
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
             if schedule == "cosine" else None)
    gen = torch.Generator().manual_seed(seed + 1729)
    best, best_state, best_step, start = np.inf, None, 0, time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(len(tx), (512,), generator=gen)
        opt.zero_grad(set_to_none=True)
        loss = (model(tx[idx]) - ty[idx]).abs().mean()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step % 250 == 0 or step == steps:
            model.eval()
            v = float((predict(model, vx) - vy).abs().mean())
            model.train()
            if v < best:
                best, best_state, best_step = v, copy.deepcopy(model.state_dict()), step
    model.load_state_dict(best_state)
    model.eval()
    res = {"shape": shape, "variant": variant, "seed": seed, "steps": steps, "best_step": best_step,
           "params": params, "train_seconds": time.time() - start,
           "val": metrics(predict(model, vx), vy)}
    raw_beta = getattr(model, "raw_beta", None)
    if raw_beta is not None:
        res["beta"] = float(torch.nn.functional.softplus(raw_beta.detach()))
    if with_test:
        res["test"] = metrics(predict(model, t("test_x")), t("test_sdf"))
    if "--save" in sys.argv:
        torch.save({"state": best_state, "variant": variant, "shape": shape, "seed": seed},
                   sys.argv[sys.argv.index("--save") + 1])
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("shape", "variant", "params", "best_step")}),
          {k: round(v, 5) for k, v in res["val"].items()})


if __name__ == "__main__":
    main()

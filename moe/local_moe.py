"""Local mixture-of-experts SDF variants for Project 2 (development code).

f(x) = g(x) + sum_{j in N_k(x)} a_j(x) [ E_j(x) + r_psi(z_j(x)) ]

  N_k(x)  k nearest anchors (all K if k is None -> dense)
  E_j     base expert: tangent | quadric | taubin
  a_j     softmax over N_k(x) of  q(x).k_j / tau - beta ||x - p_j||^2
  r_psi   shared correction MLP, input 'raw' [x-p_j, p_j, n_j] or
          'local' [u1, u2, h, kappa1, kappa2, c_j] (anchor frame + learned code)
  g       optional small global MLP (off by default)
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F


def mlp(i, o, width, depth):
    layers = [nn.Linear(i, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers += [nn.Linear(width, width), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(width, o))


# ----------------------------------------------------------------- geometry
def anchor_geometry(pool, pool_n, anchors, normals, m=30, kappa_max=50.0, curvature=True):
    """Per-anchor frame T=[t1;t2;n] (rows), shape operator A, curvatures (k1>=k2)."""
    _, idx = cKDTree(pool).query(anchors, k=m)
    T, A, K = [], [], []
    for p, n, nb in zip(anchors, normals, idx):
        d = pool[nb] - p
        proj = d - np.outer(d @ n, n)
        _, _, vt = np.linalg.svd(proj - proj.mean(0), full_matrices=False)
        t1 = vt[0] - (vt[0] @ n) * n
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        evals, W = np.zeros(2), np.eye(2)
        if curvature:
            u1, u2, h = d @ t1, d @ t2, d @ n
            design = -0.5 * np.column_stack([u1 ** 2, 2 * u1 * u2, u2 ** 2])
            (al, ga, de), *_ = np.linalg.lstsq(design, h, rcond=None)
            evals, W = np.linalg.eigh(np.array([[al, ga], [ga, de]]))
            evals, W = np.clip(evals[::-1], -kappa_max, kappa_max), W[:, ::-1]
        B = np.column_stack([t1, t2])
        e = B @ W  # principal directions in 3D (columns)
        T.append(np.stack([e[:, 0], e[:, 1], n]))
        A.append(e @ np.diag(evals) @ e.T)
        K.append(evals)
    f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
    return f(T), f(A), f(K)


# -------------------------------------------------------------------- model
class LocalMoE(nn.Module):
    def __init__(self, centers, normals, frames, shape_ops, kappas, *, k_top=8,
                 base="taubin", residual_input="local", code_dim=16, keys="free",
                 width=128, depth=4, query_dim=32, tau=1.0, beta_init=20.0,
                 learn_beta=True, global_branch=False, use_attention_mlp=True, weighting="softmax"):
        super().__init__()
        if weighting not in ("softmax", "shifted"):
            raise ValueError("weighting must be 'softmax' or 'shifted'")
        if weighting == "shifted" and k_top is None:
            raise ValueError("shifted weighting needs top-k routing")
        self.weighting = weighting
        for name, t in dict(centers=centers, normals=normals, frames=frames,
                            shape_ops=shape_ops, kappas=kappas).items():
            self.register_buffer(name, torch.as_tensor(t, dtype=torch.float32))
        K = centers.shape[0]
        self.k_top = None if k_top is None or k_top >= K else int(k_top)
        self.base, self.residual_input, self.keys_mode = base, residual_input, keys
        self.tau = tau
        self.use_attention_mlp = use_attention_mlp
        if use_attention_mlp:
            self.query = mlp(3, query_dim, width, 2)
            if keys == "free":
                self.keys = nn.Parameter(torch.randn(K, query_dim) / math.sqrt(query_dim))
            elif keys == "code":  # key_j = W c_j: one learned vector per expert
                if residual_input not in ("raw_code", "offset_code", "local"):
                    raise ValueError("tied keys need per-expert codes")
                self.key_proj = nn.Linear(code_dim, query_dim, bias=False)
        raw_beta = math.log(math.expm1(beta_init)) if beta_init > 0 else -20.0
        self.raw_beta = nn.Parameter(torch.tensor(raw_beta), requires_grad=learn_beta)
        if residual_input == "local":
            self.codes = nn.Parameter(torch.zeros(K, code_dim))
            in_dim = 5 + code_dim
        elif residual_input == "raw_code":
            self.codes = nn.Parameter(torch.zeros(K, code_dim))
            in_dim = 9 + code_dim
        elif residual_input == "offset_code":
            self.codes = nn.Parameter(torch.zeros(K, code_dim))
            in_dim = 3 + code_dim
        else:
            in_dim = 9
        self.residual = mlp(in_dim, 1, width, depth)
        self.global_net = mlp(3, 1, 64, 2) if global_branch else None

    def _neighbours(self, x):
        """Return (idx, d2, thr): neighbour indices, their squared distances (ascending
        for top-k) and, for shifted weighting, the (k+1)-th smallest squared distance."""
        d2 = torch.cdist(x, self.centers).square()  # (N, K)
        if self.k_top is None:
            idx = torch.arange(self.centers.shape[0], device=x.device).expand(len(x), -1)
            return idx, d2, None
        if self.weighting == "shifted":
            d2k, idx = torch.topk(d2, self.k_top + 1, dim=1, largest=False)
            return idx[:, :-1], d2k[:, :-1], d2k[:, -1:]
        d2k, idx = torch.topk(d2, self.k_top, dim=1, largest=False)
        return idx, d2k, None

    def _keys(self, idx):
        if self.keys_mode == "free":
            return self.keys[idx]
        if self.keys_mode == "code":
            return self.key_proj(self.codes[idx])
        return self.query(self.centers[idx])

    def scores(self, x, idx):
        """Learned routing scores q(x).k_j / tau for the neighbours idx: (N, k)."""
        return (self.query(x)[:, None, :] * self._keys(idx)).sum(-1) / self.tau

    def attention(self, x):
        """Return (idx, a): neighbour indices and their weights (rows sum to 1)."""
        idx, d2, thr = self._neighbours(x)
        beta = F.softplus(self.raw_beta)
        if self.weighting == "shifted":
            # w_j = exp(-b d_j^2) - exp(-b d_(k+1)^2), computed relative to the nearest anchor.
            # The weight of the k-th neighbour reaches 0 exactly when it ties with the
            # (k+1)-th, so swapping them changes nothing: the field is continuous.
            nearest = d2[:, :1]
            w = torch.exp(-beta * (d2 - nearest)) - torch.exp(-beta * (thr - nearest))
            if self.use_attention_mlp:
                # learned routing score times the vanishing distance factor: still continuous
                s = self.scores(x, idx)
                w = w * torch.exp(s - s.max(-1, keepdim=True).values)
            return idx, w / (w.sum(-1, keepdim=True) + 1e-12)
        logits = -beta * d2
        if self.use_attention_mlp:
            logits = logits + self.scores(x, idx)
        return idx, logits.softmax(-1)

    def forward(self, x):
        idx, a = self.attention(x)                        # (N, k)
        p, n = self.centers[idx], self.normals[idx]       # (N, k, 3)
        off = x[:, None, :] - p
        h = (off * n).sum(-1)
        if self.base == "tangent":
            base = h
        elif self.base == "none":
            base = torch.zeros_like(h)
        else:
            A = self.shape_ops[idx]                           # (N, k, 3, 3)
            Ad = torch.einsum("nkij,nkj->nki", A, off)
            quad = h + 0.5 * (off * Ad).sum(-1)
            base = quad if self.base == "quadric" else quad / torch.linalg.vector_norm(n + Ad, dim=-1)
        if self.residual_input == "local":
            loc = torch.einsum("nkij,nkj->nki", self.frames[idx], off)   # (u1, u2, h)
            z = torch.cat([loc, self.kappas[idx], self.codes[idx]], -1)
        elif self.residual_input == "raw_code":
            z = torch.cat([off, p, n, self.codes[idx]], -1)
        elif self.residual_input == "offset_code":
            z = torch.cat([off, self.codes[idx]], -1)
        else:
            z = torch.cat([off, p, n], -1)
        values = base + self.residual(z).squeeze(-1)
        out = (a * values).sum(-1)
        if self.global_net is not None:
            out = out + self.global_net(x).squeeze(-1)
        return out

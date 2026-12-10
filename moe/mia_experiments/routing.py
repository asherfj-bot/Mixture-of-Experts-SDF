"""C6 shifted distance weighting with sparse query/key scores and values."""

import torch

from .common import use_reference

use_reference()
from experiments.sparse_learned_router.model import SparseLearnedRouter

DEFAULT_BETA = 80.0


def content_scores(gate, x, active_ids):
    return (gate.query(x)[:, None, :] * gate.keys[active_ids]).sum(-1) / gate.temperature


def shifted_weights(d2, cutoff_d2, content, beta):
    # Match LocalMoE.attention: nearest-relative distances and row-max-relative scores.
    nearest = d2[:, :1]
    weights = torch.exp(-beta * (d2 - nearest)) - torch.exp(-beta * (cutoff_d2 - nearest))
    weights = weights * torch.exp(content - content.max(dim=1, keepdim=True).values)
    return weights / (weights.sum(dim=1, keepdim=True) + 1e-12)


class ShiftedSparseRouter(SparseLearnedRouter):
    def __init__(self, centers, normals, neighbors, seed, beta):
        super().__init__(centers, normals, neighbors, seed)
        self.beta = beta

    def forward(self, x, neighbor_ids):
        if x.ndim != 2 or x.shape[1] != 3:
            raise ValueError("Expected normalized coordinates with shape (N, 3)")
        if neighbor_ids.shape != (len(x), self.neighbors + 1) or neighbor_ids.dtype != torch.long:
            raise ValueError("Provide ordered active sites followed by the cutoff site")
        centers = self.gate.centers[neighbor_ids]
        offsets = x[:, None, :] - centers
        active_ids = neighbor_ids[:, :-1]
        active_offsets = offsets[:, :-1]
        active_centers = centers[:, :-1]
        normals = self.gate.normals[active_ids]
        d2 = offsets.square().sum(dim=-1)
        content = content_scores(self.gate, x, active_ids)
        weights = shifted_weights(d2[:, :-1], d2[:, -1:], content, self.beta)

        # Match SparseLearnedRouter.forward's tangent plane and spline inputs.
        planes = (active_offsets * normals).sum(dim=-1)
        residuals = self.residual(torch.cat((active_offsets, active_centers, normals), dim=-1))
        return (weights * (planes + residuals.squeeze(-1))).sum(dim=-1)

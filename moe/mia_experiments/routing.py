"""C6 shifted distance weighting with sparse query/key scores and values."""

import torch
from torch.nn.functional import normalize

from .common import use_reference

use_reference()
from experiments.sparse_learned_router.model import SparseLearnedRouter

DEFAULT_BETA = 80.0


def content_scores(gate, x, active_ids, qk_temperature=None):
    queries, keys = gate.query(x), gate.keys[active_ids]
    temperature = gate.temperature
    if qk_temperature is not None:
        # The norm floor keeps zero vectors finite in the forward and backward passes.
        queries, keys = normalize(queries, dim=-1, eps=1e-8), normalize(keys, dim=-1, eps=1e-8)
        temperature = qk_temperature
    return (queries[:, None, :] * keys).sum(-1) / temperature


class NormalizedSparseGate(torch.nn.Module):
    """Reuse the initialized reference gate parameters with cosine content scores."""

    def __init__(self, gate, qk_temperature):
        super().__init__()
        self.register_buffer("centers", gate.centers)
        self.register_buffer("normals", gate.normals)
        self.query = gate.query
        self.keys = gate.keys
        self.temperature = gate.temperature
        self.qk_temperature = qk_temperature

    def forward(self, x, rows, offsets):
        logits = -offsets.square().sum(dim=-1).clamp_min(1e-12).log()
        scores = content_scores(self, x, rows.reshape(offsets.shape[:2]), self.qk_temperature)
        return (logits + scores).softmax(dim=1)


class NormalizedSparseRouter(SparseLearnedRouter):
    def __init__(self, centers, normals, neighbors, seed, *, qk_temperature):
        super().__init__(centers, normals, neighbors, seed)
        self.gate = NormalizedSparseGate(self.gate, qk_temperature)


def shifted_weights(d2, cutoff_d2, content, beta):
    # Match LocalMoE.attention: nearest-relative distances and row-max-relative scores.
    nearest = d2[:, :1]
    weights = torch.exp(-beta * (d2 - nearest)) - torch.exp(-beta * (cutoff_d2 - nearest))
    weights = weights * torch.exp(content - content.max(dim=1, keepdim=True).values)
    return weights / (weights.sum(dim=1, keepdim=True) + 1e-12)


def cutoff_gaps(x, centers):
    """Compute d_cutoff² - d_active² in FP64 before forming squared distances."""
    sites = centers.double()
    active, cutoff = sites[:, :-1], sites[:, -1:]
    return ((cutoff - active) * (cutoff + active - 2 * x.double()[:, None, :])).sum(-1)


def stable_shifted_weights(gaps, content, beta):
    """Normalize shifted geometric weights and learned scores jointly in log space."""
    if (gaps < -1e-12).any():
        raise ValueError("An active anchor is farther than the cutoff anchor")
    positive = gaps > 0
    if not positive.any(dim=1).all():
        raise ValueError("Shifted weights are undefined when all active anchors tie the cutoff")
    # A finite placeholder avoids differentiating log(0) on masked entries.
    # At an exact tie the zero-weight branch is masked. Positive gaps retain
    # their derivatives, including arbitrarily close to a representable tie.
    safe_gaps = torch.where(positive, gaps, 1.0)
    log_geometry = beta * (gaps - gaps.amax(dim=1, keepdim=True))
    log_geometry = log_geometry + torch.log(-torch.expm1(-beta * safe_gaps))
    logits = (log_geometry + content.double()).masked_fill(~positive, -torch.inf)
    return logits.softmax(dim=1).to(content.dtype)


class ShiftedSparseRouter(SparseLearnedRouter):
    def __init__(self, centers, normals, neighbors, seed, beta, *, stable=False, qk_temperature=None):
        super().__init__(centers, normals, neighbors, seed)
        self.beta = beta
        self.stable = stable
        self.qk_temperature = qk_temperature

    def routing_weights(self, x, centers, offsets, content):
        if self.stable:
            return stable_shifted_weights(cutoff_gaps(x, centers), content, self.beta)
        d2 = offsets.square().sum(dim=-1)
        return shifted_weights(d2[:, :-1], d2[:, -1:], content, self.beta)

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
        content = content_scores(self.gate, x, active_ids, self.qk_temperature)
        weights = self.routing_weights(x, centers, offsets, content)

        # Match SparseLearnedRouter.forward's tangent plane and spline inputs.
        planes = (active_offsets * normals).sum(dim=-1)
        residuals = self.residual(torch.cat((active_offsets, active_centers, normals), dim=-1))
        return (weights * (planes + residuals.squeeze(-1))).sum(dim=-1)

"""Compare sparse and shifted routing weights on synthetic geometry."""

import torch

from .common import OUTPUTS, SEED
from .routing import DEFAULT_BETA, SparseLearnedRouter, content_scores, shifted_weights
from experiments.sparse_learned_router.geometry import NeighborIndex


@torch.inference_mode()
def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    torch.manual_seed(SEED)
    centers = torch.randn(64, 3)
    normals = torch.nn.functional.normalize(torch.randn_like(centers), dim=1)
    gate = SparseLearnedRouter(centers, normals, neighbors=4, seed=SEED).gate
    x = torch.tensor([[0.1, -0.2, 0.05]])
    ids = torch.as_tensor(NeighborIndex(centers).query(x.numpy(), 5))
    active = ids[:, :-1]
    offsets = x[:, None, :] - centers[ids]
    d2 = offsets.square().sum(dim=-1)
    content = content_scores(gate, x, active)
    sparse = gate(x, active.flatten(), offsets[:, :-1])

    betas = (1, 2, 5, 10, 20, 40, DEFAULT_BETA)
    shifted = torch.cat([shifted_weights(d2[:, :-1], d2[:, -1:], content, beta) for beta in betas])
    distance_only = shifted_weights(d2[:, :-1], d2[:, -1:], torch.zeros_like(content), DEFAULT_BETA)
    torch.testing.assert_close(sparse.sum(dim=1), torch.ones(1))
    torch.testing.assert_close(distance_only.sum(dim=1), torch.ones(1))
    torch.testing.assert_close(shifted.sum(dim=1), torch.ones(len(betas)))
    # At a fourth/fifth distance tie, the fourth expert's contribution vanishes.
    tie = shifted_weights(d2[:, :-1], d2[:, -2:-1], content, DEFAULT_BETA)
    torch.testing.assert_close(tie[:, -1], torch.zeros(1))

    print(f"Nearest anchor IDs {ids.tolist()[0]}")
    print(f"Original sparse weights {sparse.tolist()[0]}")
    print(f"Shifted distance-only weights at beta={DEFAULT_BETA:g} {distance_only.tolist()[0]}")
    for beta, row in zip(betas, shifted.tolist()):
        print(f"Shifted beta={beta:g} weights {row}")

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    values = torch.cat((sparse, shifted)).numpy()
    heatmap = ax.imshow(values, aspect="auto", vmin=0, vmax=1)
    fig.colorbar(heatmap, ax=ax, label="Routing weight")
    ax.set_xticks(range(4), ("1", "2", "3", "4"))
    ax.set_yticks(range(len(values)), ("Sparse", *(f"Shifted β={beta:g}" for beta in betas)))
    ax.set_xlabel("Active expert by distance")
    for row, weights in enumerate(values):
        for col, weight in enumerate(weights):
            ax.text(col, row, f"{weight:.3f}", ha="center", va="center",
                    color="white" if weight < 0.5 else "black")
    OUTPUTS.mkdir(exist_ok=True)
    output = OUTPUTS / "routing_beta_heatmap.png"
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved heatmap to {output}")


if __name__ == "__main__":
    main()

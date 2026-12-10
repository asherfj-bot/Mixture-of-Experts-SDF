"""Compare random and FPS coverage on the same prepared mesh at K=2048."""

import argparse
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .common import COMPACT_COUNT as ANCHOR_COUNT
from .common import DEFAULT_MESH, OUTPUTS, SEED, dataset_path, use_reference

use_reference()
from baseline.sdf_baseline.data import load_dataset, select_anchors

METHODS = ("random", "fps")

SOURCE_NOTES = """C6_K2048_c8 calls baseline select_anchors with FPS and seed 2026 on its
prepared surface points and normals. The selector defaults to random, but
the sparse router explicitly calls the same implementation with FPS and
seed 2026 for all 8,192 prepared points. That call orders the full pool.
The registered sparse banks then add area-weighted raw-mesh samples with
face normals to reach 32,768 or 131,072 sites.

This ablation uses seed 0 and draws both 2,048-site banks from this mesh's
same prepared pool. Candidate-pool coverage includes zero distances at
selected sites. The independently sampled surface estimates coverage
away from the candidate sites. Both measure geometry in normalized units.
"""


def coverage_stats(distances):
    median, p95, p99 = np.percentile(distances, [50, 95, 99])
    return dict(mean=distances.mean(), median=median, p95=p95, p99=p99,
                maximum=distances.max())


def print_stats(label, distances):
    print(f"\n{label} ({len(distances['random']):,} points)")
    print(f"{'Metric':<10} {'Random':>12} {'FPS':>12} {'FPS vs random':>15}")
    fps = coverage_stats(distances["fps"])
    for metric, random_value in coverage_stats(distances["random"]).items():
        fps_value = fps[metric]
        delta = f"{100 * (fps_value - random_value) / random_value:+.2f}%" if random_value else "n/a"
        print(f"{metric:<10} {random_value:12.6f} {fps_value:12.6f} {delta:>15}")


def save_plot(coverage, mesh):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True, sharey=True,
                             layout="constrained")
    upper = 1.02 * max(samples.max() for group in coverage.values() for samples in group.values())
    for ax, (label, distances) in zip(axes, coverage.items()):
        for method in METHODS:
            x = np.sort(distances[method])
            fraction = np.arange(1, len(x) + 1) / len(x)
            ax.step(np.r_[0, x, upper], np.r_[0, fraction, 1], where="post",
                    label=method.upper() if method == "fps" else "Random")
        ax.set(title=label, xlabel="Nearest-anchor distance (normalized units)", xlim=(0, upper),
               ylim=(0, 1.02))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Fraction of surface samples covered")
    axes[1].legend(loc="lower right")
    fig.suptitle(f"Mesh {mesh} surface coverage · K={ANCHOR_COUNT:,}, seed={SEED}")
    output = OUTPUTS / f"anchor_coverage_{mesh}_k{ANCHOR_COUNT}.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=DEFAULT_MESH, help="Prepared dev mesh ID")
    args = parser.parse_args()
    dataset = dataset_path(parser, args.mesh)
    arrays, _ = load_dataset(dataset)
    points, normals = arrays["surface_points"], arrays["surface_normals"]

    print(SOURCE_NOTES)
    print(f"Mesh {args.mesh} | K={ANCHOR_COUNT} | seed={SEED} | pool size={len(points):,}")
    print("Selection preprocessing time (excludes dataset loading, indexing and coverage)")
    coverage = {"Candidate surface pool": {}, "Independent surface samples": {}}
    for method in METHODS:
        start = perf_counter()
        centers, _, _ = select_anchors(points, normals, ANCHOR_COUNT, method=method, seed=SEED)
        elapsed = perf_counter() - start
        print(f"  {method:<6} {elapsed:.6f} s")
        tree = cKDTree(centers)
        coverage["Candidate surface pool"][method] = tree.query(points, k=1)[0]
        coverage["Independent surface samples"][method] = tree.query(arrays["surface_eval_points"], k=1)[0]
    for label, distances in coverage.items():
        print_stats(label, distances)
    print(f"\nPlot saved to {save_plot(coverage, args.mesh)}")


if __name__ == "__main__":
    main()

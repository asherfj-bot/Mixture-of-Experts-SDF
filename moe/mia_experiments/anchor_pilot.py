"""Compare random and FPS at fixed K with the original sparse router."""

import argparse
from time import perf_counter

import torch

from .common import COMPACT_COUNT, DEFAULT_MESH, SEED, dataset_path, write_report
from .routing import SparseLearnedRouter
from .training import ACTIVE_EXPERTS, BATCH, LEARNING_RATE, PilotFit
from baseline.sdf_baseline.data import load_dataset, select_anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=DEFAULT_MESH)
    parser.add_argument("--steps", type=int, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    dataset = dataset_path(parser, args.mesh)
    arrays, _ = load_dataset(dataset)
    torch.set_num_threads(1)

    results = {}
    for method in ("random", "fps"):
        print(f"Running {method} for {args.steps:,} updates on mesh {args.mesh}", flush=True)
        start = perf_counter()
        centers, normals, _ = select_anchors(arrays["surface_points"], arrays["surface_normals"],
                                             COMPACT_COUNT, method=method, seed=SEED)
        fit = PilotFit(arrays, centers, normals, SparseLearnedRouter)
        results[method] = fit.results(arrays, args.steps, perf_counter() - start)
        print(results[method])

    report = dict(mesh=args.mesh, dataset=str(dataset), steps=args.steps, seed=SEED,
                  anchors=COMPACT_COUNT, neighbors=ACTIVE_EXPERTS, routing="original",
                  optimizer="Adam", learning_rate=LEARNING_RATE, batch_size=BATCH,
                  device="cpu", arms=results)
    write_report(f"sparse_anchor_{args.mesh}_k{COMPACT_COUNT}_steps{args.steps}.json", report)


if __name__ == "__main__":
    main()

"""Run one arm of the compact/augmented bank × sparse/shifted routing pilot."""

import argparse
from functools import partial
import hashlib
from io import BytesIO
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from moe.paths import RAW_MESHES
from .common import COMPACT_COUNT, DEFAULT_MESH, SEED, dataset_path, write_report
from .routing import DEFAULT_BETA, ShiftedSparseRouter, SparseLearnedRouter
from .training import ACTIVE_EXPERTS, BATCH, LEARNING_RATE, PilotFit
from baseline.sdf_baseline.data import load_dataset, select_anchors, sha256
from experiments.sparse_learned_router.geometry import prepare_geometry, sample_bank

BANK_SIZES = {"c6": COMPACT_COUNT, "sparse32k": 32768, "sparse128k": 131072}
FPS_SEED = 2026


def raw_geometry(metadata, path, mesh):
    if path.suffix.lower() == ".npz":
        return prepare_geometry(metadata, path, mesh)

    # Local dev datasets were prepared from STL. Preserve triangle order and winding
    # with the same loader as prepare_mesh, and verify provenance and normalization.
    import trimesh

    digest = sha256(path)
    if digest != metadata["source_sha256"] or metadata.get("shape") != mesh:
        raise ValueError("Raw mesh and prepared dataset do not match")
    raw = trimesh.load(path, process=False)
    if not isinstance(raw, trimesh.Trimesh) or not len(raw.faces):
        raise ValueError("Expected a nonempty triangle mesh")
    vertices, faces = raw.vertices, raw.faces
    bounds = raw.bounds
    center = bounds.mean(axis=0)
    scale = 1.6 / np.max(bounds[1] - bounds[0])
    frame = metadata["normalization"]
    if not np.array_equal(center, frame["center"]) or scale != frame["scale"]:
        raise ValueError("Raw mesh and prepared dataset coordinate frames differ")
    seed_key = f"sparse_bank_width_equal_time/oriented-extension-v1/{mesh}/{digest}"
    seed = int.from_bytes(hashlib.sha256(seed_key.encode("ascii")).digest()[:16], "big")
    return vertices, faces, center, scale, seed


def build_bank(arrays, metadata, mesh, bank, raw_path):
    count = BANK_SIZES[bank]
    if bank == "c6":
        centers, normals, _ = select_anchors(arrays["surface_points"], arrays["surface_normals"],
                                             count, method="fps", seed=FPS_SEED)
        return centers, normals
    return sample_bank(arrays, raw_geometry(metadata, raw_path, mesh), count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=DEFAULT_MESH)
    parser.add_argument("--steps", type=int, required=True, help="Optimizer updates (pilot: 2000)")
    parser.add_argument("--bank", choices=BANK_SIZES, required=True)
    parser.add_argument("--routing", choices=("sparse", "shifted"), required=True)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Shifted routing beta")
    parser.add_argument("--raw-mesh", type=Path, help="Source matching the prepared archive (default: local STL)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.beta) or args.beta <= 0:
        parser.error("--beta must be finite and positive")
    dataset = dataset_path(parser, args.mesh)
    arrays, metadata = load_dataset(dataset)
    raw_path = None
    if args.bank != "c6":
        raw_path = args.raw_mesh or RAW_MESHES / f"{args.mesh}.stl"
        if not raw_path.is_file():
            parser.error(f"Raw source missing at {raw_path}. Supply the mesh used to prepare {dataset}.")
    torch.set_num_threads(1)
    shifted = args.routing == "shifted"
    model_factory = partial(ShiftedSparseRouter, beta=args.beta) if shifted else SparseLearnedRouter
    retrieval_k = ACTIVE_EXPERTS + int(shifted)

    print(f"Mesh {args.mesh} | {args.bank} | {args.routing} | {args.steps:,} updates", flush=True)
    start = perf_counter()
    centers, normals = build_bank(arrays, metadata, args.mesh, args.bank, raw_path)
    fit = PilotFit(arrays, centers, normals, model_factory, retrieval_k)
    setup_seconds = perf_counter() - start
    results = fit.results(arrays, args.steps, setup_seconds)
    state = BytesIO()
    torch.save(fit.net.state_dict(), state)
    gate = fit.net.gate
    bank_bytes = sum(t.numel() * t.element_size() for t in (gate.centers, gate.normals, gate.keys))
    report = dict(
        mesh=args.mesh, dataset=str(dataset), dataset_sha256=sha256(dataset),
        raw_mesh=str(raw_path) if raw_path else None, source_sha256=metadata["source_sha256"],
        bank=args.bank, routing=args.routing, beta=args.beta if shifted else None,
        seed=SEED, fps_seed=FPS_SEED, training_steps=args.steps, batch_size=BATCH,
        optimizer="Adam", learning_rate=LEARNING_RATE, device="cpu", cpu_threads=1,
        checkpoint_selection="final_update", anchor_count=len(centers),
        active_experts=ACTIVE_EXPERTS, retrieved_neighbors=retrieval_k,
        learned_parameters=sum(p.numel() for p in fit.net.parameters() if p.requires_grad),
        key_dimension=gate.keys.shape[1], state_dict_bytes=state.tell(),
        anchor_bank_bytes=bank_bytes, **results,
    )
    print( "\n".join(
        f"{metric} = {value}" for metric, value in report.items() if metric != "test_metrics"
    ))
    for metric, value in results["test_metrics"].items():
        print(f"{metric} = {value}")
    beta_suffix = f"_beta{args.beta:g}" if shifted else ""
    write_report(f"combo_{args.mesh}_{args.bank}_{args.routing}{beta_suffix}_steps{args.steps}.json", report)


if __name__ == "__main__":
    main()

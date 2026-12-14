"""Run one arm of the compact/augmented bank × sparse/shifted routing pilot."""

import argparse
from functools import partial
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import torch

from moe.paths import RAW_MESHES, ROOT
from .common import COMPACT_COUNT, DEFAULT_MESH, OUTPUTS, SEED, dataset_path
from .routing import DEFAULT_BETA, NormalizedSparseRouter, ShiftedSparseRouter, SparseLearnedRouter
from .training import ACTIVE_EXPERTS, BATCH, BEST_VALIDATION, FINAL_UPDATE, LEARNING_RATE, PilotFit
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


def model_factory(routing, beta, *, stable=False, qk_temperature=None):
    if routing == "shifted":
        return partial(ShiftedSparseRouter, beta=beta, stable=stable, qk_temperature=qk_temperature)
    if qk_temperature is not None:
        return partial(NormalizedSparseRouter, qk_temperature=qk_temperature)
    return SparseLearnedRouter


def load_checkpoint(path):
    """Restore the model and index for points in the saved normalization frame.

    Query the index with config["retrieved_neighbors"] and pass those ordered
    IDs to the model. Shifted routing uses the fifth ID as its cutoff.
    """
    from .training import NeighborIndex

    saved = torch.load(path, map_location="cpu", weights_only=True)
    config, state = saved["config"], saved["model_state_dict"]
    centers, normals = state["gate.centers"], state["gate.normals"]
    factory = model_factory(config["routing"], config["beta"],
                            stable=config.get("stable_shifted", False),
                            qk_temperature=config.get("qk_temperature"))
    net = factory(centers, normals, config["active_experts"], config["seed"])
    net.load_state_dict(state)
    return net.eval(), NeighborIndex(centers), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=DEFAULT_MESH)
    parser.add_argument("--steps", type=int, required=True, help="Optimizer updates")
    parser.add_argument("--bank", choices=BANK_SIZES, required=True)
    parser.add_argument("--routing", choices=("sparse", "shifted"), required=True)
    parser.add_argument("--beta", type=float, default=DEFAULT_BETA, help="Shifted routing beta")
    parser.add_argument("--stable-shifted", action="store_true", help="Use stable shifted weights")
    parser.add_argument("--qk-temperature", type=float,
                        help="Enable L2-normalized queries and keys with this fixed temperature")
    parser.add_argument("--run-tag", help="Optional suffix for grouping runs")
    parser.add_argument("--checkpoint-selection", choices=(FINAL_UPDATE, BEST_VALIDATION),
                        default=FINAL_UPDATE)
    parser.add_argument("--raw-mesh", type=Path, help="Source matching the prepared archive (default: local STL)")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.isfinite(args.beta) or args.beta <= 0:
        parser.error("--beta must be finite and positive")
    if args.stable_shifted and args.routing != "shifted":
        parser.error("--stable-shifted requires --routing shifted")
    if args.qk_temperature is not None and (not math.isfinite(args.qk_temperature) or args.qk_temperature <= 0):
        parser.error("--qk-temperature must be finite and positive")
    if args.run_tag and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.run_tag):
        parser.error("--run-tag must be alphanumeric, with optional hyphens or underscores")
    dataset = dataset_path(parser, args.mesh)
    arrays, metadata = load_dataset(dataset)
    raw_path = None
    if args.bank != "c6":
        raw_path = args.raw_mesh or RAW_MESHES / f"{args.mesh}.stl"
        if not raw_path.is_file():
            parser.error(f"Raw source missing at {raw_path}. Supply the mesh used to prepare {dataset}.")
    torch.set_num_threads(1)
    shifted = args.routing == "shifted"
    retrieval_k = ACTIVE_EXPERTS + int(shifted)
    beta_suffix = f"_beta{args.beta:g}" if shifted else ""
    selection_suffix = "_best_validation" if args.checkpoint_selection == BEST_VALIDATION else ""
    stem = f"combo_{args.mesh}_{args.bank}_{args.routing}{beta_suffix}_steps{args.steps}{selection_suffix}"
    if args.stable_shifted:
        stem += "_stable"
    if args.qk_temperature is not None:
        stem += f"_qk_tau{args.qk_temperature}"
    if args.run_tag:
        stem += f"_{args.run_tag}"
    report_path = OUTPUTS / f"{stem}.json"
    run_path = ROOT / "mia_runs" / stem
    if report_path.exists() or run_path.exists():
        parser.error(f"Results already exist for {stem}")
    run_path.mkdir(parents=True)

    print(f"Mesh {args.mesh} | {args.bank} | {args.routing} | {args.steps:,} updates", flush=True)
    start = perf_counter()
    centers, normals = build_bank(arrays, metadata, args.mesh, args.bank, raw_path)
    factory = model_factory(args.routing, args.beta, stable=args.stable_shifted,
                            qk_temperature=args.qk_temperature)
    fit = PilotFit(arrays, centers, normals, factory, retrieval_k)
    setup_seconds = perf_counter() - start
    state = BytesIO()
    torch.save(fit.net.state_dict(), state)
    gate = fit.net.gate
    bank_bytes = sum(t.numel() * t.element_size() for t in (gate.centers, gate.normals, gate.keys))
    config = dict(
        mesh=args.mesh, dataset=str(dataset), dataset_sha256=sha256(dataset),
        raw_mesh=str(raw_path) if raw_path else None, source_sha256=metadata["source_sha256"],
        bank=args.bank, routing=args.routing, beta=args.beta if shifted else None,
        stable_shifted=args.stable_shifted, qk_temperature=args.qk_temperature,
        content_attention="original" if args.qk_temperature is None else "l2_normalized",
        content_temperature=gate.temperature if args.qk_temperature is None else args.qk_temperature,
        seed=SEED, fps_seed=FPS_SEED, training_steps=args.steps, batch_size=BATCH,
        optimizer="Adam", learning_rate=LEARNING_RATE, device="cpu", cpu_threads=1,
        checkpoint_selection=args.checkpoint_selection, anchor_count=len(centers),
        active_experts=ACTIVE_EXPERTS, retrieved_neighbors=retrieval_k,
        learned_parameters=sum(p.numel() for p in fit.net.parameters() if p.requires_grad),
        key_dimension=gate.keys.shape[1], state_dict_bytes=state.tell(),
        anchor_bank_bytes=bank_bytes, normalization=metadata.get("normalization"),
    )

    def save_checkpoint(label, record, model_state):
        path = run_path / f"{label}.pt"
        with path.open("xb") as file:
            torch.save(dict(config=dict(config, selected_step=record["step"],
                                        validation_mae=record["validation_mae"]),
                            model_state_dict=model_state), file)
        return str(path.relative_to(ROOT))

    results = fit.results(arrays, args.steps, setup_seconds, selection=args.checkpoint_selection,
                          save_checkpoint=save_checkpoint)
    loss_path = run_path / "loss_trajectory.json"
    trajectory = results.pop("loss_trajectory")
    with loss_path.open("x", encoding="utf-8") as file:
        json.dump(trajectory, file, allow_nan=False)
    report = dict(config, **results, loss_trajectory=str(loss_path.relative_to(ROOT)))
    OUTPUTS.mkdir(exist_ok=True)
    with report_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"Selected update {results['selected_step']:,} | checkpoint {results['checkpoint']}")
    for metric, value in results["test_metrics"].items():
        print(f"{metric} = {value}")
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()

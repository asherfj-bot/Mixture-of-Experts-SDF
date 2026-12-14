"""Reconstruct the selected 131k sparse and stable shifted checkpoints."""

import argparse
import csv
import json
import re
from time import perf_counter

import numpy as np
import torch
import trimesh

from moe.paths import DEV_DATA, RAW_MESHES, ROOT
from .common import OUTPUTS
from .diagnostics import BATCH, DEVICE, SURFACE_SAMPLES, SURFACE_THRESHOLD, IndexedModel
from .qk_pilot_eval import STABLE_ARMS, load_arms
from baseline.sdf_baseline.data import load_dataset, sha256
from baseline.sdf_baseline.evaluation import evaluate_surface
from experiments.benchmark.surface_metrics import triangle_metrics
from experiments.checkpoint_audit.run import reference_mesh

MESHES = ("69880", "400237", "1036318")
RESOLUTIONS = (64, 128)
ARMS = {"S": ("sparse", False, None), "C": STABLE_ARMS["C"], "E": STABLE_ARMS["E"]}
LABELS = {"S": "Original sparse", "C": "Stable shifted", "E": "Stable shifted + QK"}
CAMERA_DIRECTION = (0.55, -1., 0.65)


class TimedIndexedModel(IndexedModel):
    """Measure CPU model forward time including exact neighbor lookup."""

    def __init__(self, field):
        super().__init__(field)
        self.field_seconds = 0.

    def forward(self, x):
        start = perf_counter()
        y = super().forward(x)
        self.field_seconds += perf_counter() - start
        return y


def load_fields(mesh, arrays, metadata, digest):
    if mesh == "69880":
        tags = {"S": None, "C": "qk_pilot_density_20261214", "E": "qk_pilot_density_20261214"}
    else:
        tags = dict.fromkeys(ARMS, f"qk_pilot_geometry_{mesh}_20261214")
    fields, _ = load_arms(ARMS, tags, arrays, metadata, digest, 20000, "sparse128k", mesh)
    original = fields["S"]
    for arm, field in fields.items():
        if (not np.array_equal(field.index.centers, original.index.centers) or
                not torch.equal(field.model.gate.normals, original.model.gate.normals)):
            raise ValueError(f"{mesh} {arm}: checkpoint anchor bank differs")
        if field.config["normalization"] != metadata["normalization"]:
            raise ValueError(f"{mesh} {arm}: checkpoint normalization differs from the reference")
    return fields


def directional_normals(source, target, seed):
    """Area-sampled face normals compared with normals of the closest target faces."""
    points, face_ids = trimesh.sample.sample_surface(source, SURFACE_SAMPLES, seed=seed)
    distances, cosine = [], []
    for start in range(0, len(points), 256):
        sl = slice(start, start + 256)
        _, distance, target_faces = target.nearest.on_surface(points[sl])
        alignment = np.einsum("ij,ij->i", source.face_normals[face_ids[sl]], target.face_normals[target_faces])
        distances.append(distance)
        cosine.append(alignment.clip(-1., 1.))
    return points, np.concatenate(distances), np.concatenate(cosine)


def reconstruct(field, arrays, reference, resolution, path):
    path.mkdir(parents=True, exist_ok=False)
    model = TimedIndexedModel(field)
    cfg = dict(mesh_resolution=resolution, eval_batch_size=BATCH, surface_samples=SURFACE_SAMPLES,
               surface_threshold=SURFACE_THRESHOLD)
    result = evaluate_surface(model, arrays, cfg, DEVICE, path)
    result["field_seconds"] = model.field_seconds
    result["extraction_grid_and_export_seconds"] = result["wall_seconds"] - model.field_seconds
    if result["status"] != "ok":
        return result, None, None
    result["mesh_path"] = str((path / "reconstruction.ply").relative_to(ROOT))
    pred = trimesh.load(path / "reconstruction.ply", process=False)
    result["watertight"] = bool(pred.is_watertight)
    result["connected_components"] = len(trimesh.graph.connected_components(
        pred.face_adjacency, nodes=np.arange(len(pred.faces))))
    result["triangle_metrics"] = triangle_metrics(
        pred.vertices, pred.faces, reference.vertices, reference.faces,
        samples=SURFACE_SAMPLES, threshold=SURFACE_THRESHOLD, seed=0,
    )
    points, distance, pred_to_ref = directional_normals(pred, reference, seed=420)
    _, _, ref_to_pred = directional_normals(reference, pred, seed=421)
    dot = np.concatenate((pred_to_ref, ref_to_pred))
    result["normal_consistency"] = dict(unsigned_cosine=float(np.abs(dot).mean()),
                                        signed_cosine=float(dot.mean()))
    return result, pred, (points, distance)


def project(points, basis):
    return np.asarray(points) @ basis.T


def figures(path, mesh, reference, rendered):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.cm import ScalarMappable

    depth = np.array(CAMERA_DIRECTION)
    depth /= np.linalg.norm(depth)
    right = np.cross([0., 0., 1.], depth)
    right /= np.linalg.norm(right)
    basis = np.stack((right, np.cross(depth, right), depth))
    all_meshes = [reference] + [pred for pred, _ in rendered.values() if pred is not None]
    xy = np.concatenate([project(m.vertices, basis)[:, :2] for m in all_meshes])
    lower, upper = xy.min(0), xy.max(0)
    margin = .05 * (upper - lower)
    error_scale = Normalize(vmin=0, vmax=SURFACE_THRESHOLD, clip=True)
    for mode in ("reconstructions", "errors"):
        show_error = mode == "errors"
        columns = list(ARMS) if show_error else ["ref", *ARMS]
        fig = Figure(figsize=(3.1*len(columns), 6.3), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(len(RESOLUTIONS), len(columns), squeeze=False)
        for resolution, row in zip(RESOLUTIONS, axes):
            for arm, ax in zip(columns, row):
                pred, error = (reference, None) if arm == "ref" else rendered[resolution, arm]
                if pred is None:
                    ax.text(.5, .5, "No extracted surface", ha="center", va="center", transform=ax.transAxes)
                elif show_error:
                    points, distance = error
                    xyz = project(points, basis)
                    order = np.argsort(xyz[:, 2])
                    ax.scatter(xyz[order, 0], xyz[order, 1], c=distance[order],
                               s=3, linewidths=0, cmap="magma", norm=error_scale)
                else:
                    xyz = project(pred.vertices, basis)
                    faces = pred.faces[np.argsort(xyz[pred.faces, 2].mean(1))]
                    normals = project(pred.face_normals, basis)
                    illumination = .35 + .63*np.maximum(0., normals @ np.array([-.25, .42, .87]))
                    colors = illumination[np.argsort(xyz[pred.faces, 2].mean(1)), None] * np.array([.42, .67, .80])
                    ax.add_collection(PolyCollection(xyz[faces, :2], facecolors=colors, edgecolors="none"))
                title = "Reference mesh" if arm == "ref" else LABELS[arm]
                ax.set(title=f"{title} · {resolution}³", aspect="equal",
                       xlim=(lower[0]-margin[0], upper[0]+margin[0]),
                       ylim=(lower[1]-margin[1], upper[1]+margin[1]))
                ax.set_axis_off()
        title = f"Mesh {mesh} · " + ("sampled prediction-to-triangle error" if show_error else "zero isosurface")
        fig.suptitle(title)
        if show_error:
            fig.colorbar(ScalarMappable(norm=error_scale, cmap="magma"), ax=axes.ravel().tolist(),
                         label="Distance to reference (normalized units, clipped at 0.01)", shrink=.83)
        fig.savefig(path / f"{mesh}_{mode}.png", dpi=170)


def summary(row):
    surface = row["surface"]
    point = surface.get("metrics", {})
    triangle = surface.get("triangle_metrics", {})
    normals = surface.get("normal_consistency", {})
    return dict(
        mesh=row["mesh"], arm=row["arm"], resolution=surface["grid_resolution"],
        selected_update=row["config"]["selected_step"], anchor_count=row["config"]["anchor_count"],
        routing=row["config"]["routing"], stable_shifted=row["config"]["stable_shifted"],
        qk_temperature=row["config"]["qk_temperature"], status=surface["status"],
        chamfer_l1=point.get("chamfer_l1"), point_fscore=point.get("fscore"),
        triangle_fscore=triangle.get("surface_fscore"),
        normal_consistency=normals.get("unsigned_cosine"), signed_normal_consistency=normals.get("signed_cosine"),
        connected_components=surface.get("connected_components"), watertight=surface.get("watertight"),
        vertices=surface["n_vertices"], faces=surface["n_faces"],
        touches_grid_boundary=surface["touches_domain_boundary"],
        field_seconds=surface["field_seconds"],
        extraction_grid_and_export_seconds=surface["extraction_grid_and_export_seconds"],
        extraction_wall_seconds=surface["wall_seconds"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"surface_[a-zA-Z0-9_-]+", args.run_tag):
        parser.error("Use a unique surface_ run tag")
    output = OUTPUTS / args.run_tag
    meshes = ROOT / "mia_runs" / args.run_tag
    output.mkdir(exist_ok=False)
    meshes.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    rows = []
    protocol = dict(bounds=[-1, 1], zero_level=0., resolutions=RESOLUTIONS, chunk_size=BATCH,
                    samples=SURFACE_SAMPLES, fscore_threshold=SURFACE_THRESHOLD,
                    point_sample_seed=8675309, point_reference_seed=8675310,
                    triangle_sample_seed=0, triangle_reference_seed=1, normal_seeds=[420, 421],
                    camera_direction=CAMERA_DIRECTION)
    for mesh in MESHES:
        dataset = DEV_DATA / f"{mesh}.npz"
        arrays, metadata = load_dataset(dataset)
        digest = sha256(dataset)
        fields = load_fields(mesh, arrays, metadata, digest)
        reference = reference_mesh(RAW_MESHES / f"{mesh}.stl", metadata)
        first = len(rows)
        rendered = {}
        for resolution in RESOLUTIONS:
            for arm, field in fields.items():
                result, pred, error = reconstruct(field, arrays, reference, resolution,
                                                  meshes / mesh / str(resolution) / arm)
                rows.append(dict(mesh=mesh, arm=arm, config=field.config,
                                 checkpoint=field.report["checkpoint"], surface=result))
                rendered[resolution, arm] = (pred, error)
                print(f"{mesh} {resolution}³ {arm}: {result['status']}, {result['wall_seconds']:.1f}s extraction", flush=True)
        figures(output, mesh, reference, rendered)
        (output / f"{mesh}.json").write_text(json.dumps(dict(protocol=protocol, rows=rows[first:]),
                                                       indent=2, allow_nan=False) + "\n")
    flat = [summary(row) for row in rows]
    with (output / "comparison.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)


if __name__ == "__main__":
    main()

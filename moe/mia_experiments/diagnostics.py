"""Evaluate the four saved best-validation fields on mesh 69880 without fitting."""

import argparse
import csv
from dataclasses import dataclass
import json

import numpy as np
import torch

from moe.paths import DEV_DATA, RAW_MESHES, ROOT
from .combo_pilot import load_checkpoint
from .common import DEFAULT_MESH, OUTPUTS
from .routing import content_scores
from .training import NeighborIndex, field_metrics, predict
from baseline.sdf_baseline.data import load_dataset, sha256
from baseline.sdf_baseline.evaluation import evaluate_surface
from experiments.benchmark.surface_metrics import triangle_metrics
from experiments.checkpoint_audit.run import reference_mesh

BANKS = {"sparse32k": 32768, "sparse128k": 131072}
DEVICE = torch.device("cpu")
K = 4
NEAR = 0.05
SEPARATIONS = (2e-4, 2e-5, 2e-6, 2e-7)
TIE_ATOL = 1e-12  # squared distance in normalized coordinates
FD_STEP = 1e-4
SURFACE_SAMPLES = 4096
SURFACE_THRESHOLD = 0.01
BATCH = 2048


@dataclass
class Field:
    model: torch.nn.Module
    index: NeighborIndex
    config: dict
    report: dict

    @property
    def k(self):
        return self.config["retrieved_neighbors"]

    def predict(self, points):
        ids = self.index.query(points, self.k)
        return predict(self.model, self.index, points, DEVICE, ids=torch.as_tensor(ids))


class IndexedModel(torch.nn.Module):
    """Provide the unary forward API expected by the team surface evaluator."""

    def __init__(self, field):
        super().__init__()
        self.model = field.model
        self.index = field.index
        self.k = field.k

    def forward(self, x):
        return self.model(x, torch.as_tensor(self.index.query(x.numpy(), self.k)))


def stats(values):
    if not len(values):
        return dict(count=0, mean=None, median=None, p95=None, p99=None, max=None)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite diagnostic values")
    median, p95, p99 = np.quantile(values, [0.50, 0.95, 0.99])
    return dict(count=len(values), mean=float(np.mean(values)), median=float(median),
                p95=float(p95), p99=float(p99), max=float(np.max(values)))


def verify_fields(arrays, dataset_digest, metadata):
    fields = {}
    for bank, count in BANKS.items():
        for routing, suffix in (("sparse", ""), ("shifted", "_beta80")):
            stem = f"combo_{DEFAULT_MESH}_{bank}_{routing}{suffix}_steps20000_best_validation"
            report = json.loads((OUTPUTS / f"{stem}.json").read_text())
            path = ROOT / "mia_runs" / stem / "best.pt"
            model, index, config = load_checkpoint(path)
            expected = dict(mesh=DEFAULT_MESH, seed=0, active_experts=K, anchor_count=count,
                            routing=routing, bank=bank, retrieved_neighbors=K + bool(suffix),
                            beta=80 if suffix else None, checkpoint_selection="best_validation",
                            dataset_sha256=dataset_digest, source_sha256=metadata["source_sha256"],
                            training_steps=20000, selected_step=report["selected_step"])
            for key, value in expected.items():
                if config[key] != value or report[key] != value:
                    raise ValueError(f"{stem}: inconsistent {key}")
            if ROOT / report["checkpoint"] != path:
                raise ValueError(f"{stem}: checkpoint path differs from the saved report")
            field = Field(model, index, config, report)
            scores = field_metrics(arrays["test_sdf"], field.predict(arrays["test_x"]))
            val = field.predict(arrays["val_x"]) - arrays["val_sdf"]
            val_mae = float(torch.as_tensor(val).abs().mean())
            if scores != report["test_metrics"] or val_mae != report["validation_mae"]:
                raise ValueError(f"{stem}: predictions differ from saved metrics: {scores}, {val_mae}")
            fields[bank, routing] = field
            print(f"Verified {bank} {routing} at update {report['selected_step']:,}", flush=True)
        sparse, shifted = (fields[bank, r] for r in ("sparse", "shifted"))
        if not (np.array_equal(sparse.index.centers, shifted.index.centers) and
                torch.equal(sparse.model.gate.normals, shifted.model.gate.normals)):
            raise ValueError(f"{bank}: anchor banks differ")
    return fields


def boundary_probes(index, candidates):
    """Project validation queries onto bisectors, then verify isolated rank swaps."""
    x = np.asarray(candidates, dtype=np.float64)
    original = index.query(x, K + 1)
    a, b = original[:, K-1], original[:, K]
    left, right = index.centers[a], index.centers[b]
    u = right - left
    length = np.linalg.norm(u, axis=1)
    distinct = length > 0
    counts = dict(candidates=len(x), coincident_pair=int((~distinct).sum()))
    x, a, b, left, right = (arr[distinct] for arr in (x, a, b, left, right))
    u = u[distinct] / length[distinct, None]
    midpoint = (left + right) / 2
    center = x - np.sum((x - midpoint) * u, axis=1, keepdims=True) * u
    ids = index.query(center, K + 2)
    d2 = np.square(center[:, None] - index.centers[ids]).sum(axis=2)
    isolated = ((d2[:, K-1] - d2[:, K-2] > TIE_ATOL) &
                (d2[:, K+1] - d2[:, K] > TIE_ATOL))
    projected_gap = np.abs((np.square(center - left) - np.square(center - right)).sum(axis=1))
    pair = np.sort(np.column_stack([a, b]), axis=1)
    on_boundary = ((np.sort(ids[:, K-1:K+1], axis=1) == pair).all(axis=1) &
                   (projected_gap <= TIE_ATOL))
    # At a multiple tie the candidate pair can straddle ranks other than 4 and 5.
    tied_at_cutoff = ((d2[:, K] - d2[:, K-1] <= TIE_ATOL) & ~isolated &
                      (np.abs(d2[:, K-1] - np.square(center-left).sum(axis=1)) <= TIE_ATOL))
    counts["excluded_multiple_ties_at_cutoff"] = int(tied_at_cutoff.sum())
    counts["excluded_projection_not_at_cutoff"] = int((~(on_boundary & isolated) & ~tied_at_cutoff).sum())
    good = on_boundary & isolated
    center, u, a, b, pair, ids = (arr[good] for arr in (center, u, a, b, pair, ids))
    shared = np.sort(ids[:, :K-1], axis=1)
    keep = np.ones(len(center), dtype=bool)
    probes = []
    for sep in SEPARATIONS:
        minus = (center - sep / 2 * u).astype(np.float32)
        plus = (center + sep / 2 * u).astype(np.float32)
        # Retrieve at the actual representable coordinates used for inference.
        mi, pi = index.query(minus, K + 1), index.query(plus, K + 1)
        exchanged = ((mi[:, K-1] == a) & (mi[:, K] == b) &
                     (pi[:, K-1] == b) & (pi[:, K] == a) &
                     (np.sort(mi[:, :K-1], axis=1) == shared).all(axis=1) &
                     (np.sort(pi[:, :K-1], axis=1) == shared).all(axis=1))
        # Exclude probes rounded to a tie rather than crossing to opposite sides.
        across = (((minus.astype(np.float64) - center) * u).sum(axis=1) < 0) & (
                  ((plus.astype(np.float64) - center) * u).sum(axis=1) > 0)
        keep &= exchanged & across
        probes.append((minus, plus, mi, pi))
    counts.update(excluded_failed_probe=int((~keep).sum()), valid=int(keep.sum()),
                  unique_exchange_pairs=len(np.unique(pair[keep], axis=0)))
    if not keep.any():
        raise ValueError(f"No nondegenerate verified crossings: {counts}")
    return center[keep], [tuple(arr[keep] for arr in probe) for probe in probes], counts


def values_and_gradient(model, points, ids, dtype):
    values, gradients = [], []
    for start in range(0, len(points), BATCH):
        sl = slice(start, start+BATCH)
        x = torch.as_tensor(points[sl], dtype=dtype).requires_grad_(True)
        y = model(x, torch.as_tensor(ids[sl]))
        gradients.append(torch.autograd.grad(y.sum(), x)[0].detach().numpy())
        values.append(y.detach().numpy())
    return np.concatenate(values), np.concatenate(gradients)


@torch.inference_mode()
def shifted_branch_details(model, point, ids):
    """Measure the implemented pre-normalization mass relative to the weight floor."""
    x = torch.as_tensor(point[None], dtype=model.gate.centers.dtype)
    rows = torch.as_tensor(ids[None])
    d2 = (x[:, None, :] - model.gate.centers[rows]).square().sum(dim=-1)
    score = content_scores(model.gate, x, rows[:, :K])
    decay = torch.exp(-model.beta * (d2 - d2[:, :1]))
    mass = ((decay[:, :K] - decay[:, K:]) * torch.exp(score - score.max())).sum()
    return dict(value=float(model(x, rows).item()), weight_mass=float(mass),
                rank_4_to_5_squared_distance_gap=float((d2[:, K] - d2[:, K-1]).item()))


def continuity(field, centers, probes):
    series, differences = [], []
    for sep, (minus, plus, mi, pi) in zip(SEPARATIONS, probes):
        y_minus = predict(field.model, field.index, minus, DEVICE, ids=torch.as_tensor(mi[:, :field.k]))
        y_plus = predict(field.model, field.index, plus, DEVICE, ids=torch.as_tensor(pi[:, :field.k]))
        delta = np.abs(y_plus.astype(np.float64) - y_minus)
        differences.append(delta)
        actual = np.linalg.norm(plus.astype(np.float64) - minus, axis=1)
        series.append(dict(separation=sep, actual_separation=stats(actual), **stats(delta)))

    # Use the two verified branches at the same bisector coordinates in FP64.
    # This removes spatial slope and FP32 coordinate quantization from the jump estimate.
    minus, plus, mi, pi = probes[-1]
    outliers = {}
    if field.k > K:
        i = int(np.argmax(differences[-1]))
        outliers["worst_smallest_probe"] = dict(
            minus_point=minus[i].tolist(), plus_point=plus[i].tolist(),
            fp32_minus=shifted_branch_details(field.model, minus[i], mi[i]),
            fp32_plus=shifted_branch_details(field.model, plus[i], pi[i]),
        )
    field.model.double()
    try:
        ym, gm = values_and_gradient(field.model, centers, mi[:, :field.k], torch.float64)
        yp, gp = values_and_gradient(field.model, centers, pi[:, :field.k], torch.float64)
        if field.k > K:
            outliers["worst_smallest_probe"].update(
                fp64_minus=shifted_branch_details(field.model, minus[i], mi[i]),
                fp64_plus=shifted_branch_details(field.model, plus[i], pi[i]),
            )
            j = int(np.argmax(np.abs(yp - ym)))
            outliers["worst_same_point_jump"] = dict(
                point=centers[j].tolist(),
                fp64_minus=shifted_branch_details(field.model, centers[j], mi[j]),
                fp64_plus=shifted_branch_details(field.model, centers[j], pi[j]),
            )
    finally:
        field.model.float()
    measurable = differences[0] > 1e-8
    return dict(
        probes=series,
        smallest_over_largest_per_boundary=stats(differences[-1][measurable] / differences[0][measurable]),
        same_point_fp64_jump=stats(np.abs(yp - ym)),
        same_point_gradient_difference_norm=stats(np.linalg.norm(gp - gm, axis=1)),
        **outliers,
    )


def eikonal(field, points, sdf):
    x = np.asarray(points, dtype=np.float32)
    near = np.abs(sdf) <= NEAR
    ids = field.index.query(x, field.k)
    _, grad = values_and_gradient(field.model, x, ids, torch.float32)
    fd = np.empty_like(grad)
    stable = np.ones(len(x), dtype=bool)
    # Membership, rather than distance rank, determines the active branch.
    # For shifted routing, the cutoff ID must also stay unchanged.
    active = np.sort(ids[:, :K], axis=1)
    for axis in range(3):
        minus, plus = x.copy(), x.copy()
        minus[:, axis] -= FD_STEP
        plus[:, axis] += FD_STEP
        yi = []
        for side in (minus, plus):
            si = field.index.query(side, field.k)
            stable &= (np.sort(si[:, :K], axis=1) == active).all(axis=1)
            if field.k > K:
                stable &= si[:, K] == ids[:, K]
            yi.append(predict(field.model, field.index, side, DEVICE, ids=torch.as_tensor(si)))
        fd[:, axis] = (yi[1] - yi[0]) / (plus[:, axis] - minus[:, axis])
    error = np.abs(np.linalg.norm(grad, axis=1) - 1)
    fd_error = np.abs(np.linalg.norm(fd, axis=1) - 1)
    discrepancy = np.linalg.norm(fd - grad, axis=1)
    return dict(
        autograd_all=stats(error), autograd_near=stats(error[near]),
        finite_difference_all=stats(fd_error), finite_difference_near=stats(fd_error[near]),
        fd_autograd_difference_stable_stencil=stats(discrepancy[stable]),
        fd_autograd_difference_changed_stencil=stats(discrepancy[~stable]),
    )


def surface(field, arrays, mesh, resolution, path):
    import trimesh

    path.mkdir(exist_ok=True)
    cfg = dict(mesh_resolution=resolution, eval_batch_size=BATCH, surface_samples=SURFACE_SAMPLES,
               surface_threshold=SURFACE_THRESHOLD)
    result = evaluate_surface(IndexedModel(field), arrays, cfg, DEVICE, path)
    if result["status"] == "ok":
        pred = trimesh.load(path / "reconstruction.ply", process=False)
        result["watertight"] = bool(pred.is_watertight)
        result["triangle_metrics"] = triangle_metrics(
            pred.vertices, pred.faces, mesh.vertices, mesh.faces,
            samples=SURFACE_SAMPLES, threshold=SURFACE_THRESHOLD, seed=0,
        )
    return result


def plot_continuity(rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 4.6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    for ax, (bank, count) in zip(axes, BANKS.items()):
        for routing, color in (("sparse", "tab:blue"), ("shifted", "tab:orange")):
            probes = rows[f"{bank}_{routing}"]["continuity"]["probes"]
            x = [p["actual_separation"]["median"] for p in probes]
            for metric, style in (("mean", "-"), ("p95", "--")):
                ax.loglog(x, [p[metric] for p in probes], style, marker="o", color=color,
                          label=f"{routing}, {metric}")
        ax.set(title=f"{count:,} anchors · {probes[0]['count']:,} crossings",
               xlabel="Median actual probe separation")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Absolute SDF prediction difference")
    axes[-1].legend()
    figure.savefig(OUTPUTS / f"diagnostics_{DEFAULT_MESH}_continuity.png", dpi=180)


def save_report(report):
    stem = OUTPUTS / f"diagnostics_{DEFAULT_MESH}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    rows = []
    for row in report["checkpoints"].values():
        continuity = row["continuity"]
        eik = row["eikonal"]
        surf = row.get("surface", {})
        rows.append(dict(
            anchor_count=row["anchor_count"], routing=row["routing"], selected_step=row["selected_step"],
            **row["test_metrics"], boundaries=continuity["probes"][-1]["count"],
            smallest_probe_mean=continuity["probes"][-1]["mean"],
            smallest_probe_p95=continuity["probes"][-1]["p95"],
            same_point_jump_p95=continuity["same_point_fp64_jump"]["p95"],
            boundary_gradient_gap_p95=continuity["same_point_gradient_difference_norm"]["p95"],
            eikonal_mean=eik["autograd_all"]["mean"], eikonal_near_mean=eik["autograd_near"]["mean"],
            eikonal_fd_mean=eik["finite_difference_all"]["mean"],
            surface_status=surf.get("status", "not_run"),
            surface_resolution=surf.get("grid_resolution"),
            **{key: surf.get("metrics", {}).get(key) for key in
               ("chamfer_l1", "chamfer_l2_squared", "fscore", "precision", "recall", "hd95")},
            **{key: surf.get("triangle_metrics", {}).get(key) for key in
               ("pred_to_ref_mean", "ref_to_pred_mean", "pred_to_ref_p95", "ref_to_pred_p95",
                "surface_fscore", "surface_precision", "surface_recall")},
            watertight=surf.get("watertight"), touches_domain_boundary=surf.get("touches_domain_boundary"),
        ))
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--surface-resolution", type=int, default=64,
                        help="Team marching-cubes grid dimension (default: 64)")
    parser.add_argument("--skip-surface", action="store_true", help="Save field, continuity and Eikonal only")
    args = parser.parse_args()
    if args.surface_resolution < 2:
        parser.error("--surface-resolution must be at least 2")
    torch.set_num_threads(1)
    dataset = DEV_DATA / f"{DEFAULT_MESH}.npz"
    arrays, metadata = load_dataset(dataset)
    digest = sha256(dataset)
    fields = verify_fields(arrays, digest, metadata)
    rows, counts = {}, {}
    report = dict(
        mesh=DEFAULT_MESH, dataset_sha256=digest, source_sha256=metadata["source_sha256"],
        seed=0, active_experts=K, torch_version=str(torch.__version__), cpu_threads=1,
        boundary=dict(candidate_split="validation", nominal_separations=SEPARATIONS,
                      cutoff_tie_squared_distance_atol=TIE_ATOL, counts=counts),
        eikonal=dict(split="validation", near_threshold=NEAR, finite_difference_step=FD_STEP),
        surface_protocol=dict(bounds=[-1, 1], threshold=SURFACE_THRESHOLD, samples=SURFACE_SAMPLES,
                              resolution=args.surface_resolution, point_sample_seed=8675309,
                              point_reference_seed=8675310, triangle_sample_seed=0,
                              triangle_reference_seed=1),
        checkpoints=rows,
    )
    for bank in BANKS:
        centers, probes, counts[bank] = boundary_probes(fields[bank, "sparse"].index, arrays["val_x"])
        for routing in ("sparse", "shifted"):
            field = fields[bank, routing]
            rows[f"{bank}_{routing}"] = dict(
                anchor_count=field.config["anchor_count"], routing=routing,
                selected_step=field.config["selected_step"], test_metrics=field.report["test_metrics"],
                validation_mae=field.report["validation_mae"], checkpoint=field.report["checkpoint"],
                field_metrics_verified=True,
                continuity=continuity(field, centers, probes),
                eikonal=eikonal(field, arrays["val_x"], arrays["val_sdf"]),
            )
        print(f"{bank}: {counts[bank]['valid']:,} verified boundary locations, Eikonal complete", flush=True)
    OUTPUTS.mkdir(exist_ok=True)
    plot_continuity(rows)
    save_report(report)
    if not args.skip_surface:
        mesh = reference_mesh(RAW_MESHES / f"{DEFAULT_MESH}.stl", metadata)
        directory = OUTPUTS / f"diagnostics_{DEFAULT_MESH}_surfaces_r{args.surface_resolution}"
        directory.mkdir(exist_ok=True)
        for (bank, routing), field in fields.items():
            key = f"{bank}_{routing}"
            print(f"{key}: extracting and scoring surface", flush=True)
            rows[key]["surface"] = surface(field, arrays, mesh, args.surface_resolution, directory / key)
            save_report(report)


if __name__ == "__main__":
    main()

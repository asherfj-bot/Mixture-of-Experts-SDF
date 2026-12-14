"""Replay the mesh 69880 continuity probes with optional stable shifted weights."""

import copy
import csv
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

from moe.paths import DEV_DATA
from .common import DEFAULT_MESH, OUTPUTS
from .diagnostics import (
    BANKS, BATCH, K, SEPARATIONS, Field, boundary_probes, eikonal, stats, verify_fields,
)
from .routing import content_scores, cutoff_gaps, stable_shifted_weights
from .training import field_metrics
from baseline.sdf_baseline.data import load_dataset, sha256

NORMALIZATION_TOL = 1e-5
EPSILON = 1e-12
WELL_CONDITIONED_MASS = 1e-6
STEM = f"stability_{DEFAULT_MESH}"


@torch.inference_mode()
def weights(field, points, ids):
    model = field.model
    x = torch.as_tensor(points, dtype=model.gate.centers.dtype)
    rows = torch.as_tensor(ids[:, :field.k])
    centers = model.gate.centers[rows]
    offsets = x[:, None] - centers
    if field.k == K:
        gate = model.gate
        score = content_scores(gate, x, rows)
        return (score - offsets.square().sum(-1).clamp_min(1e-12).log()).softmax(dim=1)
    content = content_scores(model.gate, x, rows[:, :K])
    return model.routing_weights(x, centers, offsets, content)


def weight_errors(w):
    w = w.numpy()
    finite = np.isfinite(w).all(axis=1)
    error = np.abs(w[finite].astype(np.float64).sum(axis=1) - 1)
    negative = (w < 0).any(axis=1)
    normalization = np.zeros(len(w), dtype=bool)
    normalization[finite] = error > NORMALIZATION_TOL
    failed = ~finite | negative | normalization
    return dict(count=len(w), nonfinite=int((~finite).sum()), negative=int(negative.sum()),
                normalization_failures=int(normalization.sum()), failures=int(failed.sum()),
                abs_sum_error=stats(error)), failed


@torch.inference_mode()
def replay_weights(field, points, ids):
    """Change geometry, exp subtraction, floor and content separately at fixed expert values."""
    model = field.model
    x = torch.as_tensor(points, dtype=model.gate.centers.dtype)
    ids = torch.as_tensor(ids)
    centers = model.gate.centers[ids]
    off = x[:, None] - centers
    d2 = off.square().sum(-1)
    gaps = cutoff_gaps(x, centers)
    relative = gaps.amax(dim=1, keepdim=True) - gaps
    scores = content_scores(model.gate, x, ids[:, :K])
    normal = model.gate.normals[ids[:, :K]]
    expert = (off[:, :K] * normal).sum(-1) + model.residual(
        torch.cat((off[:, :K], centers[:, :K], normal), dim=-1)).squeeze(-1)
    beta = model.beta

    def stage(geometric, content, floor):
        raw = geometric * torch.exp(content - content.amax(dim=1, keepdim=True))
        mass = raw.sum(dim=1, keepdim=True)
        normalized = raw / (mass + floor)
        return dict(mass=mass[:, 0].tolist(), weights=normalized.tolist(),
                    predictions=(normalized * expert).sum(dim=1).tolist())

    rel32 = d2[:, :K] - d2[:, :1]
    gap32 = d2[:, K:] - d2[:, :K]
    original = torch.exp(-beta * rel32) - torch.exp(-beta * (d2[:, K:] - d2[:, :1]))
    expm1_only = torch.exp(-beta * rel32) * -torch.expm1(-beta * gap32)
    geometry_only = torch.exp(-beta * relative) - torch.exp(-beta * gaps.amax(dim=1, keepdim=True))
    both = torch.exp(-beta * relative) * -torch.expm1(-beta * gaps)
    stages = {
        "original": stage(original, scores, EPSILON),
        "original_without_content": stage(original, torch.zeros_like(scores), EPSILON),
        "expm1_only": stage(expm1_only, scores, EPSILON),
        "fp64_geometry_only": stage(geometry_only, scores.double(), EPSILON),
        "fp64_geometry_and_expm1": stage(both, scores.double(), EPSILON),
        "fp64_geometry_expm1_without_floor": stage(both, scores.double(), 0.0),
        "fp64_geometry_expm1_without_content": stage(both, torch.zeros_like(scores).double(), EPSILON),
    }
    stable = stable_shifted_weights(gaps, scores, beta)
    stages["stable"] = dict(weights=stable.tolist(), predictions=(stable * expert).sum(dim=1).tolist())
    for stage_result in stages.values():
        predictions = stage_result["predictions"]
        stage_result["prediction_gap"] = abs(predictions[1] - predictions[0])
    return dict(points=points.tolist(), ordered_ids=ids.tolist(), fp32_squared_distances=d2.tolist(),
                fp32_cutoff_gaps=gap32.tolist(), factored_fp64_cutoff_gaps=gaps.tolist(),
                content_scores=scores.tolist(), expert_values=expert.tolist(), stages=stages)


@torch.inference_mode()
def branch_values(field, points, ids):
    y = []
    for start in range(0, len(points), BATCH):
        sl = slice(start, start + BATCH)
        x = torch.as_tensor(points[sl], dtype=field.model.gate.centers.dtype)
        y.append(field.model(x, torch.as_tensor(ids[sl, :field.k])).numpy())
    return np.concatenate(y)


def boundary_scores(field, centers, probes):
    series = []
    for sep, (minus, plus, mi, pi) in zip(SEPARATIONS, probes):
        y_minus, y_plus = branch_values(field, minus, mi), branch_values(field, plus, pi)
        differences = np.abs(y_minus.astype(np.float64) - y_plus)
        endpoint_weights = torch.cat((weights(field, minus, mi), weights(field, plus, pi)))
        error, failed = weight_errors(endpoint_weights)
        count = len(minus)
        failed_boundaries = int((failed[:count] | failed[count:]).sum())
        i = int(np.argmax(differences))
        actual = np.linalg.norm(plus.astype(np.float64) - minus, axis=1)
        series.append(dict(
            separation=sep, actual_median=float(np.median(actual)), **stats(differences),
            weight_errors=error, failed_boundaries=failed_boundaries,
            worst=dict(index=i, center=centers[i].tolist(), minus=minus[i].tolist(), plus=plus[i].tolist(),
                       minus_ids=mi[i].tolist(), plus_ids=pi[i].tolist(),
                       minus_value=float(y_minus[i]), plus_value=float(y_plus[i]),
                       minus_weights=endpoint_weights[i].tolist(),
                       plus_weights=endpoint_weights[count+i].tolist()),
        ))
    _, _, mi, pi = probes[-1]
    field.model.double()
    try:
        differences = np.abs(branch_values(field, centers, mi) - branch_values(field, centers, pi))
    finally:
        field.model.float()
    j = int(np.argmax(differences))
    return dict(probes=series, same_point_fp64=stats(differences), worst_same_point_index=j)


@torch.inference_mode()
def agreement(original, stable, points):
    x = torch.as_tensor(points)
    ids = torch.as_tensor(original.index.query(points, original.k))
    model = original.model
    centers = model.gate.centers[ids]
    d2 = (x[:, None] - centers).square().sum(-1)
    scores = content_scores(model.gate, x, ids[:, :K])
    distance = torch.exp(-model.beta * (d2 - d2[:, :1]))
    raw = (distance[:, :K] - distance[:, K:]) * torch.exp(scores - scores.amax(1, keepdim=True))
    good = (raw >= 0).all(1) & (raw.sum(1) >= WELL_CONDITIONED_MASS)
    w0, w1 = weights(original, points, ids.numpy()), weights(stable, points, ids.numpy())
    difference = np.abs(original.predict(points).astype(np.float64) - stable.predict(points))
    return dict(
        min_original_weight_mass=WELL_CONDITIONED_MASS,
        held_out_rows=len(points), well_conditioned_rows=int(good.sum()),
        all_prediction_difference=stats(difference),
        well_conditioned_prediction_difference=stats(difference[good.numpy()]),
        well_conditioned_max_weight_difference_per_row=stats((w0 - w1).abs().amax(1)[good].numpy()),
    )


@torch.inference_mode()
def timing(fields, points):
    """Warm and time all variants on the same full validation split in alternating order."""
    ids = {k: fields["shifted"].index.query(points, k) for k in (K, K+1)}
    modes = {
        "forward_only": lambda field: branch_values(field, points, ids[field.k]),
        "including_retrieval": lambda field: field.predict(points),
    }
    result = {name: {} for name in fields}
    for mode, evaluate in modes.items():
        names = list(fields)
        samples = {name: [] for name in names}
        for field in fields.values():
            evaluate(field)
        for repeat in range(9):
            for name in names[repeat % len(names):] + names[:repeat % len(names)]:
                start = perf_counter()
                evaluate(fields[name])
                samples[name].append((perf_counter() - start) * 1000)
        for name in names:
            elapsed = median(samples[name])
            result[name][mode] = dict(median_ms=elapsed, queries_per_second=1000 * len(points) / elapsed,
                                      samples_ms=samples[name])
    return result


def diagnostic_examples(original, stable, centers, probes, old, new, previous):
    _, _, mi, pi = probes[-1]
    minus, plus = probes[-1][:2]
    i = old["probes"][-1]["worst"]["index"]
    j = old["worst_same_point_index"]
    old_example = previous["continuity"]["worst_smallest_probe"]
    if minus[i].tolist() != old_example["minus_point"] or plus[i].tolist() != old_example["plus_point"]:
        raise ValueError("Worst boundary coordinates differ from the previous report")
    expected = previous["continuity"]["probes"][-1]["max"]
    if old["probes"][-1]["max"] != expected:
        raise ValueError("Could not reproduce the previous maximum FP32 gap")
    report = dict(original_worst_fp32=replay_weights(
        original, np.stack([minus[i], plus[i]]), np.stack([mi[i], pi[i]])))
    original.model.double()
    try:
        report["original_worst_fp64_same_point"] = replay_weights(
            original, np.stack([centers[j], centers[j]]), np.stack([mi[j], pi[j]]))
    finally:
        original.model.float()
    k = new["probes"][-1]["worst"]["index"]
    report["stable_worst_fp32"] = replay_weights(
        stable, np.stack([minus[k], plus[k]]), np.stack([mi[k], pi[k]]))
    # Revisit the same worst location, using FP64 coordinates and fresh exact
    # retrieval to distinguish a large local slope from a residual branch jump.
    direction = stable.index.centers[pi[k, K-1]] - stable.index.centers[mi[k, K-1]]
    direction /= np.linalg.norm(direction)
    convergence = []
    stable.model.double()
    try:
        for sep in (2e-7, 2e-8, 2e-9, 2e-10, 2e-11, 2e-12):
            x = centers[k] + np.array([-sep/2, sep/2])[:, None] * direction
            ids = stable.index.query(x, K+1)
            if not (np.array_equal(ids[0, K-1:], mi[k, K-1:]) and
                    np.array_equal(ids[1, K-1:], pi[k, K-1:]) and
                    np.array_equal(np.sort(ids[:, :K-1], axis=1),
                                   np.sort(np.stack([mi[k, :K-1], pi[k, :K-1]]), axis=1))):
                raise ValueError("Refined worst-case probe did not preserve the verified swap")
            values = branch_values(stable, x, ids)
            convergence.append(dict(separation=sep, gap=float(abs(values[1] - values[0]))))
    finally:
        stable.model.float()
    report["stable_worst_fp64_convergence"] = convergence
    return report


def save(report):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = []
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharey=True)
    for ax, (bank, count) in zip(axes, BANKS.items()):
        for variant, color in (("sparse", "tab:blue"), ("shifted", "tab:orange"), ("stable", "tab:green")):
            item = report["banks"][bank]["variants"][variant]
            continuity = item["boundary"]
            probes = continuity["probes"]
            x = [p["actual_median"] for p in probes]
            ax.loglog(x, [p["p95"] for p in probes], marker="o", color=color, label=variant)
            ax.loglog(x, [p["max"] for p in probes], "--", marker=".", color=color)
            p = probes[-1]
            eik = item["eikonal"]
            rows.append(dict(
                anchors=count, routing=variant, boundaries=p["count"], mean=p["mean"], median=p["median"],
                p95=p["p95"], p99=p["p99"], max=p["max"], failed_boundaries=p["failed_boundaries"],
                failed_endpoints=p["weight_errors"]["failures"],
                max_weight_sum_error=p["weight_errors"]["abs_sum_error"]["max"],
                same_point_fp64_max=continuity["same_point_fp64"]["max"],
                field_mae=item["field"]["field_mae"], near_mae=item["field"]["near_mae"],
                eikonal_ad=eik["autograd_all"]["mean"], eikonal_fd=eik["finite_difference_all"]["mean"],
                eikonal_ad_near=eik["autograd_near"]["mean"], eikonal_fd_near=eik["finite_difference_near"]["mean"],
                forward_ms=item["timing"]["forward_only"]["median_ms"],
                search_and_forward_ms=item["timing"]["including_retrieval"]["median_ms"],
            ))
        ax.set(title=f"{count:,} anchors · {probes[0]['count']:,} crossings",
               xlabel="Median actual probe separation")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("Absolute prediction gap")
    axes[1].legend(title="Solid p95 · dashed maximum")
    figure.savefig(OUTPUTS / f"{STEM}_continuity.png", dpi=180)
    (OUTPUTS / f"{STEM}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (OUTPUTS / f"{STEM}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    dataset = DEV_DATA / f"{DEFAULT_MESH}.npz"
    arrays, metadata = load_dataset(dataset)
    digest = sha256(dataset)
    fields = verify_fields(arrays, digest, metadata)
    previous = json.loads((OUTPUTS / f"diagnostics_{DEFAULT_MESH}.json").read_text())
    report = dict(mesh=DEFAULT_MESH, dataset_sha256=digest, torch_version=str(torch.__version__),
                  cpu_threads=1, timing_queries=len(arrays["val_x"]), weight_sum_tolerance=NORMALIZATION_TOL,
                  boundary_source=f"diagnostics_{DEFAULT_MESH}.json", banks={})
    for bank in BANKS:
        sparse, shifted = (fields[bank, route] for route in ("sparse", "shifted"))
        stable_model = copy.deepcopy(shifted.model)
        stable_model.stable = True
        stable = Field(stable_model, shifted.index, shifted.config, shifted.report)
        centers, probes, counts = boundary_probes(sparse.index, arrays["val_x"])
        if counts != previous["boundary"]["counts"][bank]:
            raise ValueError("Boundary selection differs from previous diagnostics")
        variants = {"sparse": sparse, "shifted": shifted, "stable": stable}
        latencies = timing(variants, arrays["val_x"])
        scores = {}
        for name, field in variants.items():
            scores[name] = dict(
                checkpoint=field.report["checkpoint"],
                field=field_metrics(arrays["test_sdf"], field.predict(arrays["test_x"])),
                boundary=boundary_scores(field, centers, probes),
                eikonal=eikonal(field, arrays["val_x"], arrays["val_sdf"]),
                timing=latencies[name],
            )
            print(f"{bank} {name} complete", flush=True)
        report["banks"][bank] = dict(
            counts=counts, variants=scores, agreement=agreement(shifted, stable, arrays["test_x"]),
            replay=diagnostic_examples(shifted, stable, centers, probes, scores["shifted"]["boundary"],
                                       scores["stable"]["boundary"],
                                       previous["checkpoints"][f"{bank}_shifted"]),
        )
    save(report)


if __name__ == "__main__":
    main()
